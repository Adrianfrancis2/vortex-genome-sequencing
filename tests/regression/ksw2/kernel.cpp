#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

// Both kernels implement the recurrence and boundaries of ref/gotoh.c (KSW2's
// ksw_extz): a gap of length l costs gapo + l*gape, out-of-band cells are -inf,
// and ties for the max go to the smallest anti-diagonal t+q, then the smallest t.

// The cell update's add-then-max steps. Without the extension they keep the
// plain C form, so the build matches the M2 baseline instruction for instruction.
#ifdef VX_CFG_EXT_ADDMAX_ENABLE
#define GAP_MAX(h, ext, qe, gape) vx_addmax_s32((h), -(qe), (ext) - (gape))
#define CELL_MAX(d, sub, e, f)    vx_addmax_s32((d), (sub), vx_addmax_s32((e), 0, (f)))
#define ADD_MAX(a, b, c)          vx_addmax_s32((a), (b), (c))
#else
static inline int32_t max2(int32_t a, int32_t b) { return a > b ? a : b; }
#define GAP_MAX(h, ext, qe, gape) max2((h) - (qe), (ext) - (gape))
#define CELL_MAX(d, sub, e, f)    max2((d) + (sub), max2((e), (f)))
#define ADD_MAX(a, b, c)          max2((a) + (b), (c))
#endif

struct scoring_t {
  int32_t match, mismatch, gapo, gape, qe, w;
};

// H on row 0 at column k (k query bases skipped), as in gotoh.c.
static inline int32_t top_h(const scoring_t& sc, int32_t k) {
  return k == 0 ? 0 : (k <= sc.w ? -(sc.gapo + sc.gape * k) : KSW2_NEG_INF);
}

// H on column 0 at row k (k target bases skipped), as in gotoh.c.
static inline int32_t left_h(const scoring_t& sc, int32_t k) {
  return k - 1 <= sc.w ? -(sc.gapo + sc.gape * k) : KSW2_NEG_INF;
}

static inline int32_t iabs(int32_t x) { return x < 0 ? -x : x; }

// One warp per pair. Anti-diagonal r holds the cells t + q = r, stored by t.
static void align_diag(const kernel_arg_t* arg, const scoring_t& sc_in) {
  auto pairs   = reinterpret_cast<const pair_t*>(arg->pairs_addr);
  auto seq     = reinterpret_cast<const uint8_t*>(arg->seq_addr);
  auto scratch = reinterpret_cast<int32_t*>(arg->scratch_addr);
  auto results = reinterpret_cast<result_t*>(arg->result_addr);

  uint32_t p = blockIdx.x;
  if (p >= arg->num_pairs)
    return;
  int32_t lane = threadIdx.x;
  int32_t nt   = blockDim.x;

  const pair_t pr = pairs[p];
  const uint8_t* qs = seq + pr.q_off;
  const uint8_t* ts = seq + pr.t_off;
  int32_t qlen = pr.qlen, tlen = pr.tlen;

  scoring_t sc = sc_in;
  if (sc.w < 0)
    sc.w = tlen > qlen ? tlen : qlen;

  int32_t* s  = scratch + pr.scratch_off;
  int32_t* H2 = s;            // anti-diagonal r-2
  int32_t* H1 = s + tlen;     // r-1
  int32_t* H0 = s + 2 * tlen; // r
  int32_t* E1 = s + 3 * tlen;
  int32_t* E0 = s + 4 * tlen;
  int32_t* F1 = s + 5 * tlen;
  int32_t* F0 = s + 6 * tlen;
  int32_t* red = s + 7 * tlen;

  int32_t best_h = 0, best_t = -1, best_q = -1;

  for (int32_t r = 0; r <= qlen + tlen - 2; ++r) {
    int32_t st = r - qlen + 1 > 0 ? r - qlen + 1 : 0;
    int32_t en = r < tlen - 1 ? r : tlen - 1;
    for (int32_t t = st + lane; t <= en; t += nt) {
      int32_t q = r - t;
      if (iabs(t - q) > sc.w) {
        H0[t] = E0[t] = F0[t] = KSW2_NEG_INF;
        if (t == tlen - 1 && q == qlen - 1)
          results[p].score = KSW2_NEG_INF;
        continue;
      }
      int32_t diag_h = t == 0 ? top_h(sc, q)
                     : q == 0 ? left_h(sc, t)
                     : H2[t - 1];
      int32_t up_h = t == 0 ? top_h(sc, q + 1) : H1[t - 1];
      int32_t up_e = t == 0 ? KSW2_NEG_INF : E1[t - 1];
      int32_t lf_h = q == 0 ? left_h(sc, t + 1) : H1[t];
      int32_t lf_f = q == 0 ? KSW2_NEG_INF : F1[t];

      int32_t e = GAP_MAX(up_h, up_e, sc.qe, sc.gape);
      int32_t f = GAP_MAX(lf_h, lf_f, sc.qe, sc.gape);
      int32_t sub = ts[t] == qs[q] ? sc.match : -sc.mismatch;
      int32_t h = CELL_MAX(diag_h, sub, e, f);
      H0[t] = h;
      E0[t] = e;
      F0[t] = f;

      // A lane visits r, then t, in increasing order, so keeping the first
      // of equal scores applies the tie rule.
      if (h > best_h) {
        best_h = h;
        best_t = t;
        best_q = q;
      }
      if (t == tlen - 1 && q == qlen - 1)
        results[p].score = h;
    }
    __syncthreads();
    int32_t* tmp = H2;
    H2 = H1; H1 = H0; H0 = tmp;
    tmp = E1; E1 = E0; E0 = tmp;
    tmp = F1; F1 = F0; F0 = tmp;
  }

  red[3 * lane + 0] = best_h;
  red[3 * lane + 1] = best_t;
  red[3 * lane + 2] = best_q;
  __syncthreads();

  if (lane == 0) {
    int32_t mh = 0, mt = -1, mq = -1;
    for (int32_t l = 0; l < nt; ++l) {
      int32_t h = red[3 * l], t = red[3 * l + 1], q = red[3 * l + 2];
      if (h <= 0)
        continue;
      if (h > mh || (h == mh && (t + q < mt + mq || (t + q == mt + mq && t < mt)))) {
        mh = h;
        mt = t;
        mq = q;
      }
    }
    results[p].max   = mh;
    results[p].max_t = mt;
    results[p].max_q = mq;
  }
}

// One thread per pair, rows of the target over columns of the query; this is
// gotoh.c with its row buffers in global memory.
static void align_thread(const kernel_arg_t* arg, const scoring_t& sc_in) {
  auto pairs   = reinterpret_cast<const pair_t*>(arg->pairs_addr);
  auto seq     = reinterpret_cast<const uint8_t*>(arg->seq_addr);
  auto scratch = reinterpret_cast<int32_t*>(arg->scratch_addr);
  auto results = reinterpret_cast<result_t*>(arg->result_addr);

  uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= arg->num_pairs)
    return;

  const pair_t pr = pairs[p];
  const uint8_t* qs = seq + pr.q_off;
  const uint8_t* ts = seq + pr.t_off;
  int32_t qlen = pr.qlen, tlen = pr.tlen;

  scoring_t sc = sc_in;
  if (sc.w < 0)
    sc.w = tlen > qlen ? tlen : qlen;

  int32_t* Hp = scratch + pr.scratch_off;
  int32_t* Ep = Hp + (qlen + 1);
  int32_t* Hc = Ep + (qlen + 1);
  int32_t* Ec = Hc + (qlen + 1);

  for (int32_t J = 0; J <= qlen; ++J) {
    Hp[J] = top_h(sc, J);
    Ep[J] = KSW2_NEG_INF;
  }

  int32_t mh = 0, mt = -1, mq = -1;
  for (int32_t I = 1; I <= tlen; ++I) {
    Hc[0] = left_h(sc, I);
    Ec[0] = KSW2_NEG_INF;
    int32_t f = KSW2_NEG_INF;
    uint8_t tb = ts[I - 1];
    for (int32_t J = 1; J <= qlen; ++J) {
      if (iabs(I - J) > sc.w) {
        Hc[J] = Ec[J] = f = KSW2_NEG_INF;
        continue;
      }
      int32_t sub = tb == qs[J - 1] ? sc.match : -sc.mismatch;
      int32_t e = GAP_MAX(Hp[J], Ep[J], sc.qe, sc.gape);
      f = GAP_MAX(Hc[J - 1], f, sc.qe, sc.gape);
      int32_t h = CELL_MAX(Hp[J - 1], sub, e, f);
      Hc[J] = h;
      Ec[J] = e;

      int32_t t = I - 1, q = J - 1;
      if (h > mh) {
        mh = h; mt = t; mq = q;
      } else if (h == mh && mh > 0
                 && (t + q < mt + mq || (t + q == mt + mq && t < mt))) {
        mt = t; mq = q;
      }
    }
    int32_t* tmp;
    tmp = Hp; Hp = Hc; Hc = tmp;
    tmp = Ep; Ep = Ec; Ec = tmp;
  }

  results[p].score = iabs(tlen - qlen) <= sc.w ? Hp[qlen] : KSW2_NEG_INF;
  results[p].max   = mh;
  results[p].max_t = mt;
  results[p].max_q = mq;
}

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  scoring_t sc;
  sc.match    = arg->match;
  sc.mismatch = arg->mismatch;
  sc.gapo     = arg->gapo;
  sc.gape     = arg->gape;
  sc.qe       = arg->gapo + arg->gape;
  sc.w        = arg->w;
  if (arg->mode == KSW2_MODE_DIAG)
    align_diag(arg, sc);
  else
    align_thread(arg, sc);
}

// Difference recurrence (Suzuki-Kasahara, as in ksw_extz2_sse). For cell (t,q),
// relative to its diagonal neighbour and biased to be non-negative:
//   z = max(s, a, b)      a, b: gap from (t-1,q) / (t,q-1)
//   u = z - v(t-1,q)      H(t,q) - H(t-1,q)
//   v = z - u(t,q-1)      H(t,q) - H(t,q-1)
// KSW2 keeps x, y with a = x + v and b = y + u; storing a and b themselves
// turns each gap update into one add-max. A row's edge holds (b, u) and a
// column's (a, v), so a cell updates both in place and never reads a neighbour.

// Never wins a max, and leaves room in int8 for the adds applied to it.
#define EDGE_NONE (-64)

struct diff_scoring_t {
  int32_t match, mismatch; // biased by 2 * (gapo + gape)
  int32_t gapo, gape, qe;
};

static inline int32_t diff_z(const diff_scoring_t& ds, bool eq, int32_t a, int32_t b) {
  int32_t s = eq ? ds.match : ds.mismatch;
  return ADD_MAX(a, 0, ADD_MAX(b, 0, s));
}

// Edge of the cells next to the top or left boundary. Outside the band there
// is no gap to extend.
static inline void init_edge(edge_t& e, const diff_scoring_t& ds, int32_t i, bool open, uint8_t base) {
  int32_t d = i == 0 ? 0 : ds.gapo;
  e.sum  = open ? d : EDGE_NONE;
  e.diff = d;
  e.base = base;
}

// A score h at position i, ordered by h and then by smallest i.
static inline int32_t pack_score(int32_t h, int32_t i) { return h * 65536 - i; }
static inline int32_t packed_h(int32_t k) { return (k + 65535) >> 16; }

// One warp per pair, cells of an anti-diagonal spread over its lanes. With
// LMEM the pair's edges and diagonal scores live in the block's local memory
// instead of global scratch; nothing else changes, since the sequences are
// read only once, into the edges.
template <bool LMEM>
static void align_diag_diff(const kernel_arg_t* arg, const diff_scoring_t& ds) {
  uint32_t p = blockIdx.x;
  if (p >= arg->num_pairs) {
    return;
  }
  int32_t lane = threadIdx.x;
  int32_t nt   = blockDim.x;

  const pair_t pr = reinterpret_cast<const pair_t*>(arg->pairs_addr)[p];
  auto seq = reinterpret_cast<const uint8_t*>(arg->seq_addr);
  auto res = reinterpret_cast<result_t*>(arg->result_addr) + p;
  const uint8_t* qs = seq + pr.q_off;
  const uint8_t* ts = seq + pr.t_off;
  int32_t qlen = pr.qlen, tlen = pr.tlen;
  int32_t w = arg->w < 0 ? (tlen > qlen ? tlen : qlen) : arg->w;

  int32_t* s    = LMEM ? reinterpret_cast<int32_t*>(__local_mem())
                       : reinterpret_cast<int32_t*>(arg->scratch_addr) + pr.scratch_off;
  edge_t*  rows = reinterpret_cast<edge_t*>(s);
  edge_t*  cols = rows + tlen; // reversed, so t and the column index both ascend
  int32_t* diag = s + tlen + qlen;
  int32_t* red  = diag + tlen + qlen;

  for (int32_t t = lane; t < tlen; t += nt) {
    init_edge(rows[t], ds, t, t <= w, ts[t]);
  }
  for (int32_t q = lane; q < qlen; q += nt) {
    init_edge(cols[qlen - 1 - q], ds, q, q < w, qs[q]);
  }
  // Score before the first cell of each diagonal k = t - q + qlen - 1. Even and
  // odd k alternate between anti-diagonals, so each gets a contiguous half.
  int32_t half = (qlen + tlen) / 2;
  for (int32_t k = lane; k < qlen + tlen - 1; k += nt) {
    int32_t d = k - (qlen - 1);
    int32_t gap = iabs(d);
    int32_t h = gap == 0 ? 0 : -(ds.gapo + ds.gape * gap);
    diag[(k & 1) * half + (k >> 1)] = pack_score(h, (d > 0 ? d : 0) - 1);
  }
  __syncthreads();

  int32_t best_h = 0, best_t = -1, best_q = -1;

  for (int32_t r = 0; r <= qlen + tlen - 2; ++r) {
    int32_t st = r - qlen + 1 > 0 ? r - qlen + 1 : 0;
    int32_t en = r < tlen - 1 ? r : tlen - 1;
    int32_t band_st = (r - w + 1) >> 1;
    int32_t band_en = (r + w) >> 1;
    st = st > band_st ? st : band_st;
    en = en < band_en ? en : band_en;

    int32_t shift = qlen - 1 - r;
    edge_t*  col = cols + shift;
    int32_t* dk  = diag + (shift & 1) * half + (shift >> 1);

    int32_t top = INT32_MIN;
    for (int32_t t = st + lane; t <= en; t += nt) {
      edge_t& re = rows[t];
      edge_t& ce = col[t];
      int32_t b = re.sum, u = re.diff;
      int32_t a = ce.sum, v = ce.diff;
      int32_t z = diff_z(ds, re.base == ce.base, a, b);
      int32_t un = z - v, vn = z - u;
      re.sum  = ADD_MAX(b, ds.gapo - v, un);
      re.diff = un;
      ce.sum  = ADD_MAX(a, ds.gapo - u, vn);
      ce.diff = vn;
      int32_t k = dk[t] + ((z - 2 * ds.qe) << 16) - 1;
      dk[t] = k;
      top = ADD_MAX(k, 0, top);
    }
    // Anti-diagonals ascend, so the first to reach a score keeps it.
    if (top > best_h << 16) {
      best_h = packed_h(top);
      best_t = pack_score(best_h, 0) - top;
      best_q = r - best_t;
    }
    __syncthreads();
  }

  red[3 * lane + 0] = best_h;
  red[3 * lane + 1] = best_t;
  red[3 * lane + 2] = best_q;
  __syncthreads();

  if (lane == 0) {
    int32_t mh = 0, mt = -1, mq = -1;
    for (int32_t l = 0; l < nt; ++l) {
      int32_t h = red[3 * l], t = red[3 * l + 1], q = red[3 * l + 2];
      if (h <= 0) {
        continue;
      }
      if (h > mh || (h == mh && (t + q < mt + mq || (t + q == mt + mq && t < mt)))) {
        mh = h;
        mt = t;
        mq = q;
      }
    }
    int32_t k = tlen - 1;
    res->score = iabs(tlen - qlen) <= w ? packed_h(diag[(k & 1) * half + (k >> 1)]) : KSW2_NEG_INF;
    res->max   = mh;
    res->max_t = mt;
    res->max_q = mq;
  }
}

// One thread per pair, row by row. Only the columns' edges live in memory; the
// row's edge and the score stay in registers.
static void align_thread_diff(const kernel_arg_t* arg, const diff_scoring_t& ds) {
  uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= arg->num_pairs) {
    return;
  }
  const pair_t pr = reinterpret_cast<const pair_t*>(arg->pairs_addr)[p];
  auto seq = reinterpret_cast<const uint8_t*>(arg->seq_addr);
  auto res = reinterpret_cast<result_t*>(arg->result_addr) + p;
  const uint8_t* qs = seq + pr.q_off;
  const uint8_t* ts = seq + pr.t_off;
  int32_t qlen = pr.qlen, tlen = pr.tlen;
  int32_t w = arg->w < 0 ? (tlen > qlen ? tlen : qlen) : arg->w;

  edge_t* cols = reinterpret_cast<edge_t*>(
      reinterpret_cast<int32_t*>(arg->scratch_addr) + pr.scratch_off);
  for (int32_t q = 0; q < qlen; ++q) {
    init_edge(cols[q], ds, q, q < w, qs[q]);
  }

  int32_t best = 0, best_t = -1;
  int32_t first_h = 0; // score of the row's first cell
  int32_t h = KSW2_NEG_INF;
  for (int32_t t = 0; t < tlen; ++t) {
    int32_t st = t - w > 0 ? t - w : 0;
    int32_t en = t + w < qlen - 1 ? t + w : qlen - 1;
    if (st > en) {
      break;
    }
    // Score left of the first cell: the boundary column, or past the band edge
    // a stand-in that makes the first step land on the diagonal's score.
    int32_t b, u, left_h;
    if (t <= w) {
      b = u = t == 0 ? 0 : ds.gapo;
      left_h = -(ds.gapo + ds.gape * (t + 1));
    } else {
      b = EDGE_NONE;
      u = ds.qe;
      left_h = first_h;
    }
    uint8_t tb = ts[t];
    int32_t k = pack_score(left_h, t + st - 1);
    int32_t top = INT32_MIN;
    for (edge_t *ce = cols + st, *end = cols + en; ce <= end; ++ce) {
      int32_t a = ce->sum, v = ce->diff;
      int32_t z = diff_z(ds, tb == ce->base, a, b);
      int32_t un = z - v, vn = z - u;
      ce->sum  = ADD_MAX(a, ds.gapo - u, vn);
      ce->diff = vn;
      b = ADD_MAX(b, ds.gapo - v, un);
      u = un;
      k += ((vn - ds.qe) << 16) - 1;
      top = ADD_MAX(k, 0, top);
    }
    first_h = left_h + cols[st].diff - ds.qe;
    h = packed_h(k);
    // Packed by t + q; rows ascend, so equal entries keep the smaller t.
    if (top > best) {
      best = top;
      best_t = t;
    }
  }

  int32_t best_h = best > 0 ? packed_h(best) : 0;
  res->score = iabs(tlen - qlen) <= w ? h : KSW2_NEG_INF;
  res->max   = best_h;
  res->max_t = best_t;
  res->max_q = best_h > 0 ? pack_score(best_h, 0) - best - best_t : -1;
}

static inline diff_scoring_t make_diff_scoring(const kernel_arg_t* arg) {
  diff_scoring_t ds;
  ds.gapo     = arg->gapo;
  ds.gape     = arg->gape;
  ds.qe       = arg->gapo + arg->gape;
  ds.match    = arg->match + 2 * ds.qe;
  ds.mismatch = 2 * ds.qe - arg->mismatch;
  return ds;
}

__kernel void kernel_diff(kernel_arg_t* __UNIFORM__ arg) {
  diff_scoring_t ds = make_diff_scoring(arg);
  if (arg->mode == KSW2_MODE_DIAG_DIFF) {
    align_diag_diff<false>(arg, ds);
  } else {
    align_thread_diff(arg, ds);
  }
}

__kernel void kernel_diff_lmem(kernel_arg_t* __UNIFORM__ arg) {
  align_diag_diff<true>(arg, make_diff_scoring(arg));
}

// The same recurrence with two cells per register, as the paper does with DPX.
// Every half stays in [0, 0x7fff], so plain 32-bit adds and subtracts never
// carry between halves.
#define PACK2(x)    ((uint32_t)(x) * 0x10001u)
#define PACK_H_BIAS 0x4000
#define PACK_H_NONE 0x0100 // loses every max, with room to be stepped below

#ifdef VX_CFG_EXT_ADDMAX_ENABLE
#define PACK_ADD_MAX(a, b, c) ((uint32_t)vx_addmax_s16x2((a), (b), (c)))
#else
static inline uint32_t pack_max(uint32_t a, uint32_t b) {
  uint32_t ge = (((a | 0x80008000u) - b) >> 15) & 0x00010001u;
  return b ^ ((a ^ b) & ((ge << 16) - ge));
}
#define PACK_ADD_MAX(a, b, c) pack_max((a) + (b), (c))
#endif

// Two codes differ by an XOR of 6 to 13, so match - (x ^ y), floored at the
// mismatch score, is the substitution score. Holds for match + mismatch <= 6.
static inline uint32_t base_code(uint32_t base) { return (0xdb60u >> (4 * base)) & 15; }

// One warp per pair. Rows (t, t+1) with t even share a register. Column edges
// are stored at the row that reads them next, in alternating buffers.
template <bool BANDED>
static void align_diag_pack(const kernel_arg_t* __UNIFORM__ arg) {
  uint32_t p = blockIdx.x;
  if (p >= arg->num_pairs) {
    return;
  }
  int32_t lane = threadIdx.x;
  int32_t __UNIFORM__ nt = blockDim.x;

  const pair_t pr = reinterpret_cast<const pair_t*>(arg->pairs_addr)[p];
  auto seq = reinterpret_cast<const uint8_t*>(arg->seq_addr);
  auto res = reinterpret_cast<result_t*>(arg->result_addr) + p;
  const uint8_t* qs = seq + pr.q_off;
  const uint8_t* ts = seq + pr.t_off;
  int32_t __UNIFORM__ qlen = pr.qlen;
  int32_t __UNIFORM__ tlen = pr.tlen;
  int32_t __UNIFORM__ w = arg->w;

  int32_t gapo = arg->gapo, gape = arg->gape, qe = gapo + gape;
  uint32_t match2 = PACK2(arg->match + 2 * qe);
  uint32_t mis2   = PACK2(2 * qe - arg->mismatch);
  uint32_t gapo2  = PACK2(gapo);
  uint32_t qe2    = PACK2(qe);

  int32_t nrows  = ksw2_pack_rows(tlen);
  int32_t qwords = ksw2_pack_query_words(qlen);
  uint32_t* s = reinterpret_cast<uint32_t*>(arg->scratch_addr) + pr.scratch_off;
  auto rows  = reinterpret_cast<pack_rows_t*>(s);
  auto query = s + nrows * (sizeof(pack_rows_t) / 4);
  auto found = reinterpret_cast<int32_t*>(query + 2 * qwords);

  for (int32_t i = lane; i < nrows; i += nt) {
    pack_rows_t& rw = rows[i];
    uint32_t lo = 2 * i < tlen ? base_code(ts[2 * i]) : 0;
    uint32_t hi = 2 * i + 1 < tlen ? base_code(ts[2 * i + 1]) : 0;
    rw.b = rw.u = 0;
    rw.h[0] = rw.h[1] = rw.h[2] = rw.h[3] = PACK2(PACK_H_NONE);
    rw.base = lo | (hi << 16);
    rw.col[0][0] = rw.col[0][1] = rw.col[1][0] = rw.col[1][1] = 0;
  }
  // Reversed query. Copy k starts k halfwords later, so the pair of columns
  // facing rows (t, t+1) is word-aligned in one of the two copies.
  for (int32_t i = lane; i < 2 * qwords; i += nt) {
    query[i] = 0;
  }
  __syncthreads();
  for (int32_t c = lane; c < qlen; c += nt) {
    uint16_t code = base_code(qs[qlen - 1 - c]);
    reinterpret_cast<uint16_t*>(query)[c + 2] = code;
    reinterpret_cast<uint16_t*>(query + qwords)[c + 3] = code;
  }

  uint32_t best = PACK_H_BIAS;
  int32_t best_r = -1, best_t = INT32_MAX;
  int32_t best_first = 0, best_last = -1;
  bool searching = false;
  int32_t last_en = -1;

  // Smallest row on this lane holding the best score of anti-diagonal best_r.
  auto find_best = [&]() {
    for (int32_t i = best_first; i <= best_last; i += nt) {
      uint32_t h = rows[i].h[best_r & 3];
      if ((h & 0xffff) == best || (h >> 16) == best) {
        int32_t t = 2 * i + ((h & 0xffff) != best);
        best_t = t < best_t ? t : best_t;
        break;
      }
    }
  };

  for (int32_t r = 0; r <= qlen + tlen - 2; ++r) {
    int32_t st = r - qlen + 1 > 0 ? r - qlen + 1 : 0;
    int32_t en = r < tlen - 1 ? r : tlen - 1;
    if (BANDED) {
      int32_t band_st = (r - w + 1) >> 1;
      int32_t band_en = (r + w) >> 1;
      st = st > band_st ? st : band_st;
      en = en < band_en ? en : band_en;
    }
    int32_t odd = r & 1;
    int32_t h_in = (r - 1) & 3, h_out = r & 3;

    if (lane == 0) {
      int32_t d = r == 0 ? 0 : gapo;
      // A row's first cell: open the left boundary, or at the band edge start
      // from the diagonal's score with no gap to extend.
      if (BANDED ? en != last_en : en == r) {
        auto half = [&](uint32_t& x) -> uint16_t& {
          return reinterpret_cast<uint16_t*>(&x)[en & 1];
        };
        pack_rows_t& rw = rows[en >> 1];
        if (!BANDED || en == r) {
          half(rw.b) = half(rw.u) = d;
          half(rw.h[h_in]) = PACK_H_BIAS - (gapo + gape * (r + 1));
        } else {
          // Row en-1 was last at this column; step back to the one before it.
          uint32_t up_h = reinterpret_cast<uint16_t*>(&rows[(en - 1) >> 1].h[h_in])[(en - 1) & 1];
          half(rw.b) = 0;
          half(rw.u) = qe;
          half(rw.h[h_in]) = up_h - half(rw.col[odd][1]) + qe;
        }
      }
      // A column's first cell, likewise. Without a band only row 0 has one.
      if (!BANDED) {
        auto col = rows[0].col[odd];
        *reinterpret_cast<uint16_t*>(&col[0]) = d;
        *reinterpret_cast<uint16_t*>(&col[1]) = d;
      } else if (st == 0 || 2 * st - r == -w) {
        auto col = rows[st >> 1].col[odd];
        reinterpret_cast<uint16_t*>(&col[0])[st & 1] = st == 0 && r < w ? d : 0;
        reinterpret_cast<uint16_t*>(&col[1])[st & 1] = st == 0 ? d : 0;
      }
      // Row st-1 is finished but shares a register with st: keep it out of the
      // max. If it holds the best score, it is the smallest t that does.
      if (st & 1) {
        uint16_t& h = *reinterpret_cast<uint16_t*>(&rows[st >> 1].h[h_in]);
        if (searching && best_r == r - 1 && h == best) {
          best_t = st - 1;
        }
        h = PACK_H_NONE;
      }
    }
    last_en = en;
    __syncthreads();

    int32_t shift = qlen - 1 - r;
    int32_t copy  = shift & 1;
    auto qw = reinterpret_cast<const uint32_t*>(
        reinterpret_cast<const uint16_t*>(query + copy * qwords) + shift + 2 + copy);
    int32_t first = (st >> 1) + lane, last = en >> 1;

    uint32_t top = 0;
    for (int32_t i = first; i <= last; i += nt) {
      pack_rows_t& rw = rows[i];
      uint32_t b = rw.b, u = rw.u;
      uint32_t a = rw.col[odd][0], v = rw.col[odd][1];
      uint32_t sub = PACK_ADD_MAX(match2 - (rw.base ^ qw[i]), 0, mis2);
      uint32_t z = PACK_ADD_MAX(a, 0, PACK_ADD_MAX(b, 0, sub));
      uint32_t vn = z - u;
      uint32_t an = PACK_ADD_MAX(a, gapo2, z) - u;
      rw.u = z - v;
      rw.b = PACK_ADD_MAX(b, gapo2, z) - v;
      uint32_t h = rw.h[h_in] + vn - qe2;
      rw.h[h_out] = h;
      top = PACK_ADD_MAX(h, 0, top);
      // The next reader of cell t's column is row t+1.
      uint32_t* next = rw.col[odd ^ 1];
      uint32_t* over = rows[i + 1].col[odd ^ 1];
      reinterpret_cast<uint16_t*>(&next[0])[1] = an;
      reinterpret_cast<uint16_t*>(&next[1])[1] = vn;
      reinterpret_cast<uint16_t*>(&over[0])[0] = an >> 16;
      reinterpret_cast<uint16_t*>(&over[1])[0] = vn >> 16;
    }

    // While matches extend the alignment the best score moves every other
    // anti-diagonal, so look for its row only once it has stood for two.
    uint32_t warp = (top & 0xffff) > (top >> 16) ? (top & 0xffff) : (top >> 16);
    if (vx_vote_any(warp > best)) {
      for (int32_t b = 1; b < nt; b <<= 1) {
        uint32_t other = vx_shfl_bfly(warp, b, nt - 1, 0);
        warp = warp > other ? warp : other;
      }
      best = warp;
      best_r = r;
      best_t = INT32_MAX;
      best_first = first;
      best_last = last;
      searching = true;
    } else if (searching && r - best_r >= 2) {
      find_best();
      searching = false;
    }
  }
  if (searching) {
    find_best();
  }

  found[lane] = best_t;
  __syncthreads();

  if (lane == 0) {
    int32_t t = INT32_MAX;
    for (int32_t l = 0; l < nt; ++l) {
      t = found[l] < t ? found[l] : t;
    }
    int32_t h = reinterpret_cast<uint16_t*>(&rows[(tlen - 1) >> 1].h[(qlen + tlen - 2) & 3])[(tlen - 1) & 1];
    res->score = !BANDED || iabs(tlen - qlen) <= w ? h - PACK_H_BIAS : KSW2_NEG_INF;
    res->max   = best - PACK_H_BIAS;
    res->max_t = best_r < 0 ? -1 : t;
    res->max_q = best_r < 0 ? -1 : best_r - t;
  }
}

__kernel void kernel_pack(kernel_arg_t* __UNIFORM__ arg) {
  if (arg->w < 0) {
    align_diag_pack<false>(arg);
  } else {
    align_diag_pack<true>(arg);
  }
}
