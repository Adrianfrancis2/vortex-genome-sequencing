#ifndef _COMMON_H_
#define _COMMON_H_

#include <stdint.h>

#define KSW2_NEG_INF (-0x40000000)

#define KSW2_MODE_DIAG   0 // one alignment per warp, anti-diagonal wavefront
#define KSW2_MODE_THREAD 1 // one alignment per thread, row by row

// The same two mappings with the difference recurrence (kernel_diff).
#define KSW2_MODE_DIAG_DIFF   2
#define KSW2_MODE_THREAD_DIFF 3
#define KSW2_MODE_DIAG_PACK   4 // diag-diff with two 16-bit cells per register
#define KSW2_MODE_DIAG_DIFF_LMEM 5 // diag-diff with its per-pair state in local memory

// kernel_diff packs a score and a position into 32 bits, 16 bits each.
#define KSW2_DIFF_MAX_LEN 16000 // qlen + tlen
// kernel_pack keeps biased scores in 15 bits.
#define KSW2_PACK_MAX_LEN 8000

// Sequences are bytes 0..3 (ACGT). Scratch offsets count int32 words.
typedef struct {
  uint32_t q_off, t_off;
  uint32_t qlen, tlen;
  uint32_t scratch_off;
} pair_t;

typedef struct {
  int32_t score;        // global score, H at (tlen-1, qlen-1)
  int32_t max;          // best extension score, 0 if no cell is positive
  int32_t max_q, max_t; // its cell, -1 when max is 0
} result_t;

typedef struct {
  uint64_t pairs_addr;
  uint64_t seq_addr;
  uint64_t scratch_addr;
  uint64_t result_addr;
  uint32_t num_pairs;
  uint32_t mode;
  int32_t  w;           // band width, < 0 for none
  int32_t  match, mismatch, gapo, gape;
} kernel_arg_t;

// Scratch words per pair. Diag: H for anti-diagonals r-2, r-1, r and E, F for
// r-1, r (7 vectors of tlen), plus (h, t, q) per lane for the max reduction.
// Thread: H and E for the previous and current row (4 vectors of qlen + 1).
static inline uint32_t ksw2_scratch_words(uint32_t qlen, uint32_t tlen, uint32_t num_lanes) {
  uint32_t diag = 7 * tlen + 3 * num_lanes;
  uint32_t row  = 4 * (qlen + 1);
  return diag > row ? diag : row;
}

// Score differences at the edge of the computed region, one per row (target
// position) and one per column (query position), with the base found there.
typedef struct {
  int8_t  sum;  // gap state plus diff: what opening or extending a gap offers
  int8_t  diff; // score step across the edge, biased by gapo + gape
  uint8_t base;
  uint8_t pad;
} edge_t;

// Scratch words per pair for kernel_diff. Diag: an edge per row and column, a
// score per diagonal, and (h, t, q) per lane. Thread: an edge per column.
static inline uint32_t ksw2_diff_scratch_words(uint32_t qlen, uint32_t tlen, uint32_t num_lanes) {
  return 2 * (qlen + tlen) + 3 * num_lanes;
}

// State of two adjacent rows in kernel_pack, one row per 16-bit half.
typedef struct {
  uint32_t b, u;      // row edge, as edge_t's sum and diff
  uint32_t base;
  uint32_t pad;
  uint32_t h[4];      // scores on the last four anti-diagonals
  uint32_t col[2][2]; // column edges (a, v) for even and odd anti-diagonals
} pack_rows_t;

// Scratch words per pair for kernel_pack: the rows and one to spill into, two
// copies of the reversed query as halfwords, and a position per lane.
static inline uint32_t ksw2_pack_rows(uint32_t tlen) { return tlen / 2 + 2; }
static inline uint32_t ksw2_pack_query_words(uint32_t qlen) { return qlen / 2 + 4; }
static inline uint32_t ksw2_pack_scratch_words(uint32_t qlen, uint32_t tlen, uint32_t num_lanes) {
  return ksw2_pack_rows(tlen) * (sizeof(pack_rows_t) / 4) + 2 * ksw2_pack_query_words(qlen) + num_lanes;
}

#endif
