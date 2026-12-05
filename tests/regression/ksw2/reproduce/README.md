# Reproducing the ksw2 results

The `ksw2` app aligns DNA read pairs on Vortex with a KSW2-style affine-gap
(Gotoh) recurrence and checks every result against a host reference
(`ref/data/golden.txt`, produced by KSW2's SSE and scalar code and our scalar
Gotoh, which agree on all 317 pairs). It has six kernels and an optional
custom instruction, `vx_addmax` (per lane `max(rs1 + rs2, rs3)`, custom-1
`funct3 = 1`, R4; lane format 1x32 / 2x16 / 4x8 in `funct2`).

| `-m` | Mapping | Scores |
|---|---|---|
| `diag` | one warp per pair, anti-diagonal wavefront | 32-bit H/E/F in global memory |
| `thread` | one thread per pair, row by row | 32-bit H/E in global memory |
| `diag-diff` | as `diag` | 8-bit score differences (difference recurrence) |
| `thread-diff` | as `thread` | 8-bit score differences |
| `diag-pack` | as `diag` | two 16-bit cells per register (`vx_addmax_s16x2`) |
| `diag-diff-lmem` | as `diag-diff` | per-pair state in local memory (pairs up to ~1,000 bp) |

Building with `CONFIGS=-DVX_CFG_EXT_ADDMAX_ENABLE` turns on the instruction in
the simulator and RTL and makes the kernels use it; without it they use plain
C, and the host refuses to run an instruction-using kernel on a device
without the extension.

## 1. Build

Follow `docs/install_vortex.md` for prerequisites. From the repository root:

```bash
git submodule update --init --recursive
mkdir -p build32 && cd build32
../configure --xlen=32 --tooldir=$HOME/tools   # any empty or existing toolchain directory
./ci/toolchain_install.sh                       # first time only
make -s
```

All commands below run from `build32/`.

## 2. Single runs

```bash
# one kernel, one pair set (edge, synth_L64, synth_L128, synth_L256, synth_L512,
# synth_L1024, phix_L150, phix_L250); prints cells, cycles and PASSED/FAILED
./ci/blackbox.sh --driver=simx --app=ksw2 --args="-m diag-diff -s synth_L64"

# the same with vx_addmax
CONFIGS="-DVX_CFG_EXT_ADDMAX_ENABLE" ./ci/blackbox.sh --driver=simx --app=ksw2 \
    --args="-m diag-pack -s synth_L64"

# 4 cores x 8 warps x 8 threads; -r 4 repeats the set so the cores get even work
CONFIGS="-DSIMX_MT=4 -DVX_CFG_EXT_ADDMAX_ENABLE" ./ci/blackbox.sh --driver=simx --app=ksw2 \
    --cores=4 --warps=8 --threads=8 --args="-m diag-diff -s synth_L128 -r 4"

# RTL simulation (Verilator), and the instruction's unit test
CONFIGS="-DVX_CFG_EXT_ADDMAX_ENABLE" ./ci/blackbox.sh --driver=rtlsim --app=ksw2 --args="-m diag-pack -s synth_L64"
CONFIGS="-DVX_CFG_EXT_ADDMAX_ENABLE" ./ci/blackbox.sh --driver=rtlsim --app=addmax
```

Add `--perf=1` for core counters (stalls, IPC), `--perf=4` for the data
cache and `--perf=7` for memory and local memory. `-w N` applies a band and
needs a golden file for that band (`-g`, see `golden_bands.sh`).

## 3. Suites

`reproduce/run_sweep.sh [-b build_dir] [-o out_dir] [-j parallel_jobs] <suite>`
writes one log per run into `out_dir` (default `./ksw2_results`) and skips runs
that already finished, so an interrupted suite can be restarted. Then:

```bash
python3 ../tests/regression/ksw2/reproduce/summarize.py <out_dir> --csv results.csv
```

prints how many runs matched golden and a cells-per-cycle table (with GCUPS at
300 MHz) over the measurement subset (edge, synth_L64, synth_L128, phix_L150;
1,397,277 cells).

| Suite | What | Runs | Time, 3 jobs* |
|---|---|---|---|
| `quick` | edge set, all kernels, with and without `vx_addmax` | 12 | ~5 min |
| `subset` | measurement subset, all kernels x instruction off/on x bands {full, 32, 128} x {1c, 4c} | 288 | ~8 h |
| `fullset` | correctness on L256-L1024 and phix_L250, difference kernels, 1c | 24 | ~4 h |
| `memory` | `--perf=4/7` on synth_L64 | 32 | ~1 h |
| `unit` | `vx_addmax` unit test and a ksw2 run on SimX and rtlsim | 4 | ~10 min |

\* SimX simulates about 185K cycles per second per job on our 8-core machine.

Example: `../tests/regression/ksw2/reproduce/run_sweep.sh -j 3 -o ~/ksw2_subset subset`

## 4. Expected results (1c/4w/4t, measurement subset, full band)

| Kernel | Without `vx_addmax` | With `vx_addmax` |
|---|---|---|
| `diag` | 0.0089 cells/cycle | 0.0094 |
| `thread` | 0.0184 | 0.0221 |
| `diag-diff` | 0.0280 | 0.0387 |
| `thread-diff` | 0.0348 | 0.0541 |
| `diag-pack` | 0.0238 | 0.0426 |

SimX and rtlsim retire the same instructions for every kernel we compared, with
cycles within 0.1%.

## 5. Hardware cost of `vx_addmax`

Logic depth and area of the core with and without the instruction (Beacon;
needs CIRCT and foldsim in the toolchain and Python `pyslang` 11 or 12, e.g. in
a virtualenv passed as `RAM_FOLD_PYTHON`):

```bash
export TOOLDIR=$HOME/tools RAM_FOLD_PYTHON=/path/to/venv/bin/python
python3 ci/logic_gate.py -b core -j 1 --build-dir build32_beacon_off
python3 ci/logic_gate.py -b core -j 1 --configs="-DVX_CFG_EXT_ADDMAX_ENABLE" \
    --build-dir build32_beacon_on --against build32_beacon_off
```

Expected: deepest path 15 levels in both, no register deeper, LUTs +0.7%.

## 6. Reference data

`ref/make_golden.sh` regenerates `ref/data/pairs.txt` (seeded) and
`ref/data/golden.txt` bit-identically and checks the banded recurrence
against KSW2 at bands 16-128. `reproduce/golden_bands.sh <dir>` writes the
banded golden files used by the `subset` suite.
