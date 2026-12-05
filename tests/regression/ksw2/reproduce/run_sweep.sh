#!/bin/bash
# Runs the ksw2 measurement suites on SimX (and rtlsim for "unit") and writes
# one log per run. Finished runs are skipped, so an interrupted suite resumes.
#
#   run_sweep.sh [-b build_dir] [-o out_dir] [-j parallel_jobs] <suite>
#
# Suites: quick, subset, fullset, memory, unit (see README.md).
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
BUILD=$REPO/build32
OUT=$PWD/ksw2_results
JOBS=3
while getopts "b:o:j:" c; do
  case $c in
    b) BUILD=$(cd "$OPTARG" && pwd) ;;
    o) OUT=$OPTARG ;;
    j) JOBS=$OPTARG ;;
    *) exit 2 ;;
  esac
done
shift $((OPTIND - 1))
SUITE=${1:-}
[ -x "$BUILD/ci/blackbox.sh" ] || { echo "no configured build in $BUILD (run ../configure there)"; exit 1; }
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
GOLD=$OUT/golden

MODES="diag thread diag-diff thread-diff diag-pack diag-diff-lmem"
DIFF_MODES="diag-diff thread-diff diag-pack"
SUBSET="synth_L128 phix_L150 synth_L64 edge"

# cfg: 1c = 1 core x 4 warps x 4 threads (default); 4c = 4 cores x 8 warps x 8
# threads, with every set launched 4 times over (-r 4) so the four cores get
# even work. ext: on builds the kernels with vx_addmax.
run() { # cfg ext mode band set perf
  local cfg=$1 ext=$2 mode=$3 band=$4 set=$5 perf=$6 cf="" topo="" pf=""
  local args="-m $mode -s $set"
  local log=$OUT/${cfg}_${ext}_${mode}_w${band}_${set}_p${perf}.log
  grep -qs WALL_SECONDS "$log" && return 0
  [ "$ext" = on ] && cf="-DVX_CFG_EXT_ADDMAX_ENABLE"
  [ "$cfg" = 4c ] && { cf="$cf -DSIMX_MT=4"; topo="--cores=4 --warps=8 --threads=8"; args="$args -r 4"; }
  [ "$band" != full ] && args="$args -w $band -g $GOLD/golden_w$band.txt"
  [ "$perf" != 0 ] && pf="--perf=$perf"
  local t0
  t0=$(date +%s)
  (cd "$BUILD" && CONFIGS="$cf" ./ci/blackbox.sh --driver=simx --app=ksw2 $topo $pf --nohup --args="$args") > "$log" 2>&1
  local rc=$?
  echo "WALL_SECONDS=$(( $(date +%s) - t0 )) RC=$rc" >> "$log"
}
export -f run
export OUT GOLD BUILD

jobs_quick() {
  for mode in $MODES; do for ext in off on; do echo "1c $ext $mode full edge 1"; done; done
}
jobs_subset() {
  for cfg in 1c 4c; do for band in full 32 128; do for mode in $MODES; do for ext in off on; do
    for set in $SUBSET; do echo "$cfg $ext $mode $band $set 1"; done; done; done; done; done
}
jobs_fullset() {
  for set in synth_L1024 synth_L512 synth_L256 phix_L250; do
    for mode in $DIFF_MODES; do for ext in off on; do echo "1c $ext $mode full $set 0"; done; done; done
}
jobs_memory() {
  for cfg in 1c 4c; do for mode in diag-diff thread-diff diag-pack diag-diff-lmem; do for ext in off on; do
    for p in 4 7; do echo "$cfg $ext $mode full synth_L64 $p"; done; done; done; done
}

case $SUITE in
  quick|subset|fullset|memory)
    if [ "$SUITE" = subset ]; then "$HERE/golden_bands.sh" "$GOLD" || exit 1; fi
    "jobs_$SUITE" | xargs -P "$JOBS" -L 1 bash -c 'run $0 $1 $2 $3 $4 $5'
    ;;
  unit)
    # vx_addmax unit test on both simulators, and ksw2 parity (SimX vs rtlsim).
    cd "$BUILD" || exit 1
    for d in simx rtlsim; do
      CONFIGS="-DVX_CFG_EXT_ADDMAX_ENABLE" ./ci/blackbox.sh --driver=$d --app=addmax > "$OUT/unit_addmax_$d.log" 2>&1
      CONFIGS="-DVX_CFG_EXT_ADDMAX_ENABLE" ./ci/blackbox.sh --driver=$d --app=ksw2 --args="-m diag-pack -s synth_L64" > "$OUT/unit_ksw2_diag-pack_$d.log" 2>&1
    done
    ;;
  *)
    echo "usage: $0 [-b build_dir] [-o out_dir] [-j jobs] quick|subset|fullset|memory|unit"
    exit 2
    ;;
esac
echo "logs in $OUT; summarize with: python3 $HERE/summarize.py $OUT"
