#!/usr/bin/env python3
"""Summarize run_sweep.sh logs: one CSV row per run, plus a table of cells per
cycle over the measurement subset for each configuration, kernel and band.

    summarize.py <log_dir> [--clock-mhz 300] [--csv out.csv]
"""
import argparse
import csv
import os
import re
import sys
from collections import defaultdict

NAME = re.compile(r"^(1c|4c)_(on|off)_([a-z-]+)_w(full|\d+)_(\w+?)_p(\d)\.log$")
SUBSET = ["edge", "synth_L64", "synth_L128", "phix_L150"]


def parse(path):
    text = open(path, errors="replace").read()
    perf = re.search(r"PERF: instrs=(\d+), cycles=(\d+)", text)
    cells = re.search(r"cells=(\d+)", text)
    return {
        "cells": int(cells.group(1)) if cells else 0,
        "instrs": int(perf.group(1)) if perf else 0,
        "cycles": int(perf.group(2)) if perf else 0,
        "pass": "PASSED!" in text,
        "finished": "WALL_SECONDS" in text,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir")
    ap.add_argument("--clock-mhz", type=float, default=300.0)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    rows = []
    for f in sorted(os.listdir(a.log_dir)):
        m = NAME.match(f)
        if not m:
            continue
        cfg, ext, mode, band, set_, perf = m.groups()
        r = parse(os.path.join(a.log_dir, f))
        rows.append(dict(config=cfg, addmax=ext, mode=mode, band=band, set=set_, perf=int(perf), **r))

    out = open(a.csv, "w", newline="") if a.csv else sys.stdout
    w = csv.writer(out)
    w.writerow(["config", "addmax", "mode", "band", "set", "perf", "cells", "instrs", "cycles",
                "cupc", "gcups", "warp_instr_per_cell", "pass"])
    for r in rows:
        cupc = r["cells"] / r["cycles"] if r["cycles"] else 0
        w.writerow([r["config"], r["addmax"], r["mode"], r["band"], r["set"], r["perf"], r["cells"],
                    r["instrs"], r["cycles"], f"{cupc:.5f}", f"{cupc * a.clock_mhz / 1000:.4f}",
                    f"{r['instrs'] / r['cells']:.2f}" if r["cells"] else "", r["pass"]])
    if a.csv:
        out.close()

    bad = [r for r in rows if r["finished"] and not r["pass"]]
    pending = [r for r in rows if not r["finished"]]
    print(f"\n{len(rows)} runs, {len(bad)} not matching golden, {len(pending)} unfinished", file=sys.stderr)

    agg = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        if r["set"] in SUBSET and r["perf"] in (0, 1) and r["pass"]:
            k = (r["config"], r["mode"], r["band"], r["addmax"])
            agg[k][0] += r["cells"]
            agg[k][1] += r["cycles"]
            agg[k][2] += 1
    if agg:
        print(f"\nMeasurement subset, cells/cycle (GCUPS at {a.clock_mhz:g} MHz); only complete subsets:",
              file=sys.stderr)
        for k in sorted(agg):
            cells, cycles, n = agg[k]
            if n == len(SUBSET):
                cupc = cells / cycles
                print(f"  {k[0]} {k[1]:15} w={k[2]:5} addmax={k[3]:3}  {cupc:.4f}  ({cupc * a.clock_mhz / 1000:.4f} GCUPS)",
                      file=sys.stderr)


if __name__ == "__main__":
    main()
