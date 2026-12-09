#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Aggregate the per-rank send-side routing stats into true receive counts.

With ``DG_MEGA_CFG_LOG=1 DG_MEGA_CFG_RECV_STATS=1`` every rank appends one line
per launch to its own ``megamoe_cfg_rank<R>.log``::

    [cfg] rank=R send_rows=TOTAL send_to=[n0,n1,...,n{N-1}]

``n_d`` is the number of routed rows rank R sends to rank d: one row is one
(token, topk) slot, so two slots of the same token pointing at two experts of
one rank count twice -- exactly the rows dispatch/pull moves.  Self traffic
(``d == R``) is included.

The rows rank d actually RECEIVES are the column sum over all senders
(including d itself), so summing the eight per-rank lines gives the exact
receive count for any routing distribution, balanced or skewed.

usage:
  python3 op_test/mega_moe_recv_stats.py megamoe_cfg_rank*.log
  python3 op_test/mega_moe_recv_stats.py --calls 20 --csv recv.csv /path/to/logdir
  python3 op_test/mega_moe_recv_stats.py -v megamoe_cfg_rank*.log   # dump matrices
"""
import argparse
import glob
import os
import re
import sys

LINE = re.compile(r"\[cfg\] rank=(\d+) send_rows=(\d+) send_to=\[([0-9,]*)\]")

def _collect(paths):
    """rank -> [(send_total, [rows per dst]), ...] in file order."""
    per_rank, files_of_rank = {}, {}
    for path in paths:
        hits = 0
        with open(path, errors="replace") as fh:
            for line in fh:
                m = LINE.search(line)
                if not m:
                    continue
                rank = int(m.group(1))
                total = int(m.group(2))
                vec = [int(v) for v in m.group(3).split(",") if v != ""]
                per_rank.setdefault(rank, []).append((total, vec))
                files_of_rank.setdefault(rank, set()).add(os.path.basename(path))
                hits += 1
        if hits == 0:
            print("warning: no send_to lines in %s" % path, file=sys.stderr)
    for rank, fs in files_of_rank.items():
        if len(fs) > 1:
            print("warning: rank %d appears in %s; call order is ambiguous"
                  % (rank, sorted(fs)), file=sys.stderr)
    return per_rank

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", help="cfg logs or directories")
    ap.add_argument("--calls", type=int, default=0, help="only the first N calls")
    ap.add_argument("--csv", default="", help="write call,rank,recv_rows,send_rows")
    ap.add_argument("-v", "--verbose", action="store_true", help="dump send matrices")
    a = ap.parse_args()

    paths = []
    for p in a.paths:
        if os.path.isdir(p):
            paths.extend(sorted(glob.glob(os.path.join(p, "megamoe_cfg_rank*.log"))))
        else:
            paths.extend(sorted(glob.glob(p)) or [p])
    if not paths:
        print("no log files matched", file=sys.stderr)
        return 2

    per_rank = _collect(paths)
    if not per_rank:
        print("no send_to lines found; set DG_MEGA_CFG_LOG=1 DG_MEGA_CFG_RECV_STATS=1",
              file=sys.stderr)
        return 2

    ranks = sorted(per_rank)
    counts = [len(per_rank[r]) for r in ranks]
    ncall = min(counts)
    if a.calls:
        ncall = min(ncall, a.calls)
    print("files   : %d (%s)" % (len(paths), ", ".join(os.path.basename(p) for p in paths)))
    print("ranks   : %s" % ranks)
    print("calls   : %d  (per-rank line counts: %s)"
          % (ncall, ", ".join(str(c) for c in counts)))
    if len(set(counts)) != 1:
        print("warning: ranks logged different call counts; using the first %d" % ncall)

    csv = open(a.csv, "w") if a.csv else None
    if csv:
        csv.write("call,rank,recv_rows,send_rows\n")

    peaks, hotspots = [], {}
    for i in range(ncall):
        mat, totals = [], []
        for r in ranks:
            total, vec = per_rank[r][i]
            if len(vec) != len(ranks):
                print("warning: call %d rank %d has %d dst entries, expected %d"
                      % (i, r, len(vec), len(ranks)), file=sys.stderr)
            mat.append(vec)
            totals.append(total)
        recv = [sum(row[d] for row in mat) for d in range(len(ranks))]
        slots = sum(totals)
        if sum(recv) != slots:
            print("warning: call %d: sum(recv)=%d != sum(send)=%d"
                  % (i, sum(recv), slots), file=sys.stderr)
        for s, r in enumerate(ranks):
            if sum(mat[s]) != totals[s]:
                print("warning: call %d rank %d: send_to sum %d != send_rows %d"
                      % (i, r, sum(mat[s]), totals[s]), file=sys.stderr)

        mean = slots / float(len(ranks))
        hot = max(range(len(ranks)), key=lambda d: recv[d])
        cold = min(range(len(ranks)), key=lambda d: recv[d])
        peaks.append(recv[hot] / mean if mean else 0.0)
        hotspots[ranks[hot]] = hotspots.get(ranks[hot], 0) + 1
        print()
        print("call %d: rows=%d  mean=%.1f  max=%d (rank %d)  min=%d (rank %d)  "
              "max/mean=%.3fx  hotspot=rank %d"
              % (i, slots, mean, recv[hot], ranks[hot], recv[cold], ranks[cold],
                 recv[hot] / mean if mean else 0.0, ranks[hot]))
        print("  recv  = %s" % recv)
        if a.verbose:
            for s, r in enumerate(ranks):
                print("  send[%d] = %s  (total %d)" % (r, mat[s], totals[s]))
        if csv:
            for d, r in enumerate(ranks):
                csv.write("%d,%d,%d,%d\n" % (i, r, recv[d], totals[d]))

    if csv:
        csv.close()
        print("\nwrote %s" % a.csv)
    if ncall:
        print("\nsummary (%d calls): max/mean mean=%.3fx worst=%.3fx  hotspots=%s"
              % (ncall, sum(peaks) / len(peaks), max(peaks),
                 ", ".join("rank %d x%d" % (r, n) for r, n in sorted(hotspots.items()))))
    return 0

if __name__ == "__main__":
    sys.exit(main())
