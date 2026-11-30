"""Summarise the typeperf CSV that run-pp-diag.sh records (one row per second).

usage: python counters_summary.py <counters.csv> [--every N] [--last N]
Columns (in run-pp-diag.sh order): disk read bytes/s, page faults/s, cache faults/s, page reads/s, CPU %, available MB, standby normal-priority bytes.
"""
import csv
import sys


def main():
    path = sys.argv[1]
    every = 1
    last = 0
    a = sys.argv[2:]
    for i, x in enumerate(a):
        if x == '--every':
            every = int(a[i + 1])
        if x == '--last':
            last = int(a[i + 1])
    rows = list(csv.reader(open(path, newline='')))
    body = rows[1:]
    if last:
        body = body[-last:]

    def val(x):
        try:
            return float(x)
        except ValueError:
            return -1.0

    for row in body[::every]:
        v = [val(x) for x in row[1:8]]
        print('%s disk %5.2f GB/s  faults %8.0f/s  cache-faults %8.0f/s  page-reads %6.0f/s  cpu %5.1f%%  avail %6.0f MB  standby %5.1f GB' % (
            row[0][11:19], v[0] / 1e9, v[1], v[2], v[3], v[4], v[5], v[6] / 1e9))


if __name__ == '__main__':
    main()
