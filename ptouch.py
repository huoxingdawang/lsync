#!/usr/bin/env python3
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from lsync import Entry, Stats, scan_tree


def main() -> int:
    ap = argparse.ArgumentParser(
        prog='ptouch', description='Recursively update access and modification times without following symlinks.'
    )
    ap.add_argument('directory', nargs='+', type=os.path.abspath)
    ap.add_argument('--jobs', '-j', type=int, default=16, help='worker threads per stage (default 16)')
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error('--jobs must be at least 1')

    stats = Stats()
    now_ns = time.time_ns()

    def touch(root: str, rel: str) -> None:
        path = os.path.join(root, rel) if rel else root
        try:
            os.utime(path, ns=(now_ns, now_ns), follow_symlinks=False)
        except Exception as ex:
            stats.err(f"utime {path}: {ex}")

    def scan(root: str) -> None:
        def on_entry(rel: str, entry: Entry) -> None:
            if entry.kind != 'dir':
                pool.submit(touch, root, rel)

        entries = scan_tree(root, args.jobs, stats, on_entry=on_entry)
        # Scanning a directory can change its access time.
        for rel, entry in entries.items():
            if entry.kind == 'dir':
                pool.submit(touch, root, rel)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for root in args.directory:
            scan(root)

    for error in stats.errors:
        print(f"error: {error}", file=sys.stderr)
    return 1 if stats.errors else 0


if __name__ == '__main__':
    sys.exit(main())
