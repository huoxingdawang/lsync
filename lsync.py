#!/usr/bin/env python3
"""
lsync — local rsync-like folder sync.

Mirrors a subset of `rsync -a`:
  - recursive
  - preserves mode / uid / gid / mtime
  - handles regular files, directories, symlinks (no special files, no hardlinks)
  - parallel scan AND parallel copy
  - optional --delete (extraneous files on the destination side)

Usage:
    python lsync.py [options] SRC DST

Options:
    --delete            Remove paths in DST that don't exist in SRC.
    --jobs N            Scan threads and copy processes (default: 16).
    --mtime-tolerance-ms N
                        Mtime tolerance in milliseconds (default: 0, exact match).
    --dry-run           Show planned operations without touching disk.
    --verbose           Print every action.
    --quiet             Suppress actions and summary; errors are still printed.

Notes:
    - Requires Python 3.13+ for glob.translate().
    - chown(uid) usually requires root; permission failures are ignored.
    - File equality uses size + mtime, not a content checksum.
    - Positive mtime tolerances accept differences strictly below the limit.
    - Symlinks are copied as symlinks; targets are not followed.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import stat
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Callable, Optional

# ---------- exclude matcher ----------

ExcludeMatcher = Callable[[str, bool], bool]  # (relpath, is_dir) -> bool


def compile_excludes(patterns: list[str]) -> Optional[ExcludeMatcher]:
    if not patterns:
        return None
    compiled: list[tuple[bool, bool, re.Pattern[str]]] = []  # (dir_only, basename_only, rx)
    for raw in patterns:
        p = raw.strip()
        if not p or p.startswith('#'):
            continue
        dir_only = p.endswith('/')
        if dir_only:
            p = p[:-1]
        anchored = p.startswith('/')
        if anchored:
            p = p[1:]
        basename_only = ('/' not in p) and not anchored
        rx = re.compile(glob.translate(p, recursive=True, include_hidden=True, seps='/'))
        compiled.append((dir_only, basename_only, rx))

    def match(rel: str, is_dir: bool) -> bool:
        base = rel.rsplit('/', 1)[-1]
        for dir_only, basename_only, rx in compiled:
            if dir_only and not is_dir:
                continue
            target = base if basename_only else rel
            if rx.fullmatch(target) is not None:
                return True
        return False

    return match


# ---------- entry & scan ----------


@dataclass(slots=True)
class Entry:
    kind: str  # 'file' | 'dir' | 'symlink'
    size: int
    mtime_ns: int
    mode: int
    uid: int
    gid: int
    link_target: Optional[str] = None


def _make_entry(st: os.stat_result, abs_path: str) -> Optional[Entry]:
    mode = st.st_mode
    if stat.S_ISDIR(mode):
        return Entry('dir', 0, st.st_mtime_ns, mode, st.st_uid, st.st_gid)
    if stat.S_ISLNK(mode):
        target = os.readlink(abs_path)
        return Entry('symlink', st.st_size, st.st_mtime_ns, mode, st.st_uid, st.st_gid, target)
    if stat.S_ISREG(mode):
        return Entry('file', st.st_size, st.st_mtime_ns, mode, st.st_uid, st.st_gid)
    return None  # skip sockets, FIFOs, devices


def scan_tree(
    root: str,
    workers: int,
    stats: Stats,
    exclude: Optional[ExcludeMatcher] = None,
    on_entry: Optional[Callable[[str, Entry], None]] = None,
) -> dict[str, Entry]:
    """Scan directories in parallel; invoke on_entry before scanning each child directory."""
    try:
        root_entry = _make_entry(os.lstat(root), root)
        if root_entry is None or root_entry.kind != 'dir':
            raise NotADirectoryError(root)
    except OSError as ex:
        stats.err(f"scan {root}: {ex}")
        return {}
    result = {'': root_entry}

    def scan_dir(rel: str) -> dict[str, Entry]:
        local: dict[str, Entry] = {}
        with os.scandir(os.path.join(root, rel)) as it:
            for de in it:
                child_rel = f"{rel}/{de.name}" if rel else de.name
                try:
                    st = de.stat(follow_symlinks=False)
                    if exclude is not None and exclude(child_rel, stat.S_ISDIR(st.st_mode)):
                        continue
                    entry = _make_entry(st, os.path.join(root, child_rel))
                    if entry is None:
                        stats.err(f"scan {root}: unsupported file type, skipped: {child_rel}")
                        continue
                    local[child_rel] = entry
                except OSError as ex:
                    stats.err(f"scan {os.path.join(root, child_rel)}: {ex}")
        return local

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='scan') as pool:
        pending = {pool.submit(scan_dir, ''): ''}
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                rel = pending.pop(future)
                try:
                    entries = future.result()
                except Exception as ex:
                    stats.err(f"scan {os.path.join(root, rel)}: {ex}")
                    continue
                result.update(entries)
                for child_rel, entry in entries.items():
                    if on_entry is not None:
                        on_entry(child_rel, entry)
                    if entry.kind == 'dir':
                        pending[pool.submit(scan_dir, child_rel)] = child_rel
    return result


# ---------- execute ----------


class Stats:

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.dirs_created = 0
        self.files_copied = 0
        self.bytes_copied = 0
        self.links_created = 0
        self.metaonly = 0
        self.deleted = 0
        self.errors: list[str] = []

    def err(self, msg: str) -> None:
        with self.lock:
            self.errors.append(msg)


def _apply_meta(path: str, e: Entry, follow_symlinks: bool) -> list[str]:
    errors: list[str] = []
    try:
        os.chown(path, e.uid, e.gid, follow_symlinks=follow_symlinks)
    except PermissionError:
        pass  # need root for uid; ignore quietly to avoid log spam
    except OSError as ex:
        errors.append(f"chown {path}: {ex}")

    if not (follow_symlinks is False and stat.S_ISLNK(e.mode)):
        # Linux symlinks have no meaningful permission bits; skip chmod on them
        try:
            os.chmod(path, stat.S_IMODE(e.mode), follow_symlinks=follow_symlinks)
        except OSError as ex:
            errors.append(f"chmod {path}: {ex}")

    try:
        os.utime(path, ns=(e.mtime_ns, e.mtime_ns), follow_symlinks=follow_symlinks)
    except OSError as ex:
        errors.append(f"utime {path}: {ex}")

    return errors


@dataclass(slots=True)
class CopyOutcome:
    message: str = ''
    files_copied: int = 0
    bytes_copied: int = 0
    links_created: int = 0
    metaonly: int = 0
    errors: tuple[str, ...] = ()


def copy_entry(
    src: str,
    dst: str,
    rel: str,
    entry: Entry,
    tolerance_ns: int,
    dry_run: bool,
) -> CopyOutcome:
    """Copy or refresh one entry. Runs in a process-pool worker, so it reports
    logs and counters instead of touching shared state."""
    try:
        dst_path = os.path.join(dst, rel)
        is_file = entry.kind == 'file'
        try:
            dst_st = os.lstat(dst_path)
        except (FileNotFoundError, NotADirectoryError):
            dst_st = None
        unchanged = False
        if dst_st is not None:
            if stat.S_ISDIR(dst_st.st_mode):
                return CopyOutcome(errors=(f"type collision (src={entry.kind}, dst=dir), skipped: {rel}",))
            if is_file and stat.S_ISREG(dst_st.st_mode):
                delta_ns = abs(entry.mtime_ns - dst_st.st_mtime_ns)
                unchanged = entry.size == dst_st.st_size and (delta_ns == 0 or delta_ns < tolerance_ns)
            elif not is_file and stat.S_ISLNK(dst_st.st_mode):
                unchanged = os.readlink(dst_path) == entry.link_target
            if unchanged:
                if (entry.mode, entry.uid, entry.gid) == (dst_st.st_mode, dst_st.st_uid, dst_st.st_gid):
                    return CopyOutcome()
                if dry_run:
                    return CopyOutcome(message=f"meta    {rel}")
                meta_errors = _apply_meta(dst_path, entry, follow_symlinks=is_file)
                return CopyOutcome(message=f"meta    {rel}", metaonly=1, errors=tuple(meta_errors))
        message = f"copy    {rel}  ({entry.size} bytes)" if is_file else f"symlink {rel} -> {entry.link_target}"
        if dry_run:
            return CopyOutcome(message=message)
        # All mutations, including removal of a destination symlink, follow the dry-run check.
        if dst_st is not None and (not is_file or not stat.S_ISREG(dst_st.st_mode)):
            os.unlink(dst_path)
        if is_file:
            shutil.copyfile(os.path.join(src, rel), dst_path)
            copied_size = os.path.getsize(dst_path)
            meta_errors = _apply_meta(dst_path, entry, follow_symlinks=True)
            return CopyOutcome(message=message, files_copied=1, bytes_copied=copied_size, errors=tuple(meta_errors))
        os.symlink(entry.link_target, dst_path)
        meta_errors = _apply_meta(dst_path, entry, follow_symlinks=False)
        return CopyOutcome(message=message, links_created=1, errors=tuple(meta_errors))
    except Exception as ex:
        return CopyOutcome(errors=(f"{entry.kind} {rel}: {ex}",))


def sync_pipeline(
    src: str,
    dst: str,
    workers: int,
    exclude: Optional[ExcludeMatcher],
    delete: bool,
    dry_run: bool,
    verbose: bool,
    quiet: bool,
    mtime_tolerance_ms: int = 0,
) -> tuple[Stats, int, int]:
    """Scan both trees concurrently, copy as entries arrive, then delete and restore metadata."""
    stats = Stats()
    tolerance_ns = mtime_tolerance_ms * 1_000_000

    def log(msg: str) -> None:
        if (verbose or dry_run) and not quiet:
            print(msg)

    def ensure_dir(rel: str, entry: Entry) -> None:
        target = os.path.join(dst, rel)
        if dry_run:
            log(f"mkdir   {rel}/")
            return
        try:
            mode = stat.S_IMODE(entry.mode)
            os.mkdir(target, mode=mode)
            os.chmod(target, mode)
            with stats.lock:
                stats.dirs_created += 1
            log(f"mkdir   {rel}/")
        except FileExistsError:
            pass  # Existing directories get their metadata restored at the end.
        except OSError as ex:
            stats.err(f"mkdir {rel}: {ex}")

    def record_copy(future, rel: str, entry: Entry) -> None:
        # Runs in the parent process; worker exceptions surface via future.result().
        try:
            outcome = future.result()
        except Exception as ex:
            stats.err(f"{entry.kind} {rel}: {ex}")
            return
        if outcome.message:
            log(outcome.message)
        with stats.lock:
            stats.files_copied += outcome.files_copied
            stats.bytes_copied += outcome.bytes_copied
            stats.links_created += outcome.links_created
            stats.metaonly += outcome.metaonly
        for error in outcome.errors:
            stats.err(error)

    with ProcessPoolExecutor(max_workers=workers) as copy_pool:

        def on_entry(rel: str, entry: Entry) -> None:
            if entry.kind == 'dir':
                ensure_dir(rel, entry)
            else:
                future = copy_pool.submit(copy_entry, src, dst, rel, entry, tolerance_ns, dry_run)
                future.add_done_callback(lambda f, rel=rel, entry=entry: record_copy(f, rel, entry))

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='scan-dst') as dst_pool:
            dst_future = (dst_pool.submit(scan_tree, dst, workers, stats, exclude) if delete and os.path.isdir(dst) else None)
            src_map = scan_tree(src, workers, stats, exclude, on_entry)
            dst_map = dst_future.result() if dst_future is not None else {}

    # A partial source scan cannot establish absence. Any scan/copy error blocks deletion.
    if delete and stats.errors:
        stats.err("delete skipped because scanning or copying failed")
    elif delete:
        deletes = [(rel, e) for rel, e in dst_map.items() if rel and rel not in src_map]
        deletes.sort(key=lambda item: item[0].count('/'), reverse=True)
        for rel, entry in deletes:
            target = os.path.join(dst, rel)
            log(f"delete  {rel}{'/' if entry.kind == 'dir' else ''}")
            if dry_run:
                continue
            try:
                if entry.kind == 'dir':
                    os.rmdir(target)
                else:
                    os.unlink(target)
                stats.deleted += 1
            except OSError as ex:
                stats.err(f"delete {rel}: {ex}")

    # Restore directory metadata after all child mutations, deepest first and root last.
    dirs_meta = [(rel, e) for rel, e in src_map.items() if e.kind == 'dir']
    dirs_meta.sort(key=lambda item: (item[0].count('/'), bool(item[0])), reverse=True)
    for rel, entry in dirs_meta:
        if dry_run:
            log(f"dirmeta {rel or '.'}/")
        else:
            for error in _apply_meta(os.path.join(dst, rel), entry, follow_symlinks=True):
                stats.err(error)

    return stats, len(src_map), len(dst_map)


# ---------- main ----------


def human_bytes(n: int) -> str:
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if n < 1024:
            return f"{n:.1f} {unit}" if unit != 'B' else f"{n} B"
        n /= 1024  # type: ignore[assignment]
    return f"{n:.1f} PiB"


def main() -> int:
    ap = argparse.ArgumentParser(prog='lsync', description='local rsync-like folder sync')
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--delete', action='store_true', help='remove dst paths missing in src')
    ap.add_argument('--exclude', action='append', default=[], metavar='PATTERN', help='exclude paths matching PATTERN (rsync-like; repeatable)')
    ap.add_argument('--exclude-from', metavar='FILE', help='read exclude patterns from FILE (one per line; # comments OK)')
    ap.add_argument('--jobs', '-j', type=int, default=16, help='scan threads / copy processes (default 16)')
    ap.add_argument('--mtime-tolerance-ms', type=int, default=0, metavar='N', help='mtime tolerance in milliseconds; positive limits are exclusive (default 0: exact match)')
    ap.add_argument('--dry-run', '-n', action='store_true')
    ap.add_argument('--verbose', '-v', action='store_true')
    ap.add_argument('--quiet', '-q', action='store_true')
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error('--jobs must be at least 1')
    if args.mtime_tolerance_ms < 0:
        ap.error('--mtime-tolerance-ms must be non-negative')

    exclude_patterns: list[str] = list(args.exclude)
    if args.exclude_from:
        try:
            with open(args.exclude_from, encoding='utf-8') as f:
                exclude_patterns.extend(line.rstrip('\n') for line in f)
        except OSError as ex:
            print(f"lsync: --exclude-from: {ex}", file=sys.stderr)
            return 2
    exclude_match = compile_excludes(exclude_patterns)

    src = os.path.abspath(args.src.rstrip('/') or args.src)
    dst = os.path.abspath(args.dst.rstrip('/') or args.dst)

    if not os.path.isdir(src):
        print(f"lsync: source is not a directory: {src}", file=sys.stderr)
        return 2

    # Create dst root if missing (mirrors rsync behaviour when src has trailing /)
    if not os.path.exists(dst):
        if not args.dry_run:
            os.makedirs(dst, exist_ok=True)
        elif not args.quiet:
            print(f"mkdir   {dst} (dst root)")

    if not args.quiet:
        print(f"==> sync (pipelined; {args.jobs} workers per stage)")
    t0 = time.monotonic()
    stats, src_count, dst_count = sync_pipeline(
        src,
        dst,
        args.jobs,
        exclude_match,
        delete=args.delete,
        dry_run=args.dry_run,
        verbose=args.verbose,
        quiet=args.quiet,
        mtime_tolerance_ms=args.mtime_tolerance_ms,
    )
    elapsed = time.monotonic() - t0

    for e in stats.errors:
        print(f"error: {e}", file=sys.stderr)

    if not args.quiet:
        print(
            f"==> done in {elapsed:.2f}s: "
            f"src={src_count} dst={dst_count} | "
            f"dirs+{stats.dirs_created} files+{stats.files_copied} "
            f"({human_bytes(stats.bytes_copied)}) links+{stats.links_created} "
            f"meta+{stats.metaonly} deleted={stats.deleted}" + (f" errors={len(stats.errors)}" if stats.errors else "")
        )

    return 1 if stats.errors else 0


if __name__ == '__main__':
    sys.exit(main())
