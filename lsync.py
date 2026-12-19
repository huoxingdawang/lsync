#!/usr/bin/env python3
"""
lsync — local rsync-like folder/file sync.

Mirrors a subset of `rsync -a`:
  - supports both directories (recursive) and single files/symlinks
  - preserves mode / uid / gid / mtime
  - handles regular files, directories, symlinks (no special files, no hardlinks)
  - parallel scan AND parallel threaded copy (files >128 MiB copied in parallel 128 MiB chunks)
  - optional --delete (extraneous files on the destination side)

Usage:
    python lsync.py [options] SRC DST

Options:
    --delete            Remove paths in DST that don't exist in SRC.
    --jobs N            Worker threads for scan and copy (default: 16).
    --chunked-copy / --no-chunked-copy
                        Enable or disable parallel 128 MiB chunked copy for
                        large files (default: enabled).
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
import errno
import glob
import os
import re
import shutil
import stat
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

CHUNK_SIZE = 128 * 1024 * 1024  # 128 MiB
_IO_BUF_SIZE = 1024 * 1024  # 1 MiB fallback buffer for pread/pwrite

ExcludeMatcher = Callable[[str, bool], bool]  # (relpath, is_dir) -> bool


def compile_excludes(patterns: list[str]) -> ExcludeMatcher | None:
    compiled: list[tuple[bool, bool, re.Pattern[str]]] = []  # (dir_only, basename_only, rx)
    for raw in patterns:
        p = raw.strip()
        if not p or p.startswith('#'):
            continue
        dir_only = p.endswith('/')
        p = p.removesuffix('/')
        anchored = p.startswith('/')
        p = p.removeprefix('/')
        basename_only = ('/' not in p) and not anchored
        rx = re.compile(glob.translate(p, recursive=True, include_hidden=True, seps='/'))
        compiled.append((dir_only, basename_only, rx))
    if not compiled:
        return None

    def match(rel: str, is_dir: bool) -> bool:
        base = rel.rsplit('/', 1)[-1]
        return any((not dir_only or is_dir) and rx.fullmatch(base if basename_only else rel) is not None for dir_only, basename_only, rx in compiled)

    return match


@dataclass(slots=True)
class Entry:
    kind: str  # 'file' | 'dir' | 'symlink'
    size: int
    mtime_ns: int
    mode: int
    uid: int
    gid: int
    link_target: str | None = None


@dataclass
class Stats:
    dirs_created: int = 0
    files_copied: int = 0
    bytes_copied: int = 0
    links_created: int = 0
    metaonly: int = 0
    deleted: int = 0
    errors: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def err(self, msg: str) -> None:
        with self.lock:
            self.errors.append(msg)


def _make_entry(st: os.stat_result, abs_path: str) -> Entry | None:
    mode = st.st_mode
    if stat.S_ISDIR(mode):
        return Entry('dir', 0, st.st_mtime_ns, mode, st.st_uid, st.st_gid)
    if stat.S_ISLNK(mode):
        return Entry('symlink', st.st_size, st.st_mtime_ns, mode, st.st_uid, st.st_gid, os.readlink(abs_path))
    if stat.S_ISREG(mode):
        return Entry('file', st.st_size, st.st_mtime_ns, mode, st.st_uid, st.st_gid)
    return None  # skip sockets, FIFOs, devices


def scan_tree(
    root: str,
    workers: int,
    stats: Stats,
    exclude: ExcludeMatcher | None = None,
    on_entry: Callable[[str, Entry], None] | None = None,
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
        with os.scandir(os.path.join(root, rel) if rel else root) as it:
            for de in it:
                child_rel = f"{rel}/{de.name}" if rel else de.name
                try:
                    st = de.stat(follow_symlinks=False)
                    if exclude is not None and exclude(child_rel, stat.S_ISDIR(st.st_mode)):
                        continue
                    entry = _make_entry(st, de.path)
                    if entry is None:
                        stats.err(f"scan {root}: unsupported file type, skipped: {child_rel}")
                        continue
                    local[child_rel] = entry
                except OSError as ex:
                    stats.err(f"scan {de.path}: {ex}")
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
                    stats.err(f"scan {os.path.join(root, rel) if rel else root}: {ex}")
                    continue
                result.update(entries)
                for child_rel, entry in entries.items():
                    if on_entry is not None:
                        on_entry(child_rel, entry)
                    if entry.kind == 'dir':
                        pending[pool.submit(scan_dir, child_rel)] = child_rel
    return result


def _apply_meta(path: str, e: Entry, follow_symlinks: bool, stats: Stats) -> None:
    try:
        os.chown(path, e.uid, e.gid, follow_symlinks=follow_symlinks)
    except PermissionError:
        pass  # need root for uid; ignore quietly to avoid log spam
    except OSError as ex:
        stats.err(f"chown {path}: {ex}")

    if follow_symlinks or not stat.S_ISLNK(e.mode):
        try:
            os.chmod(path, stat.S_IMODE(e.mode), follow_symlinks=follow_symlinks)
        except OSError as ex:
            stats.err(f"chmod {path}: {ex}")

    try:
        os.utime(path, ns=(e.mtime_ns, e.mtime_ns), follow_symlinks=follow_symlinks)
    except OSError as ex:
        stats.err(f"utime {path}: {ex}")


def _copy_chunk(src_path: str, dst_path: str, offset: int, length: int) -> int:
    """Copy [offset, offset + length) from src_path to dst_path; return bytes copied."""
    copied, use_cfr = 0, hasattr(os, 'copy_file_range')
    src_fd, dst_fd = os.open(src_path, os.O_RDONLY), -1
    try:
        dst_fd = os.open(dst_path, os.O_WRONLY)
        while copied < length:
            pos, rem = offset + copied, length - copied
            if use_cfr:
                try:
                    n = os.copy_file_range(src_fd, dst_fd, rem, offset_src=pos, offset_dst=pos)
                except OSError as ex:
                    if ex.errno not in (errno.EXDEV, errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                        raise
                    use_cfr = False
                    continue
                if n == 0:
                    break
                copied += n
                continue
            buf = os.pread(src_fd, min(rem, _IO_BUF_SIZE), pos)
            if not buf:
                break
            view = memoryview(buf)
            while view:
                n = os.pwrite(dst_fd, view, pos)
                pos += n
                copied += n
                view = view[n:]
    finally:
        if dst_fd >= 0:
            os.close(dst_fd)
        os.close(src_fd)
    return copied


def sync_pipeline(
    src: str,
    dst: str,
    workers: int,
    exclude: ExcludeMatcher | None,
    delete: bool,
    dry_run: bool,
    verbose: bool,
    quiet: bool,
    mtime_tolerance_ms: int = 0,
    chunked_copy: bool = True,
    src_entry: Entry | None = None,
) -> tuple[Stats, int, int]:
    """Scan both trees concurrently (or copy a single entry), then delete and restore metadata."""
    stats = Stats()
    tolerance_ns = mtime_tolerance_ms * 1_000_000
    is_dir_src = src_entry is None or src_entry.kind == 'dir'

    def log(msg: str) -> None:
        if (verbose or dry_run) and not quiet:
            with stats.lock:
                print(msg)

    def ensure_dir(rel: str, entry: Entry) -> None:
        target = os.path.join(dst, rel)
        if dry_run:
            log(f"mkdir   {rel}/")
            return
        try:
            os.mkdir(target, stat.S_IMODE(entry.mode) | 0o700)
            with stats.lock:
                stats.dirs_created += 1
            log(f"mkdir   {rel}/")
        except FileExistsError:
            pass  # Existing directories get their metadata restored at the end.
        except OSError as ex:
            stats.err(f"mkdir {rel}: {ex}")

    def finish_file(dst_path: str, entry: Entry, copied_size: int) -> None:
        with stats.lock:
            stats.files_copied += 1
            stats.bytes_copied += copied_size
        _apply_meta(dst_path, entry, follow_symlinks=True, stats=stats)

    pending = 0
    done = threading.Condition()

    def dec_pending() -> None:
        nonlocal pending
        with done:
            pending -= 1
            if pending == 0:
                done.notify_all()

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='copy') as copy_pool:

        def submit_copy(fn: Callable[..., None], *args: object) -> None:
            nonlocal pending
            with done:
                pending += 1
            try:
                copy_pool.submit(fn, *args).add_done_callback(lambda _: dec_pending())
            except BaseException:
                dec_pending()
                raise

        def copy_file_chunked(src_path: str, dst_path: str, rel: str, entry: Entry, size: int) -> None:
            os.close(os.open(dst_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o666))
            offsets = range(CHUNK_SIZE, size, CHUNK_SIZE)
            lock, remaining, copied, failed = threading.Lock(), len(offsets) + 1, 0, False

            def run_chunk(offset: int, length: int) -> None:
                nonlocal remaining, copied, failed
                err: Exception | None = None
                n = 0
                if not failed:
                    try:
                        n = _copy_chunk(src_path, dst_path, offset, length)
                    except Exception as ex:
                        err = ex
                with lock:
                    if err is not None:
                        if not failed:
                            failed = True
                            stats.err(f"file {rel}: {err}")
                    else:
                        copied += n
                    remaining -= 1
                    done_ok = remaining == 0 and not failed
                    total = copied
                if done_ok:
                    finish_file(dst_path, entry, total)

            for offset in offsets:
                submit_copy(run_chunk, offset, min(CHUNK_SIZE, size - offset))
            run_chunk(0, CHUNK_SIZE)

        def copy_entry(src_path: str, dst_path: str, label: str, entry: Entry) -> None:
            try:
                is_file = entry.kind == 'file'
                try:
                    dst_st = os.lstat(dst_path)
                except (FileNotFoundError, NotADirectoryError):
                    dst_st = None
                unchanged = False
                if dst_st is not None:
                    if stat.S_ISDIR(dst_st.st_mode):
                        stats.err(f"type collision (src={entry.kind}, dst=dir), skipped: {label}")
                        return
                    if is_file and stat.S_ISREG(dst_st.st_mode):
                        delta_ns = abs(entry.mtime_ns - dst_st.st_mtime_ns)
                        unchanged = entry.size == dst_st.st_size and (delta_ns == 0 or delta_ns < tolerance_ns)
                    elif not is_file and stat.S_ISLNK(dst_st.st_mode):
                        unchanged = os.readlink(dst_path) == entry.link_target
                    if unchanged:
                        if (entry.mode, entry.uid, entry.gid) == (dst_st.st_mode, dst_st.st_uid, dst_st.st_gid):
                            return
                        log(f"meta    {label}")
                        if not dry_run:
                            _apply_meta(dst_path, entry, follow_symlinks=is_file, stats=stats)
                            with stats.lock:
                                stats.metaonly += 1
                        return
                log(f"copy    {label}  ({entry.size} bytes)" if is_file else f"symlink {label} -> {entry.link_target}")
                if dry_run:
                    return
                if dst_st is not None and (not is_file or not stat.S_ISREG(dst_st.st_mode)):
                    os.unlink(dst_path)
                if is_file:
                    if chunked_copy and entry.size > CHUNK_SIZE:
                        with open(src_path, 'rb') as f:
                            size = os.fstat(f.fileno()).st_size
                        if size > CHUNK_SIZE:
                            copy_file_chunked(src_path, dst_path, label, entry, size)
                            return
                    shutil.copyfile(src_path, dst_path)
                    finish_file(dst_path, entry, os.path.getsize(dst_path))
                else:
                    assert entry.link_target is not None
                    os.symlink(entry.link_target, dst_path)
                    with stats.lock:
                        stats.links_created += 1
                    _apply_meta(dst_path, entry, follow_symlinks=False, stats=stats)
            except Exception as ex:
                stats.err(f"{entry.kind} {label}: {ex}")

        def on_entry(rel: str, entry: Entry) -> None:
            if entry.kind == 'dir':
                ensure_dir(rel, entry)
            else:
                submit_copy(copy_entry, os.path.join(src, rel), os.path.join(dst, rel), rel, entry)

        if is_dir_src:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='scan-dst') as dst_pool:
                dst_future = dst_pool.submit(scan_tree, dst, workers, stats, exclude) if delete and os.path.isdir(dst) else None
                src_map = scan_tree(src, workers, stats, exclude, on_entry)
                dst_map = dst_future.result() if dst_future is not None else {}
        else:
            assert src_entry is not None
            src_map, dst_map = {'': src_entry}, {}
            submit_copy(copy_entry, src, dst, os.path.basename(dst), src_entry)

        # Wait for all file and chunk tasks while copy_pool can still accept chunk submissions.
        with done:
            done.wait_for(lambda: pending == 0)

    if delete and is_dir_src:
        if stats.errors:
            stats.err("delete skipped because scanning or copying failed")
        else:
            deletes = [(rel, e) for rel, e in dst_map.items() if rel and rel not in src_map]
            deletes.sort(key=lambda item: item[0].count('/'), reverse=True)
            for rel, entry in deletes:
                target = os.path.join(dst, rel)
                log(f"delete  {rel}{'/' if entry.kind == 'dir' else ''}")
                if dry_run:
                    continue
                try:
                    (os.rmdir if entry.kind == 'dir' else os.unlink)(target)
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
            _apply_meta(os.path.join(dst, rel), entry, follow_symlinks=True, stats=stats)

    return stats, len(src_map), len(dst_map)


def human_bytes(n: int) -> str:
    value = float(n)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if value < 1024:
            return f"{n} B" if unit == 'B' else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} PiB"


def main() -> int:
    ap = argparse.ArgumentParser(prog='lsync', description='local rsync-like folder sync')
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--delete', action='store_true', help='remove dst paths missing in src')
    ap.add_argument('--exclude', action='append', default=[], metavar='PATTERN', help='exclude paths matching PATTERN (rsync-like; repeatable)')
    ap.add_argument('--exclude-from', metavar='FILE', help='read exclude patterns from FILE (one per line; # comments OK)')
    ap.add_argument('--jobs', '-j', type=int, default=16, help='worker threads (default 16)')
    ap.add_argument('--chunked-copy', action=argparse.BooleanOptionalAction, default=True, help='parallel 128 MiB chunked copy for large files (default: enabled)')
    ap.add_argument('--mtime-tolerance-ms', type=int, default=0, metavar='N', help='mtime tolerance in milliseconds; positive limits are exclusive (default 0: exact match)')
    ap.add_argument('--dry-run', '-n', action='store_true')
    ap.add_argument('--verbose', '-v', action='store_true')
    ap.add_argument('--quiet', '-q', action='store_true')
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error('--jobs must be at least 1')
    if args.mtime_tolerance_ms < 0:
        ap.error('--mtime-tolerance-ms must be non-negative')

    exclude_patterns = list(args.exclude)
    if args.exclude_from:
        try:
            with open(args.exclude_from, encoding='utf-8') as f:
                exclude_patterns.extend(line.rstrip('\n') for line in f)
        except OSError as ex:
            print(f"lsync: --exclude-from: {ex}", file=sys.stderr)
            return 2
    exclude_match = compile_excludes(exclude_patterns)

    src = os.path.abspath(args.src)
    dst = os.path.abspath(args.dst)

    try:
        src_entry = _make_entry(os.lstat(src), src)
    except OSError as ex:
        print(f"lsync: {src}: {ex}", file=sys.stderr)
        return 2
    if src_entry is None:
        print(f"lsync: unsupported source type: {src}", file=sys.stderr)
        return 2

    if src_entry.kind == 'dir':
        mk_dir = dst
    else:
        if args.dst.endswith('/') or os.path.isdir(dst):
            dst = os.path.join(dst, os.path.basename(src))
        mk_dir = os.path.dirname(dst)

    if mk_dir and not os.path.exists(mk_dir):
        if not args.dry_run:
            os.makedirs(mk_dir, exist_ok=True)
        elif not args.quiet:
            print(f"mkdir   {mk_dir}")

    if not args.quiet:
        print(f"==> sync {src} -> {dst} ({args.jobs} workers per stage)")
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
        chunked_copy=args.chunked_copy,
        src_entry=src_entry,
    )
    elapsed = time.monotonic() - t0

    for e in stats.errors:
        print(f"error: {e}", file=sys.stderr)

    if not args.quiet:
        print(
            f"==> done in {elapsed:.2f}s: "
            f"{src} -> {dst} | "
            f"src={src_count} dst={dst_count} | "
            f"dirs+{stats.dirs_created} files+{stats.files_copied} "
            f"({human_bytes(stats.bytes_copied)}) links+{stats.links_created} "
            f"meta+{stats.metaonly} deleted={stats.deleted}" + (f" errors={len(stats.errors)}" if stats.errors else "")
        )

    return 1 if stats.errors else 0


if __name__ == '__main__':
    sys.exit(main())
