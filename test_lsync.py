import contextlib
import errno
import io
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import lsync


class SyncTests(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='lsync-test-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.src = self.root / 'src'
        self.dst = self.root / 'dst'
        self.src.mkdir()
        self.dst.mkdir()

    def run_sync(self, *options, src=None, dst=None, jobs=2):
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ['lsync', str(src or self.src), str(dst or self.dst), '--jobs', str(jobs), *options]
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = lsync.main()
        return code, stdout.getvalue(), stderr.getvalue()

    def test_copy_metadata_symlinks_and_repeat(self):
        sub = self.src / 'sub'
        sub.mkdir()
        file = sub / 'file'
        file.write_bytes(b'payload\0data')
        file.chmod(0o640)
        (self.src / 'link').symlink_to('sub/file')
        (self.src / 'dangling').symlink_to('missing')
        timestamp = 1_700_000_000_123_456_789
        for path in (file, sub, self.src):
            os.utime(path, ns=(timestamp, timestamp))
        code, _, errors = self.run_sync()
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual((self.dst / 'sub/file').read_bytes(), file.read_bytes())
        self.assertEqual(stat.S_IMODE((self.dst / 'sub/file').stat().st_mode), 0o640)
        self.assertEqual(os.readlink(self.dst / 'link'), 'sub/file')
        self.assertEqual(os.readlink(self.dst / 'dangling'), 'missing')
        for rel in ('', 'sub', 'sub/file'):
            self.assertEqual((self.dst / rel).stat().st_mtime_ns, timestamp)
        with patch.object(lsync.shutil, 'copyfile', side_effect=AssertionError('unnecessary copy')):
            code, output, errors = self.run_sync()
        self.assertEqual((code, errors), (0, ''))
        self.assertIn('files+0', output)

    def test_dry_run_preserves_links_files_and_directory_metadata(self):
        (self.src / 'file').write_text('new data')
        (self.src / 'link').symlink_to('file')
        (self.src / 'newdir').mkdir()
        (self.src / 'newdir/child').write_text('child')
        outside = self.root / 'outside'
        outside.write_text('outside data')
        (self.dst / 'file').symlink_to(outside)
        (self.dst / 'link').write_text('existing file')
        (self.dst / 'extra').write_text('keep during preview')
        timestamp = self.dst.stat().st_mtime_ns
        code, output, errors = self.run_sync('--dry-run', '--delete')
        self.assertEqual((code, errors), (0, ''))
        self.assertTrue((self.dst / 'file').is_symlink())
        self.assertEqual(outside.read_text(), 'outside data')
        self.assertEqual((self.dst / 'link').read_text(), 'existing file')
        self.assertTrue((self.dst / 'extra').exists())
        self.assertFalse((self.dst / 'newdir').exists())
        self.assertEqual(self.dst.stat().st_mtime_ns, timestamp)
        self.assertIn('copy    file', output)
        self.assertIn('delete  extra', output)

    def test_dry_run_missing_destination(self):
        (self.src / 'file').write_text('data')
        missing = self.root / 'missing'
        code, _, errors = self.run_sync('--dry-run', '--delete', dst=missing)
        self.assertEqual((code, errors), (0, ''))
        self.assertFalse(missing.exists())

    def test_real_copy_replaces_link_without_writing_link_target(self):
        (self.src / 'file').write_text('new')
        outside = self.root / 'outside'
        outside.write_text('untouched')
        (self.dst / 'file').symlink_to(outside)
        code, _, errors = self.run_sync()
        self.assertEqual((code, errors), (0, ''))
        self.assertFalse((self.dst / 'file').is_symlink())
        self.assertEqual((self.dst / 'file').read_text(), 'new')
        self.assertEqual(outside.read_text(), 'untouched')

    def test_source_scandir_failure_blocks_delete_and_fails(self):
        for base in (self.src, self.dst):
            (base / 'sub').mkdir()
            (base / 'sub/keep').write_text('keep')
        (self.dst / 'extra').write_text('also protected')
        real_scandir = os.scandir

        def unreadable(path):
            if Path(path) == self.src / 'sub':
                raise PermissionError('simulated source scan failure')
            return real_scandir(path)

        with patch.object(lsync.os, 'scandir', side_effect=unreadable):
            code, _, errors = self.run_sync('--delete')
        self.assertEqual(code, 1)
        self.assertIn('simulated source scan failure', errors)
        self.assertIn('delete skipped', errors)
        self.assertTrue((self.dst / 'sub/keep').exists())
        self.assertTrue((self.dst / 'extra').exists())

    def test_source_entry_failure_blocks_delete(self):
        for base in (self.src, self.dst):
            (base / 'keep').write_text('keep')
        real_make_entry = lsync._make_entry

        def unreadable(st, path):
            if Path(path) == self.src / 'keep':
                raise PermissionError('simulated entry failure')
            return real_make_entry(st, path)

        with patch.object(lsync, '_make_entry', side_effect=unreadable):
            code, _, errors = self.run_sync('--delete')
        self.assertEqual(code, 1)
        self.assertIn('simulated entry failure', errors)
        self.assertTrue((self.dst / 'keep').exists())

    def test_destination_scan_failure_blocks_delete(self):
        (self.dst / 'extra').write_text('keep')
        real_scandir = os.scandir

        def unreadable(path):
            if Path(path) == self.dst:
                raise PermissionError('simulated destination scan failure')
            return real_scandir(path)

        with patch.object(lsync.os, 'scandir', side_effect=unreadable):
            code, _, errors = self.run_sync('--delete')
        self.assertEqual(code, 1)
        self.assertIn('simulated destination scan failure', errors)
        self.assertTrue((self.dst / 'extra').exists())

    def test_copy_worker_exception_is_reported_and_blocks_delete(self):
        (self.src / 'file').write_text('data')
        (self.dst / 'extra').write_text('keep')
        with patch.object(lsync.shutil, 'copyfile', side_effect=RuntimeError('worker failure')):
            code, _, errors = self.run_sync('--delete')
        self.assertEqual(code, 1)
        self.assertIn('worker failure', errors)
        self.assertTrue((self.dst / 'extra').exists())

    def test_delete_and_exclusions(self):
        (self.src / 'file').write_text('data')
        (self.src / 'cache').mkdir()
        (self.src / 'cache/ignored').write_text('skip')
        (self.dst / 'cache').mkdir()
        (self.dst / 'cache/protected').write_text('keep')
        (self.dst / 'old/sub').mkdir(parents=True)
        (self.dst / 'old/sub/file').write_text('remove')
        (self.dst / 'old-link').symlink_to('missing')
        code, _, errors = self.run_sync('--delete', '--exclude', 'cache/')
        self.assertEqual((code, errors), (0, ''))
        self.assertTrue((self.dst / 'cache/protected').exists())
        self.assertFalse((self.dst / 'cache/ignored').exists())
        self.assertFalse((self.dst / 'old').exists())
        self.assertFalse((self.dst / 'old-link').is_symlink())
        self.assertEqual((self.dst / 'file').read_text(), 'data')

    def test_mtime_tolerance_in_milliseconds(self):
        timestamp = 1_700_000_000_123_456_789
        cases = ((0, 0, False), (0, 1, True), (0, -1, True), (1, 999_999, False), (1, -999_999, False), (1, 1_000_000, True), (1, 1_000_001, True))
        for tolerance_ms, delta_ns, copied in cases:
            with self.subTest(tolerance_ms=tolerance_ms, delta_ns=delta_ns):
                (self.src / 'file').write_text('NEW!')
                (self.dst / 'file').write_text('OLD!')
                os.utime(self.src / 'file', ns=(timestamp, timestamp))
                os.utime(self.dst / 'file', ns=(timestamp + delta_ns, timestamp + delta_ns))
                options = ('--mtime-tolerance-ms', str(tolerance_ms)) if tolerance_ms else ()
                code, _, errors = self.run_sync(*options)
                self.assertEqual((code, errors), (0, ''))
                self.assertEqual((self.dst / 'file').read_text(), 'NEW!' if copied else 'OLD!')

    def test_size_difference_always_copies(self):
        (self.src / 'file').write_text('longer')
        (self.dst / 'file').write_text('old')
        code, _, errors = self.run_sync('--mtime-tolerance-ms', '100000')
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual((self.dst / 'file').read_text(), 'longer')

    def test_parallel_scans(self):
        for name in ('a', 'b'):
            (self.src / name).mkdir()
            (self.src / name / 'file').write_text(name)
        barrier = threading.Barrier(2, timeout=5)
        real_scandir = os.scandir

        def simultaneous(path):
            if Path(path) in (self.src / 'a', self.src / 'b'):
                barrier.wait()
            return real_scandir(path)

        with patch.object(lsync.os, 'scandir', side_effect=simultaneous):
            code, _, errors = self.run_sync()
        self.assertEqual((code, errors), (0, ''))
        for name in ('a', 'b'):
            self.assertEqual((self.dst / name / 'file').read_text(), name)

    def test_copy_runs_before_source_scan_finishes(self):
        (self.src / 'file').write_text('data')
        (self.src / 'sub').mkdir()
        copied = threading.Event()
        real_scandir, real_copyfile = os.scandir, lsync.shutil.copyfile

        def wait_for_copy(path):
            if Path(path) == self.src / 'sub' and not copied.wait(timeout=5):
                raise RuntimeError('copy waited for the entire source scan')
            return real_scandir(path)

        def record_copy(src, dst):
            result = real_copyfile(src, dst)
            copied.set()
            return result

        with patch.object(lsync.os, 'scandir', side_effect=wait_for_copy), \
                patch.object(lsync.shutil, 'copyfile', side_effect=record_copy):
            code, _, errors = self.run_sync()
        self.assertEqual((code, errors), (0, ''))
        self.assertTrue(copied.is_set())

    def test_invalid_numeric_options_do_not_modify_destination(self):
        for options in (('--jobs', '0'), ('--mtime-tolerance-ms', '-1')):
            with self.subTest(options=options), self.assertRaises(SystemExit) as caught:
                self.run_sync(*options)
            self.assertEqual(caught.exception.code, 2)
        self.assertEqual(list(self.dst.iterdir()), [])

    def test_large_file_chunked_copy_integrity_truncation_and_repeat(self):
        chunk_size = 1024
        payload = bytes((i * 31 + 7) % 256 for i in range(chunk_size * 3 + 333))
        src_file = self.src / 'big.bin'
        src_file.write_bytes(payload)
        src_file.chmod(0o640)
        timestamp = 1_700_000_000_123_456_789
        os.utime(src_file, ns=(timestamp, timestamp))
        # Pre-populate a larger destination file to verify truncation.
        (self.dst / 'big.bin').write_bytes(b'x' * (len(payload) + 2048))

        with patch.object(lsync, 'CHUNK_SIZE', chunk_size):
            code, output, errors = self.run_sync(jobs=4)
        self.assertEqual((code, errors), (0, ''))
        dst_file = self.dst / 'big.bin'
        self.assertEqual(dst_file.read_bytes(), payload)
        self.assertEqual(stat.S_IMODE(dst_file.stat().st_mode), 0o640)
        self.assertEqual(dst_file.stat().st_mtime_ns, timestamp)
        self.assertIn('files+1', output)

        with patch.object(lsync, 'CHUNK_SIZE', chunk_size), \
                patch.object(lsync, '_copy_chunk', side_effect=AssertionError('unnecessary chunk copy')), \
                patch.object(lsync.shutil, 'copyfile', side_effect=AssertionError('unnecessary copy')):
            code, output, errors = self.run_sync(jobs=4)
        self.assertEqual((code, errors), (0, ''))
        self.assertIn('files+0', output)

    def test_exact_chunk_size_file_does_not_chunk(self):
        chunk_size = 1024
        payload = b'a' * chunk_size
        (self.src / 'exact.bin').write_bytes(payload)
        with patch.object(lsync, 'CHUNK_SIZE', chunk_size), \
                patch.object(lsync, '_copy_chunk', side_effect=AssertionError('should not chunk')):
            code, _, errors = self.run_sync()
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual((self.dst / 'exact.bin').read_bytes(), payload)

    def test_large_file_chunks_run_in_parallel_and_respect_jobs_limit(self):
        chunk_size = 1024
        payload_a = bytes((i * 13) % 256 for i in range(chunk_size * 4 + 17))
        payload_b = bytes((i * 29 + 3) % 256 for i in range(chunk_size * 3 + 9))
        (self.src / 'a.bin').write_bytes(payload_a)

        # Verify a single large file fans out chunks in parallel and respects -j=2.
        barrier = threading.Barrier(2, timeout=5)
        lock = threading.Lock()
        active = 0
        max_active = 0
        barrier_hits = 0
        real_copy_chunk = lsync._copy_chunk

        def tracked_chunk(src_path, dst_path, offset, length):
            nonlocal active, max_active, barrier_hits
            with lock:
                active += 1
                max_active = max(max_active, active)
                hit_barrier = barrier_hits < 2
                if hit_barrier:
                    barrier_hits += 1
            try:
                if hit_barrier:
                    barrier.wait()
                time.sleep(0.01)
                return real_copy_chunk(src_path, dst_path, offset, length)
            finally:
                with lock:
                    active -= 1

        with patch.object(lsync, 'CHUNK_SIZE', chunk_size), \
                patch.object(lsync, '_copy_chunk', side_effect=tracked_chunk):
            code, _, errors = self.run_sync(jobs=2)
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual((self.dst / 'a.bin').read_bytes(), payload_a)
        self.assertEqual(max_active, 2)

        # Verify multiple large files with -j=1 do not deadlock and stay bounded to 1.
        (self.src / 'b.bin').write_bytes(payload_b)
        (self.dst / 'a.bin').unlink()
        active = max_active = 0

        def serial_tracked_chunk(src_path, dst_path, offset, length):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                return real_copy_chunk(src_path, dst_path, offset, length)
            finally:
                with lock:
                    active -= 1

        with patch.object(lsync, 'CHUNK_SIZE', chunk_size), \
                patch.object(lsync, '_copy_chunk', side_effect=serial_tracked_chunk):
            code, _, errors = self.run_sync(jobs=1)
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual((self.dst / 'a.bin').read_bytes(), payload_a)
        self.assertEqual((self.dst / 'b.bin').read_bytes(), payload_b)
        self.assertEqual(max_active, 1)

    def test_large_file_chunk_failure_blocks_delete_and_skips_metadata(self):
        chunk_size = 1024
        src_file = self.src / 'big.bin'
        src_file.write_bytes(b'z' * (chunk_size * 3))
        old_ts = 1_600_000_000_000_000_000
        os.utime(src_file, ns=(old_ts, old_ts))
        (self.dst / 'extra').write_text('keep')
        real_copy_chunk = lsync._copy_chunk

        def failing_chunk(src_path, dst_path, offset, length):
            if offset == chunk_size:
                raise OSError('chunk boom')
            return real_copy_chunk(src_path, dst_path, offset, length)

        with patch.object(lsync, 'CHUNK_SIZE', chunk_size), \
                patch.object(lsync, '_copy_chunk', side_effect=failing_chunk):
            code, output, errors = self.run_sync('--delete', jobs=2)
        self.assertEqual(code, 1)
        self.assertIn('chunk boom', errors)
        self.assertIn('delete skipped', errors)
        self.assertIn('files+0', output)
        self.assertTrue((self.dst / 'extra').exists())
        self.assertNotEqual((self.dst / 'big.bin').stat().st_mtime_ns, old_ts)

    def test_copy_chunk_fallback_when_copy_file_range_unsupported(self):
        chunk_size = 1024
        payload = bytes((i * 17 + 5) % 256 for i in range(chunk_size * 2 + 511))
        (self.src / 'fallback.bin').write_bytes(payload)
        with patch.object(lsync, 'CHUNK_SIZE', chunk_size), \
                patch.object(lsync, '_IO_BUF_SIZE', 256), \
                patch.object(lsync.os, 'copy_file_range', side_effect=OSError(errno.EXDEV, 'cross-device')):
            code, _, errors = self.run_sync(jobs=2)
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual((self.dst / 'fallback.bin').read_bytes(), payload)

    def test_no_chunked_copy_flag_disables_chunking(self):
        chunk_size = 1024
        payload = bytes((i * 19 + 1) % 256 for i in range(chunk_size * 3 + 11))
        (self.src / 'big.bin').write_bytes(payload)
        with patch.object(lsync, 'CHUNK_SIZE', chunk_size), \
                patch.object(lsync, '_copy_chunk', side_effect=AssertionError('chunked copy should be disabled')):
            code, _, errors = self.run_sync('--no-chunked-copy', jobs=2)
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual((self.dst / 'big.bin').read_bytes(), payload)

        # Explicit --chunked-copy enables chunked copying.
        (self.dst / 'big.bin').unlink()
        with patch.object(lsync, 'CHUNK_SIZE', chunk_size), \
                patch.object(lsync.shutil, 'copyfile', side_effect=AssertionError('expected chunked copy')):
            code, _, errors = self.run_sync('--chunked-copy', jobs=2)
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual((self.dst / 'big.bin').read_bytes(), payload)

    def test_single_file_sync_to_file_nested_dir_and_repeat(self):
        src_file = self.src / 'data.bin'
        src_file.write_bytes(b'hello\0world')
        src_file.chmod(0o640)
        timestamp = 1_700_000_000_123_456_789
        os.utime(src_file, ns=(timestamp, timestamp))

        # Copy to a new file path with missing parent directory.
        dst_file = self.root / 'nested' / 'renamed.bin'
        code, output, errors = self.run_sync(src=src_file, dst=dst_file)
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual(dst_file.read_bytes(), b'hello\0world')
        self.assertEqual(stat.S_IMODE(dst_file.stat().st_mode), 0o640)
        self.assertEqual(dst_file.stat().st_mtime_ns, timestamp)
        self.assertIn('files+1', output)

        # Repeating skips copy when size, mtime, and metadata match.
        with patch.object(lsync.shutil, 'copyfile', side_effect=AssertionError('unnecessary copy')):
            code, output, errors = self.run_sync(src=src_file, dst=dst_file)
        self.assertEqual((code, errors), (0, ''))
        self.assertIn('files+0', output)

        # Existing directory or trailing-slash directory receives basename of src.
        code, _, errors = self.run_sync(src=src_file, dst=self.dst)
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual((self.dst / 'data.bin').read_bytes(), b'hello\0world')

        trailing_dir = f"{self.root / 'newdir'}/"
        code, _, errors = self.run_sync(src=src_file, dst=trailing_dir)
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual((self.root / 'newdir' / 'data.bin').read_bytes(), b'hello\0world')

    def test_single_large_file_chunked_copy_symlink_dry_run_and_missing(self):
        chunk_size = 1024
        payload = bytes((i * 23 + 9) % 256 for i in range(chunk_size * 3 + 77))
        big = self.src / 'big.bin'
        big.write_bytes(payload)
        dst_big = self.dst / 'out.bin'
        with patch.object(lsync, 'CHUNK_SIZE', chunk_size), \
                patch.object(lsync.shutil, 'copyfile', side_effect=AssertionError('expected chunked copy')):
            code, _, errors = self.run_sync(src=big, dst=dst_big, jobs=2)
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual(dst_big.read_bytes(), payload)

        # Single symlink is copied as a symlink without following target.
        src_link = self.src / 'mylink'
        src_link.symlink_to('missing-target')
        dst_link = self.dst / 'copied-link'
        code, _, errors = self.run_sync(src=src_link, dst=dst_link)
        self.assertEqual((code, errors), (0, ''))
        self.assertEqual(os.readlink(dst_link), 'missing-target')

        # Dry-run does not create missing parent directory or target file.
        dry_dst = self.root / 'no-create' / 'out.bin'
        code, output, errors = self.run_sync('--dry-run', src=big, dst=dry_dst)
        self.assertEqual((code, errors), (0, ''))
        self.assertFalse(dry_dst.parent.exists())
        self.assertIn('copy    out.bin', output)

        # Missing source exits with code 2.
        code, _, errors = self.run_sync(src=self.root / 'does-not-exist', dst=self.dst / 'x')
        self.assertEqual(code, 2)
        self.assertIn('does-not-exist', errors)


if __name__ == '__main__':
    unittest.main()
