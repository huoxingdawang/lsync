import contextlib
import io
import multiprocessing
import os
import stat
import sys
import tempfile
import threading
import unittest
import warnings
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

    def run_sync(self, *options, dst=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ['lsync', str(self.src), str(dst or self.dst), '--jobs', '2', *options]
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), \
                warnings.catch_warnings():
            # Copy workers are forked from a process that has scan threads.
            warnings.filterwarnings('ignore', message=r'This process .* is multi-threaded', category=DeprecationWarning)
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
        copied = multiprocessing.Event()
        real_scandir, real_copyfile = os.scandir, lsync.shutil.copyfile

        def wait_for_copy(path):
            if Path(path) == self.src / 'sub' and not copied.wait(timeout=10):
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


if __name__ == '__main__':
    unittest.main()
