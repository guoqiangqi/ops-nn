"""Mocked inotify/proc parser tests; no Linux observer or device is started."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import vendor_access as V


def event(wd=7, mask=V.IN_OPEN, name=b'kernel.o'):
    payload = name + b'\x00' if name else b''
    payload += b'\x00' * ((-len(payload)) % 4)
    return V.HEADER.pack(wd, mask, 0, len(payload)) + payload


class VendorAccessTests(unittest.TestCase):
    def test_parse_named_and_directory_access(self):
        events = V.parse_events(event(mask=V.IN_OPEN | V.IN_ACCESS) +
                                 event(mask=V.IN_OPEN | V.IN_ISDIR, name=b''), {7: 'kernels'})
        self.assertEqual(events[0]['relative_path'], 'kernels/kernel.o')
        self.assertEqual(events[0]['events'], ['IN_OPEN', 'IN_ACCESS'])
        self.assertTrue(events[1]['is_directory'])

    def test_incomplete_invalidated_unknown_or_overflow_is_error(self):
        for data in (b'x', event()[:-1], event(wd=-1, mask=V.IN_Q_OVERFLOW),
                     event(mask=V.IN_IGNORED), event(mask=V.IN_UNMOUNT), event(wd=8)):
            with self.assertRaises(RuntimeError):
                V.parse_events(data, {7: ''})

    def test_maps_only_vendor_and_candidate_library(self):
        maps = ('100-200 r-xp 0000 00:00 1 /vendor/kernels/kernel.o\n'
                '200-300 r--p 0000 00:00 2 /candidate/entry.so (deleted)\n'
                '300-400 r-xp 0000 00:00 3 /vendor-other/unrelated.so\n'
                '400-500 rw-p 0000 00:00 0 [heap]\n')
        rows = V.parse_maps(maps, '/vendor', '/candidate/entry.so')
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[1]['deleted'])

    def test_non_linux_refused_explicitly(self):
        with patch.object(V.sys, 'platform', 'darwin'), self.assertRaisesRegex(RuntimeError, 'requires Linux'):
            V.VendorAccessTrace('/unused', '/unused')

    def observer(self):
        result = object.__new__(V.VendorAccessTrace)
        result.fd, result.watches, result.started = 99, {7: 'kernels'}, 1
        result.root, result.entry = Path('/vendor'), Path('/candidate/entry.so')
        return result

    def test_finish_drains_records_maps_and_closes(self):
        observer = self.observer()
        with patch.object(Path, 'read_text', return_value=''), \
             patch.object(V.os, 'read', side_effect=[event(), BlockingIOError]), \
             patch.object(V.os, 'close') as close:
            result = observer.finish()
        close.assert_called_once_with(99)
        self.assertIsNone(observer.fd)
        self.assertEqual(result['status'], 'observed')
        self.assertEqual(result['events'][0]['relative_path'], 'kernels/kernel.o')
        self.assertIn('not_kernel_dispatch_proof', result['evidence'])

    def test_overflow_closes_and_does_not_return_success(self):
        observer = self.observer()
        with patch.object(Path, 'read_text', return_value=''), \
             patch.object(V.os, 'read', return_value=event(wd=-1, mask=V.IN_Q_OVERFLOW)), \
             patch.object(V.os, 'close') as close, self.assertRaisesRegex(RuntimeError, 'IN_Q_OVERFLOW'):
            observer.finish()
        close.assert_called_once_with(99)

    def test_add_watch_failure_closes_fd(self):
        observer = self.observer()
        observer.fd = None
        observer.directories = [Path('/vendor'), Path('/vendor/kernels')]
        libc = SimpleNamespace(inotify_init1=Mock(return_value=88),
                               inotify_add_watch=Mock(side_effect=[7, -1]))
        with patch.object(V.ctypes, 'CDLL', return_value=libc), \
             patch.object(V.os, 'close') as close, self.assertRaisesRegex(OSError, 'inotify_add_watch'):
            observer.start()
        close.assert_called_once_with(88)

    def test_capture_flag_refuses_other_backend_before_any_runtime_import(self):
        import run_npu_full500 as runner
        argv = ['run_npu_full500.py', '--backend', 'raw_diagnostic', '--capture-vendor-access',
                '--testkit', '/unused', '--library-sha256', '0'*64, '--source-commit', 'unused',
                '--environment-profile', '/unused', '--environment-profile-sha256', '0'*64, '--out', '/unused']
        with patch.object(runner.sys, 'argv', argv), self.assertRaisesRegex(RuntimeError, 'requires --backend aclnn'):
            runner.main()


if __name__ == '__main__':
    unittest.main(verbosity=2)
