"""Linux inotify observations, not process-attributed kernel-dispatch proof.

ABI constants/record layout: Linux include/uapi/linux/inotify.h
https://raw.githubusercontent.com/torvalds/linux/master/include/uapi/linux/inotify.h
"""
import ctypes
import os
from pathlib import Path, PurePosixPath
import re
import struct
import sys
import time

IN_ACCESS = 0x00000001
IN_OPEN = 0x00000020
IN_UNMOUNT = 0x00002000
IN_Q_OVERFLOW = 0x00004000
IN_IGNORED = 0x00008000
IN_ISDIR = 0x40000000
HEADER = struct.Struct('=iIII')


def parse_events(data, watches):
    events, offset = [], 0
    while offset < len(data):
        if len(data) - offset < HEADER.size:
            raise RuntimeError('Truncated inotify event header')
        wd, mask, cookie, length = HEADER.unpack_from(data, offset)
        offset += HEADER.size
        if offset + length > len(data):
            raise RuntimeError('Truncated inotify event name')
        payload = data[offset:offset + length]
        offset += length
        if mask & IN_Q_OVERFLOW:
            raise RuntimeError('IN_Q_OVERFLOW: vendor-access observation is incomplete')
        if mask & (IN_UNMOUNT | IN_IGNORED):
            raise RuntimeError('Vendor-access watch invalidated or unmounted')
        if wd not in watches:
            raise RuntimeError(f'Unknown inotify watch descriptor {wd}')
        if length and b'\x00' not in payload:
            raise RuntimeError('Inotify event name is not null terminated')
        name = os.fsdecode(payload.split(b'\x00', 1)[0]) if length else ''
        if '/' in name or name in ('.', '..'):
            raise RuntimeError('Invalid inotify relative filename')
        relative = str(PurePosixPath(watches[wd]) / name)
        kinds = [label for value, label in ((IN_OPEN, 'IN_OPEN'), (IN_ACCESS, 'IN_ACCESS')) if mask & value]
        if not kinds:
            raise RuntimeError(f'Unexpected inotify event mask {mask:#x}')
        events.append(dict(relative_path=relative, events=kinds, mask=mask,
                           cookie=cookie, is_directory=bool(mask & IN_ISDIR)))
    return events


def parse_maps(text, vendor_root, entry_library):
    vendor, entry = PurePosixPath(vendor_root), PurePosixPath(entry_library)
    result = []
    for line in text.splitlines():
        parts = line.split(None, 5)
        if len(parts) != 6 or not parts[5].startswith('/'):
            continue
        mapped = re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), parts[5])
        deleted = mapped.endswith(' (deleted)')
        path = PurePosixPath(mapped.removesuffix(' (deleted)'))
        if path == entry or path.is_relative_to(vendor):
            result.append(dict(path=str(path), deleted=deleted, permissions=parts[1],
                               address_range=parts[0], offset=parts[2]))
    return result


class VendorAccessTrace:
    def __init__(self, vendor_root, entry_library):
        if sys.platform != 'linux':
            raise RuntimeError('Vendor-access capture requires Linux inotify and /proc/self/maps')
        self.root = Path(vendor_root).resolve(strict=True)
        self.entry = Path(entry_library).resolve(strict=True)
        if not self.root.is_dir() or not self.entry.is_file():
            raise RuntimeError('Vendor-access capture requires an existing vendor directory and entry library')
        # Enumerate BEFORE any watch exists, so our own directory scans are not runtime events.
        self.directories = [self.root]
        for path in sorted(self.root.rglob('*')):
            if path.is_symlink() and (not path.resolve().is_relative_to(self.root) or path.is_dir()):
                raise RuntimeError('Vendor-access capture refuses escaping/directory symlinks')
            if path.is_dir():
                self.directories.append(path)
        self.fd = None
        self.watches = {}

    def start(self):
        if self.fd is not None:
            raise RuntimeError('Vendor-access capture already started')
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            initialize, add_watch = libc.inotify_init1, libc.inotify_add_watch
        except (AttributeError, OSError) as exc:
            raise RuntimeError('Linux libc inotify API unavailable') from exc
        initialize.argtypes, initialize.restype = [ctypes.c_int], ctypes.c_int
        add_watch.argtypes, add_watch.restype = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32], ctypes.c_int
        fd = initialize(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd < 0:
            raise OSError(ctypes.get_errno(), 'inotify_init1 failed')
        self.fd = fd
        try:
            for directory in self.directories:
                wd = add_watch(fd, os.fsencode(directory), IN_OPEN | IN_ACCESS)
                if wd < 0:
                    raise OSError(ctypes.get_errno(), f'inotify_add_watch failed for {directory}')
                self.watches[wd] = directory.relative_to(self.root).as_posix()
            self.started = time.monotonic_ns()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.fd is not None:
            fd, self.fd = self.fd, None
            os.close(fd)

    def finish(self):
        if self.fd is None:
            raise RuntimeError('Vendor-access capture was not started')
        try:
            maps = parse_maps(Path('/proc/self/maps').read_text(), self.root, self.entry)
            events, total_bytes = [], 0
            while True:
                try:
                    data = os.read(self.fd, 65536)
                except BlockingIOError:
                    break
                if not data:
                    raise RuntimeError('Unexpected EOF from inotify')
                total_bytes += len(data)
                if total_bytes > 32 * 1024 * 1024:
                    raise RuntimeError('Vendor-access observation exceeded explicit 32MiB limit')
                events.extend(parse_events(data, self.watches))
            return dict(status='observed', observer_pid=os.getpid(), watch_directories=len(self.watches),
                        started_monotonic_ns=self.started, finished_monotonic_ns=time.monotonic_ns(),
                        events=events, mapped_libraries=maps,
                        observation_scope='after_input_transfer_before_lstm_until_post_sync',
                        evidence='filesystem_access_and_process_maps_not_kernel_dispatch_proof',
                        caveats=['inotify has no PID attribution; other processes may trigger events',
                                 'events may be coalesced and caches may yield no new file accesses',
                                 'manifest hashing and directory enumeration precede all watches'])
        finally:
            self.close()
