# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
Test for the Sleep operator in a torch program.

Sleep has no tensor inputs or outputs, so it cannot be dispatched to the NPU backend
by Torch's dispatcher: with no tensor argument there is no device to dispatch on.
The aclnnSleep entry points are therefore called directly, but the custom operator
package itself is discovered by the framework -- torch_npu loads the vendor aclnn
libraries and owns the device and stream, so nothing here names or dlopen()s a
library.

Install the custom package first, then run:

    bash build.sh --pkg --experimental --ops=sleep --vendor_name=custom
    ./build_out/cann-ops-nn-custom_linux*.run --force
    python3 test_sleep_pybind.py
"""

import ctypes
import os
import re
import sys
import time

import torch
import torch_npu


# ACL status code for success.
ACL_SUCCESS = 0

# Resolved aclnnSleep module, cached for the process lifetime.
_ACLNN_SLEEP = None


# ============================================================
# ACLNN API resolved from the libraries the framework loaded
# ============================================================

# A map line is: address perms offset dev inode [padding] path, and the kernel pads
# the path so that it starts at a fixed column when it is short. The path itself may
# contain spaces, so it must not be recovered by splitting on whitespace.
_MAP_PATH_RE = re.compile(r"^\S+\s+\S+\s+\S+\s+\S+\s+\d+\s*(.*)$")

# Renaming or replacing a mapped file (a reinstall of the operator package does this)
# makes the kernel report the mapping as "path (deleted)", while the library stays
# usable. The suffix has to be stripped before the path is used.
_MAP_DELETED_SUFFIX = " (deleted)"


def _is_aclnn_library(path):
    """Tell whether a mapped file is one of the aclnn libraries the framework loads.

    Matched on the file name rather than on a library name, so this script does not
    depend on which vendor supplied the operator package.
    """
    return os.path.isabs(path) and os.path.splitext(path)[0].endswith("_opapi")


def _loaded_aclnn_libraries():
    """Return the aclnn libraries torch_npu has already mapped into this process."""
    libraries = set()
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="surrogateescape") as maps:
            for line in maps:
                match = _MAP_PATH_RE.match(line.rstrip("\n"))
                if match is None:
                    continue
                path = match.group(1)
                if path.endswith(_MAP_DELETED_SUFFIX):
                    path = path[: -len(_MAP_DELETED_SUFFIX)]
                if _is_aclnn_library(path):
                    libraries.add(path)
    except FileNotFoundError:
        # Not a Linux kernel exposing /proc (some containers), so nothing can be
        # enumerated; the caller reports the missing operator package.
        return []
    return sorted(libraries)


def _load_aclnn_sleep():
    """Resolve aclnnSleep among the loaded libraries, once per process.

    Running one throwaway NPU kernel makes torch_npu load the vendor aclnn libraries,
    so the lookup does not depend on any earlier operation in the caller. Allocation
    alone (torch.empty) does not trigger the load.
    """
    global _ACLNN_SLEEP

    if _ACLNN_SLEEP is not None:
        return _ACLNN_SLEEP

    torch.npu.set_device(0)

    libraries = _loaded_aclnn_libraries()
    if not libraries:
        torch.randn(1, device="npu").add_(1)
        torch.npu.synchronize()
        libraries = _loaded_aclnn_libraries()

    assert libraries, (
        "torch_npu did not load any vendor aclnn library. Install the custom operator "
        "package built with --experimental, and make sure ASCEND_CUSTOM_OPP_PATH or "
        "opp/vendors points at it."
    )

    for path in libraries:
        # RTLD_NOLOAD attaches to the module the framework already mapped instead of
        # loading it again.
        lib = ctypes.CDLL(path, mode=os.RTLD_LAZY | os.RTLD_NOLOAD)
        if not hasattr(lib, "aclnnSleepGetWorkspaceSize"):
            continue
        lib.aclnnSleepGetWorkspaceSize.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.aclnnSleepGetWorkspaceSize.restype = ctypes.c_int
        lib.aclnnSleep.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p
        ]
        lib.aclnnSleep.restype = ctypes.c_int
        _ACLNN_SLEEP = lib
        return lib

    raise RuntimeError(
        "aclnnSleep was not found in %s. The installed custom package does not contain "
        "the Sleep operator." % ", ".join(libraries)
    )


class SleepOp:
    """Python wrapper for the Sleep operator backed by the framework-loaded aclnn."""

    def sleep(self, cycles):
        """Execute sleep on the NPU device."""
        libaclnn = _load_aclnn_sleep()

        workspace_size = ctypes.c_uint64(0)
        executor = ctypes.c_void_p(0)

        ret = libaclnn.aclnnSleepGetWorkspaceSize(
            ctypes.c_int64(cycles),
            ctypes.byref(workspace_size),
            ctypes.byref(executor)
        )
        if ret != ACL_SUCCESS:
            raise RuntimeError(f"aclnnSleepGetWorkspaceSize failed: {ret}")

        assert workspace_size.value == 0, f"Expected workspaceSize=0, got {workspace_size.value}"

        # The device and stream are owned by torch_npu; no aclInit/aclrtSetDevice here.
        stream = ctypes.c_void_p(torch_npu.npu.current_stream().npu_stream)

        ret = libaclnn.aclnnSleep(
            ctypes.c_void_p(0),       # workspace
            workspace_size,
            executor,
            stream
        )
        if ret != ACL_SUCCESS:
            raise RuntimeError(f"aclnnSleep failed: {ret}")

        return True


# ============================================================
# Torch-like interface: torch.npu.sleep(cycles)
# ============================================================

def _monkey_patch_torch_sleep():
    """Monkey-patch torch to provide torch.npu.sleep() for compatibility."""
    _sleep_op = SleepOp()

    def npu_sleep(cycles):
        """Sleep for `cycles` device cycles. Compatible with torch.cuda._sleep."""
        if not torch.npu.is_available():
            raise RuntimeError("NPU device not available")
        _sleep_op.sleep(cycles)

    # Attach to torch.npu module
    torch.npu.sleep = npu_sleep
    return npu_sleep


# ============================================================
# Test functions
# ============================================================

def test_direct_aclnn():
    """Test the Sleep operator via the aclnn API."""
    print("=" * 60)
    print("Test 1: ACLNN API")
    print("=" * 60)

    op = SleepOp()
    FREQ_HZ = 1.65e9  # 1650 MHz
    test_cycles = [0, 165000, 1650000, 16500000, 165000000, 1650000000]

    for cycles in test_cycles:
        start = time.time()
        op.sleep(cycles)
        torch.npu.synchronize()
        elapsed = time.time() - start
        expected = cycles / FREQ_HZ
        print(f"  sleep({cycles:>12d}) -> OK  elapsed: {elapsed:.4f}s  expected: {expected:.4f}s")

    print("ACLNN API test passed.\n")


def test_torch_interface():
    """Test the torch.npu.sleep interface."""
    print("=" * 60)
    print("Test 2: Torch Interface (torch.npu.sleep)")
    print("=" * 60)

    _monkey_patch_torch_sleep()

    assert hasattr(torch.npu, 'sleep'), "torch.npu.sleep not registered"
    print("torch.npu.sleep interface registered.")

    FREQ_HZ = 1.65e9
    test_cycles = [0, 165000, 1650000, 165000000]
    for cycles in test_cycles:
        start = time.time()
        torch.npu.sleep(cycles)
        torch.npu.synchronize()
        elapsed = time.time() - start
        expected = cycles / FREQ_HZ
        print(f"  torch.npu.sleep({cycles:>12d}) -> OK  elapsed: {elapsed:.4f}s  expected: {expected:.4f}s")

    print("Torch interface test passed.\n")


def test_stream_context():
    """Test sleep within a custom stream context."""
    print("=" * 60)
    print("Test 3: Stream Context Test")
    print("=" * 60)

    _monkey_patch_torch_sleep()

    with torch.npu.device(0):
        # Test in default stream
        print("Default stream: ", end="")
        torch.npu.sleep(100000)
        torch.npu.synchronize()
        print("OK")

        # Test in custom stream
        print("Custom stream:  ", end="")
        s = torch_npu.npu.Stream()
        with torch_npu.npu.stream(s):
            torch.npu.sleep(100000)
        torch.npu.synchronize()
        print("OK")

    print("Stream context test passed.\n")


def test_multiple_calls():
    """Test multiple consecutive sleep calls."""
    print("=" * 60)
    print("Test 4: Multiple Consecutive Calls")
    print("=" * 60)

    _monkey_patch_torch_sleep()

    for i in range(5):
        # Simulate a typical usage pattern of test kernels
        torch.npu.sleep(100000)
        # In real tests, you'd interleave with other operations
        a = torch.randn(100, 100, device="npu")
        b = torch.randn(100, 100, device="npu")
        c = a + b
        print(f"  Iteration {i + 1}: sleep + compute -> OK")

    torch.npu.synchronize()
    print("Multiple calls test passed.\n")


def main():
    """Main test entry point."""
    if not torch.npu.is_available():
        print("SKIP: NPU device not available")
        return 1

    print(f"Device: {torch_npu.npu.get_device_name()}")
    print(f"Torch:  {torch.__version__}")
    print()

    try:
        test_direct_aclnn()
        test_torch_interface()
        test_stream_context()
        test_multiple_calls()
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print("=" * 60)
    print("All Sleep operator tests passed!")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
