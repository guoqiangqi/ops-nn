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
Test for the Sleep operator using the ACLNN C API.

The custom operator package is installed and discovered by the framework: torch_npu
loads every vendor aclnn library under ASCEND_CUSTOM_OPP_PATH / opp/vendors on the first
NPU kernel launch, and hands out the current device and stream. This script therefore
never names or dlopen()s a library itself; it looks the aclnn entry points up among the
modules the framework has already loaded.

Install the custom package first, then run:

    bash build.sh --pkg --experimental --ops=sleep --vendor_name=custom
    ./build_out/cann-ops-nn-custom_linux*.run --force
    python3 test_sleep_aclnn.py
"""

import ctypes
import os
import re
import time

import torch
import torch_npu


# ACL status code for success.
ACL_SUCCESS = 0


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


def load_aclnn():
    """Resolve aclnnSleep from the libraries the framework loaded.

    torch_npu maps the vendor aclnn libraries when it launches its first kernel, so
    warm up only if nothing has run yet. Allocation alone (torch.empty) does not
    trigger the load.
    """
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

    # RTLD_NOLOAD attaches to the module the framework already mapped instead of
    # loading it again.
    for path in libraries:
        lib = ctypes.CDLL(path, mode=os.RTLD_LAZY | os.RTLD_NOLOAD)
        if hasattr(lib, "aclnnSleepGetWorkspaceSize"):
            return lib
    raise RuntimeError(
        "aclnnSleep was not found in %s. The installed custom package does not contain "
        "the Sleep operator." % ", ".join(libraries)
    )


def test_sleep():
    """Test the aclnnSleep operator."""

    print("=" * 60)
    print("Sleep Operator ACLNN API Test")
    print("=" * 60)

    print("\nResolving aclnnSleep from the libraries loaded by the framework...")
    libaclnn = load_aclnn()
    print("aclnnSleep resolved.")

    libaclnn.aclnnSleepGetWorkspaceSize.argtypes = [
        ctypes.c_int64,                          # cycles
        ctypes.POINTER(ctypes.c_uint64),         # workspaceSize
        ctypes.POINTER(ctypes.c_void_p)          # executor
    ]
    libaclnn.aclnnSleepGetWorkspaceSize.restype = ctypes.c_int

    libaclnn.aclnnSleep.argtypes = [
        ctypes.c_void_p,     # workspace
        ctypes.c_uint64,     # workspaceSize
        ctypes.c_void_p,     # executor
        ctypes.c_void_p      # stream
    ]
    libaclnn.aclnnSleep.restype = ctypes.c_int

    # The device and stream are owned by torch_npu; no aclInit/aclrtSetDevice here.
    stream = ctypes.c_void_p(torch_npu.npu.current_stream().npu_stream)

    # freq = 1650 MHz, expected time = cycles / 1.65e9
    FREQ_HZ = 1.65e9
    test_cycles = [0, 165000, 1650000, 16500000, 165000000, 1650000000]
    print(f"\n--- Test Cases (freq = {FREQ_HZ/1e6:.0f} MHz) ---")

    for cycles in test_cycles:
        workspace_size = ctypes.c_uint64(0)
        executor = ctypes.c_void_p(0)

        ret = libaclnn.aclnnSleepGetWorkspaceSize(
            ctypes.c_int64(cycles),
            ctypes.byref(workspace_size),
            ctypes.byref(executor)
        )
        assert ret == ACL_SUCCESS, f"GetWorkspaceSize failed for cycles={cycles}: {ret}"
        assert workspace_size.value == 0, f"Expected workspaceSize=0, got {workspace_size.value}"

        workspace_addr = ctypes.c_void_p(0)

        start = time.time()
        ret = libaclnn.aclnnSleep(workspace_addr, workspace_size, executor, stream)
        assert ret == ACL_SUCCESS, f"Sleep failed for cycles={cycles}: {ret}"

        torch.npu.synchronize()

        elapsed = time.time() - start
        expected = cycles / FREQ_HZ
        print(f"  sleep({cycles:>12d}) -> OK  elapsed: {elapsed:.4f}s  expected: {expected:.4f}s")

    print("\n" + "=" * 60)
    print("All Sleep operator tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    test_sleep()
