#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Ordinary ACLNN StreamK precision/workspace regression, without torch.

Run on an idle Ascend950 (32 AIC/64 AIV), with a fully built custom OPP vendor:
  python3 test_streamk_workspace_verify.py --vendor /path/to/vendor --device 1
  python3 test_streamk_workspace_verify.py --vendor /path/to/vendor --device 1 --dtype fp16

The default non-transposed M=N=256, K=4096 case must launch key 4098.
Allocate exactly the ACLNN query, not a padded buffer. For the default case,
the verified query layouts are 4 MiB or 8 MiB of partials plus a 512-byte footer.
Other StreamK shapes/SDK layouts run precision checks but explicitly report the
footer check as unsupported. The footer is an in-allocation sentinel, not
an out-of-bounds redzone. SDK logs and receipts remain in --output-dir.
"""

import argparse
import ctypes as c
from ctypes.util import find_library
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest


def bf16_rne(bits):
    if bits & 0x7F800000 == 0x7F800000 and bits & 0x7FFFFF:
        return (bits >> 16) | 0x40  # Preserve NaNs, including tiny FP32 payloads.
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def footer_offset(shape, size):
    if tuple(shape) == (256, 256, 4096) and size in (4194816, 8389120):
        return size - 512
    return None


def verify_footer(data):
    if data != b"\xa5" * 512:
        raise RuntimeError("write beyond the partial-sum workspace region")


def device_processes(text, device):
    if not re.search(rf"^\|\s*{device}\s*\|\s*Ascend950", text, re.M):
        raise RuntimeError("selected physical device is not an Ascend950")
    table = re.split(r"\|\s*NPU ID\s*\|\s*Process id\s*\|", text, maxsplit=1)
    if len(table) != 2:
        raise RuntimeError("unrecognized npu-smi process table; refusing to launch")
    rows = re.findall(r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|", table[1], re.M)
    pids = {int(pid) for dev, pid in rows if int(dev) == device}
    if not pids and not re.search(
        rf"No running processes found in NPU {device}\b", table[1]
    ):
        raise RuntimeError("missing selected device process status")
    return pids


def audit_dispatch(text, vendor, dtype, repeat):
    tag = "BF16" if dtype == "bf16" else "FP16"
    stem = "MatMulV3_ND_ND_ND_ND_" + "_".join([tag] * 4) + "_high_performance"
    registrations = re.findall(
        r"Register Kernel succ[^\n]*binHandle:\s*(0x[0-9a-fA-F]+), bin path:\s*([^\r\n]+)",
        text,
    )
    handles = set()
    for handle, path in registrations:
        path = Path(path.strip()).resolve()
        if path.name == stem + ".o":
            if vendor not in path.parents:
                raise RuntimeError(
                    "built-in/foreign MatMulV3 kernel loaded: " + str(path)
                )
            handles.add(handle)
    bound = re.findall(
        r"Save launch config[^\n]*tilingKey:\s*4098,[^\n]*binHandle:\s*(0x[0-9a-fA-F]+)",
        text,
    )
    launches = re.findall(
        r"StreamLaunchKernelV2:[^\n]*kernel_name=(MatMulV3_[^,\s]+)[^\n]*coreDim=(\d+)[^\n]*schemMode=(\d+)",
        text,
    )
    if not handles or not bound or not set(bound) <= handles:
        raise RuntimeError("missing custom-vendor runtime binHandle binding proof")
    if launches != [(stem + "_4098", "32", "1")] * repeat:
        raise RuntimeError(
            f"expected {repeat} key-4098 launches on 32 AIC, schedule 1; found {launches}"
        )
    return {
        "runtime_key": 4098,
        "launches": len(launches),
        "custom_bin_handles": sorted(handles),
    }


def bind(lib, name, args, result=c.c_int):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, result
    return fn


def check(code, name):
    if code:
        raise RuntimeError(f"{name} failed: {code}")


def run_device(args):
    import numpy as np  # Only device mode needs NumPy; the self-test is stdlib-only.

    vendor = Path(args.vendor).resolve()
    op = c.CDLL(str(vendor / "op_api/lib/libcust_opapi.so"), mode=c.RTLD_GLOBAL)
    dirs = [Path(p) for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    for name in ("CANN_ASCEND_INSTALL_PATH", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        if os.environ.get(name):
            root = Path(os.environ[name])
            dirs.extend((root / "lib64", root / "aarch64-linux/lib64"))
    acl_path = next(
        (str(p / "libascendcl.so") for p in dirs if (p / "libascendcl.so").is_file()),
        "libascendcl.so",
    )
    acl = c.CDLL(acl_path, mode=c.RTLD_GLOBAL)
    ptr, i64p = c.c_void_p, c.POINTER(c.c_int64)
    query = bind(
        op,
        "aclnnMatmulGetWorkspaceSize",
        [ptr, ptr, ptr, c.c_int8, c.POINTER(c.c_uint64), c.POINTER(ptr)],
    )
    launch = bind(op, "aclnnMatmul", [ptr, c.c_uint64, ptr, ptr])

    class DlInfo(c.Structure):
        _fields_ = [
            ("fname", c.c_char_p),
            ("base", ptr),
            ("sname", c.c_char_p),
            ("saddr", ptr),
        ]

    dladdr = bind(
        c.CDLL(find_library("dl") or None), "dladdr", [ptr, c.POINTER(DlInfo)]
    )
    for fn in (query, launch):
        info = DlInfo()
        if not dladdr(c.cast(fn, ptr), c.byref(info)) or not info.fname:
            raise RuntimeError("cannot resolve actual ACLNN symbol owner")
        owner = Path(os.fsdecode(info.fname)).resolve()
        if vendor not in owner.parents:
            raise RuntimeError(
                "ACLNN symbol resolved outside the required vendor: " + str(owner)
            )
        print(json.dumps({"symbol": fn.__name__, "library": str(owner)}), flush=True)

    init = bind(acl, "aclInit", [c.c_char_p])
    soc = bind(acl, "aclrtGetSocName", [], c.c_char_p)
    setdev = bind(acl, "aclrtSetDevice", [c.c_int])
    create_stream = bind(acl, "aclrtCreateStream", [c.POINTER(ptr)])
    sync = bind(acl, "aclrtSynchronizeStream", [ptr])
    malloc = bind(acl, "aclrtMalloc", [c.POINTER(ptr), c.c_size_t, c.c_int])
    free = bind(acl, "aclrtFree", [ptr])
    copy = bind(acl, "aclrtMemcpy", [ptr, c.c_size_t, ptr, c.c_size_t, c.c_int])
    memset = bind(acl, "aclrtMemset", [ptr, c.c_size_t, c.c_int, c.c_size_t])
    create = bind(
        op,
        "aclCreateTensor",
        [i64p, c.c_uint64, c.c_int, i64p, c.c_int64, c.c_int, i64p, c.c_uint64, ptr],
        ptr,
    )
    destroy = bind(op, "aclDestroyTensor", [ptr])
    destroy_stream = bind(acl, "aclrtDestroyStream", [ptr])
    finalize = bind(acl, "aclFinalize", [])
    check(init(None), "aclInit")
    stream, tensors, allocations = ptr(), [], []

    def alloc(size):
        gm = ptr()
        check(malloc(c.byref(gm), size, 0), "aclrtMalloc")
        allocations.append(gm)
        return gm

    def encode(x):
        if args.dtype == "fp16":
            return x.astype(np.float16).view(np.uint16)
        return np.fromiter(
            (bf16_rne(int(b)) for b in x.view(np.uint32).flat), dtype=np.uint16
        ).reshape(x.shape)

    def decode(x):
        return (
            (x.astype(np.uint32) << 16).view(np.float32)
            if args.dtype == "bf16"
            else x.view(np.float16).astype(np.float32)
        )

    def order(x):
        return np.where(
            x & 0x8000, 0xFFFF - x.astype(np.int32), x.astype(np.int32) + 0x8000
        )

    try:
        check(setdev(args.device), "aclrtSetDevice")
        soc_name = (soc() or b"").decode()
        if "950" not in soc_name:
            raise RuntimeError("requires Ascend950, found " + soc_name)
        check(create_stream(c.byref(stream)), "aclrtCreateStream")
        m, n, k = args.shape
        rng = np.random.default_rng(813)
        av = encode(rng.uniform(-0.5, 0.5, (m, k)).astype(np.float32))
        bv = encode(rng.uniform(-0.5, 0.5, (k, n)).astype(np.float32))
        out = np.empty((m, n), dtype=np.uint16)
        reference = decode(av) @ decode(bv)
        expected = encode(reference)
        expected_value = decode(expected)
        for host in (av, bv, out):
            gm = alloc(host.nbytes)
            if host is not out:
                check(
                    copy(gm, host.nbytes, host.ctypes.data, host.nbytes, 1), "H2D input"
                )
            shape = (c.c_int64 * 2)(*host.shape)
            strides = (c.c_int64 * 2)(host.shape[1], 1)
            tensor = create(
                shape, 2, 27 if args.dtype == "bf16" else 1, strides, 0, 2, shape, 2, gm
            )
            if not tensor:
                raise RuntimeError("aclCreateTensor returned null")
            tensors.append(tensor)
        output_gm = gm
        records = []
        for repeat in range(args.repeat):
            size, executor = c.c_uint64(), ptr()
            check(
                query(*tensors, 0, c.byref(size), c.byref(executor)),
                "aclnnMatmulGetWorkspaceSize",
            )
            workspace = alloc(size.value) if size.value else ptr()
            check(memset(output_gm, out.nbytes, 0xFF, out.nbytes), "poison output")
            if size.value:
                check(
                    memset(workspace, size.value, 0xA5, size.value), "poison workspace"
                )
            record = {
                "repeat": repeat,
                "queried_bytes": size.value,
                "allocated_bytes": size.value,
                "raw_workspace": hex(workspace.value or 0),
                "footer": "unsupported shape/query layout",
            }
            print(json.dumps(record), flush=True)
            check(launch(workspace, size.value, executor, stream), "aclnnMatmul")
            check(sync(stream), "aclrtSynchronizeStream")
            check(
                copy(out.ctypes.data, out.nbytes, output_gm, out.nbytes, 2),
                "D2H output",
            )
            offset = footer_offset(args.shape, size.value)
            if offset is not None:
                footer = c.create_string_buffer(512)
                check(
                    copy(c.addressof(footer), 512, workspace.value + offset, 512, 2),
                    "D2H workspace footer",
                )
                verify_footer(footer.raw)
                record["footer"] = f"512 bytes unchanged at offset {offset}"
            actual = decode(out)
            ulp = np.abs(order(out) - order(expected))
            ok = np.isfinite(actual) & (
                np.isclose(actual, expected_value, rtol=1e-3, atol=1e-3) | (ulp <= 1)
            )
            record.update(
                failed_elements=int(np.count_nonzero(~ok)),
                max_ulp=int(np.max(ulp)),
                max_abs_error=float(np.max(np.abs(actual - reference))),
            )
            print(json.dumps(record), flush=True)
            if not np.all(ok):
                raise RuntimeError("CPU FP32 MatMul + RNE output reference mismatch")
            records.append(record)
        (Path(args.output_dir) / "precision.json").write_text(
            json.dumps(records, indent=2) + "\n"
        )
    finally:
        for tensor in tensors:
            destroy(tensor)
        for gm in reversed(allocations):
            free(gm)
        if stream.value:
            destroy_stream(stream)
        finalize()  # Release only this process's resources; never reset a shared device.


def run_guarded(args):
    for name in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"):
        if os.environ.get(name):
            raise RuntimeError(f"unset {name}: --device must be a physical npu-smi ID")
    vendor = Path(args.vendor).resolve(strict=True)
    library = vendor / "op_api/lib/libcust_opapi.so"
    if not library.is_file():
        raise RuntimeError("required custom ACLNN library not found: " + str(library))
    output = (
        Path(args.output_dir)
        if args.output_dir
        else Path(tempfile.mkdtemp(prefix="streamk-workspace-"))
    )
    output.mkdir(parents=True, exist_ok=True)
    output = output.resolve()
    if any(output.iterdir()):
        raise RuntimeError(
            "--output-dir must be empty to exclude stale dispatch evidence"
        )
    env = os.environ.copy()
    env.update(
        ASCEND_CUSTOM_OPP_PATH=str(vendor),
        LD_PRELOAD=str(library),
        ASCEND_GLOBAL_LOG_LEVEL="0",
        ASCEND_SLOG_PRINT_TO_STDOUT="0",
        ASCEND_PROCESS_LOG_PATH=str(output),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--vendor",
        str(vendor),
        "--device",
        str(args.device),
        "--dtype",
        args.dtype,
        "--repeat",
        str(args.repeat),
        "--shape",
        *map(str, args.shape),
        "--output-dir",
        str(output),
    ]
    samples = []

    def sample(phase, own=None):
        text = subprocess.check_output(["npu-smi", "info"], text=True, timeout=15)
        pids = device_processes(text, args.device)
        samples.append(
            {
                "phase": phase,
                "time": time.time(),
                "own_pid": own,
                "pids": sorted(pids),
                "raw": text,
            }
        )
        (output / "process_guard.json").write_text(json.dumps(samples, indent=2) + "\n")
        if pids - {own}:
            raise RuntimeError(
                f"foreign processes on selected device: {sorted(pids - {own})}"
            )

    sample("before")
    print(json.dumps({"output_dir": str(output), "command": command}), flush=True)
    with (output / "worker.log").open("w") as log:
        child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            start = time.monotonic()
            while child.poll() is None:
                sample("during", child.pid)
                if time.monotonic() - start > args.timeout:
                    raise TimeoutError("device regression exceeded --timeout")
                time.sleep(0.5)
            if child.returncode:
                raise RuntimeError(
                    f"device worker exited {child.returncode}; see {output / 'worker.log'}"
                )
        finally:
            if child.poll() is None:
                child.kill()  # Only our own worker; never signal any foreign process.
                child.wait()
            sample("after", child.pid)
    logs = list((output / "debug/plog").glob(f"plog-{child.pid}_*.log"))
    text = "\n".join(path.read_text(errors="replace") for path in logs)
    audit = audit_dispatch(text, vendor, args.dtype, args.repeat)
    records = json.loads((output / "precision.json").read_text())
    audit["footer_guard_validated"] = bool(records) and all(
        footer_offset(args.shape, record["queried_bytes"]) is not None
        and record["footer"]
        == f"512 bytes unchanged at offset {footer_offset(args.shape, record['queried_bytes'])}"
        for record in records
    )
    if not audit["footer_guard_validated"]:
        print(
            "Footer guard unsupported for this shape/query layout; precision and dispatch checked only.",
            flush=True,
        )
    (output / "dispatch.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"passed": True, "output_dir": str(output), **audit}), flush=True)


class SelfTest(unittest.TestCase):
    def test_bf16_rne(self):
        for bits, expected in (
            (0x3F808000, 0x3F80),
            (0x3F818000, 0x3F82),
            (0xBF818000, 0xBF82),
            (0x7F800001, 0x7FC0),
            (0x7F800000, 0x7F80),
            (0x80000000, 0x8000),
        ):
            self.assertEqual(bf16_rne(bits), expected)

    def test_footer(self):
        self.assertEqual(footer_offset((256, 256, 4096), 4194816), 4194304)
        self.assertEqual(footer_offset((256, 256, 4096), 8389120), 8388608)
        self.assertIsNone(footer_offset((256, 256, 4096), 4194304))
        self.assertIsNone(footer_offset((256, 256, 4096), 8388608))
        self.assertIsNone(footer_offset((128, 256, 4096), 8389120))
        verify_footer(b"\xa5" * 512)
        for bad in (b"\xa5" * 511, b"\xa5" * 511 + b"\x00"):
            with self.assertRaises(RuntimeError):
                verify_footer(bad)

    def test_process_table(self):
        text = "| 1 | Ascend950DT | OK |\n| NPU ID | Process id |\n| 1 | 123 | python |"
        self.assertEqual(device_processes(text, 1), {123})
        idle = text.rsplit("\n", 1)[0] + "\n| No running processes found in NPU 1 |"
        self.assertEqual(device_processes(idle, 1), set())
        with self.assertRaises(RuntimeError):
            device_processes(text.split("| NPU ID")[0], 1)

    def test_no_fallback(self):
        vendor = (Path.cwd() / "streamk-self-test-vendor").resolve()
        stem = "MatMulV3_ND_ND_ND_ND_BF16_BF16_BF16_BF16_high_performance"
        text = (
            f"Register Kernel succ on dev[1], binHandle: 0xabc, bin path: {vendor / (stem + '.o')}\n"
            "Save launch config to cache, tilingKey: 4098, binHandle: 0xabc\n"
            f"StreamLaunchKernelV2: kernel_name={stem}_4098, coreDim=32, schemMode=1\n"
        )
        self.assertEqual(audit_dispatch(text, vendor, "bf16", 1)["runtime_key"], 4098)
        self.assertEqual(
            audit_dispatch(text.replace("BF16", "FP16"), vendor, "fp16", 1)["launches"],
            1,
        )
        for invalid in (
            text.replace("_4098,", "_2,"),
            text.replace("coreDim=32", "coreDim=8"),
            text.replace(str(vendor), str(vendor.parent / "built-in")),
            text.replace("StreamLaunchKernelV2:", "ParseKernelMetaData:"),
        ):
            with self.assertRaises(RuntimeError):
                audit_dispatch(invalid, vendor, "bf16", 1)
        with self.assertRaises(RuntimeError):
            audit_dispatch("tilingkey:4098", Path.cwd(), "bf16", 1)
        with self.assertRaises(RuntimeError):
            audit_dispatch(text, vendor, "bf16", 2)

    def test_invalid_shape(self):
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--vendor",
            "unused",
            "--device",
            "0",
            "--shape",
        ]
        for shape in (
            (0, 256, 4096),
            (-1, 256, 4096),
            (2147483648, 1, 1),
            (65536, 65536, 65536),
        ):
            result = subprocess.run(
                command + list(map(str, shape)),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--vendor", help="required custom OPP vendor root, never built-in OPP"
    )
    parser.add_argument(
        "--device", type=int, help="required idle physical Ascend950 ID"
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--shape", type=int, nargs=3, metavar=("M", "N", "K"), default=(256, 256, 4096)
    )
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument(
        "--output-dir",
        help="empty evidence directory; default: a new temporary directory",
    )
    parser.add_argument(
        "--self-test", action="store_true", help="stdlib-only checks; no ACL/NPU access"
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.self_test:
        return (
            not unittest.TextTestRunner(verbosity=2)
            .run(unittest.defaultTestLoader.loadTestsFromTestCase(SelfTest))
            .wasSuccessful()
        )
    if not args.vendor or args.device is None:
        parser.error("--vendor and --device are required outside --self-test")
    if (
        args.device < 0
        or args.repeat < 1
        or args.timeout <= 0
        or any(d < 1 or d > 2147483647 for d in args.shape)
    ):
        parser.error(
            "device must be nonnegative; repeat, timeout and int32 shape must be positive"
        )
    m, n, k = args.shape
    if 2 * (m * k + k * n + m * n) > 1 << 30:
        parser.error("test inputs/output exceed the 1 GiB safety limit")
    if args.worker:
        run_device(args)
    else:
        run_guarded(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
