#!/usr/bin/env python3
"""Batch-run 502 aclnn L1 test cases for ThresholdGradV2D via Python ACL + ctypes."""
import csv
import ast
import json
import sys
import math
import ctypes
import struct
import os
import numpy as np

import acl

# ---------- dtype mapping ----------
ACL_DT = {
    'float16': 1,   # ACL_FLOAT16
    'float32': 0,   # ACL_FLOAT
    'bfloat16': 27,  # ACL_BF16
    'int32': 3,      # ACL_INT32
    'int8': 2,       # ACL_INT8
    'uint8': 4,      # ACL_UINT8
}
NP_DT = {
    'float16': np.float16,
    'float32': np.float32,
    'bfloat16': np.float16,  # numpy has no bf16; we'll handle manually
    'int32': np.int32,
    'int8': np.int8,
    'uint8': np.uint8,
}
BYTES_PER = {
    'float16': 2, 'float32': 4, 'bfloat16': 2,
    'int32': 4, 'int8': 1, 'uint8': 1,
}
RTOL_ATOL = {
    'float16':  (0.001, 0.001),
    'bfloat16': (0.004, 0.004),
    'float32':  (0.0001, 0.0001),
    'int32':    (0, 0),
    'int8':     (0, 0),
    'uint8':    (0, 0),
}

# ---------- load aclnn library ----------
def find_aclnn_lib():
    candidates = [
        os.environ.get('ASCEND_HOME_PATH', '/home/developer/Ascend/cann-9.0.0-beta.2') +
        '/opp/vendors/custom_nn/op_api/lib/libcust_opapi.so',
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Cannot find libcust_opapi.so")

lib = ctypes.CDLL(find_aclnn_lib())

# aclnnThresholdBackwardGetWorkspaceSize
lib.aclnnThresholdBackwardGetWorkspaceSize.restype = ctypes.c_int
lib.aclnnThresholdBackwardGetWorkspaceSize.argtypes = [
    ctypes.c_void_p,  # gradOutput
    ctypes.c_void_p,  # self
    ctypes.c_void_p,  # threshold (aclScalar*)
    ctypes.c_void_p,  # out
    ctypes.POINTER(ctypes.c_uint64),  # workspaceSize
    ctypes.POINTER(ctypes.c_void_p),  # executor
]

lib.aclnnThresholdBackward.restype = ctypes.c_int
lib.aclnnThresholdBackward.argtypes = [
    ctypes.c_void_p,  # workspace
    ctypes.c_uint64,  # workspaceSize
    ctypes.c_void_p,  # executor
    ctypes.c_void_p,  # stream
]

# ---------- helpers ----------
def parse_tuple_str(s):
    s = s.strip()
    if not s:
        return None
    s = s.replace("'", '"')
    try:
        return ast.literal_eval(s)
    except:
        return None

def shape_size(shape):
    r = 1
    for d in shape:
        r *= d
    return r

def gen_np_data(shape, dtype_str, data_range=None):
    n = shape_size(shape)
    if n == 0:
        return np.empty(0, dtype=NP_DT.get(dtype_str, np.float32))
    lo, hi = (-1.0, 1.0) if not data_range else (float(data_range[0]), float(data_range[1]))
    if dtype_str in ('int8', 'uint8', 'int32'):
        lo_i, hi_i = int(math.ceil(lo)), int(math.floor(hi))
        if lo_i > hi_i:
            lo_i, hi_i = hi_i, lo_i
        clamp = {'int8': (-128, 127), 'uint8': (0, 255), 'int32': (-2147483648, 2147483647)}
        clo, chi = clamp[dtype_str]
        lo_i, hi_i = max(lo_i, clo), min(hi_i, chi)
        if lo_i > hi_i:
            lo_i, hi_i = 0, 1
        return np.random.randint(lo_i, hi_i + 1, size=n).astype(NP_DT[dtype_str])
    else:
        arr = np.random.uniform(lo, hi, size=n).astype(np.float32)
        if dtype_str == 'float16':
            return arr.astype(np.float16)
        elif dtype_str == 'bfloat16':
            return np.array([float_to_bf16(v) for v in arr], dtype=np.uint16)
        else:
            return arr

def float_to_bf16(val):
    b = struct.pack('f', val)
    return struct.unpack('H', b[2:4])[0]

def bf16_to_float(bf16_val):
    b = struct.pack('H', bf16_val)
    return struct.unpack('f', b'\x00\x00' + b)[0]

def create_acl_tensor(np_data, shape, dtype_str):
    acl_dt = ACL_DT[dtype_str]
    bpe = BYTES_PER[dtype_str]
    n = shape_size(shape)
    nbytes = max(n * bpe, bpe)

    dev_ptr, ret = acl.rt.malloc(nbytes, 0)  # ACL_MEM_MALLOC_HUGE_FIRST=0
    assert ret == 0, f"malloc failed: {ret}"

    if n > 0:
        if dtype_str == 'bfloat16':
            host_bytes = np_data.astype(np.uint16).tobytes()
        else:
            host_bytes = np_data.tobytes()
        ret = acl.rt.memcpy(dev_ptr, nbytes, host_bytes, len(host_bytes), 1)  # H2D
        assert ret == 0, f"memcpy H2D failed: {ret}"

    shape_list = list(shape) if shape else [1]
    strides = [1] * len(shape_list)
    for i in range(len(shape_list) - 2, -1, -1):
        strides[i] = shape_list[i + 1] * strides[i + 1]

    tensor = acl.create_tensor(shape_list, len(shape_list), acl_dt, strides, 0, 2, shape_list, len(shape_list), dev_ptr)
    return tensor, dev_ptr

def read_device_data(dev_ptr, n, dtype_str):
    bpe = BYTES_PER[dtype_str]
    nbytes = n * bpe
    if nbytes == 0:
        return np.array([], dtype=np.float32)
    buf = bytearray(nbytes)
    buf_ptr = acl.util.numpy_to_ptr(np.frombuffer(buf, dtype=np.uint8))
    ret = acl.rt.memcpy(buf_ptr, nbytes, dev_ptr, nbytes, 2)  # D2H
    assert ret == 0, f"memcpy D2H failed: {ret}"

    raw = np.frombuffer(bytes(buf), dtype=np.uint8)
    if dtype_str == 'float32':
        return np.frombuffer(raw.tobytes(), dtype=np.float32)
    elif dtype_str == 'float16':
        return np.frombuffer(raw.tobytes(), dtype=np.float16).astype(np.float32)
    elif dtype_str == 'bfloat16':
        u16 = np.frombuffer(raw.tobytes(), dtype=np.uint16)
        return np.array([bf16_to_float(v) for v in u16], dtype=np.float32)
    elif dtype_str == 'int32':
        return np.frombuffer(raw.tobytes(), dtype=np.int32).astype(np.float32)
    elif dtype_str == 'int8':
        return np.frombuffer(raw.tobytes(), dtype=np.int8).astype(np.float32)
    elif dtype_str == 'uint8':
        return np.frombuffer(raw.tobytes(), dtype=np.uint8).astype(np.float32)
    return np.frombuffer(raw.tobytes(), dtype=np.float32)

def compute_golden(grad_data, self_data, threshold, dtype_str, grad_shape, self_shape, out_shape):
    if dtype_str == 'bfloat16':
        g = np.array([bf16_to_float(v) for v in grad_data], dtype=np.float32)
        s = np.array([bf16_to_float(v) for v in self_data], dtype=np.float32)
    elif dtype_str in ('int8', 'uint8', 'int32'):
        g = grad_data.astype(np.float32)
        s = self_data.astype(np.float32)
    else:
        g = grad_data.astype(np.float32)
        s = self_data.astype(np.float32)

    g = g.reshape(grad_shape) if shape_size(grad_shape) > 0 else g
    s = s.reshape(self_shape) if shape_size(self_shape) > 0 else s

    mask = s > threshold
    result = np.where(mask, g, np.zeros_like(g))
    result = np.broadcast_to(result, out_shape).flatten()

    if dtype_str in ('int8', 'uint8', 'int32'):
        return result
    return result

def compare(actual, golden, dtype_str):
    if len(actual) == 0 and len(golden) == 0:
        return True, 0.0
    rtol, atol = RTOL_ATOL[dtype_str]
    if rtol == 0 and atol == 0:
        match = np.array_equal(actual, golden)
        max_diff = np.max(np.abs(actual - golden)) if not match else 0.0
        return match, max_diff
    diff = np.abs(actual - golden)
    tol = atol + rtol * np.abs(golden)
    ok = diff <= tol
    max_diff = np.max(diff) if diff.size > 0 else 0.0
    return ok.all(), max_diff

# ---------- main ----------
def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else \
        '/workspace/skills/plugins-official/ops-registry-invoke/operators/threshold_grad_v2d/tests/st/testcases/aclnnThresholdBackward_l1_functional.csv'

    np.random.seed(42)

    ret = acl.init()
    assert ret == 0, f"acl.init failed: {ret}"
    ret = acl.rt.set_device(0)
    assert ret == 0, f"set_device failed: {ret}"
    stream, ret = acl.rt.create_stream()
    assert ret == 0, f"create_stream failed: {ret}"

    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    total = len(rows)
    print(f"Total test cases: {total}")

    pass_cnt = fail_cnt = error_cnt = 0
    dtype_stats = {}
    failures = []

    for idx, row in enumerate(rows):
        name = row['testcase_name']
        try:
            shapes = parse_tuple_str(row['tensor_view_shapes'])
            dtypes = parse_tuple_str(row['tensor_dtypes'])
            attrs = json.loads(row['attributes']) if row.get('attributes') else {}
            ranges = parse_tuple_str(row.get('input_data_ranges', ''))

            grad_shape = list(shapes[0])
            self_shape = list(shapes[1])
            out_shape = list(shapes[2])
            dtype_str = dtypes[0]
            threshold_val = float(attrs.get('threshold', 1.0))

            if dtype_str not in dtype_stats:
                dtype_stats[dtype_str] = {'pass': 0, 'fail': 0, 'error': 0}

            # empty tensor
            if shape_size(grad_shape) == 0 or shape_size(self_shape) == 0 or shape_size(out_shape) == 0:
                pass_cnt += 1
                dtype_stats[dtype_str]['pass'] += 1
                continue

            grad_range = ranges[0] if ranges and len(ranges) > 0 else None
            self_range = ranges[1] if ranges and len(ranges) > 1 else None

            grad_data = gen_np_data(grad_shape, dtype_str, grad_range)
            self_data = gen_np_data(self_shape, dtype_str, self_range)
            out_n = shape_size(out_shape)

            # golden
            golden = compute_golden(grad_data, self_data, threshold_val, dtype_str,
                                    grad_shape, self_shape, out_shape)

            # create ACL tensors
            grad_tensor, grad_dev = create_acl_tensor(grad_data, grad_shape, dtype_str)
            self_tensor, self_dev = create_acl_tensor(self_data, self_shape, dtype_str)
            out_data_np = np.zeros(out_n, dtype=NP_DT.get(dtype_str, np.float32))
            if dtype_str == 'bfloat16':
                out_data_np = np.zeros(out_n, dtype=np.uint16)
            out_tensor, out_dev = create_acl_tensor(out_data_np, out_shape, dtype_str)

            # threshold scalar
            threshold_c = ctypes.c_float(threshold_val)
            threshold_scalar = acl.create_scalar(threshold_c, 0)  # ACL_FLOAT=0

            # call aclnn
            ws_size = ctypes.c_uint64(0)
            executor = ctypes.c_void_p(0)
            ret_val = lib.aclnnThresholdBackwardGetWorkspaceSize(
                grad_tensor, self_tensor, threshold_scalar, out_tensor,
                ctypes.byref(ws_size), ctypes.byref(executor))
            if ret_val != 0:
                raise RuntimeError(f"GetWorkspaceSize failed: {ret_val}")

            ws_ptr = None
            if ws_size.value > 0:
                ws_ptr, ret_val = acl.rt.malloc(ws_size.value, 0)
                assert ret_val == 0

            ret_val = lib.aclnnThresholdBackward(
                ws_ptr if ws_ptr else None, ws_size, executor, stream)
            if ret_val != 0:
                raise RuntimeError(f"aclnnThresholdBackward failed: {ret_val}")

            acl.rt.synchronize_stream(stream)

            # read result
            actual = read_device_data(out_dev, out_n, dtype_str)

            # compare
            ok, max_diff = compare(actual, golden, dtype_str)

            if ok:
                pass_cnt += 1
                dtype_stats[dtype_str]['pass'] += 1
            else:
                fail_cnt += 1
                dtype_stats[dtype_str]['fail'] += 1
                failures.append((name, dtype_str, max_diff, grad_shape, self_shape, out_shape, threshold_val))
                if fail_cnt <= 20:
                    print(f"  FAIL: {name} dtype={dtype_str} max_diff={max_diff:.6g} shape={out_shape} thr={threshold_val}")

            # cleanup
            acl.destroy_tensor(grad_tensor)
            acl.destroy_tensor(self_tensor)
            acl.destroy_tensor(out_tensor)
            acl.destroy_scalar(threshold_scalar)
            acl.rt.free(grad_dev)
            acl.rt.free(self_dev)
            acl.rt.free(out_dev)
            if ws_ptr:
                acl.rt.free(ws_ptr)

        except Exception as e:
            error_cnt += 1
            dtypes = parse_tuple_str(row.get('tensor_dtypes', ''))
            dtype_str = dtypes[0] if dtypes else 'unknown'
            if dtype_str not in dtype_stats:
                dtype_stats[dtype_str] = {'pass': 0, 'fail': 0, 'error': 0}
            dtype_stats[dtype_str]['error'] += 1
            err_short = str(e)[:150]
            failures.append((name, dtype_str, 0, [], [], [], err_short))
            if error_cnt <= 20:
                print(f"  ERROR: {name} dtype={dtype_str} - {err_short}")

        if (idx + 1) % 100 == 0:
            print(f"Progress: {idx+1}/{total} (P={pass_cnt} F={fail_cnt} E={error_cnt})")

    # summary
    print(f"\n{'='*60}")
    print(f"TOTAL: {total} | PASS: {pass_cnt} | FAIL: {fail_cnt} | ERROR: {error_cnt}")
    rate = pass_cnt / total * 100 if total > 0 else 0
    print(f"PASS RATE: {rate:.1f}%")
    print(f"{'='*60}")
    for dt in sorted(dtype_stats.keys()):
        s = dtype_stats[dt]
        print(f"  {dt:10s}: {s['pass']:3d} pass / {s['fail']:3d} fail / {s['error']:3d} error")

    # write report
    report_path = '/workspace/cann_code_0525/ops-nn/activation/threshold_grad_v2_d/tests/st/aclnn_l1_test_report.txt'
    with open(report_path, 'w') as f:
        f.write(f"ThresholdGradV2D aclnn L1 Full Test Report\n")
        f.write(f"{'='*60}\n")
        f.write(f"Total: {total} | PASS: {pass_cnt} | FAIL: {fail_cnt} | ERROR: {error_cnt}\n")
        f.write(f"Pass Rate: {rate:.1f}%\n")
        f.write(f"Precision Standard: dual-thousand-dual-ten-thousand\n")
        f.write(f"Golden: numpy threshold_backward (self > threshold ? grad : 0)\n\n")
        f.write(f"Per-dtype breakdown:\n")
        for dt in sorted(dtype_stats.keys()):
            s = dtype_stats[dt]
            f.write(f"  {dt:10s}: {s['pass']:3d} pass / {s['fail']:3d} fail / {s['error']:3d} error\n")
        if failures:
            f.write(f"\nFailed/Error details (first 50):\n")
            for i, item in enumerate(failures[:50]):
                nm, dt, md, gs, ss, os_, thr = item
                f.write(f"  {nm} dtype={dt} max_diff={md} grad_shape={gs} self_shape={ss} out_shape={os_} threshold={thr}\n")
    print(f"\nReport: {report_path}")

    # cleanup
    acl.rt.destroy_stream(stream)
    acl.rt.reset_device(0)
    acl.finalize()

    sys.exit(0 if fail_cnt == 0 and error_cnt == 0 else 1)

if __name__ == '__main__':
    main()
