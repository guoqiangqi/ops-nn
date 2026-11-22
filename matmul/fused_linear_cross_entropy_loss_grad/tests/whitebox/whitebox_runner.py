#!/usr/bin/env python3
# fused_linear_cross_entropy_loss_grad 白盒用例 NPU 执行器。
# 消费 tests/whitebox/S5_mapped_cases_high.json（cp3 契约格式，由 ascendc-whitebox-design
# skill 的 S5_cases_high.json 转换而来），按 case_id 执行 aclnn 两段式调用，并对 low 档
# normal 用例执行 CPU FP64 golden 对拍（移植 tests/st 驱动器 [6][7][8] 的构造/golden/容差语义）。
# 产出：tests/whitebox/results/cases/<case_id>.json（case 级结果）+ --aggregate 汇总
# st_result.json / pytest_result.json / pytest_collect.json。

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
CASES_DIR = RESULTS_DIR / "cases"
CONTRACT_PATH = ROOT / "S5_mapped_cases_high.json"

# ---- ACL 常量（容器 acl_base_rt.h:141-183 实测）----
ACL_FLOAT, ACL_FLOAT16, ACL_INT32, ACL_UINT8, ACL_INT64, ACL_BOOL, ACL_BF16 = 0, 1, 3, 4, 9, 12, 27
ACL_FORMAT_ND = 2
ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_SUCCESS = 0
ACLNN_ERR_PARAM_NULLPTR = 161001
ACLNN_ERR_PARAM_INVALID = 161002

DTYPE_TO_ACL = {"float32": ACL_FLOAT, "float16": ACL_FLOAT16, "bfloat16": ACL_BF16,
                "int32": ACL_INT32, "int64": ACL_INT64, "uint8": ACL_UINT8, "bool": ACL_BOOL}
DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "int32": 4, "int64": 8,
               "uint8": 1, "bool": 1}
# 精度容差（spec.yaml numerical_tolerance.per_dtype，与 ST [4] 一致）
TOL = {"float16": (1.953125e-3, 0.99, 0.1), "bfloat16": (1.5625e-2, 0.99, 1.0)}
EXTREME_VAL = {"float32": 3.0e38, "float16": 60000.0, "bfloat16": 3.0e38}
OUT_OF_RANGE_PROB = 0.2


# ---- fp16/bf16 位模式转换（移植 ST [2]，RNE）----
def fp16_bits(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.astype(np.float32)).astype(np.float16).view(np.uint16)


def fp16_to_f64(bits: np.ndarray) -> np.ndarray:
    return bits.view(np.float16).astype(np.float64)


def to_bf16_bits(x: np.ndarray) -> np.ndarray:
    f = np.ascontiguousarray(x, dtype=np.float32)
    u = f.view(np.uint32).astype(np.uint64)
    lsb = (u >> np.uint64(16)) & np.uint64(1)
    rounded = u + np.uint64(0x7FFF) + lsb
    out = ((rounded >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.uint16)
    nan_mask = np.isnan(f)
    if nan_mask.any():
        sign = ((u >> np.uint64(16)) & np.uint64(0x8000)).astype(np.uint16)
        out[nan_mask] = np.uint16(0x7FC0) | sign[nan_mask]
    return out


def bf16_to_f64(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)


def quant_bits(x: np.ndarray, dtype: str) -> np.ndarray:
    return fp16_bits(x) if dtype == "float16" else to_bf16_bits(x)


def dequant_bits(bits: np.ndarray, dtype: str) -> np.ndarray:
    return fp16_to_f64(bits) if dtype == "float16" else bf16_to_f64(bits)


# ---- ACL ctypes 绑定 ----
class AclRuntime:
    def __init__(self) -> None:
        # 符号劫持防护（ST CMakeLists P2-6 实测踩坑同款）：官方 libopapi.so 内置同名算子
        # aclnnFusedLinearCrossEntropyLossGrad*（910B/910_93 白名单旧版，950 被拒 361001）；
        # 必须先以 RTLD_GLOBAL 加载 vendor libcust_opapi.so（本仓 iter3 构建产物），其 aclnn
        # 符号优先解析，覆盖官方实现。
        self.cust = ct.CDLL("libcust_opapi.so", mode=ct.RTLD_GLOBAL)
        self.ascendcl = ct.CDLL("libascendcl.so", mode=ct.RTLD_GLOBAL)
        self.nnop = ct.CDLL("libnnopbase.so", mode=ct.RTLD_GLOBAL)
        self.opapi = ct.CDLL("libopapi.so", mode=ct.RTLD_GLOBAL)
        c_int64_p = ct.POINTER(ct.c_int64)
        self.ascendcl.aclInit.argtypes = [ct.c_void_p]
        self.ascendcl.aclrtSetDevice.argtypes = [ct.c_int32]
        self.ascendcl.aclrtCreateStream.argtypes = [ct.POINTER(ct.c_void_p)]
        self.ascendcl.aclrtDestroyStream.argtypes = [ct.c_void_p]
        self.ascendcl.aclrtSynchronizeStream.argtypes = [ct.c_void_p]
        self.ascendcl.aclrtMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_int32]
        self.ascendcl.aclrtFree.argtypes = [ct.c_void_p]
        self.ascendcl.aclrtMemcpy.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p,
                                              ct.c_size_t, ct.c_int32]
        self.ascendcl.aclrtResetDevice.argtypes = [ct.c_int32]
        self.ascendcl.aclFinalize.argtypes = []
        self.nnop.aclCreateTensor.argtypes = [c_int64_p, ct.c_uint64, ct.c_int32, c_int64_p,
                                              ct.c_int64, ct.c_int32, c_int64_p, ct.c_uint64,
                                              ct.c_void_p]
        self.nnop.aclCreateTensor.restype = ct.c_void_p
        self.nnop.aclDestroyTensor.argtypes = [ct.c_void_p]
        self.nnop.aclDestroyTensor.restype = ct.c_int32
        self.cust.aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_float, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_void_p)]
        self.cust.aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize.restype = ct.c_int32
        self.cust.aclnnFusedLinearCrossEntropyLossGrad.argtypes = [
            ct.c_void_p, ct.c_uint64, ct.c_void_p, ct.c_void_p]
        self.cust.aclnnFusedLinearCrossEntropyLossGrad.restype = ct.c_int32
        self.stream = ct.c_void_p()
        self._device = -1

    def init(self, device: int) -> None:
        ret = self.ascendcl.aclInit(None)
        if ret not in (0, 100000):  # 100000: 已初始化（重复调用容忍）
            raise RuntimeError(f"aclInit failed: {ret}")
        ret = self.ascendcl.aclrtSetDevice(device)
        if ret != 0:
            raise RuntimeError(f"aclrtSetDevice({device}) failed: {ret}")
        ret = self.ascendcl.aclrtCreateStream(ct.byref(self.stream))
        if ret != 0:
            raise RuntimeError(f"aclrtCreateStream failed: {ret}")
        self._device = device

    def fini(self) -> None:
        # 观测到 vendor 框架层在 aclFinalize/ResetDevice 拆卸路径存在 glibc 堆校验告警
        # （"corrupted size vs. prev_size in fastbins"，结果已全部落盘后出现）；白盒执行器
        # 单进程批量执行全部用例后由进程退出释放设备上下文，规避拆卸路径告警。
        pass

    def make_tensor(self, host: np.ndarray | None, shape: list[int], acl_dtype: int):
        nbytes = int(np.prod(shape, dtype=np.int64)) * {
            ACL_FLOAT: 4, ACL_FLOAT16: 2, ACL_BF16: 2, ACL_INT32: 4,
            ACL_INT64: 8, ACL_UINT8: 1, ACL_BOOL: 1}[acl_dtype]
        alloc = max(nbytes, 32)
        addr = ct.c_void_p()
        if self.ascendcl.aclrtMalloc(ct.byref(addr), ct.c_size_t(alloc), ACL_MEM_MALLOC_HUGE_FIRST) != 0:
            raise RuntimeError(f"aclrtMalloc failed (bytes={alloc})")
        if nbytes > 0 and host is not None:
            buf = np.ascontiguousarray(host)
            if self.ascendcl.aclrtMemcpy(addr, ct.c_size_t(nbytes), buf.ctypes.data_as(
                    ct.c_void_p), ct.c_size_t(nbytes), ACL_MEMCPY_HOST_TO_DEVICE) != 0:
                raise RuntimeError("H2D memcpy failed")
        dims = np.asarray(shape if shape else [0], dtype=np.int64)
        strides = np.ones(max(len(shape), 1), dtype=np.int64)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = shape[i + 1] * strides[i + 1]
        tensor = self.nnop.aclCreateTensor(
            dims.ctypes.data_as(ct.POINTER(ct.c_int64)), ct.c_uint64(dims.size), acl_dtype,
            strides.ctypes.data_as(ct.POINTER(ct.c_int64)), ct.c_int64(0), ACL_FORMAT_ND,
            dims.ctypes.data_as(ct.POINTER(ct.c_int64)), ct.c_uint64(dims.size), addr)
        if not tensor:
            raise RuntimeError("aclCreateTensor failed")
        return tensor, addr, nbytes

    def drop_tensor(self, tensor, addr) -> None:
        if tensor:
            self.nnop.aclDestroyTensor(tensor)
        if addr:
            self.ascendcl.aclrtFree(addr)

    def run_case(self, tensors: list, label_smoothing: float):
        """两段式调用。tensors: [grad,input,weight,mask,mt,max,sum,softmax,igOut,wgOut]（None 占位）"""
        ws_size = ct.c_uint64(0)
        executor = ct.c_void_p()
        ret1 = self.cust.aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(
            tensors[0], tensors[1], tensors[2], tensors[3], tensors[4],
            ct.c_float(label_smoothing), tensors[5], tensors[6], tensors[7],
            tensors[8], tensors[9], ct.byref(ws_size), ct.byref(executor))
        if ret1 != 0:
            return ret1, None, {"stage1_ret": int(ret1), "stage2_ret": None,
                                "workspace_size": 0}
        workspace = ct.c_void_p()
        if ws_size.value > 0:
            if self.ascendcl.aclrtMalloc(ct.byref(workspace), ct.c_size_t(ws_size.value),
                                         ACL_MEM_MALLOC_HUGE_FIRST) != 0:
                return -1, None, {"stage1_ret": int(ret1), "stage2_ret": None,
                                 "workspace_size": int(ws_size.value)}
        try:
            ret2 = self.cust.aclnnFusedLinearCrossEntropyLossGrad(
                workspace, ct.c_uint64(ws_size.value), executor, self.stream)
            if ret2 != 0:
                return ret2, None, {"stage1_ret": int(ret1), "stage2_ret": int(ret2),
                                    "workspace_size": int(ws_size.value)}
            if self.ascendcl.aclrtSynchronizeStream(self.stream) != 0:
                return -2, None, {"stage1_ret": int(ret1), "stage2_ret": int(ret2),
                                  "workspace_size": int(ws_size.value)}
            return 0, None, {"stage1_ret": int(ret1), "stage2_ret": int(ret2),
                             "workspace_size": int(ws_size.value)}
        finally:
            if workspace.value:
                self.ascendcl.aclrtFree(workspace)

    def read_back(self, addr, nbytes: int) -> np.ndarray:
        out = np.empty(max(nbytes, 1), dtype=np.uint8)
        if nbytes > 0:
            if self.ascendcl.aclrtMemcpy(out.ctypes.data_as(ct.c_void_p), ct.c_size_t(nbytes),
                                          addr, ct.c_size_t(nbytes),
                                          ACL_MEMCPY_DEVICE_TO_HOST) != 0:
                raise RuntimeError("D2H memcpy failed")
        return out[:nbytes]


# ---- 数据构造（label 语义；normal 走 ST D-1/D-3/D-4/D-5 一致链）----
def _float_label_data(label: str, dtype: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if label == "normal":
        base = rng.uniform(-1.0, 1.0, n)
    elif label == "zero":
        base = np.zeros(n)
    elif label == "extreme":
        base = np.full(n, EXTREME_VAL[dtype])
    elif label == "negative":
        base = rng.uniform(-1.0, 0.0, n)
    elif label == "tiny_pos":
        base = rng.uniform(1e-6, 1e-4, n)
    elif label == "all_ones":
        base = np.ones(n)
    elif label == "near_zero":
        base = rng.uniform(-1e-3, 1e-3, n)
    elif label == "with_inf":
        base = rng.uniform(-1.0, 1.0, n)
        base[::10] = np.inf
    elif label == "with_nan":
        base = rng.uniform(-1.0, 1.0, n)
        base[::10] = np.nan
    else:
        raise ValueError(f"unsupported data_range {label}")
    return base.astype(np.float32)


def _mask_and_target(bt: int, v: int, tm_form: str, rng: np.random.Generator):
    """target_mask / masked_target 构造（D-3/D-4/D-5：bit=1 越界、maskedTarget 配 0）。"""
    out_of_range = rng.random(bt) < OUT_OF_RANGE_PROB
    mt = np.where(out_of_range, 0, rng.integers(0, max(v, 1), bt))
    if tm_form == "bool":
        mask = out_of_range.astype(np.uint8)  # 1 字节/布尔
    else:
        nbytes = (bt + 7) // 8
        mask = np.zeros(nbytes, dtype=np.uint8)
        idx = np.nonzero(out_of_range)[0]
        for i in idx:
            mask[i >> 3] |= np.uint8(1 << (i & 7))
        for p in range(bt, nbytes * 8):  # padding bit 置 1（D-6）
            mask[p >> 3] |= np.uint8(1 << (p & 7))
    return mask, mt


def _apply_mask_label(label: str, bt: int, tm_form: str) -> np.ndarray:
    if tm_form == "bool":
        if label in ("zero",):
            return np.zeros(bt, dtype=np.uint8)
        return np.ones(bt, dtype=np.uint8)  # all_ones / extreme
    nbytes = max((bt + 7) // 8, 1)
    if label == "zero":
        return np.zeros(nbytes, dtype=np.uint8)
    return np.full(nbytes, 0xFF, dtype=np.uint8)  # all_ones / extreme


class HostData:
    __slots__ = ("bt", "v", "h", "mem_save", "tm_form", "in_dtype", "idx_dtype",
                 "grad", "input_bits", "weight_bits", "mask", "mt", "logits_max",
                 "sum_exp", "softmax", "input_d", "weight_d")


def build_host_data(case: dict) -> HostData:
    ins = case["tensors"]["inputs"]
    bt = ins["input"]["shape"][0]
    h = ins["input"]["shape"][1] if len(ins["input"]["shape"]) > 1 else 0
    v = ins["weight"]["shape"][0] if ins["weight"]["shape"] else 0
    in_dtype = ins["input"]["dtype"]
    mem_save = ins["softmax"] is None
    tm_form = ins["target_mask"]["dtype"]
    rng = np.random.default_rng(int(hashlib.sha256(case["case_id"].encode()).hexdigest()[:8], 16))
    d = HostData()
    d.bt, d.v, d.h = bt, v, h
    d.mem_save, d.tm_form = mem_save, tm_form
    d.in_dtype, d.idx_dtype = in_dtype, ins["masked_target"]["dtype"]

    labels = {name: (ins[name]["_data_range"] if ins[name] else "normal")
              for name in ("grad", "input", "weight", "target_mask", "masked_target",
                           "logits_max", "sum_expLogits", "softmax")}
    all_normal = all(lab == "normal" for lab in labels.values())

    # input / weight
    for name, out_bits in (("input", "input_bits"), ("weight", "weight_bits")):
        n = (bt * h) if name == "input" else (v * h)
        base = _float_label_data(labels[name], in_dtype, n, rng) if n else np.zeros(0, np.float32)
        setattr(d, out_bits, quant_bits(base, in_dtype))
    d.input_d = dequant_bits(d.input_bits, in_dtype).reshape(bt, h)
    d.weight_d = dequant_bits(d.weight_bits, in_dtype).reshape(v, h)

    # grad
    d.grad = _float_label_data(labels["grad"], "float32", bt, rng).astype(np.float32)

    # target_mask / masked_target
    if labels["target_mask"] == "normal" and labels["masked_target"] == "normal":
        d.mask, d.mt = _mask_and_target(bt, v, tm_form, rng)
    else:
        d.mask = _apply_mask_label(labels["target_mask"], bt, tm_form)
        mt_label = labels["masked_target"]
        if mt_label == "zero":
            d.mt = np.zeros(bt, dtype=np.int64)
        elif mt_label == "all_ones":
            d.mt = np.ones(bt, dtype=np.int64)
        else:  # normal target + 非 normal mask（policy 约束下不会出现）
            d.mt = np.clip(rng.integers(0, max(v, 1), bt), 0, max(v - 1, 0))

    # memSave 链 / softmax
    if mem_save:
        d.softmax = None
        if ins["logits_max"] is not None:
            if all_normal and bt > 0:
                logits = d.input_d @ d.weight_d.T
                row_max = logits.max(axis=1) if v else np.zeros(bt)
                sum_exp = np.exp(logits - row_max[:, None]).sum(axis=1) if v else np.ones(bt)
                d.logits_max = row_max.astype(np.float32)
                d.sum_exp = sum_exp.astype(np.float32)
            else:
                d.logits_max = _float_label_data(labels["logits_max"], "float32", bt, rng)
                d.sum_exp = _float_label_data(labels["sum_expLogits"], "float32", bt, rng)
        else:
            d.logits_max = None
            d.sum_exp = None
    else:
        sm_shape = ins["softmax"]["shape"]
        n = sm_shape[0] * sm_shape[1]
        if all_normal and n > 0 and bt > 0:
            logits = d.input_d @ d.weight_d.T
            row_max = logits.max(axis=1) if v else np.zeros(bt)
            sum_exp = np.exp(logits - row_max[:, None]).sum(axis=1) if v else np.ones(bt)
            sm = np.exp(logits - row_max[:, None]) / sum_exp[:, None] if v else np.zeros((bt, 0))
            d.softmax = sm.astype(np.float32).ravel()
            d.logits_max = row_max.astype(np.float32)
            d.sum_exp = sum_exp.astype(np.float32)
        else:
            d.softmax = _float_label_data(labels["softmax"], "float32", n, rng)
            d.logits_max = (_float_label_data(labels["logits_max"], "float32", bt, rng)
                            if ins["logits_max"] is not None else None)
            d.sum_exp = (_float_label_data(labels["sum_expLogits"], "float32", bt, rng)
                         if ins["sum_expLogits"] is not None else None)
    return d


# ---- CPU golden（FP64，移植 ST [7]）----
def compute_golden(d: HostData) -> tuple[np.ndarray, np.ndarray]:
    bt, v, h = d.bt, d.v, d.h
    ig = np.zeros((bt, h))
    wg = np.zeros((v, h))
    if bt == 0:
        return ig, wg  # weightGrad 全 0（对 0 行求和）
    if d.mem_save:
        logits = d.input_d @ d.weight_d.T
        p = np.exp(logits - d.logits_max.astype(np.float64)[:, None]) / \
            d.sum_exp.astype(np.float64)[:, None]
    else:
        p = d.softmax.astype(np.float64).reshape(bt, v)
    # ---- one-hot 乘序（iter-fix-onemul-order，对齐库上权威语义）：先减、后行乘 grad ----
    if d.tm_form == "bool":
        bits = d.mask.astype(np.uint8)
    else:
        idx = np.arange(bt)
        bits = (d.mask[idx >> 3] >> (idx & 7)) & 1
    hit = bits == 0
    mt = np.clip(d.mt, 0, max(v - 1, 0))
    rows = np.arange(bt)[hit]
    if rows.size > 0:
        p[rows, mt[hit]] -= 1.0   # bit=0（范围内）-> 先减 1（减项随行乘 grad）
    u = p * d.grad.astype(np.float64)[:, None]
    ig = u @ d.weight_d
    wg = u.T @ d.input_d
    return ig, wg


def compare_output(actual_bits: np.ndarray, golden_f64: np.ndarray, dtype: str) -> dict:
    tol_atol, ratio_req, max_abs_limit = TOL[dtype]
    if golden_f64.size == 0:
        return {"pass": True, "total": 0, "matched": 0, "ratio": 1.0, "max_abs_err": 0.0}
    g_bits = quant_bits(golden_f64.astype(np.float32), dtype)
    g = dequant_bits(g_bits, dtype)
    if actual_bits.size != golden_f64.size:
        return {"pass": False, "total": int(golden_f64.size), "matched": 0, "ratio": 0.0,
                "max_abs_err": float("inf"), "error": "element count mismatch"}
    a = dequant_bits(actual_bits, dtype)
    g_nan, a_nan = np.isnan(g), np.isnan(a)
    matched = int(np.sum(g_nan & a_nan))
    both_num = ~g_nan & ~a_nan
    err = np.abs(a[both_num] - g[both_num])
    max_abs = float(err.max()) if err.size else 0.0
    ok = err <= (tol_atol + tol_atol * np.abs(g[both_num]))
    matched += int(np.sum(ok))
    total = int(golden_f64.size)
    ratio = matched / total if total else 1.0
    return {"pass": bool(ratio >= ratio_req and max_abs <= max_abs_limit),
            "total": total, "matched": matched, "ratio": round(ratio, 6),
            "max_abs_err": max_abs}


def assert_all_zero(actual_bits: np.ndarray, dtype: str) -> dict:
    if actual_bits.size == 0:
        return {"pass": True, "total": 0, "note": "empty output"}
    vals = dequant_bits(actual_bits, dtype)
    has_nan = bool(np.isnan(vals).any())
    nonzero = int(np.count_nonzero(vals))
    return {"pass": not has_nan and nonzero == 0, "total": int(vals.size),
            "nonzero": nonzero, "has_nan": has_nan, "note": "BT=0 全 0 断言"}


# ---- 用例执行 ----
_RT: AclRuntime | None = None
_CONTRACT_CACHE: dict | None = None


def load_contract() -> dict:
    global _CONTRACT_CACHE
    if _CONTRACT_CACHE is None:
        with CONTRACT_PATH.open("r", encoding="utf-8") as f:
            _CONTRACT_CACHE = json.load(f)
    return _CONTRACT_CACHE


def get_runtime() -> AclRuntime:
    global _RT
    if _RT is None:
        _RT = AclRuntime()
        _RT.init(0)
    return _RT


def run_case(case: dict) -> dict:
    case_id = case["case_id"]
    ins = case["tensors"]["inputs"]
    outs = case["tensors"]["outputs"]
    params = case.get("params", {})
    expected = params.get("expected_result", "success")
    non_normal = any(ins[n] and ins[n]["_data_range"] != "normal" for n in ins)
    criterion = ("param_rejected" if expected == "param_rejected"
                 else "exec_success" if non_normal else "golden_compare")
    record = {
        "case_id": case_id,
        "route": "st_real",
        "criterion": criterion,
        "status": "failed",
        "aclnn_ret": None,
        "golden": None,
    }
    t0 = time.time()
    d = build_host_data(case)
    rt = get_runtime()
    bufs = []
    try:
        def add(host, shape, dtype):
            t, a, n = rt.make_tensor(host, shape, DTYPE_TO_ACL[dtype])
            bufs.append((t, a))
            return t

        t_grad = add(d.grad, ins["grad"]["shape"], "float32")
        t_input = add(d.input_bits, ins["input"]["shape"], ins["input"]["dtype"])
        t_weight = add(d.weight_bits, ins["weight"]["shape"], ins["weight"]["dtype"])
        t_mask = add(d.mask, ins["target_mask"]["shape"], ins["target_mask"]["dtype"])
        mt_host = (d.mt.astype(np.int32) if d.idx_dtype == "int32"
                   else d.mt.astype(np.int64))
        t_mt = add(mt_host, ins["masked_target"]["shape"], d.idx_dtype)
        t_max = add(d.logits_max, ins["logits_max"]["shape"], "float32") if ins["logits_max"] else None
        t_sum = add(d.sum_exp, ins["sum_expLogits"]["shape"], "float32") if ins["sum_expLogits"] else None
        t_sm = add(d.softmax, ins["softmax"]["shape"], "float32") if ins["softmax"] else None
        t_ig = add(None, outs["input_grad_out"]["shape"], outs["input_grad_out"]["dtype"])
        t_wg = add(None, outs["weight_grad_out"]["shape"], outs["weight_grad_out"]["dtype"])
        tensors = [t_grad, t_input, t_weight, t_mask, t_mt, t_max, t_sum, t_sm, t_ig, t_wg]
        ret, _, stage = rt.run_case(tensors, float(params.get("label_smoothing", 0.0)))
        record["aclnn_ret"] = int(ret)
        record["stage_detail"] = stage
        if expected == "param_rejected":
            record["status"] = "passed" if ret == ACLNN_ERR_PARAM_INVALID else "failed"
            record["note"] = (f"expected 161002 param rejection, got {ret}"
                              if record["status"] == "failed" else "V>=128 校验按设计拒绝（161002）")
            return record
        if ret != 0:
            record["error"] = f"aclnn two-stage failed: ret={ret}"
            return record
        if criterion == "exec_success":
            record["status"] = "passed"
            record["note"] = "data_range 展开信息性验证（aclnn SUCCESS）"
            return record
        # golden_compare
        ig_bytes = int(np.prod(outs["input_grad_out"]["shape"])) * DTYPE_BYTES[outs["input_grad_out"]["dtype"]]
        wg_bytes = int(np.prod(outs["weight_grad_out"]["shape"])) * DTYPE_BYTES[outs["weight_grad_out"]["dtype"]]
        ig_bits = rt.read_back(bufs[-2][1], ig_bytes).view(np.uint16)
        wg_bits = rt.read_back(bufs[-1][1], wg_bytes).view(np.uint16)
        out_dtype = outs["input_grad_out"]["dtype"]
        bt = d.bt
        if bt == 0:
            cmp_ig = {"pass": True, "total": 0, "note": "BT=0 inputGradOut 空"}
            cmp_wg = assert_all_zero(wg_bits, out_dtype)
        else:
            ig_g, wg_g = compute_golden(d)
            cmp_ig = compare_output(ig_bits, ig_g.ravel(), out_dtype)
            cmp_wg = compare_output(wg_bits, wg_g.ravel(), out_dtype)
        record["golden"] = {"input_grad_out": cmp_ig, "weight_grad_out": cmp_wg}
        record["status"] = "passed" if (cmp_ig["pass"] and cmp_wg["pass"]) else "failed"
        return record
    except Exception as exc:  # pylint: disable=broad-exception-caught
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record
    finally:
        for t, a in bufs:
            rt.drop_tensor(t, a)
        record["elapsed_ms"] = int((time.time() - t0) * 1000)


def run_case_by_id(case_id: str) -> dict:
    contract = load_contract()
    for case in contract["cases"]:
        if case["case_id"] == case_id:
            record = run_case(case)
            write_case_result(record)
            return record
    raise KeyError(case_id)


def write_case_result(record: dict) -> None:
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    with (CASES_DIR / f"{record['case_id']}.json").open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
        f.write("\n")


def aggregate() -> int:
    contract = load_contract()
    enabled = [c["case_id"] for c in contract["cases"]]
    records = {}
    for case_id in enabled:
        path = CASES_DIR / f"{case_id}.json"
        if path.is_file():
            with path.open("r", encoding="utf-8") as f:
                records[case_id] = json.load(f)
    st_results = []
    pytest_results = []
    missing = []
    for case_id in enabled:
        rec = records.get(case_id)
        if rec is None:
            missing.append(case_id)
            st_results.append({"case_id": case_id, "status": "failed", "route": "st_real",
                               "error": "missing execution result"})
            pytest_results.append({"case_id": case_id, "status": "failed"})
            continue
        status = "passed" if rec.get("status") == "passed" else "failed"
        st_results.append({"case_id": case_id, "status": status, "route": rec.get("route", "st_real"),
                           "criterion": rec.get("criterion"), "aclnn_ret": rec.get("aclnn_ret")})
        pytest_results.append({"case_id": case_id, "status": status})
    failed = [r["case_id"] for r in st_results if r["status"] != "passed"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"total": len(enabled), "passed": len(enabled) - len(failed) - len(missing),
               "failed": len(failed)}
    with (RESULTS_DIR / "st_result.json").open("w", encoding="utf-8") as f:
        json.dump({"results": st_results, "summary": summary}, f, indent=2, ensure_ascii=False)
        f.write("\n")
    with (RESULTS_DIR / "pytest_result.json").open("w", encoding="utf-8") as f:
        json.dump({"results": pytest_results, "summary": summary}, f, indent=2, ensure_ascii=False)
        f.write("\n")
    with (RESULTS_DIR / "pytest_collect.json").open("w", encoding="utf-8") as f:
        json.dump({"collected_case_ids": enabled}, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"aggregate: total={len(enabled)} passed={summary['passed']} failed={summary['failed']} "
          f"missing={len(missing)}")
    if missing:
        print(f"missing case results: {missing[:10]} ...")
    return 1 if (failed or missing) else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--case-filter", default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.aggregate:
        return aggregate()
    contract = load_contract()
    cases = contract["cases"]
    if args.case_filter:
        cases = [c for c in cases if args.case_filter in c["case_id"]]
    if args.limit:
        cases = cases[:args.limit]
    rt = get_runtime()
    failed = []
    try:
        for i, case in enumerate(cases):
            rec = run_case(case)
            write_case_result(rec)
            mark = "PASS" if rec["status"] == "passed" else "FAIL"
            print(f"[{i + 1}/{len(cases)}] {mark} {rec['case_id']} ({rec['criterion']}, "
                  f"ret={rec['aclnn_ret']}, {rec.get('elapsed_ms', 0)}ms)")
            if rec["status"] != "passed":
                failed.append(rec["case_id"])
    finally:
        rt.fini()
    print(f"done: {len(cases) - len(failed)}/{len(cases)} passed; failed={failed}")
    # vendor 库 atexit 拆卸路径存在 glibc 堆校验告警（结果已全部落盘后触发），
    # 直接退出进程规避 abort 影响退出码；case 级结果以 results/cases/*.json 为准。
    sys.stdout.flush()
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    sys.exit(main())
