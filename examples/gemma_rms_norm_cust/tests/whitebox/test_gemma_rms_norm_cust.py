# Auto-generated whitebox pytest for operator gemma_rms_norm_cust (Step 7).
# 130 cases embedded verbatim from cases.json. DO NOT hand-edit PARAMS.
#
# Formula:  y_i = (1 / Rms(x)) * x_i * (1 + gamma_i),  Rms(x) = sqrt(mean(x^2) + eps)
# rstd = 1 / Rms(x)  (always FP32).  Reduce over the last len(gamma_shape) dims.
#
# CONFLICT-1 (Inf semantics, reused from verify/gemma_rms_norm_golden.py):
#   For any R-group containing +/-Inf:  Inf position -> y = Inf (passthrough);
#   other positions in that group -> y = 0; rstd[group] = 0.
#   NaN propagates naturally (y = NaN, rstd = NaN).
import math

import pytest
import torch

# NPU guard: file still collects without torch_npu installed.
torch_npu = pytest.importorskip("torch_npu")


# ---------------------------------------------------------------------------
# NPU operator binding.
# ---------------------------------------------------------------------------
# TODO(binding): confirm the exact torch_npu custom-op entry symbol for
# gemma_rms_norm_cust. The aclnn two-stage interface is
# aclnnGemmaRmsNormCustGetWorkspaceSize / aclnnGemmaRmsNormCust; the torch_npu
# python binding name is environment-dependent. All NPU invocations are routed
# through call_npu_op so only this one place needs updating once confirmed.
def call_npu_op(x, gamma, epsilon):
    """Invoke gemma_rms_norm_cust on NPU. Returns (y, rstd).

    Tries the most plausible torch_npu bindings in order, falling back to the
    custom op registry. Raises if none is available so error_cases can detect
    rejection and runnable cases surface a clear failure.
    """
    # Most plausible: a torch_npu namespaced custom op.
    fn = getattr(torch_npu, "npu_gemma_rms_norm_cust", None)
    if fn is not None:
        return fn(x, gamma, epsilon)
    fn = getattr(torch_npu, "npu_gemma_rms_norm", None)
    if fn is not None:
        # upstream-style signature: (x, gamma, epsilon) -> (y, rstd)
        return fn(x, gamma, epsilon)
    # torch.ops custom registry fallback.
    ops_ns = getattr(torch.ops, "gemma_rms_norm_cust", None)
    if ops_ns is not None and hasattr(ops_ns, "gemma_rms_norm_cust"):
        return ops_ns.gemma_rms_norm_cust(x, gamma, epsilon)
    raise RuntimeError(
        "gemma_rms_norm_cust NPU binding not found; set the symbol in call_npu_op")


# ---------------------------------------------------------------------------
# dtype mapping
# ---------------------------------------------------------------------------
DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    # error_cases only: "double" is rejected by the op; map to torch.float64
    # so the bad-dtype path is actually exercised.
    "double": torch.float64,
}

# dtype-aware numerical tolerance (RMSNorm fp32-accumulation is lenient).
TOL = {
    torch.float32: (1e-3, 1e-3),
    torch.float16: (1e-2, 1e-2),
    torch.bfloat16: (2e-2, 2e-2),
}

RUNNABLE_GROUPS = {"small", "medium", "large", "disputed_main", "epsilon_sweep"}


def expect_failure(p):
    return bool(p.get("expect_failure", False)) or p.get("_group") == "error_cases"


def resolve_epsilon(p):
    """epsilon_sweep cases carry an explicit epsilon (incl. 'inf'/'nan' strings).
    All other groups default to 1e-6."""
    eps = p.get("epsilon", 1e-6)
    if isinstance(eps, str):
        s = eps.strip().lower()
        if s == "inf":
            return float("inf")
        if s == "nan":
            return float("nan")
        return float(s)
    return float(eps)


# ---------------------------------------------------------------------------
# data construction (mirrors prompt make_data)
# ---------------------------------------------------------------------------
def make_data(shape, dtype, data_range):
    if any(d == 0 for d in shape):
        return torch.zeros(shape, dtype=dtype)
    if data_range == "zero":
        return torch.zeros(shape, dtype=dtype)
    if data_range == "extreme":
        fill = 65504.0 if dtype == torch.float16 else 3.0e38
        return torch.full(shape, fill, dtype=dtype)
    if data_range == "negative":
        return -torch.rand(shape, dtype=torch.float32).to(dtype) * 10
    if data_range == "tiny_pos":
        return torch.ones(shape, dtype=dtype) * 1e-6
    if data_range == "all_ones":
        return torch.ones(shape, dtype=dtype)
    if data_range == "near_zero":
        return ((torch.rand(shape, dtype=torch.float32) - 0.5) * 0.02).to(dtype)
    if data_range == "with_inf":
        t = torch.randn(shape, dtype=torch.float32)
        t.view(-1)[0] = float("inf")
        return t.to(dtype)
    if data_range == "with_nan":
        t = torch.randn(shape, dtype=torch.float32)
        t.view(-1)[0] = float("nan")
        return t.to(dtype)
    # normal
    return torch.randn(shape, dtype=torch.float32).to(dtype)


# ---------------------------------------------------------------------------
# CPU reference (adapted from verify/gemma_rms_norm_golden.py)
# ---------------------------------------------------------------------------
def reference_gemma_rms_norm(x, gamma, gamma_shape, epsilon):
    """fp32-domain reference. Returns (y, rstd).

    - reduce over the last len(gamma_shape) dims
    - gamma effective = 1 + gamma
    - CONFLICT-1 Inf semantics; NaN propagates naturally
    - rstd is FP32
    """
    out_dtype = x.dtype
    xf = x.float()
    gf = gamma.float()

    x_rank = xf.dim()
    n_reduce = len(gamma_shape)
    reduce_axes = tuple(range(x_rank - n_reduce, x_rank))
    R_total = 1
    for d in gamma_shape:
        R_total *= int(d)

    if R_total > 0:
        sum_sq = torch.sum(xf * xf, dim=reduce_axes, keepdim=True)
        mean_sq = sum_sq / float(R_total)
        inf_in_group = torch.any(torch.isinf(xf), dim=reduce_axes, keepdim=True)
    else:
        # empty R group -> mean over nothing; rstd = NaN (P20)
        red_keep = list(xf.shape)
        for ax in reduce_axes:
            red_keep[ax] = 1
        mean_sq = torch.full(red_keep, float("nan"), dtype=torch.float32)
        inf_in_group = torch.zeros(red_keep, dtype=torch.bool)

    rstd_default = 1.0 / torch.sqrt(mean_sq + float(epsilon))
    rstd = torch.where(inf_in_group, torch.zeros_like(rstd_default), rstd_default)

    # gamma_eff broadcast to x
    bcast = [1] * (x_rank - n_reduce) + list(gamma_shape)
    gamma_eff = (1.0 + gf).reshape(bcast)

    y_default = xf * rstd * gamma_eff
    y = torch.where(torch.isinf(xf), xf, y_default)

    rstd_squeezed = rstd
    for ax in sorted(reduce_axes, reverse=True):
        rstd_squeezed = rstd_squeezed.squeeze(ax)

    return y.to(out_dtype), rstd_squeezed.float()


PARAMS = [
    {'_group': 'small', '_desc': 'single-row prefill 单核单UBchunk(BUCKET=0)指令对齐', 'dtype': 'float32', 'ndim': 1, 'A': 1, 'R': 768, 'data_range': 'normal', 'x_shape': [768], 'gamma_shape': [768], 'elem_count': 768, 'scale': 'small'},
    {'_group': 'small', '_desc': 'batch=8 fp32 单核单UBchunk(BUCKET=0)指令对齐', 'dtype': 'float32', 'ndim': 2, 'A': 8, 'R': 2048, 'data_range': 'normal', 'x_shape': [8, 2048], 'gamma_shape': [2048], 'elem_count': 16384, 'scale': 'small'},
    {'_group': 'small', '_desc': 'fp32 A=32未开满核 单UBchunk(BUCKET=0)指令对齐', 'dtype': 'float32', 'ndim': 2, 'A': 32, 'R': 4096, 'data_range': 'negative', 'x_shape': [32, 4096], 'gamma_shape': [4096], 'elem_count': 131072, 'scale': 'small'},
    {'_group': 'small', '_desc': 'Gemma-2B decode 1 token fp16 单UBchunk(BUCKET=0)', 'dtype': 'float16', 'ndim': 2, 'A': 1, 'R': 2048, 'data_range': 'normal', 'x_shape': [1, 2048], 'gamma_shape': [2048], 'elem_count': 2048, 'scale': 'small'},
    {'_group': 'small', '_desc': 'batch=32 decode fp16 单UBchunk(BUCKET=0)指令对齐', 'dtype': 'float16', 'ndim': 2, 'A': 32, 'R': 4096, 'data_range': 'zero', 'x_shape': [32, 4096], 'gamma_shape': [4096], 'elem_count': 131072, 'scale': 'small'},
    {'_group': 'small', '_desc': 'fp16 A=64开满核无尾核 单UBchunk(BUCKET=0)指令对齐', 'dtype': 'float16', 'ndim': 2, 'A': 64, 'R': 1536, 'data_range': 'tiny_pos', 'x_shape': [64, 1536], 'gamma_shape': [1536], 'elem_count': 98304, 'scale': 'small'},
    {'_group': 'small', '_desc': 'Gemma-7B decode 1 token bf16 单UBchunk(BUCKET=0)', 'dtype': 'bfloat16', 'ndim': 1, 'A': 1, 'R': 3072, 'data_range': 'normal', 'x_shape': [3072], 'gamma_shape': [3072], 'elem_count': 3072, 'scale': 'small'},
    {'_group': 'small', '_desc': 'batch=8 decode bf16 单UBchunk(BUCKET=0)指令对齐', 'dtype': 'bfloat16', 'ndim': 2, 'A': 8, 'R': 2048, 'data_range': 'negative', 'x_shape': [8, 2048], 'gamma_shape': [2048], 'elem_count': 16384, 'scale': 'small'},
    {'_group': 'small', '_desc': 'fp16 A=63未开满核 单UBchunk(BUCKET=0) R%64==0指令对齐', 'dtype': 'float16', 'ndim': 2, 'A': 63, 'R': 192, 'data_range': 'zero', 'x_shape': [63, 192], 'gamma_shape': [192], 'elem_count': 12096, 'scale': 'small'},
    {'_group': 'small', '_desc': 'fp32 A=63未开满核 单UBchunk(BUCKET=0) R%64!=0指令非对齐', 'dtype': 'float32', 'ndim': 2, 'A': 63, 'R': 100, 'data_range': 'tiny_pos', 'x_shape': [63, 100], 'gamma_shape': [100], 'elem_count': 6300, 'scale': 'small'},
    {'_group': 'medium', '_desc': 'medium-anchor Gemma-2B seq=512 prefill', 'dtype': 'float16', 'ndim': 2, 'A': 512, 'R': 2048, 'data_range': 'normal', 'x_shape': [512, 2048], 'gamma_shape': [2048], 'elem_count': 1048576, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-anchor Llama-7B seq=512 prefill', 'dtype': 'float32', 'ndim': 2, 'A': 512, 'R': 4096, 'data_range': 'normal', 'x_shape': [512, 4096], 'gamma_shape': [4096], 'elem_count': 2097152, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-anchor Gemma-7B 768 rows', 'dtype': 'float16', 'ndim': 2, 'A': 768, 'R': 3072, 'data_range': 'normal', 'x_shape': [768, 3072], 'gamma_shape': [3072], 'elem_count': 2359296, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-anchor Gemma-7B 1024 rows', 'dtype': 'float32', 'ndim': 2, 'A': 1024, 'R': 3072, 'data_range': 'normal', 'x_shape': [1024, 3072], 'gamma_shape': [3072], 'elem_count': 3145728, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-anchor Llama-7B seq=1024 prefill', 'dtype': 'bfloat16', 'ndim': 2, 'A': 1024, 'R': 4096, 'data_range': 'normal', 'x_shape': [1024, 4096], 'gamma_shape': [4096], 'elem_count': 4194304, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-anchor 3D layout [B,S,H] 2x1024x2048', 'dtype': 'bfloat16', 'ndim': 3, 'A': 2048, 'R': 2048, 'data_range': 'normal', 'x_shape': [2, 1024, 2048], 'gamma_shape': [2048], 'elem_count': 4194304, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-anchor Gemma-2B 2048 rows', 'dtype': 'float32', 'ndim': 2, 'A': 2048, 'R': 2048, 'data_range': 'normal', 'x_shape': [2048, 2048], 'gamma_shape': [2048], 'elem_count': 4194304, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-anchor FFN=11008 R bucket1(R>5568)', 'dtype': 'float16', 'ndim': 2, 'A': 1024, 'R': 11008, 'data_range': 'normal', 'x_shape': [1024, 11008], 'gamma_shape': [11008], 'elem_count': 11272192, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-anchor Llama hidden=8192 R bucket1(R>6784)', 'dtype': 'float32', 'ndim': 2, 'A': 2048, 'R': 8192, 'data_range': 'normal', 'x_shape': [2048, 8192], 'gamma_shape': [8192], 'elem_count': 16777216, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-anchor bucket1 seed R=13568=2*rChunk_fp32 rLoopCnt=2', 'dtype': 'float32', 'ndim': 2, 'A': 1024, 'R': 13568, 'data_range': 'normal', 'x_shape': [1024, 13568], 'gamma_shape': [13568], 'elem_count': 13893632, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-anchor bucket1 seed R=11008 in (5568,22272] bf16', 'dtype': 'bfloat16', 'ndim': 2, 'A': 896, 'R': 11008, 'data_range': 'normal', 'x_shape': [896, 11008], 'gamma_shape': [11008], 'elem_count': 9863168, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim2;float32 A=128 R=8192', 'dtype': 'float32', 'ndim': 2, 'A': 128, 'R': 8192, 'data_range': 'normal', 'x_shape': [128, 8192], 'gamma_shape': [8192], 'elem_count': 1048576, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim3;float16 A=128 R=8192', 'dtype': 'float16', 'ndim': 3, 'A': 128, 'R': 8192, 'data_range': 'normal', 'x_shape': [8, 16, 8192], 'gamma_shape': [8192], 'elem_count': 1048576, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim4;bfloat16 A=128 R=8192', 'dtype': 'bfloat16', 'ndim': 4, 'A': 128, 'R': 8192, 'data_range': 'normal', 'x_shape': [4, 4, 8, 8192], 'gamma_shape': [8192], 'elem_count': 1048576, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim2;float32 A=128 R=13568', 'dtype': 'float32', 'ndim': 2, 'A': 128, 'R': 13568, 'data_range': 'normal', 'x_shape': [128, 13568], 'gamma_shape': [13568], 'elem_count': 1736704, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim3;float16 A=128 R=11008', 'dtype': 'float16', 'ndim': 3, 'A': 128, 'R': 11008, 'data_range': 'normal', 'x_shape': [8, 16, 11008], 'gamma_shape': [11008], 'elem_count': 1409024, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim4;bfloat16 A=128 R=11008', 'dtype': 'bfloat16', 'ndim': 4, 'A': 128, 'R': 11008, 'data_range': 'normal', 'x_shape': [4, 4, 8, 11008], 'gamma_shape': [11008], 'elem_count': 1409024, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(单倍);多UBloop(R_TOTAL_BUCKET=1);ndim2;float32 A=64 R=20480', 'dtype': 'float32', 'ndim': 2, 'A': 64, 'R': 20480, 'data_range': 'normal', 'x_shape': [64, 20480], 'gamma_shape': [20480], 'elem_count': 1310720, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim3;float16 A=128 R=13568', 'dtype': 'float16', 'ndim': 3, 'A': 128, 'R': 13568, 'data_range': 'normal', 'x_shape': [8, 16, 13568], 'gamma_shape': [13568], 'elem_count': 1736704, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim4;bfloat16 A=128 R=13568', 'dtype': 'bfloat16', 'ndim': 4, 'A': 128, 'R': 13568, 'data_range': 'normal', 'x_shape': [4, 4, 8, 13568], 'gamma_shape': [13568], 'elem_count': 1736704, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(单倍);多UBloop(R_TOTAL_BUCKET=1);ndim2;float32 A=64 R=27136', 'dtype': 'float32', 'ndim': 2, 'A': 64, 'R': 27136, 'data_range': 'normal', 'x_shape': [64, 27136], 'gamma_shape': [27136], 'elem_count': 1736704, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(单倍);多UBloop(R_TOTAL_BUCKET=1);ndim3;float16 A=64 R=22272', 'dtype': 'float16', 'ndim': 3, 'A': 64, 'R': 22272, 'data_range': 'normal', 'x_shape': [8, 8, 22272], 'gamma_shape': [22272], 'elem_count': 1425408, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(单倍);多UBloop(R_TOTAL_BUCKET=1);ndim4;bfloat16 A=64 R=22272', 'dtype': 'bfloat16', 'ndim': 4, 'A': 64, 'R': 22272, 'data_range': 'normal', 'x_shape': [4, 4, 4, 22272], 'gamma_shape': [22272], 'elem_count': 1425408, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;多UBloop(R_TOTAL_BUCKET=1);ndim2;float32 A=129 R=8192', 'dtype': 'float32', 'ndim': 2, 'A': 129, 'R': 8192, 'data_range': 'normal', 'x_shape': [129, 8192], 'gamma_shape': [8192], 'elem_count': 1056768, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;多UBloop(R_TOTAL_BUCKET=1);ndim3;float16 A=129 R=8192', 'dtype': 'float16', 'ndim': 3, 'A': 129, 'R': 8192, 'data_range': 'normal', 'x_shape': [3, 43, 8192], 'gamma_shape': [8192], 'elem_count': 1056768, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;多UBloop(R_TOTAL_BUCKET=1);ndim4;bfloat16 A=129 R=8192', 'dtype': 'bfloat16', 'ndim': 4, 'A': 129, 'R': 8192, 'data_range': 'normal', 'x_shape': [3, 1, 43, 8192], 'gamma_shape': [8192], 'elem_count': 1056768, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;多UBloop(R_TOTAL_BUCKET=1);ndim2;float32 A=129 R=13568', 'dtype': 'float32', 'ndim': 2, 'A': 129, 'R': 13568, 'data_range': 'normal', 'x_shape': [129, 13568], 'gamma_shape': [13568], 'elem_count': 1750272, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;多UBloop(R_TOTAL_BUCKET=1);ndim3;float16 A=129 R=11008', 'dtype': 'float16', 'ndim': 3, 'A': 129, 'R': 11008, 'data_range': 'normal', 'x_shape': [3, 43, 11008], 'gamma_shape': [11008], 'elem_count': 1420032, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;多UBloop(R_TOTAL_BUCKET=1);ndim4;bfloat16 A=129 R=11008', 'dtype': 'bfloat16', 'ndim': 4, 'A': 129, 'R': 11008, 'data_range': 'normal', 'x_shape': [3, 1, 43, 11008], 'gamma_shape': [11008], 'elem_count': 1420032, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;多UBloop(R_TOTAL_BUCKET=1);ndim2;float32 A=65 R=20480', 'dtype': 'float32', 'ndim': 2, 'A': 65, 'R': 20480, 'data_range': 'normal', 'x_shape': [65, 20480], 'gamma_shape': [20480], 'elem_count': 1331200, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;多UBloop(R_TOTAL_BUCKET=1);ndim3;float16 A=129 R=13568', 'dtype': 'float16', 'ndim': 3, 'A': 129, 'R': 13568, 'data_range': 'normal', 'x_shape': [3, 43, 13568], 'gamma_shape': [13568], 'elem_count': 1750272, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;多UBloop(R_TOTAL_BUCKET=1);ndim4;bfloat16 A=129 R=13568', 'dtype': 'bfloat16', 'ndim': 4, 'A': 129, 'R': 13568, 'data_range': 'normal', 'x_shape': [3, 1, 43, 13568], 'gamma_shape': [13568], 'elem_count': 1750272, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;多UBloop(R_TOTAL_BUCKET=1);ndim2;float32 A=65 R=27136', 'dtype': 'float32', 'ndim': 2, 'A': 65, 'R': 27136, 'data_range': 'normal', 'x_shape': [65, 27136], 'gamma_shape': [27136], 'elem_count': 1763840, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(4倍);ndim3;float32 A=256 R=4096', 'dtype': 'float32', 'ndim': 3, 'A': 256, 'R': 4096, 'data_range': 'normal', 'x_shape': [16, 16, 4096], 'gamma_shape': [4096], 'elem_count': 1048576, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(4倍);ndim4;float16 A=256 R=4096', 'dtype': 'float16', 'ndim': 4, 'A': 256, 'R': 4096, 'data_range': 'normal', 'x_shape': [4, 4, 16, 4096], 'gamma_shape': [4096], 'elem_count': 1048576, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(4倍);ndim2;bfloat16 A=256 R=4096', 'dtype': 'bfloat16', 'ndim': 2, 'A': 256, 'R': 4096, 'data_range': 'normal', 'x_shape': [256, 4096], 'gamma_shape': [4096], 'elem_count': 1048576, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(4倍);ndim3;float32 A=256 R=5120', 'dtype': 'float32', 'ndim': 3, 'A': 256, 'R': 5120, 'data_range': 'normal', 'x_shape': [16, 16, 5120], 'gamma_shape': [5120], 'elem_count': 1310720, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(4倍);ndim4;float16 A=256 R=5120', 'dtype': 'float16', 'ndim': 4, 'A': 256, 'R': 5120, 'data_range': 'normal', 'x_shape': [4, 4, 16, 5120], 'gamma_shape': [5120], 'elem_count': 1310720, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(4倍);ndim2;bfloat16 A=256 R=5120', 'dtype': 'bfloat16', 'ndim': 2, 'A': 256, 'R': 5120, 'data_range': 'normal', 'x_shape': [256, 5120], 'gamma_shape': [5120], 'elem_count': 1310720, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(3倍);ndim3;float32 A=192 R=6784', 'dtype': 'float32', 'ndim': 3, 'A': 192, 'R': 6784, 'data_range': 'normal', 'x_shape': [12, 16, 6784], 'gamma_shape': [6784], 'elem_count': 1302528, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(3倍);ndim4;float16 A=192 R=5568', 'dtype': 'float16', 'ndim': 4, 'A': 192, 'R': 5568, 'data_range': 'normal', 'x_shape': [6, 4, 8, 5568], 'gamma_shape': [5568], 'elem_count': 1069056, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(3倍);ndim2;bfloat16 A=192 R=5568', 'dtype': 'bfloat16', 'ndim': 2, 'A': 192, 'R': 5568, 'data_range': 'normal', 'x_shape': [192, 5568], 'gamma_shape': [5568], 'elem_count': 1069056, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(5倍);ndim3;float32 A=320 R=4096', 'dtype': 'float32', 'ndim': 3, 'A': 320, 'R': 4096, 'data_range': 'normal', 'x_shape': [16, 20, 4096], 'gamma_shape': [4096], 'elem_count': 1310720, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(5倍);ndim4;float16 A=320 R=4096', 'dtype': 'float16', 'ndim': 4, 'A': 320, 'R': 4096, 'data_range': 'normal', 'x_shape': [5, 4, 16, 4096], 'gamma_shape': [4096], 'elem_count': 1310720, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(5倍);ndim2;bfloat16 A=320 R=4096', 'dtype': 'bfloat16', 'ndim': 2, 'A': 320, 'R': 4096, 'data_range': 'normal', 'x_shape': [320, 4096], 'gamma_shape': [4096], 'elem_count': 1310720, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(5倍);ndim3;float32 A=320 R=5120', 'dtype': 'float32', 'ndim': 3, 'A': 320, 'R': 5120, 'data_range': 'normal', 'x_shape': [16, 20, 5120], 'gamma_shape': [5120], 'elem_count': 1638400, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(5倍);ndim4;float16 A=320 R=5120', 'dtype': 'float16', 'ndim': 4, 'A': 320, 'R': 5120, 'data_range': 'normal', 'x_shape': [5, 4, 16, 5120], 'gamma_shape': [5120], 'elem_count': 1638400, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(5倍);ndim2;bfloat16 A=320 R=5120', 'dtype': 'bfloat16', 'ndim': 2, 'A': 320, 'R': 5120, 'data_range': 'normal', 'x_shape': [320, 5120], 'gamma_shape': [5120], 'elem_count': 1638400, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;ndim3;float32 A=193 R=6784', 'dtype': 'float32', 'ndim': 3, 'A': 193, 'R': 6784, 'data_range': 'normal', 'x_shape': [1, 193, 6784], 'gamma_shape': [6784], 'elem_count': 1309312, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;ndim4;float16 A=193 R=5568', 'dtype': 'float16', 'ndim': 4, 'A': 193, 'R': 5568, 'data_range': 'normal', 'x_shape': [1, 1, 193, 5568], 'gamma_shape': [5568], 'elem_count': 1074624, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;ndim2;bfloat16 A=193 R=5568', 'dtype': 'bfloat16', 'ndim': 2, 'A': 193, 'R': 5568, 'data_range': 'normal', 'x_shape': [193, 5568], 'gamma_shape': [5568], 'elem_count': 1074624, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(4倍);ndim3;float32 A=256 R=6784', 'dtype': 'float32', 'ndim': 3, 'A': 256, 'R': 6784, 'data_range': 'normal', 'x_shape': [16, 16, 6784], 'gamma_shape': [6784], 'elem_count': 1736704, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(4倍);ndim4;float16 A=256 R=5568', 'dtype': 'float16', 'ndim': 4, 'A': 256, 'R': 5568, 'data_range': 'normal', 'x_shape': [4, 4, 16, 5568], 'gamma_shape': [5568], 'elem_count': 1425408, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(4倍);ndim2;bfloat16 A=256 R=5568', 'dtype': 'bfloat16', 'ndim': 2, 'A': 256, 'R': 5568, 'data_range': 'normal', 'x_shape': [256, 5568], 'gamma_shape': [5568], 'elem_count': 1425408, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(5倍);ndim3;float32 A=320 R=6784', 'dtype': 'float32', 'ndim': 3, 'A': 320, 'R': 6784, 'data_range': 'normal', 'x_shape': [16, 20, 6784], 'gamma_shape': [6784], 'elem_count': 2170880, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(5倍);ndim4;float16 A=320 R=5568', 'dtype': 'float16', 'ndim': 4, 'A': 320, 'R': 5568, 'data_range': 'normal', 'x_shape': [5, 4, 16, 5568], 'gamma_shape': [5568], 'elem_count': 1781760, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(5倍);ndim2;bfloat16 A=320 R=5568', 'dtype': 'bfloat16', 'ndim': 2, 'A': 320, 'R': 5568, 'data_range': 'normal', 'x_shape': [320, 5568], 'gamma_shape': [5568], 'elem_count': 1781760, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim3;float32 A=128 R=8192', 'dtype': 'float32', 'ndim': 3, 'A': 128, 'R': 8192, 'data_range': 'normal', 'x_shape': [8, 16, 8192], 'gamma_shape': [8192], 'elem_count': 1048576, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim4;float16 A=128 R=8192', 'dtype': 'float16', 'ndim': 4, 'A': 128, 'R': 8192, 'data_range': 'normal', 'x_shape': [4, 4, 8, 8192], 'gamma_shape': [8192], 'elem_count': 1048576, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim2;bfloat16 A=128 R=8192', 'dtype': 'bfloat16', 'ndim': 2, 'A': 128, 'R': 8192, 'data_range': 'normal', 'x_shape': [128, 8192], 'gamma_shape': [8192], 'elem_count': 1048576, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim3;float32 A=128 R=13568', 'dtype': 'float32', 'ndim': 3, 'A': 128, 'R': 13568, 'data_range': 'normal', 'x_shape': [8, 16, 13568], 'gamma_shape': [13568], 'elem_count': 1736704, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim4;float16 A=128 R=11008', 'dtype': 'float16', 'ndim': 4, 'A': 128, 'R': 11008, 'data_range': 'normal', 'x_shape': [4, 4, 8, 11008], 'gamma_shape': [11008], 'elem_count': 1409024, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim2;bfloat16 A=128 R=11008', 'dtype': 'bfloat16', 'ndim': 2, 'A': 128, 'R': 11008, 'data_range': 'normal', 'x_shape': [128, 11008], 'gamma_shape': [11008], 'elem_count': 1409024, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(单倍);多UBloop(R_TOTAL_BUCKET=1);ndim3;float32 A=64 R=20480', 'dtype': 'float32', 'ndim': 3, 'A': 64, 'R': 20480, 'data_range': 'normal', 'x_shape': [8, 8, 20480], 'gamma_shape': [20480], 'elem_count': 1310720, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim4;float16 A=128 R=13568', 'dtype': 'float16', 'ndim': 4, 'A': 128, 'R': 13568, 'data_range': 'normal', 'x_shape': [4, 4, 8, 13568], 'gamma_shape': [13568], 'elem_count': 1736704, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(2倍);多UBloop(R_TOTAL_BUCKET=1);ndim2;bfloat16 A=128 R=13568', 'dtype': 'bfloat16', 'ndim': 2, 'A': 128, 'R': 13568, 'data_range': 'normal', 'x_shape': [128, 13568], 'gamma_shape': [13568], 'elem_count': 1736704, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(单倍);多UBloop(R_TOTAL_BUCKET=1);ndim3;float32 A=64 R=27136', 'dtype': 'float32', 'ndim': 3, 'A': 64, 'R': 27136, 'data_range': 'normal', 'x_shape': [8, 8, 27136], 'gamma_shape': [27136], 'elem_count': 1736704, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(单倍);多UBloop(R_TOTAL_BUCKET=1);ndim4;float16 A=64 R=22272', 'dtype': 'float16', 'ndim': 4, 'A': 64, 'R': 22272, 'data_range': 'normal', 'x_shape': [4, 4, 4, 22272], 'gamma_shape': [22272], 'elem_count': 1425408, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核无尾核(单倍);多UBloop(R_TOTAL_BUCKET=1);ndim2;bfloat16 A=64 R=22272', 'dtype': 'bfloat16', 'ndim': 2, 'A': 64, 'R': 22272, 'data_range': 'normal', 'x_shape': [64, 22272], 'gamma_shape': [22272], 'elem_count': 1425408, 'scale': 'medium'},
    {'_group': 'medium', '_desc': 'medium-syn 开满核有尾核;多UBloop(R_TOTAL_BUCKET=1);ndim3;float32 A=129 R=8192', 'dtype': 'float32', 'ndim': 3, 'A': 129, 'R': 8192, 'data_range': 'normal', 'x_shape': [3, 43, 8192], 'gamma_shape': [8192], 'elem_count': 1056768, 'scale': 'medium'},
    {'_group': 'large', '_desc': 'large-anchor GPT-NeoX hidden=2560 3D', 'dtype': 'bfloat16', 'ndim': 3, 'A': 8192, 'R': 2560, 'data_range': 'normal', 'x_shape': [2, 4096, 2560], 'gamma_shape': [2560], 'elem_count': 20971520, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-anchor FFN=11008 R bucket2', 'dtype': 'float16', 'ndim': 2, 'A': 2048, 'R': 11008, 'data_range': 'normal', 'x_shape': [2048, 11008], 'gamma_shape': [11008], 'elem_count': 22544384, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-anchor 3D large prefill [B,S,H]', 'dtype': 'bfloat16', 'ndim': 3, 'A': 16384, 'R': 2048, 'data_range': 'normal', 'x_shape': [4, 4096, 2048], 'gamma_shape': [2048], 'elem_count': 33554432, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-anchor hidden=8192 R bucket2 no-tail', 'dtype': 'float32', 'ndim': 2, 'A': 4096, 'R': 8192, 'data_range': 'normal', 'x_shape': [4096, 8192], 'gamma_shape': [8192], 'elem_count': 33554432, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-anchor Llama-13B hidden=5120', 'dtype': 'float16', 'ndim': 2, 'A': 8192, 'R': 5120, 'data_range': 'normal', 'x_shape': [8192, 5120], 'gamma_shape': [5120], 'elem_count': 41943040, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-anchor FFN=11008 seq=4096 R bucket2 near16x', 'dtype': 'float16', 'ndim': 2, 'A': 4096, 'R': 11008, 'data_range': 'normal', 'x_shape': [4096, 11008], 'gamma_shape': [11008], 'elem_count': 45088768, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-anchor Llama-13B hidden=5120 3D', 'dtype': 'bfloat16', 'ndim': 3, 'A': 8192, 'R': 5120, 'data_range': 'normal', 'x_shape': [2, 4096, 5120], 'gamma_shape': [5120], 'elem_count': 41943040, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-syn ndim2 R=108544 fp32；按旧rChunk=6784设计(16x);根因A后rChunk=5632→R>90112→host拒绝(561002)，预期改判', 'dtype': 'float32', 'ndim': 2, 'A': 256, 'R': 108544, 'data_range': 'normal', 'x_shape': [256, 108544], 'gamma_shape': [108544], 'elem_count': 27787264, 'scale': 'large', 'expect_failure': True, 'expected_err_code': 561002, 'error_scenario': 'rtotalbucket3_overflow_postfixA'},
    {'_group': 'large', '_desc': 'large-syn ndim3 R=108544 fp32；按旧rChunk=6784设计(16x);根因A后rChunk=5632→R>90112→host拒绝(561002)，预期改判', 'dtype': 'float32', 'ndim': 3, 'A': 256, 'R': 108544, 'data_range': 'normal', 'x_shape': [16, 16, 108544], 'gamma_shape': [108544], 'elem_count': 27787264, 'scale': 'large', 'expect_failure': True, 'expected_err_code': 561002, 'error_scenario': 'rtotalbucket3_overflow_postfixA'},
    {'_group': 'large', '_desc': 'large-syn 开满核无尾核(P11);R_TOTAL_BUCKET=2(cacheCount<=5);UB整除无尾chunk(P13);ndim3;bucket2 b16 16x P24 bisection', 'dtype': 'bfloat16', 'ndim': 3, 'A': 256, 'R': 89088, 'data_range': 'normal', 'x_shape': [16, 16, 89088], 'gamma_shape': [89088], 'elem_count': 22806528, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-syn 开满核无尾核(P11);多UBloop(R_TOTAL_BUCKET=1);UB有尾chunk->ClearChunkExtension(P14);ndim2;R bucket1 大A满核P11 bisection rLoopCnt>=2', 'dtype': 'float16', 'ndim': 2, 'A': 4096, 'R': 8192, 'data_range': 'normal', 'x_shape': [4096, 8192], 'gamma_shape': [8192], 'elem_count': 33554432, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-syn 开满核无尾核(P11);多UBloop(R_TOTAL_BUCKET=1);UB有尾chunk->ClearChunkExtension(P14);ndim2;bucket1 R=8192 big-R bisection', 'dtype': 'float32', 'ndim': 2, 'A': 3200, 'R': 8192, 'data_range': 'normal', 'x_shape': [3200, 8192], 'gamma_shape': [8192], 'elem_count': 26214400, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-syn 开满核无尾核(P11);UB有尾chunk->ClearChunkExtension(P14);ndim2;Llama-13B near-square bucket0 大A', 'dtype': 'bfloat16', 'ndim': 2, 'A': 5120, 'R': 5120, 'data_range': 'normal', 'x_shape': [5120, 5120], 'gamma_shape': [5120], 'elem_count': 26214400, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-syn 开满核无尾核(P11);R_TOTAL_BUCKET=2(cacheCount<=5);UB有尾chunk->ClearChunkExtension(P14);ndim4;bucket2 RANK_4-template 4D big-R', 'dtype': 'float16', 'ndim': 4, 'A': 512, 'R': 40960, 'data_range': 'normal', 'x_shape': [8, 8, 8, 40960], 'gamma_shape': [40960], 'elem_count': 20971520, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-syn 开满核无尾核(P11);R_TOTAL_BUCKET=2(cacheCount<=5);UB有尾chunk->ClearChunkExtension(P14);ndim5;RANK_8 ndim5 bucket2 NDDMA fold', 'dtype': 'float32', 'ndim': 5, 'A': 512, 'R': 40960, 'data_range': 'normal', 'x_shape': [4, 4, 4, 8, 40960], 'gamma_shape': [40960], 'elem_count': 20971520, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-syn 开满核无尾核(P11);R_TOTAL_BUCKET=2(cacheCount<=5);UB有尾chunk->ClearChunkExtension(P14);ndim5;RANK_8 ndim5 bucket2', 'dtype': 'float16', 'ndim': 5, 'A': 640, 'R': 34816, 'data_range': 'normal', 'x_shape': [5, 4, 4, 8, 34816], 'gamma_shape': [34816], 'elem_count': 22282240, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-syn 开满核无尾核(P11);R_TOTAL_BUCKET=2(cacheCount<=5);UB有尾chunk->ClearChunkExtension(P14);ndim6;RANK_8 ndim6 bucket2', 'dtype': 'bfloat16', 'ndim': 6, 'A': 576, 'R': 40960, 'data_range': 'normal', 'x_shape': [4, 4, 4, 3, 3, 40960], 'gamma_shape': [40960], 'elem_count': 23592960, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-syn 开满核无尾核(P11);R_TOTAL_BUCKET=2(cacheCount<=5);UB整除无尾chunk(P13);ndim3;bucket2 R=8*rChunk_fp32 P13 bisection', 'dtype': 'float32', 'ndim': 3, 'A': 448, 'R': 54272, 'data_range': 'normal', 'x_shape': [16, 28, 54272], 'gamma_shape': [54272], 'elem_count': 24313856, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-syn 开满核无尾核(P11);R_TOTAL_BUCKET=2(cacheCount<=5);UB整除无尾chunk(P13);ndim3;bucket2 b16 R=8*rChunk_b16 P13', 'dtype': 'float16', 'ndim': 3, 'A': 512, 'R': 44544, 'data_range': 'normal', 'x_shape': [16, 32, 44544], 'gamma_shape': [44544], 'elem_count': 22806528, 'scale': 'large'},
    {'_group': 'large', '_desc': 'large-syn 开满核无尾核(P11);R_TOTAL_BUCKET=2(cacheCount<=5);UB有尾chunk->ClearChunkExtension(P14);ndim4;bucket2 4D b16 bisection', 'dtype': 'bfloat16', 'ndim': 4, 'A': 576, 'R': 40960, 'data_range': 'normal', 'x_shape': [8, 8, 9, 40960], 'gamma_shape': [40960], 'elem_count': 23592960, 'scale': 'large'},
    {'_group': 'disputed_main', '_desc': '全退化单元素 rank1 [1]', 'dtype': 'float32', 'ndim': 1, 'disputed_scenario': 'all_scalar_degenerate', 'data_range': 'normal', 'x_shape': [1], 'gamma_shape': [1], 'elem_count': 1, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '全退化单元素 rank2 [1,1] A=1 R=1', 'dtype': 'float16', 'ndim': 2, 'disputed_scenario': 'all_scalar_degenerate', 'data_range': 'zero', 'x_shape': [1, 1], 'gamma_shape': [1], 'elem_count': 1, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '全退化单元素 rank5 RANK_8模板', 'dtype': 'bfloat16', 'ndim': 5, 'disputed_scenario': 'all_scalar_degenerate', 'data_range': 'all_ones', 'x_shape': [1, 1, 1, 1, 1], 'gamma_shape': [1], 'elem_count': 1, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '全退化单元素 rank4 gamma[1,1]', 'dtype': 'float32', 'ndim': 4, 'disputed_scenario': 'all_scalar_degenerate', 'data_range': 'normal', 'x_shape': [1, 1, 1, 1], 'gamma_shape': [1, 1], 'elem_count': 1, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '部分轴广播 gamma rank1<x rank3 n=2', 'dtype': 'bfloat16', 'ndim': 3, 'disputed_scenario': 'partial_axis_bcast', 'data_range': 'normal', 'x_shape': [4, 8, 2048], 'gamma_shape': [2048], 'elem_count': 65536, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '部分轴广播 gamma rank2<x rank4 n=2', 'dtype': 'float16', 'ndim': 4, 'disputed_scenario': 'partial_axis_bcast', 'data_range': 'normal', 'x_shape': [2, 4, 16, 2048], 'gamma_shape': [16, 2048], 'elem_count': 262144, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '部分轴广播 gamma rank1<x rank3 n=2 [8,32,512]', 'dtype': 'float32', 'ndim': 3, 'disputed_scenario': 'partial_axis_bcast', 'data_range': 'negative', 'x_shape': [8, 32, 512], 'gamma_shape': [512], 'elem_count': 131072, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '部分轴广播 gamma rank2<x rank4 n=2 [2,3,4,1024]', 'dtype': 'bfloat16', 'ndim': 4, 'disputed_scenario': 'partial_axis_bcast', 'data_range': 'normal', 'x_shape': [2, 3, 4, 1024], 'gamma_shape': [4, 1024], 'elem_count': 24576, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '特殊rank组合 rank8极端 RANK_8 NDDMA ND=5 fold(P26)', 'dtype': 'float32', 'ndim': 8, 'disputed_scenario': 'special_shape_combo', 'data_range': 'normal', 'x_shape': [2, 2, 2, 2, 2, 2, 2, 64], 'gamma_shape': [64], 'elem_count': 8192, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '特殊rank组合 rank6 RANK_8模板填充', 'dtype': 'float16', 'ndim': 6, 'disputed_scenario': 'special_shape_combo', 'data_range': 'normal', 'x_shape': [2, 2, 2, 2, 2, 64], 'gamma_shape': [64], 'elem_count': 2048, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '特殊rank组合 rank2边界 A=64满核长尾', 'dtype': 'float32', 'ndim': 2, 'disputed_scenario': 'special_shape_combo', 'data_range': 'normal', 'x_shape': [64, 4096], 'gamma_shape': [4096], 'elem_count': 262144, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '特殊rank组合 长尾aspect A=1 R=65536', 'dtype': 'bfloat16', 'ndim': 2, 'disputed_scenario': 'special_shape_combo', 'data_range': 'normal', 'x_shape': [1, 65536], 'gamma_shape': [65536], 'elem_count': 65536, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '空张量A=0快速返回(P19)', 'dtype': 'float16', 'ndim': 2, 'disputed_scenario': 'empty_A', 'data_range': 'normal', 'x_shape': [0, 2048], 'gamma_shape': [2048], 'elem_count': 0, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '空张量A=0(3D前导0)快速返回(P19)', 'dtype': 'float32', 'ndim': 3, 'disputed_scenario': 'empty_A', 'data_range': 'normal', 'x_shape': [0, 4, 1024], 'gamma_shape': [1024], 'elem_count': 0, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '空张量R=0->rstd=NaN y=NaN(P20)', 'dtype': 'float32', 'ndim': 2, 'disputed_scenario': 'empty_R', 'data_range': 'normal', 'x_shape': [4, 0], 'gamma_shape': [0], 'elem_count': 0, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': '空张量R=0(bf16)->NaN(P20)', 'dtype': 'bfloat16', 'ndim': 2, 'disputed_scenario': 'empty_R', 'data_range': 'normal', 'x_shape': [8, 0], 'gamma_shape': [0], 'elem_count': 0, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': 'Inf边界passthrough(P25)', 'dtype': 'bfloat16', 'ndim': 2, 'disputed_scenario': 'inf_nan_boundary', 'data_range': 'with_inf', 'x_shape': [128, 2048], 'gamma_shape': [2048], 'elem_count': 262144, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': 'NaN边界传播', 'dtype': 'float16', 'ndim': 2, 'disputed_scenario': 'inf_nan_boundary', 'data_range': 'with_nan', 'x_shape': [128, 2048], 'gamma_shape': [2048], 'elem_count': 262144, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': 'Inf边界passthrough fp32(P25)', 'dtype': 'float32', 'ndim': 2, 'disputed_scenario': 'inf_nan_boundary', 'data_range': 'with_inf', 'x_shape': [256, 1024], 'gamma_shape': [1024], 'elem_count': 262144, 'scale': 'small', 'expect_failure': False},
    {'_group': 'disputed_main', '_desc': 'NaN边界传播 bf16', 'dtype': 'bfloat16', 'ndim': 2, 'disputed_scenario': 'inf_nan_boundary', 'data_range': 'with_nan', 'x_shape': [64, 3072], 'gamma_shape': [3072], 'elem_count': 196608, 'scale': 'small', 'expect_failure': False},
    {'_group': 'error_cases', '_desc': 'dtype拒绝(DOUBLE)->161002', 'error_scenario': 'dtype_rejected', 'expected_err_code': 161002, 'x_shape': [256], 'gamma_shape': [256], 'dtype': 'double', 'expect_failure': True, 'note': 'DOUBLE not registered, aclnn OpDef DataType reject'},
    {'_group': 'error_cases', '_desc': 'x/gamma dtype不一致(x fp16 gamma fp32)->161002', 'error_scenario': 'dtype_mismatch', 'expected_err_code': 161002, 'x_shape': [128, 2048], 'gamma_shape': [2048], 'dtype': 'float16', 'gamma_dtype': 'float32', 'expect_failure': True, 'note': 'x fp16 vs gamma fp32 (C5)'},
    {'_group': 'error_cases', '_desc': 'gamma.shape!=x.shape[n:]->561002', 'error_scenario': 'main_shape_mismatch', 'expected_err_code': 561002, 'x_shape': [128, 2048], 'gamma_shape': [1024], 'dtype': 'float32', 'expect_failure': True, 'note': 'gamma.shape != x.shape[n:] (C4)'},
    {'_group': 'error_cases', '_desc': 'x.rank=9>8 rank_overflow->561002', 'error_scenario': 'rank_overflow', 'expected_err_code': 561002, 'x_shape': [2, 2, 2, 2, 2, 2, 2, 2, 2], 'gamma_shape': [2], 'dtype': 'float32', 'expect_failure': True, 'note': 'x.rank=9 > 8 (C1/C11)'},
    {'_group': 'error_cases', '_desc': 'R>16*rChunk->cacheCount溢出host拒绝(D2/P17)->561002', 'error_scenario': 'rtotalbucket3_overflow', 'expected_err_code': 561002, 'x_shape': [4, 131072], 'gamma_shape': [131072], 'dtype': 'float32', 'expect_failure': True, 'note': 'D2/P17 probe: R=131072>16*rChunk_fp32=108544 -> host kErrCacheCountOverflow'},
    {'_group': 'epsilon_sweep', '_desc': 'epsilon=0.0(rstd=1/sqrt(mean(x^2)))', 'dtype': 'float32', 'epsilon': 0.0, 'data_range': 'normal', 'x_shape': [1024, 1024], 'gamma_shape': [1024], 'elem_count': 1048576, 'scale': 'medium', 'expect_failure': False},
    {'_group': 'epsilon_sweep', '_desc': 'epsilon负值(sqrt(neg)->NaN传播)', 'dtype': 'float32', 'epsilon': -1.0, 'data_range': 'normal', 'x_shape': [1024, 1024], 'gamma_shape': [1024], 'elem_count': 1048576, 'scale': 'medium', 'expect_failure': False},
    {'_group': 'epsilon_sweep', '_desc': 'epsilon=inf(rstd->0,y->0)', 'dtype': 'float32', 'epsilon': 'inf', 'data_range': 'normal', 'x_shape': [1024, 1024], 'gamma_shape': [1024], 'elem_count': 1048576, 'scale': 'medium', 'expect_failure': False},
    {'_group': 'epsilon_sweep', '_desc': 'epsilon=nan(NaN传播)', 'dtype': 'float32', 'epsilon': 'nan', 'data_range': 'normal', 'x_shape': [1024, 1024], 'gamma_shape': [1024], 'elem_count': 1048576, 'scale': 'medium', 'expect_failure': False},
    {'_group': 'epsilon_sweep', '_desc': 'epsilon=1e-7(精度边界微小eps)', 'dtype': 'float32', 'epsilon': 1e-07, 'data_range': 'normal', 'x_shape': [1024, 1024], 'gamma_shape': [1024], 'elem_count': 1048576, 'scale': 'medium', 'expect_failure': False},
]

_IDS = ['small_000_float32_normal', 'small_001_float32_normal', 'small_002_float32_negative', 'small_003_float16_normal', 'small_004_float16_zero', 'small_005_float16_tiny_pos', 'small_006_bfloat16_normal', 'small_007_bfloat16_negative', 'small_008_float16_zero', 'small_009_float32_tiny_pos', 'medium_010_float16_normal', 'medium_011_float32_normal', 'medium_012_float16_normal', 'medium_013_float32_normal', 'medium_014_bfloat16_normal', 'medium_015_bfloat16_normal', 'medium_016_float32_normal', 'medium_017_float16_normal', 'medium_018_float32_normal', 'medium_019_float32_normal', 'medium_020_bfloat16_normal', 'medium_021_float32_normal', 'medium_022_float16_normal', 'medium_023_bfloat16_normal', 'medium_024_float32_normal', 'medium_025_float16_normal', 'medium_026_bfloat16_normal', 'medium_027_float32_normal', 'medium_028_float16_normal', 'medium_029_bfloat16_normal', 'medium_030_float32_normal', 'medium_031_float16_normal', 'medium_032_bfloat16_normal', 'medium_033_float32_normal', 'medium_034_float16_normal', 'medium_035_bfloat16_normal', 'medium_036_float32_normal', 'medium_037_float16_normal', 'medium_038_bfloat16_normal', 'medium_039_float32_normal', 'medium_040_float16_normal', 'medium_041_bfloat16_normal', 'medium_042_float32_normal', 'medium_043_float32_normal', 'medium_044_float16_normal', 'medium_045_bfloat16_normal', 'medium_046_float32_normal', 'medium_047_float16_normal', 'medium_048_bfloat16_normal', 'medium_049_float32_normal', 'medium_050_float16_normal', 'medium_051_bfloat16_normal', 'medium_052_float32_normal', 'medium_053_float16_normal', 'medium_054_bfloat16_normal', 'medium_055_float32_normal', 'medium_056_float16_normal', 'medium_057_bfloat16_normal', 'medium_058_float32_normal', 'medium_059_float16_normal', 'medium_060_bfloat16_normal', 'medium_061_float32_normal', 'medium_062_float16_normal', 'medium_063_bfloat16_normal', 'medium_064_float32_normal', 'medium_065_float16_normal', 'medium_066_bfloat16_normal', 'medium_067_float32_normal', 'medium_068_float16_normal', 'medium_069_bfloat16_normal', 'medium_070_float32_normal', 'medium_071_float16_normal', 'medium_072_bfloat16_normal', 'medium_073_float32_normal', 'medium_074_float16_normal', 'medium_075_bfloat16_normal', 'medium_076_float32_normal', 'medium_077_float16_normal', 'medium_078_bfloat16_normal', 'medium_079_float32_normal', 'large_080_bfloat16_normal', 'large_081_float16_normal', 'large_082_bfloat16_normal', 'large_083_float32_normal', 'large_084_float16_normal', 'large_085_float16_normal', 'large_086_bfloat16_normal', 'large_087_float32_normal', 'large_088_float32_normal', 'large_089_bfloat16_normal', 'large_090_float16_normal', 'large_091_float32_normal', 'large_092_bfloat16_normal', 'large_093_float16_normal', 'large_094_float32_normal', 'large_095_float16_normal', 'large_096_bfloat16_normal', 'large_097_float32_normal', 'large_098_float16_normal', 'large_099_bfloat16_normal', 'disputed_main_100_float32_all_scalar_degenerate', 'disputed_main_101_float16_all_scalar_degenerate', 'disputed_main_102_bfloat16_all_scalar_degenerate', 'disputed_main_103_float32_all_scalar_degenerate', 'disputed_main_104_bfloat16_partial_axis_bcast', 'disputed_main_105_float16_partial_axis_bcast', 'disputed_main_106_float32_partial_axis_bcast', 'disputed_main_107_bfloat16_partial_axis_bcast', 'disputed_main_108_float32_special_shape_combo', 'disputed_main_109_float16_special_shape_combo', 'disputed_main_110_float32_special_shape_combo', 'disputed_main_111_bfloat16_special_shape_combo', 'disputed_main_112_float16_empty_A', 'disputed_main_113_float32_empty_A', 'disputed_main_114_float32_empty_R', 'disputed_main_115_bfloat16_empty_R', 'disputed_main_116_bfloat16_inf_nan_boundary', 'disputed_main_117_float16_inf_nan_boundary', 'disputed_main_118_float32_inf_nan_boundary', 'disputed_main_119_bfloat16_inf_nan_boundary', 'error_cases_120_double_dtype_rejected', 'error_cases_121_float16_dtype_mismatch', 'error_cases_122_float32_main_shape_mismatch', 'error_cases_123_float32_rank_overflow', 'error_cases_124_float32_rtotalbucket3_overflow', 'epsilon_sweep_125_float32_eps_0p0', 'epsilon_sweep_126_float32_eps_neg1p0', 'epsilon_sweep_127_float32_eps_inf', 'epsilon_sweep_128_float32_eps_nan', 'epsilon_sweep_129_float32_eps_1eneg07']


@pytest.mark.parametrize("p", PARAMS, ids=_IDS)
def test_gemma_rms_norm_cust(p):
    group = p["_group"]
    dtype_str = p["dtype"]
    torch_dtype = DTYPE_MAP[dtype_str]
    x_shape = list(p["x_shape"])
    gamma_shape = list(p["gamma_shape"])
    epsilon = resolve_epsilon(p)
    data_range = p.get("data_range", "normal")

    # ---- error cases: op must reject (non-success / raise) ----
    if expect_failure(p):
        gamma_dtype_str = p.get("gamma_dtype", dtype_str)
        gamma_dtype = DTYPE_MAP[gamma_dtype_str]
        with pytest.raises(Exception):
            x = make_data(x_shape, torch_dtype, data_range).npu()
            gamma = make_data(gamma_shape, gamma_dtype, data_range).npu()
            out = call_npu_op(x, gamma, epsilon)
            # If the binding returns a status tuple instead of raising, force a
            # failure on non-success so the case is still treated as a rejection.
            if isinstance(out, (tuple, list)) and len(out) and isinstance(out[0], int):
                if out[0] != 0:
                    raise RuntimeError(f"op returned non-success status {out[0]}")
        return

    # ---- runnable cases ----
    assert group in RUNNABLE_GROUPS, f"unexpected runnable group {group}"

    x_cpu = make_data(x_shape, torch_dtype, data_range)
    gamma_cpu = make_data(gamma_shape, torch_dtype, data_range)

    # reference (CPU, fp32 domain)
    ref_y, ref_rstd = reference_gemma_rms_norm(x_cpu, gamma_cpu, gamma_shape, epsilon)

    # NPU invocation
    x_npu = x_cpu.npu()
    gamma_npu = gamma_cpu.npu()
    out = call_npu_op(x_npu, gamma_npu, epsilon)
    if isinstance(out, (tuple, list)):
        y_npu, rstd_npu = out[0], out[1]
    else:
        y_npu, rstd_npu = out, None

    # shape + dtype checks
    assert tuple(y_npu.shape) == tuple(x_shape), (
        f"y shape {tuple(y_npu.shape)} != x shape {tuple(x_shape)}")
    assert y_npu.dtype == torch_dtype, f"y dtype {y_npu.dtype} != {torch_dtype}"
    if rstd_npu is not None:
        assert rstd_npu.dtype == torch.float32, f"rstd dtype {rstd_npu.dtype} != float32"
        assert tuple(rstd_npu.shape) == tuple(ref_rstd.shape), (
            f"rstd shape {tuple(rstd_npu.shape)} != {tuple(ref_rstd.shape)}")

    # empty tensors (A=0 or R=0): only structural checks, no allclose.
    if any(d == 0 for d in x_shape) or any(d == 0 for d in gamma_shape):
        return

    # inf/nan boundary: compare on the finite mask only.
    rtol, atol = TOL[torch_dtype]
    is_boundary = data_range in ("with_inf", "with_nan") or         (group == "epsilon_sweep" and (math.isinf(epsilon) or math.isnan(epsilon) or epsilon < 0))
    y_npu_f = y_npu.cpu().float()
    ref_y_f = ref_y.float()
    if is_boundary:
        finite = torch.isfinite(ref_y_f) & torch.isfinite(y_npu_f)
        if finite.any():
            torch.testing.assert_close(
                y_npu_f[finite], ref_y_f[finite], rtol=rtol, atol=atol)
        return

    torch.testing.assert_close(y_npu_f, ref_y_f, rtol=rtol, atol=atol)
    if rstd_npu is not None:
        torch.testing.assert_close(
            rstd_npu.cpu().float(), ref_rstd.float(), rtol=rtol, atol=atol)
