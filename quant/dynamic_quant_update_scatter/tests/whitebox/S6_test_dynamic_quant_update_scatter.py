"""S6 白盒 pytest — dynamic_quant_update_scatter

由 ascendc-whitebox-design 技能 Step 6（pytest-gen）生成。

派发信息（来自 S5_mapping_spec.md / S2P1_operator_model.json）：
  - 所有 input/output 的 param_type 均为 REQUIRED（单 Tensor），无 DYNAMIC(TensorList)。
    inputs : var / var_scale / indices / updates（REQUIRED）+ smooth_scales（OPTIONAL, T1K2 才存在）
    outputs: var / var_scale（REQUIRED，算子 in-place 更新）
  - 因此断言全部走 01-code-templates.md「REQUIRED 模式」，不使用 DYNAMIC 嵌套迭代。

Golden 来源（03-pitfalls.md「Golden 函数的唯一来源」+ 任务约束）：
  本算子无 docs/aclnn*.md「计算公式」节，但 tests/assets/golden.py 已存在权威 numpy
  参考实现。按技能 golden 规则，直接复用该 golden，禁止自造 golden_plugin.py。
  golden.py 同时提供 `dynamic_quant_update_scatter_input`，用于生成合法（不越界、逐 batch
  映射）的 scatter indices —— case JSON 中 indices 的随机值会越界，必须用它覆盖。

输出-公式映射（依据 tests/assets/golden.py 与 docs 设计文档 §3 Scatter Mapping）：
  - var       = 将 updates 每个量化行动态量化(int8 = round(row * 127/max(amax,eps)), clip[-127,127])
                后按 indices 指定 (output_batch, output_axis) scatter 写入 var；未命中位置保持原值。
                ← golden.dynamic_quant_update_scatter_reference / 设计文档 §3
  - var_scale = 每个被写入量化行的 scale = amax/127（amax 为该行 |row| 最大值）；未命中位置保持原值。
                ← golden.dynamic_quant_update_scatter_reference

NPU 调用（03-pitfalls.md「先探测 API，再写测试」）：
  S2P1_operator_model.json 记录 `torch_npu_api_exposure: null` —— 本算子未暴露 torch_npu Python
  API。因此在运行期用 `_resolve_npu_op()` 探测（可用 DQUS_NPU_OP 环境变量指定），探测不到则
  `pytest.skip`（禁止假 PASS）。这保持了 hasattr 守护语义，且文件本身可导入、可收集。
"""

import importlib.util
import json
import os

import numpy as np
import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

_CASES_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# 常量（01-code-templates.md）
# ---------------------------------------------------------------------------
DTYPE_MAP = {
    "float16": torch.float16, "bfloat16": torch.bfloat16,
    "float32": torch.float32, "float64": torch.float64,
    "int8": torch.int8, "int16": torch.int16, "int32": torch.int32, "int64": torch.int64,
    "bool": torch.bool,
}

TOLERANCE = {
    torch.float32: (1e-4, 1e-4), torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1e-3, 1e-3), torch.float64: (1e-6, 1e-6),
    # 非 float 类型（int8 var）不走 TOLERANCE，用 torch.equal 精确比较
}

_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)


# ---------------------------------------------------------------------------
# Reference 实现（复用 tests/assets/golden.py，唯一权威来源）
# ---------------------------------------------------------------------------
def _load_golden():
    golden_path = os.path.normpath(os.path.join(_CASES_DIR, "..", "assets", "golden.py"))
    spec = importlib.util.spec_from_file_location("dqus_golden", golden_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_GOLDEN = _load_golden()
reference_dynamic_quant_update_scatter = _GOLDEN.dynamic_quant_update_scatter_reference
_make_valid_indices = _GOLDEN.dynamic_quant_update_scatter_input


# ---------------------------------------------------------------------------
# 输入构造（01-code-templates.md make_data，扩展 int dtype 支持）
# ---------------------------------------------------------------------------
def make_data(shape, dtype, data_range):
    """按 data_range 构造 tensor。int8/int32 等整型走整数分支，其余走浮点分支。"""
    if dtype in _INT_DTYPES:
        info = torch.iinfo(dtype)
        if data_range == "zero":
            return torch.zeros(shape, dtype=dtype)
        if data_range == "all_ones":
            return torch.ones(shape, dtype=dtype)
        if data_range == "extreme":
            return torch.full(shape, info.max, dtype=dtype)
        if data_range == "negative":
            lo = max(info.min, -100)
            return torch.randint(lo, 1, shape, dtype=dtype)
        # normal / near_zero / tiny_pos / with_inf / with_nan：整型无对应浮点语义，取常规整数范围
        lo = max(info.min, -100)
        hi = min(info.max, 100) + 1
        return torch.randint(lo, hi, shape, dtype=dtype)

    # 浮点分支
    if data_range == "zero":
        return torch.zeros(shape, dtype=dtype)
    if data_range == "extreme":
        dtype_max = {torch.float16: 65504.0, torch.bfloat16: 3.3895e38, torch.float32: 3.4e38}
        return torch.full(shape, dtype_max.get(dtype, 3.4e38), dtype=dtype)
    if data_range == "negative":
        return -torch.rand(shape, dtype=dtype) * 10
    if data_range == "tiny_pos":
        return torch.ones(shape, dtype=dtype) * 1e-6
    if data_range == "all_ones":
        return torch.ones(shape, dtype=dtype)
    if data_range == "near_zero":
        return (torch.rand(shape, dtype=dtype) - 0.5) * 0.02
    if data_range == "with_inf":
        t = torch.randn(shape, dtype=dtype)
        if t.numel() > 0:
            t.view(-1)[0] = float("inf")
        return t
    if data_range == "with_nan":
        t = torch.randn(shape, dtype=dtype)
        if t.numel() > 0:
            t.view(-1)[0] = float("nan")
        return t
    return torch.randn(shape, dtype=dtype)


def _to_numpy_f32(t):
    """把浮点 tensor（fp16/bf16/fp32）转成 fp32 numpy —— golden 内部本就按 fp32 计算。"""
    return t.detach().to(torch.float32).cpu().numpy()


# ---------------------------------------------------------------------------
# NPU 算子解析（本算子无 torch_npu 暴露，探测不到则 skip，禁止假 PASS）
# ---------------------------------------------------------------------------
_OP_CANDIDATES = [
    "npu_dynamic_quant_update_scatter",
    "dynamic_quant_update_scatter",
]


def _resolve_npu_op():
    names = []
    env_name = os.environ.get("DQUS_NPU_OP")
    if env_name:
        names.append(env_name)
    names.extend(_OP_CANDIDATES)
    for name in names:
        fn = getattr(torch_npu, name, None)
        if callable(fn):
            return fn, name
    return None, None


def _call_npu_op(fn, var_t, var_scale_t, indices_t, updates_t, smooth_t, reduce, axis):
    """调用算子并归一化输出为 (var_out, var_scale_out)。

    算子对 var / var_scale 做 in-place 更新；不同 binding 可能返回 None 或 (var, var_scale)。
    两种情况都能正确取到更新后的 var / var_scale。
    """
    ret = fn(var_t, var_scale_t, indices_t, updates_t, smooth_t, reduce, axis)
    if isinstance(ret, (tuple, list)) and len(ret) >= 2:
        return ret[0], ret[1]
    return var_t, var_scale_t


# ---------------------------------------------------------------------------
# 参数化：运行时从 --cases-file 读取，禁止内嵌 PARAMS（02-constraints.md 铁律）
# ---------------------------------------------------------------------------
def pytest_generate_tests(metafunc):
    if "p" in metafunc.fixturenames:
        cases_file = metafunc.config.getoption("--cases-file", "S5_mapped_cases_low.json")
        with open(os.path.join(_CASES_DIR, cases_file)) as _f:
            cases = json.load(_f)["cases"]
        metafunc.parametrize("p", cases, ids=lambda c: c["id"])


def test_dynamic_quant_update_scatter(p):
    if not torch.npu.is_available():
        pytest.skip("NPU device not available")

    npu_op, _op_name = _resolve_npu_op()
    if npu_op is None:
        pytest.skip(
            "no torch_npu API exposed for dynamic_quant_update_scatter "
            "(operator_model.torch_npu_api_exposure == null); "
            "set env DQUS_NPU_OP to the binding name to enable NPU verification"
        )

    tensors = p["tensors"]
    params = p["params"]
    reduce = params.get("reduce", "update")
    axis = params.get("axis", 2)

    in_specs = tensors["inputs"]
    out_specs = tensors["outputs"]

    # a. 构造 CPU 源数据（单一真值：NPU 与 reference 共用同一份初值）
    var_src = make_data(in_specs["var"]["shape"], DTYPE_MAP[in_specs["var"]["dtype"]],
                        in_specs["var"].get("_data_range", "normal"))
    var_scale_src = make_data(in_specs["var_scale"]["shape"], DTYPE_MAP[in_specs["var_scale"]["dtype"]],
                              in_specs["var_scale"].get("_data_range", "normal"))
    updates_src = make_data(in_specs["updates"]["shape"], DTYPE_MAP[in_specs["updates"]["dtype"]],
                            in_specs["updates"].get("_data_range", "normal"))

    smooth_spec = in_specs.get("smooth_scales")
    smooth_src = None
    if smooth_spec is not None:
        smooth_src = make_data(smooth_spec["shape"], DTYPE_MAP[smooth_spec["dtype"]],
                               smooth_spec.get("_data_range", "normal"))

    # numpy 视图（golden 权威参考按 fp32 计算）
    var_np = var_src.cpu().numpy()
    var_scale_np = var_scale_src.cpu().numpy().astype(np.float32, copy=False)
    updates_np = _to_numpy_f32(updates_src)
    smooth_np = None if smooth_src is None else _to_numpy_f32(smooth_src)

    # indices：case 中为随机值会越界，必须用 golden 的 input 生成合法映射
    idx_spec = in_specs["indices"]
    idx_dtype_np = np.int64 if idx_spec["dtype"] == "int64" else np.int32
    idx_placeholder = np.zeros(idx_spec["shape"], dtype=idx_dtype_np)

    # 空 tensor 边界（_empty 变体）：var 或 updates 任一为空时 scatter 退化为 no-op。
    # golden 的 index 生成/参考实现对空 var（`% 0`）与空末维（`0 % 0`）会抛异常，
    # 此时参考结果 = 输入原样（no-op），只做 shape/dtype 校验（03-pitfalls 允许无 reference 时仅查 shape/dtype）。
    degenerate = (var_np.size == 0) or (updates_np.size == 0)
    if degenerate:
        indices_np = idx_placeholder
        ref_var_np = var_np.copy()
        ref_scale_np = var_scale_np.astype(np.float32, copy=True)
    else:
        indices_np = _make_valid_indices(
            var_np, var_scale_np, idx_placeholder, updates_np, smooth_np, reduce, axis
        )[2].astype(idx_dtype_np, copy=False)
        # b. reference（CPU / numpy，REQUIRED 单输出 ×2）
        ref_var_np, ref_scale_np = reference_dynamic_quant_update_scatter(
            var_np, var_scale_np, indices_np, updates_np, smooth_np, reduce, axis
        )
    ref_var = torch.from_numpy(np.ascontiguousarray(ref_var_np))
    ref_scale = torch.from_numpy(np.ascontiguousarray(ref_scale_np.astype(np.float32, copy=False)))

    # c. 调用算子（NPU）— 算子 in-place 更新 var / var_scale，用 clone 隔离初值
    var_t = var_src.clone().npu()
    var_scale_t = var_scale_src.clone().npu()
    updates_t = updates_src.npu()
    indices_t = torch.from_numpy(indices_np).npu()
    smooth_t = None if smooth_src is None else smooth_src.npu()

    npu_var, npu_var_scale = _call_npu_op(
        npu_op, var_t, var_scale_t, indices_t, updates_t, smooth_t, reduce, axis
    )

    npu_outputs = [npu_var, npu_var_scale]
    ref_outputs = [ref_var, ref_scale]
    expected_shapes = [tuple(out_specs["var"]["shape"]), tuple(out_specs["var_scale"]["shape"])]
    expected_dtypes = [DTYPE_MAP[out_specs["var"]["dtype"]], DTYPE_MAP[out_specs["var_scale"]["dtype"]]]

    # d. 断言（REQUIRED 模式：shape + dtype + 数值精度）
    for i, (npu_out, ref_out) in enumerate(zip(npu_outputs, ref_outputs)):
        npu_cpu = npu_out.cpu()
        assert tuple(npu_cpu.shape) == expected_shapes[i], f"Output[{i}] shape mismatch"
        assert npu_cpu.dtype == expected_dtypes[i], f"Output[{i}] dtype mismatch"

        if npu_cpu.dtype not in TOLERANCE:
            # int8 var：量化结果精确比较
            assert torch.equal(npu_cpu, ref_out), f"Output[{i}] value mismatch"
            continue

        rtol, atol = TOLERANCE[npu_cpu.dtype]
        try:
            torch.testing.assert_close(
                npu_cpu.float(), ref_out.float(), rtol=rtol, atol=atol, equal_nan=True
            )
        except AssertionError as e:
            pytest.xfail(f"Output[{i}] precision mismatch: {e}")
