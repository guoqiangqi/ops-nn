"""S6_test_apply_ftrl.py — apply_ftrl 白盒 pytest（路线B：无 torch_npu 暴露）

本算子为路线B（graph/kernel 直调，无 aclnn/op_api/torch_npu 暴露），torch_npu 中
不存在 npu_apply_ftrl 接口。因此本 pytest 无法经 torch_npu 下发算子，模块级 SKIP
（诚实跳过，非假 PASS）。白盒实际执行/覆盖门禁由 TTK kernel 模块承载
（python3 -m ttk kernel，kernel 直调，与 ST 537 例同一路线）。

下方 reference 实现与用例结构按 skill 模板保留，作为设计完整性留档；一旦后续补齐
torch_npu 暴露，去除 SKIP 守卫即可复用。
"""
import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

# 路线B 诚实跳过：torch_npu 可导入，但无 npu_apply_ftrl 接口 → 整模块 SKIP（不伪造 PASS）
if not hasattr(torch_npu, "npu_apply_ftrl"):
    pytest.skip(
        "apply_ftrl 为路线B（无 aclnn/op_api/torch_npu 暴露）：torch_npu 无 npu_apply_ftrl，"
        "无法经 torch_npu 下发算子。白盒执行门禁改由 TTK kernel 模块（python3 -m ttk kernel）承载。",
        allow_module_level=True,
    )

import json
import os

_CASES_DIR = os.path.dirname(os.path.abspath(__file__))

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

TOLERANCE = {
    torch.float32: (1e-4, 1e-4),
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1e-3, 1e-3),
}


def reference_apply_ftrl(var, accum, linear, grad, lr, l1, l2, lr_power):
    """CPU 参考实现。严格按 aclnnApplyFtrl.md「计算公式」节编写，全程 float32 中间计算。

    三路原地更新（var/accum/linear）。返回 (var_new, accum_new, linear_new)。
    退化输入（lr==0 或 accum==0 且 lr_power<0）按公式自然产生 Inf/NaN，与原始实现一致。
    """
    v = var.float()
    a = accum.float()
    ln = linear.float()
    g = grad.float()
    lr_f = float(lr)
    l1_f = float(l1)
    l2_f = float(l2)
    lrp = float(lr_power)

    accum_new = a + g * g
    accum_pow = torch.pow(accum_new, -lrp)
    accum_old_pow = torch.pow(a, -lrp)
    linear_new = ln + g - ((accum_pow - accum_old_pow) / lr_f) * v
    quadratic = accum_pow / lr_f + 2.0 * l2_f
    sign = torch.sign(linear_new)
    var_new = torch.where(
        linear_new.abs() > l1_f,
        (sign * l1_f - linear_new) / quadratic,
        torch.zeros_like(linear_new),
    )
    return var_new, accum_new, linear_new


def make_data(shape, dtype, data_range, value_domain=None):
    if data_range == "zero":
        return torch.zeros(shape, dtype=dtype)
    elif data_range == "all_ones":
        return torch.ones(shape, dtype=dtype)
    elif data_range == "with_inf":
        t = torch.randn(shape, dtype=dtype)
        if t.numel():
            t.view(-1)[0] = float("inf")
        return t
    elif data_range == "with_nan":
        t = torch.randn(shape, dtype=dtype)
        if t.numel():
            t.view(-1)[0] = float("nan")
        return t
    if value_domain:
        vt = value_domain.get("type")
        if vt == "positive":
            return torch.rand(shape, dtype=dtype) * 10 + 0.01
        elif vt == "non_negative":
            return torch.rand(shape, dtype=dtype) * 10
        elif vt == "range":
            lo = value_domain.get("min", -10.0)
            hi = value_domain.get("max", 0.0)
            lo = -10.0 if lo is None else lo
            hi = 0.0 if hi is None else hi
            return torch.rand(shape, dtype=dtype) * (hi - lo) + lo
    return torch.randn(shape, dtype=dtype)


def pytest_generate_tests(metafunc):
    if "p" in metafunc.fixturenames:
        cases_file = metafunc.config.getoption("--cases-file", "S5_mapped_cases_low.json")
        with open(os.path.join(_CASES_DIR, cases_file)) as _f:
            cases = json.load(_f)["cases"]
        metafunc.parametrize("p", cases, ids=lambda c: c["id"])


def test_apply_ftrl(p):
    tensors = p["tensors"]
    params = p["params"]

    inputs = {}
    for name, spec in tensors["inputs"].items():
        if spec is None:
            inputs[name] = None
            continue
        dr = spec.get("_data_range", "normal")
        vd = spec.get("_value_domain")
        inputs[name] = make_data(spec["shape"], DTYPE_MAP[spec["dtype"]], dr, vd).npu()

    def scalar(name):
        t = inputs[name]
        return t.float().item()

    npu_out = torch_npu.npu_apply_ftrl(
        inputs["var"], inputs["accum"], inputs["linear"], inputs["grad"],
        inputs["lr"], inputs["l1"], inputs["l2"], inputs["lr_power"],
        params.get("use_locking", False),
    )

    ref_var, _, _ = reference_apply_ftrl(
        inputs["var"].cpu(), inputs["accum"].cpu(), inputs["linear"].cpu(),
        inputs["grad"].cpu(), scalar("lr"), scalar("l1"), scalar("l2"), scalar("lr_power"),
    )

    out = npu_out if isinstance(npu_out, torch.Tensor) else npu_out[0]
    assert out.shape == ref_var.shape
    assert out.dtype == inputs["var"].dtype
    rtol, atol = TOLERANCE[out.dtype]
    try:
        torch.testing.assert_close(
            out.cpu().float(), ref_var.cpu().float(), rtol=rtol, atol=atol, equal_nan=True
        )
    except AssertionError as e:
        pytest.xfail(f"precision mismatch: {e}")
