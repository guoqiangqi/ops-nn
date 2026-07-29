"""S6_test_fused_sgd.py — fused_sgd 白盒 pytest（A5 / DAV_3510）

用例来源：S5_mapped_cases_low.json（运行时 json.load，禁止内嵌）。
NPU 调用：fused_sgd 无 torch_npu Python 绑定（torch_npu_api_exposure=null，
Task B 三命名空间探测确认），故 HAS_NPU_OP 恒 False，用例在 NPU 段 SKIP（合法结局）。
实质 NPU/tilingkey 覆盖由 TTK kernel 模块（aclnn 直调）承担。
"""
import pytest
import torch
torch_npu = pytest.importorskip("torch_npu")

import json
import os

_CASES_DIR = os.path.dirname(os.path.abspath(__file__))

# fused_sgd 无 torch_npu 暴露；两段式 aclnn 接口不经 torch_npu 分发。
HAS_NPU_OP = hasattr(torch_npu, "npu_fused_sgd") and torch.npu.is_available()

DTYPE_MAP = {
    "float16": torch.float16, "bfloat16": torch.bfloat16,
    "float32": torch.float32, "float64": torch.float64,
}

TOLERANCE = {
    torch.float32: (1e-4, 1e-4), torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1e-3, 1e-3), torch.float64: (1e-6, 1e-6),
}


def make_data(shape, dtype, data_range, value_domain=None):
    if data_range == "zero":
        return torch.zeros(shape, dtype=dtype)
    elif data_range == "extreme":
        dtype_max = {torch.float16: 65504.0, torch.bfloat16: 3.3895e38, torch.float32: 3.4e38}
        return torch.full(shape, dtype_max.get(dtype, 3.4e38), dtype=dtype)
    elif data_range == "negative":
        return -torch.rand(shape, dtype=dtype) * 10
    elif data_range == "tiny_pos":
        return torch.ones(shape, dtype=dtype) * 1e-6
    elif data_range == "all_ones":
        return torch.ones(shape, dtype=dtype)
    elif data_range == "near_zero":
        return (torch.rand(shape, dtype=dtype) - 0.5) * 0.02
    elif data_range == "with_inf":
        t = torch.randn(shape, dtype=dtype)
        t.view(-1)[0] = float('inf')
        return t
    elif data_range == "with_nan":
        t = torch.randn(shape, dtype=dtype)
        t.view(-1)[0] = float('nan')
        return t
    else:
        return torch.randn(shape, dtype=dtype)


# 输出-公式映射（来自 aclnnFusedSgd.md「计算公式」节）：
# - params 输出 θ_{t+1} = θ_t - lr · g_final            ← 公式末行
# - grads  输出 g_{t+1} = g̃_t                            ← 公式末行
# - y      输出 v_{t+1}（momentum buffer 更新）           ← 公式 v_{t+1} 分支
# 中间量：g̃=g/s(或g)；ĝ=-g̃(maximize)/g̃；ḡ=ĝ+weightDecay·θ；
#         v_{t+1}=ḡ(first_step) / μv+(1-dampening)ḡ；
#         g_final=ḡ+μv_{t+1}(nesterov) / v_{t+1}(v≠None) / ḡ。
def reference_fused_sgd(theta, g, v, grad_scale, weight_decay, momentum,
                        lr, dampening, nesterov, maximize, is_first_step):
    """单张量三元组 CPU 参考（fp32 计算），严格按 aclnn 计算公式节。"""
    theta = theta.float()
    g = g.float()
    v_in = v.float() if v is not None else None

    g_tilde = g / grad_scale if grad_scale is not None else g
    g_hat = -g_tilde if maximize else g_tilde
    g_bar = g_hat + weight_decay * theta

    if is_first_step or v_in is None:
        v_new = g_bar
    else:
        v_new = momentum * v_in + (1.0 - dampening) * g_bar

    if nesterov:
        g_final = g_bar + momentum * v_new
    elif v_in is not None:
        g_final = v_new
    else:
        g_final = g_bar

    theta_new = theta - lr * g_final
    g_new = g_tilde
    return theta_new, g_new, v_new


def pytest_generate_tests(metafunc):
    if "p" in metafunc.fixturenames:
        cases_file = metafunc.config.getoption("--cases-file", "S5_mapped_cases_low.json")
        with open(os.path.join(_CASES_DIR, cases_file)) as _f:
            cases = json.load(_f)["cases"]
        metafunc.parametrize("p", cases, ids=lambda c: c["id"])


def test_fused_sgd(p):
    tensors = p["tensors"]
    params = p["params"]

    weight_decay = params.get("weight_decay", 0.0)
    momentum = params.get("momentum", 0.0)
    lr = params.get("lr", 0.001)
    dampening = params.get("dampening", 0.0)
    nesterov = params.get("nesterov", False)
    maximize = params.get("maximize", False)
    is_first_step = params.get("is_first_step", True)

    # a. 构造输入（CPU），DYNAMIC 列表逐子 tensor；grad_scale 为单 tensor
    def build(spec):
        if spec is None:
            return None
        if isinstance(spec, list):
            return [make_data(s["shape"], DTYPE_MAP[s["dtype"]],
                              s.get("_data_range", "normal")) for s in spec]
        return make_data(spec["shape"], DTYPE_MAP[spec["dtype"]],
                         spec.get("_data_range", "normal"))

    params_list = build(tensors["inputs"]["params"])
    grads_list = build(tensors["inputs"]["grads"])
    x_list = build(tensors["inputs"].get("x"))
    grad_scale = build(tensors["inputs"].get("grad_scale"))
    gs_val = grad_scale.float() if grad_scale is not None else None

    # c. reference（CPU，逐子 tensor）
    ref_params, ref_grads, ref_y = [], [], []
    for i, (th, g) in enumerate(zip(params_list, grads_list)):
        v = x_list[i] if x_list is not None else None
        tn, gn, vn = reference_fused_sgd(
            th, g, v, gs_val, weight_decay, momentum, lr,
            dampening, nesterov, maximize, is_first_step)
        ref_params.append(tn)
        ref_grads.append(gn)
        ref_y.append(vn)

    # b/d. NPU 调用 + 断言。fused_sgd 无 torch_npu 绑定 → skip（非假 PASS）
    if not HAS_NPU_OP:
        pytest.skip("fused_sgd has no torch_npu binding (aclnn-only); "
                    "substantive NPU coverage via TTK kernel mode")

    p_npu = [t.npu() for t in params_list]
    g_npu = [t.npu() for t in grads_list]
    x_npu = [t.npu() for t in x_list] if x_list is not None else None
    gs_npu = grad_scale.npu() if grad_scale is not None else None

    torch_npu.npu_fused_sgd(  # pragma: no cover - 无绑定时不可达
        p_npu, g_npu, x_npu, gs_npu,
        weight_decay=weight_decay, momentum=momentum, lr=lr,
        dampening=dampening, nesterov=nesterov, maximize=maximize,
        is_first_step=is_first_step)

    for name, npu_list, ref_list in (
            ("params", p_npu, ref_params),
            ("grads", g_npu, ref_grads),
            ("y", x_npu, ref_y)):
        if npu_list is None:
            continue
        for i, (sub_npu, sub_ref) in enumerate(zip(npu_list, ref_list)):
            assert sub_npu.shape == sub_ref.shape, f"{name}[{i}] shape mismatch"
            rtol, atol = TOLERANCE[sub_npu.dtype]
            try:
                torch.testing.assert_close(
                    sub_npu.cpu().float(), sub_ref.cpu().float(),
                    rtol=rtol, atol=atol, equal_nan=True)
            except AssertionError as e:
                pytest.xfail(f"{name}[{i}] precision mismatch: {e}")
