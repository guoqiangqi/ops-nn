"""
FusedTanhGateResidual 算子精度对拍测试（pytest 格式，仓库内可运行）。

前置条件：算子已构建并安装到 $CUSTOM_OPP_PATH。
运行方式：pytest tests/test_fused_tanh_gate_residual.py
"""
import os

import pytest
import torch

torch.manual_seed(42)

DEV = "npu:0" if torch.npu.is_available() else "cpu"
DTYPE = torch.bfloat16


def _load_op():
    """加载算子 shim（路径从环境变量取，不硬编码）。"""
    op_src = os.environ.get("TGR_SHIM_PATH")
    if op_src is None:
        pytest.skip("TGR_SHIM_PATH 未设置（需要指向 pta shim 的 .cpp 文件）")
    from torch.utils.cpp_extension import load

    return load(
        name="pta_fused_tgr_test",
        sources=[op_src],
        extra_include_paths=[
            os.environ.get("CANN_INCLUDE", "/usr/local/Ascend/cann/latest/include"),
            os.environ.get("CUSTOM_OPP_API_INCLUDE", ""),
        ],
        extra_ldflags=[
            f"-L{os.environ.get('CANN_LIB64', '/usr/local/Ascend/cann/latest/lib64')}",
            "-lascendcl",
            f"-L{os.environ.get('CUSTOM_OPP_API_LIB', '')}" if os.environ.get("CUSTOM_OPP_API_LIB") else "",
        ],
        verbose=False,
    )


_mod = _load_op() if torch.npu.is_available() else None


@pytest.mark.skipif(_mod is None, reason="NPU 不可用或 TGR_SHIM_PATH 未设置")
class TestFusedTanhGateResidual:
    """三模型量级 + 极小/极大形状 + 小 gate 精度边界。"""

    @pytest.mark.parametrize("S,D", [(4096, 4096), (2048, 3072), (1024, 2048), (128, 64), (8192, 2048)])
    def test_bitwise_equal(self, S, D):
        """逐位一致：torch.equal 必须为 True。"""
        x = (torch.randn(S, D, device=DEV) * 0.8).to(DTYPE)
        val = (torch.randn(S, D, device=DEV) * 0.8).to(DTYPE)
        gate = (torch.randn(1, D, device=DEV) * 0.7).to(DTYPE)
        y = torch.empty(S, D, dtype=DTYPE, device=DEV)
        _mod.fused_tanh_gate_residual(x, gate, val, y)
        ref = x + torch.tanh(gate) * val
        torch.npu.synchronize()
        assert torch.equal(y, ref), f"S={S} D={D}: torch.equal=False"

    @pytest.mark.parametrize("gval", [1e-8, 1e-7, 1e-6, 2**-30])
    def test_small_gate_precision(self, gval):
        """小 gate 精度边界：tanh(2σ(2g)−1) 在小 gate 处应与 torch.tanh 一致。"""
        S, D = 16, 64
        x = torch.zeros(S, D, dtype=DTYPE, device=DEV)
        val = torch.ones(S, D, dtype=DTYPE, device=DEV)
        gate = torch.full((1, D), gval, dtype=DTYPE, device=DEV)
        y = torch.empty(S, D, dtype=DTYPE, device=DEV)
        _mod.fused_tanh_gate_residual(x, gate, val, y)
        ref = x + torch.tanh(gate) * val
        torch.npu.synchronize()
        assert torch.equal(y, ref), f"gate={gval}: 期望 {ref[0,0].item():.2e}, 实际 {y[0,0].item():.2e}"
