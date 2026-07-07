import torch
import torch_npu
import cann_ops_nn

NPU_BACKEND = "npu"


def _reset_dynamo():
    """重置 dynamo 状态，避免测试间互相干扰"""
    torch._dynamo.reset()


# ---------- 基础功能 ----------

def test_basic_fp16():
    """图模式基础测试：float16 2D 输入"""
    _reset_dynamo()

    @torch.compile(backend=NPU_BACKEND)
    def func(x, gamma):
        return torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    x = torch.randn(4, 64, dtype=torch.float16).npu()
    gamma = torch.ones(64, dtype=torch.float16).npu()

    y_compile, scale_compile, _, _ = func(x, gamma)
    y_eager, scale_eager, _, _ = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    assert y_compile.shape == y_eager.shape, f"y shape: {y_compile.shape} vs {y_eager.shape}"
    assert scale_compile.shape == scale_eager.shape
    assert y_compile.dtype == torch.int8
    assert scale_compile.dtype == torch.float32
    assert torch.equal(y_compile, y_eager), "compile vs eager y mismatch"
    assert torch.allclose(scale_compile, scale_eager, rtol=1e-4, atol=1e-4)
    print("PASS: basic_fp16")


def test_basic_bf16():
    """图模式基础测试：bfloat16 2D 输入"""
    _reset_dynamo()

    @torch.compile(backend=NPU_BACKEND)
    def func(x, gamma):
        return torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    x = torch.randn(4, 64, dtype=torch.bfloat16).npu()
    gamma = torch.ones(64, dtype=torch.bfloat16).npu()

    y_compile, scale_compile, _, _ = func(x, gamma)
    y_eager, scale_eager, _, _ = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    assert torch.equal(y_compile, y_eager), "compile vs eager y mismatch"
    assert y_compile.dtype == torch.int8
    assert scale_compile.dtype == torch.float32
    print("PASS: basic_bf16")


# ---------- 带可选输入 ----------

def test_with_beta():
    """图模式：带 beta 偏置"""
    _reset_dynamo()

    @torch.compile(backend=NPU_BACKEND)
    def func(x, gamma, beta):
        return torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma, beta=beta)

    x = torch.randn(4, 64, dtype=torch.float16).npu()
    gamma = torch.ones(64, dtype=torch.float16).npu()
    beta = torch.zeros(64, dtype=torch.float16).npu()

    y_compile, scale_compile, _, _ = func(x, gamma, beta)
    y_eager, scale_eager, _, _ = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma, beta=beta)

    assert torch.equal(y_compile, y_eager)
    print("PASS: with_beta")


def test_with_smooth_scales():
    """图模式：带 smooth_scales"""
    _reset_dynamo()

    @torch.compile(backend=NPU_BACKEND)
    def func(x, gamma, smooth_scales):
        return torch.ops.cann_ops_nn.rms_norm_dynamic_quant(
            x, gamma, smooth_scales=smooth_scales)

    x = torch.randn(4, 64, dtype=torch.float16).npu()
    gamma = torch.ones(64, dtype=torch.float16).npu()
    smooth_scales = torch.ones(64, dtype=torch.float16).npu()

    y_compile, scale_compile, _, _ = func(x, gamma, smooth_scales)
    y_eager, scale_eager, _, _ = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(
        x, gamma, smooth_scales=smooth_scales)

    assert torch.equal(y_compile, y_eager)
    print("PASS: with_smooth_scales")


def test_with_both_optional():
    """图模式：同时带 smooth_scales 和 beta"""
    _reset_dynamo()

    @torch.compile(backend=NPU_BACKEND)
    def func(x, gamma, smooth_scales, beta):
        return torch.ops.cann_ops_nn.rms_norm_dynamic_quant(
            x, gamma, smooth_scales=smooth_scales, beta=beta)

    x = torch.randn(4, 64, dtype=torch.float16).npu()
    gamma = torch.randn(64, dtype=torch.float16).npu()
    smooth_scales = torch.ones(64, dtype=torch.float16).npu()
    beta = torch.zeros(64, dtype=torch.float16).npu()

    y_compile, scale_compile, _, _ = func(x, gamma, smooth_scales, beta)
    y_eager, scale_eager, _, _ = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(
        x, gamma, smooth_scales=smooth_scales, beta=beta)

    assert torch.equal(y_compile, y_eager)
    print("PASS: with_both_optional")


# ---------- 多维输入 ----------

def test_3d_input():
    """图模式：3D 输入"""
    _reset_dynamo()

    @torch.compile(backend=NPU_BACKEND)
    def func(x, gamma):
        return torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    x = torch.randn(2, 16, 64, dtype=torch.float16).npu()
    gamma = torch.ones(64, dtype=torch.float16).npu()

    y_compile, scale_compile, _, _ = func(x, gamma)
    y_eager, scale_eager, _, _ = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    assert y_compile.shape == y_eager.shape
    assert scale_compile.shape == scale_eager.shape
    assert torch.equal(y_compile, y_eager)
    print("PASS: 3d_input")


def test_4d_input():
    """图模式：4D 输入"""
    _reset_dynamo()

    @torch.compile(backend=NPU_BACKEND)
    def func(x, gamma):
        return torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    x = torch.randn(4, 2, 32, 128, dtype=torch.float16).npu()
    gamma = torch.ones(128, dtype=torch.float16).npu()

    y_compile, scale_compile, _, _ = func(x, gamma)
    y_eager, scale_eager, _, _ = torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    assert y_compile.shape == y_eager.shape
    assert scale_compile.shape == scale_eager.shape
    assert torch.equal(y_compile, y_eager)
    print("PASS: 4d_input")


# ---------- 动态 shape ----------

def test_dynamic_shape():
    """图模式：动态 shape，同一函数处理不同大小输入"""
    _reset_dynamo()

    @torch.compile(backend=NPU_BACKEND, dynamic=True)
    def func(x, gamma):
        return torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, gamma)

    # 第一次调用：小 shape
    x1 = torch.randn(4, 64, dtype=torch.float16).npu()
    gamma = torch.ones(64, dtype=torch.float16).npu()
    y1, s1, _, _ = func(x1, gamma)
    assert y1.shape == (4, 64)
    assert s1.shape == (4,)

    # 第二次调用：大 shape
    x2 = torch.randn(16, 64, dtype=torch.float16).npu()
    y2, s2, _, _ = func(x2, gamma)
    assert y2.shape == (16, 64)
    assert s2.shape == (16,)

    print("PASS: dynamic_shape")


# ---------- 内嵌模型 ----------

def test_compile_in_model():
    """图模式：nn.Module 内嵌算子"""
    _reset_dynamo()

    class RMSNormQuantModel(torch.nn.Module):
        def __init__(self, gamma):
            super().__init__()
            self.gamma = torch.nn.Parameter(gamma)

        def forward(self, x):
            return torch.ops.cann_ops_nn.rms_norm_dynamic_quant(x, self.gamma)

    gamma = torch.ones(64, dtype=torch.float16).npu()
    model = RMSNormQuantModel(gamma).npu()
    compiled_model = torch.compile(model, backend=NPU_BACKEND)

    x = torch.randn(4, 64, dtype=torch.float16).npu()
    y_compile, scale_compile, _, _ = compiled_model(x)
    y_eager, scale_eager, _, _ = model(x)

    assert torch.equal(y_compile, y_eager), "model compile vs eager mismatch"
    assert y_compile.shape == (4, 64)
    assert scale_compile.shape == (4,)
    print("PASS: compile_in_model")


if __name__ == "__main__":
    print("=== Torch Graph Mode (npu backend) RmsNormDynamicQuant Tests ===")
    test_basic_fp16()
    test_basic_bf16()
    test_with_beta()
    test_with_smooth_scales()
    test_with_both_optional()
    test_3d_input()
    test_4d_input()
    test_dynamic_shape()
    test_compile_in_model()
    print("=== All tests passed ===")
