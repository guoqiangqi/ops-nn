import torch
# import torch_npu
import cann_ops_nn

NPU_BACKEND = "npu"

DTYPE_TOLERANCE = {
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1e-2, 1e-2),
    torch.float32: (1e-4, 1e-4),
}


matmul_func = torch.compile(
    lambda x1, x2: torch.ops.cann_ops_nn.mat_mul_v3(x1, x2),
    backend=NPU_BACKEND,
)


def test_converter_registered():
    target = torch.ops.cann_ops_nn.mat_mul_v3.default
    assert hasattr(target, "_ge_converter"), "convert_mat_mul_v3 not registered"
    conv = target._ge_converter
    import inspect
    src = inspect.getsource(conv.__wrapped__)
    assert "MatMulV3" in src
    assert "ge.MatMul" not in src
    assert "ge.BatchMatMul" not in src
    print(f"PASS: converter_registered (fn={conv.__name__})")


def test_basic_fp16():
    torch._dynamo.reset()
    x1 = torch.randn(16, 32, dtype=torch.float16).npu()
    x2 = torch.randn(32, 16, dtype=torch.float16).npu()
    result = matmul_func(x1, x2)
    expected = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
    assert result.shape == (16, 16), f"shape mismatch: {result.shape}"
    assert result.dtype == torch.float16
    assert torch.allclose(result, expected, rtol=1e-3, atol=1e-3)
    print("PASS: basic_fp16")


def test_compile_vs_eager_all_dtypes():
    for dtype in [torch.float16, torch.bfloat16, torch.float32]:
        torch._dynamo.reset()
        m, k, n = 16, 32, 16
        x1 = torch.randn(m, k, dtype=dtype).npu()
        x2 = torch.randn(k, n, dtype=dtype).npu()
        result_compile = matmul_func(x1, x2)
        result_eager = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        rtol, atol = DTYPE_TOLERANCE[dtype]
        assert torch.allclose(result_compile, result_eager, rtol=rtol, atol=atol)
        assert result_compile.shape == result_eager.shape
        assert result_compile.dtype == result_eager.dtype
        print(f"PASS: compile_vs_eager_{dtype}")


def test_compile_vs_cpu():
    for dtype in [torch.float16, torch.bfloat16, torch.float32]:
        torch._dynamo.reset()
        m, k, n = 16, 32, 16
        x1 = torch.randn(m, k, dtype=dtype).npu()
        x2 = torch.randn(k, n, dtype=dtype).npu()
        result_compile = matmul_func(x1, x2)
        result_cpu = torch.matmul(x1.cpu(), x2.cpu())
        rtol, atol = DTYPE_TOLERANCE[dtype]
        assert torch.allclose(result_compile.cpu().float(), result_cpu.float(), rtol=rtol, atol=atol)
        print(f"PASS: compile_vs_cpu_{dtype}")


def test_dynamic_shape():
    torch._dynamo.reset()
    matmul_func_dynamic = torch.compile(
        lambda x1, x2: torch.ops.cann_ops_nn.mat_mul_v3(x1, x2),
        backend=NPU_BACKEND, dynamic=True,
    )
    x1 = torch.randn(16, 32, dtype=torch.float16).npu()
    x2 = torch.randn(32, 16, dtype=torch.float16).npu()
    result1 = matmul_func_dynamic(x1, x2)
    assert result1.shape == (16, 16)
    x1_big = torch.randn(64, 32, dtype=torch.float16).npu()
    x2_big = torch.randn(32, 64, dtype=torch.float16).npu()
    result2 = matmul_func_dynamic(x1_big, x2_big)
    assert result2.shape == (64, 64)
    print("PASS: dynamic_shape")


def test_compile_in_model():
    torch._dynamo.reset()
    class SimpleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.compiled = matmul_func

        def forward(self, x1, x2):
            return self.compiled(x1, x2)

    model = SimpleModel().npu()
    x1 = torch.randn(16, 32, dtype=torch.float16).npu()
    x2 = torch.randn(32, 16, dtype=torch.float16).npu()
    result = model(x1, x2)
    result_eager = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
    assert torch.allclose(result, result_eager, rtol=1e-3, atol=1e-3)
    assert result.shape == (16, 16)
    print("PASS: compile_in_model")


def test_compile_with_weight():
    torch._dynamo.reset()
    weight = torch.nn.Parameter(torch.randn(32, 16, dtype=torch.float16).npu())
    compiled_weight = torch.compile(
        lambda x: torch.ops.cann_ops_nn.mat_mul_v3(x, weight),
        backend=NPU_BACKEND,
    )
    x = torch.randn(16, 32, dtype=torch.float16).npu()
    result = compiled_weight(x)
    assert result.shape == (16, 16)
    print("PASS: compile_with_weight")


if __name__ == "__main__":
    print("=== Torch Graph Mode (npu backend) MatMulV3 Tests ===")
    test_converter_registered()
    test_basic_fp16()
    test_compile_vs_eager_all_dtypes()
    test_compile_vs_cpu()
    test_dynamic_shape()
    test_compile_in_model()
    test_compile_with_weight()
    print("=== All tests passed ===")
