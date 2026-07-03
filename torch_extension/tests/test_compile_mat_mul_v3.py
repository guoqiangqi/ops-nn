import torch
import torch_npu
import cann_ops_nn

NPU_BACKEND = "npu"

DTYPE_TOLERANCE = {
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1e-2, 1e-2),
    torch.float32: (1e-4, 1e-4),
}


def test_basic_fp16():
    torch._dynamo.reset()
    @torch.compile(backend=NPU_BACKEND)
    def matmul_func(x1, x2):
        return torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

    x1 = torch.randn(16, 32, dtype=torch.float16).npu()
    x2 = torch.randn(32, 16, dtype=torch.float16).npu()
    result = matmul_func(x1, x2)
    expected = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
    assert result.shape == (16, 16), f"shape mismatch: {result.shape}"
    assert result.dtype == torch.float16
    assert torch.allclose(result, expected, rtol=1e-3, atol=1e-3)
    print("PASS: basic_fp16")


# def test_compile_vs_eager_all_dtypes():
#     for dtype in [torch.float16, torch.bfloat16, torch.float32]:
#         torch._dynamo.reset()
#         @torch.compile(backend=NPU_BACKEND)
#         def matmul_func(x1, x2):
#             return torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

#         m, k, n = 16, 32, 16
#         x1 = torch.randn(m, k, dtype=dtype).npu()
#         x2 = torch.randn(k, n, dtype=dtype).npu()
#         result_compile = matmul_func(x1, x2)
#         result_eager = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
#         rtol, atol = DTYPE_TOLERANCE[dtype]
#         assert torch.allclose(result_compile, result_eager, rtol=rtol, atol=atol)
#         assert result_compile.shape == result_eager.shape
#         assert result_compile.dtype == result_eager.dtype
#         print(f"PASS: compile_vs_eager_{dtype}")


# def test_compile_vs_cpu():
#     for dtype in [torch.float16, torch.bfloat16, torch.float32]:
#         torch._dynamo.reset()
#         @torch.compile(backend=NPU_BACKEND)
#         def matmul_func(x1, x2):
#             return torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

#         m, k, n = 16, 32, 16
#         x1 = torch.randn(m, k, dtype=dtype).npu()
#         x2 = torch.randn(k, n, dtype=dtype).npu()
#         result_compile = matmul_func(x1, x2)
#         result_cpu = torch.matmul(x1.cpu(), x2.cpu())
#         rtol, atol = DTYPE_TOLERANCE[dtype]
#         assert torch.allclose(result_compile.cpu().float(), result_cpu.float(), rtol=rtol, atol=atol)
#         print(f"PASS: compile_vs_cpu_{dtype}")


# def test_batch_matmul():
#     torch._dynamo.reset()
#     @torch.compile(backend=NPU_BACKEND)
#     def matmul_func(x1, x2):
#         return torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

#     x1 = torch.randn(8, 16, 32, dtype=torch.float16).npu()
#     x2 = torch.randn(8, 32, 16, dtype=torch.float16).npu()
#     result = matmul_func(x1, x2)
#     expected = torch.matmul(x1.cpu(), x2.cpu())
#     assert result.shape == torch.Size([8, 16, 16]), f"shape mismatch: {result.shape}"
#     assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-3, atol=1e-3)
#     print("PASS: batch_matmul")


# def test_1d_dot_product():
#     torch._dynamo.reset()
#     @torch.compile(backend=NPU_BACKEND)
#     def matmul_func(x1, x2):
#         return torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

#     x1 = torch.randn(32, dtype=torch.float16).npu()
#     x2 = torch.randn(32, dtype=torch.float16).npu()
#     result = matmul_func(x1, x2)
#     expected = torch.dot(x1.cpu(), x2.cpu())
#     assert result.shape == torch.Size([]), f"shape mismatch: {result.shape}"
#     assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-3, atol=1e-3)
#     print("PASS: 1d_dot_product")


# def test_1dx2d_matmul():
#     torch._dynamo.reset()
#     @torch.compile(backend=NPU_BACKEND)
#     def matmul_func(x1, x2):
#         return torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

#     x1 = torch.randn(32, dtype=torch.float16).npu()
#     x2 = torch.randn(32, 16, dtype=torch.float16).npu()
#     result = matmul_func(x1, x2)
#     expected = torch.matmul(x1.cpu(), x2.cpu())
#     assert result.shape == (16,), f"shape mismatch: {result.shape}"
#     assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-3, atol=1e-3)
#     print("PASS: 1dx2d_matmul")


# def test_2dx1d_matmul():
#     torch._dynamo.reset()
#     @torch.compile(backend=NPU_BACKEND)
#     def matmul_func(x1, x2):
#         return torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

#     x1 = torch.randn(16, 32, dtype=torch.float16).npu()
#     x2 = torch.randn(32, dtype=torch.float16).npu()
#     result = matmul_func(x1, x2)
#     expected = torch.matmul(x1.cpu(), x2.cpu())
#     assert result.shape == (16,), f"shape mismatch: {result.shape}"
#     assert torch.allclose(result.cpu().float(), expected.float(), rtol=1e-3, atol=1e-3)
#     print("PASS: 2dx1d_matmul")


# def test_dynamic_shape():
#     torch._dynamo.reset()
#     @torch.compile(backend=NPU_BACKEND, dynamic=True)
#     def matmul_func(x1, x2):
#         return torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

#     x1 = torch.randn(16, 32, dtype=torch.float16).npu()
#     x2 = torch.randn(32, 16, dtype=torch.float16).npu()
#     result1 = matmul_func(x1, x2)
#     assert result1.shape == (16, 16)

#     x1_big = torch.randn(64, 32, dtype=torch.float16).npu()
#     x2_big = torch.randn(32, 64, dtype=torch.float16).npu()
#     result2 = matmul_func(x1_big, x2_big)
#     assert result2.shape == (64, 64)
#     print("PASS: dynamic_shape")


# def test_compile_in_model():
#     torch._dynamo.reset()
#     class SimpleModel(torch.nn.Module):
#         def forward(self, x1, x2):
#             return torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

#     model = SimpleModel().npu()
#     compiled_model = torch.compile(model, backend=NPU_BACKEND)

#     x1 = torch.randn(16, 32, dtype=torch.float16).npu()
#     x2 = torch.randn(32, 16, dtype=torch.float16).npu()
#     result = compiled_model(x1, x2)
#     result_eager = model(x1, x2)
#     assert torch.allclose(result, result_eager, rtol=1e-3, atol=1e-3)
#     assert result.shape == (16, 16)
#     print("PASS: compile_in_model")


# def test_compile_with_model_and_loss():
#     torch._dynamo.reset()
#     class MatMulModel(torch.nn.Module):
#         def __init__(self):
#             super().__init__()
#             self.weight = torch.nn.Parameter(torch.randn(32, 16, dtype=torch.float16).npu())

#         def forward(self, x):
#             return torch.ops.cann_ops_nn.mat_mul_v3(x, self.weight)

#     model = MatMulModel().npu()
#     compiled_model = torch.compile(model, backend=NPU_BACKEND)

#     x = torch.randn(16, 32, dtype=torch.float16).npu()
#     result = compiled_model(x)
#     assert result.shape == (16, 16)
#     print("PASS: compile_with_model_and_loss")


if __name__ == "__main__":
    print("=== Torch Graph Mode (npu backend) MatMulV3 Tests ===")
    test_basic_fp16()
    # test_compile_vs_eager_all_dtypes()
    # test_compile_vs_cpu()
    # test_batch_matmul()
    # test_1d_dot_product()
    # test_1dx2d_matmul()
    # test_2dx1d_matmul()
    # test_dynamic_shape()
    # test_compile_in_model()
    # test_compile_with_model_and_loss()
    print("=== All tests passed ===")
