import os
os.environ.setdefault("ASCEND_GLOBAL_LOG_LEVEL", "0")
os.environ.setdefault("ASCEND_SLOG_PRINT_TO_STDOUT", "1")

import torch
import torch_npu

torch.npu.set_device(0)
device = "npu"

print("=" * 50)
print("SoftShrinkGrad E2E Verification (backward)")
print("=" * 50)

def golden_grad(grad_output, x, lambd=0.5):
    mask = x.abs() > lambd
    return grad_output * mask.float()

test_cases = [
    {"shape": (8, 16), "dtype": torch.float32, "lambd": 0.5, "name": "FP32 (8,16)"},
    {"shape": (4, 4, 4), "dtype": torch.float32, "lambd": 0.5, "name": "FP32 3D (4,4,4)"},
    {"shape": (32, 32), "dtype": torch.float16, "lambd": 0.5, "name": "FP16 (32,32)"},
    {"shape": (16, 32), "dtype": torch.bfloat16, "lambd": 0.5, "name": "BF16 (16,32)"},
    {"shape": (16, 16), "dtype": torch.float32, "lambd": 1.0, "name": "FP32 lambd=1.0"},
]

passed = 0
failed = 0

for tc in test_cases:
    name = tc["name"]
    shape = tc["shape"]
    dtype = tc["dtype"]
    lambd = tc["lambd"]

    print(f"\nTest: {name} shape={shape} dtype={dtype} lambd={lambd}")

    x_cpu = torch.randn(shape, dtype=dtype)
    grad_cpu = torch.randn(shape, dtype=dtype)

    x_npu = x_cpu.clone().npu().requires_grad_(True)
    y_npu = torch.nn.functional.softshrink(x_npu, lambd=lambd)
    y_npu.backward(grad_cpu.clone().npu())
    torch.npu.synchronize()
    npu_grad = x_npu.grad.cpu()

    ref = golden_grad(grad_cpu.float(), x_cpu.float(), lambd)
    if dtype != torch.float32:
        ref = ref.to(dtype)

    spec_tol = {
        torch.float32:  {"rtol": 1.22e-04, "atol": 1.22e-03},
        torch.float16:  {"rtol": 9.77e-04, "atol": 9.77e-03},
        torch.bfloat16: {"rtol": 7.81e-03, "atol": 7.81e-02},
    }
    tol = spec_tol[dtype]
    diff = (npu_grad.float() - ref.float()).abs()
    max_diff = diff.max().item()
    ok = torch.allclose(npu_grad.float(), ref.float(), rtol=tol["rtol"], atol=tol["atol"])

    print(f"  max_diff={max_diff:.6e}  spec: rtol={tol['rtol']}, atol={tol['atol']}")
    if ok:
        passed += 1
        print(f"  PASS")
    else:
        failed += 1
        print(f"  FAIL")

print(f"\n{'=' * 50}")
print(f"Results: {passed} passed, {failed} failed")
print(f"{'=' * 50}")

if failed > 0:
    exit(1)
