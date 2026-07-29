import torch
import torch_npu
import time
import os
import sys

# Force NPU device 1 (device 3 was unavailable)
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "1"
torch.npu.set_device(0)

# Test cases
cases = [
    {"shape": (131073, 9, 7),    "dim": 1, "p": 27, "maxNorm": 27},
    {"shape": (131073, 1, 9, 7), "dim": 2, "p": 20, "maxNorm": 63},
    # Additional cases to trigger Template C condition 1 (A < cores)
    {"shape": (10000, 2, 5),     "dim": 1, "p": 2,  "maxNorm": 1.0},
    {"shape": (50000, 3, 7),     "dim": 1, "p": 2,  "maxNorm": 1.0},
    # General cases for correctness
    {"shape": (1000, 9, 7),      "dim": 1, "p": 2,  "maxNorm": 1.0},
    {"shape": (1000, 1, 9, 7),   "dim": 2, "p": 2,  "maxNorm": 1.0},
]

WARMUP = 5
ITERS = 20

print("=" * 80)
print("Template C (SM-CR) Test: Precision + Performance")
print("=" * 80)

for i, case in enumerate(cases):
    shape, dim, p, maxNorm = case["shape"], case["dim"], case["p"], case["maxNorm"]

    # Generate input
    x = torch.randn(*shape, dtype=torch.float32, device="npu")

    # --- Precision test ---
    y_npu = torch.renorm(x, p, dim, maxNorm)

    # CPU reference
    x_cpu = x.cpu()
    y_ref = torch.renorm(x_cpu, p, dim, maxNorm)

    # Compare
    y_npu_cpu = y_npu.cpu()
    max_diff = (y_npu_cpu - y_ref).abs().max().item()
    mean_diff = (y_npu_cpu - y_ref).abs().mean().item()

    # Check relative error
    eps = 1e-6
    rel_diff = ((y_npu_cpu - y_ref).abs() / (y_ref.abs() + eps)).max().item()

    status = "PASS" if max_diff < 1e-3 else "FAIL"
    print(f"\n[Case {i+1}] shape={shape}, dim={dim}, p={p}, maxNorm={maxNorm}")
    print(f"  Precision: {status} | max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}, rel_diff={rel_diff:.2e}")

    if status == "FAIL":
        print(f"  WARNING: Precision check failed!")
        # Print some sample values
        print(f"  NPU sample: {y_npu_cpu.flatten()[:5]}")
        print(f"  Ref sample: {y_ref.flatten()[:5]}")

    # --- Performance test ---
    for _ in range(WARMUP):
        y = torch.renorm(x, p, dim, maxNorm)
        torch.npu.synchronize()

    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        y = torch.renorm(x, p, dim, maxNorm)
        torch.npu.synchronize()
    t1 = time.perf_counter()

    avg_ms = (t1 - t0) / ITERS * 1000
    total_elements = 1
    for s in shape:
        total_elements *= s
    throughput = total_elements / avg_ms / 1e6  # M elements/s

    print(f"  Performance: avg={avg_ms:.3f} ms, throughput={throughput:.1f} M elem/s")

print("\n" + "=" * 80)
print("Test complete.")
print("=" * 80)
