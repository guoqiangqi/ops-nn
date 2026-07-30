"""Performance test: Template F (BM-VG) vs A2 for blockSize > 1 shapes.

Tests shapes that were previously routed to Template A (SM-CT) and now route to Template F (BM-VG).
Target shape: (100, 2000, 4), dim=1 — was slow on Template A, A2 uses cce:2202000.
"""
import torch
import torch_npu
import os
import time

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "1"
os.environ["ASCEND_RT_DETERMINISTIC"] = "1"
torch.npu.set_device(0)
torch.manual_seed(42)
torch.use_deterministic_algorithms(True)

dev_name = torch.npu.get_device_name(0)
print(f"Device: {dev_name}, torch_npu: {torch_npu.__version__}")

# Shapes that route to Template F (blockSize > 1, normal case)
test_cases = [
    # Target shape — was slow on Template A
    {"name": "Target (100,2000,4)",  "shape": (100, 2000, 4),  "dim": 1, "p": 2, "maxNorm": 1.0},
    # Other blockSize > 1 shapes
    {"name": "B4 (200,1000,4)",      "shape": (200, 1000, 4),  "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "B4 (50,500,4)",        "shape": (50, 500, 4),     "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "B8 (100,2000,8)",      "shape": (100, 2000, 8),  "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "B8 (200,500,8)",       "shape": (200, 500, 8),   "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "B16 (100,2000,16)",    "shape": (100, 2000, 16), "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "B7 (131073,9,7)",      "shape": (131073, 9, 7),  "dim": 1, "p": 2, "maxNorm": 27},
    # Edge cases: small sliceCount
    {"name": "Small (100,50,8)",     "shape": (100, 50, 8),    "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "Small (10,100,4)",     "shape": (10, 100, 4),    "dim": 1, "p": 2, "maxNorm": 1.0},
    # p=1 and p=inf variants
    {"name": "P1 (100,2000,4)",      "shape": (100, 2000, 4),  "dim": 1, "p": 1, "maxNorm": 1.0},
    {"name": "Pinf (100,2000,4)",    "shape": (100, 2000, 4),  "dim": 1, "p": float('inf'), "maxNorm": 1.0},
]

print(f"\n{'='*70}")
print(f"  Template F (BM-VG) Performance & Accuracy Test")
print(f"{'='*70}")

for case in test_cases:
    name = case["name"]
    shape = case["shape"]
    dim = case["dim"]
    p = case["p"]
    maxNorm = case["maxNorm"]
    print(f"\n{name}: shape={shape}, dim={dim}, p={p}, maxNorm={maxNorm}")

    x = torch.randn(*shape, dtype=torch.float32, device="npu")

    # Accuracy check against CPU reference
    y_npu = torch.renorm(x, p, dim, maxNorm)
    x_cpu = x.cpu()
    y_ref = torch.renorm(x_cpu, p, dim, maxNorm).npu()
    max_diff = (y_npu - y_ref).abs().max().item()
    rel_diff = max_diff / (y_ref.abs().max().item() + 1e-12)
    acc_ok = "OK" if max_diff < 1e-4 else "FAIL"
    print(f"  accuracy: max_diff={max_diff:.6e}, rel_diff={rel_diff:.6e} [{acc_ok}]")

    # Warmup
    for _ in range(5):
        y = torch.renorm(x, p, dim, maxNorm)
        torch.npu.synchronize()

    # Timing
    REPEAT = 20
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(REPEAT):
        y = torch.renorm(x, p, dim, maxNorm)
    torch.npu.synchronize()
    t1 = time.perf_counter()
    avg_us = (t1 - t0) / REPEAT * 1e6
    print(f"  perf: avg={avg_us:.2f}us = {avg_us/1000:.3f}ms")

print("\nDone.")
