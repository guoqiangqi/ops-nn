"""A5 performance test - compare different p values for same shape."""
import torch
import torch_npu
import os
import time
import statistics

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "1"
torch.npu.set_device(0)
torch.manual_seed(42)

dev_name = torch.npu.get_device_name(0)
print(f"Device: {dev_name}, torch_npu: {torch_npu.__version__}")

# Test same shape with different p values to isolate computation cost
cases = [
    {"name": "Case1 p=1",  "shape": (131073, 9, 7), "dim": 1, "p": 1,  "maxNorm": 27},
    {"name": "Case1 p=2",  "shape": (131073, 9, 7), "dim": 1, "p": 2,  "maxNorm": 27},
    {"name": "Case1 p=27", "shape": (131073, 9, 7), "dim": 1, "p": 27, "maxNorm": 27},
    {"name": "Case1 p=20", "shape": (131073, 9, 7), "dim": 1, "p": 20, "maxNorm": 27},
    {"name": "Case2 p=20", "shape": (131073, 1, 9, 7), "dim": 2, "p": 20, "maxNorm": 63},
    {"name": "Case3 p=2",  "shape": (10000, 2, 5),  "dim": 1, "p": 2,  "maxNorm": 1.0},
]

for case in cases:
    name = case["name"]
    shape = case["shape"]
    dim = case["dim"]
    p = case["p"]
    maxNorm = case["maxNorm"]
    print(f"\n{name}: shape={shape}, dim={dim}, p={p}, maxNorm={maxNorm}")

    x = torch.randn(*shape, dtype=torch.float32, device="npu")

    # Warmup
    for _ in range(5):
        y = torch.renorm(x, p, dim, maxNorm)
        torch.npu.synchronize()

    # Batch timing
    REPEAT = 10
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(REPEAT):
        y = torch.renorm(x, p, dim, maxNorm)
    torch.npu.synchronize()
    t1 = time.perf_counter()
    avg_us = (t1 - t0) / REPEAT * 1e6
    print(f"  avg={avg_us:.2f}us = {avg_us/1000:.3f}ms")

print("\nDone.")
