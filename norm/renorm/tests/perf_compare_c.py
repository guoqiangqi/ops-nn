"""Performance comparison: Template C (A5) vs A2 baseline.
Run on A5 machine. Uses deterministic mode for fair comparison.
"""
import torch
import torch_npu
import os
import time
import statistics

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "1"
torch.npu.set_device(0)
torch.manual_seed(42)

# Enable deterministic mode
torch.use_deterministic_algorithms(True, warn_only=True)

cases = [
    {"name": "Case 1", "shape": (131073, 9, 7),    "dim": 1, "p": 27, "maxNorm": 27},
    {"name": "Case 2", "shape": (131073, 1, 9, 7), "dim": 2, "p": 20, "maxNorm": 63},
    {"name": "Case 3", "shape": (10000, 2, 5),     "dim": 1, "p": 2,  "maxNorm": 1.0},
]

WARMUP = 3
REPEAT = 10

for case in cases:
    name = case["name"]
    shape = case["shape"]
    dim = case["dim"]
    p = case["p"]
    maxNorm = case["maxNorm"]
    print(f"\n{name}: shape={shape}, dim={dim}, p={p}, maxNorm={maxNorm}")

    x = torch.randn(*shape, dtype=torch.float32, device="npu")

    # Warmup
    for _ in range(WARMUP):
        y = torch.renorm(x, p, dim, maxNorm)
        torch.npu.synchronize()

    # Benchmark
    times = []
    for _ in range(REPEAT):
        torch.npu.synchronize()
        t0 = time.time()
        y = torch.renorm(x, p, dim, maxNorm)
        torch.npu.synchronize()
        t1 = time.time()
        times.append((t1 - t0) * 1000)  # ms

    median = statistics.median(times)
    mean = statistics.mean(times)
    min_t = min(times)
    max_t = max(times)

    # Verify accuracy
    y_cpu = y.cpu()
    x_cpu = x.cpu()
    y_ref = torch.renorm(x_cpu, p, dim, maxNorm)
    max_diff = (y_cpu - y_ref).abs().max().item()

    print(f"  median={median:.3f}ms, mean={mean:.3f}ms, min={min_t:.3f}ms, max={max_t:.3f}ms")
    print(f"  accuracy: max_diff={max_diff:.2e}")
    print(f"  all times: {[f'{t:.3f}' for t in times]}")

print("\nDone.")
