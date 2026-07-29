import torch
import torch_npu
import os
import signal
import time

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "1"
torch.npu.set_device(0)

# Timeout handler
def handler(signum, frame):
    print("TIMEOUT - kernel may be hanging!")
    os._exit(1)

signal.signal(signal.SIGALRM, handler)

# Test cases for Template C (atomic mode)
cases = [
    {"name": "Test 1", "shape": (10000, 2, 5),     "dim": 1, "p": 2,  "maxNorm": 1.0},
    {"name": "Test 2", "shape": (131073, 9, 7),    "dim": 1, "p": 27, "maxNorm": 27},
    {"name": "Test 3", "shape": (131073, 1, 9, 7), "dim": 2, "p": 20, "maxNorm": 63},
]

for case in cases:
    name = case["name"]
    shape = case["shape"]
    dim = case["dim"]
    p = case["p"]
    maxNorm = case["maxNorm"]
    print(f"\n{name}: shape={shape}, dim={dim}, p={p}, maxNorm={maxNorm}")

    # Compute tiling params for analysis
    sliceCount = shape[dim]
    blockSize = 1
    for i in range(dim + 1, len(shape)):
        blockSize *= shape[i]
    numBlocks = 1
    for i in range(dim):
        numBlocks *= shape[i]
    A = sliceCount * blockSize
    R = numBlocks
    print(f"  Tiling: sliceCount={sliceCount}, blockSize={blockSize}, numBlocks={numBlocks}, A={A}, R={R}")

    signal.alarm(120)
    try:
        t0 = time.time()
        x = torch.randn(*shape, dtype=torch.float32, device="npu")
        y = torch.renorm(x, p, dim, maxNorm)
        torch.npu.synchronize()
        elapsed = time.time() - t0

        y_cpu = y.cpu()
        x_cpu = x.cpu()
        y_ref = torch.renorm(x_cpu, p, dim, maxNorm)
        max_diff = (y_cpu - y_ref).abs().max().item()
        mean_diff = (y_cpu - y_ref).abs().mean().item()

        # Diagnostic: check output stats
        y_nonzero = (y_cpu.abs() > 1e-10).sum().item()
        y_total = y_cpu.numel()
        y_max = y_cpu.abs().max().item()
        y_min = y_cpu.abs().min().item()
        y_nan = torch.isnan(y_cpu).sum().item()
        y_inf = torch.isinf(y_cpu).sum().item()
        ref_max = y_ref.abs().max().item()

        status = "PASS" if max_diff < 1e-3 else "FAIL"
        print(f"  {status}: max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}, time={elapsed:.3f}s")
        print(f"  Output: nonzero={y_nonzero}/{y_total}, abs_max={y_max:.4f}, abs_min={y_min:.4f}, "
              f"nan={y_nan}, inf={y_inf}, ref_abs_max={ref_max:.4f}")

        # Show first few elements
        print(f"  y[0,:3] = {y_cpu.flatten()[:3].tolist()}")
        print(f"  ref[0,:3] = {y_ref.flatten()[:3].tolist()}")
    except Exception as e:
        import traceback
        print(f"  ERROR: {e}")
        traceback.print_exc()
    signal.alarm(0)

print("\nDone.")
