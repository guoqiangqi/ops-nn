"""Performance and accuracy test for Template D (SM-ST) and Template F (BM-VG).

Template routing logic (arch35):
  - HighPrecision (B): blockSize==1 && numBlocks >= sliceCount
  - Atomic (C): A < cores && R > A*512, or A%cores!=0 && R > A*512
  - Group (F/D/E): R >= cores*64 (1536 for 24 cores)
    - blockSize > 1 → Template F (BM-VG)
    - blockSize == 1 && numBlocks <= 256 → Template D (SM-ST) [dead code: R>=1536 contradicts <=256]
    - blockSize == 1 && numBlocks > 256 → Template E (BM-VD)
  - Normal (A/D/E):
    - blockSize > 1 → Template A (SM-CT)
    - blockSize == 1 && numBlocks <= 256 → Template D (SM-ST)
    - blockSize == 1 && numBlocks > 256 → Template E (BM-VD)
"""
import torch
import torch_npu
import os
import time

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "1"
torch.npu.set_device(0)
torch.manual_seed(42)

dev_name = torch.npu.get_device_name(0)
print(f"Device: {dev_name}, torch_npu: {torch_npu.__version__}")

# ============================================================
# Template D (SM-ST) test cases
# Trigger: blockSize==1, numBlocks <= 256, numBlocks < sliceCount
# 2D shape (A, B), dim=1 → sliceCount=B, numBlocks=A, blockSize=1
# ============================================================
template_d_cases = [
    {"name": "D-1 (100,200)",   "shape": (100, 200),   "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "D-2 (200,1000)",  "shape": (200, 1000),  "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "D-3 (50,500)",    "shape": (50, 500),    "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "D-4 (256,2000)",  "shape": (256, 2000),  "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "D-5 (10,100)",    "shape": (10, 100),    "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "D-6 (128,512)",   "shape": (128, 512),   "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "D-7 (200,500)",   "shape": (200, 500),   "dim": 1, "p": 1, "maxNorm": 1.0},
    {"name": "D-8 (100,300)",   "shape": (100, 300),   "dim": 1, "p": 2, "maxNorm": 0.5},
]

# ============================================================
# Template F (BM-VG) test cases
# Trigger: blockSize > 1, numBlocks >= cores*64 (1536 for 24 cores)
# 3D shape (A, B, C), dim=1 → sliceCount=B, blockSize=C, numBlocks=A
# Not atomic: A_output(B*C) >= cores or R(A) <= A_output*512
# ============================================================
template_f_cases = [
    {"name": "F-1 (2000,100,4)", "shape": (2000, 100, 4), "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "F-2 (3000,50,8)",  "shape": (3000, 50, 8),  "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "F-3 (1600,200,4)", "shape": (1600, 200, 4), "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "F-4 (2000,100,8)", "shape": (2000, 100, 8), "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "F-5 (5000,50,4)",  "shape": (5000, 50, 4),  "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "F-6 (2000,50,16)", "shape": (2000, 50, 16), "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "F-7 (3000,100,4)", "shape": (3000, 100, 4), "dim": 1, "p": 1, "maxNorm": 1.0},
    {"name": "F-8 (2000,100,4)", "shape": (2000, 100, 4), "dim": 1, "p": 2, "maxNorm": 0.5},
]

# ============================================================
# Reference cases (Template A/E for comparison)
# ============================================================
ref_cases = [
    # Template A: blockSize > 1, normal
    {"name": "Ref-A (100,50,8)",   "shape": (100, 50, 8),   "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "Ref-A (1000,10,8)",  "shape": (1000, 10, 8),  "dim": 1, "p": 2, "maxNorm": 1.0},
    # Template E: blockSize==1, numBlocks > 256
    {"name": "Ref-E (1000,2000)",  "shape": (1000, 2000),   "dim": 1, "p": 2, "maxNorm": 1.0},
    {"name": "Ref-E (3000,2000)",  "shape": (3000, 2000),   "dim": 1, "p": 2, "maxNorm": 1.0},
    # Template C: atomic case
    {"name": "Ref-C (131073,9,7)", "shape": (131073, 9, 7), "dim": 1, "p": 2, "maxNorm": 27},
]

def run_cases(cases, label):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    for case in cases:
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

run_cases(template_d_cases, "Template D (SM-ST) - blockSize=1, numBlocks<=256")
run_cases(template_f_cases, "Template F (BM-VG) - blockSize>1, numBlocks>=1536")
run_cases(ref_cases, "Reference (Template A/E/C)")

print("\nDone.")
