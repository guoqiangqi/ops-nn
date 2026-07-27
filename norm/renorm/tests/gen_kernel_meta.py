"""Run case 1 to generate kernel_meta for analysis."""
import torch
import torch_npu
import os

os.environ["TASK_QUEUE_ENABLE"] = "0"  # Disable task queue for kernel_meta generation

# Case 1: shape=(1,21,19,9,9,255), p=41, dim=5, maxNorm=67
shape = (1, 21, 19, 9, 9, 255)
x = torch.randn(shape, dtype=torch.float32, device="npu")

# Warmup
for _ in range(3):
    _ = torch.renorm(x, 41, 5, 67.0)
torch.npu.synchronize()

# Run once more
result = torch.renorm(x, 41, 5, 67.0)
torch.npu.synchronize()
print("Done. kernel_meta should be generated.")
