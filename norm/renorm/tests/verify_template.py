import torch
import torch_npu
import os

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "1"
torch.npu.set_device(0)

shapes = [
    ((131073, 9, 7), 1, 27, 27),
    ((131073, 1, 9, 7), 2, 20, 63),
    ((10000, 2, 5), 1, 2, 1.0),
    ((50000, 3, 7), 1, 2, 1.0),
]

for shape, dim, p, maxNorm in shapes:
    x = torch.randn(*shape, dtype=torch.float32, device="npu")
    y = torch.renorm(x, p, dim, maxNorm)
    torch.npu.synchronize()
    print(f"shape={shape}, dim={dim}, p={p}, maxNorm={maxNorm}: OK")
