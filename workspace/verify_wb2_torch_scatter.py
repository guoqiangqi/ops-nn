import torch
import numpy as np
from torch_scatter import scatter_max

torch.manual_seed(0)
np.random.seed(0)

# wb_2 参数: src=(5,8), index=(3,8), output=(5,4), dim=1, float16
# input_data_ranges: src in (-1,1), index in (0,3)

src = (torch.rand(5, 8) * 2 - 1).half()
index = torch.randint(0, 4, (3, 8), dtype=torch.long)

print("src shape:", src.shape, "dtype:", src.dtype)
print("src:\n", src)
print("\nindex shape:", index.shape, "dtype:", index.dtype)
print("index:\n", index)

# torch-scatter scatter_max
# 注意：torch-scatter 要求 src 和 index 同 shape
# 如果 index=(3,8) 而 src=(5,8)，只取 src 前 3 行
out, argmax = scatter_max(src[:3], index, dim=1, dim_size=4)

print("\n=== scatter_max(src[:3], index, dim=1, dim_size=4) ===")
print("out shape:", out.shape)
print("out:\n", out)
print("\nargmax shape:", argmax.shape)
print("argmax:\n", argmax)

# 验证：如果用完整 src（shape 不匹配会报错吗？）
print("\n=== 尝试 src 和 index shape 不同 ===")
try:
    out2, argmax2 = scatter_max(src, index, dim=1, dim_size=4)
    print(f"scatter_max(src=(5,8), index=(3,8), dim=1, dim_size=4)")
    print(f"  output shape = {out2.shape}")
    print(f"  out2:\n{out2}")
    print(f"  argmax2:\n{argmax2}")
except Exception as e:
    print(f"scatter_max(src=(5,8), index=(3,8)) ERROR: {type(e).__name__}: {e}")
