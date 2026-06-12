import torch

torch.manual_seed(0)

# wb_2: src=(5,8), index=(3,8), output=(5,4), dim=1, float16
src = (torch.rand(5, 8) * 2 - 1).half()
index = torch.randint(0, 4, (3, 8), dtype=torch.long)

print("src:", src.shape, "\n", src)
print("\nindex:", index.shape, "\n", index)

# 方法1: torch.Tensor.scatter_reduce (PyTorch >= 2.0)
# self[i][index[i][j]] = reduce(self[i][index[i][j]], src[i][j])
# index.size(d) <= src.size(d) 允许！
# self.size(d) >= index.size(d) for d != dim

out = torch.zeros(5, 4, dtype=src.dtype)
out.scatter_reduce_(1, index, src[:3, :], reduce="amax", include_self=True)
print("\n=== scatter_reduce_(dim=1, reduce='amax', include_self=True) ===")
print("out shape:", out.shape)
print("out:\n", out)

# 方法2: 不含 self（include_self=False）
out2 = torch.zeros(5, 4, dtype=src.dtype)
out2.scatter_reduce_(1, index, src[:3, :], reduce="amax", include_self=False)
print("\n=== scatter_reduce_(include_self=False) ===")
print("out2:\n", out2)

# 方法3: src 和 index 完全相同 shape
out3 = torch.zeros(3, 4, dtype=src.dtype)
out3.scatter_reduce_(1, index, src[:3, :], reduce="amax", include_self=False)
print("\n=== src[:3]=(3,8), index=(3,8), self=(3,4) ===")
print("out3:\n", out3)

# 关键验证：src=(5,8), index=(3,8) 是否报错？
print("\n=== 关键：src=(5,8), index=(3,8), self=(5,4) ===")
print("约束: index.size(d) <= src.size(d) for all d: 3<=5, 8<=8 ✓")
print("约束: index.size(d) <= self.size(d) for d!=dim: index.size(0)=3 <= self.size(0)=5 ✓")
try:
    out4 = torch.zeros(5, 4, dtype=src.dtype)
    out4.scatter_reduce_(1, index, src, reduce="amax", include_self=False)
    print("SUCCESS! out4 shape:", out4.shape)
    print("out4:\n", out4)
except Exception as e:
    print(f"ERROR: {type(e).__name__}: {e}")

# 另一种调用：src 也是 (3,8)
print("\n=== src=(3,8), index=(3,8), self=(5,4) ===")
try:
    out5 = torch.zeros(5, 4, dtype=src.dtype)
    out5.scatter_reduce_(1, index, src[:3], reduce="amax", include_self=False)
    print("SUCCESS! out5 shape:", out5.shape)
    print("out5:\n", out5)
except Exception as e:
    print(f"ERROR: {type(e).__name__}: {e}")
