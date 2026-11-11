# MatmulSituGlu

基于 CANNBot-DSL 的 `Matmul + SiTU-GLU` 融合算子，用于 MoE FFN 共享专家前向，
面向 Ascend 950PR/950DT。

## 功能说明

共享专家两路 up 投影共享同一激活 `x`，权重按 `(2,N,K)` 合并（前 N 行 gate、后 N 行 up）：

```text
gate = x @ weight[0]^T
up   = x @ weight[1]^T
situ_a = beta * tanh(gate / beta) * sigmoid(gate)
up'    = linear_beta * tanh(up / linear_beta)   (linear_beta > 0)
       = up                                     (linear_beta <= 0)
y      = situ_a * up'
```

两个 matmul 共用一次 A 的 GM→L1→L0A 加载，并在 UB 内完成 SiTU-GLU，不落全局
`(M,2N)` 中间结果。共享专家不做反向；down projection 保持在融合外。

## 快速开始

```python
import torch
import torch_npu

from matmul_situ_glu import matmul_situ_glu

M, K, N = 512, 1024, 256
x = torch.randn(M, K, dtype=torch.bfloat16, device="npu")
weight = torch.randn(2, N, K, dtype=torch.bfloat16, device="npu")

y = matmul_situ_glu(x, weight, beta=1.3, linear_beta=0.7)
print(y.shape, y.dtype)  # (512, 256) bfloat16
```

## 参数

| 参数 | shape | dtype | 说明 |
| :--- | :--- | :--- | :--- |
| `x` | `(M,K)` | bfloat16 | 激活矩阵 |
| `weight` | `(2,N,K)` | bfloat16 | 前 1 片 gate，后 1 片 up |
| `beta` | - | float | 正有限数 |
| `linear_beta` | - | float | `<=0` 表示 up 透传 |
| `y` | `(M,N)` | bfloat16 | 输出 |

## 实现说明

当前实现复用 `grouped_matmul_situ_glu` 的单专家路径（`E=1`、无 mul、无反向），
保证共享/路由两条通路的数值一致。

实际共享专家 shape `m=8192, k=7168, n=33792` 的 profiling 表明：route 的 2N pair
tiling（`base_n=128`）在这个大 N/K 下 L2 reload 偏高，融合 kernel 约 34.9ms。
当前实现已改为 **vendor 两次 matmul + gate/up 双输入融合 SiTU（无 cat）**，
实测 **19.80ms**，比 vendor 小算子 21.55ms 快 **1.09x**；route GMM 继续使用 pair kernel。

## 测试

```bash
python3 -m pytest test/matmul/matmul_situ_glu/test_matmul_situ_glu.py -v
```
