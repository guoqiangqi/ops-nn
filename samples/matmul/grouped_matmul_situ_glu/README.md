# GroupedMatmulSituGlu

基于 CANNBot-DSL 的非量化 `GroupedMatmul + SiTU-GLU + mul` 训练融合算子，面向 Ascend 950PR/950DT。

## 功能说明

对每个专家分组执行 gate/up 两路矩阵乘，在 UB 内直接完成 SiTU-GLU 和逐行乘，
输出 `(M,N)` BF16，并固定保存 `(2,M,N)` 的 pre-activation gate/up 供反向使用：

```text
gate_i = X_i @ W_gate_i
up_i   = X_i @ W_up_i
situ_a_i = beta * tanh(gate_i / beta) * sigmoid(gate_i)
up'_i    = linear_beta * tanh(up_i / linear_beta)   (linear_beta > 0)
y_i      = situ_a_i * up'_i * mul_weight[token]
返回 (y, gate_up)
```

- M 轴分组：`group_list` 把 M 行划分给 E 个专家，支持 count(0) / cumsum(1)。
- `weight` 为 `(E,2,N,K)`：`weight[e, 0]` 是专家 e 的 SiTU 分支，`weight[e, 1]`
  是其线性分支；这样每个 rank 分到的专家权重是完整的。
- `mul_weight` 可选，dtype float32、shape `(M)`。
- 名字保持 `grouped_matmul_situ_glu`；默认返回 `(y, gate_up)`；`return_gate_up`
  属性只支持 `True`，没有 `_train` 名字。

## 实现方式

1. 一次 launch 跑完 E 个专家；核内按 `group_list` 读取专家边界。
2. 每个 tile 把 gate/up 权重装进同一块 L1，拼成 `2*base_n` 宽，一次 matmul 同时算两路。
3. L0C→UB 后在 FP32 域做 SiTU-GLU 和 mul，只写最终 `(M,N)` BF16。
4. 训练 tiling `160×128 / 11B per element`；gate/up 从 FP32 CV 经 vector
   staging 写 `gu_ub`，再搬 `(2,M,N)`。
5. L1/L0B 按 `2*base_n` 封顶；L0B pair 64KB。
6. 1:2 Mix 调度；AIV0/AIV1 各处理一半 M 行；`op_type="SituGlu"`。

## 快速开始

```python
import torch
import torch_npu

from grouped_matmul_situ_glu import grouped_matmul_situ_glu

M, K, N, E = 512, 1024, 256, 4
x = torch.randn(M, K, dtype=torch.bfloat16, device="npu")
weight = torch.randn(
    E, 2, N, K, dtype=torch.bfloat16, device="npu"
)  # [e0.gate, e0.up, e1.gate, e1.up, ...]
group_list = torch.tensor([128, 128, 128, 128], dtype=torch.int64, device="npu")
mul_weight = torch.rand(M, dtype=torch.float32, device="npu")

# 默认就是训练形态：返回 (y, gate_up)
y, gate_up = grouped_matmul_situ_glu(
    x, weight, group_list, mul_weight=mul_weight,
    beta=1.3, linear_beta=0.7, group_list_type=1,
)
print(gate_up.shape)  # (2, 512, 256)
```

## 参数

| 参数 | shape | dtype | 说明 |
| :--- | :--- | :--- | :--- |
| `x` | `(M,K)` | bfloat16 | 激活矩阵，NPU contiguous |
| `weight` | `(E,2,N,K)` | bfloat16 | `weight[e,0]` 为专家 e 的 SiTU 分支，`weight[e,1]` 为线性分支 |
| `group_list` | `(E,)` | int32/int64 | cumsum 或 count |
| `mul_weight` | `(M,)` 或 None | float32 | 逐行权重 |
| `beta` | - | float | 正有限数 |
| `linear_beta` | - | float | `<=0` 表示线性分支透传 |
| `group_list_type` | - | int | 0 count，1 cumsum |
| `y` | `(M,N)` | bfloat16 | 输出 |
| `gate_up` | `(2,M,N)` | bfloat16 | index 0 SiTU、index 1 线性 |

## 约束

- 仅支持 bfloat16 的 `x`、`weight` 和输出。
- 仅支持 M 轴分组。
- `group_list` 长度等于专家数 E，值非负且不超过 M。
- count 模式下 `sum(group_list) < M` 时，尾部行不写出。
- `beta > 0` 且有限；`linear_beta` 有限。

## 测试

```bash
python3 -m pytest test/matmul/grouped_matmul_situ_glu/test_grouped_matmul_situ_glu.py -v
```
