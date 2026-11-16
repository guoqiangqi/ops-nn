# GroupedMatmulSituGluGrad

基于 CANNBot-DSL 的 `GroupedMatmul(down dX) + SiTU-GLU backward` 融合算子，
面向 Ascend 950PR/950DT 训练反向。

## 功能说明

MoE FFN 反向中，down 投影的 `dX` 是 SiTU-GLU 反向的输入。本算子把两步融成一个
CV kernel：Cube 计算 `dy = dout @ Wdown^T`，FP32 累加器不落 GM，Vector 直接套用
SiTU-GLU 反向公式，输出 gate/up 两路梯度：

```text
dy      = dout @ Wdown^T
gate, up = gate_up[:, 0, :], gate_up[:, 1, :]   # gate_up 由前向保存，形状 (M,2,N)
dy      = dy * mul_weight              # 可选
tanh_g  = tanh(gate / beta)
sigmoid_g = sigmoid(gate)
situ_a  = beta * tanh_g * sigmoid_g
up'     = linear_beta * tanh(up / linear_beta)   (linear_beta > 0)
        = up                                     (linear_beta <= 0)
grad_gate = dy * up' * sigmoid_g * ((1 - tanh_g^2) + beta*tanh_g*(1 - sigmoid_g))
grad_up   = dy * situ_a * (1 - tanh(up/linear_beta)^2)   (linear_beta > 0)
          = dy * situ_a                                   (linear_beta <= 0)
```

输出为 `(M,2,N)`：中间轴 0/1 对应 `gate_up` 的两个分支。`grad_gate_up.view(M, 2*N)`
是行内 `[gate | up]` 拼接，与 `b[e].view(2*N, K)` 的 gate/up 权重顺序一致，
可直接喂给一次 gate/up 投影 GMM，同时得到两路的 `dx` 和 `dw`，不需要
slice/concat/transpose。
同时输出 `mul_weight` 的梯度 `(M,)` FP32：

```text
grad_mul[i] = sum_j (situ_a[i,j] * up'[i,j] * dy_raw[i,j])
```

其中 `dy_raw = dout @ Wdown^T`（未乘 mul 的 down dx），`situ_a * up'` 是前向
乘 mul 之前的 y。`dWdown = dout^T @ y` 与激活无依赖，保持独立 GMM，不在本算子内融合。

## 快速开始

```python
import torch
import torch_npu

from grouped_matmul_situ_glu_grad import grouped_matmul_situ_glu_grad

M, N, Kd, E = 512, 256, 1024, 4
dout = torch.randn(M, Kd, dtype=torch.bfloat16, device="npu")
# B 布局 (E,N,Kd)：前向 down weight (E,Kd,N) 的转置
wdown = torch.randn(E, N, Kd, dtype=torch.bfloat16, device="npu")
gate_up = (torch.randn(M, 2, N, dtype=torch.bfloat16, device="npu") * 2).clamp(-6, 6)
group_list = torch.tensor([128, 128, 128, 128], dtype=torch.int64, device="npu")
mul_weight = torch.rand(M, dtype=torch.float32, device="npu")

dh = grouped_matmul_situ_glu_grad(
    dout,
    wdown,
    gate_up,
    group_list,
    mul_weight=mul_weight,
    beta=1.3,
    linear_beta=0.7,
    group_list_type=1,
    inplace=True,   # grad_gate_up 原地写回 gate_up，省一份 (M,2,N)
)
print(dh.shape, dh.dtype)  # (512, 2, 256) bfloat16
print(dh.view(512, 512).shape)  # (512, 512)，行内 [gate | up]
```

## 参数

| 参数 | shape | dtype | 说明 |
| :--- | :--- | :--- | :--- |
| `grad_out` | `(M,Kd)` | bfloat16 | down 投影输出的梯度 |
| `down_weight` | `(E,N,Kd)` | bfloat16 | B 布局；前向 `(E,Kd,N)` 的转置 |
| `gate_up` | `(M,2,N)` | bfloat16 | 训练前向保存值；中间轴 0 SiTU 分支，1 线性分支 |
| `group_list` | `(E,)` | int64 | cumsum 或 count |
| `mul_weight` | `(M,)` 或 None | float32 | 逐行权重 |
| `beta` | - | float | 正有限数 |
| `linear_beta` | - | float | `<=0` 表示 up 透传 |
| `group_list_type` | - | int | 0 count，1 cumsum |
| `inplace` | - | bool | `True` 时梯度原地写回 `gate_up`，调用后 `gate_up` 不可再用 |
| `grad_gate_up` | `(M,2,N)` | bfloat16 | 输出；中间轴 0/1 同 `gate_up`，`view(M,2*N)` 后为行内 `[gate | up]` |
| `grad_mul` | `(M,)` | float32 | `mul_weight` 的梯度；内部 `torch.zeros` |

## 约束

- 仅支持 bfloat16 的 `grad_out`、`down_weight`、`gate_up` 和输出。
- `beta > 0` 且有限；`linear_beta` 有限。
- `gate_up` 必须来自训练前向，index 0 为 SiTU 分支、index 1 为线性分支。
- `gate_up` 输入与 `grad_gate_up` 输出均为 `(M,2,N)`（行内 `[gate|up]`），
  `view(M, 2*N)` 后可直接供一次 gate/up 投影 GMM 使用。
- `grad_mul` 跨 N tile 原子累加，wrapper 内部用 `torch.zeros`；`grad_gate_up` 全量覆盖用 `torch.empty`（`inplace=True` 时复用 `gate_up`）。
- `down_weight` 使用 B 布局；若只有前向 `(E,Kd,N)`，先
  `down_weight.transpose(1, 2).contiguous()`。

## 显存优化

真实 K3 route shape `M=131096, N=3072` 下，`gate_up` 和 `grad_gate_up` 各 **1.61GB**：

- 默认（`inplace=False`）：backward 时两份同时存在，峰值 **3.22GB**。
- `inplace=True`：kernel 先读一个 `(m,n)` gate/up tile，再把同 tile 的梯度写回，
  省掉单独的 `(M,2,N)` 输出，backward 峰值 **1.61GB**；实测 `grad_gate_up`
  与默认路径逐元素一致。调用方需保证 backward 后不再使用 `gate_up`。

## 测试

```bash
python3 -m pytest test/matmul/grouped_matmul_situ_glu_grad/test_grouped_matmul_situ_glu_grad.py -v
```
