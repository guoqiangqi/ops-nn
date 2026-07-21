# SmoothL1Loss

## 功能简介

SmoothL1Loss 计算预测值与标签值之间的平滑 L1 损失（element-wise，无 reduction）。该算子结合 L1 和 L2 损失的优势：小误差使用二次项（平滑过渡），大误差使用线性项（防止梯度爆炸），广泛应用于目标检测模型的边界框回归。

## 计算公式

$$
\text{loss}(z) = \begin{cases}
\frac{0.5 \times z^2}{\sigma} & \text{if } |z| < \sigma \\
|z| - 0.5 \times \sigma & \text{otherwise}
\end{cases}
$$

其中 $z = \text{predict} - \text{label}$，$\sigma$ 为分段阈值（默认 1.0）。

## 接口定义

| 参数 | 类型 | 说明 |
|:-----|:-----|:-----|
| predict | Tensor | 预测值，FP16/BF16/FP32 |
| label | Tensor | 真实值，与 predict 同形状同 dtype |
| sigma | Float | 分段阈值，>=0，默认 1.0 |
| loss | Tensor | 输出，与 predict 同形状同 dtype |

## 支持的数据类型

| 数据类型 | 支持状态 |
|:---------|:---------|
| float16 | ✅ |
| bfloat16 | ✅ |
| float32 | ✅ |

## 支持的芯片

| 芯片 | 支持状态 |
|:-----|:---------|
| Ascend 950 | ✅ |

## 框架兼容性

兼容 PyTorch `torch.nn.functional.smooth_l1_loss(input, target, reduction="none", beta=sigma)`。

## 文件结构

```
smooth_l1_loss/
├── op_host/
│   ├── smooth_l1_loss_def.cpp          # 算子定义
│   ├── smooth_l1_loss_infershape.cpp   # Shape 推导
│   └── arch35/
│       ├── smooth_l1_loss_tiling_arch35.cpp  # Tiling
│       └── smooth_l1_loss_tiling_arch35.h
├── op_kernel/
│   ├── smooth_l1_loss.cpp              # Kernel
│   ├── CMakeLists.txt
│   └── arch35/
│       ├── smooth_l1_loss_dag.h        # DAG
│       ├── smooth_l1_loss_tilingdata.h
│       └── smooth_l1_loss_tiling_key.h
├── op_graph/
│   └── smooth_l1_loss_proto.h          # GEIR 原型
├── op_host/config/ascend950/
│   └── smooth_l1_loss_binary.json      # 二进制配置
├── tests/
│   └── assets/
│       └── golden.py                   # PyTorch golden
└── docs/
    ├── REQUIREMENTS.md
    ├── DESIGN.md
    ├── TEST.md
    ├── spec.yaml
    └── LOG.md
```
