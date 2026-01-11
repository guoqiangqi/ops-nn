# RNN-T Loss 算子文档

## 项目概述

本项目为 CANN 训练营二期算子开发任务，实现与 `torchaudio.functional.rnnt_loss` 功能对齐的 RNN-T Loss 算子，包含前向和反向计算，支持 float32 数据类型。

## 核心优化

基于 [optimized_transducer](https://arxiv.org/abs/1909.12415) 论文，两项关键优化：

1. **张量压缩**：将 4D 广播张量压缩为 2D，降低内存占用
2. **梯度融合**：合并 softmax 与梯度计算，原地覆盖中间变量，梯度公式简化为：

$$\frac{\partial L}{\partial h_{t,u}^k} = \frac{P(k|t,u) \cdot \alpha(t,u)}{P(\mathbf{y}|\mathbf{x})} \cdot [ \beta(t,u) - \beta(\text{next}) ]$$

## 接口说明

```python
rnnt_loss(
    logits,            # (Σ(t,u), V) joiner 输出
    targets,           # (B, U-1) 目标序列
    logit_lengths,     # (B,) encoder 有效长度
    target_lengths,    # (B,) target 真实长度
    blank=-1,          # blank 标签 ID，-1 表示最后一个 class
    clamp=-1.0,        # 梯度截断值，-1 表示不启用
    reduction="mean",  # 聚合方式：none/mean/sum
    fused_log_softmax=True  # 是否内部执行 log_softmax
)
```

## 架构设计

| 层级     | 职责                                     |
| ------ | -------------------------------------- |
| Python | autograd 封装、reduction 处理               |
| aclnn  | 两段式 C++ 接口，pybind 绑定                   |
| Host   | 核间负载均衡（largest-first + min-load-first） |
| Kernel | 对角线遍历计算 α/β，内存复用输出 loss/grad           |

## 精度要求

| 数据类型    | 误差阈值 |
| ------- | ---- |
| float32 | 1e-4 |

## 参考链接

- 接口文档：[torchaudio.functional.rnnt_loss](https://docs.pytorch.org/audio/master/generated/torchaudio.functional.rnnt_loss.html)
- 优化论文：[arXiv:1909.12415](https://arxiv.org/abs/1909.12415)
- 性能测试：[ascendoptest](https://gitee.com/sutonghua/ascendoptest)