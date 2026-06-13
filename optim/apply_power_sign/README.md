# ApplyPowerSign

## 功能说明

ApplyPowerSign 是 PowerSign 优化器的核心参数更新算子，用于神经网络训练阶段的权重迭代更新。该算子将 Adam 优化器的更新机制显式解耦为"方向"和"幅度"两个维度，实现不依赖二阶矩的自适应学习率方案。

### 计算公式

**第一步：更新一阶矩（梯度 EMA）**

```
m_new = beta * m + (1 - beta) * grad
```

**第二步：参数更新**

```
sign_gm = sign(m_new) * sign(grad)
var_out = var - lr * exp(logbase * sign_decay * sign_gm) * grad
```

其中：
- `sign(x)` 为符号函数：x > 0 返回 1，x < 0 返回 -1，x = 0 返回 0
- `exp()` 为自然指数函数

## 产品支持情况

| 芯片平台 | float16 | bfloat16 | float32 |
|:---------|:-------:|:--------:|:-------:|
| Ascend 950PR/950DT | ✅ | ✅ | ✅ |

## 参数说明

### 输入

| 参数名 | 类型 | Shape | DataType | 说明 |
|:-------|:-----|:------|:---------|:-----|
| var | Tensor | 任意（ND） | float16, bfloat16, float32 | 模型参数，in-place 更新 |
| m | Tensor | 与 var 相同 | float16, bfloat16, float32 | 一阶矩估计，in-place 更新 |
| grad | Tensor | 与 var 相同 | float16, bfloat16, float32 | 梯度张量 |
| lr | Tensor | 标量（rank=0） | float32 | 学习率 |
| logbase | Tensor | 标量（rank=0） | float32 | 对数基底 |
| sign_decay | Tensor | 标量（rank=0） | float32 | 符号衰减因子 |
| beta | Tensor | 标量（rank=0） | float32 | 一阶矩衰减率 |

### 输出

| 参数名 | 类型 | Shape | DataType | 说明 |
|:-------|:-----|:------|:---------|:-----|
| var_out | Tensor | 与输入 var 相同 | float16, bfloat16, float32 | 更新后的模型参数 |
| m_out | Tensor | 与输入 m 相同 | float16, bfloat16, float32 | 更新后的一阶矩估计 |

### 属性

| 属性名 | 类型 | 默认值 | 说明 |
|:-------|:-----|:-------|:-----|
| use_locking | Bool | false | 是否加锁（NPU 场景通常为 false） |

## 约束说明

- var、m、grad 三个张量 shape 必须一致
- lr、logbase、sign_decay、beta 必须为标量（rank=0）
- 所有输入输出的 DataType 必须一致
- FP16/BF16 输入内部提升至 FP32 计算后 cast 回原类型

## 调用说明

- 图模式（GEIR）调用示例：[examples/test_geir_apply_power_sign.cpp](examples/test_geir_apply_power_sign.cpp)

## 第三方框架兼容性

兼容 TensorFlow 算子 ApplyPowerSign / ResourceApplyPowerSign。

## 性能摘要

| 配置 | Kernel 执行时间 | 瓶颈类型 |
|------|----------------|---------|
| shape=[4096], fp32 | 55.09 us | SCALAR Bound (49.4%) |
