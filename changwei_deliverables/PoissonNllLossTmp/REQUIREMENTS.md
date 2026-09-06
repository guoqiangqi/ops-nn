# PoissonNllLoss 算子需求文档

## 1. 算子功能

PoissonNllLoss (Poisson Negative Log Likelihood Loss) 计算泊松分布的负对数似然损失，常用于计数数据的回归任务。

### 1.1 数学定义

给定预测值 `input` 和目标值 `target`，损失计算公式为：

**当 log_input=True 时：**
```
loss = exp(input) - target * input
```

**当 log_input=False 时：**
```
loss = input - target * log(input + eps)
```

**当 full=True 时，额外添加斯特林近似项：**
```
full_loss = target * log(target) - target + 0.5 * log(2 * π * target)  (当 target > 1)
full_loss = 0  (当 target <= 1)
loss = loss + full_loss
```

**reduction 模式：**
- `"none"`: 返回逐元素损失
- `"mean"`: 返回所有元素的平均损失
- `"sum"`: 返回所有元素的总损失

## 2. 输入输出

### 2.1 输入

| 参数名 | 类型 | 说明 |
|--------|------|------|
| input | Tensor | 预测值 |
| target | Tensor | 目标值，shape 必须与 input 完全相同（非广播，见 §2.3 说明） |
| log_input | bool | 是否对input取对数，默认True |
| full | bool | 是否计算完整损失（含斯特林近似），默认False |
| eps | float | 防止log(0)的小常数，默认1e-8 |
| reduction | str | 归约模式："none"/"mean"/"sum"，默认"mean" |

### 2.2 输出

| 参数名 | 类型 | 说明 |
|--------|------|------|
| output | Tensor | 损失值 |

### 2.3 Shape约束

- **input 和 target 必须 shape 完全相同（非广播算子）**。
  - 说明：A2 TBE 的 compute 层虽调用了 `tbe.broadcast`，但其入口 `poisson_nll_loss`（canndev
    `.../tbe/impl/poisson_nll_loss.py` L134-135）有硬校验 `if not operator.eq(shape_input, shape_target): raise "All input shape must be equal."`——**A2 实际不支持广播**，compute 层的 broadcast 因入口已强制等 shape 而成为恒等死代码。
  - A5（arch35）保持与 A2 相同契约：要求 input/target 同 shape，并在 infershape 显式校验、shape 不等时返回 GRAPH_FAILED（对齐 A2 的 raise 行为）。
- reduction="none"时，output shape 与 input（==target）相同。
- reduction="mean"或"sum"时，output shape 为标量(1,)。

## 3. 数据类型支持

基于A2（Ascend910B）现有TBE实现：

| dtype | input | target | output | 说明 |
|-------|-------|--------|--------|------|
| float16 | ✓ | ✓ | ✓ | 内部提升到float32计算 |
| float32 | ✓ | ✓ | ✓ | 原生支持 |

**arch35移植对齐A2：支持float16、float32**

## 4. 约束条件

1. **输入合法性**：
   - input和target的shape必须完全相同（非广播，对齐 A2 入口 shape-equal 校验）
   - input和target的dtype必须相同
   - eps不能为0
   - reduction必须是"none"/"mean"/"sum"之一

2. **数值稳定性**：
   - log_input=False时，使用eps防止log(0)
   - full=True时，target<=1的位置斯特林项为0

3. **计算精度**：
   - float16输入会先cast到float32计算，结果再cast回float16
   - 中间计算使用float32保证精度

## 5. 参考实现

- PyTorch: `torch.nn.PoissonNLLLoss`
- 现有TBE实现：`/home/zl/canndev/ops/built-in/tbe/impl/poisson_nll_loss.py`

## 6. 移植目标

- **源架构**：A2 (Ascend910B, DAV_2201) TBE 实现（Python/TVM，非 AscendC）
- **目标架构**：A5 (Ascend950, DAV_3510, arch35) AscendC 实现（首个 AscendC 版本）
- **能力范围（dtype/shape/attr）**：与 A2 完全对齐 —— float16/float32；input_x 与 target 同 shape 同 dtype；attr log_input/full/eps/reduction

### 6.1 接口支持范围

| 接口 | A2 (canndev) | A5 (本实现) | 说明 |
|------|-------------|-------------|------|
| geir / 图模式 | ✅ 有 `REG_OP(PoissonNllLoss)` IR (nn_norm_ops.h) | ✅ 对齐 A2 IR | 输入 `input_x, target`，输出 `loss` |
| aclnn / 单算子 | ❌ 无 | ✅ **新增** | 由 cmake 从 def.cpp 自动生成 `aclnnPoissonNllLoss`（`ACLNNTYPE aclnn`），非手写 op_api |

- **IR 命名对齐 A2**：输入 `input_x` / `target`，输出 `loss`（与 canndev `nn_norm_ops.h` 的 `REG_OP(PoissonNllLoss)` 完全一致）
- **aclnn 为 A5 新增能力**：A2 侧无 aclnn 接口；A5 跟随 ops-nn/loss 半数算子的惯例，开启自动生成 aclnn 单算子接口
