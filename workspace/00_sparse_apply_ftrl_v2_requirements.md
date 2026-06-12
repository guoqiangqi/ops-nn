# SparseApplyFtrlV2 950需求设计文档

## 1. 概述

| 项 | 内容 |
|---|------|
| 算子名 | SparseApplyFtrlV2 |
| 所属类别 | 训练算子 / 优化器算子 |
| 功能 | 对指定索引的稀疏梯度执行 Ftrl-proximal V2 优化算法更新（含 l2_shrinkage 正则） |
| 框架兼容 | TensorFlow `SparseApplyFtrlV2` / `ResourceSparseApplyFtrlV2` |
| 当前 dtype | **仅 float32** |
| 目标 dtype | **float16 / bfloat16 / float32** |
| 当前实现 | `/workspace/code_repo/canndev/ops/built-in/tbe/impl/sparse_apply_ftrl_v2_d.py` |
| 动态实现 | `/workspace/code_repo/canndev/ops/built-in/tbe/impl/dynamic/sparse_apply_ftrl_v2.py` |
| ascend950 二进制 | `/workspace/code_repo/canndev/ops/built-in/kernel/binary_config/ascend950/SparseApplyFtrlV2/` |

---

## 2. 算子原型定义

### 2.1 REG_OP 定义

```cpp
REG_OP(SparseApplyFtrlV2)
    .INPUT(var,            TensorType::RealNumberType())    // 待更新变量
    .INPUT(accum,          TensorType::RealNumberType())    // 梯度平方累计 (Ftrl 的 n)
    .INPUT(linear,         TensorType::RealNumberType())    // 线性项累计 (Ftrl 的 z)
    .INPUT(grad,           TensorType::RealNumberType())    // 稀疏梯度
    .INPUT(indices,        TensorType::IndexNumberType())   // 稀疏索引 (int32/int64)
    .INPUT(lr,             TensorType::RealNumberType())    // 学习率，标量
    .INPUT(l1,             TensorType::RealNumberType())    // L1 正则系数，标量
    .INPUT(l2,             TensorType::RealNumberType())    // L2 正则系数，标量
    .INPUT(l2_shrinkage,   TensorType::RealNumberType())    // L2 收缩系数，标量
    .INPUT(lr_power,       TensorType::RealNumberType())    // 学习率幂次，标量
    .OUTPUT(var,           TensorType::RealNumberType())
    .OUTPUT(accum,         TensorType::RealNumberType())
    .OUTPUT(linear,        TensorType::RealNumberType())
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(SparseApplyFtrlV2)
```

**设计说明**：

- 输入顺序采用 TF 原始接口的 `(var, accum, linear, grad, indices, lr, l1, l2, l2_shrinkage, lr_power)`，与 canndev 现有 D 版实现中 lr/l1/l2 为 attr 不同，**新设计将 lr/l1/l2/l2_shrinkage/lr_power 提升为 Tensor 输入以对标 TF 行为**。
- `TensorType::RealNumberType()` 包含 `float16, float32, bfloat16`（见第 6 节 dtype 约束）。
- 不定义 `multiply_linear_by_lr` attr —— 详见第 7 节差异说明。
- 输出 var / accum / linear 三个（与 canndev 现有实现一致，多输出用于后续算子复用）。

> ⚠️ **公式冲突说明**：TF 原始 `SparseApplyFtrlV2` 存在 `multiply_linear_by_lr` 属性，canndev 现有 TIK 实现不支持此属性。本需求文档以 **canndev 现有行为（等价于 multiply_linear_by_lr=false）** 为基准，原因和影响见第 7 节。

---

## 3. 数学公式

### 3.1 基础公式（multiply_linear_by_lr = false，与 canndev 一致）

对 `indices` 中每个索引 `i`：

```
Step 1:  grad_shrink[i] = l2_shrinkage == 0
                           ? grad[i]
                           : grad[i] + 2 × l2_shrinkage × var_old[i]

Step 2:  accum_new[i] = accum_old[i] + grad[i]²

Step 3:  if lr_power == -0.5:
             // 快速路径: 直接使用 sqrt，对标 TF，精度更高、性能更优
             delta = (sqrt(accum_old[i]) - sqrt(accum_new[i])) / lr
         else:
             // 通用路径
             delta = (accum_old[i]^(-lr_power) - accum_new[i]^(-lr_power)) / lr

         linear_new[i] = linear_old[i] + grad_shrink[i] + delta × var_old[i]

Step 4:  l1_adjust = clamp(linear_new[i], -l1, l1)

Step 5:  x = l1_adjust - linear_new[i]

Step 6:  if lr_power == -0.5:
             y = sqrt(accum_new[i]) / lr + 2 × l2
         else:
             y = accum_new[i]^(-lr_power) / lr + 2 × l2

Step 7:  var_new[i] = x / y
```

未在 `indices` 中的行：var / accum / linear 均保持不变。

### 3.2 TF 原始公式（multiply_linear_by_lr = false）

```
accum_new = accum + grad²
linear += grad_shrink - (accum_new^(-lr_power) - accum_old^(-lr_power)) / lr × var

  // 等价展开：
  = grad_shrink + (accum_old^(-lr_power) - accum_new^(-lr_power)) / lr × var

l1_adjust = clamp(linear, -l1, l1)
var = (l1_adjust - linear) / (accum_new^(-lr_power) / lr + 2 × l2)
```

**验证**：canndev 公式（3.1 节）经代数展开与 TF 公式（3.2 节）**完全等价**。

### 3.3 标量/单元素内维度的简化公式（inner_dim = 1）

```python
# 对每个 index i:
g = grad[i]
if l2_shrinkage != 0:
    g += 2 * l2_shrinkage * var[index]

new_accum = accum[index] + grad[i]**2

if lr_power == -0.5:
    sigma = (sqrt(accum[index]) - sqrt(new_accum)) / lr
else:
    sigma = (accum[index]**(-lr_power) - new_accum**(-lr_power)) / lr

linear[index] += g + sigma * var[index]

x = clamp(linear[index], -l1, l1) - linear[index]

if lr_power == -0.5:
    y = sqrt(new_accum) / lr + 2 * l2
else:
    y = new_accum**(-lr_power) / lr + 2 * l2

var[index] = x / y
accum[index] = new_accum
```

### 3.4 特殊情形：lr_power = -0.5（必选快速路径）

当 `lr_power = -0.5` 时，`accum^(-lr_power) = accum^0.5 = sqrt(accum)`。

- **TF**：存在显式的 `if (lr_power == -0.5)` 运行时分支，直接调用 `sqrt()`。
- **canndev**（旧）：使用通用公式 `exp(-lr_power × ln(accum))` 计算。
- **本需求**：对标 TF 原生行为，**必须**在 SIMT 内核中实现 `lr_power == -0.5` 的运行时分叉（见 3.1 节 Step 3/6），使用 `sqrt()` 替代 exp/ln。该快速路径在精度和性能两方面均优于通用路径。

与 canndev 旧实现的差异：
- 旧实现：所有 lr_power 值统一走 exp/ln 路径
- 新实现：运行时分叉，-0.5 走 sqrt，其余走 exp/ln

---

## 4. 输入/输出规格

### 4.1 输入/输出规格（10 输入 → 3 输出）

| 位置 | 名称 | Shape | Dtype 约束 | 说明 |
|------|------|-------|-----------|------|
| input0 | var | `[N, D1, D2, ...]` | float16 / bfloat16 / float32 | 待优化参数 |
| input1 | accum | `[N, D1, D2, ...]` | 同 var | 梯度平方累计（n） |
| input2 | linear | `[N, D1, D2, ...]` | 同 var | 线性项累计（z） |
| input3 | grad | `[M, D1, D2, ...]` | 同 var | M = len(indices) |
| input4 | indices | `[M]` | int32 / int64 | 稀疏索引，值必须唯一 |
| input5 | lr | `[1]` (标量) | 同 var | 学习率 (>0) |
| input6 | l1 | `[1]` (标量) | 同 var | L1 正则系数 (>=0) |
| input7 | l2 | `[1]` (标量) | 同 var | L2 正则系数 (>=0) |
| input8 | l2_shrinkage | `[1]` (标量) | 同 var | L2 收缩系数 (>=0) |
| input9 | lr_power | `[1]` (标量) | 同 var | 学习率幂次（通常 <= 0，常用 -0.5） |
| output0 | var | `[N, D1, D2, ...]` | 同 var | 更新后参数 |
| output1 | accum | `[N, D1, D2, ...]` | 同 var | 更新后 accum |
| output2 | linear | `[N, D1, D2, ...]` | 同 var | 更新后 linear |

---

## 5. Shape 约束

| 编号 | 约束项 | 规则 | 来源 |
|------|--------|------|------|
| C1 | var / accum / linear 同 shape | `var.shape == accum.shape == linear.shape` | TF & canndev |
| C2 | var 至少 1 维 | `var.rank >= 1` | TF |
| C3 | indices 必须为 1 维向量 | `indices.rank == 1` | TF & canndev |
| C4 | grad.dim(0) == indices.dim(0) | `grad.shape[0] == len(indices)` | TF |
| C5 | var / grad 尾维度匹配 | `var.shape[1:] == grad.shape[1:]` | TF |
| C6 | 标量 (lr/l1/l2/l2_shrinkage/lr_power) | rank == 0 或 shape == [1] | TF & canndev |
| C7 | indices 值范围 | `0 <= indices[i] < N` (var.dim(0)) | TF |
| C8 | indices 唯一性 | 值必须唯一，否则结果不可预测 | canndev proto |

---

## 6. Dtype 约束

| 参数组 | 支持 dtype | 约束 | 备注 |
|--------|-----------|------|------|
| 数据输入 (var/accum/linear/grad/lr/l1/l2/l2_shrinkage/lr_power) | **float16 / bfloat16 / float32** | 全组 dtype 必须一致 | RealNumberType |
| 索引 (indices) | int32 / int64 | 独立，不要求与数据 dtype 一致 | IndexNumberType |

**限制理由**：

- lr / l1 / l2 / l2_shrinkage / lr_power 等标量与 var/accum/linear 必须同 type
- 不支持 float64（double）—— 嵌入式训练场景无实际需求
- 不支持 complex 类型 —— Ftrl 对复数无物理意义
- 不支持 int 类型 —— 梯度始终为浮点

---

## 7. 与 TF 对比（公式 / dtype 维度）

### 7.1 公式差异

| 维度 | TF `SparseApplyFtrlV2` | canndev (目标) | 差异 |
|------|------|------|------|
| 核心公式 | 同 3.2 节 | 同 3.1 节 | **等价**（代数展开一致） |
| `multiply_linear_by_lr` | 支持 bool attr（默认 false） | **不支持** | ⚠️ 见下方说明 |
| `lr_power == -0.5` | 显式 sqrt() 快速路径 | **显式 sqrt() 快速路径（必选）** | ✅ 对标 TF |
| 标量传递方式 | Tensor 输入（支持动态修改） | Tensor 输入 | ✅ 对标 TF |
| 输出数量 | 仅输出 `out`（var） | 输出 var + accum + linear | 多输出便于算子链式复用 |

#### 7.1.1 `multiply_linear_by_lr` 不支持的原因与影响

**原因**：
- canndev 现有 TIK 实现（`sparse_apply_ftrl_v2_d.py`）不支持此属性
- TF 中此属性默认值为 `false`，绝大部分训练场景使用默认值
- 引入此属性会增加测试矩阵（所有用例 × 2）

**影响**：
- 如果用户调用 `tf.raw_ops.SparseApplyFtrlV2` 时传入 `multiply_linear_by_lr=true`，canndev 插件会映射到此算子，结果将与 TF 不一致
- **缓解措施**：TF 插件层（`sparse_apply_ftrl_v2_plugin.cc`）可添加属性检查，当 `multiply_linear_by_lr=true` 时回退到 CPU 执行或报错提示

**公式差异对照**（当 `multiply_linear_by_lr=true` 时）：

```
/* false (本需求实现) */                    /* true (TF 不支持路径)  */
linear += g_shrink                         linear += g_shrink × lr
  + (old^(-p) - new^(-p)) / lr × var         + (old^(-p) - new^(-p)) × var

l1_adjust = clamp(linear, -l1, l1)         l1_adjust = clamp(linear, -l1×lr, l1×lr)

y = new^(-p) / lr + 2 × l2                 y = new^(-p) + 2 × l2 × lr
```

### 7.2 Dtype 差异

| 维度 | TF `SparseApplyFtrlV2` | canndev (目标) | 差异 |
|------|------|------|------|
| 数据 dtype 声明 | `T: numbertype` | `RealNumberType()` | 更窄更精确 |
| float16 (half) | OP 声明有，内核有限 | **新增** | |
| bfloat16 | OP 声明有但无内核 | **新增** | canndev 首次覆盖 |
| float32 | 已支持 | **保留** | |
| float64 (double) | 已支持 | **不支持** | 嵌入式场景不需要 |
| complex64/128 | 已支持 (但无实际意义) | **不支持** | |
| indices dtype | int32 / int64 | int32 / int64 | 一致 |
| 设备 | CPU / GPU | Ascend NPU | |

---

## 8. Golden 函数

```python
import tensorflow as tf
import numpy as np

def golden_sparse_apply_ftrl_v2(var, accum, linear, lr, l1, l2, l2_shrinkage, lr_power,
                                 grad, indices):
    """
    Golden via tf.raw_ops.ResourceSparseApplyFtrlV2.
    支持 float32 / float16 / bfloat16。

    策略:
      - float32: 直接调 TF 原生算子
      - float16: 直接调 TF 原生算子 (TF 有 Eigen::half 内核)
      - bfloat16: 升精度到 float32 → 调 TF 原生 → 降回 bfloat16
        (TF 无 bfloat16 内核注册)

    注意: 只使用 multiply_linear_by_lr=False（默认值），
          与本需求文档实现行为一致。
    """
    orig_dtype = var.dtype
    compute_dtype = tf.float32 if orig_dtype == tf.bfloat16 else orig_dtype

    def safe_cast(t, d):
        return tf.cast(t, d) if t.dtype != d else t

    var_c    = safe_cast(var,          compute_dtype)
    accum_c  = safe_cast(accum,        compute_dtype)
    linear_c = safe_cast(linear,       compute_dtype)
    lr_c     = safe_cast(lr,           compute_dtype)
    l1_c     = safe_cast(l1,           compute_dtype)
    l2_c     = safe_cast(l2,           compute_dtype)
    l2s_c    = safe_cast(l2_shrinkage, compute_dtype)
    lrp_c    = safe_cast(lr_power,     compute_dtype)
    grad_c   = safe_cast(grad,         compute_dtype)

    v_var    = tf.Variable(var_c,    name="var")
    v_accum  = tf.Variable(accum_c,  name="accum")
    v_linear = tf.Variable(linear_c, name="linear")

    tf.raw_ops.ResourceSparseApplyFtrlV2(
        var=v_var.handle,
        accum=v_accum.handle,
        linear=v_linear.handle,
        grad=grad_c,
        indices=indices,
        lr=lr_c,
        l1=l1_c,
        l2=l2_c,
        l2_shrinkage=l2s_c,
        lr_power=lrp_c,
        use_locking=False,
        multiply_linear_by_lr=False,
    )

    out_var    = v_var.read_value()
    out_accum  = v_accum.read_value()
    out_linear = v_linear.read_value()

    if orig_dtype != compute_dtype:
        out_var    = tf.cast(out_var,    orig_dtype)
        out_accum  = tf.cast(out_accum,  orig_dtype)
        out_linear = tf.cast(out_linear, orig_dtype)

    return out_var, out_accum, out_linear
```

**各 dtype 路径说明**：

| dtype | 实际计算精度 | 调用方式 | 原因 |
|-------|------------|---------|------|
| float32 | float32 | 直接调 TF 原生 | TF 已注册 `float` 内核 |
| float16 | float16 | 直接调 TF 原生 | TF 已注册 `Eigen::half` 内核 |
| bfloat16 | float32 (升→算→降) | 升精度后调 TF 原生 | TF 无 bfloat16 内核注册 |

**输出**：返回三个 Tensor（非 eager numpy），供后续精度对比。

---

## 9. 实现要点

| 编号 | 要点 | 说明 |
|------|------|------|
| P0 | **公式对标 TF 原生** | 采用 multiply_linear_by_lr=false 路径，包含 lr_power == -0.5 sqrt 快速路径，对标 TF `SparseApplyFtrlV2` |
| P1 | **处理越界索引** | `indices[i] < 0` 或 `>= N` 时跳过该行（continue），不更新任何状态 |
| P2 | **accum 更新时序 & 运行时分支** | 先保存 `accum_old` 的幂次值（lr_power == -0.5 时用 sqrt），再执行 `accum += grad²`，最后计算 `accum_new` 的幂次值，保证 linear 更新公式中新旧值正确 |
| P3 | **l2_shrinkage 分支** | 当 `l2_shrinkage == 0` 时跳过 `grad_shrink = grad + 2 * l2_shrinkage * var` 的计算，减少不必要运算 |
| P4 | **lr_power == -0.5 sqrt 快速路径** | **必选**。对标 TF 原生行为，运行时分叉。sqrt 路径精度更高（避免 exp/ln 累积误差）、计算量更少（GPU sqrt ~1 指令 vs exp+ln ~多条指令） |
| P5 | **ttk 用例自定义输入** | 保证 indices 不重复，标量参数合理范围（lr > 0, l1 >= 0, l2 >= 0, l2_shrinkage >= 0, lr_power <= 0） |
