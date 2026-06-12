# SparseApplyProximalAdagrad 950需求设计文档

## 1. 概述

| 项 | 内容 |
|---|------|
| 算子名 | SparseApplyProximalAdagrad |
| 所属类别 | 训练算子 / 优化器算子 |
| 功能 | 对指定索引的稀疏梯度执行 ProximalAdagrad 优化算法更新（Adagrad 学习率 + FOBOS proximal 更新） |
| 框架兼容 | TensorFlow `SparseApplyProximalAdagrad` / `ResourceSparseApplyProximalAdagrad` |
| 当前 dtype | **仅 float32** |
| 目标 dtype | **float16 / bfloat16 / float32** |
| 当前实现 | `/workspace/code_repo/canndev/ops/built-in/tbe/impl/sparse_apply_proximal_adagrad_d.py` |
| 动态实现 | `/workspace/code_repo/canndev/ops/built-in/tbe/impl/dynamic/sparse_apply_proximal_adagrad.py` |
| ascend950 二进制 | **无**（其他架构有，需新增） |

---

## 2. 算子原型定义

### 2.1 REG_OP 定义

```cpp
REG_OP(SparseApplyProximalAdagrad)
    .INPUT(var,      TensorType::RealNumberType())    // 待更新变量
    .INPUT(accum,    TensorType::RealNumberType())    // 梯度平方累计
    .INPUT(lr,       TensorType::RealNumberType())    // 学习率，标量
    .INPUT(l1,       TensorType::RealNumberType())    // L1 正则系数，标量
    .INPUT(l2,       TensorType::RealNumberType())    // L2 正则系数，标量
    .INPUT(grad,     TensorType::RealNumberType())    // 稀疏梯度
    .INPUT(indices,  TensorType::IndexNumberType())   // 稀疏索引 (int32/int64)
    .OUTPUT(var,     TensorType::RealNumberType())
    .OUTPUT(accum,   TensorType::RealNumberType())
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(SparseApplyProximalAdagrad)
```

**设计说明**：

- 输入顺序与 TF 原始 `SparseApplyProximalAdagrad` 完全一致：`(var, accum, lr, l1, l2, grad, indices)`。
- `TensorType::RealNumberType()` 包含 `float16, float32, bfloat16`（见第 6 节 dtype 约束）。
- 输出 var + accum（与 canndev 现有实现一致）。

> ✅ **公式一致性确认**：TF `SparseApplyProximalAdagrad` 与 canndev `sparse_apply_proximal_adagrad_d.py` 公式完全一致，无冲突。详见第 3 节和第 7 节验证。

---

## 3. 数学公式

### 3.1 基础公式（TF 与 canndev 一致）

对 `indices` 中每个索引 `i`：

```
Step 1:  accum_new[i] = accum_old[i] + grad[i]²
         （Adagrad: 累计梯度平方和）

Step 2:  learning_rate[i] = lr / √(accum_new[i])
         （Adagrad 自适应学习率，不含 epsilon）

Step 3:  prox_var[i] = var_old[i] - grad[i] × learning_rate[i]
         （梯度下降步）

Step 4:  denom[i] = 1 / (1 + l2 × learning_rate[i])
         （L2 proximal 分母因子）

Step 5:  if l1 > 0:
             t = |prox_var[i]| - learning_rate[i] × l1
             var_new[i] = sign(prox_var[i]) × max(t, 0) × denom[i]
         else:
             var_new[i] = prox_var[i] × denom[i]
         （FOBOS proximal 更新：L1 软阈值 + L2 权重衰减）
```

未在 `indices` 中的行：var / accum 均保持不变。

### 3.2 标量/单元素内维度的简化公式（inner_dim = 1）

```python
# 对每个 index i:
a = accum[index] + grad[i] * grad[i]

lr1 = lr / sqrt(a)
prox_v = var[index] - lr1 * grad[i]
lr2 = 1.0 / (1.0 + l2 * lr1)

if l1 > 0:
    var[index] = sign(prox_v) * max(abs(prox_v) - lr1 * l1, 0.0) * lr2
else:
    var[index] = prox_v * lr2

accum[index] = a
```

### 3.3 公式等价性验证

| 步骤 | TF `SparseApplyProximalAdagrad` (training_ops.cc:352-395) | canndev `sparse_apply_proximal_adagrad_d.py:116-186` | 结论 |
|------|------|------|------|
| accum 更新 | `a += g.square()` | `accum = accum + grad * grad` (vmla) | ✅ 一致 |
| 学习率 | `learning_rate = lr * accum.rsqrt()` | `lr1 = lr / sqrt(accum)` (vsqrt + vdiv/vrec) | ✅ 一致 |
| prox_var | `prox_v = v - g * learning_rate` | `prox_var = var - grad * lr1` (vmul + vsub) | ✅ 一致 |
| L1 分支条件 | `if (l1_scalar > 0)` | `if l1_scalar > 0:` | ✅ 一致 |
| L1 更新（true） | `sign(prox_v) * max(\|prox_v\| - lr*l1, 0) / (1 + l2*lr)` | `sign(prox_var) * max(abs(prox_var) - lr1*l1, 0) * lr2` | ✅ 一致（denom 预先计算为倒数） |
| L1 更新（false） | `prox_v / (1 + l2 * learning_rate)` | `prox_var * lr2` | ✅ 一致 |

### 3.4 与 Dense ApplyProximalAdagrad 的关系

Dense 版 `ApplyProximalAdagrad` 与 Sparse 版公式完全相同，差异仅在应用范围：
- Dense：对整个 var/accum 张量计算
- Sparse：仅对 indices 指定的行计算

---

## 4. 输入/输出规格

### 4.1 输入/输出规格（7 输入 → 2 输出）

| 位置 | 名称 | Shape | Dtype 约束 | 说明 |
|------|------|-------|-----------|------|
| input0 | var | `[N, D1, D2, ...]` | float16 / bfloat16 / float32 | 待优化参数 |
| input1 | accum | `[N, D1, D2, ...]` | 同 var | 梯度平方累计（G） |
| input2 | lr | `[1]` (标量) | 同 var | 学习率 (>0) |
| input3 | l1 | `[1]` (标量) | 同 var | L1 正则系数 (>=0) |
| input4 | l2 | `[1]` (标量) | 同 var | L2 正则系数 (>=0) |
| input5 | grad | `[M, D1, D2, ...]` | 同 var | M = len(indices) |
| input6 | indices | `[M]` | int32 / int64 | 稀疏索引，值必须唯一 |
| output0 | var | `[N, D1, D2, ...]` | 同 var | 更新后参数 |
| output1 | accum | `[N, D1, D2, ...]` | 同 var | 更新后 accum |

---

## 5. Shape 约束

| 编号 | 约束项 | 规则 | 来源 |
|------|--------|------|------|
| C1 | var / accum 同 shape | `var.shape == accum.shape` | TF & canndev |
| C2 | var 至少 1 维 | `var.rank >= 1` | TF |
| C3 | indices 必须为 1 维向量 | `indices.rank == 1` | TF & canndev |
| C4 | grad.dim(0) == indices.dim(0) | `grad.shape[0] == len(indices)` | TF |
| C5 | var / grad 尾维度匹配 | `var.shape[1:] == grad.shape[1:]` | TF |
| C6 | 标量 (lr/l1/l2) | rank == 0 或 shape == [1] | TF & canndev |
| C7 | indices 值范围 | `0 <= indices[i] < N` (var.dim(0)) | TF |
| C8 | indices 唯一性 | 值必须唯一，否则结果不可预测 | canndev proto |

---

## 6. Dtype 约束

| 参数组 | 支持 dtype | 约束 | 备注 |
|--------|-----------|------|------|
| 数据输入 (var/accum/lr/l1/l2/grad) | **float16 / bfloat16 / float32** | 全组 dtype 必须一致 | RealNumberType |
| 索引 (indices) | int32 / int64 | 独立，不要求与数据 dtype 一致 | IndexNumberType |

**限制理由**：

- lr / l1 / l2 等标量与 var/accum 必须同 type
- 不支持 float64（double）—— 嵌入式训练场景无实际需求
- 不支持 complex 类型 —— ProximalAdagrad 对复数无物理意义
- 不支持 int 类型 —— 梯度始终为浮点

---

## 7. 与 TF 对比（dtype / 公式维度）

### 7.1 公式差异

| 维度 | TF `SparseApplyProximalAdagrad` | canndev (目标) | 差异 |
|------|------|------|------|
| accum 更新 | `a += g²` | `accum += grad * grad` | ✅ 一致 |
| 学习率公式 | `lr / sqrt(accum)` | `lr / sqrt(accum)` | ✅ 一致 |
| L1>0 分支 | `sign(v) * max(\|v\| - lr*l1, 0) / (1 + l2*lr)` | `sign(v) * max(abs(v) - lr1*l1, 0) * lr2` | ✅ 一致（预计算倒数） |
| L1==0 分支 | `v / (1 + l2*lr)` | `v * lr2` | ✅ 一致 |
| 无 epsilon | 分母不含 epsilon | 分母不含 epsilon | ✅ 一致（与 AdagradV2 不同） |
| **总数：零公式冲突** | | | ✅ |

> ✅ **结论**：TF 与 canndev 公式完全一致，无冲突。

### 7.2 Dtype 差异

| 维度 | TF `SparseApplyProximalAdagrad` | canndev (目标) | 差异 |
|------|------|------|------|
| 数据 dtype 声明 | `T: numbertype` | `RealNumberType()` | 更窄更精确 |
| float16 (half) | OP 声明有，内核有限 | **新增** | |
| bfloat16 | OP 声明有但无内核 | **新增** | canndev 首次覆盖 |
| float32 | 已支持 | **保留** | |
| float64 (double) | 已支持 | **不支持** | 嵌入式场景不需要 |
| complex64/128 | 已支持 (但无实际意义) | **不支持** | |
| indices dtype | int32 / int64 | int32 / int64 | 一致 |
| 设备 | CPU only | Ascend NPU | |

### 7.3 与 PyTorch Adagrad 的差异

| 维度 | PyTorch `Adagrad` | TF/canndev `SparseApplyProximalAdagrad` |
|------|------|------|
| proximal 项 | **不支持** | 核心功能（L1 软阈值 + L2） |
| epsilon | 默认 `1e-10`，在分母中 | **无 epsilon 参数** |
| lr_decay | 支持（默认 0） | **不支持** |
| weight_decay | 支持（默认 0） | 通过 proximal l2 系数实现 |
| initial_accumulator_value | 支持（默认 0） | **不支持**（accum 从训练获取） |
| sparse 支持 | ✅ `has_sparse_grad` | ✅ 稀疏专用算子 |

> **说明**：PyTorch 无 ProximalAdagrad 对应实现，因此 Golden 函数以 TF 原生算子为唯一基准。

---

## 8. Golden 函数

```python
import tensorflow as tf
import numpy as np

def golden_sparse_apply_proximal_adagrad(var, accum, lr, l1, l2, grad, indices):
    """
    Golden via tf.raw_ops.ResourceSparseApplyProximalAdagrad.
    支持 float32 / float16 / bfloat16。

    策略:
      - float32: 直接调 TF 原生算子
      - float16: 直接调 TF 原生算子 (TF 有 Eigen::half 内核)
      - bfloat16: 升精度到 float32 → 调 TF 原生 → 降回 bfloat16
        (TF 无 bfloat16 内核注册)

    注意: SparseApplyProximalAdagrad 分母不含 epsilon，
          与 SparseApplyAdagradV2 不同。accum 初始值不应为 0
          （避免除零），建议初始化为 1.0 或类似小正值。
    """
    orig_dtype = var.dtype
    compute_dtype = tf.float32 if orig_dtype == tf.bfloat16 else orig_dtype

    def safe_cast(t, d):
        return tf.cast(t, d) if t.dtype != d else t

    var_c   = safe_cast(var,   compute_dtype)
    accum_c = safe_cast(accum, compute_dtype)
    lr_c    = safe_cast(lr,    compute_dtype)
    l1_c    = safe_cast(l1,    compute_dtype)
    l2_c    = safe_cast(l2,    compute_dtype)
    grad_c  = safe_cast(grad,  compute_dtype)

    v_var   = tf.Variable(var_c,   name="var")
    v_accum = tf.Variable(accum_c, name="accum")

    tf.raw_ops.ResourceSparseApplyProximalAdagrad(
        var=v_var.handle,
        accum=v_accum.handle,
        lr=lr_c,
        l1=l1_c,
        l2=l2_c,
        grad=grad_c,
        indices=indices,
        use_locking=False,
    )

    out_var   = v_var.read_value()
    out_accum = v_accum.read_value()

    if orig_dtype != compute_dtype:
        out_var   = tf.cast(out_var,   orig_dtype)
        out_accum = tf.cast(out_accum, orig_dtype)

    return out_var, out_accum
```

**各 dtype 路径说明**：

| dtype | 实际计算精度 | 调用方式 | 原因 |
|-------|------------|---------|------|
| float32 | float32 | 直接调 TF 原生 | TF 已注册 `float` 内核 |
| float16 | float16 | 直接调 TF 原生 | TF 已注册 `Eigen::half` 内核 |
| bfloat16 | float32 (升→算→降) | 升精度后调 TF 原生 | TF 无 bfloat16 内核注册 |

**⚠️ accum 初始值注意事项**：

SparseApplyProximalAdagrad **分母不含 epsilon**，accum 初值不能为 0（否则 `1/sqrt(0) = inf`）。建议初始化策略：
- 训练框架：accum 随 var 同步初始化并持久化
- Golden 测试：将 accum 初始化为全 1 的 float 张量 `tf.ones_like(var)`，或 `initial_accumulator_value = 1.0`

**输出**：返回两个 Tensor（非 eager numpy），供后续精度对比。

---

## 9. 实现要点

| 编号 | 要点 | 说明 |
|------|------|------|
| P0 | **公式与 canndev TIK 实现完全一致** | TF 与 canndev 公式零冲突，直接对标 `sparse_apply_proximal_adagrad_d.py` |
| P1 | **处理越界索引** | `indices[i] < 0` 或 `>= N` 时跳过该行（continue），不更新任何状态 |
| P2 | **accum 更新时序** | 先计算 `accum + grad²`，再用更新后的 accum 计算 `lr1 = lr / sqrt(accum_new)`，保证学习率使用最新累计值 |
| P3 | **denom 预计算优化** | 先计算 `lr2 = 1.0 / (1.0 + l2 * lr1)`，后续乘法替代除法；canndev TIK 代码中已采用此优化 |
| P4 | **无 epsilon 分母** | 与 SparseApplyAdagradV2 不同，本算子分母 `sqrt(accum)` 不含 epsilon；accum 初始值必须非零 |
| P5 | **l1 == 0 时跳过软阈值** | `l1 == 0` 时跳过 abs/max/sign 计算链路，直接 `var = prox_var * lr2`，减少计算量 |
| P6 | **sign 实现** | 浮点 sign 需处理 `x=0` 返回 `0`（非 `±0`）。canndev 使用 `abs(x) / (x + 1.18e-38)` 近似，SIMT 可使用 `x > 0 ? 1 : (x < 0 ? -1 : 0)` |
| P7 | **ttk 用例自定义输入** | 保证 indices 不重复，accum 初始值 > 0（建议 1.0），标量参数合理范围（lr > 0, l1 >= 0, l2 >= 0） |
