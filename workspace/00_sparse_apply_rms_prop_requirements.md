# SparseApplyRMSProp 950需求设计文档

## 1. 概述

| 项 | 内容 |
|---|------|
| 算子名 | SparseApplyRMSProp |
| 所属类别 | 训练算子 / 优化器算子 |
| 功能 | 对指定索引的稀疏梯度执行 RMSProp 优化算法更新 |
| 框架兼容 | TensorFlow `SparseApplyRMSProp` / `ResourceSparseApplyRMSProp` |
| 当前 dtype | **仅 float32** |
| 目标 dtype | **float16 / bfloat16 / float32** |
| 当前实现 | `/workspace/code_repo/canndev/ops/built-in/tbe/impl/sparse_apply_rms_prop_d.py` |
| 动态实现 | `/workspace/code_repo/canndev/ops/built-in/tbe/impl/dynamic/sparse_apply_rms_prop.py` |

---

## 2. 算子原型定义

### 2.1 REG_OP 定义

```cpp
REG_OP(SparseApplyRMSProp)
    .INPUT(var,      TensorType::RealNumberType())    // 待更新变量
    .INPUT(ms,       TensorType::RealNumberType())    // 梯度平方移动平均
    .INPUT(mom,      TensorType::RealNumberType())    // 动量累计
    .INPUT(lr,       TensorType::RealNumberType())    // 学习率，标量
    .INPUT(rho,      TensorType::RealNumberType())    // 衰减率，标量
    .INPUT(momentum, TensorType::RealNumberType())    // 动量系数，标量
    .INPUT(epsilon,  TensorType::RealNumberType())    // 平滑项，标量
    .INPUT(grad,     TensorType::RealNumberType())    // 稀疏梯度
    .INPUT(indices,  TensorType::IndexNumberType())   // 稀疏索引 (int32/int64)
    .OUTPUT(var,     TensorType::RealNumberType())
    .OUTPUT(ms,      TensorType::RealNumberType())
    .OUTPUT(mom,     TensorType::RealNumberType())
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(SparseApplyRMSProp)
```

**变更说明**：将 `.INPUT(xxx, TensorType::NumberType())` 改为 `TensorType::RealNumberType()`。<br>
`RealNumberType()` 包含 `float16, float32, bfloat16, double, int16, int32, int64, int8, uint16, uint32, uint64, uint8`，排除 complex64/complex128 和 int 族用于数据路径。

---

## 3. 数学公式

与 TF Sparse / canndev 原始实现保持一致。对 `indices` 中每个索引 `i`：

```
Step 1:  ms_new[i] = rho × ms_old[i] + (1 - rho) × grad[i]²

Step 2:  mom_new[i] = momentum × mom_old[i] + lr × grad[i] / √(ms_new[i] + epsilon)

Step 3:  var_new[i] = var_old[i] - mom_new[i]
```

未在 `indices` 中的行：var / ms / mom 均保持不变（不参与计算，不被覆盖）。

---

## 4. 输入/输出规格

### 4.1 输入/输出规格（9 输入 → 3 输出）

| 位置 | 名称 | Shape | Dtype 约束 | 说明 |
|------|------|-------|-----------|------|
| input0 | var | `[N, D1, D2, ...]` | float16 / bfloat16 / float32 | 待优化参数 |
| input1 | ms | `[N, D1, D2, ...]` | 同 var | 梯度平方的指数移动平均 |
| input2 | mom | `[N, D1, D2, ...]` | 同 var | 动量 |
| input3 | lr | `[1]` (标量) | 同 var | 学习率 |
| input4 | rho | `[1]` (标量) | 同 var | 衰减率 (0~1) |
| input5 | momentum | `[1]` (标量) | 同 var | 动量系数 (0~1) |
| input6 | epsilon | `[1]` (标量) | 同 var | 平滑项 (>0) |
| input7 | grad | `[M, D1, D2, ...]` | 同 var | M = len(indices) |
| input8 | indices | `[M]` | int32 / int64 | 稀疏索引，值必须唯一 |
| output0 | var | `[N, D1, D2, ...]` | 同 var | 更新后参数 |
| output1 | ms | `[N, D1, D2, ...]` | 同 var | 更新后 ms |
| output2 | mom | `[N, D1, D2, ...]` | 同 var | 更新后 mom |

---

## 5. Shape 约束

| 编号 | 约束项 | 规则 | 来源 |
|------|--------|------|------|
| C1 | var / ms / mom 同 shape | `var.shape == ms.shape == mom.shape` | TF & canndev |
| C2 | var 至少 1 维 | `var.rank >= 1` | TF |
| C3 | indices 必须为 1 维向量 | `indices.rank == 1` | TF & canndev |
| C4 | grad.dim(0) == indices.dim(0) | `grad.shape[0] == len(indices)` | TF |
| C5 | var / grad 尾维度匹配 | `var.shape[1:] == grad.shape[1:]` | TF |
| C6 | 标量 (lr/rho/momentum/epsilon) | rank == 0 或 shape == [1] | TF & canndev |
| C7 | indices 值范围 | `0 <= indices[i] < N` (var.dim(0)) | TF |
| C8 | indices 唯一性 | 值必须唯一，否则结果不可预测 | canndev proto |

---

## 6. Dtype 约束

| 参数组 | 支持 dtype | 约束 | 备注 |
|--------|-----------|------|------|
| 数据输入 (var/ms/mom/lr/rho/momentum/epsilon/grad) | **float16 / bfloat16 / float32** | 全组 dtype 必须一致 | RealNumberType |
| 索引 (indices) | int32 / int64 | 独立，不要求与数据 dtype 一致 | IndexNumberType |

**限制理由**：

- lr/rho/momentum/epsilon 等标量与 var/ms/mom 必须同 type，实现中通过 `Scalar(dtype)` 读取并广播计算
- 不支持 float64（double）—— 嵌入式训练场景无实际需求
- 不支持 complex 类型 —— RMSProp 对复数无物理意义
- 不支持 int 类型 —— 梯度始终为浮点

---

## 7. 与 TF 对比（dtype 维度）

| 维度 | TF `SparseApplyRMSProp` | canndev (目标) | 差异 |
|------|------|------|------|
| 数据 dtype 声明 | `T: numbertype` | `RealNumberType()` | 更窄更精确 |
| float16 (half) | 内核已注册 (Eigen::half) | **新增** | |
| bfloat16 | OP 声明有但无内核 | **新增** | canndev 首次覆盖 |
| float32 | 已支持 | **保留** | |
| float64 (double) | 已支持 | **不支持** | 嵌入式场景不需要 |
| complex64/128 | 已支持 (但无实际意义) | **不支持** | |
| indices dtype | int32 / int64 | int32 / int64 | 一致 |
| 设备 | CPU only | Ascend NPU | |

---

## 8. Golden 函数

```python
import tensorflow as tf
import numpy as np

def golden_sparse_apply_rms_prop(var, ms, mom, lr, rho, momentum, epsilon,
                                  grad, indices):
    """
    Golden via tf.raw_ops.ResourceSparseApplyRMSProp.
    支持 float32 / float16 / bfloat16。

    策略:
      - float32: 直接调 TF 原生算子
      - float16: 直接调 TF 原生算子 (TF 有 Eigen::half 内核)
      - bfloat16: 升精度到 float32 → 调 TF 原生 → 降回 bfloat16
        (TF 无 bfloat16 内核注册)
    """
    orig_dtype = var.dtype
    compute_dtype = tf.float32 if orig_dtype == tf.bfloat16 else orig_dtype

    def safe_cast(t, d):
        return tf.cast(t, d) if t.dtype != d else t

    var_c  = safe_cast(var,  compute_dtype)
    ms_c   = safe_cast(ms,   compute_dtype)
    mom_c  = safe_cast(mom,  compute_dtype)
    lr_c   = safe_cast(lr,   compute_dtype)
    rho_c  = safe_cast(rho,  compute_dtype)
    mnt_c  = safe_cast(momentum, compute_dtype)
    eps_c  = safe_cast(epsilon,  compute_dtype)
    grad_c = safe_cast(grad, compute_dtype)

    v_var = tf.Variable(var_c,  name="var")
    v_ms  = tf.Variable(ms_c,   name="ms")
    v_mom = tf.Variable(mom_c,  name="mom")

    tf.raw_ops.ResourceSparseApplyRMSProp(
        var=v_var.handle,
        ms=v_ms.handle,
        mom=v_mom.handle,
        lr=lr_c,
        rho=rho_c,
        momentum=mnt_c,
        epsilon=eps_c,
        grad=grad_c,
        indices=indices,
        use_locking=False,
    )

    out_var = v_var.read_value()
    out_ms  = v_ms.read_value()
    out_mom = v_mom.read_value()

    if orig_dtype != compute_dtype:
        out_var = tf.cast(out_var, orig_dtype)
        out_ms  = tf.cast(out_ms,  orig_dtype)
        out_mom = tf.cast(out_mom, orig_dtype)

    return out_var, out_ms, out_mom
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
| P0 | **公式与 TF Sparse/canndev 原始一致** | 保持 `ms = ms × ρ + grad² × (1 - ρ)`，不引入 Dense 版变体 |
| P1 | **注意越界索引的处理** | 非法索引需要continue |
| P3 | **ttk 用例需要自定义输入，保证索引不重复** | 自定义ttk输入 |

