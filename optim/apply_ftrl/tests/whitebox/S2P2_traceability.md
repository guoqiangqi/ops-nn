# 参数推导可追溯性报告：apply_ftrl (npu_arch=DAV_3510, soc_version=ASCEND950, chip_model=Ascend950PR, core_count=64, ub_size=248)

## 概述

apply_ftrl 为纯逐元素（elementwise）FTRL 优化器算子。tiling 层（apply_ftrl_tiling.cpp）仅做 shape/dtype 校验、调用 ElewiseBaseTiling 框架、写 tiling key 与 blockDim。tiling key 由 `GET_TPL_TILING_KEY(tiling_->elewiseTiling.scheMode)` 生成（apply_ftrl_tiling.cpp:149），scheMode ∈ {0,1} 是唯一的 key 分量。

**scheMode 非用户可控**：scheMode 由 ElewiseBaseTiling 框架 `DoTiling` 内部依 tensor 规模决定（apply_ftrl_tiling.cpp:122-141），框架实现（atvoss/elewise/elewise_tiling.h）在源码读取范围之外。因此 scheMode 不能回溯到任何 input_variable，两条路径 T1K1/T2K1 均无用户可控路由维度。测试通过遍历 group_dims.shape（逐元素张量长度）覆盖两种 scheMode 的实际触发。

## Group: sch_mode0

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `elewiseTiling.scheMode == 0` | apply_ftrl_tiling.cpp:149 | GET_TPL_TILING_KEY(scheMode) → tiling key 0；scheMode 由 ElewiseBaseTiling 框架依 tensor 规模内部决定 |

### 内部变量 → params 等价推导

本 group 的路由内部变量 `scheMode` 由框架内部按 tensor 规模决定，其计算链位于 ElewiseBaseTiling 框架（源码范围之外），**不经过任何 input_variable**，无法回溯为具体 param 边界条件。按 Step 3 步骤 2.2「计算链不经过任何 input_variable → 跳过该条件」处理。故本 group 无内部变量 → params 的等价推导条目。constraint_note 中不含任何由内部变量派生的数值边界，仅陈述框架委托事实与 shape/dtype 校验约束（均直接引用 tiling 源码位置）。

### 复合维度映射

本 group 无耦合维度，所有维度独立取值（group_dims.shape 独立采样；无路由维度）。

## Group: sch_mode1

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `elewiseTiling.scheMode == 1` | apply_ftrl_tiling.cpp:149 | GET_TPL_TILING_KEY(scheMode) → tiling key 1；scheMode 由 ElewiseBaseTiling 框架依 tensor 规模内部决定 |

### 内部变量 → params 等价推导

同 sch_mode0：`scheMode` 由框架内部决定，计算链不经过任何 input_variable，无法回溯。本 group 无内部变量 → params 的等价推导条目。constraint_note 中不含任何由内部变量派生的数值边界。

### 复合维度映射

本 group 无耦合维度，所有维度独立取值。

## constraint_note 校验

逐行核验两个 group 的 constraint_note，其中出现的所有数值/条件均可溯源到 tiling 源码位置，无中间变量残留：

- `var/accum/linear/grad 同 shape 同 dtype` → apply_ftrl_tiling.cpp:57（CheckSameShape）/68（CheckSameDtype）
- `lr/l1/l2/lr_power 为标量（0D 或 shape size 1）` → apply_ftrl_tiling.cpp:44（CheckScalarShape）
- `dtype∈{float32,float16,bfloat16}` → apply_ftrl_tiling.cpp:129-134（DoElewiseTiling dtype 分支）
- `dtype 不参与 key 公式` → apply_ftrl_tiling.cpp:149（key 仅由 scheMode 决定）
- `三 dtype 走同一 RegBase 计算链 Kernel<DTYPE_VAR>` → apply_ftrl.cpp:40（C6）
- `两 scheMode 仅 host tile 组织不同、计算链一致` → apply_ftrl.cpp C6

校验结论：constraint_note 无内部/中间变量名残留（scheMode 仅在「说明该维度不可控」的语境中出现，未作为 param 维度名使用）。
