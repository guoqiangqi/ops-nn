# 参数推导可追溯性报告：apply_adam_with_amsgrad (DAV_3510 / ASCEND950, core_count=72, ub_size=248KB)

## 平台常量代入（全 group 共用）

以下常量在 Task D Step 3 的全部等价推导中反复使用，此处集中代入一次：

| 常量 | 来源 | 代入值 |
|------|------|--------|
| `ubSize` | 平台参数 ub_size=248KB | 248 × 1024 = 253952 B |
| `FP32_BYTES_PER_ELEM` | tiling_arch35.cpp:41（C8） | 72 B/元素 |
| `coreNum` | 平台参数 core_count | 72 |
| `typeSize` | tiling_arch35.cpp:197（fp32-only，C6） | 4 B |
| `ubBlockSize` | tiling_arch35.cpp:199（`Ops::Base::GetUbBlockSize`，源码注释断言 32B） | 32 B |
| `alignElems` | tiling_arch35.cpp:200（C9）`ubBlockSize / typeSize` | 32 / 4 = **8** |
| `ubFactor`（钳位前） | tiling_arch35.cpp:205-206 `FloorAlign(FloorDiv(ubSize, 72), 8)` | FloorAlign(3527, 8) = **3520** |

> `ubFactor`（钳位前）= 3520 是本算子全部路由阈值的枢纽常量：它同时决定了 T2 的死亡、以及 T3/T4 的分界。

---

## Group: empty_tensor

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `totalNum == 0` | tiling_arch35.cpp:190 | 空 tensor 提前分支：置 blockFactor=0、ubFactor=0，直接 return 1 |
| `blockLength_ == 0` | kernel.h:231-233（C22） | kernel Process 早退，无任何计算与搬运 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `totalNum == 0` | tiling_arch35.cpp:113（C5）: `*totalNum = varShape.GetShapeSize()` | `totalNum == 0` | per_dtype.float32.totalNum（退化取值 `{"value": 0}`） |
| `totalNum == 0` | 同上 | `totalNum == 0` | constraint_note（退化原因说明） |

> `totalNum` 直接取自 var 的元素总数（C5），是 tiling 源码原生变量名，非中间计算量，故 params 直接沿用该名字，无需进一步回溯。

### 复合维度映射

本 group 无耦合维度，所有路由维度独立取值。`totalNum` 为唯一路由维度且已退化为常量 0；6 个 Adam 控制标量均为固定值。

### K1/K2 不拆分说明

本 group 不做 beta1_power 的 K1/K2 拆分：Process 在 `blockLength_ == 0` 时早退（kernel.h:231-233），`lrT_` 无论走哪个 denom 分支均无可观测效果。此结论继承自 S2P1_path_list.json notes 第 3 条。

---

## Group: ub_clamp_single_tile

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `totalNum > 0` | tiling_arch35.cpp:190 取反 | 未进入空 tensor 分支 |
| `ubFactor > blockFactor` | tiling_arch35.cpp:210-212（C13） | UB 单轮容量超过每核元素数 → ubFactor 被钳到 blockFactor，每核只做一轮 UB 循环 |
| `denom != 0.0`（T3K1） | kernel.h:115-118（C19） | `denom = 1.0f - beta1Power` 非零，走正常 lr_t 计算 |
| `denom == 0.0`（T3K2） | kernel.h:115-118（C19） | 除零保护触发，denom 被替换为 1.0 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `totalNum > 0` | tiling_arch35.cpp:190 | `totalNum >= 1` | per_dtype.float32.totalNum（取值下界 1） |
| `ubFactor > blockFactor` | L202（C10）: `blockFactor = CeilAlign(CeilDiv(totalNum, 72), 8)`；L205-206: `ubFactor = FloorAlign(FloorDiv(253952, 72), 8) = 3520`。求解 `3520 > CeilAlign(CeilDiv(totalNum,72), 8)`：blockFactor 为 8 的倍数，故等价于 `blockFactor <= 3512` → `CeilDiv(totalNum,72) <= 3512` → `totalNum <= 3512 × 72` | `totalNum <= 252864` | per_dtype.float32.totalNum（取值上界 252864） |
| `ubFactor > blockFactor` | 同上 | `totalNum <= 252864` | constraint_note（路由阈值文字） |
| `denom != 0.0` | kernel.h:115（C19）: `denom = 1.0f - td->beta1Power`；`1.0f - beta1_power != 0` → `beta1_power != 1.0` | `beta1_power != 1.0`，与 operator_model value_domain `beta1_power ∈ (0,1)` 取交集 → `beta1_power ∈ (0,1)` | per_dtype.float32.beta1_power（T3K1 取值 0.1/0.5/0.9） |
| `denom == 0.0` | kernel.h:115-118（C19）: `1.0f - beta1_power == 0` → `beta1_power == 1.0` | `beta1_power == 1.0` | per_dtype.float32.beta1_power（T3K2 退化取值 `{"value": 1.0}`） |
| `denom == 0.0` | 同上 | `beta1_power == 1.0` | constraint_note（退化原因 + 除零保护两侧一致说明） |

### 复合维度映射

本 group 无耦合维度，所有路由维度独立取值。`totalNum`（tensor 元素总数）与 `beta1_power`（值依赖路由标量）互不约束——任一 totalNum 取值均可与任一 beta1_power 取值自由组合。

---

## Group: ub_bound_multi_loop

### 触发条件（tiling 源码）

| 条件 | tiling 源码位置 | 说明 |
|------|----------------|------|
| `totalNum > 0` | tiling_arch35.cpp:190 取反 | 未进入空 tensor 分支 |
| `ubFactor <= blockFactor` | tiling_arch35.cpp:210-212（C13）不成立 | 每核元素数达到/超过 UB 单轮容量，ubFactor 保持 UB 上限 3520 不被钳位 |
| `ubFactor <= blockFactor`（不 clamp） | tiling_arch35.cpp:210-212 | 本 group 的**充要**路由条件：ubFactor 保持 UB 上限 3520 |
| `loopCount > 1`（仅 totalNum>=253441） | kernel.h:234-240（C23） | 每核多轮 UB 循环，末轮 `currentNum = blockLength_ - ubLength_ * i` 为尾块。**注**：灰区 totalNum ∈ [252865,253440] 满足本 group 路由条件但 loopCount==1 |
| `denom != 0.0`（T4K1） | kernel.h:115-118（C19） | 正常 lr_t 计算 |
| `denom == 0.0`（T4K2） | kernel.h:115-118（C19） | 除零保护触发，denom 被替换为 1.0 |

### 内部变量 → params 等价推导

| 内部变量条件 | 计算链 | 等价 params 条件 | 写入位置 |
|-------------|--------|-----------------|---------|
| `ubFactor <= blockFactor` ∧ `loopCount > 1` | `loopCount = CeilDiv(blockLength_, ubLength_)`（kernel.h:234），非尾核 `blockLength_ = blockFactor`（C17）、`ubLength_ = ubFactor = 3520`。`loopCount > 1` → `blockFactor > 3520` → blockFactor 为 8 的倍数故 `blockFactor >= 3528` → `CeilDiv(totalNum,72) >= 3521` → `totalNum >= 3520 × 72 + 1` | `totalNum >= 253441` | per_dtype.float32.totalNum（取值下界 253441） |
| `ubFactor <= blockFactor` ∧ `loopCount > 1` | 同上 | `totalNum >= 253441` | constraint_note（路由阈值文字） |
| （上界，非源码约束） | 上板时间预算：约 1000 条用例须在 4h 内跑完（单例均值 ≤14.4s）。多轮循环在 253441 元素即已触发，无需更大 shape | `totalNum <= 1000000` | per_dtype.float32.totalNum（取值上界 1000000）+ constraint_note |
| `denom != 0.0` | kernel.h:115（C19）: `1.0f - beta1_power != 0` → `beta1_power != 1.0`，与 value_domain `(0,1)` 取交集 | `beta1_power ∈ (0,1)` | per_dtype.float32.beta1_power（T4K1 取值 0.1/0.5/0.9） |
| `denom == 0.0` | kernel.h:115-118（C19）: `1.0f - beta1_power == 0` → `beta1_power == 1.0` | `beta1_power == 1.0` | per_dtype.float32.beta1_power（T4K2 退化取值 `{"value": 1.0}`） |
| `denom == 0.0` | 同上 | `beta1_power == 1.0` | constraint_note（退化原因 + 除零保护两侧一致说明） |

### 复合维度映射

本 group 无耦合维度，所有路由维度独立取值。

---

## 全 group 共用：Adam 控制标量的取值钉死依据

| param | 取值 | 依据 | 写入位置 |
|-------|------|------|---------|
| `beta1_power` | T*K1: 0.1/0.5/0.9；T*K2: 1.0 | 路由维度（C19）。**唯一允许取 1.0 的控制标量**：kernel.h:115-118 有显式 `denom==0.0f → denom=1.0f` 除零保护，golden_plugin.py:40-43 复刻同样保护，两侧一致不会假失败 | per_dtype.float32.beta1_power |
| `beta2_power` | 0.999 | operator_model value_domain `(0,1)`。**绝不可 >1**（`sqrt(1-beta2_power)` 负底数开方 → NaN，C20 / kernel.h:119）；**也不可 =1**（lr_t 恒 0，不崩但无信息量） | per_dtype.float32.beta2_power |
| `lr` | 0.001 | operator_model value_domain `lr > 0`（proto.h:30） | per_dtype.float32.lr |
| `beta1` | 0.9 | operator_model value_domain `(0,1)`（proto.h:31） | per_dtype.float32.beta1 |
| `beta2` | 0.999 | operator_model value_domain `(0,1)`（proto.h:32） | per_dtype.float32.beta2 |
| `epsilon` | 1e-08 | operator_model value_domain `epsilon > 0`（proto.h:34）。**不可 =0**：C25 / kernel.h:282-286 中 `epsilon` 加在 `sqrt(vhat_t)` 之后，`epsilon=0 ∧ vhat_t=0` 时产生除零 | per_dtype.float32.epsilon |

> 这 6 个标量（除 beta1_power 外）虽不出现在任何 path condition 中、也不影响 tensor 空间，按 03-param-derivation.md 步骤 1b 规则 3 本应「不纳入、由下游 case-mapper 注入默认值」。此处**显式钉死为固定值**，是为规避本算子族的高危坑：若下游对其套用含负值/极值的通用 data_range，golden 侧会出现负底数开方或除零，与 kernel 的诚实 NaN 不一致，造成假失败。固定值不产生组合爆炸（每个 `{"value": v}` 仅 1 个取值）。

---

## constraint_note 校验

逐行核验 3 个 group 的 constraint_note，其中出现的全部数值与条件均可在上表「写入位置 = constraint_note」的行中找到对应：

| group | constraint_note 中的数值/条件 | 对应等价推导行 | 结论 |
|-------|---------------------------|--------------|------|
| empty_tensor | `totalNum` 恒为 0 | `totalNum == 0` ← C5 | ✅ 无中间变量残留 |
| ub_clamp_single_tile | `totalNum ∈ [1, 252864]` | `totalNum >= 1`；`totalNum <= 252864` ← L202/L205-206/L210-212 | ✅ |
| ub_clamp_single_tile | `beta1_power` T3K1 ∈ (0,1) / T3K2 = 1.0 | `beta1_power != 1.0` / `== 1.0` ← C19 | ✅ |
| ub_bound_multi_loop | `totalNum ∈ [252865, 1000000]` | `totalNum >= 252865` ← 不 clamp 充要条件（tiling_arch35.cpp:210-212）；其中 `>= 253441` 才 loopCount>1 ← C23/C17；`<= 1000000` ← 时间预算 | ✅ |
| ub_bound_multi_loop | `beta1_power` T4K1 ∈ (0,1) / T4K2 = 1.0 | `beta1_power != 1.0` / `== 1.0` ← C19 | ✅ |

全部 constraint_note 的**路由阈值**均已等价替换为 param 维度名（`totalNum` / `beta1_power` / …）与具体数值。**例外（有意保留）**：`ub_bound_multi_loop` 的 constraint_note 补充段落中显式出现 `ubFactor` / `blockFactor` / `loopCount` / `clamp` 等内部变量名——这是主 Agent 为说明灰区边界（252865/253440）的白盒来源而刻意保留的解释性文字，不参与 params 求解，不影响 gen_cases 语义（`ubFactor` / `blockFactor` / `denom` / `maxElemsByUb` / `alignElems` / `blockLength_` / `ubLength_` / `loopCount` 均已在本报告完成等价替换）。

---

## dead 路径的等价推导（不纳入 group，此处存档）

| path | 内部变量条件 | 计算链 | 判定 |
|------|-------------|--------|------|
| T2K1 / T2K2 | `ubFactor <= 0` | tiling_arch35.cpp:205-206：`maxElemsByUb = FloorDiv(253952, 72) = 3527`；`ubFactor = FloorAlign(3527, 8) = 3520 > 0` | **恒不成立 → dead**。L207 的兜底分支 `if (ubFactor <= 0) { ubFactor = alignElems; }`（C12）在本平台不可达 |

该兜底分支仅在 `ubSize < 72 × 8 = 576 B` 的平台上才可能进入；而 C3（tiling_arch35.cpp:77）已拦截 `ubSize == 0`，其余任何合法昇腾平台的 UB 均远大于 576 B。故 T2 分支属于跨平台防御性代码，在 ASCEND950/DAV_3510 上无法用任何合法输入触发。
