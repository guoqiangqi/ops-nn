# Code Review 报告：matmul 9201/9202 与 3510 代码归一

## 一、变更概述

本次 PR 包含两个仓库的配套修改，目标是让 Ascend 9201/9202 芯片复用 3510（Ascend 950 系列）的 matmul 算子代码，同时修复适配过程中发现的多项精度问题。

**影响范围**：mat_mul_v3 / batch_mat_mul_v3 / fused_mat_mul / quant_batch_matmul_v3 四个算子族的 streamK 路径。

---

## 二、ops-nn 仓库修改（3 个提交，96 个文件）

### 提交 1：`ef0ccd883` 归一基础（来自 PR#11590）

#### 2.1 tilingData 扩展

| 文件 | 改动 |
|---|---|
| `mat_mul_tiling_data.h` | 新增 `splitM`、`aswWindowLen` 字段，9201/9202 与 3510 共用 tilingData 结构 |
| `mat_mul_v3_tiling_helper.h` | `IsMatMulTiling` 等函数增加 `npuArch` 参数，支持按架构分发 |
| `matmul_v3_basic_streamk_tiling.h` | 新增 `DoSkOpTiling` 成员函数，将 SK tiling 逻辑从内联代码抽取为函数分发（Default / Dav9201 两条路径） |

#### 2.2 kernel 侧架构守护扩展

约 20 个文件的 `#if __NPU_ARCH__ == 3510` 扩展为 `== 3510 || == 9201`，涉及：

| 目录 | 文件数 | 典型内容 |
|---|---|---|
| `common/cmct/epilogue/` | 7 | BlockEpilogue 系列模板（fixpipe / elementwise / cv / rotate_quant 等） |
| `common/cmct/utils/` | 4 | tensor_utils / fill_utils / arch 等 |
| `common/cmct/tile/` | 1 | copy_out_split_m_with_params |
| `mat_mul_v3/op_kernel/` | 12 | deterministic_splitk / al1_full_load / fixpipe / streamk 等 |
| 其他算子 | 若干 | gemm_v3 / matmul_emu_split_weight / transpose_batch_mat_mul 等 |

#### 2.3 tiling 策略注册

| 文件 | 改动 |
|---|---|
| `matmul_v3_tiling_strategy.h` | 9201/9202 优先级列表新增 `BASIC_STREAM_K`（复用 3510 的策略） |
| `batch_matmul_v3_tiling_strategy.h` | 9201/9202 新增 `BATCH_STREAM_K` 策略（但**不含** streamK，9201 上 batch 走 basic 路径） |
| `fusedmatmul_builtin_tiling_strategy.h` | 9201/9202 新增 fused_mat_mul 策略 |

#### 2.4 新增 960dt/960pr 配置

为 mat_mul_v3 / batch_mat_mul_v3 / fused_mat_mul 添加 `ascend960dt` / `ascend960pr` 的 `binary.json`（预编译数据流配置）和 `simplified_key.ini`。

---

### 提交 2：`e2b95991f` fusedMatMul 适配

| 文件 | 改动 |
|---|---|
| `fused_mat_mul_tilingkey.h` | 新增 9201/9202 段的模板实例化列表（`MIX_AIC_1_1`） |
| `fused_mat_mul.cpp` | kernel 分发增加 9201 分支 |
| `fusedmatmul_*_tiling.cpp` 系列 | 各策略注册 9201/9202 |

---

### 提交 3：`882ae7873` 精度修复 + 回退 + 补注册

#### 3.1 streamK workspace 对齐修复（精度问题 root cause 之一）

**问题**：fixpipe 1v2 模式下，workspace 槽位按 `baseM×baseN` 计算，但 AIC 写入的行步长按 32 元素对齐（`CeilAlign(shapeN, 32)`），导致 partial 越界踩邻槽 + `srcGap` 变负数。

**修复**：四处几何统一为 `baseM × align32(baseN)`：

| 侧 | 文件 | 改动 |
|---|---|---|
| tiling 申请 | `matmul_v3_basic_streamk_tiling.cpp:435` | `aicNum × baseM × CeilAlign(baseN, 32) × FP32` |
| tiling 申请 | `batch_matmul_v3_basic_streamk_tiling.cpp:146` | 同上 |
| tiling 申请 | `qbmm_streamk_tiling.cpp:1206` | `aicNum × baseM × CeilAlign(baseN, 32) × L0C` |
| cmct AIC 写 | `kernel_matmul_streamk.h:406` | `baseM × alignedBaseN` |
| cmct AIV 读 | `block_epilogue_streamk.h:314/:330` | `baseM_ × alignBaseN_` |
| cmct AIV 读 | `block_epilogue_streamk_fusion.h:350` | 同上 |

#### 3.2 fused_mat_mul 9201 模板重复定义修复

**问题**：`fused_mat_mul_tilingkey.h:61` 的 `#if !defined(__CCE_AICORE__) || (__NPU_ARCH__ == 3510)` 守护与 `:327` 的 9201/9202 专属段在 9201 设备编译时同时生效，模板被实例化两次。

**修复**：`:61` 回退为原始 `!defined(__CCE_AICORE__) || (__NPU_ARCH__ == 3510)`（不包含 9201），避免双重启用。

#### 3.3 qbmm 960dt/960pr 编译目标回退

**原因**：qbmm 的 blaze 依赖链（`block_mmad_qbmm_mx.h` → `PadMxKAL1` → `asc_get_vf_len()`）在 tensor_api 侧未就绪，且 qbmm 非本 PR 责任田。

**回退内容**：

| 文件 | 改动 |
|---|---|
| `quant_batch_matmul_inplace_add/CMakeLists.txt` | 删除 `COMPUTE_UNITS ascend960dt` 编译目标 |
| `quant_batch_matmul_v3/CMakeLists.txt` | 删除 `COMPUTE_UNITS ascend960dt ascend960pr` |
| `config/ascend960dt/pr/quant_batch_matmul_v3_binary.json` | 整文件删除（12417 行 ×2） |
| `quant_batch_matmul_v3_apt_tiling_key.h` | 4 处 9201 守护回退为 `== 3510` |
| `quant_batch_matmul_v3.cpp` | 2 处 9201 守护回退为 `== 3510` |

#### 3.4 batch iterbatch 补齐 9201 TENSOR_LEVEL 注册

**问题**：batch 的 iterbatch 模板在 9201 段只注册了 `BASIC_LEVEL`，TENSOR_LEVEL 用例（如 `(210,45,43)×(240,43,145)` 的 tilingKey 258）报 `kernel register failed`。

**修复**：`batch_mat_mul_v3_tiling_key.h:133` 的 API_LEVEL 扩展为 `{BASIC_LEVEL, TENSOR_LEVEL}`。

#### 3.5 arch.h L0C_SIZE 消费点改用 CANN 宏

| 文件 | 改动 |
|---|---|
| `arch.h:29` | 删除 `|| __NPU_ARCH__ == 9201`（3510 守护保留原样） |
| `block_mmad_builder.h:229` | `L0C_SIZE` → `AscendC::TOTAL_L0C_SIZE` |
| `block_mmad_utils.h:223` | 同上 |

#### 3.6 死代码注释清理

删除 3 处 9201/9202 归一开发中的废弃方案注释（`matmul_v3_basic_streamk_tiling.cpp:443-451`、`matmul_v3_basic_aswt_tiling.cpp:335-350/:374-377`、`matmul_v3_base_tiling_advanced.h:101-103`）。

#### 3.7 非责任田回退

`quant_batch_matmul_v4_tiling_def.h` 和 `weight_quant_batch_matmul_v2` 的 3 个文件回退到 upstream 原状（去掉 9201 守护扩展，减小 diff）。

---

## 三、ops-tensor 仓库修改（1 个提交，19 个文件）

### 3.1 preAllocation 特性放开（验证目的）

| 文件 | 改动 |
|---|---|
| `tile_trait.h` | 定义 `CopyGM2L1TraitPreAllocation` trait（`gm_to_l1_trait{true}`，走 `asc::te::` 现代命名空间） |
| 5 个 `block_mmad_*.h` | 7 处 `make_copy` 切换到 preAllocation trait 版本 |
| `copy_gm_to_l1.h` | 9201 分支调用 `asc_copy_gm2l1_nd2nz(..., pre_allocation)`，cache 参数改用 `asc_load_l2_cache_mode` 枚举 |
| `copy_gm_to_l1.h` | 3 处 `if constexpr` 改为 `#if` 预处理条件（修复 host/UT 编译下宏未定义的错误） |

### 3.2 tile/block 聚合头守护简化

4 处 `== 3510` 守护统一简化为 `defined(__NPU_ARCH__)`（后续架构均经聚合头引入，宏隔离无实际作用）。

### 3.3 ASW 滑窗 windowLen 参数化

| 文件 | 改动 |
|---|---|
| `block_scheduler_matmul_streamk.h` | Params 新增 `windowLen` 字段，`mainWindow = min(windowLen_, mBlockNums_)` |
| `block_scheduler_matmul_basic.h` | 同上（basic 路径的调度参数化） |
| `block_epilogue_matmul_streamk.h` | Init 新增 `windowLen` 参数，`MAIN_WINDOW=4` 常量替换为 `min(windowLen_, mCnt_)` |
| `block_epilogue_qbmm_pertensor_streamk.h` | 同上 |
| 3 个 kernel 的 AIV 分支 | 透传 `params.schParams.windowLen` |

**修复的精度问题**：scheduler 正映射与 epilogue 逆映射使用不同窗口长度时（如 36 核 `√36=6` vs 硬编码 4），AIV 把 partial 写到错误的输出 tile。

### 3.4 streamK workspace 对齐（与 ops-nn 侧配套）

| 文件 | 改动 |
|---|---|
| 3 个 `kernel_*_streamk.h` | AIC 写偏移改用 `baseM × CeilAlign(baseN, BLOCK_BYTE_SIZE)` |
| 2 个 `block_epilogue_*_streamk.h` | AIV 读偏移 / srcGap / gmLayout 改用 `baseM_ × alignBaseN_` |

### 3.5 sync.h 参数化

`NotifyVector`/`WaitForVector` 移除 `NpuArch` 模板参数，mix CV1V2 双 flag 同步改由 `#if` 守卫。

---

## 四、修改的四层几何契约（正确性关键）

streamK workspace 的正确性依赖以下四处使用**同一组值**：

```
tiling 申请量 = aicNum × baseM × align32(baseN) × 4B
AIC 写偏移   =          baseM × align32(baseN)  （每个 partial 的步长）
AIV 读偏移   = kCnt   × baseM × align32(baseN)  （partial 组的基地址）
AIV srcGap   =          baseM × align32(baseN)  − burstLen
```

任何一处不一致都会导致 partial 越界或 srcGap 变负。

---

## 五、windowLen 正逆映射契约

AIC 侧 scheduler 的 tile 正向映射和 AIV 侧 epilogue 的逆向还原**必须使用同一个 windowLen**：

```
Scheduler（正映射）: min(windowLen_, mBlockNums_) → tile → core
Epilogue（逆映射）:  min(windowLen_, mCnt_)      → core → tile → 输出
```

如果两侧不一致（如 scheduler 用 6、epilogue 用 4），AIV 会把 partial 写到错误的输出 tile，精度随核数变化。

---

## 六、各架构影响评估

| 架构 | streamK | basic/ASW | iterbatch | 预期行为 |
|---|---|---|---|---|
| 3510 | 行为不变（baseM×baseN 与 256×256 在 baseM=baseN=256 时逐位相等） | 行为不变 | 行为不变 | 无回归 |
| 9201/9202 | 新增支持（复用 3510 代码 + 归一守护） | 新增支持 | TENSOR_LEVEL 补齐 | 新增功能 |
| host/UT | `#if` 预处理移除代码块，编译通过 | 同上 | 同上 | 编译兼容 |
| qbmm | 960dt/pr 编译目标已回退，不影响现有路径 | 不涉及 | 不涉及 | 无变化 |

---

## 七、已知遗留与风险

| 项目 | 状态 | 说明 |
|---|---|---|
| qbmm 960dt/pr 回退 | 待恢复 | tensor_api 升级到含 `pre_allocation` 的版本后可恢复（6 个文件的回退点已记录） |
| preAllocation 编译验证 | 进行中 | 依赖 submodule 指针更新到 master（含 `pre_allocation` API） |
| 1v2 iterbatch 模板 | 待补 | 9201 段缺 1V2 变体（歪 N + TENSOR iterbatch），待确认 MIX 配比后补 |
| cmct MAIN_WINDOW | 自洽 | cmct 路径两侧均硬编码 4，内部一致；若未来参数化 cmct scheduler 需同步 epilogue |
