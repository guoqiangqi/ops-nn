# Conv3DBackpropInputV2 arch35 蛇形走位设计文档

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | Conv3DBackpropInputV2 |
| 特性名称 | 蛇形走位（Serpentine Traversal） |
| 算子类别 | Convolution（卷积反向传播） |
| 支持数据类型 | fp16 / fp32 / bf16 / int8 / fp8 等 |
| **目标芯片** | Ascend950 (Ascend950DT / Ascend950PR) |
| **目标架构** | arch35 (DAV_3510, `__NPU_ARCH__ == 3510`) |

### 1.2 特性功能

蛇形走位是一种基本块遍历顺序优化策略。在多核并行计算 M×N 基本块矩阵时，通过奇偶行交替反向遍历最内层轴，使相邻基本块在空间上连续，提高 L1/L2 缓存命中率，减少重复数据搬运。

### 1.3 背景与动机

Conv3DBackpropInputV2 算子在 arch35 平台上采用基本块（Basic Block）策略进行多核切分。原始实现中，每个 AI Core 以固定步长（`blockNum`）线性遍历基本块索引 `basicBlockIdx`，通过 `CalBasicBlockIdx` 将线性索引拆解为 `dCoreIdx_`（Depth）、`mCoreIdx_`（M=hi×wi 空间维度）、`nCoreIdx_`（N=cin 通道维度）等多维索引。

**原始问题**：当遍历方向的最内层轴（N 或 M）跨"行"（外层轴）切换时，相邻两行起始位置存在跳变。例如 `LOOP_DMN`（d→m→n，N 最内层）中，`m=0` 行遍历完 `n=0..N-1` 后，`m=1` 行从 `n=0` 重新开始，N 方向的 B 矩阵（filter）数据访问存在跳变，L1 缓存中已加载的 B 矩阵数据无法被相邻行复用。

**优化思路**：参考 `dual_level_quant_batch_matmul` 算子 arch35 实现中的蛇形走位策略（`dual_level_quant_batch_matmul_block.h:169`），在 `CalBasicBlockIdx` 拆解索引后，根据外层轴的奇偶性翻转最内层轴，形成蛇形路径，使相邻行的最内层轴访问连续。

---

## 2. 架构设计

### 2.1 涉及模块

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_host (Tiling)** | 计算蛇形走位启用条件，设置 `enableSerpentine` 标志到 TilingData | `conv3d_backprop_input_v2_inner_product_tiling.cpp`、`conv3d_backprop_input_v2_kernel_split_tiling.cpp`、`conv3d_backprop_input_v2_common.h` |
| **op_kernel** | 读取 `enableSerpentine` 标志，在基本块索引拆解后应用蛇形翻转 | `conv3d_dx_rowc_block.h`、`conv3d_dx_kernel_split_block.h`、`conv3d_backprop_input_v2_tiling_data.h` |

### 2.2 数据流

```
Host 侧 Tiling
  │
  ├── CheckSerpentineEnable(coreParams)
  │     └── 判断 mCnt >= 2 且 nCnt >= 2
  │
  ├── tilingRunInfo_.enableSerpentineFlag = true/false
  │
  └── dxt.enableSerpentine = enableSerpentineFlag  (写入 TilingData)
        │
        ▼
Kernel 侧执行
  ├── InitTilingData: enableSerpentine_ = tiling->enableSerpentine
  │
  ├── CalBasicBlockIdx(basicBlockIdx)
  │     ├── 拆解 dCoreIdx_, mCoreIdx_, nCoreIdx_ (按 loopDirect_)
  │     └── ApplySerpentineTraversal()  ← 蛇形翻转
  │
  └── CalBasicBlockOffset / IterateAll  (基于翻转后的实际位置索引计算偏移)
```

---

## 3. 实现方案

### 3.1 TilingData 结构体变更

**文件位置**：`op_kernel/arch35/conv3d_backprop_input_v2/conv3d_backprop_input_v2_tiling_data.h`

在 `TConv3DInputV2Tiling` 结构体末尾新增字段：

```cpp
struct TConv3DInputV2Tiling {
    // ... 原有字段 ...
    uint64_t dkHkWk = 1;
    uint64_t hkWk = 1;
    uint8_t enableSerpentine = 0;  // 新增：蛇形走位使能标志
};
```

> **对齐说明**：`enableSerpentine` 为 `uint8_t`，置于 `uint64_t hkWk` 之后。编译器自动填充 7 字节 padding 保证结构体 8 字节对齐，`Conv3DBackpropInputV2TilingData` 总大小仍为 8 的倍数，满足 `PostTiling` 中的对齐校验。

### 3.2 Host 侧 Tiling 实现

#### 3.2.1 TilingRunInfo 新增标志

**文件位置**：`op_host/op_tiling/arch35/conv3d_backprop_input_v2_common.h`

```cpp
struct TilingRunInfo {
    // ... 原有字段 ...
    bool enableSplitK = false;
    bool useUbAccumForSplitK = false;
    bool enableSerpentineFlag = false;  // 新增
};
```

#### 3.2.2 蛇形走位准入判断

**文件位置**：`op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp`

新增 `CheckSerpentineEnable` 方法：

```cpp
bool Conv3DDXV2InnerProductTiling::CheckSerpentineEnable(const CoreTilingParams& coreParams)
{
    // M/N方向均有多个基本块时启用蛇形走位，提高L1/L2缓存命中率
    uint64_t mCnt = Ops::Base::CeilDiv(tilingRunInfo_.mValue, coreParams.singleCoreM);
    uint64_t nCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(coreParams.singleCoreCin));
    return mCnt >= TWO && nCnt >= TWO;
}
```

**准入条件说明**：

| 条件 | 理由 |
|------|------|
| `mCnt >= 2` | M 方向至少 2 个基本块，蛇形翻转才有意义（单行无需蛇形） |
| `nCnt >= 2` | N 方向至少 2 个基本块，翻转最内层轴才有连续性收益 |

> `tilingRunInfo_.mValue` 在 inner_product 模板中为 `CeilAlign(hi×wi, m0)`，在 kernel_split 模板中为 `CeilAlign(splitHiWi, m0)`。由于 `singleCoreM` 是 `m0` 对齐的，`CeilDiv(mValue, singleCoreM)` 与 kernel 侧 `DivCeil(m, singleShapeM_)` 结果一致。

#### 3.2.3 启用标志设置

在 `SetTilingCondition` 中设置标志（inner_product 和 kernel_split 均需设置）：

**inner_product 模板** (`conv3d_backprop_input_v2_inner_product_tiling.cpp`)：

```cpp
void Conv3DDXV2InnerProductTiling::SetTilingCondition(...) {
    // ... 原有逻辑 ...
    tilingRunInfo_.enableSerpentineFlag = CheckSerpentineEnable(coreParams);
}
```

**kernel_split 模板** (`conv3d_backprop_input_v2_kernel_split_tiling.cpp`)：

```cpp
void Conv3DDXV2KernelSplitTiling::SetTilingCondition(const CoreTilingParams& coreParams, ...) {
    // ... 原有逻辑 ...
    tilingRunInfo_.enableSerpentineFlag = CheckSerpentineEnable(coreParams);
}
```

#### 3.2.4 TilingData 写入

在 `SetCommonTilingData` 中（两个模板共用的基类方法）：

```cpp
dxt.enableSerpentine = tilingRunInfo_.enableSerpentineFlag;
```

> **知识库 Tiling 兼容**：从知识库获取的 Tiling（`isGetTilingFromRepo = true`）不经过 `SetTilingCondition`，`enableSerpentineFlag` 保持默认 `false`，`TranslateTilingData` 不设置 `enableSerpentine`（tunerTiling 无此字段），保持默认 `0`。即知识库 Tiling 不启用蛇形走位，向后兼容。

### 3.3 Kernel 侧实现

#### 3.3.1 新增成员变量

**文件位置**：`op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h`

在 `Conv3dDxOswBlock` 类的 protected 区域新增：

```cpp
uint8_t enableSerpentine_ = 0;
```

#### 3.3.2 InitTilingData 读取标志

**Conv3dDxOswBlock**（inner_product 模板基类）：

```cpp
this->enableSerpentine_ = this->tiling_->enableSerpentine;
```

**Conv3dDxKsBlock**（kernel_split 模板，继承自 Conv3dDxOswBlock）：

```cpp
this->enableSerpentine_ = this->tiling_->enableSerpentine;
```

#### 3.3.3 蛇形走位核心算法

**文件位置**：`op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h`

新增 `ApplySerpentineTraversal` 方法，在 `CalBasicBlockIdx` 末尾调用：

```cpp
__aicore__ inline void ApplySerpentineTraversal()
{
    if (!this->enableSerpentine_) {
        return;
    }
    if (this->loopDirect_ == LOOP_DMN) {
        // d→m→n, N最内层: M奇数行翻转N
        if (this->mCoreIdx_ & 1) {
            this->nCoreIdx_ = this->nCnt_ - 1 - this->nCoreIdx_;
        }
    } else if (this->loopDirect_ == LOOP_DNM) {
        // d→n→m, M最内层: N奇数列翻转M
        if (this->nCoreIdx_ & 1) {
            this->mCoreIdx_ = this->mCnt_ - 1 - this->mCoreIdx_;
        }
    } else if (this->loopDirect_ == LOOP_MDN) {
        // m→d→n, N最内层: D奇数翻转N
        if (this->dCoreIdx_ & 1) {
            this->nCoreIdx_ = this->nCnt_ - 1 - this->nCoreIdx_;
        }
    }
}
```

**遍历方向与蛇形规则映射表**：

| loopDirect_ | 遍历顺序 | 最内层轴 | 外层判据 | 翻转轴 | 缓存复用目标 |
|------------|---------|---------|---------|-------|------------|
| `LOOP_DMN` (1) | d→m→n | N | mCoreIdx_ 奇偶 | N | B矩阵(filter) L1缓存 |
| `LOOP_DNM` (2) | d→n→m | M | nCoreIdx_ 奇偶 | M | A矩阵(dedy) L1缓存 |
| `LOOP_MDN` (3) | m→d→n | N | dCoreIdx_ 奇偶 | N | B矩阵(filter) L1缓存 |

#### 3.3.4 CalBasicBlockIdx 调用点

**Conv3dDxOswBlock::CalBasicBlockIdx**（inner_product 模板，影响 inner_product 和 kernel_split HW）：

```cpp
__aicore__ inline void CalBasicBlockIdx(uint64_t basicBlockIdx)
{
    // ... 索引拆解逻辑 ...
    this->ApplySerpentineTraversal();  // 末尾调用
}
```

**Conv3dDxKsBlock::CalBasicBlockIdx**（kernel_split 模板 override）：

```cpp
__aicore__ inline void CalBasicBlockIdx(uint64_t basicBlockIdx)
{
    // ... 索引拆解逻辑（含 kSCoreIdx_ 处理）...
    this->groupCoreIdx_ = 0;
    this->ApplySerpentineTraversal();  // 末尾调用
}
```

### 3.4 蛇形走位示意图

以 `LOOP_DMN`（d→m→n，N 最内层）为例，`mCnt=4, nCnt=4`：

```
原始遍历顺序:                    蛇形遍历顺序:
  m\n  0   1   2   3              m\n  0   1   2   3
   0   0→  1→  2→  3→             0   0→  1→  2→  3→
   1   4→  5→  6→  7→             1   7←  6←  5←  4←
   2   8→  9→ 10→ 11→             2   8→  9→ 10→ 11→
   3  12→ 13→ 14→ 15→             3  15← 14← 13← 12←

N方向跳变: 3→4 (n: 3→0)         N方向连续: 3→4 (n: 3→3)
```

蛇形走位后，`m=0` 行末尾 `n=3` 与 `m=1` 行起始 `n=3` 在 N 方向连续，B 矩阵 L1 缓存可直接复用。

---

## 4. 正确性分析

### 4.1 偏移计算不受影响

蛇形翻转仅改变 `mCoreIdx_`/`nCoreIdx_` 的**遍历顺序**，翻转后的值仍表示**实际空间位置**。所有偏移计算（`CalcBlockOffsetA/B/C`、`SetStartIdx`）基于实际位置索引，结果正确。

| 计算逻辑 | 依赖索引 | 蛇形影响 | 正确性 |
|---------|---------|---------|-------|
| `CalcBlockOffsetC`: `mOffsetC = mCoreIdx_ * singleCoreM` | mCoreIdx_ | 翻转后仍为实际位置 | ✅ 正确 |
| `CalcBlockOffsetB`: `offsetB_ = cinStrideB_ * nCoreIdx_ * singleCoreCin` | nCoreIdx_ | 翻转后仍为实际位置 | ✅ 正确 |
| `SetStartIdx`: `mCoreIdx_ * singleCoreM, nCoreIdx_ * singleCoreCin` | mCoreIdx_, nCoreIdx_ | 翻转后仍为实际位置 | ✅ 正确 |

### 4.2 尾块判断不受影响

尾块判断基于实际位置索引：

```cpp
mCoreUse = (this->mCoreIdx_ == (this->mCnt_ - 1)) ? this->mCoreTail_ : this->singleShapeM_;
```

翻转后 `mCoreIdx_` 仍表示实际位置，判断"是否为最后一个块"的结果不变。

### 4.3 FullLoad 判断不受影响

`CheckFullLoadEnable` 通过比较 `offsetB_` 与 `preOffsetB_` 判断 B 矩阵是否可全载。蛇形走位改变了 `offsetB_` 的变化模式，但判断逻辑是通用的（比较相邻轮次偏移），不依赖特定遍历顺序。实际上蛇形走位使相邻行 N 连续，`offsetB_` 变化更少，反而有利于全载判断。

### 4.4 Kernel Split H 场景安全性

`CalBasicBlockCoreForSplitH` 中 `mCoreIdx_` 用于 `kSTailMCnt_` 越界判断和尾块计算。蛇形翻转后 `mCoreIdx_` 仍为实际位置，这些判断结果正确。

此外，kernel split H 场景下 `loopDirect_` 通常为 `LOOP_DMN`（因 `hk/strideH > 1`），蛇形翻转的是 `nCoreIdx_`（基于 `mCoreIdx_` 奇偶），不改变 `mCoreIdx_` 本身，对 `ReCalcMInfo` 等依赖 `mCoreIdx_` 的逻辑无影响。

### 4.5 边界安全性

| 边界情况 | 蛇形行为 | 安全性 |
|---------|---------|-------|
| `mCnt_ == 1` | `mCoreIdx_` 恒为 0，`0 & 1 == 0`，不翻转 | ✅ 自动失效 |
| `nCnt_ == 1` | 翻转 `nCoreIdx_ = nCnt_-1-0 = 0`，不变 | ✅ 自动失效 |
| `enableSerpentine_ == 0` | `ApplySerpentineTraversal` 直接 return | ✅ 向后兼容 |

---

## 5. 修改文件清单

| 文件 | 修改内容 | 修改行数 |
|------|---------|---------|
| `op_kernel/arch35/.../conv3d_backprop_input_v2_tiling_data.h` | 新增 `enableSerpentine` 字段 | +1 |
| `op_kernel/arch35/.../conv3d_dx_rowc_block.h` | 新增 `enableSerpentine_` 成员、`ApplySerpentineTraversal` 方法、`InitTilingData` 读取、`CalBasicBlockIdx` 调用 | +23 |
| `op_kernel/arch35/.../conv3d_dx_kernel_split_block.h` | `InitTilingData` 读取标志、`CalBasicBlockIdx` 调用 | +2 |
| `op_host/op_tiling/arch35/conv3d_backprop_input_v2_common.h` | `TilingRunInfo` 新增 `enableSerpentineFlag` | +1 |
| `op_host/op_tiling/arch35/.../conv3d_backprop_input_v2_inner_product_tiling.h` | 声明 `CheckSerpentineEnable` | +1 |
| `op_host/op_tiling/arch35/.../conv3d_backprop_input_v2_inner_product_tiling.cpp` | 实现 `CheckSerpentineEnable`、`SetTilingCondition` 设置标志、`SetCommonTilingData` 写入、打印日志 | +14 |
| `op_host/op_tiling/arch35/.../conv3d_backprop_input_v2_kernel_split_tiling.cpp` | `SetTilingCondition` 设置标志、打印日志 | +4 |

**总计**：7 个文件，+46 行，-4 行

---

## 6. 性能预期

### 6.1 收益场景

| 场景 | 收益来源 | 预期收益 |
|------|---------|---------|
| M、N 方向均有多个基本块（mCnt≥2, nCnt≥2） | L1 缓存复用 B/A 矩阵数据，减少 MTE2 带宽压力 | MTE2 耗时降低 |
| `LOOP_DNM`（M 最内层）且 A 矩阵较大 | A 矩阵（dedy）L1 缓存复用 | MTE2 耗时显著降低 |
| `LOOP_DMN`/`LOOP_MDN`（N 最内层）且 B 矩阵非全载 | B 矩阵（filter）L1 缓存复用 | MTE2 耗时降低 |

### 6.2 无收益场景

| 场景 | 原因 |
|------|------|
| `mCnt < 2` 或 `nCnt < 2` | 蛇形不生效（准入条件拦截） |
| B 矩阵全载（`enableFullLoad=1`） | B 矩阵已在 L1 中，蛇形无额外收益 |
| 知识库 Tiling | 不启用蛇形（向后兼容） |

### 6.3 无性能退化

蛇形走位仅增加常数时间的索引翻转运算（几次比较和减法），不影响数据搬运和计算逻辑，不会导致性能退化。

---

## 7. 风险评估

### 7.1 兼容性风险

| 风险项 | 评估 | 应对 |
|-------|------|------|
| TilingData 结构体大小变化 | 新增 1 字节 + 7 字节 padding，总大小仍 8 字节对齐 | `PostTiling` 对齐校验通过 ✅ |
| 知识库 Tiling 不兼容 | tunerTiling 无 `enableSerpentine` 字段 | 默认值 0，不启用蛇形，向后兼容 ✅ |
| arch32 平台 | 蛇形仅在 arch35 代码路径中实现 | arch32 不受影响 ✅ |

### 7.2 精度风险

蛇形走位仅改变基本块遍历顺序，不改变计算逻辑和数据。每个基本块的计算结果与遍历顺序无关（累加顺序不变），**无精度风险**。

### 7.3 编译验证

| 验证项 | 结果 |
|-------|------|
| Host 侧编译（`ophost_nn_tiling_obj`） | ✅ 100% 编译通过 |
| Kernel binary 编译（`ascendc_bin_ascend950_conv3d_backprop_input_v2`） | ✅ 100% 编译通过 |

---

## 8. 修订记录

| 版本 | 日期 | 修改人 | 修改内容 |
|------|------|-------|---------|
| 1.0 | 2026-07-17 | - | 初始版本：实现 arch35 蛇形走位特性 |
