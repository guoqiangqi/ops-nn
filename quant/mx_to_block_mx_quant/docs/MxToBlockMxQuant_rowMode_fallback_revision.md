# MxToBlockMxQuant 算子 rowMode 兜底模板修订记录

> 本文档记录 MxToBlockMxQuant 算子「解放 -2 轴 64 整数倍限制」增量改造的设计与实现。
> 本次改造聚焦 host 侧 tiling 切分与 tilingKey 路由，kernel 入口仅做占位预留，兜底计算逻辑待后续迭代实现。

---

## 1. 修订概述

| 项目 | 内容 |
|------|------|
| 修订目标 | 解放输入 `x` 的 -2 轴必须为 64 整数倍的限制，新增 `rowMode=1`（`TPL_ROW_NOT_ALIGNED`）兜底切分模板，支持任意正整数 -2 轴 |
| 交付范围 | host 侧 tiling 切分（CheckShape 放宽 + DoTilingFallback 兜底分核 + TilingData/TilingParam 字段扩展 + SetTilingKeyParam 动态路由）+ kernel 兜底计算完整实现（独立 class `MxToBlockMxQuantFallback`：CopyIn pad / Compute 复用原 VF / CopyOut 含 scale2 交织） |
| 未交付 | 无（场景 C 迭代已交付完整 kernel 计算逻辑）；待办：编译验证 + 精度/性能测试 |
| 修订日期 | 2026-07-02 |
| 影响平台 | Ascend950DT（A5 / 351x / Regbase） |
| 编程模型 | A5 Regbase（SIMD + SIMT） |
| 修订类型 | 存量算子增量改造（向后兼容） |

---

## 2. 背景与动机

### 2.1 原限制

原 MxToBlockMxQuant 算子在 `CheckShape` 中强制要求输入 `x` 的 -2 轴（记为 `M`）必须满足 `M % 64 == 0`。该约束源于原切分模板（`rowMode=0`，`TPL_ROW_ALIGNED`）的设计：

- 原模板采用二维负载均衡切分（AutoTiling 风格），通过 `CalcAxisSize` 将 3D 输入 `[B, M, K]` 的前两维合并为 `rowNum = B * M`，再按 `rowTileNum × colTileNum` 在核间均匀分配。
- 该切分隐含假设 `M` 是基本块行数 `SPLIT_M=64` 的整数倍，否则尾行块处理会破坏 `rowNum` 合并后的线性寻址假设。

### 2.2 原模板适用场景

`rowMode=0` 模板适用于 `M % 64 == 0` 的场景，典型用例包括：
- 大模型权重量化场景下，权重矩阵行数通常为 64/128/256 等 64 倍数
- 注意力头维度对齐场景

### 2.3 引入兜底模板的动机

实际业务中存在 `M` 非 64 倍数的合法场景（如 `M=96`、`M=100` 等），原算子对此类输入直接报错拒绝，限制了可用性。本次改造新增 `rowMode=1` 兜底切分模板：

- **不跨 batch 切分**：每个 batch 独立 `CeilDiv(M, 64)`，尾行块（`M % 64 != 0` 时）单独成块，不与下一个 batch 的行合并，避免跨 batch 寻址复杂度。
- **保持原模板零改动**：`rowMode=0` 路径的 DoTiling、kernel 计算完全不变，兜底逻辑通过 `tilingKey` 路由隔离。

---

## 3. 变更点清单（逐文件）

### 3.1 `op_kernel/arch35/mx_to_block_mx_quant_tilingdata.h`

追加 7 个兜底模板专用字段（`int64_t` 类型），原字段顺序与语义不变。兜底模板**复用原 `batchNum`(=B) / `rowNum`(=单batch行数 M) / `colNum`(=K) / `rowBlockNumPerBatch`(=CeilDiv(M,64))** 表达输入尺寸（2D 输入 `batchNum=1`），`rowBlockNumPerBatch` 复用原同名字段（语义一致：单 batch 行块数），不再单设 `rowNumPerBatch`：

| 字段名 | 用途 |
|--------|------|
| `rowMode` | 行切分模式：`0=ALIGNED`（-2 轴 64 倍数）/ `1=NOT_ALIGNED`（兜底） |
| `colBlockNumPerBatch` | 单 batch 列方向基本块数 `= CeilDiv(K, SPLIT_N)` |
| `rowTailLenPerBatch` | 单 batch 行尾块行数（`M % 64 == 0` 时为 64） |
| `colTailLenPerBatch` | 单 batch 列尾块列数（`K % 512 == 0` 时为 512） |
| `totalBlockNum` | 总块数 `= B * rowBlockNumPerBatch * colBlockNumPerBatch`（不跨 batch） |
| `headCoreBlockNum` | 头核处理的块数（`floor(totalBlockNum/usedCoreNum)`，头核共 `usedCoreNum-1` 个） |
| `tailCoreBlockNum` | 尾核处理的块数（`totalBlockNum - headCoreBlockNum*(usedCoreNum-1)`，仅 1 个尾核，尾核恒为 1） |

### 3.2 `op_host/arch35/mx_to_block_mx_quant_tiling_arch35.h`

`MxToBlockMxQuantTilingParam` struct 追加与 device 侧同名的 10 个兜底字段（host 侧统一 `int64_t`），供 `DoTilingFallback` 中间存储与 `SetTilingData` 透传。

### 3.3 `op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp`（核心改动）

| 函数 | 改动内容 |
|------|---------|
| `CheckShape` | **删除** `secondLastDim % 64 == 0` 校验（原第 169-172 行）；保留 -1 轴偶数校验、rank 校验、scale shape 校验；新增 `secondLastDim > 0` 正数校验 |
| `DoTilingFallback`（新增） | 兜底切分主逻辑：独立从 `xShape` 取 `M/B/K`（不复用 `CalcAxisSize` 合并 `rowNum`），按基本块 `64×512` 切分，不跨 batch，former/tail 分核（前 `usedCoreNum-1` 个头核各处理 `floor(total/N)` 块，1 个尾核处理剩余） |
| `DoTiling` | 末尾追加 `tilingParam.rowMode = 0`（显式置位，供 `SetTilingKeyParam` 路由） |
| `SetTilingKeyParam` | 改为动态路由：`tilingKey = GET_TPL_TILING_KEY(mode)`，`mode = tilingParam.rowMode`（原为静态 `0`） |
| `SetTilingData` | 追加 10 个兜底字段填充（`rowMode=0` 时这些字段为默认 `0`，不影响原模板 kernel 消费） |
| `PrintTilingData` | 追加 10 个新字段的日志输出 |
| `Tiling4MxToBlockMxQuant` | 在 `GetPlatInfo` 之后插入 mode 判定分支：`MForMode = xShape[-2]`；`MForMode % 64 == 0` → `DoTiling`（原路径，零改动）；否则 → `DoTilingFallback` |

### 3.4 `op_kernel/mx_to_block_mx_quant.cpp`（场景 C 迭代更新）

kernel 入口 `mx_to_block_mx_quant<rowMode>` 按 `rowMode` 实例化不同 class（`rowMode==1` 不再占位 return，而是实例化独立兜底 class，K3=B）：

```cpp
if constexpr (rowMode == TPL_ROW_NOT_ALIGNED) {
    MxToBlockMxQuantFallback<DTYPE_X, DTYPE_Y> op;   // 独立兜底 class
    op.Init(x, mxScale, y, scale1, scale2, &tilingData);
    op.Process();
    AscendC::SetCtrlSpr<...>(oriOverflowMode);        // 3510 恢复溢出模式
    return;
}
// rowMode=0 原模板路径（完全不变）
MxToBlockMxQuant<DTYPE_X, DTYPE_Y, rowMode> op;
op.Init(x, mxScale, y, scale1, scale2, &tilingData);
op.Process();
```

- `rowMode==0`（`TPL_ROW_ALIGNED`）原模板路径**完全不变**
- `rowMode==1` 实例化 `MxToBlockMxQuantFallback`（定义于 `arch35/mx_to_block_mx_quant_fallback.h`），完整实现 CopyIn(pad)/Compute/CopyOut(含 scale2 交织)
- 兜底 class 的 Process 按 `blockId → (batch,rowBlock,colBlock)` 线性遍历，详见 §9 地址偏移示意图

### 3.5 未改动文件

| 文件 | 原因 |
|------|------|
| `op_kernel/arch35/mx_to_block_mx_quant.h` | kernel 类 `Init/Process/CopyIn/Compute/CopyOut` 不改；`rowMode=1` 二进制 `Process` 因入口 `return` 永不调用 |
| `op_kernel/arch35/mx_to_block_mx_quant_struct.h` | `TPL_ROW_ALIGNED/NOT_ALIGNED` 已声明 |
| `op_kernel/arch35/mx_to_block_mx_quant_common.h` | 常量定义不变 |
| `op_host/mx_to_block_mx_quant_def.cpp` | OpDef 不依赖 64 约束（CL-05） |
| `op_host/mx_to_block_mx_quant_infershape.cpp` | InferShape 用 `CeilDiv(.,32)`，不依赖 64 |
| `CMakeLists.txt` | 无新增源文件，`SUPPORT_TILING_DIR=arch35` 已配置 |

---

## 4. 兜底切分算法说明

### 4.1 基本块定义

| 参数 | 值 | 含义 |
|------|----|------|
| `SPLIT_M` | 64 | 行方向基本块大小 |
| `SPLIT_N` | 512 | 列方向基本块大小 |

### 4.2 不跨 batch 切分原则

- **3D 输入 `[B, M, K]`**：每个 batch 独立 `CeilDiv(M, 64)`。尾行块（`M % 64 != 0` 时行数为 `M - (CeilDiv(M,64)-1)*64`）单独成块，**不与下一个 batch 的行合并**。
- **2D 输入 `[M, K]`**：按 `batch=1` 处理，等价 `B=1`。

### 4.3 总基本块数

```
totalBlockNum = B × CeilDiv(M, 64) × CeilDiv(K, 512)
```

其中 `B` 为 batch 数（3D 取 `xShape[0]`，2D 取 `1`），`M = xShape[-2]`，`K = xShape[-1]`。

### 4.4 分核策略（former/tail，单尾核）

```
usedCoreNum = min(totalCoreNum, totalBlockNum)     // totalCoreNum 由 PlatformAscendC::GetCoreNumAiv 获取
headCoreBlockNum = totalBlockNum / usedCoreNum      // 每个头核块数（floor，前轻）
tailCoreBlockNum = totalBlockNum - headCoreBlockNum * (usedCoreNum - 1)  // 尾核块数（承担余数，恒 >= 1）
```

特点：**只有 1 个尾核**（`coreId == usedCoreNum - 1`），其余 `usedCoreNum - 1` 个为头核。尾核承担整除余数，故 `tailCoreBlockNum >= headCoreBlockNum`（前轻后重）。头核数量 `= usedCoreNum - 1` 由 kernel 推导，不下发 `headCoreNum` 字段。

### 4.5 coreId → blockId 映射公式

每个核根据 `GetBlockIdx()`（即 `coreId`）计算自己负责的 blockId 起止范围：

```
若 coreId < usedCoreNum - 1:                        // 头核（前 usedCoreNum-1 个）
    startBlockId = coreId * headCoreBlockNum
    blockCount   = headCoreBlockNum
否则:                                                // 尾核（仅 1 个，coreId == usedCoreNum-1）
    startBlockId = (usedCoreNum - 1) * headCoreBlockNum
    blockCount   = tailCoreBlockNum
```

blockId 再线性分解为 `(batchIdx, rowBlockIdx, colBlockIdx)`：

```
batchIdx    = blockId / (rowBlockNumPerBatch * colBlockNumPerBatch)
remainder   = blockId % (rowBlockNumPerBatch * colBlockNumPerBatch)
rowBlockIdx = remainder / colBlockNumPerBatch
colBlockIdx = remainder % colBlockNumPerBatch
```

### 4.6 mode 判定

```
M = xShape[-2]                          // 单 batch 行数（3D/2D 一致）
mode = (M % 64 == 0) ? 0 : 1            // 64 = BLOCK_SIZE(32) × 2
```

### 4.7 尾块长度公式

```
rowTailLenPerBatch = M - (CeilDiv(M, 64) - 1) * 64     // M%64==0 时为 64
colTailLenPerBatch = K - (CeilDiv(K, 512) - 1) * 512    // K%512==0 时为 512（同构原 colTailLen）
```

---

## 5. TilingData 字段映射表（Host → Device）

> 本次新增 7 个字段，另复用原 `rowBlockNumPerBatch`（单 batch 行块数，语义一致）。原字段映射不变。兜底模板复用原 `batchNum`(=B)/`rowNum`(=单batch行数M)/`colNum`(=K) 表达输入尺寸，2D 输入 `batchNum=1`。

| Host set 方法 / TilingParam 字段 | TilingData 字段 | 类型 | Device 读取状态 | 详设来源 |
|---------------|----------------|------|----------------|---------|
| `tilingParam.rowMode` | `tilingData.rowMode` | `int64_t` | ✅ 已消费（kernel 入口 `if constexpr` 路由） | V4 |
| `tilingParam.rowBlockNumPerBatch` | `tilingData.rowBlockNumPerBatch` | `int64_t` | ✅ 已实现（复用原字段） | V4 |
| `tilingParam.colBlockNumPerBatch` | `tilingData.colBlockNumPerBatch` | `int64_t` | ✅ 已实现（兜底 kernel） | V4 |
| `tilingParam.rowTailLenPerBatch` | `tilingData.rowTailLenPerBatch` | `int64_t` | ✅ 已实现（兜底 kernel） | V4 |
| `tilingParam.colTailLenPerBatch` | `tilingData.colTailLenPerBatch` | `int64_t` | ✅ 已实现（兜底 kernel） | V4 |
| `tilingParam.totalBlockNum` | `tilingData.totalBlockNum` | `int64_t` | ✅ 已实现（兜底 kernel） | V4 |
| `tilingParam.headCoreBlockNum` | `tilingData.headCoreBlockNum` | `int64_t` | ✅ 已实现（兜底 kernel） | V4 |
| `tilingParam.tailCoreBlockNum` | `tilingData.tailCoreBlockNum` | `int64_t` | ✅ 已实现（兜底 kernel） | V4 |

> 注意：兜底字段在 device 侧除 `rowMode` 外均标注「待实现」，因为本次 V6 只预留 kernel 入口分支，不实现兜底 `Process`。字段仍需正确下发，供后续迭代消费。

---

## 6. rowMode 路由与 tilingKey

### 6.1 tilingKey 生成

```cpp
uint64_t mode = static_cast<uint64_t>(tilingParam.rowMode);  // 0 或 1
int64_t tilingKey = GET_TPL_TILING_KEY(mode);
context->SetTilingKey(tilingKey);
```

### 6.2 模板常量

| 常量 | 值 | 定义位置 |
|------|----|---------|
| `TPL_ROW_ALIGNED` | `0` | `op_kernel/arch35/mx_to_block_mx_quant_struct.h` |
| `TPL_ROW_NOT_ALIGNED` | `1` | 同上 |

### 6.3 二进制生成

DCS（Dynamic Compile System）根据 `mx_to_block_mx_quant_binary.json` 中的模板参数组合，为 `rowMode∈{0,1}` 分别生成独立二进制。`rowMode` 通过 `ASCENDC_TPL_UINT_DECL` 声明为 1-bit 模板参数（见 `struct.h` 第 26-28 行）。

---

## 7. 兼容性说明

### 7.1 rowMode=0 原模板完全不变

| 维度 | 兼容性 |
|------|--------|
| OpDef / InferShape | 完全不变（不依赖 64 约束） |
| CheckShape（除删除 64 校验外） | 其余校验（-1 轴偶数、rank、scale shape）完全保留 |
| DoTiling（原切分逻辑） | 完全不变；`M % 64 == 0` 时仍走此路径 |
| TilingData 字段（原 19 个） | 语义、顺序、类型完全不变 |
| kernel 计算（rowMode=0 二进制） | `Init/Process/CopyIn/Compute/CopyOut` 完全不变 |
| 兜底字段对原模板的影响 | `rowMode=0` 时兜底字段下发自定义值为 `0`，原模板 kernel 不消费这些字段，无副作用 |

### 7.2 向后兼容保证

对于原本满足 `M % 64 == 0` 的输入，本次改造**零行为变化**：
- `mode` 判定为 `0` → 走 `DoTiling`（原路径）
- `tilingKey` 路由到 `rowMode=0` 二进制（原二进制）
- kernel 入口 `if constexpr (rowMode == TPL_ROW_NOT_ALIGNED)` 在 `rowMode=0` 二进制中编译期被剔除，执行原 `op.Init/op.Process`

---

## 8. 当前状态与后续待办

### 8.1 已完成

- ✅ host 侧 `CheckShape` 放宽：删除 `-2轴 % 64` 校验
- ✅ host 侧 `DoTilingFallback` 兜底切分：基本块 `64×512`，不跨 batch，former/tail 分核（单尾核）
- ✅ host 侧 `SetTilingKeyParam` 动态路由：`GET_TPL_TILING_KEY(mode)`
- ✅ host 侧 `TilingData/TilingParam` 字段扩展：10 个兜底字段
- ✅ host 侧 `SetTilingData/PrintTilingData` 字段填充与日志补充
- ✅ kernel 入口 `rowMode==1` 兜底计算实现（场景 C 迭代交付）

### 8.2 已实现（场景 C 迭代）

- ✅ `op_kernel/arch35/mx_to_block_mx_quant_fallback.h`：独立兜底 class `MxToBlockMxQuantFallback<T, U>`
  - K1=A：尾块 CopyIn pad 到完整 `64×512`（mxscale/x 用 0 pad），Compute 完整复用原固定尺寸 VF 逻辑，CopyOut 只搬有效区域
  - K2=A：5 个 tensor 完整流水（x/mxscale/y/scale1/scale2），scale2 交织偏移按 `(batch,rowBlock,colBlock)` 推导
  - K3=B：独立 class，无 `rowMode` 模板参数，kernel 入口按 `rowMode` 实例化不同 class
- ✅ `op_kernel/mx_to_block_mx_quant.cpp`：入口 `rowMode==1` 分支替换为实例化兜底 class（保留 `SetCtrlSpr` 恢复）

### 8.3 警示（历史阶段保留）

> 本节为历史占位阶段的警示，自场景 C 迭代完成后，`rowMode=1` 兜底模板已具备完整计算能力。

---

## 9. 地址偏移示意图（场景 C 迭代新增）

### 9.1 示例：B=2, M=100, K=1024

`M=100` 非 64 倍数 → 走兜底模板（`rowMode=1`）。参数计算：

| 参数 | 计算 | 值 |
|------|------|----|
| `rowBlockNumPerBatch` | `CeilDiv(100, 64)` | 2（块0: 64 行，块1: 尾块 36 行） |
| `colBlockNumPerBatch` | `CeilDiv(1024, 512)` | 2 |
| `totalBlockNum` | `2 × 2 × 2` | 8 |
| `rowTailLenPerBatch` | `100 - (2-1)*64` | 36 |
| `colTailLenPerBatch` | `1024 - (2-1)*512` | 512（K 恰为 512 倍数，无尾列） |

假设 `totalCoreNum=32`，则 `usedCoreNum = min(32, 8) = 8`，`headCoreBlockNum = CeilDiv(8,8) = 1`，`tailCoreBlockNum = 8 - 1*(8-1) = 1`。即每个核恰好处理 1 个块。

### 9.2 blockId → (batch, rowBlock, colBlock) 映射表

`blocksPerBatch = rowBlockNumPerBatch × colBlockNumPerBatch = 2 × 2 = 4`。

| blockId | batch | rowBlock | colBlock | rowStart | colStart | curRowNum | curColNum | xGmOffset | mxScaleGmOffset | yGmOffset | scale1GmOffset | scale2GmOffset |
|---------|-------|----------|----------|----------|----------|-----------|-----------|-----------|-----------------|-----------|----------------|----------------|
| 0 | 0 | 0 | 0 | 0 | 0 | 64 | 512 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 1 | 0 | 512 | 64 | 512 | 256 | 16 | 512 | 16 | 1024 |
| 2 | 0 | 1 | 0 | 64 | 0 | **36**(尾行) | 512 | 32768 | 2048 | 65536 | 2048 | 2048 |
| 3 | 0 | 1 | 1 | 64 | 512 | **36**(尾行) | 512 | 33024 | 2064 | 66048 | 2064 | 3072 |
| 4 | 1 | 0 | 0 | 100 | 0 | 64 | 512 | 51200 | 3200 | 102400 | 3200 | 4096 |
| 5 | 1 | 0 | 1 | 100 | 512 | 64 | 512 | 51456 | 3216 | 102912 | 3216 | 5120 |
| 6 | 1 | 1 | 0 | 164 | 0 | **36**(尾行) | 512 | 83968 | 5248 | 167936 | 5248 | 6144 |
| 7 | 1 | 1 | 1 | 164 | 512 | **36**(尾行) | 512 | 84224 | 5264 | 168448 | 5264 | 7168 |

> 注：`colScaleNum = 1024/32 = 32`（mxscale 每行 32 个 E8M0）。`xGmOffset` 为 FP4 字节偏移（÷2）。
> scale2GmOffset 按 `batch*rowBlockNumPerBatch*2*colNum + rowBlock*2*colNum + colBlock*2*SPLIT_N` 计算（rowBlockNumPerBatch=2, colNum=1024, SPLIT_N=512）。

### 9.3 偏移公式（逐 tensor）

```
rowStart       = batch * rowNum_ + rowBlock * SPLIT_M     // rowNum_ = M = 100
colStart       = colBlock * SPLIT_N                       // = colBlock * 512

xGmOffset      = (rowStart * colNum_ + colStart) / 2      // FP4 0.5 byte
mxScaleGmOffset= rowStart * colScaleNum_ + colBlock * 16  // 16 = 512/32
yGmOffset      = rowStart * colNum_ + colStart            // FP8 1 byte
scale1GmOffset = rowStart * colScaleNum_ + colBlock * 16
```

### 9.4 scale2GmOffset 推导（难点）

**scale2 layout**（InferShape 推导）：`[B, CeilDiv(M,32), K, 2]`，最后维 `2` 为交织维。

**对照原 rowMode=0 公式严格等价分解**：

原模板（M%64==0，合并 rowNum=B*M 视角）总偏移：

```
scale2GmOffset_ + scale2Offset(内层)
= (coreRowIdx*rowNormalBlockNum + rowLoopIdx) * 2 * colNum
  + (coreColIdx*colNormalBlockNum + colLoopIdx) * 2 * SPLIT_N
```

令 `globalRowBlock` = 全局 64行块序号，`globalColBlock` = 全局 512列块序号：

```
= globalRowBlock * 2 * colNum + globalColBlock * 2 * SPLIT_N
```

兜底模板中：

```
globalRowBlock = batch * (M/64) + rowBlock    // M/64 = rowBlockNumPerBatch
globalColBlock = colBlock
```

代入展开：

```
scale2GmOffset = batch * rowBlockNumPerBatch * 2 * colNum
               + rowBlock * 2 * colNum
               + colBlock * 2 * SPLIT_N
```

> 注意：原模板 `2*colNum` 中的 `*2` 对应 scale2 的 dim3=2 交织维；`colBlock * 2 * SPLIT_N` 中的 `*2` 同样来自 dim3。`rowBlockNumPerBatch = CeilDiv(M,64)` 严格等于 M/64（当 M%64==0）；兜底模板用此字段保证 M%64!=0 时 batch stride 也正确。

**代入示例 blockId=2**（batch=0, rowBlock=1, colBlock=0，rowBlockNumPerBatch=2, colNum=1024）：

```
scale2GmOffset = 0 * 2 * 2 * 1024     // batch=0，贡献 0
               + 1 * 2 * 1024          // rowBlock=1，贡献 2048
               + 0 * 2 * 512            // colBlock=0，贡献 0
               = 2048                   // 与下表一致 ✓
```

**代入示例 blockId=1**（batch=0, rowBlock=0, colBlock=1）：

```
scale2GmOffset = 0 * 2 * 2 * 1024
               + 0 * 2 * 1024
               + 1 * 2 * 512            // colBlock=1，贡献 1024
               = 1024                   // 与下表一致 ✓
```

### 9.5 尾行块（rowBlock=1, curRowNum=36）的 pad 处理

以 blockId=2 为例（batch=0, rowBlock=1, curRowNum=36, curColNum=512）：

```
CopyIn:
  x     : DataCopyPad 搬入 36 行 × 256 字节，列方向 pad 到 512（rightPadding）
          UB 内 [36, 64) 行的 x 区域为 UB 残留脏数据（FP4=0 即数值 0，量化结果也为 0，安全）
  mxscale: DataCopyPad 搬入 36 行 × 32 字节
          显式 Duplicate<uint8_t>(0) 清零 [36, 64) 行的 mxscale 区域（关键！）
          mxscale=0 即 E8M0 指数 2^-127，ReduceMax 永远不会选中 pad 行，保证 maxScale 正确

Compute:
  按完整 64×512 块跑 VF 逻辑（loopNum=2, loopNumBlock=32 等常量不变）
  pad 行参与计算但结果无意义（mxscale=0 → scale=2^-127 → 量化结果≈0）

CopyOut:
  y      : 只搬出 curRowNum=36 行 × 512（不搬 pad 行）
  scale1 : 只搬出 36 行 × 32
  scale2 : 搬出 2 行 × 512（2 行来自 64 行块的两半 32 行组的 maxScale）
```

### 9.6 尾列块（colBlock 为最后一块，curColNum < 512）的处理

本示例 `K=1024 = 2×512` 无尾列块。若有尾列块（如 K=700），处理方式与尾行块对称：

```
CopyIn:
  x     : DataCopyPad 列方向 rightPadding 补齐到 512（xPad 计算）
  mxscale: scaleNum = CeilDiv(CeilDiv(curColNum,32),2)*2，scalePad 补齐到 UB 对齐

Compute:
  按完整 64×512 跑（pad 列的 mxscale/x 为 0，结果无意义）

CopyOut:
  只搬出 curColNum 列（y/scale1/scale2 的 DataCopyExtParams.blockLen = curColNum）
```

---

## 10. 设计决策记录（Stage 3 澄清结论摘要）

| 决策编号 | 决策内容 |
|---------|---------|
| **CL-01** | 本次仅交付 host tiling + kernel 入口预留，不实现兜底 kernel 计算 |
| **CL-02** | 兜底切分「不跨 batch」：每 batch 独立 `CeilDiv(M,64)`，尾行块单独成块，不与下 batch 合并 |
| **CL-03** | `totalBlockNum = B × CeilDiv(M,64) × CeilDiv(K,512)`，former/tail 分核（前 N-1 头核 + 1 尾核） |
| **CL-04** | kernel 入口 `rowMode==1` 分支为占位 `return`，不实现计算逻辑 |
| **CL-05** | OpDef/InferShape 不改（不依赖 64 约束） |
| **CL-06** | mode 判定用单 batch `M = xShape[-2]`（3D/2D 一致） |
| **CL-07** | `DoTilingFallback` 独立从 `xShape` 取 `M/B/K`，不复用 `CalcAxisSize` 合并的 `rowNum` |
| **CL-08** | `CMakeLists.txt` 不改（无新增源文件，arch35 tiling dir 已配置） |
| **CL-EXTRA** | 分核公式（former/tail 单尾核）：`headCoreBlockNum = total/usedCoreNum`，`tailCoreBlockNum = total - headCoreBlockNum*(usedCoreNum-1)`，仅 1 个尾核；头核数量 `usedCoreNum-1` 由 kernel 推导，不下发 |

---

## 附录：相关文件路径

| 文件 | 绝对路径 |
|------|---------|
| TilingData 结构 | `op_kernel/arch35/mx_to_block_mx_quant_tilingdata.h` |
| Host TilingParam + 主逻辑 | `op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp` |
| Host TilingParam 头 | `op_host/arch35/mx_to_block_mx_quant_tiling_arch35.h` |
| Kernel 入口 | `op_kernel/mx_to_block_mx_quant.cpp` |
| Kernel 类 | `op_kernel/arch35/mx_to_block_mx_quant.h` |
| 模板参数声明 | `op_kernel/arch35/mx_to_block_mx_quant_struct.h` |
| 构建配置 | `CMakeLists.txt` |
