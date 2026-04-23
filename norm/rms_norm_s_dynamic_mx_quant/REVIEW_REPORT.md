# rms_norm_s_dynamic_mx_quant 算子 Quant 阶段代码检视报告

**检视对象**: `ops-nn_410/norm/rms_norm_s_dynamic_mx_quant`（新增算子）  
**对比基线**: `ops-nn_410/norm/rms_norm_dynamic_mx_quant`（已有算子）  
**检视日期**: 2026-04-09

---

## 一、问题总览

| 编号 | 优先级 | 类别 | 问题摘要 | 涉及文件 |
|------|--------|------|----------|----------|
| 1 | P0 | 功能缺陷 | round_mode 硬编码，用户属性无效 | full_load.h, tiling_arch35.h |
| 2 | P0 | 稳定性 | Tiling 无 UB 容量校验，大 shape 越界 | full_load_tiling.cpp, full_load.h |
| 3 | P0 | 精度 | quant 输入数据 pad 对齐不足（8 对齐 vs 需要 32 对齐） | full_load.h |
| 4 | P1 | 功能缺陷 | CopyOutMxScale blockLen 未 32B 对齐 | full_load.h |
| 5 | P1 | 精度 | rstd 无 INF/ZERO 保护，精度低于基线 | full_load.h |
| 6 | P1 | 精度 | norm 结果多余 fp32→DX→fp32→DX roundtrip | full_load.h |
| 7 | P1 | 设计确认 | per-head 独立 norm 语义需确认 | full_load.h |
| 8 | P2 | 规范 | workspace 16MB 分配但未使用 | full_load_tiling.cpp |
| 9 | P2 | 规范 | printf 替代 OP_LOG | full_load_tiling.cpp |

---

## 二、P0 问题详述

### 问题 1：round_mode 硬编码，用户属性完全无效

**文件**: `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h:1115`

**现状**:
```cpp
// MxQuantize() 中直接硬编码:
ComputeData<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
    srcAddr, halfScaleLocalAddr, outLocalAddr, totalCountInUB, loopNum);
```

无论用户通过属性 `round_mode` 设置 `"rint"` / `"round"` / `"floor"` 中的哪个值，kernel 始终使用 `CAST_RINT`。

此外，`RmsNormSDmqFullLoadTilingData` 中**缺少 `roundMode` 字段**（`tiling_arch35.h:21-37`），tiling 阶段虽然读取了 `round_mode` 属性（`base_tiling.cpp` 中可见 `scale_alg` 被读取），但 `round_mode` 既未解析也未传入 TilingData。

**基线对比** (`rms_norm_dynamic_mx_quant/op_kernel/arch35/rms_norm_dynamic_mx_quant_full_load.h:237-243`):
```cpp
if (tilingData_->roundMode == MODE_RINT) {
    ComputeMxQuantAndOutput<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(...);
} else if (tilingData_->roundMode == MODE_ROUND) {
    ComputeMxQuantAndOutput<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(...);
} else if (tilingData_->roundMode == MODE_FLOOR) {
    ComputeMxQuantAndOutput<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(...);
}
```

**修改建议**:
1. `tiling_arch35.h`: TilingData 增加 `int64_t roundMode` 字段
2. `full_load_tiling.cpp`: 解析 `round_mode` 属性并映射为 `MODE_RINT(4)/MODE_ROUND(0)/MODE_FLOOR(1)` 写入 TilingData
3. `full_load.h: MxQuantize()`: 按 `roundMode` 值分发到对应的 `ComputeData` 模板实例

---

### 问题 2：Tiling 无 UB 容量校验，大 shape 运行时越界

**文件**: `op_host/arch35/rms_norm_s_dynamic_mx_quant_full_load_tiling.cpp` 全文

**现状**:

tiling 阶段虽然通过 `TilingPrepare` 获取了 `ubSize`（`base_tiling.cpp:39`），但 `DoTiling()` 中**未读取 ubSize，未做任何 UB 容量计算**。

kernel Init（`full_load.h:212-256`）直接按 `headNum * headDimAligned` 分配所有 buffer，无任何容量保护：

```cpp
// full_load.h 中 buffer 分配（部分）:
uint64_t xBufSize = xBufElems * sizeof(DX);             // headNum * headDimAligned * 2B
uint64_t normedBufSize = normedBufElems * sizeof(float); // ≈ headNum * headDim * 4B
uint64_t xFp32BufSize = headDimAligned * sizeof(float);  // headDimAligned * 4B
// ... 加上 gamma、y、scale、maxExp、invScale、work 等 buffer
// 全部 InitBuffer 到 pipe 中，无容量检查
```

当 `headNum=128, headDim=128` 时，仅 `xBufSize`（双缓冲）+`normedBufSize` 就已超过 192KB（典型 UB 大小），必然越界。

**基线对比** (`rms_norm_dynamic_mx_quant/op_host/arch35/rms_norm_dynamic_mx_quant_full_load_tiling.cpp:59-82`):
```cpp
int64_t mUbFactorMax = (ubSize_ - gammaBetaUbSize - RESERVED_UB_SIZE - ...) / (...per-row cost...);
OP_CHECK_IF(mUbFactorMax < 1,
    OP_LOGE(..., "full_load_template out of ub[%ld].", ubSize_),
    return ge::GRAPH_FAILED);
int64_t mUbFactor = std::min(mPerTailCore, mUbFactorMax);
```

**修改建议**:
1. `full_load_tiling.cpp: SetTilingParams()` 中读取 `compileInfo->ubSize`
2. 根据所有 buffer 公式计算总 UB 占用，校验是否超限
3. 若超限，考虑两个方案：
   - 方案 A：引入 `mUbFactor`（每次处理多少 head），分批计算
   - 方案 B：返回 `GRAPH_FAILED` 并给出明确错误信息

---

### 问题 3：quant 输入 pad 对齐不足（8 对齐 vs 需要 32 对齐）

**文件**: `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h`

**现状**:

`quantRowFp32Aligned` 仅做了 8 对齐（`full_load.h:213`）：
```cpp
quantRowFp32Aligned = (quantRowLen + 7) / 8 * 8;  // 只对齐到 8 个 float
```

ComputeNorm 末尾 pad 逻辑（`full_load.h:691-704`）：
```cpp
if (quantRowLen % MX_BLOCK_SIZE != 0) {
    uint32_t padStart = quantRowLen;
    uint32_t padEnd = quantRowFp32Aligned;  // 只 pad 到 8 对齐
    // pad 零...
}
```

但 MxQuantize 阶段（`full_load.h:1083-1084`）按 `nMxBlock * 32` 读取数据：
```cpp
uint32_t totalCountInUB = totalScaleInUB * MX_BLOCK_SIZE;  // = nMxBlock * 32 = CeilDiv(quantRowLen, 32) * 32
```

**差距举例**: `quantRowLen = 100`
- `quantRowFp32Aligned = 104`（8 对齐），pad 零区间 = [100, 104)，共 4 个元素
- `nMxBlock * 32 = 128`，ComputeMaxExpOCP 实际读取 128 个元素
- 元素 [104, 128) 共 24 个元素**未被 pad 零**，包含脏数据
- 这些脏数据参与 maxExp 计算 → scale 错误 → 量化结果错误

**基线对比** (`rms_norm_dynamic_mx_quant`):
- 使用 `nMxblockAligned = CeilAlign(numN_, MX_BLOCK_SIZE)` 做 32 对齐
- `ComputeYWithPad` 显式将输出 pad 零到 `nMxblockAligned`

**修改建议**:

将 `quantRowFp32Aligned` 改为 32 对齐：
```cpp
quantRowFp32Aligned = (quantRowLen + MX_BLOCK_SIZE - 1) / MX_BLOCK_SIZE * MX_BLOCK_SIZE;
```
同时确保 pad 零覆盖到 `quantRowFp32Aligned` 而非仅到 8 对齐边界。

---

## 三、P1 问题详述

### 问题 4：CopyOutMxScale blockLen 未 32B 对齐

**文件**: `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h:323-325`

**现状**:
```cpp
uint32_t scaleBytes = static_cast<uint32_t>(nMxBlock);  // nMxBlock 字节
DataCopyExtParams extParams{1, scaleBytes, 0, 0, 0};
DataCopyPad(mxScaleGm[batchOffset], scaleLocal, extParams);
```

`DataCopyPad` 的 `blockLen` 要求至少 32B 对齐。当 `nMxBlock` 较小或非 32 的倍数时，可能触发硬件异常或搬运错误。

**对比** CopyOutY（`full_load.h:311-312`）已正确做了 32B 对齐：
```cpp
uint32_t alignedBytes = (yBytesPerRow + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;
```

**修改建议**:
```cpp
uint32_t scaleBytes = static_cast<uint32_t>(
    (nMxBlock + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES);
```

---

### 问题 5：rstd 无 INF/ZERO 特殊值保护

**文件**: `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h:434-437`

**现状**:
```cpp
Sqrt(sqrtReg, sumReg, pregOne);
Duplicate(oneReg, 1.0f, pregOne);
Div(rstdReg, oneReg, sqrtReg, pregOne);  // sumReg=0 → sqrtReg=0 → rstd=INF → NaN 扩散
```

简单的 `1/sqrt(x)` 计算，无任何保护：
- 当 `variance + epsilon ≈ 0` 时（不太可能但理论可达），`sqrtReg=0` → `rstd=INF`
- 当输入含 INF 时，`sumReg=INF` → `sqrtReg=INF` → `rstd=0`，后续 norm 结果全为 0

**基线对比** (`rms_norm_dynamic_mx_quant/op_kernel/arch35/rms_norm_dynamic_mx_quant_common.h:94-157`):
使用 Newton-Raphson 两次迭代的高精度 rsqrt，并在最后做了 INF/ZERO 保护：
```cpp
CompareScalar(cmpRegZero, var, RMS_POS_INF, pregLoop);
Select(rstd, scalarZero, rstd, cmpRegZero);      // var=INF → rstd=0
CompareScalar(cmpRegInf, var, RMS_ZERO, pregLoop);
Select(rstd, scalarInf, rstd, cmpRegInf);         // var=0 → rstd=INF(受控)
```

**修改建议**: 至少添加 INF/ZERO 保护的 Select 逻辑，精度要求高时建议使用 Newton-Raphson。

---

### 问题 6：norm 结果多余 fp32→DX→fp32→DX roundtrip

**文件**: `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h`

**现状** 数据经历了 4 次转换：

| 步骤 | 位置（行号） | 转换 | 说明 |
|------|-------------|------|------|
| 1 | 474 | fp32 → normedAddr (fp32) | norm 计算完成，结果存为 fp32 |
| 2 | 518-519 | fp32 → DX → fp32 | VEC_SCOPE C3: "Truncate fp32 → DX precision" |
| 3 | 680-685 | fp32 → DX | 转存到 quantDxLocal 供 quant 消费 |
| 4 | quant阶段 | DX → ... | ComputeData 读取 DX 做量化 |

步骤 2 是一次冗余的 roundtrip（fp32→DX→fp32），注释说是 "for fp8 quant alignment"，但步骤 3 会再次做 fp32→DX 截断，效果完全覆盖步骤 2。

**修改建议**: 删除 VEC_SCOPE C3（行 506-525），减少一次精度损失和计算开销。

---

### 问题 7：per-head 独立 norm 语义需确认

**文件**: `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h:362-365`

**现状**:
```cpp
for (uint32_t subRow = 0; subRow < headNum; subRow++) {
    // 每个 head 独立计算 rstd: rstd = 1/sqrt(mean(x[head]^2) + eps)
    // avgFactor = 1.0 / headDim
}
```

**基线行为** (`rms_norm_dynamic_mx_quant`):
- 对整行 `numN = headNum * headDim` 个元素统一做 RMS Norm
- `avgFactor = 1.0 / numN`

两者语义**完全不同**。若 `_s_` 表示 per-head 语义则属于设计意图，但需确认：
1. 下游算子是否期望 per-head norm
2. quant 阶段是否仍应对整行做 MX 量化（当前实现是整行量化，与 per-head norm 的粒度不一致）

---

## 四、P2 问题详述

### 问题 8：workspace 16MB 分配但未使用

**文件**: `op_host/arch35/rms_norm_s_dynamic_mx_quant_full_load_tiling.cpp:82`

```cpp
ws[0] = 16 * 1024 * 1024;  // 16MB workspace
```

kernel 中无任何地方引用 workspace。

**修改建议**: 设为 0 或按实际需求设置。

---

### 问题 9：PrintTilingData 使用 printf

**文件**: `op_host/arch35/rms_norm_s_dynamic_mx_quant_full_load_tiling.cpp:155`

```cpp
printf("[TILING] batch=%lu ...");
```

**修改建议**: 替换为 `OP_LOGI`。

---

## 五、修改清单

### 必须修改（P0）

| 编号 | 修改文件 | 修改内容 |
|------|----------|----------|
| 1a | `op_host/arch35/rms_norm_s_dynamic_mx_quant_tiling_arch35.h` | TilingData 增加 `int64_t roundMode` 字段 |
| 1b | `op_host/arch35/rms_norm_s_dynamic_mx_quant_full_load_tiling.cpp` | 解析 `round_mode` 属性，映射并写入 TilingData |
| 1c | `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h: MxQuantize()` | 按 roundMode 分发模板参数 |
| 2a | `op_host/arch35/rms_norm_s_dynamic_mx_quant_full_load_tiling.cpp` | 读取 ubSize，计算总 buffer 占用，添加容量校验 |
| 3a | `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h:213` | `quantRowFp32Aligned` 改为 32 对齐 |
| 3b | `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h:691-704` | pad 零区间覆盖到 32 对齐边界 |

### 建议修改（P1）

| 编号 | 修改文件 | 修改内容 |
|------|----------|----------|
| 4 | `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h: CopyOutMxScale()` | scaleBytes 做 32B 对齐 |
| 5 | `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h: ComputeNorm()` | rstd 计算增加 INF/ZERO 保护 |
| 6 | `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h:506-525` | 删除多余的 VEC_SCOPE C3 roundtrip |
| 7 | 设计文档/接口文档 | 确认 per-head norm 语义 |

### 可选修改（P2）

| 编号 | 修改文件 | 修改内容 |
|------|----------|----------|
| 8 | `op_host/arch35/rms_norm_s_dynamic_mx_quant_full_load_tiling.cpp:82` | workspace 设为 0 |
| 9 | `op_host/arch35/rms_norm_s_dynamic_mx_quant_full_load_tiling.cpp:155` | printf → OP_LOGI |
