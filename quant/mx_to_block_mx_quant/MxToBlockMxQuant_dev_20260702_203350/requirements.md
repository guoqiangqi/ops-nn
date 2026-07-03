# 需求摘要与架构概述 — MxToBlockMxQuant 存量增量改造

> 本文档由 Stage 2 (s2-analysis) 生成。本次为**存量算子增量改造**，基线需求文档（建档版）+ 主 SKILL 下发的增量改造任务共同构成需求来源。

---

## 1. 算子概览（基线）

- **算子名**：MxToBlockMxQuant
- **功能**：将 FP4 低精度数据结合 FP8_E8M0 缩放系数，转换为 FP8 分块量化格式，并输出 -1 轴方向 scale1 与 -2 轴方向 scale2 两组 FP8_E8M0 缩放系数。
- **数学公式（合并）**：
  `y = Reshape{ Cast_fp8[ Reshape(Cast_bf16(x)) ⊙ Cast_bf16( Reshape(scale) - (ReduceMax(Reshape(scale)) - MAX_OFFSET) ) ] }`
  其中 MAX_OFFSET 取决于 (srcType, dstType) 组合：FP4_E2M1→FP8_E4M3FN=6, FP4_E1M2→FP8_E4M3FN=8, FP4_E2M1→FP8_E5M2=13, FP4_E1M2→FP8_E5M2=15。
- **接口**：
  - ACLNN：`aclnnMxToBlockMxQuantGetWorkspaceSize(x, scale, dstType, y, scale1, scale2, &wsSize, &executor)` / `aclnnMxToBlockMxQuant(...)`
  - IR：`REG_OP(MxToBlockMxQuant).INPUT(x).INPUT(scale).OUTPUT(y).OUTPUT(scale1).OUTPUT(scale2).ATTR(dst_type, Int)`
- **支持芯片**：Ascend950 (A5 / 3510 / Regbase)
- **编程模型**：A5 Regbase（`RegTensor` + `LoadAlign`/`StoreAlign` + VF 指令）

## 2. 输入输出与约束（基线）

| 类型 | 名称 | dtype | shape 约束 |
|------|------|-------|-----------|
| INPUT | x | FLOAT4_E2M1 / FLOAT4_E1M2 | 2D[M,K] 或 3D[B,M,K]，-1 轴须偶数；不支持非连续 / 空 Tensor |
| INPUT | scale | FLOAT8_E8M0 | 3D 或 4D，`scale.shape[-2] = x.shape[-2]`，`scale.shape[-1] = 2`，`scale.shape[axis-1] = Even(Ceil(x.shape[axis],32))` |
| ATTR | dst_type | Int | 35(FP8_E5M2) / 36(FP8_E4M3FN)，默认 36 |
| OUTPUT | y | FP8_E5M2 / FP8_E4M3FN | 同 x |
| OUTPUT | scale1 | FLOAT8_E8M0 | rank = rank(x)+1，`shape[-1]=2`，`shape[axis]=Ceil(x.shape[axis],32)/2`（偶 pad） |
| OUTPUT | scale2 | FLOAT8_E8M0 | rank = rank(x)+1，`shape[-3]=Ceil(x.shape[-2],32)/2`（偶 pad，需交织） |

## 3. 当前代码架构

```
mx_to_block_mx_quant/
├── CMakeLists.txt                          # ascend950 / arch35 tiling dir
├── op_host/
│   ├── mx_to_block_mx_quant_def.cpp        # OpDef（本次不改）
│   ├── mx_to_block_mx_quant_infershape.cpp # InferShape/InferDataType（本次不改）
│   └── arch35/
│       ├── mx_to_block_mx_quant_tiling_arch35.h    # TilingParam 结构（本次追加兜底字段）
│       └── mx_to_block_mx_quant_tiling_arch35.cpp  # CheckShape/DoTiling/SetTilingKeyParam（本次核心改动）
├── op_kernel/
│   ├── mx_to_block_mx_quant.cpp            # kernel 入口（本次预留兜底分支）
│   └── arch35/
│       ├── mx_to_block_mx_quant.h          # kernel 类（本次不改计算逻辑）
│       ├── mx_to_block_mx_quant_common.h   # 常量（不改）
│       ├── mx_to_block_mx_quant_struct.h   # TPL rowMode 声明（已存在 0/1，不改）
│       └── mx_to_block_mx_quant_tilingdata.h # TilingData（本次追加兜底字段）
├── docs/aclnnMxToBlockMxQuant.md           # 接口文档（本次追加修订记录）
└── examples/arch35/test_aclnn_mx_to_block_mx_quant.cpp
```

### 关键现状

1. **TPL 模板参数 rowMode 已声明**（`struct.h`：`TPL_ROW_ALIGNED=0` / `TPL_ROW_NOT_ALIGNED=1`），意味着编译期会为 rowMode=0/1 各生成一份二进制，host 通过 `GET_TPL_TILING_KEY(mode)` 选择。
2. **当前 host `SetTilingKeyParam` 恒设 mode=0**（`tiling_arch35.cpp:397-398`），从未走兜底模板。
3. **当前 CheckShape 强制 `-2 轴 % 64 == 0`**（`tiling_arch35.cpp:169-172`），与 rowMode=1 兜底场景矛盾，需删除。
4. **当前 DoTiling 走 AutoTiling 二维负载均衡**（`rowTileNum × colTileNum` 分核），假设 row 方向均匀；兜底场景 -2 轴非 64 倍数时，二维分核 + `rowNormalBlockNum * SPLIT_M` 行偏移会越界，必须改用一维 totalBlockNum 均匀分核。
5. **Kernel 类 `MxToBlockMxQuant<T,U,rowMode>`** 当前实现按 `coreRowIdx_/coreColIdx_` 二维坐标寻址，兜底 rowMode=1 不能复用该寻址逻辑——本次**只预留入口分支，不实现兜底 kernel 计算**。

## 4. 本次增量改造需求（核心）

### 4.1 改造目标

解放 "-2 轴必须 64 整数倍" 的限制，新增 **rowMode=1 (NOT_ALIGNED)** 兜底切分模板；保留 rowMode=0 (ALIGNED) 原模板功能与行为**完全不变**。

### 4.2 本次交付范围（仅 host + 入口预留 + 文档）

| # | 变更点 | 影响文件 | 变更类型 | 设计要点 |
|---|--------|---------|---------|---------|
| V1 | **CheckShape 放宽** | `op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp:169-172` | 删除约束 | 删除 `secondLastDim % (BLOCK_SIZE*DIGIT_TWO) != 0` 校验；保留 `-1 轴偶数`、`rank∈[2,3]`、scale shape 校验。CheckShape 中 scale2 的 `expectedScale2Dim3 = CeilDiv(secondLastDim,32)/2` 已不依赖 64 倍数，无需改动。 |
| V2 | **TilingKey 动态路由** | `op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp:395-402 (SetTilingKeyParam)` | 修改 | mode 根据 `-2 轴是否 64 倍数` 动态决定：`mode = (rowNumPerBatch % 64 == 0) ? 0 : 1`；`tilingKey = GET_TPL_TILING_KEY(mode)`。需把 mode 传出到 DoTiling 之后调用。 |
| V3 | **兜底 tiling 切分（新函数 DoTilingFallback）** | `op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp` (新增函数) + `Tiling4MxToBlockMxQuant` 内分支 | 新增函数 + 路由 | 基本块 64(SPLIT_M)×512(SPLIT_N)；不跨 batch；`totalBlockNum = batchNum × Ceil(M,64) × Ceil(K,512)`；均匀分核 `usedCoreNum = min(totalCoreNum, totalBlockNum)`；`base=total/usedCoreNum`, `rem=total%usedCoreNum`；头核 `headCoreNum=rem` 个处理 `base+1` 块，尾核处理 `base` 块。**不调用原 AutoTiling**。 |
| V4 | **TilingParam 结构扩展** | `op_host/arch35/mx_to_block_mx_quant_tiling_arch35.h` (struct MxToBlockMxQuantTilingParam) | 追加字段 | 追加：`rowMode`, `rowNumPerBatch`, `rowBlockNumPerBatch`, `colBlockNumPerBatch`, `rowTailLenPerBatch`, `colTailLenPerBatch`, `totalBlockNum`, `headCoreBlockNum`, `tailCoreBlockNum`, `headCoreNum`。原字段保留不变（兼容 rowMode=0）。 |
| V5 | **TilingData 结构扩展** | `op_kernel/arch35/mx_to_block_mx_quant_tilingdata.h` (struct MxToBlockMxQuantTilingData) | 追加字段 | 与 V4 一一对应的 device 侧字段，保留原字段。维持单 `REGISTER_TILING_DEFAULT` 注册，不新建独立 struct。 |
| V6 | **kernel 入口预留** | `op_kernel/mx_to_block_mx_quant.cpp` | 预留分支 | 当前入口 `template <uint64_t rowMode> __global__ mx_to_block_mx_quant` 已是模板，TPL 编译期会为 rowMode=0/1 各生成一份二进制；本次**预留 rowMode=1 分支**：可加 `if constexpr (rowMode == TPL_ROW_NOT_ALIGNED) { /* TODO: 兜底 kernel 计算，本阶段不实现 */ return; }`，或仅打印一条提示日志后 return。**不实现兜底 kernel 计算逻辑**。 |
| V7 | **文档修订记录** | `docs/aclnnMxToBlockMxQuant.md`（追加修订段）+ 可选新建 `docs/revision_not_aligned.md` | 文档 | 记录 host tiling 改造、rowMode 路由、约束放宽说明。 |

### 4.3 不在本次范围

- **兜底 kernel 计算实现**（rowMode=1 的 CopyIn/Compute/CopyOut）：本次只预留入口，不写计算逻辑。
- **性能优化**：兜底模板性能不在本次目标。
- **OpDef / InferShape / InferDataType 改动**：经分析均不依赖 64 倍数，无需改动。
- **binary.json**：当前项目无此文件，依赖 DCS（DynamicCompileStatic）按 TPL 自动生成二进制；本次改造后 rowMode=1 二进制会由 DCS 自动产出（前提是 host 正确设置 tilingKey=mode1）。

## 5. 数据流与 TilingKey 路由

```
Host Tiling4MxToBlockMxQuant
  ├─ CheckShape（删除 -2轴%64==0 约束）
  ├─ CalcAxisSize → rowNumPerBatch(=M), batchNum(=B 或 1), colNum(=K)
  ├─ if (rowNumPerBatch % 64 == 0):
  │     ├─ mode = 0 (ALIGNED)
  │     ├─ DoTiling（原 AutoTiling 二维负载均衡，逻辑不变）
  │     └─ SetTilingData（原字段）
  └─ else:
        ├─ mode = 1 (NOT_ALIGNED)
        ├─ DoTilingFallback（新函数，一维均匀分核）
        └─ SetTilingData（追加兜底字段）
  → SetTilingKeyParam: tilingKey = GET_TPL_TILING_KEY(mode)
  → SetBlockDim(usedCoreNum)
```

Device 侧 kernel 入口已按 TPL rowMode 编译两份二进制，FE 根据 tilingKey 选择对应二进制；本次 rowMode=1 二进制内部预留占位（不计算），后续迭代再实现。

## 6. Tiling 策略审查（供 Stage 5 判定）

- 本次新增 `DoTilingFallback` 是**全新的一维均匀分核策略**，与原 `AutoTiling` 二维策略完全独立。
- 触发 `ascendc-tiling-strategy` Agent 优化的判定：**本次改造本身即为 tiling 策略变更**，Stage 5 编译通过后建议触发一次 tiling 复审（重点核查 UB 占用、InitBuffer 与兜底字段的对应关系——但本次不实现 kernel，故 InitBuffer 暂不动）。
- 硬件参数已通过 `GetPlatInfo` 动态获取（`PlatformAscendC::GetCoreNumAiv` / `GetCoreMemSize(UB)`），**无硬编码**。

## 7. 参考算子映射

- 用户**未指定**参考算子。本次为同算子内部的 host tiling 改造，参考来源即当前算子自身的 `DoTiling`/`AutoTiling` 实现。
- S2 自主匹配结论：**无外部参考算子**（同编程模型 + 同计算类型的外部算子匹配成本高于收益，且本次改动局限于 host tiling 公式，不涉及新 API 模式）。

## 8. 变更点汇总（供 Stage 3/4 引用）

| 变更点 ID | 名称 | 涉及文件（相对 code_path） | 优先级 |
|-----------|------|---------------------------|--------|
| V1 | CheckShape 放宽 | op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp | P0 |
| V2 | TilingKey 动态路由 | op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp | P0 |
| V3 | DoTilingFallback 兜底切分 | op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp | P0 |
| V4 | TilingParam 字段扩展 | op_host/arch35/mx_to_block_mx_quant_tiling_arch35.h | P0 |
| V5 | TilingData 字段扩展 | op_kernel/arch35/mx_to_block_mx_quant_tilingdata.h | P0 |
| V6 | kernel 入口预留 | op_kernel/mx_to_block_mx_quant.cpp | P1（预留，不实现计算） |
| V7 | 文档修订 | docs/aclnnMxToBlockMxQuant.md (+ docs/revision_not_aligned.md) | P2 |
