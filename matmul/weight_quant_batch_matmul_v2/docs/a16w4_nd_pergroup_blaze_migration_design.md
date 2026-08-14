# Blaze 迁移设计报告 — WeightQuantBatchMatmulV2 A16W4 ND pergroup

## 1. 源码、依赖、Convention 和环境身份

| 项 | 值 |
|---|---|
| 来源仓 | ops-nn |
| 源路径 | matmul/weight_quant_batch_matmul_v2/ |
| 源 SHA | a2c611ac227518f195589ca0ec624cdf3a82e8d2 |
| ops-tensor 仓 | /home/d00607560/repo/ops-tensor/ |
| ops-tensor 基线 SHA | 790fd90832373c4a4cb3fb23dfedf6a643853bc4 |
| A16W8 参考 SHA | 7cf2ca0 (codex/a16w8-pergroup-blaze-ops-tensor) |
| CANN | 9.1.0 (V100R001C11B063) |
| CANN overlay (含 tensor_api) | /tmp/a16w8-pergroup-blaze-20260811/cann-overlay |
| 平台 | Ascend 950 / DAV_3510 |
| CODING_CONVENTIONS.md | /home/d00607560/repo/ops-tensor/CODING_CONVENTIONS.md |
| CODING_CONVENTIONS.md SHA256 | 7008720ad79a0ee922c3bcc15a522a8aa381d56c68de91c5765fb4e25937066e |
| ACLNN example | examples/test_aclnn_weight_quant_batch_matmul_v2.cpp |
| Source OPP | /usr/local/Ascend/cann-9.1.0/opp/vendors/wqbmm_retest_nn/ |

## 2. 冻结支持域、TilingKey、完整分支谓词、场景约束和 fallback

### 2.1 冻结分支谓词

目标迁移分支为 Ascend 950 RegBase `subAlgorithm=5 (ANTI_REG_SCSC)` 的 A16W4 ND per-group 分支：

- **平台**: DAV_3510 (Ascend 950)
- **算法**: algorithm=0 (VECTOR_ANTIQUANT), subAlgorithm=5 (ANTI_REG_SCSC)
- **激活 x**: FP16 或 BF16, ND, transA=false
- **权重 weight**: INT4 (packed as INT32), ND
- **transB**: false 或 true
- **antiquantType**: PER_GROUP (3)
- **quantType**: NONE (0)
- **antiquantScale**: FP16 或 BF16 (与 x 同类型), ND
- **antiquantOffset**: 可选, FP16 或 BF16 (与 x 同类型)
- **bias**: 无 (RegBase 此分支 hasBias=false)
- **groupSize**: 32, 64, 128, 256, 或 64 的倍数 > 128
- **输出 y**: FP16 或 BF16 (与 x 同类型), ND
- **isWeightNz**: false (ND 格式)
- **socVersionType**: 2 (SUPPORT_L1_TO_BT_BF16)

### 2.2 fallback

以下场景不迁移，保持原实现：
- INT8 weight (A16W8) — 已有 Blaze 实现
- NZ weight format — 已有 Blaze 实现
- per-channel / per-tensor antiquant
- 量化输出 (quantType != NONE)
- FIXPIPE_ANTIQUANT 算法
- ASW / IterBatch / N_FIRST 子算法
- 非 DAV_3510 平台

### 2.3 TilingKey (arch35 系统)

| 字段 | 值 | 常量 |
|---|---|---|
| socVersionType | 2 | WQBMMV2_SOC_SUPPORT_L1_TO_BT_BF16 |
| subSocVersionType | 0 | WQBMMV2_DEFAULT |
| antiquantScenario | 0 | WQBMMV2_DEFAULT |
| algorithm | 0 | WQBMMV2_ALGO_VECTOR_ANTIQUANT |
| subAlgorithm | 5 | WQBMMV2_SUB_ALGO_ANTI_REG_SCSC |
| templateCustom | 0 | WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_512_BUF_NUM_2 |
| apiConstexpr | 0 | WQBMMV2_DEFAULT |
| transA | 0 | (false) |
| transB | from input | |
| antiquantType | 3 | WQBMMV2_ANTIQUANT_TYPE_PER_GROUP |
| quantType | 0 | WQBMMV2_QUANT_TYPE_NONE |
| hasAntiquantOffset | from input | |
| hasBias | false | |
| isBiasFp32 | false | |
| isWeightNz | false | (ND) |

## 3. 活动调用图、源特征矩阵和实现细节冻结基线

### 3.1 活动调用图

```
ACLNN → WeightQuantBatchMatmulV2TilingFunc (tiling_registry.cpp:77)
  → supportMmadS8S4 == false (INT4 weight 不通过 S8S4 checker)
  → ArchNotSupportMmadS8S4 (tiling_registry.cpp:54)
  → NpuArch == DAV_3510 → TilingRegistryArch::DoTilingImpl (line 65)
  → RegBase.IsCapable() == true (reg_base_tiling.cpp:50)
  → RegBase.DoOpTiling() / GetTilingKey() / PostTiling()
  → Kernel: weight_quant_batch_matmul_v2.cpp:159
    → WeightQuantBatchMatmulV2RegBaseKernel::Process() (reg_base.h:38)
      → InitSync() → while(IterMatmulOut()) {
          for kFactorIdx: GetAL1, GetBL1, GetBiasL1, IterateMatmul, PostProcess
        } GetTensorC() → EndSync()
```

### 3.2 源特征矩阵

```text
hasFrameworkLayers: false
computeKind: mix
usesHighLevelMatmul: true (MatmulImpl from lib/matmul_intf.h, CFG_MDL)
usesOtherHighLevelComputeApi: false
usesManualBufferOrCopy: true (手工 L1/UB Buffer 管理, DataCopyPad, Nd2Nz, DataCopy)
usesCustomSchedule: true (自定义 M/N/K 遍历, IterMatmulOut)
isAicAivMix: true (MIX_AIC_1_2, taskRation 1:2)
hasPreMainComputeVf: true (AIV 反量化 INT4→FP16/BF16 before MMAD)
hasPostMainComputeVf: false
hasCustomSync: true (CrossCoreSetFlag/WaitFlag, SYNC_MODE4)
```

### 3.3 实现细节冻结基线 (review units)

#### 3.3.1 任务遍历
- `IterMatmulOut()`: M/N 双层循环, `iterateOrder` 控制 ORDER_M 或 ORDER_N
- 尾块: `tailM_`, `tailN_`, `tailL1M_`, `tailL1N_`
- K 循环: `kSingleCoreIterNum_ = CeilDiv(kSize, Min(kAL1Size_, kBL1Size_))`
- K 因子: `kAl1Factor_ = CeilDiv(maxKL1, kBL1Size_)`, `kBl1Factor_ = CeilDiv(maxKL1, kAL1Size_)`

#### 3.3.2 Buffer 分配与复用
- L1 总大小: 512KB (L1_BUFFER_SIZE)
- AL1 buffer 数: MAX_AL1_BUF_NUM = GetMaxAL1BufNum<int4b_t, true>() = 2 (W4 weightNd)
- BL1 buffer 数: MAX_BL1_BUF_NUM = GetMaxBubOutBufNum<int4b_t, false, false, PER_GROUP>() = 2 (W4 weightNd)
- AL1 pingpong: Min(tiling_->AL1Pingpong, 2)
- BL1 pingpong: Min(tiling_->BL1Pingpong, 2)
- L1 布局 (非 L1_4BUFFER):
  - bL1LocalBuf0_ at offset 0
  - bL1LocalBuf1_ at offset bL1DataSize_ * sizeof(xType) (if bl1pingpong_ != 1)
  - aL1LocalBuf0_ at offset bl1pingpong_ * bL1DataSize_ * sizeof(xType)
  - aL1LocalBuf1_ at offset (aL1DataSize_ + bl1pingpong_ * bL1DataSize_) * sizeof(xType)
  - biasL1 at offset (al1pingpong_ * aL1DataSize_ + bl1pingpong_ * bL1DataSize_) * sizeof(xType)

#### 3.3.3 UB Buffer (AIV 侧)
- weightInUb_: VECIN, int4b_t (stored as int8_t), size = bubpingpong_ * vecWeightInSize_
  - bTrans: vecWeightInSize_ = nBubSize * CeilAlign(kBubSize, ONE_BLK_W_NUM)
  - !bTrans: vecWeightInSize_ = kBubSize * nBubSize
- weightOutUb_: VECOUT, xType, size = bl1pingpong_ * vecWeightOutSize_
  - bTrans: vecWeightOutSize_ = (CeilAlign(nBubSize, BLOCK_CUBE) + 1) * CeilAlign(kBubSize, 32)
  - !bTrans: vecWeightOutSize_ = (CeilAlign(kBubSize, BLOCK_CUBE) + 1) * nBubSize
- scaleInUb_: VECIN, xType, size = bubpingpong_ * vecScaleOffsetSize_
  - bTrans: vecScaleOffsetSize_ = nBubSize * CeilAlign(CeilDiv(kBubSize, groupSize), ONE_BLK_X_NUM)
  - !bTrans: vecScaleOffsetSize_ = CeilDiv(kBubSize, groupSize) * nBubSize
- offsetInUb_: VECIN, xType, same size as scale (if hasAntiQuantOffset)
- **bank conflict gap**: `+1` in vecWeightOutSize_ (CeilAlign(..., BLOCK_CUBE) + 1)

#### 3.3.4 数据搬运
- GM→UB (weight): DataCopyPad with blockLen = nBubLen >> 1 (INT4 packed, 2 elements/byte)
  - bTrans: blockCount = nBubLen, blockLen = bubKLen >> 1, srcStride = (kSize - bubKLen) >> 1
  - !bTrans: blockCount = bubKLen, blockLen = bubNLen >> 1, srcStride = (nSize - bubNLen) >> 1
- GM→UB (scale): DataCopyPad, per-group layout
- GM→L1 (A): Nd2Nz with DataCopy
- UB→L1 (converted weight): DataCopy with srcStride = 1 + CeilAlign(bubKLen, BLOCK_CUBE) - bubKLen (bank conflict gap removal)

#### 3.3.5 VF 指令序列 (A16W4 per-group)
INT4 反量化路径选择 (AntiQuantCompute):
- bTrans: AntiquantComputeW4NKPerGroup(bubNLen, bubKLen)
- !bTrans: AntiquantComputeKNPerGroup(bubNLen, bubKLen)

**AntiquantComputeW4NKPerGroup** — 6 条 groupSize 专用路径:
1. groupSize==32: AntiquantW4Pergroup32NK — 双 VF 寄存器并行, DIST_E2B_B16 scale load + Interleave, DIST_UNPACK4_B8 weight load, CAST_S4_TO_F16_TRAIT cast
2. groupSize==64: AntiquantW4Pergroup64NK — Select 拼接 scale, DIST_UNPACK4_B8, CAST_S4_TO_F16_TRAIT
3. groupSize==128: AntiquantW4Pergroup128NK — DIST_BRC_B16 scale, DIST_UNPACK4_B8, CAST_S4_TO_F16_TRAIT
4. groupSize==256: AntiquantW4Pergroup256NK — 双 VF 寄存器并行, DIST_BRC_B16, DIST_UNPACK4_B8, CAST_S4_TO_F16_TRAIT
5. groupSize%64>0 (odd): AntiquantW4Pergroup32OddNK — border+odd+even 三段处理
6. groupSize>128 && !=256: AntiquantW4PergroupGt128NKCase1/Case2 — 128 对齐 + 尾块

**AntiquantComputeKNPerGroup** — 使用 AntiquantPerGroupKN 通用路径:
- DIST_UNPACK4_B8 weight load (for int4b_t)
- CAST_S4_TO_F16_TRAIT cast (or int8→half→bf16 for BF16)
- Add(offset) → Mul(scale) 顺序
- dataBlockStride = CeilAlign(bubKLen, BLOCK_CUBE) + 1 (bank conflict gap)

关键 VF 指令:
- Cast: `MicroAPI::Cast<xType, int4x2_t, CAST_S4_TO_F16_TRAIT>` (INT4→FP16)
- BF16 路径: `Cast<bfloat16_t, int4b_t, CAST_FP4_TO_BF16_TRAIT>` 不适用; 实际走 `Cast<half, int4x2_t>` → `Cast<bfloat16_t, half, CAST_BF16_TO_FP16_TRAIT>` 两步 (不对, 源码直接用 CAST_S4_TO_F16_TRAIT)
  - 实际: 源码 vf.h 中 `Cast<xType, int4x2_t, CAST_S4_TO_F16_TRAIT>` 直接输出 xType (FP16 或 BF16)
  - 但 BF16 路径在 W8 NK 中走 half→bf16 两步, W4 NK 中直接 CAST_S4_TO_F16_TRAIT 输出 xType
  - 需要在 Review 时确认 CAST_S4_TO_F16_TRAIT 是否支持直接输出 BF16

#### 3.3.6 高阶 Matmul API
- `MatmulImpl<inputXType, inputWType, outputYType, inputBiasType, CFG_MDL> mmObj_`
- `mmObj_.Init(&tiling_->matmulTiling, pipe_)`
- `mmObj_.SetSubBlockIdx(0)`
- `mmObj_.SetOrgShape(baseUseM_, baseUseN_/CeilAlign(...), kAL1Len_, kBL1Len_, nSize)`
- `mmObj_.SetTensorA(aL1LocalBuf_[offset], aTrans)`
- `mmObj_.SetTensorB(bL1LocalBuf_[offset], bTrans)`
- `mmObj_.SetBias(biasL1LocalBuf_)` (if bias)
- `mmObj_.SetTail(baseUseM_, baseUseN_, Min(kAL1Len_, kBL1Len_))`
- `mmObj_.Iterate(kFactorIdx != 0)` — accumulate flag
- `mmObj_.GetTensorC(yGlobal_[outOffset])`

#### 3.3.7 同步 (Set/Wait)
**跨核 (AIV↔AIC)** — IS_4BIT_WEIGHT 路径:
- NotifyVector (AIC→AIV): `CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX)` + `CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG)`
- WaitForVector (AIC←AIV): `CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1 + FLAG_ID_MAX)` + `CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1)`
  - SYNC_AIV_AIC_FLAG = 2, FLAG_ID_MAX = 16

**核内 (AIV)**:
- V_MTE2 / MTE2_V: UB input buffer
- V_MTE3 / MTE3_V: UB output buffer
- InitSync: for bubpingpong_ idx: SetFlag<V_MTE2>(idx); for bl1pingpong_ idx: SetFlag<MTE3_V>(idx)

**核内 (AIC)**:
- MTE1_MTE2 / MTE2_MTE1: AL1 buffer
- M_MTE1 / MTE1_M: L0A/L0B ping-pong
- M_FIX / FIX_M: L0C fixpipe

**AIV0/AIV1 切分**:
- bTrans: N 方向切分, subBlockIdx==1 取后半 nBubSize
- !bTrans: K 方向切分, subBlockIdx==1 取后半 kBubSize

#### 3.3.8 常量和性能相关算术
- BLOCK_CUBE_INT4 = BLOCK_CUBE >> 1 = 8
- INT4_DTYPE_PARAM = 1 (位移位数, 表示 4bit = 8bit >> 1)
- VEC_MAX_ELEM_B16 = VECTOR_REG_WIDTH / sizeof(xType)
- dataBlockStride = CeilAlign(..., BLOCK_CUBE) + 1 (bank conflict gap)
- repeatStride = 1 (unit: 32B)

## 4. Blaze 候选调查、concrete witness、匹配项、内部差异和结论

### 4.1 候选: A16W8 per-group Blaze 实现 (codex/a16w8-pergroup-blaze-ops-tensor)

| 项 | 值 |
|---|---|
| concrete witness | examples/weight_quant_batch_matmul_mx/ (MX variant); tests/ut/op_kernel/weight_quant_batch_matmul_per_group/ |
| Policy | MatmulWithWeightQuantPerGroup (dispatch_policy.h:98) |
| Scheduler | BlockSchedulerWeightQuantPerGroup |
| Kernel | KernelMatmulMixWeightQuantPerGroup (AIV prologue + AIC MMAD) |
| BlockMmad | BlockMmad<MatmulWithWeightQuantPerGroup, ...> |
| Tile (VF) | DequantizeWeightPerGroup (INT8→B16) |
| Tile (Copy) | CopyUB2L1Weight16Bit |
| Layout | Weight16BitNdToNzUBLayout / Weight16BitDnToZnUBLayout |

### 4.2 匹配项
- MIX AIC_1_2 架构: ✓
- AIV 反量化 prologue + AIC MMAD: ✓
- ND weight, per-group scale/offset: ✓
- cross-core Set/Wait (MODE=4): ✓ (flag 值不同但模式相同)
- bank conflict gap (+1): ✓
- GroupWindow 概念: ✓ (但 W4 有专用路径)
- AIV0/AIV1 K/N 切分: ✓
- 高阶 Matmul API 展开: ✓ (BlockMmad.IterateMmad)

### 4.3 内部差异
| 领域 | A16W8 Blaze | A16W4 源 | 差异 |
|---|---|---|---|
| BType | int8_t | int4b_t | 不同, 需新增 W4 tile |
| Unpack 模式 | DIST_UNPACK_B8 | DIST_UNPACK4_B8 | 不同 |
| Cast 指令 | Cast<half, int8_t, castTraitNorm> | Cast<xType, int4x2_t, CAST_S4_TO_F16_TRAIT> | 不同 |
| VF 路径数 | 1 (通用 GroupWindow) | 6+ (groupSize 专用) | 不同, 需完整搬移 |
| UB raw stride | nBub * sizeof(int8_t) | nBub >> 1 (bytes) | 不同 |
| UB raw size | kBub * nBub | kBub * nBub / 2 | 不同 |
| CopyIn blockLen | nBub * sizeof(int8_t) | nBub >> 1 | 不同 |
| flag 值 | AIV_READY=1, AIC_FREE=4, FLAG_ID_MAX=16 | SYNC_AIV_AIC_FLAG=2, flag=1, FLAG_ID_MAX=16 | 值不同但模式相同 |

### 4.4 结论
- **blaze_extension_required**: 当前 Blaze 无 A16W4 per-group 实现, 但 A16W8 分支提供了可直接复用的架构骨架。需要:
  1. 新增 `DequantizeWeightPerGroupW4` tile (完整搬移源 6+ 条 groupSize 专用 VF 路径)
  2. 新增 Policy `MatmulWithWeightQuantPerGroupW4`
  3. 新增 Kernel `KernelMatmulMixWeightQuantPerGroupW4`
  4. 新增 BlockMmad 特化 (复用 A16W8 的, 放宽 BType 断言)
  5. 新增 Scheduler (复用 A16W8 的)
  6. 新增 CopyUB2L1 tile (复用 A16W8 的 Weight16Bit 路径, 输出已是 B16)
  7. 新增 Layout (复用 A16W8 的 Weight16Bit layout)

## 5. Blaze 适用性结论、目标组件列表、完整签名和源到目标职责映射

### 5.1 适用性结论: `blaze_extension_required`

### 5.2 目标组件列表

| 目标层 | 适用性 | 职责 |
|---|---|---|
| Policy | applicable | 新增 MatmulWithWeightQuantPerGroupW4, ScheduleType=KernelMixWithWeightQuantPerGroupW4 |
| Scheduler | applicable | 复用 BlockSchedulerWeightQuantPerGroup (无损表达原 M/N/K 遍历) |
| Kernel | applicable | 新增 KernelMatmulMixWeightQuantPerGroupW4 (AIV W4 dequant prologue + AIC MMAD) |
| BlockMmad | applicable | 新增 BlockMmad 特化 (放宽 BType=int4b_t, 复用 A16W8 的 IterateMmad/CopyOutput) |
| Tile (VF) | applicable | 新增 DequantizeWeightPerGroupW4 (完整搬移源 6+ 条 groupSize 专用路径) |
| Tile (Copy) | applicable | 复用 CopyUB2L1Weight16Bit (输出已是 B16) |
| Layout | applicable | 复用 Weight16BitNdToNzUBLayout / Weight16BitDnToZnUBLayout |
| Epilogue | N/A | 原 RegBase 分支无后处理 VF |
| Adapter | applicable | ops-nn RegBase Blaze adapter, 机械映射冻结 tiling |

### 5.3 组件签名

#### Policy: MatmulWithWeightQuantPerGroupW4
- 文件: `include/blaze/gemm/policy/dispatch_policy.h`
- 结构: `struct MatmulWithWeightQuantPerGroupW4 { using ScheduleType = KernelMixWithWeightQuantPerGroupW4; };`
- `struct KernelMixWithWeightQuantPerGroupW4 {};`

#### Tile: DequantizeWeightPerGroupW4
- 文件: `include/blaze/gemm/tile/arch35/dequantize_weight_per_group_w4.h`
- 公开接口: `DequantizeWeightPerGroupW4<OutType, TransB, HasOffset>(weightAddr, scaleAddr, offsetAddr, outputAddr, globalKOffset, kLength, nLength, groupSize, rawRowStride, scaleRowStride, outputBlockStride)`
- 内部: 完整搬移源 vf.h 的 6+ 条 groupSize 专用路径
- static_assert: OutType ∈ {half, bfloat16_t}, weightType == int4b_t

#### Kernel: KernelMatmulMixWeightQuantPerGroupW4
- 文件: `include/blaze/gemm/kernel/kernel_matmul_mix_weight_prologue_per_group_w4.h`
- 复用 A16W8 Kernel 结构, 替换 DequantizeWeightPerGroup → DequantizeWeightPerGroupW4
- UB raw buffer: int8_t (INT4 packed as int8), stride 减半

#### BlockMmad 特化
- 文件: `include/blaze/gemm/block/block_mmad_weight_prologue_per_group_w4.h`
- 放宽 static_assert: BType == int4b_t (而非 int8_t)
- 复用 IterateMmad, CopyOutput, L1Storage, SyncProtocol

## 6. 高阶 API 清单和 Matmul 展开边界

### 6.1 高阶 API 清单
- `MatmulImpl::Init(matmulTiling, pipe)`
- `MatmulImpl::SetSubBlockIdx(0)`
- `MatmulImpl::SetOrgShape(M, N, K_a, K_b, nSize)`
- `MatmulImpl::SetTensorA(L1Tensor, aTrans)`
- `MatmulImpl::SetTensorB(L1Tensor, bTrans)`
- `MatmulImpl::SetBias(L1Tensor)`
- `MatmulImpl::SetTail(M, N, K)`
- `MatmulImpl::Iterate(isAccumulate)`
- `MatmulImpl::GetTensorC(GM Tensor)`

### 6.2 Matmul 展开边界 (MATMUL_EXPANSION)
A16W8 Blaze 的 BlockMmad.IterateMmad 已将高阶 API 展开为:
- L1→L0A: `CopyL12L0A` (NZ layout)
- L1→L0B: `CopyL12L0B` (ZN layout)
- L1→BT: `CopyL12BT` (bias, optional)
- MMAD: `AscendC::Te::Mmad(atom.with(params), L0C, L0A, L0B[, Bt])`
- L0C→GM: `CopyL0C2GM` with FixpipeParams

展开项:
- transpose: aTrans=false, bTrans from input
- layout state: SetMMLayoutTransform(true)
- padding/tail: SetTail(baseUseM_, baseUseN_, Min(kAL1Len_, kBL1Len_))
- bias: 无 (此分支)
- init/accumulate/final: Iterate(kFactorIdx != 0) → isAccumulate; finalContribution from scheduler
- double buffer: L0A/L0B ping-pong (l0BufferIndex_ ^= 1)

## 7. 计划差异

| ID | 领域 | 原实现 | Blaze 实现 | 分类 | 计划内 | 正确性影响 | 性能影响 |
|---|---|---|---|---|---|---|---|
| D1 | VF tile | 源 vf.h 6+ 条路径在 reg_base_common.h 内 | 搬入独立 tile 文件 | STRUCTURAL_MOVE | yes | 无 | 无 |
| D2 | unpack | DIST_UNPACK4_B8 | DIST_UNPACK4_B8 (保持) | UNCHANGED | yes | 无 | 无 |
| D3 | cast | CAST_S4_TO_F16_TRAIT | CAST_S4_TO_F16_TRAIT (保持) | UNCHANGED | yes | 无 | 无 |
| D4 | Buffer 管理 | 手工 LocalTensor + TPipe | Tensor API MakeTensor/MakeCopy | API_MECHANICAL | yes | 无 | 无 |
| D5 | Matmul 高阶 API | MatmulImpl | Te::Mmad atom | MATMUL_EXPANSION | yes | 无 | 待验证 |
| D6 | 同步 flag 值 | SYNC_AIV_AIC_FLAG=2, flag=1 | AIV_READY=1, AIC_FREE=4 | API_MECHANICAL | yes | 无 | 无 |
| D7 | UB layout | 手工地址计算 | Weight16BitNdToNzUBLayout | API_MECHANICAL | yes | 无 | 无 |
| D8 | Scheduler | IterMatmulOut 自定义 | BlockSchedulerWeightQuantPerGroup | STRUCTURAL_MOVE | yes | 无 | 待验证 |
| D9 | AIV0/AIV1 切分 | CopyUb2L1 中 GetSubBlockIdx | MakeSlice 中 GetSubBlockIdx | STRUCTURAL_MOVE | yes | 无 | 无 |
| D10 | bank conflict gap | CeilAlign(...,16)+1 | Weight16Bit layout +1 | UNCHANGED | yes | 无 | 无 |
| D11 | groupSize 路径 | 6+ 条专用路径 | 完整搬移 (用户批准) | STRUCTURAL_MOVE | yes | 无 | 无 |

## 8. Scheduler 事件、Buffer、布局、VF 和同步保持方案

- Scheduler 事件: 复用 A16W8 的 BlockSchedulerWeightQuantPerGroup, 保持 M/N/K 遍历顺序和 load/release 事件
- Buffer: 保持 L1 double-buffer (AL1/BL1), UB single-buffer, gap +1
- 布局: 保持 ND→NZ (非转置) / DN→ZN (转置) UB layout, L1 NZ/ZN
- VF: 完整搬移源 6+ 条 groupSize 专用路径, 保持 mask/repeat/stride/dtype/舍入/饱和
- 同步: 保持 cross-core Set/Wait (MODE=4), flag 方向/位置/次数/生命周期; 核内 V_MTE2/MTE2_V/V_MTE3/MTE3_V 和 MTE1_MTE2/MTE2_MTE1/M_MTE1/MTE1_M/M_FIX/FIX_M

## 9. 任务禁止依赖集及 Blaze dispatch 隔离位置

禁止依赖:
- AscendC 高阶 Matmul API (MatmulImpl) — 已展开为 Te::Mmad
- TPipe/TQue — 使用 Tensor API MakeTensor/MakeCopy
- 旧数据 API (DataCopyPad with LocalTensor) — 替换为 Tensor API Copy
- LOCK — 保持 Set/Wait

Blaze dispatch 隔离位置: Policy → ScheduleType → GemmUniversal SFINAE → RunAiv/RunAic

## 10. 迁移验证矩阵

### 10.1 参数和约束

| 参数 | 类型 | dtype | format | dimensions | 约束 |
|---|---|---|---|---|---|
| x | aclTensor | FP16, BF16 | ND | 2 | (M, K) |
| weight | aclTensor | INT4 (packed INT32) | ND | 2 | (K, N) or (N, K) |
| antiquantScale | aclTensor | FP16, BF16 (同 x) | ND | 2 | (ceil(K/groupSize), N) or (N, ceil(K/groupSize)) |
| antiquantOffset | aclTensor (optional) | FP16, BF16 (同 x) | ND | 2 | 同 scale |
| y | aclTensor | FP16, BF16 (同 x) | ND | 2 | (M, N) |
| antiquantGroupSize | int | - | - | - | 32, 64, 128, 256, or multiples of 64 > 128 |

### 10.2 正向用例矩阵 (20 条)

全部命中迁移分支 (A16W4 ND pergroup, RegBase, DAV_3510):

| # | 规模 | M | K | N | groupSize | xDtype | transB | hasOffset | 对齐状态 | 目标路由 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 小 | 16 | 64 | 16 | 64 | FP16 | false | false | 全对齐 | RegBase W4 ND pergroup |
| 2 | 小 | 16 | 64 | 32 | 32 | FP16 | false | false | 全对齐 | RegBase W4 ND pergroup (gs=32) |
| 3 | 小 | 16 | 128 | 16 | 128 | FP16 | false | true | 全对齐 | RegBase W4 ND pergroup (gs=128, offset) |
| 4 | 小 | 32 | 64 | 32 | 64 | BF16 | false | false | 全对齐 | RegBase W4 ND pergroup (BF16) |
| 5 | 小 | 16 | 256 | 16 | 256 | FP16 | false | true | 全对齐 | RegBase W4 ND pergroup (gs=256, offset) |
| 6 | 小 | 17 | 65 | 17 | 64 | FP16 | false | false | 非对齐 M/K/N | RegBase W4 ND pergroup (tail) |
| 7 | 中 | 128 | 512 | 128 | 64 | FP16 | false | false | 全对齐 | RegBase W4 ND pergroup |
| 8 | 中 | 128 | 512 | 256 | 128 | FP16 | false | true | 全对齐 | RegBase W4 ND pergroup (gs=128, offset) |
| 9 | 中 | 256 | 1024 | 128 | 64 | BF16 | false | false | 全对齐 | RegBase W4 ND pergroup (BF16, 大 M) |
| 10 | 中 | 128 | 512 | 128 | 32 | FP16 | false | false | 全对齐 | RegBase W4 ND pergroup (gs=32) |
| 11 | 中 | 64 | 512 | 256 | 256 | FP16 | false | true | 全对齐 | RegBase W4 ND pergroup (gs=256, offset) |
| 12 | 中 | 129 | 513 | 129 | 64 | FP16 | false | false | 非对齐 M/K/N | RegBase W4 ND pergroup (tail) |
| 13 | 大 | 512 | 2048 | 512 | 64 | FP16 | false | false | 全对齐 | RegBase W4 ND pergroup |
| 14 | 大 | 512 | 2048 | 512 | 128 | FP16 | false | true | 全对齐 | RegBase W4 ND pergroup (gs=128, offset) |
| 15 | 大 | 1024 | 4096 | 512 | 64 | BF16 | false | false | 全对齐 | RegBase W4 ND pergroup (BF16, 大 M) |
| 16 | 大 | 512 | 2048 | 256 | 256 | FP16 | false | true | 全对齐 | RegBase W4 ND pergroup (gs=256, offset) |
| 17 | 大 | 512 | 4096 | 512 | 128 | FP16 | true | false | 全对齐 | RegBase W4 ND pergroup (transB) |
| 18 | 大 | 512 | 4096 | 512 | 128 | FP16 | true | true | 全对齐 | RegBase W4 ND pergroup (transB, offset) |
| 19 | 大 | 513 | 2049 | 513 | 64 | FP16 | false | false | 非对齐 M/K/N | RegBase W4 ND pergroup (tail) |
| 20 | 大 | 256 | 2048 | 512 | 192 | FP16 | false | false | 全对齐 | RegBase W4 ND pergroup (gs=192, gt128) |

覆盖:
- 小 shape 6 条 (#1-6), 中 shape 6 条 (#7-12), 大 shape 8 条 (#13-20)
- groupSize: 32 (#2,10), 64 (#1,4,6,7,9,12,13,15,19), 128 (#3,8,14,17,18), 256 (#5,11,16), 192/gt128 (#20)
- transB: false (#1-16,19,20), true (#17,18)
- hasOffset: false (#1,2,4,6,7,9,10,12,13,15,17,19,20), true (#3,5,8,11,14,16,18)
- dtype: FP16 (大多数), BF16 (#4,9,15)
- 对齐: 全对齐 (大多数), 非对齐 (#6,12,19)

### 10.3 fallback/非法用例 (20 条之外)

| # | 类型 | 场景 | 预期 |
|---|---|---|---|
| F1 | fallback | INT8 weight, ND, pergroup | 路由到 A16W8 Blaze (非本分支) |
| F2 | fallback | INT4 weight, NZ format | 路由到 W4 NZ path (非本分支) |
| F3 | fallback | per-channel antiquant | 路由到 per-channel path (非本分支) |
| F4 | fallback |量化输出 (quantType != NONE) | 路由到 quant path (非本分支) |
| I1 | 非法 | 空 tensor | 拒绝 |
| I2 | 非法 | groupSize=0 | 拒绝 |
| I3 | 非法 | groupSize=48 (非 32 的倍数且非 64 的倍数) | 拒绝 |
| I4 | 非法 | K 不为 groupSize 的合法值 | 拒绝 |

### 10.4 oracle 和阈值
- oracle: CPU golden (FP32 参考计算: weight dequant → matmul)
- 阈值: FP16 rtol=1e-3, atol=1e-3; BF16 rtol=1e-2, atol=1e-2
- 合同: source vs candidate (主门禁); source vs golden, candidate vs golden (辅助)

## 11. 构建、Host Tiling、产物/路由证明、ACLNN 功能 A/B、性能 A/B 和 Review 计划

- 构建: ASCEND_HOME_PATH=overlay bash build.sh --ops=weight_quant_batch_matmul_v2 --soc=ascend950 --opkernel
- Host Tiling: 原仓 tiling 不变, Blaze adapter 机械映射
- 产物/路由: 独立 OPP 安装, 逐例检查 TilingKey 和 kernel symbol
- ACLNN 功能 A/B: source vs candidate, 同一输入 bin, 20 条正向 + 4 条 fallback + 4 条非法
- 性能 A/B: 20 条正向, 交错运行, 逐例报告 median/P95/ratio
- Review: 最终 SHA 双向 Review + Convention 逐条

## 12. 风险、未知项和需要用户决定的 IMPLEMENTATION_DRIFT

- **风险 1**: CAST_S4_TO_F16_TRAIT 是否直接支持 BF16 输出 — 需在 G2 编译时验证
- **风险 2**: 源 W4 VF 路径的 groupSize 专用逻辑（尤其 odd64 和 gt128）在 Blaze tile 中的地址计算是否完全等价 — 需在 G3 Review 时逐条核对
- **风险 3**: Blaze BlockScheduler 事件流与源 IterMatmulOut 的 K 因子同步是否完全等价 — 需在 G3 Review 时核对
- **无 IMPLEMENTATION_DRIFT**: 所有差异均为 STRUCTURAL_MOVE / API_MECHANICAL / MATMUL_EXPANSION / FRAMEWORK_GLUE

## 绑定
- 源 SHA: a2c611ac227518f195589ca0ec624cdf3a82e8d2
- ops-tensor 基线 SHA: 790fd90832373c4a4cb3fb23dfedf6a643853bc4
- Convention SHA256: 7008720ad79a0ee922c3bcc15a522a8aa381d56c68de91c5765fb4e25937066e
- 验证矩阵 SHA256: TBD (报告写入后计算)
