/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// GruBlockCell host tiling（arch35 / Ascend 950）。
//
// 流程：五道校验 gate（dtype → format → rank/dims → shape 七条 → 维度上界）
//   → 平台容量（PlatformCaps 三级取值）→ UB 预算反推每核行数 sM
//   → batch 行多核切分（满行切 / 超核域商余分核）→ 片上布局决策
//   （ComputeLayoutDecision）→ 容量后置验算（CheckLayoutCapacity）
//   → 填 TilingData + SetBlockDim/SetTilingKey。
// fp32-only 单档，tilingKey 恒 0。非法输入一律 GRAPH_FAILED 干净拒绝（不下发设备）。
// 决策与验算的不变式由 tests/ut/op_host/arch35/test_gru_block_cell_tiling.cpp 固化。

#include "register/op_def_registry.h"             // IMPL_OP_OPTILING, OP_ADD
#include "op_common/log/log.h"                    // OP_LOGE, OP_LOGI, OP_CHECK_NULL_WITH_CONTEXT
#include "op_common/op_host/util/platform_util.h" // PlatformAscendC（含 tiling/platform/platform_ascendc.h）
#include "../../op_kernel/arch35/gru_block_cell_tiling_struct.h" // GruBlockCellTilingData
#include "../../op_kernel/arch35/gru_block_cell_struct.h"        // GRU_BLOCK_CELL_TPL_FP32 / GET_TPL_TILING_KEY
#include "gru_block_cell_tiling_arch35.h"                        // GruBlockCellCompileInfo

#include <algorithm>

namespace optiling {

// ---------------------------------------------------------------------------
// gru_block_cell helpers — 切分公式（fp32-only 单分支 tilingKey=0）
// ---------------------------------------------------------------------------
namespace gru_block_cell {

// 输入数量（x/hPrev/wRu/wC/bRu/bC，均 REQUIRED）
constexpr size_t INPUT_NUM = 6;
constexpr size_t OUTPUT_NUM = 4;
// M 分形 16 对齐
constexpr int64_t ALIGN_M = 16;
// Mmad baseN=16 对齐：H<16 小 N pad（运行时参数不进 tilingKey）
// 每核行数下限（M 分形保底 16 行，H 无上限机理的兜底）
constexpr int64_t MIN_ROWS_PER_CORE = 16;
// fp32 元素字节数
constexpr int64_t BYTES_PER_FP32 = 4;
// 激活平面数（r/u/hr/hp/t1 共 5 个 [sM,H] plane，S5-S6 峰值）
constexpr int64_t ACT_PLANE_NUM = 5;
// [V6] 片上容量上限（dav_3510，kernel 侧 CAP_L0C/UB_AVAIL 同源；int64_t
// 承载，if 比较与 OP_LOGE %ld 实参两处复用，保证占位符类型逐位一致）
// AIV UB 取 3510 官方 TOTAL_UB_SIZE=248KB（物理 256KB−8KB TMP 预留；kernel 侧
// AscendC::TOTAL_UB_SIZE 同源）——原 196608B 为 2201 代取值。
// （T1：决策公式常量统一为共享头 GRU_TIL_*——见 gru_block_cell_tiling_struct.h；
// 本文件原 [V6] 复刻常量块已删除）

inline int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

inline int64_t AlignUp(int64_t v, int64_t f) { return CeilDiv(v, f) * f; }

inline int64_t AlignDown(int64_t v, int64_t f) { return (v / f) * f; }

// ---------------------------------------------------------------------------
// CheckDtypeAllFp32 — dtype gate：6 输入全 fp32（fp32-only 单档，tilingKey 恒 0），
// 非 fp32 / 混合 dtype 拒绝。经 GetInputDesc 取 dtype（GetInputTensor 的 desc
// 有效性无框架保证）。输出 dtype 同点设防，但 GEIR 在线流程实测不透传声明输出
// desc（框架缺口），该分支只对透传的流程生效；desc 缺失不视为违规。
// ---------------------------------------------------------------------------
static bool CheckDtypeAllFp32(gert::TilingContext* context)
{
    for (size_t i = 0; i < INPUT_NUM; ++i) {
        const auto* inputDesc = context->GetInputDesc(i);
        if (inputDesc == nullptr) {
            OP_LOGE(context->GetNodeName(), "input[%zu] desc is null", i);
            return false;
        }
        if (inputDesc->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE(context->GetNodeName(), "dtype mismatch: input[%zu] must be fp32, cur dtype=%d", i,
                    static_cast<int32_t>(inputDesc->GetDataType()));
            return false;
        }
    }
    // 输出 dtype 防御性同检（[V7] 同族框架透传缺口登记：TTK kernel/geir 实测
    // 声明输出 dtype 经参数泛化/图层 cast 修复，不送达算子——本门对透传声明
    // dtype 的流程（aclnn 描述符/后续 GE 版本）生效；desc 缺失不视为违规）。
    // 算子侧输出契约真值：proto TensorType({DT_FLOAT})（vendor 注册 .so 实编
    // 自 op_graph 源 merge，非 autogen ALL() 头文件）+ ops-info float32。
    for (size_t k = 0; k < OUTPUT_NUM; ++k) {
        const auto* outputDesc = context->GetOutputDesc(k);
        if (outputDesc == nullptr) {
            continue;
        }
        if (outputDesc->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE(context->GetNodeName(), "dtype mismatch: output[%zu] must be fp32, cur dtype=%d", k,
                    static_cast<int32_t>(outputDesc->GetDataType()));
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// CheckFormatAllNd — [V2] format gate
//
// 全输入 ND（OpDef 仅声明 ND，此处 tiling 期防御性复检，origin/storage 双查）。
// format 与 dtype 同一 API 风险根，一并迁移至
// GetInputDesc（CompileTimeTensorDesc::GetStorageFormat/GetOriginFormat）。
// ---------------------------------------------------------------------------
static bool CheckFormatAllNd(gert::TilingContext* context)
{
    for (size_t i = 0; i < INPUT_NUM; ++i) {
        const auto* inputDesc = context->GetInputDesc(i);
        if (inputDesc == nullptr) {
            OP_LOGE(context->GetNodeName(), "input[%zu] desc is null", i);
            return false;
        }
        if (inputDesc->GetStorageFormat() != ge::FORMAT_ND || inputDesc->GetOriginFormat() != ge::FORMAT_ND) {
            OP_LOGE(context->GetNodeName(), "format not supported: input[%zu] must be ND, storage=%d origin=%d", i,
                    static_cast<int32_t>(inputDesc->GetStorageFormat()),
                    static_cast<int32_t>(inputDesc->GetOriginFormat()));
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// CheckShapeAndGetDims — rank / dims / shape 七条布局校验，通过后回填 B/I/H：
//   rank：x/hPrev/wRu/wC 为 2，bRu/bC 为 1
//   dims：B/I/H ∈ [1, 2^31−1]（下界拒空 tensor；上界为 int64→uint32 窄化回绕防线）
//   shape：dim0(x)==dim0(hPrev)、wRu==[I+H,2H]、wC==[I+H,H]、bRu==[2H]、bC==[H]
//
// bRu/bC 的 rank-2 [1,N] 广播视图（spec rank_range [1,2]）**维持拒绝**：InferShape
// 已放行，但 GEIR 在线图路对 rank-2 size-1 视图输入的投递有框架层缺陷——tiling
// 放行后 pass1（c/h）数值损坏而 pass0（r/u）正常，与 bias 取值无关（零偏置仍错、
// wC=0 恢复），仅改输入声明形状即可复现/消失；原版 kernel 加同样放行亦逐位复现。
// 在本 gate 放行 = 把干净的 GRAPH_FAILED 变成静默错数，严格更差。待框架侧裁定后
// 再放开（[1,N] 与 [N] 的 ND 连续存储逐字节同布局，kernel 平表读取无需改动）。
// ---------------------------------------------------------------------------
static bool CheckShapeAndGetDims(gert::TilingContext* context, int64_t& batchSize, int64_t& inputSize,
                                 int64_t& hiddenSize)
{
    const gert::StorageShape* shapes[INPUT_NUM] = {nullptr};
    for (size_t i = 0; i < INPUT_NUM; ++i) {
        shapes[i] = context->GetInputShape(i);
        if (shapes[i] == nullptr) {
            OP_LOGE(context->GetNodeName(), "input[%zu] shape is null", i);
            return false;
        }
    }
    // [V3] rank：x/hPrev/wRu/wC rank=2
    for (size_t i = 0; i < 4; ++i) {
        if (shapes[i]->GetStorageShape().GetDimNum() != 2) {
            OP_LOGE(context->GetNodeName(), "rank mismatch: input[%zu] must be rank 2", i);
            return false;
        }
    }
    // [V3] rank：bRu/bC rank=1（rank-2 [1,N] 广播视图的处置见上方函数头注释）
    for (size_t i = 4; i < INPUT_NUM; ++i) {
        if (shapes[i]->GetStorageShape().GetDimNum() != 1) {
            OP_LOGE(context->GetNodeName(), "rank mismatch: input[%zu] must be rank 1", i);
            return false;
        }
    }
    // [V4] dims：B/I/H >= 1；B <= 2^31−1（窄化回绕防线 + K=I+H 加法安全），
    // I/H <= 65535（README 声明输入域，与 B 口径分界拦截）。H 上界与 B/I 同为
    // 显式防线：容量 gate [V6] 的 int64 乘法在 H > ~3.8e17 时溢出转负 → 比较
    // 恒 false 假放行 → kernel 入口防御早退 → 四输出不写的静默错数路径；
    // 声明域上限拦截后该窗口不可达
    batchSize = shapes[0]->GetStorageShape().GetDim(0);
    inputSize = shapes[0]->GetStorageShape().GetDim(1);
    hiddenSize = shapes[1]->GetStorageShape().GetDim(1);
    if (batchSize < 1 || inputSize < 1 || hiddenSize < 1) {
        OP_LOGE(context->GetNodeName(), "invalid dims: B/I/H must be >= 1, cur B=%ld I=%ld H=%ld", batchSize, inputSize,
                hiddenSize);
        return false;
    }
    if (batchSize > GRU_BLOCK_CELL_MAX_DIM || inputSize > GRU_BLOCK_CELL_MAX_INPUT ||
        hiddenSize > GRU_BLOCK_CELL_MAX_INPUT) {
        OP_LOGE(context->GetNodeName(),
                "invalid dims: B must be <= %ld (kernel uint32 layout bound), I/H must be <= %ld "
                "(declared input domain), cur B=%ld I=%ld H=%ld",
                GRU_BLOCK_CELL_MAX_DIM, GRU_BLOCK_CELL_MAX_INPUT, batchSize, inputSize, hiddenSize);
        return false;
    }
    // [V5] shape 七条：dim0(x)==dim0(hPrev)
    if (shapes[1]->GetStorageShape().GetDim(0) != batchSize) {
        OP_LOGE(context->GetNodeName(), "shape mismatch: dim0(x)=%ld != dim0(hPrev)=%ld", batchSize,
                shapes[1]->GetStorageShape().GetDim(0));
        return false;
    }
    // wRu == [I+H, 2H]
    if (shapes[2]->GetStorageShape().GetDim(0) != inputSize + hiddenSize ||
        shapes[2]->GetStorageShape().GetDim(1) != 2 * hiddenSize) {
        OP_LOGE(context->GetNodeName(), "shape mismatch: wRu must be [%ld,%ld], cur [%ld,%ld]", inputSize + hiddenSize,
                2 * hiddenSize, shapes[2]->GetStorageShape().GetDim(0), shapes[2]->GetStorageShape().GetDim(1));
        return false;
    }
    // wC == [I+H, H]
    if (shapes[3]->GetStorageShape().GetDim(0) != inputSize + hiddenSize ||
        shapes[3]->GetStorageShape().GetDim(1) != hiddenSize) {
        OP_LOGE(context->GetNodeName(), "shape mismatch: wC must be [%ld,%ld], cur [%ld,%ld]", inputSize + hiddenSize,
                hiddenSize, shapes[3]->GetStorageShape().GetDim(0), shapes[3]->GetStorageShape().GetDim(1));
        return false;
    }
    // bRu == [2H]
    if (shapes[4]->GetStorageShape().GetDim(0) != 2 * hiddenSize) {
        OP_LOGE(context->GetNodeName(), "shape mismatch: bRu must be [%ld], cur [%ld]", 2 * hiddenSize,
                shapes[4]->GetStorageShape().GetDim(0));
        return false;
    }
    // bC == [H]
    if (shapes[5]->GetStorageShape().GetDim(0) != hiddenSize) {
        OP_LOGE(context->GetNodeName(), "shape mismatch: bC must be [%ld], cur [%ld]", hiddenSize,
                shapes[5]->GetStorageShape().GetDim(0));
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// ComputeLayoutDecision — 片上布局决策的唯一实现（kernel 侧无对应公式）。约束依据：
// - mChunk：UB 预算反推，口径 = GRU_TIL_STATIC_PLANES（须与 CheckLayoutCapacity
//   同源同值，分叉会导致 UB 闲置或误拒）。只切 M 维 → 数值与块数无关。
//   L0A 钳位 880 行：实测 mChunk=1024 触发 LOAD2D WRITE_OVERFLOW，(55,64] 分形域未表征。
// - nL0c/sliced：mAligned×nAl ≤ L0C 即单片，超出按 nL0c 列片循环。⚠ 不止大 H
//   触发：nAl 小但 mChunk 大时同样列片（H=1024/mChunk=880 → nL0c=73）。
// - nSlice/kc：nSlice 先钳 min(nAl,1024)——NZ 分形行对齐 16 使 L0B 占用下限为
//   nAl×16，nAl>1024 必超 64KB；kc 按片宽反推（≥16）。
// - cGroups/kg（split-K 精度分组）：fp32 L0C 顺序累加噪声 rms 随 K 线性（实测
//   K=512/1024/2048 → 2.2/3.6/6.0e-7），会击穿近零输出的 atol=1e-6（c 直接超差；
//   r/u 经 σ 压缩后以 2.4e-7 级残差经 h⊙r 回流进 c 成主导项）。组宽取 16（评估过
//   64：rms≈1.1e-7@K=2048 仅 9σ 贴线）；kg 须 16 对齐（SplitA 列块偏移需 k/8 整数）；
//   x/h 段各自从 0 起分组（K 融合边界 k0−I 在 I 非 8 倍时不可表达）；组间由 AIV
//   Neumaier 补偿合并 → rms/√P。
// ---------------------------------------------------------------------------
// PlatformCaps — 决策与容量验算共用的平台口径。取值三级：① 在线查询
// GetPlatformInfo() ② 编译期快照 GruBlockCellCompileInfo ③ GRU_TIL_* 常量兜底；
// 逐字段独立回退（某项查询返回 0 时只该项落常量，不整体失败）。
struct PlatformCaps {
    int64_t coreNum; // AIC 核数（blockDim 口径）
    int64_t ubSize;  // AIV UB 字节
    int64_t l1Size;  // L1/CBUF 字节
    int64_t l0bSize; // L0B 字节
    int64_t l0cSize; // L0C/CO1 字节
};

// ---------------------------------------------------------------------------
struct LayoutDecision {
    int64_t padHidden;
    int64_t nAl;
    int64_t nSlice;
    int64_t kc;
    int64_t nL0c;
    bool sliced;
    int64_t mChunk;
    int64_t cGroups;
    int64_t cGroupsX;
    int64_t kgX;
    int64_t cGroupsH;
    int64_t kgH;
};

static LayoutDecision ComputeLayoutDecision(int64_t inputSize, int64_t hiddenSize, int64_t rowsPerCore,
                                            const PlatformCaps& caps)
{
    LayoutDecision d;
    d.padHidden = gru_block_cell::AlignUp(hiddenSize, GRU_TIL_C0F);   // ≥ 8（H ≥ 1）
    d.nAl = gru_block_cell::AlignUp(d.padHidden, GRU_TIL_CUBE_BLOCK); // L0C N 分形对齐
    // mChunk：UB 预算反推（GRU_TIL_STATIC_PLANES 宽口径，与 CheckLayoutCapacity
    // 同源）+ L0A 880 钳位。perRow = 8 平面 × Hp × 4B + msk 摊销 Hp/8；
    // splitM 下每 AIV 持 CeilDiv(mChunk,2) 行，故 mChunk = 2 × budget。
    const int64_t perRowBytes = GRU_TIL_STATIC_PLANES * d.padHidden * gru_block_cell::BYTES_PER_FP32 +
                                d.padHidden / GRU_TIL_BITS_PER_BYTE;
    int64_t budget = (caps.ubSize > GRU_TIL_UB_RESERVE + perRowBytes) ?
                         (caps.ubSize - GRU_TIL_UB_RESERVE) / perRowBytes :
                         1;
    if (budget < 1) {
        budget = 1;
    }
    d.mChunk = std::min(rowsPerCore, 2 * budget);
    d.mChunk = std::min(d.mChunk, GRU_TIL_CAP_L0A_ROWS);
    if (d.mChunk < 1) {
        d.mChunk = 1; // B=1 / rowsTail=1 兜底
    }
    // nL0c/sliced：L0C 满幅判定
    const int64_t mAligned = gru_block_cell::AlignUp(d.mChunk, GRU_TIL_CUBE_BLOCK);
    if (mAligned * d.nAl <= caps.l0cSize / gru_block_cell::BYTES_PER_FP32) {
        d.nL0c = d.nAl;
    } else {
        d.nL0c = caps.l0cSize / gru_block_cell::BYTES_PER_FP32 / mAligned; // 16 整除
    }
    d.sliced = (d.nAl > d.nL0c);
    // nSlice/kc：B-tile [kc, nSlice] 同驻 L0B 与 L1
    d.nSlice = std::min(d.nAl, caps.l0bSize / (gru_block_cell::BYTES_PER_FP32 * GRU_TIL_CUBE_BLOCK));
    const int64_t kcCap = caps.l0bSize / (gru_block_cell::BYTES_PER_FP32 * d.nSlice);
    d.kc = (kcCap / GRU_TIL_CUBE_BLOCK) * GRU_TIL_CUBE_BLOCK;
    if (d.kc < GRU_TIL_CUBE_BLOCK) {
        d.kc = GRU_TIL_CUBE_BLOCK;
    }
    // cGroups：split-K 精度分组
    d.cGroupsX = gru_block_cell::CeilDiv(inputSize, GRU_TIL_C_GROUP_ROWS);
    if (d.cGroupsX < 1) {
        d.cGroupsX = 1;
    }
    d.kgX = gru_block_cell::AlignUp(gru_block_cell::CeilDiv(inputSize, d.cGroupsX), GRU_TIL_CUBE_BLOCK);
    d.cGroupsX = gru_block_cell::CeilDiv(inputSize, d.kgX);
    d.cGroupsH = gru_block_cell::CeilDiv(hiddenSize, GRU_TIL_C_GROUP_ROWS);
    if (d.cGroupsH < 1) {
        d.cGroupsH = 1;
    }
    d.kgH = gru_block_cell::AlignUp(gru_block_cell::CeilDiv(hiddenSize, d.cGroupsH), GRU_TIL_CUBE_BLOCK);
    d.cGroupsH = gru_block_cell::CeilDiv(hiddenSize, d.kgH);
    d.cGroups = d.cGroupsX + d.cGroupsH; // ≥ 2（I/H 各至少 1 组）
    return d;
}

// ---------------------------------------------------------------------------
// CheckLayoutCapacity — 以 ComputeLayoutDecision 的**真实决策值**做后置容量验算
// （不能用极限口径建模：sliced 布局、mChunk>2 时 aH 随 CeilAlign(mChunk,16) 增大、
// nAl≤1024 的列片触发都会使建模失真）。超界即设备域越界（EZ9999），此处前置
// 干净拒绝（GRAPH_FAILED）。两道界：
// - L1（最紧，决定支持域 Hp ≤ 6896）：aX 流式槽 + aH 全幅回灌槽（[mChunk,Hp]，
//   H 向不可分片——Mmad 需整幅 A）+ b 片驻槽 + bias（sliced 共享槽 / 否则全宽×3）。
// - UB（per AIV）：GRU_TIL_STATIC_PLANES(8) 个全宽平面 + msk，与 kernel Bump 分配
//   逐项对应。⚠ 8 是**含 t1/t2 scratch 的总宽口径**，不可再叠加 scratch 项
//   （曾双重计数导致 H=6896 误拒：算出 276704 而真实足迹 221536）。
//   UT 以独立复算断言本项，防口径再分叉。
// ---------------------------------------------------------------------------
static bool CheckLayoutCapacity(gert::TilingContext* context, const LayoutDecision& d, const PlatformCaps& caps)
{
    const int64_t btAlign = 64;
    const int64_t aXBytes = gru_block_cell::CeilDiv(d.kgX, GRU_TIL_C0F) *
                            gru_block_cell::AlignUp(d.mChunk, GRU_TIL_CUBE_BLOCK) * GRU_TIL_C0F *
                            gru_block_cell::BYTES_PER_FP32;
    const int64_t aHBytes = gru_block_cell::CeilDiv(d.padHidden, GRU_TIL_C0F) *
                            gru_block_cell::AlignUp(d.mChunk, GRU_TIL_CUBE_BLOCK) * GRU_TIL_C0F *
                            gru_block_cell::BYTES_PER_FP32;
    const int64_t bBytes = caps.l0bSize;
    const int64_t biasBytes = d.sliced ? gru_block_cell::AlignUp(d.nL0c * gru_block_cell::BYTES_PER_FP32, btAlign) :
                                         3 * gru_block_cell::AlignUp(d.nAl * gru_block_cell::BYTES_PER_FP32, btAlign);
    const int64_t l1Bytes = aXBytes + aHBytes + bBytes + biasBytes;
    const int64_t rowsMax = (d.mChunk + 1) / 2;
    const int64_t planeElems = rowsMax * d.padHidden;
    const int64_t mskBytes = gru_block_cell::CeilDiv(planeElems, GRU_TIL_BITS_PER_BYTE) * 1; // 1 bit/元素
    const int64_t mskBytesAligned = gru_block_cell::AlignUp(mskBytes, 32);                   // Bump 32B 对齐
    const int64_t ubBytes = GRU_TIL_STATIC_PLANES * planeElems * gru_block_cell::BYTES_PER_FP32 + mskBytesAligned;
    if (l1Bytes > caps.l1Size || ubBytes > caps.ubSize - GRU_TIL_UB_RESERVE) {
        OP_LOGE(context->GetNodeName(),
                "layout capacity exceeded: L1=%ld (cap %ld) UB=%ld (cap %ld); on-chip domain caps Hp at 6896 "
                "(aH full-width feedback tile, no-GM-workspace), beyond requires design ruling",
                l1Bytes, caps.l1Size, ubBytes, caps.ubSize - GRU_TIL_UB_RESERVE);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// ReadPlatform — 平台信息（GetPlatformInfo）
//
// coreNum 取 Cube（AIC）核数：「coresUsed ≤ Cube 核数」——
// __mix__(1,2) 下 blockDim 以 AIC 块为单位（1 AIC : 2 AIV 由固有配比承载）。
// ubSize 为 AIV 侧可用 UB 字节数（arch35 248KB 量级，3510 官方 TOTAL_UB_SIZE；平台查询为权威来源）。
// ---------------------------------------------------------------------------
static bool ReadPlatformCaps(gert::TilingContext* context, PlatformCaps& caps)
{
    // ③ 常量兜底（先填，后逐级覆盖）
    caps.coreNum = 0; // 核数无常量兜底——必须来自①或②（blockDim 不可臆测）
    caps.ubSize = GRU_TIL_AIV_UB;
    caps.l1Size = GRU_TIL_CAP_L1;
    caps.l0bSize = GRU_TIL_CAP_L0B;
    caps.l0cSize = GRU_TIL_CAP_L0C;

    // ② 编译期快照（A5：让 TilingPrepare 的注册真正产生价值）
    const auto* compileInfo = reinterpret_cast<const GruBlockCellCompileInfo*>(context->GetCompileInfo());
    if (compileInfo != nullptr) {
        if (compileInfo->coreNum > 0) {
            caps.coreNum = static_cast<int64_t>(compileInfo->coreNum);
        }
        if (compileInfo->ubSize > 0) {
            caps.ubSize = static_cast<int64_t>(compileInfo->ubSize);
        }
        if (compileInfo->l1Size > 0) {
            caps.l1Size = static_cast<int64_t>(compileInfo->l1Size);
        }
        if (compileInfo->l0bSize > 0) {
            caps.l0bSize = static_cast<int64_t>(compileInfo->l0bSize);
        }
        if (compileInfo->l0cSize > 0) {
            caps.l0cSize = static_cast<int64_t>(compileInfo->l0cSize);
        }
    }

    // ① 运行期在线查询（最高优先，覆盖①②）
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto platform = platform_ascendc::PlatformAscendC(platformInfo);
        const int64_t aic = static_cast<int64_t>(platform.GetCoreNumAic());
        if (aic > 0) {
            caps.coreNum = aic;
        }
        uint64_t v = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, v);
        if (v > 0) {
            caps.ubSize = static_cast<int64_t>(v);
        }
        v = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, v);
        if (v > 0) {
            caps.l1Size = static_cast<int64_t>(v);
        }
        v = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, v);
        if (v > 0) {
            caps.l0bSize = static_cast<int64_t>(v);
        }
        v = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, v);
        if (v > 0) {
            caps.l0cSize = static_cast<int64_t>(v);
        }
    }

    if (caps.coreNum <= 0) {
        OP_LOGE(context->GetNodeName(),
                "platform coreNum unavailable (online query and compileInfo both missing); cannot derive blockDim");
        return false;
    }
    OP_LOGI(context->GetNodeName(), "[GruBlockCell] caps coreNum=%ld ub=%ld l1=%ld l0b=%ld l0c=%ld", caps.coreNum,
            caps.ubSize, caps.l1Size, caps.l0bSize, caps.l0cSize);
    return true;
}

// ---------------------------------------------------------------------------
// ComputeRowsPerCoreByUbBudget — UB 预算反推每核行数 sM（fp32 唯一路径）
//
// perRowBytes = (ruBar drain 2H + cBar drain H + 5 激活平面 H) × fp32 字节
// = 32H（峰值工作集）
// sM = max(16, min(B, AlignDown(ubSize / perRowBytes, 16)))
// （M 分形 16 对齐 + 16 行下限；H 增大 → sM 自动缩小，H 无上限的机理）
// ---------------------------------------------------------------------------
static int64_t ComputeRowsPerCoreByUbBudget(int64_t batchSize, int64_t hiddenSize, int64_t ubSize)
{
    const int64_t perRowBytes = (2 * hiddenSize + hiddenSize + ACT_PLANE_NUM * hiddenSize) * BYTES_PER_FP32; // = 32H
    const int64_t sMub = AlignDown(ubSize / perRowBytes, ALIGN_M);
    return std::max(MIN_ROWS_PER_CORE, std::min(batchSize, sMub));
}

// ---------------------------------------------------------------------------
// MultiCoreSplitRows — batch 行多核切分（块间零跨核栅栏）。两种编码：
//   splitMode=0 满行切：rowsPerCore=sM、coresUsed=CeilDiv(B,sM)、rowsTail=尾核行数
//   splitMode=1 商余分核：B 均摊到全部 aicNum 核（前 rem 核各 q+1 行，余 q 行），
//                        rowsPerCore=q、rowsTail=rem、coresUsed=aicNum
// ⚠ coresUsed 必须 ≤ 物理 cluster 数：GEIR 图模式在 SetScheduleMode(1)（MIX batch
// 派发，跨核握手正确性所必需）下，超配块使 AIC/AIV batch 无法全量常驻 → 跨核握手
// 停摆（实测 B=8083/sM=16 → blockDim=506 ≫ 28：NPU util 99% / Aicore 0%，>300s
// 零前进；同 tiling 经 kernel 直启通路 24.6s PASS，佐证 kernel 本身健康）。
// 故 raw=CeilDiv(B,sM) 超核时切换到商余分核（核间负载差 ≤1 行）。
// 满行切为权威读法：切分仅由 (B,H,ubSize) 决定，coreNum 不参与（同 shape 切分
// 为纯函数）。H 维不参与分核（串行依赖在步内不在行间）。
// ---------------------------------------------------------------------------
struct RowSplit {
    int64_t rowsPerCore; // 每核主行数（= sM，对齐到 16 的 M 分形）
    int64_t rowsTail;    // 尾核行数
    int64_t coresUsed;   // 实际启用核数（blockDim）
    int64_t splitMode; // 0=满行切（尾核 rowsTail 行）1=商余分核（q/q+1 全核均摊）——T1 显式编码
};

static RowSplit MultiCoreSplitRows(int64_t batchSize, int64_t sM, int64_t coreNum)
{
    RowSplit r;
    const int64_t aicNum = (coreNum < 1) ? 1 : coreNum; // 平台查询防御（除零/空核）
    const int64_t rawCores = CeilDiv(batchSize, sM);
    if (rawCores <= aicNum) {
        // 满行切：rowsPerCore = sM、coresUsed = CeilDiv(B, sM)、尾核收敛余数
        r.rowsPerCore = sM;
        r.coresUsed = rawCores;
        r.rowsTail = batchSize - (r.coresUsed - 1) * r.rowsPerCore;
        r.splitMode = 0;
    } else {
        // 商余分核（超核钳位）：rowsPerCore=商 q（≥ sM ≥ 16）、rowsTail=余 rem
        //   （前 rem 核各 q+1 行，其余 q 行）、coresUsed=aicNum 全核启用
        r.rowsPerCore = batchSize / aicNum;
        r.rowsTail = batchSize % aicNum;
        r.coresUsed = aicNum;
        r.splitMode = 1;
    }
    return r;
}

} // namespace gru_block_cell

// ---------------------------------------------------------------------------
// TilingFuncGruBlockCell — 运行期 tiling 入口。流程：五道 gate → 平台容量
// → sM 预算 → 多核切分 → 布局决策 → 容量验算 → 填 TilingData → SetBlockDim/SetTilingKey。
// ---------------------------------------------------------------------------
static ge::graphStatus TilingFuncGruBlockCell(gert::TilingContext* context)
{
    // arch35 TilingFunc 入口日志（runtime 调度路由检测钩子，plog INFO 可见）
    OP_LOGI(context->GetNodeName(), "Enter TilingFuncGruBlockCell");
    // ---- 五道校验 gate：dtype → format → rank/dims → shape（非法 → 拒绝）----
    if (!gru_block_cell::CheckDtypeAllFp32(context)) {
        return ge::GRAPH_FAILED;
    }
    if (!gru_block_cell::CheckFormatAllNd(context)) {
        return ge::GRAPH_FAILED;
    }
    int64_t batchSize = 0;
    int64_t inputSize = 0;
    int64_t hiddenSize = 0;
    if (!gru_block_cell::CheckShapeAndGetDims(context, batchSize, inputSize, hiddenSize)) {
        return ge::GRAPH_FAILED;
    }

    // 声明输出 shape 冲突拒绝（origin/storage 双查；完全具体且 ≠ [B,H] → 拒）。
    // ⚠ CANN 9.0.0 GEIR 在线流程实测**不透传**声明输出 shape（探针：声明
    // (999,999) 时 origin/storage 均未携带），故本检查当前不触发；保留以对
    // 透传声明的流程（aclnn 描述符 / 后续 GE 版本）生效。InferShape 侧同名检查
    // 已移除（动态同图多次 RunGraph 时上一轮定形输出与用户声明不可区分）；本处
    // 执行点在 InferShape 覆写之后且只核验静态声明，不受该误拒问题影响。
    for (size_t k = 0; k < 4; ++k) {
        const gert::StorageShape* os = context->GetOutputShape(k);
        if (os == nullptr) {
            continue;
        }
        const gert::Shape& st = os->GetStorageShape();
        const gert::Shape& og = os->GetOriginShape();
        auto shapeConflict = [batchSize, hiddenSize](const gert::Shape& s) {
            if (s.GetDimNum() == 0) {
                return false; // 未声明
            }
            for (size_t d = 0; d < s.GetDimNum(); ++d) {
                if (s.GetDim(d) < 0) {
                    return false; // 含未知维（动态声明）
                }
            }
            return s.GetDimNum() != 2 || s.GetDim(0) != batchSize || s.GetDim(1) != hiddenSize;
        };
        if (shapeConflict(st) || shapeConflict(og)) {
            OP_LOGE(context->GetNodeName(),
                    "shape mismatch: output[%zu] declared shape conflicts with inferred [%ld,%ld] (storage rank=%zu "
                    "origin rank=%zu)",
                    k, batchSize, hiddenSize, st.GetDimNum(), og.GetDimNum());
            return ge::GRAPH_FAILED;
        }
    }

    // ---- 平台容量（在线查询 → compileInfo 快照 → 常量兜底，三级取值）----
    gru_block_cell::PlatformCaps caps;
    if (!gru_block_cell::ReadPlatformCaps(context, caps)) {
        return ge::GRAPH_FAILED;
    }

    // ---- UB 预算反推每核行数 sM ----
    const int64_t sM = gru_block_cell::ComputeRowsPerCoreByUbBudget(batchSize, hiddenSize, caps.ubSize);

    // ---- batch 行多核切分（rowsPerCore = sM；超核钳位见
    // MultiCoreSplitRows 注释；尾核 / B=1 单核）----
    const gru_block_cell::RowSplit split = gru_block_cell::MultiCoreSplitRows(batchSize, sM, caps.coreNum);

    // ---- T1：片上布局决策（唯一计算点，公式原样平移自原 kernel Layout）+
    // 决策值容量验算（L1 最紧界 ⇒ 支持域 Hp≤6896；UB 按实际分配模型）----
    const gru_block_cell::LayoutDecision d = gru_block_cell::ComputeLayoutDecision(inputSize, hiddenSize,
                                                                                   split.rowsPerCore, caps);
    if (!gru_block_cell::CheckLayoutCapacity(context, d, caps)) {
        return ge::GRAPH_FAILED;
    }

    // ---- FillTilingData：全字段赋值（决策字段 + 切分；化石字段已随 T1 删除）----
    GruBlockCellTilingData* td = context->GetTilingData<GruBlockCellTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);
    td->batchSize = batchSize;
    td->inputSize = inputSize;
    td->hiddenSize = hiddenSize;
    td->rowsPerCore = split.rowsPerCore;
    td->rowsTail = split.rowsTail;
    td->coreNumUsed = split.coresUsed;
    td->splitMode = split.splitMode; // 0=满行切 1=商余分核（kernel RowDispatch 显式编码）
    td->padHidden = d.padHidden;
    td->nAl = d.nAl;
    td->nSlice = d.nSlice;
    td->kc = d.kc;
    td->nL0c = d.nL0c;
    td->sliced = d.sliced ? 1 : 0;
    td->mChunk = d.mChunk;
    td->cGroups = d.cGroups;
    td->cGroupsX = d.cGroupsX;
    td->kgX = d.kgX;
    td->kgH = d.kgH;

    OP_LOGI(context->GetNodeName(),
            "[GruBlockCell] B=%ld I=%ld H=%ld cores=%ld rowsPerCore=%ld tail=%ld sM=%ld splitMode=%ld Hp=%ld nAl=%ld "
            "nSlice=%ld kc=%ld nL0c=%ld sliced=%ld mChunk=%ld cGroups=%ld kgX=%ld kgH=%ld ub=%ld coreNum=%ld",
            td->batchSize, td->inputSize, td->hiddenSize, td->coreNumUsed, td->rowsPerCore, td->rowsTail, sM,
            td->splitMode, td->padHidden, td->nAl, td->nSlice, td->kc, td->nL0c, td->sliced, td->mChunk, td->cGroups,
            td->kgX, td->kgH, caps.ubSize, caps.coreNum);

    // ---- SetBlockDim + SetTilingKey（fp32-only 单档，AIC:AIV=1:2 由
    // __mix__(1,2) 固有配比承载）。setter 返回值逐个校验，失败即拒绝
    // （tiling output 槽位缺失时静默继续会导致 blockDim/tilingKey 未写入
    // 的错误状态）。----
    if (context->SetBlockDim(static_cast<uint32_t>(split.coresUsed)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "failed to set block dim");
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(GET_TPL_TILING_KEY(GRU_BLOCK_CELL_TPL_FP32)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "failed to set tiling key");
        return ge::GRAPH_FAILED;
    }

    // ---- 批调度模式（MIX 跨核握手加固）。kernel 侧 CubeSignalVec/
    // VecSignalCube 的跨核 wait 仅在 AIC 与其 2 AIV 作为 batch 派发时严格
    // 成立（实测：批调度关闭约 6% 概率挂死、开启后 240 次零挂死；本算子
    // 每个 m-chunk 骑 2 轮握手，保险值得这一行）。不改 TilingData 任何
    // 字段。失败必须拒绝而非静默继续——批调度未生效时 MIX 跨核握手按上述
    // 实测表现为运行时挂死，非可诊断报错。----
    if (context->SetScheduleMode(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(),
                "failed to set schedule mode (batch mode required for MIX cross-core handshake)");
        return ge::GRAPH_FAILED;
    }

    // ：无 GM workspace（中间量全走片上：L1 常驻 + UB drain + UB→L1 回灌）
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = 0;
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// TilingPrepareForGruBlockCell — 图编译期平台快照（运行期查询不可用时的回退源）。
// ⚠ coreNum 取 AIC（cluster）数：coresUsed/SetBlockDim 以 AIC 块为单位（MIX
// 1 AIC : 2 AIV 固有配比）。取 GetCoreNumAiv 会使分核上界翻倍 → blockDim 超配
// 物理 cluster → MIX 跨核握手停摆（故障形态见 MultiCoreSplitRows）。
// ---------------------------------------------------------------------------
ge::graphStatus TilingPrepareForGruBlockCell(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<GruBlockCellCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto ap = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ap.GetCoreNumAic();
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    // 容量快照一并落盘，供运行期 GetPlatformInfo() 不可用时回退
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfo->l1Size);
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfo->l0bSize);
    ap.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfo->l0cSize);
    return ge::GRAPH_SUCCESS;
}

// ---------------------------------------------------------------------------
// 注册：运行期 tiling + 编译期平台快照（GruBlockCellCompileInfo 承载）。
// ---------------------------------------------------------------------------
IMPL_OP_OPTILING(GruBlockCell)
    .Tiling(TilingFuncGruBlockCell)
    .TilingParse<GruBlockCellCompileInfo>(TilingPrepareForGruBlockCell);

} // namespace optiling
