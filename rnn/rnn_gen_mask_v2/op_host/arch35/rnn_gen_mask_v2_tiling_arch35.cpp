/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rnn_gen_mask_v2_tiling_arch35.cpp
 * \brief RnnGenMaskV2 tiling实现（ascend950/arch35）
 *
 * 输出seq_mask[t, b, :] = (t < seq_length[b]) ? 1 : 0，shape为[T, B, H]。
 * 纯写带宽受限算子，tiling按行（一行H个元素，行号r = t * B + b）切分：
 * - SCH_BRCB（H按32B块对齐且较小）：按T切核，单行值向量化比较后用Brcb广播扩展到H，指令数最少；
 * - SCH_DUP（通用）：按行切核，行值标量计算后按等值游程Duplicate填充，任意H/B/T均正确。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "rnn_gen_mask_v2/op_kernel/arch35/rnn_gen_mask_v2_tiling_data.h"
#include "rnn_gen_mask_v2/op_kernel/arch35/rnn_gen_mask_v2_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t DIM_SEQ_LEN = 1;
constexpr int64_t DIM_X = 2; // x取前两维作T/B（允许更高维），与canndev标杆一致
constexpr int64_t IDX_ZERO = 0;
constexpr int64_t IDX_ONE = 1;
constexpr int64_t IDX_TWO = 2;
constexpr int64_t INT32_BYTES = 4;
constexpr int64_t FLOAT16_BYTES = 2;
constexpr int64_t FLOAT32_BYTES = 4;
/* ---- 常量分类说明 ----
 * 架构常量（当前Ascend各代向量指令均为32B一个block，与kernel侧BLOCK_BYTES一致）：
 *   UB块大小经GetUbBlockSize(context)获取（当前返回32，后续由平台API接管）。
 * BRCB指令约束（由指令规格推导，非经验值）：
 *   BRCB_GROUP=8             —— Brcb单次repeat取8个源值，各自广播为一个8*32B的dst区；
 *   BRCB_MAX_BLOCKS_PER_ROW=31 —— BrcbRepeatParams.dstRepStride为uint8，dstRepStride=8k<=255 -> k<=31；
 *   MAX_BRCB_TILE_ROWS=2040  —— repeatTime为uint8，255*8=2040行/次调用。
 * 软件启发式（非硬件约束，可按需调整）：
 *   UB_RESERVE_BYTES     —— TPipe队列元数据等预留，从UB预算中扣除；
 *   MAX_DUP_TILE_ROWS    —— DUP单tile行数上限（真实限制是UB预算，此值仅约束单tile规模）；
 *   半数核阈值(CeilDiv(coreNum,2)) —— BRCB按T切核的降级判定，低于它则退化为DUP满核。 */
constexpr int64_t UB_RESERVE_BYTES = 4096;      // TPipe等预留（启发式）
constexpr int64_t MAX_DUP_TILE_ROWS = 2048;     // DUP策略单tile最大行数（启发式）
constexpr int64_t BRCB_MAX_BLOCKS_PER_ROW = 31; // BRCB k上限：dstRepStride(uint8)=8k<=255
constexpr int64_t BRCB_GROUP = 8;               // Brcb单次repeat处理的源值个数（指令规格）

struct RnnGenMaskV2CompileInfo {};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus RnnGenMaskV2TilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    auto seqLenShapePtr = context->GetInputShape(IDX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context, seqLenShapePtr);
    auto xShapePtr = context->GetInputShape(IDX_ONE);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const gert::Shape& seqLenShape = seqLenShapePtr->GetStorageShape();
    const gert::Shape& xShape = xShapePtr->GetStorageShape();

    // seq_length允许标量（BlockLSTM兼容，此时要求B=1避免kernel越界读）或1维
    bool seqLenIsScalar = seqLenShape.IsScalar();
    OP_CHECK_IF(
        !seqLenIsScalar && seqLenShape.GetDimNum() != DIM_SEQ_LEN,
        OP_LOGE(context, "The dim num of seq_length should be 1, but %zu was obtained.", seqLenShape.GetDimNum()),
        return ge::GRAPH_FAILED);
    // x允许不低于2维（仅取前两维作T/B，多余维度不参与），与canndev标杆一致
    OP_CHECK_IF(
        xShape.GetDimNum() < DIM_X,
        OP_LOGE(context, "The dim num of x should not be less than 2, but %zu was obtained.", xShape.GetDimNum()),
        return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* hiddenSizePtr = attrs->GetAttrPointer<int64_t>(IDX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context, hiddenSizePtr);
    int64_t hiddenSize = *hiddenSizePtr;
    OP_CHECK_IF(hiddenSize < 0,
                OP_LOGE(context, "hidden_size should not be negative, but %lld was obtained.", hiddenSize),
                return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(IDX_ONE);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    OP_CHECK_IF(supportedDtype.count(dataType) == 0, OP_LOGE(context, "invalid dtype of x"), return ge::GRAPH_FAILED);

    int64_t timeStep = xShape.GetDim(IDX_ZERO);
    int64_t batchSize = xShape.GetDim(IDX_ONE);
    if (seqLenIsScalar) {
        // 标量seq_length语义上B=1；B>1时kernel将越界读取seq_length，显式拒绝
        OP_CHECK_IF(batchSize != 1,
                    OP_LOGE(context, "When seq_length is scalar, batch size of x should be 1, but %lld was obtained.",
                            batchSize),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(batchSize != seqLenShape.GetDim(IDX_ZERO),
                    OP_LOGE(context, "The length of seq_length(%lld) should be equal to batch size of x(%lld).",
                            seqLenShape.GetDim(IDX_ZERO), batchSize),
                    return ge::GRAPH_FAILED);
    }

    RnnGenMaskV2TilingData* tiling = context->GetTilingData<RnnGenMaskV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(RnnGenMaskV2TilingData), 0, sizeof(RnnGenMaskV2TilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;

    int64_t totalRows = timeStep * batchSize;
    tiling->totalRows = totalRows;
    tiling->batchSize = batchSize;
    tiling->hiddenSize = hiddenSize;

    // 空tensor场景：直接1个核空跑
    if (totalRows <= 0 || hiddenSize == 0) {
        context->SetBlockDim(1);
        ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dataType), static_cast<uint32_t>(RNN_GEN_MASK_V2_SCH_DUP));
        return ge::GRAPH_SUCCESS;
    }

    int64_t typeSize = (dataType == ge::DT_FLOAT16) ? FLOAT16_BYTES : FLOAT32_BYTES;
    // UB块大小从平台工具获取（当前为32B，需与kernel侧BLOCK_BYTES语义一致）
    int64_t blockBytes = static_cast<int64_t>(GetUbBlockSize(context));
    int64_t blockElems = blockBytes / typeSize; // 一个UB block内元素个数
    int64_t ubBudget = static_cast<int64_t>(ubSize) - UB_RESERVE_BYTES;
    int64_t usedCoreNum = 1;
    uint32_t schMode = RNN_GEN_MASK_V2_SCH_DUP;

    // BRCB策略选择条件：H按block对齐、k = H/blockElems在Brcb步长范围内、
    // B为8的倍数（保证scratch按时间步写地址块对齐）、单tile可容纳
    int64_t blocksPerRow = hiddenSize / blockElems;
    bool brcbAligned = (hiddenSize % blockElems == 0) && (blocksPerRow >= 1) &&
                       (blocksPerRow <= BRCB_MAX_BLOCKS_PER_ROW) && (batchSize % BRCB_GROUP == 0);
    // BRCB按T切核：T不足半数核时仅T个核并行（如T=8时只用8/32核），
    // 此时退化为DUP按行切核占满全部核（BRCB的UB约束使受影响输出<2MB，两种策略切换代价可忽略）
    bool tFillsHalfCores = timeStep >= CeilDiv(coreNum, static_cast<int64_t>(2));
    bool useBrcb = false;
    int64_t tileTs = 0;
    if (brcbAligned && tFillsHalfCores) {
        // 每个时间步UB开销：dst双缓冲2*B*H*sz + scratchF B*4 (+ fp16 scratchH B*2)
        // 固定开销：seqLenInt/seqLenFloat/bufA/bufB各B*4
        int64_t fixedBytes = batchSize * INT32_BYTES * 4;
        int64_t scratchBytesPerT = batchSize * FLOAT32_BYTES +
                                   ((dataType == ge::DT_FLOAT16) ? batchSize * FLOAT16_BYTES : 0);
        int64_t bytesPerT = 2 * batchSize * hiddenSize * typeSize + scratchBytesPerT;
        if (fixedBytes + bytesPerT <= ubBudget) {
            tileTs = FloorDiv(ubBudget - fixedBytes, bytesPerT);
            // repeatTime为uint8，单次Brcb最多255 repeats即2040行（BRCB_GROUP*255）
            constexpr int64_t MAX_BRCB_TILE_ROWS = BRCB_GROUP * 255;
            int64_t tileTsByRepeat = FloorDiv(MAX_BRCB_TILE_ROWS, batchSize);
            tileTs = std::min(tileTs, tileTsByRepeat);
            if (tileTs >= 1) {
                useBrcb = true;
            }
        }
    }

    if (useBrcb) {
        // 按时间步T切核，整tile处理
        schMode = RNN_GEN_MASK_V2_SCH_BRCB;
        int64_t tFactor = CeilDiv(timeStep, coreNum);
        usedCoreNum = CeilDiv(timeStep, tFactor);
        tiling->blockFactor = tFactor;
        tiling->tileFactor = tileTs;
    } else {
        // 通用策略：按行切核；UB需容纳dst双缓冲(2*H*sz/行)，seq_length直接GM标量读取不占UB
        int64_t bytesPerRow = 2 * hiddenSize * typeSize;
        OP_CHECK_IF(bytesPerRow > ubBudget, OP_LOGE(context, "hidden_size(%lld) is too large for UB.", hiddenSize),
                    return ge::GRAPH_FAILED);
        int64_t tileRows = std::min(FloorDiv(ubBudget, bytesPerRow), MAX_DUP_TILE_ROWS);
        int64_t rowFactor = CeilDiv(totalRows, coreNum);
        usedCoreNum = CeilDiv(totalRows, rowFactor);
        tiling->blockFactor = rowFactor;
        tiling->tileFactor = tileRows;
    }

    context->SetBlockDim(usedCoreNum);
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dataType), schMode);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRnnGenMaskV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RnnGenMaskV2)
    .Tiling(RnnGenMaskV2TilingFunc)
    .TilingParse<RnnGenMaskV2CompileInfo>(TilingParseForRnnGenMaskV2);

} // namespace optiling
