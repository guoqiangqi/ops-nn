/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "batch_matmul_v3_iterbatch_broadcast_basicapi_tiling.h"
#include "batch_matmul_v3_tiling_strategy.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "batch_matmul_v3_tiling_key.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace strategy;
using StrideIndexPairs = std::vector<std::pair<int64_t, std::pair<int64_t, int64_t>>>;
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3IterBatchBroadcastBasicApiTiling, DAV_3510,
    ITER_BATCH_BROADCAST_BASICAPI);

bool BatchMatMulV3IterBatchBroadcastBasicApiTiling::IsContiguousStride(StrideIndexPairs& strideIndexPairs) const
{
    int64_t expectStride = 1;
    for (auto it = strideIndexPairs.rbegin(); it != strideIndexPairs.rend(); it++) {
        if (it->first != expectStride) {
            return false;
        }
        expectStride *= it->second.second;
    }
    return true;
}

uint64_t BatchMatMulV3IterBatchBroadcastBasicApiTiling::GetTilingKey() const
{
    MatMulV3BatchModel batchModel = (broadcastAxisA_ < 4)
        ? MatMulV3BatchModel::ITER_BATCH_BROADCAST_A_MODEL
        : MatMulV3BatchModel::ITER_BATCH_BROADCAST_B_MODEL;
    return BatchMatMulV3TilingKey()
        .SetTrans(args_.isATrans, args_.isBTrans)
        .SetBatchModel(batchModel)
        .SetL0C2Out(MatMulV3L0C2Out::ON_THE_FLY)
        .SetApiLevel(MatMulV3ApiLevel::TENSOR_LEVEL)
        .GetTilingKey();
}

bool BatchMatMulV3IterBatchBroadcastBasicApiTiling::IsInputNonContiguous(uint32_t inputIdx) const
{
    if (!context_->InputIsView(inputIdx)) {
        return false;
    }
    auto strides = context_->GetInputStride(inputIdx);
    auto viewShape = context_->GetInputShape(inputIdx)->GetOriginShape();
    int64_t dimNum = strides->GetDimNum();
    StrideIndexPairs pairs;
    pairs.reserve(dimNum);
    for (int64_t i = 0; i < dimNum; i++) {
        int64_t curStride = strides->GetStride(i);
        if (curStride == 0 || viewShape[i] == 1) {
            continue;
        }
        pairs.emplace_back(std::make_pair(curStride, std::make_pair(i, viewShape[i])));
    }
    if (pairs.empty()) {
        return false;
    }
    std::sort(pairs.rbegin(), pairs.rend());
    return !IsContiguousStride(pairs);
}

uint64_t BatchMatMulV3IterBatchBroadcastBasicApiTiling::GetABatchDim(int32_t idx) const
{
    return (idx == 0) ? batchInfo_->batchA0 : (idx == 1) ? batchInfo_->batchA1 :
           (idx == 2) ? batchInfo_->batchA2 : batchInfo_->batchA3;
}

uint64_t BatchMatMulV3IterBatchBroadcastBasicApiTiling::GetBBatchDim(int32_t idx) const
{
    return (idx == 0) ? batchInfo_->batchB0 : (idx == 1) ? batchInfo_->batchB1 :
           (idx == 2) ? batchInfo_->batchB2 : batchInfo_->batchB3;
}

bool BatchMatMulV3IterBatchBroadcastBasicApiTiling::DetectBroadcastAxis()
{
    int32_t bcA = 0, bcB = 0;
    broadcastAxisA_ = 4;
    broadcastAxisB_ = 4;

    if (batchInfo_->batchA0 == 1UL && batchInfo_->batchB0 != 1UL) { bcA++; broadcastAxisA_ = 0; }
    else if (batchInfo_->batchB0 == 1UL && batchInfo_->batchA0 != 1UL) { bcB++; broadcastAxisB_ = 0; }
    if (batchInfo_->batchA1 == 1UL && batchInfo_->batchB1 != 1UL) { bcA++; broadcastAxisA_ = 1; }
    else if (batchInfo_->batchB1 == 1UL && batchInfo_->batchA1 != 1UL) { bcB++; broadcastAxisB_ = 1; }
    if (batchInfo_->batchA2 == 1UL && batchInfo_->batchB2 != 1UL) { bcA++; broadcastAxisA_ = 2; }
    else if (batchInfo_->batchB2 == 1UL && batchInfo_->batchA2 != 1UL) { bcB++; broadcastAxisB_ = 2; }
    if (batchInfo_->batchA3 == 1UL && batchInfo_->batchB3 != 1UL) { bcA++; broadcastAxisA_ = 3; }
    else if (batchInfo_->batchB3 == 1UL && batchInfo_->batchA3 != 1UL) { bcB++; broadcastAxisB_ = 3; }

    if (bcA > 0 && bcB > 0) {
        OP_LOGD(args_.opName, "[iterbatch_broadcast_basicapi] Dual-side broadcast is not supported.");
        return false;
    }
    if (bcA > 1 || bcB > 1) {
        OP_LOGD(args_.opName, "[iterbatch_broadcast_basicapi] Multi-axis broadcast is not supported.");
        return false;
    }
    if (bcA == 0 && bcB == 0) {
        OP_LOGD(args_.opName, "[iterbatch_broadcast_basicapi] No broadcast axis detected, should use ITER_BATCH.");
        return false;
    }
    return true;
}

bool BatchMatMulV3IterBatchBroadcastBasicApiTiling::CheckNonBroadcastAxisMatch() const
{
    uint32_t bcAxis = (broadcastAxisA_ < 4) ? broadcastAxisA_ : broadcastAxisB_;
    for (int32_t i = 0; i < 4; ++i) {
        if (static_cast<uint32_t>(i) == bcAxis) {
            continue;
        }
        uint64_t aDim = GetABatchDim(i);
        uint64_t bDim = GetBBatchDim(i);
        if (aDim != bDim) {
            OP_LOGD(args_.opName,
                "[iterbatch_broadcast_basicapi] Non-broadcast axis mismatch on axis %d.", i);
            return false;
        }
    }
    return true;
}

bool BatchMatMulV3IterBatchBroadcastBasicApiTiling::CalcIterBatchL1()
{
    alignMValue_ = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    alignKValue_ = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    alignNValue_ = ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16);

    const uint64_t c0Size = 32UL / args_.aDtypeSize;
    const uint64_t dtypeSize = args_.aDtypeSize;
    uint64_t sizeAOneBatch = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16) *
        ops::CeilAlign(args_.kValue, c0Size) * dtypeSize;
    if (args_.isATrans) {
        sizeAOneBatch = ops::CeilAlign(args_.mValue, c0Size) *
            ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16) * dtypeSize;
    }
    uint64_t sizeBOneBatch = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16) *
        ops::CeilAlign(args_.nValue, c0Size) * dtypeSize;
    if (args_.isBTrans) {
        sizeBOneBatch = ops::CeilAlign(args_.kValue, c0Size) *
            ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16) * dtypeSize;
    }
    uint64_t alignBiasSize = 0UL;
    if (args_.hasBias) {
        alignBiasSize = alignNValue_ * GetSizeByDataType(args_.biasType);
    }

    uint64_t l1Avail = compileInfo_.l1Size / DB_SIZE;
    if (broadcastAxisA_ == 3) {
        iterBatchL1_ = ops::FloorDiv(l1Avail - sizeAOneBatch - alignBiasSize, sizeBOneBatch);
    } else if (broadcastAxisB_ == 3) {
        iterBatchL1_ = ops::FloorDiv(l1Avail - sizeBOneBatch - alignBiasSize, sizeAOneBatch);
    } else {
        iterBatchL1_ = ops::FloorDiv(l1Avail - alignBiasSize, sizeAOneBatch + sizeBOneBatch);
    }

    if (iterBatchL1_ < 2UL) {
        OP_LOGD(args_.opName, "[iterbatch_broadcast_basicapi] iterBatchL1 < 2, insufficient L1 capacity.");
        return false;
    }

    uint64_t preCoreBatch = ops::CeilDiv(batchInfo_->batchC, compileInfo_.aicNum);
    iterBatchL1_ = std::min(iterBatchL1_, preCoreBatch);

    uint64_t innerDimsProduct = 0;
    if (broadcastAxisA_ < 4 && broadcastAxisA_ != 3) {
        if (broadcastAxisA_ == 0) {
            innerDimsProduct = batchInfo_->batchA1 * batchInfo_->batchA2 * batchInfo_->batchA3;
        } else if (broadcastAxisA_ == 1) {
            innerDimsProduct = batchInfo_->batchA2 * batchInfo_->batchA3;
        } else {
            innerDimsProduct = batchInfo_->batchA3;
        }
    } else if (broadcastAxisB_ < 4 && broadcastAxisB_ != 3) {
        if (broadcastAxisB_ == 0) {
            innerDimsProduct = batchInfo_->batchB1 * batchInfo_->batchB2 * batchInfo_->batchB3;
        } else if (broadcastAxisB_ == 1) {
            innerDimsProduct = batchInfo_->batchB2 * batchInfo_->batchB3;
        } else {
            innerDimsProduct = batchInfo_->batchB3;
        }
    }
    if (innerDimsProduct > 0) {
        uint64_t candidate = std::min(iterBatchL1_, innerDimsProduct);
        while (candidate >= 2UL) {
            if (innerDimsProduct % candidate == 0) {
                break;
            }
            --candidate;
        }
        iterBatchL1_ = candidate;
    }

    if (iterBatchL1_ < 2UL) {
        OP_LOGD(args_.opName,
            "[iterbatch_broadcast_basicapi] iterBatchL1 < 2 after contiguity constraint.");
        return false;
    }

    constexpr uint64_t mmadCount = 8UL;
    constexpr uint64_t fullCopySize = 64 * 1024UL;
    if (mmadCount * (sizeAOneBatch + sizeBOneBatch) > fullCopySize) {
        iterBatchL1_ = std::min(iterBatchL1_, mmadCount);
    }
    return true;
}

bool BatchMatMulV3IterBatchBroadcastBasicApiTiling::CheckLoadBalance() const
{
    double avgIterBatch = static_cast<double>(batchInfo_->batchC) / static_cast<double>(compileInfo_.aicNum);
    double actualMaxIterBatch = static_cast<double>(
        ops::CeilDiv(ops::CeilDiv(batchInfo_->batchC, iterBatchL1_), compileInfo_.aicNum) * iterBatchL1_);
    constexpr double defaultBalanceOfBatch = 0.8;
    double balanceRateOfBatch = avgIterBatch / actualMaxIterBatch;
    if (balanceRateOfBatch < defaultBalanceOfBatch) {
        OP_LOGI(args_.opName,
            "[iterbatch_broadcast_basicapi] Balance rate %.3f < 0.8, reject.", balanceRateOfBatch);
        return false;
    }
    return true;
}

void BatchMatMulV3IterBatchBroadcastBasicApiTiling::CalcL0Budget()
{
    const uint64_t c0Size = 32UL / args_.aDtypeSize;
    const uint64_t dtypeSize = args_.aDtypeSize;
    uint64_t sizeAOneBatch = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16) *
        ops::CeilAlign(args_.kValue, c0Size) * dtypeSize;
    if (args_.isATrans) {
        sizeAOneBatch = ops::CeilAlign(args_.mValue, c0Size) *
            ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16) * dtypeSize;
    }
    uint64_t sizeBOneBatch = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16) *
        ops::CeilAlign(args_.nValue, c0Size) * dtypeSize;
    if (args_.isBTrans) {
        sizeBOneBatch = ops::CeilAlign(args_.kValue, c0Size) *
            ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16) * dtypeSize;
    }
    uint64_t sizeCOneBatch = alignMValue_ * alignNValue_ * DATA_SIZE_FP32;

    iterBatchL0A_ = ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE, sizeAOneBatch);
    iterBatchL0B_ = ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE, sizeBOneBatch);
    iterBatchL0C_ = ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE, sizeCOneBatch);
    l0CanLoadBatch_ = (std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_}) >= 1UL);
    if (args_.hasBias) {
        uint64_t iterBatchBiasBt = ops::FloorDiv(
            compileInfo_.btSize / DB_SIZE, alignNValue_ * DATA_SIZE_FP32);
        l0CanLoadBatch_ = l0CanLoadBatch_ && (iterBatchBiasBt >= 1UL);
    }
}

bool BatchMatMulV3IterBatchBroadcastBasicApiTiling::IsCapable()
{
    if (args_.aFormat == ge::FORMAT_FRACTAL_NZ || args_.bFormat == ge::FORMAT_FRACTAL_NZ) {
        OP_LOGD(args_.opName, "[iterbatch_broadcast_basicapi] The NZ format is not supported.");
        return false;
    }
    if (IsInputNonContiguous(0) || IsInputNonContiguous(1)) {
        OP_LOGD(args_.opName,
            "[iterbatch_broadcast_basicapi] Non-contiguous input strides not supported.");
        return false;
    }
    if (batchInfo_->batchBias > 1UL) {
        OP_LOGD(args_.opName, "[iterbatch_broadcast_basicapi] Multi-batch bias is not supported.");
        return false;
    }
    if (!DetectBroadcastAxis()) {
        return false;
    }
    if (!CheckNonBroadcastAxisMatch()) {
        return false;
    }
    if (batchInfo_->batchC <= compileInfo_.aicNum) {
        OP_LOGD(args_.opName, "[iterbatch_broadcast_basicapi] batchC <= aicNum, no need for iterbatch.");
        return false;
    }
    if (!CalcIterBatchL1()) {
        return false;
    }
    if (!CheckLoadBalance()) {
        return false;
    }
    CalcL0Budget();

    OP_LOGI(args_.opName, "Enter BatchMatmul basicapi iterbatch_broadcast module.");
    return true;
}

uint64_t BatchMatMulV3IterBatchBroadcastBasicApiTiling::GetNumBlocks() const
{
    return compileInfo_.aicNum;
}

ge::graphStatus BatchMatMulV3IterBatchBroadcastBasicApiTiling::DoOpTiling()
{
    runInfo_.iterBatchL1 = iterBatchL1_;
    runInfo_.iterBatchL0 = std::max(std::min({iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, iterBatchL1_}), 1UL);
    runInfo_.bmmRunInfo.broadcastAxisA = broadcastAxisA_;
    runInfo_.bmmRunInfo.broadcastAxisB = broadcastAxisB_;

    if (l0CanLoadBatch_) {
        runInfo_.baseM = alignMValue_;
        runInfo_.baseN = alignNValue_;
        runInfo_.baseK = alignKValue_;
    } else {
        if ((alignMValue_ < alignNValue_) && (alignMValue_ > alignKValue_)) {
            runInfo_.baseK = alignKValue_;
            runInfo_.baseM = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize,
                              runInfo_.baseK), alignMValue_);
            runInfo_.baseN = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize,
                              runInfo_.baseK), alignNValue_);
        } else if ((alignMValue_ < alignNValue_) && (alignMValue_ <= alignKValue_)) {
            runInfo_.baseM = alignMValue_;
            runInfo_.baseK = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize,
                              runInfo_.baseM), alignKValue_);
            runInfo_.baseN = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize,
                              runInfo_.baseK), alignNValue_);
        } else if ((alignMValue_ >= alignNValue_) && (alignNValue_ > alignKValue_)) {
            runInfo_.baseK = alignKValue_;
            runInfo_.baseN = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize,
                              runInfo_.baseK), alignNValue_);
            runInfo_.baseM = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize,
                              runInfo_.baseK), alignMValue_);
        } else if ((alignMValue_ >= alignNValue_) && (alignNValue_ <= alignKValue_)) {
            runInfo_.baseN = alignNValue_;
            runInfo_.baseK = std::min(ops::FloorDiv(compileInfo_.l0BSize / DB_SIZE / args_.bDtypeSize,
                              runInfo_.baseN), alignKValue_);
            runInfo_.baseM = std::min(ops::FloorDiv(compileInfo_.l0ASize / DB_SIZE / args_.aDtypeSize,
                              runInfo_.baseK), alignMValue_);
        }
        if (args_.hasBias) {
            runInfo_.baseN = std::min(runInfo_.baseN, compileInfo_.btSize / DB_SIZE / DATA_SIZE_FP32);
        }
        if (runInfo_.baseM >= runInfo_.baseN) {
            runInfo_.baseM = std::min(runInfo_.baseM, ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE / NUM_FOUR,
                              runInfo_.baseN));
        } else {
            runInfo_.baseN = std::min(runInfo_.baseN, ops::FloorDiv(compileInfo_.l0CSize / DB_SIZE / NUM_FOUR,
                              runInfo_.baseM));
        }
        runInfo_.baseM = ops::FloorAlign(std::max(runInfo_.baseM, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
        runInfo_.baseN = ops::FloorAlign(std::max(runInfo_.baseN, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
        runInfo_.baseK = ops::FloorAlign(std::max(runInfo_.baseK, BASIC_BLOCK_SIZE_16), BASIC_BLOCK_SIZE_16);
    }

    OP_LOGI(args_.opName,
        "In IterBatchBroadcastBasicApi module, iterBatchL0A=%lu, iterBatchL0B=%lu, iterBatchL0C=%lu, "
        "iterBatchL1=%lu, runInfo_.iterBatchL0=%lu, runInfo_.iterBatchL1=%lu, "
        "runInfo_.baseM=%lu, runInfo_.baseN=%lu, broadcastAxisA=%u, broadcastAxisB=%u",
        iterBatchL0A_, iterBatchL0B_, iterBatchL0C_, iterBatchL1_,
        runInfo_.iterBatchL0, runInfo_.iterBatchL1,
        runInfo_.baseM, runInfo_.baseN, broadcastAxisA_, broadcastAxisB_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchMatMulV3IterBatchBroadcastBasicApiTiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<BatchMatMulV3IterBatchBroadcastBasicTilingData>(tiling);
}

} // namespace batch_matmul_v3_advanced
} // namespace optiling
