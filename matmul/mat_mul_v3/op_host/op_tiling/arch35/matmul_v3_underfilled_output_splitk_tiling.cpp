/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file matmul_v3_underfilled_output_splitk_tiling.cpp
 * \brief
 */
#include "matmul_v3_underfilled_output_splitk_tiling.h"

#include "matmul_v3_tiling_key.h"
#include "matmul_v3_tiling_strategy.h"
#include "matmul_tiling_registry.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "op_common/op_host/util/op_const_def.h"

namespace {
using namespace optiling;
using namespace optiling::matmul_v3_advanced;

constexpr uint64_t UNDERFILLED_BASE_M = 128UL;
constexpr uint64_t UNDERFILLED_BASE_N = 128UL;
constexpr uint64_t UNDERFILLED_BASE_K = 64UL;
constexpr uint64_t UNDERFILLED_KL1 = 256UL;
constexpr uint64_t UNDERFILLED_KD_PER_SPLIT = 512UL;
constexpr uint64_t UNDERFILLED_AIC_NUM = 32UL;
constexpr uint64_t UNDERFILLED_AIV_NUM = 64UL;
constexpr uint64_t UNDERFILLED_SPLIT_COUNT_8 = 8UL;
constexpr uint64_t UNDERFILLED_SPLIT_COUNT_16 = 16UL;

bool IsDenseRank2(const gert::StorageShape& shape, bool isView, const gert::Stride* stride, int64_t offset,
                  int64_t rows, int64_t cols)
{
    // TensorV2 may attach a view descriptor even for aclnn's dense inputs. Accept only descriptors that
    // still describe the exact row-major storage expected by the dedicated kernel.
    const auto& originShape = shape.GetOriginShape();
    const auto& storageShape = shape.GetStorageShape();
    const int64_t expectedSize = rows * cols;
    if (originShape.GetDimNum() != 2UL || originShape.GetDim(0) != rows || originShape.GetDim(1) != cols ||
        originShape.GetShapeSize() != expectedSize || storageShape.GetShapeSize() != expectedSize) {
        return false;
    }
    if (!isView) {
        return true;
    }
    if (offset != 0) {
        return false;
    }
    if (stride == nullptr || stride->GetDimNum() == 0UL) {
        return true;
    }
    if (stride->GetDimNum() == 1UL) {
        return stride->GetStride(0) == 1;
    }
    if (stride->GetDimNum() == 2UL) {
        return stride->GetStride(0) == cols && stride->GetStride(1) == 1;
    }
    return false;
}

bool IsDenseInput(const gert::TilingContext* context, size_t index, uint64_t rows, uint64_t cols)
{
    const auto* shape = context->GetInputShape(index);
    if (shape == nullptr) {
        return false;
    }
    return IsDenseRank2(*shape, context->InputIsView(index), context->GetInputStride(index),
                        context->GetInputOffset(index), static_cast<int64_t>(rows), static_cast<int64_t>(cols));
}

bool IsDenseOutput(const gert::TilingContext* context, size_t index, uint64_t rows, uint64_t cols)
{
    const auto* shape = context->GetOutputShape(index);
    if (shape == nullptr) {
        return false;
    }
    return IsDenseRank2(*shape, context->OutputIsView(index), context->GetOutputStride(index),
                        context->GetOutputOffset(index), static_cast<int64_t>(rows), static_cast<int64_t>(cols));
}

uint64_t GetOutputTileCount(const MatMulV3Args& args)
{
    return ops::FloorDiv(args.mValue, UNDERFILLED_BASE_M) * ops::FloorDiv(args.nValue, UNDERFILLED_BASE_N);
}
} // namespace

namespace optiling {
namespace matmul_v3_advanced {
using namespace strategy;

MM_REGISTER_TILING_TEMPLATE(MatMulV3, MatMulV3UnderfilledOutputSplitKTiling, DAV_3510, UNDERFILLED_OUTPUT_SPLIT_K);

bool MatMulV3UnderfilledOutputSplitKTiling::IsCapable()
{
    if (compileInfo_.npuArch != Ops::Base::DAV_3510 || compileInfo_.aicNum != UNDERFILLED_AIC_NUM ||
        compileInfo_.aivNum != UNDERFILLED_AIV_NUM) {
        OP_LOGD(args_.opName, "UnderfilledOutputSplitK reject: architecture or core count");
        return false;
    }
    if (context_ == nullptr || context_->GetDeterministicLevel() > 1) {
        OP_LOGD(args_.opName, "UnderfilledOutputSplitK reject: context or deterministic level");
        return false;
    }
    if (args_.isATrans || args_.isBTrans || args_.isHf32 || args_.hasBias || args_.hasScale || args_.hasX3Input ||
        args_.isAvoidTensorApi || args_.isForceGrpAccForFp32) {
        OP_LOGD(args_.opName, "UnderfilledOutputSplitK reject: unsupported MatMul attribute");
        return false;
    }
    if (args_.aType != ge::DT_FLOAT16 || args_.bType != ge::DT_FLOAT16 || args_.cType != ge::DT_FLOAT16) {
        OP_LOGD(args_.opName, "UnderfilledOutputSplitK reject: dtype is not FP16");
        return false;
    }
    if (args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND || args_.outFormat != ge::FORMAT_ND) {
        OP_LOGD(args_.opName, "UnderfilledOutputSplitK reject: format is not ND");
        return false;
    }
    if (!IsDenseInput(context_, 0UL, args_.mValue, args_.kValue) ||
        !IsDenseInput(context_, 1UL, args_.kValue, args_.nValue) ||
        !IsDenseOutput(context_, 0UL, args_.mValue, args_.nValue)) {
        OP_LOGD(args_.opName, "UnderfilledOutputSplitK reject: rank/storage/stride contract is not dense");
        return false;
    }
    if (args_.mValue % UNDERFILLED_BASE_M != 0UL || args_.nValue % UNDERFILLED_BASE_N != 0UL) {
        OP_LOGD(args_.opName, "UnderfilledOutputSplitK reject: M/N alignment");
        return false;
    }

    uint64_t outputTiles = GetOutputTileCount(args_);
    if (outputTiles == 0UL || outputTiles >= UNDERFILLED_AIC_NUM || UNDERFILLED_AIC_NUM % outputTiles != 0UL) {
        OP_LOGD(args_.opName, "UnderfilledOutputSplitK reject: outputTiles[%llu]",
                static_cast<unsigned long long>(outputTiles));
        return false;
    }
    uint64_t splitCount = UNDERFILLED_AIC_NUM / outputTiles;
    if (splitCount != UNDERFILLED_SPLIT_COUNT_8 && splitCount != UNDERFILLED_SPLIT_COUNT_16) {
        OP_LOGD(args_.opName, "UnderfilledOutputSplitK reject: splitCount[%llu]",
                static_cast<unsigned long long>(splitCount));
        return false;
    }
    if (args_.kValue % splitCount != 0UL || args_.kValue / splitCount != UNDERFILLED_KD_PER_SPLIT) {
        OP_LOGD(args_.opName, "UnderfilledOutputSplitK reject: K-per-split[%llu]",
                static_cast<unsigned long long>(args_.kValue / splitCount));
        return false;
    }
    return true;
}

ge::graphStatus MatMulV3UnderfilledOutputSplitKTiling::DoOpTiling()
{
    uint64_t outputTiles = GetOutputTileCount(args_);
    uint64_t splitCount = UNDERFILLED_AIC_NUM / outputTiles;

    // The dedicated device kernel has a fixed template contract: it consumes only
    // tilingData.m/n/k for shape dispatch and derives all GEMM geometry from
    // compile-time constants. These runInfo_ fields are serialized by the shared
    // tiling-data path and must not be treated as runtime-tunable kernel parameters.
    runInfo_.usedCoreNum = UNDERFILLED_AIC_NUM;
    runInfo_.singleCoreM = UNDERFILLED_BASE_M;
    runInfo_.singleCoreN = UNDERFILLED_BASE_N;
    runInfo_.singleCoreK = UNDERFILLED_KD_PER_SPLIT;
    runInfo_.splitKBase = 0UL;
    runInfo_.baseM = UNDERFILLED_BASE_M;
    runInfo_.baseN = UNDERFILLED_BASE_N;
    runInfo_.baseK = UNDERFILLED_BASE_K;
    runInfo_.stepKa = UNDERFILLED_KL1 / UNDERFILLED_BASE_K;
    runInfo_.stepKb = UNDERFILLED_KL1 / UNDERFILLED_BASE_K;
    runInfo_.depthA1 = runInfo_.stepKa * 2UL;
    runInfo_.depthB1 = runInfo_.stepKb * 2UL;
    runInfo_.stepM = 1UL;
    runInfo_.stepN = 1UL;
    runInfo_.iterateOrder = ITER_COL_FIRST;
    runInfo_.dbL0C = 1UL;
    runInfo_.l1BufferNum = 2UL;
    runInfo_.mixInfo.ubDB = 1UL;
    runInfo_.tailInfo.mCnt = 1UL;
    runInfo_.tailInfo.nCnt = 1UL;
    runInfo_.tailInfo.kCnt = splitCount;
    runInfo_.tailInfo.mTailMain = 1UL;
    runInfo_.tailInfo.nTailMain = 1UL;
    runInfo_.mBaseTailSplitCnt = 1UL;
    runInfo_.nBaseTailSplitCnt = 1UL;

    OP_LOGI(args_.opName,
            "MatMulV3 tiling enable state is UnderfilledOutputSplitK: M[%lu], N[%lu], K[%lu], outputTiles[%lu], "
            "splitCount[%lu], baseM[%lu], baseN[%lu], baseK[%lu], kL1[%lu], kPerSplit[%lu]",
            args_.mValue, args_.nValue, args_.kValue, outputTiles, splitCount, runInfo_.baseM, runInfo_.baseN,
            runInfo_.baseK, UNDERFILLED_KL1, runInfo_.singleCoreK);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MatMulV3UnderfilledOutputSplitKTiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<MatMulV3BasicTilingData>(tiling);
}

std::vector<size_t> MatMulV3UnderfilledOutputSplitKTiling::GetWorkspaceSize() const
{
    // The dedicated epilogue stores one dense 128x128 FP32 partial for every AIC task.
    constexpr size_t workspaceBytes = UNDERFILLED_AIC_NUM * UNDERFILLED_BASE_M * UNDERFILLED_BASE_N * DATA_SIZE_FP32;
    return {workspaceBytes};
}

uint64_t MatMulV3UnderfilledOutputSplitKTiling::GetTilingKey() const
{
    MatMulV3TilingKey tmp = MatMulV3TilingKey();
    MatMulV3TilingKey& tilingKey = tilingKeyObj == nullptr ? tmp : *tilingKeyObj;
    return tilingKey.SetTrans(args_.isATrans, args_.isBTrans)
        .SetModel(MatMulV3Model::UNDERFILLED_OUTPUT_SPLIT_K)
        .SetL0C2Out(MatMulV3L0C2Out::ON_THE_FLY)
        .SetApiLevel(MatMulV3ApiLevel::TENSOR_LEVEL)
        .GetTilingKey();
}

} // namespace matmul_v3_advanced
} // namespace optiling
