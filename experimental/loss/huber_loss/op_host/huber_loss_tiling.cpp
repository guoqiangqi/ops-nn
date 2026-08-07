/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "graph/utils/type_utils.h"
#include "../op_kernel/huber_loss_tiling_data.h"
#include "../op_kernel/huber_loss_tiling_key.h"
#include <algorithm>
#include <limits>

namespace optiling {
namespace {
using Ops::Base::CeilDiv;
using Ops::Base::GetUbBlockSize;

constexpr uint64_t kVectorElements = 64;
constexpr uint64_t kMaxVectorRepeats = 255;
constexpr uint64_t kSelectReservedUbBytes = 8UL * 1024UL;
constexpr uint64_t kQueueCount = 6;         // two inputs and one output, all double buffered
constexpr uint64_t kFloatBuffers = 4;       // diff, abs(diff), quadratic, linear
constexpr uint64_t kUpcastFloatBuffers = 2; // converted predictions and targets
constexpr uint64_t kReductionFloatBuffers = 1; // per-tile ReduceSum shared temporary buffer
constexpr uint64_t kMaskBytes = 1;

bool FitsU32(uint64_t value) { return value <= std::numeric_limits<uint32_t>::max(); }

bool IsSupportedScalarStorage(const gert::Shape& shape)
{
    return shape.IsScalar() || (shape.GetDimNum() == 1 && shape.GetDim(0) == 1);
}

uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return CeilDiv(value, alignment) * alignment;
}

uint64_t GetTilingKey(int64_t reduction)
{
    if (reduction == HUBER_LOSS_REDUCTION_MEAN) {
        return GET_TPL_TILING_KEY(HUBER_LOSS_REDUCTION_MEAN);
    }
    if (reduction == HUBER_LOSS_REDUCTION_SUM) {
        return GET_TPL_TILING_KEY(HUBER_LOSS_REDUCTION_SUM);
    }
    return GET_TPL_TILING_KEY(HUBER_LOSS_REDUCTION_NONE);
}
} // namespace

static ge::graphStatus HuberLossTiling(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("HuberLoss", "tiling context is null"), return ge::GRAPH_FAILED);
    const auto* inputShape = context->GetInputShape(0);
    const auto* targetShape = context->GetInputShape(1);
    const auto* outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    const gert::Shape& predictions = inputShape->GetStorageShape();
    const gert::Shape& targets = targetShape->GetStorageShape();
    const gert::Shape& loss = outputShape->GetStorageShape();
    OP_CHECK_IF(predictions != targets, OP_LOGE(context, "HuberLoss requires equal input shapes"),
                return ge::GRAPH_FAILED);

    const int64_t signedTotal = predictions.GetShapeSize();
    OP_CHECK_IF(signedTotal < 0, OP_LOGE(context, "HuberLoss does not support unknown storage shape size"),
                return ge::GRAPH_FAILED);
    const uint64_t total = static_cast<uint64_t>(signedTotal);

    const auto* inputDesc = context->GetInputDesc(0);
    const auto* targetDesc = context->GetInputDesc(1);
    const auto* outputDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16,
                OP_LOGE(context, "HuberLoss unsupported dtype"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(targetDesc->GetDataType() != dtype || outputDesc->GetDataType() != dtype,
                OP_LOGE(context, "HuberLoss requires equal input and output dtypes"), return ge::GRAPH_FAILED);

    int64_t reduction = 1;
    float delta = 1.0f;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* reductionAttr = attrs->GetAttrPointer<int64_t>(0);
        const float* deltaAttr = attrs->GetAttrPointer<float>(1);
        if (reductionAttr != nullptr) {
            reduction = *reductionAttr;
        }
        if (deltaAttr != nullptr) {
            delta = *deltaAttr;
        }
    }
    OP_CHECK_IF(reduction < 0 || reduction > 2,
                OP_LOGE(context, "HuberLoss reduction must be 0 (none), 1 (mean), or 2 (sum)"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!(delta > 0.0f), OP_LOGE(context, "HuberLoss requires delta > 0"), return ge::GRAPH_FAILED);
    const bool needsReduction = reduction != HUBER_LOSS_REDUCTION_NONE;
    if (needsReduction) {
        OP_CHECK_IF(!IsSupportedScalarStorage(loss),
                    OP_LOGE(context, "HuberLoss reduced output must be 0D or one-dimensional [1] storage"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(loss != predictions, OP_LOGE(context, "HuberLoss none output shape must match predictions"),
                    return ge::GRAPH_FAILED);
    }

    uint32_t elemBytes = 0;
    OP_CHECK_IF(!ge::TypeUtils::GetDataTypeLength(dtype, elemBytes) || elemBytes == 0,
                OP_LOGE(context, "HuberLoss failed to get dtype length"), return ge::GRAPH_FAILED);
    const int64_t signedUbBlockBytes = GetUbBlockSize(context);
    OP_CHECK_IF(signedUbBlockBytes <= 0 || static_cast<uint64_t>(signedUbBlockBytes) % elemBytes != 0,
                OP_LOGE(context, "HuberLoss invalid UB block size"), return ge::GRAPH_FAILED);
    const uint64_t ubBlockBytes = static_cast<uint64_t>(signedUbBlockBytes);
    const uint64_t gmAlignElements = ubBlockBytes / elemBytes;

    fe::PlatFormInfos* info = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, info);
    platform_ascendc::PlatformAscendC platform(info);
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const uint64_t availableCores = platform.GetCoreNumAiv();
    OP_CHECK_IF(ubBytes == 0 || availableCores == 0, OP_LOGE(context, "HuberLoss invalid platform information"),
                return ge::GRAPH_FAILED);

    const uint64_t workspaceFloatsPerCore = CeilDiv(ubBlockBytes, static_cast<uint64_t>(sizeof(float)));
    const uint64_t workspaceSlotBytes = workspaceFloatsPerCore * sizeof(float);
    // partialBuf uses one slot; downloadQueue and mergeReduceTmpBuf each reserve one slot per possible core.
    const uint64_t reductionScratchBytes = needsReduction ? (2 * availableCores + 1) * workspaceSlotBytes : 0;
    // Select mode 2 uses the fixed [184 KiB, 192 KiB) temporary UB region on Ascend 910B.
    OP_CHECK_IF(ubBytes <= kSelectReservedUbBytes ||
                    ubBytes - kSelectReservedUbBytes <= reductionScratchBytes,
                OP_LOGE(context, "HuberLoss UB cannot hold Select temporary and reduction buffers"),
                return ge::GRAPH_FAILED);
    const uint64_t usableUbBytes = ubBytes - kSelectReservedUbBytes;
    const uint64_t floatBuffers = kFloatBuffers + (dtype == ge::DT_FLOAT ? 0 : kUpcastFloatBuffers) +
                                  (needsReduction ? kReductionFloatBuffers : 0);
    const uint64_t bytesPerElement = kQueueCount * elemBytes + floatBuffers * sizeof(float) + kMaskBytes;
    const uint64_t rawTile = (usableUbBytes - reductionScratchBytes) / bytesPerElement;
    const uint64_t alignedTile = (rawTile / kVectorElements) * kVectorElements;
    const uint64_t tile = std::min(alignedTile, kVectorElements * kMaxVectorRepeats);
    OP_CHECK_IF(tile == 0 || !FitsU32(tile), OP_LOGE(context, "HuberLoss UB cannot hold one aligned tile"),
                return ge::GRAPH_FAILED);

    uint64_t blockNum = 1;
    uint64_t blockFactor = total;
    if (total > 0 && (!needsReduction || total > tile)) {
        blockFactor = AlignUp(CeilDiv(total, availableCores), gmAlignElements);
        blockNum = CeilDiv(total, blockFactor);
    }
    const uint64_t bigCoreElements = blockNum == 1 ? total : blockFactor;
    const uint64_t bigCoreCount = blockNum == 1 ? 0 : blockNum - 1;
    const uint64_t smallCoreElements = total - bigCoreCount * bigCoreElements;
    const uint64_t smallCoreTileCount = smallCoreElements == 0 ? 0 : CeilDiv(smallCoreElements, tile);
    const uint64_t bigCoreTileCount = bigCoreElements == 0 ? 0 : CeilDiv(bigCoreElements, tile);
    const uint64_t smallCoreLastTile = smallCoreElements == 0 ?
                                               0 :
                                               smallCoreElements - (smallCoreTileCount - 1) * tile;
    const uint64_t bigCoreLastTile = bigCoreElements == 0 ? 0 : bigCoreElements - (bigCoreTileCount - 1) * tile;
    OP_CHECK_IF(bigCoreCount * bigCoreElements + (blockNum - bigCoreCount) * smallCoreElements != total,
                OP_LOGE(context, "HuberLoss core split does not conserve the element count"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!FitsU32(smallCoreElements) || !FitsU32(bigCoreElements) || !FitsU32(smallCoreTileCount) ||
                    !FitsU32(bigCoreTileCount) || !FitsU32(smallCoreLastTile) || !FitsU32(bigCoreLastTile) ||
                    !FitsU32(bigCoreCount) || !FitsU32(blockNum) || !FitsU32(workspaceFloatsPerCore),
                OP_LOGE(context, "HuberLoss tiling field exceeds uint32 range"), return ge::GRAPH_FAILED);

    auto* tiling = context->GetTilingData<HuberLossTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->smallCoreDataNum = static_cast<uint32_t>(smallCoreElements);
    tiling->bigCoreDataNum = static_cast<uint32_t>(bigCoreElements);
    tiling->finalBigTileNum = static_cast<uint32_t>(bigCoreTileCount);
    tiling->finalSmallTileNum = static_cast<uint32_t>(smallCoreTileCount);
    tiling->tileDataNum = static_cast<uint32_t>(tile);
    tiling->smallTailDataNum = static_cast<uint32_t>(smallCoreLastTile);
    tiling->bigTailDataNum = static_cast<uint32_t>(bigCoreLastTile);
    tiling->tailBlockNum = static_cast<uint32_t>(bigCoreCount);
    tiling->blockNum = static_cast<uint32_t>(blockNum);
    tiling->workspaceFloatsPerCore = static_cast<uint32_t>(workspaceFloatsPerCore);
    tiling->reduction = reduction;
    tiling->meanScale = total == 0 ? std::numeric_limits<float>::quiet_NaN() : 1.0f / static_cast<float>(total);
    tiling->delta = delta;

    context->SetTilingKey(GetTilingKey(reduction));
    context->SetBlockDim(static_cast<uint32_t>(blockNum));
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    if (needsReduction && blockNum > 1) {
        const size_t userWorkspaceBytes = static_cast<size_t>(blockNum * workspaceSlotBytes);
        workspace[0] = static_cast<size_t>(platform.GetLibApiWorkSpaceSize()) + userWorkspaceBytes;
        context->SetScheduleMode(1);
    } else {
        workspace[0] = 0;
    }
    context->SetNeedAtomic(false);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(HuberLoss).Tiling(HuberLossTiling);
} // namespace optiling
