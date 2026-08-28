/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sigmoid_focal_loss_grad_tiling_arch35.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr int64_t kMinBitsPerCore = 32768;
constexpr int64_t kElemAlign = 512;
constexpr int64_t kUbAlignBytes = 256;
constexpr int64_t kMaxLaunchBlockDim = std::numeric_limits<uint16_t>::max();
constexpr uint32_t kBranch8TilingKey = 8U;
constexpr bool kBranch8HasWeight = false;
constexpr int64_t kBranch8PredBytes = 2;
constexpr int64_t kBranch8DoutBytes = 2;
constexpr int64_t kBranch8MinDtypeBits = 16;
constexpr int64_t kBranch8PerElemBytes = 78;
constexpr int64_t kBranch8AlignElems = 128;
constexpr uint32_t kBranch9TilingKey = 9U;
constexpr bool kBranch9HasWeight = false;
constexpr int64_t kBranch9PredBytes = 2;
constexpr int64_t kBranch9DoutBytes = 4;
constexpr int64_t kBranch9MinDtypeBits = 16;
constexpr int64_t kBranch9PerElemBytes = 80;
constexpr int64_t kBranch9AlignElems = 128;
constexpr uint32_t kBranch10TilingKey = 10U;
constexpr bool kBranch10HasWeight = false;
constexpr int64_t kBranch10PredBytes = 4;
constexpr int64_t kBranch10DoutBytes = 2;
constexpr int64_t kBranch10MinDtypeBits = 16;
constexpr int64_t kBranch10PerElemBytes = 82;
constexpr int64_t kBranch10AlignElems = 128;
constexpr uint32_t kBranch11TilingKey = 11U;
constexpr bool kBranch11HasWeight = false;
constexpr int64_t kBranch11PredBytes = 4;
constexpr int64_t kBranch11DoutBytes = 4;
constexpr int64_t kBranch11MinDtypeBits = 32;
constexpr int64_t kBranch11PerElemBytes = 84;
constexpr int64_t kBranch11AlignElems = 64;

enum class Reduction { MEAN, SUM, NONE };

struct ShapeInfo {
    bool hasWeight = false;
    ge::DataType predDtype = ge::DT_UNDEFINED;
    ge::DataType doutDtype = ge::DT_UNDEFINED;
    ge::DataType weightDtype = ge::DT_UNDEFINED;
    int64_t dim0 = 0;
    int64_t predBytes = 0;
    int64_t doutBytes = 0;
    int64_t weightBytes = 0;
    uint32_t mode = 0;
    float alpha = 0.25F;
    float gamma = 2.0F;
    Reduction reduction = Reduction::MEAN;
};

bool IsFloatingInputType(ge::DataType dtype) { return dtype == ge::DT_FLOAT16 || dtype == ge::DT_FLOAT; }

int64_t DtypeBytes(ge::DataType dtype) { return dtype == ge::DT_FLOAT16 ? 2 : 4; }

int64_t CeilDiv(int64_t value, int64_t factor) { return 1 + (value - 1) / factor; }

int64_t AlignDown(int64_t value, int64_t factor) { return value / factor * factor; }

bool AlignUp(int64_t value, int64_t factor, int64_t& result)
{
    const int64_t quotient = CeilDiv(value, factor);
    if (quotient > std::numeric_limits<int64_t>::max() / factor) {
        return false;
    }
    result = quotient * factor;
    return true;
}

bool SameShape(const gert::StorageShape* lhs, const gert::StorageShape* rhs)
{
    if (lhs == nullptr || rhs == nullptr) {
        return false;
    }
    const auto& lhsShape = lhs->GetStorageShape();
    const auto& rhsShape = rhs->GetStorageShape();
    if (lhsShape.GetDimNum() != rhsShape.GetDimNum()) {
        return false;
    }
    for (size_t index = 0; index < lhsShape.GetDimNum(); ++index) {
        if (lhsShape.GetDim(index) != rhsShape.GetDim(index)) {
            return false;
        }
    }
    return true;
}

bool IsSupportedNonEmptyRank2(const gert::StorageShape* shape)
{
    if (shape == nullptr) {
        return false;
    }
    const auto& storageShape = shape->GetStorageShape();
    return storageShape.GetDimNum() == 2 && storageShape.GetDim(0) > 0 && storageShape.GetDim(1) > 0;
}

bool SelectMode(bool hasWeight, ge::DataType predDtype, ge::DataType doutDtype, ge::DataType weightDtype,
                uint32_t& mode)
{
    if (!IsFloatingInputType(predDtype) || !IsFloatingInputType(doutDtype) ||
        (hasWeight && !IsFloatingInputType(weightDtype))) {
        return false;
    }
    const uint32_t predBit = predDtype == ge::DT_FLOAT ? 4U : 0U;
    const uint32_t doutBit = doutDtype == ge::DT_FLOAT ? 2U : 0U;
    if (hasWeight) {
        const uint32_t weightBit = weightDtype == ge::DT_FLOAT ? 1U : 0U;
        mode = predBit + doutBit + weightBit;
    } else if (predDtype == ge::DT_FLOAT16 && doutDtype == ge::DT_FLOAT) {
        mode = kBranch9TilingKey;
    } else if (predDtype == ge::DT_FLOAT && doutDtype == ge::DT_FLOAT16) {
        mode = kBranch10TilingKey;
    } else if (predDtype == ge::DT_FLOAT && doutDtype == ge::DT_FLOAT) {
        mode = kBranch11TilingKey;
    } else {
        mode = kBranch8TilingKey + predBit / 2U + doutBit / 2U;
    }
    return mode <= 11U;
}

ge::graphStatus ValidateAndFlatten(gert::TilingContext* context, ShapeInfo& info)
{
    const auto* predShape = context->GetInputShape(0);
    const auto* targetShape = context->GetInputShape(1);
    const auto* doutShape = context->GetInputShape(2);
    const auto* weightShape = context->GetOptionalInputShape(3);
    const auto* gradShape = context->GetOutputShape(0);
    const auto* predDesc = context->GetInputDesc(0);
    const auto* targetDesc = context->GetInputDesc(1);
    const auto* doutDesc = context->GetInputDesc(2);
    const auto* weightDesc = weightShape == nullptr ? nullptr : context->GetOptionalInputDesc(3);
    const auto* gradDesc = context->GetOutputDesc(0);
    if (predShape == nullptr || targetShape == nullptr || doutShape == nullptr || gradShape == nullptr ||
        predDesc == nullptr || targetDesc == nullptr || doutDesc == nullptr || gradDesc == nullptr ||
        (weightShape != nullptr && weightDesc == nullptr)) {
        OP_LOGE(context->GetNodeName(), "required tensor metadata is missing");
        return ge::GRAPH_FAILED;
    }

    info.hasWeight = weightShape != nullptr;
    info.predDtype = predDesc->GetDataType();
    info.doutDtype = doutDesc->GetDataType();
    info.weightDtype = info.hasWeight ? weightDesc->GetDataType() : ge::DT_UNDEFINED;

    // 1. dtype
    if (targetDesc->GetDataType() != ge::DT_INT32 || gradDesc->GetDataType() != info.predDtype ||
        !SelectMode(info.hasWeight, info.predDtype, info.doutDtype, info.weightDtype, info.mode)) {
        OP_LOGE(context->GetNodeName(), "dtype combination is unsupported");
        return ge::GRAPH_FAILED;
    }

    // 2. format
    if (predDesc->GetStorageFormat() != ge::FORMAT_ND || targetDesc->GetStorageFormat() != ge::FORMAT_ND ||
        doutDesc->GetStorageFormat() != ge::FORMAT_ND || gradDesc->GetStorageFormat() != ge::FORMAT_ND ||
        (info.hasWeight && weightDesc->GetStorageFormat() != ge::FORMAT_ND)) {
        OP_LOGE(context->GetNodeName(), "only ND format is supported");
        return ge::GRAPH_FAILED;
    }

    // 3. rank and supported non-empty shape
    if (!IsSupportedNonEmptyRank2(predShape) || !IsSupportedNonEmptyRank2(targetShape) ||
        !IsSupportedNonEmptyRank2(doutShape) || !IsSupportedNonEmptyRank2(gradShape) ||
        (info.hasWeight && !IsSupportedNonEmptyRank2(weightShape))) {
        OP_LOGE(context->GetNodeName(), "rank or shape is outside the supported domain");
        return ge::GRAPH_FAILED;
    }

    // 4. attributes
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* alpha = attrs->GetFloat(0);
        const float* gamma = attrs->GetFloat(1);
        const char* reduction = attrs->GetStr(2);
        if (alpha != nullptr) {
            if (!std::isfinite(*alpha)) {
                OP_LOGE(context->GetNodeName(), "alpha must be finite");
                return ge::GRAPH_FAILED;
            }
            info.alpha = *alpha;
        }
        if (gamma != nullptr) {
            if (!std::isfinite(*gamma)) {
                OP_LOGE(context->GetNodeName(), "gamma must be finite");
                return ge::GRAPH_FAILED;
            }
            info.gamma = *gamma;
        }
        if (reduction != nullptr) {
            const std::string value(reduction);
            if (value == "mean") {
                info.reduction = Reduction::MEAN;
            } else if (value == "sum") {
                info.reduction = Reduction::SUM;
            } else if (value == "none") {
                info.reduction = Reduction::NONE;
            } else {
                OP_LOGE(context->GetNodeName(), "invalid reduction");
                return ge::GRAPH_FAILED;
            }
        }
    }

    // 5. exact shape equality; broadcast is unsupported
    if (!SameShape(predShape, targetShape) || !SameShape(predShape, doutShape) || !SameShape(predShape, gradShape) ||
        (info.hasWeight && !SameShape(predShape, weightShape))) {
        OP_LOGE(context->GetNodeName(), "all tensor shapes must equal pred shape");
        return ge::GRAPH_FAILED;
    }

    const auto& shape = predShape->GetStorageShape();
    const int64_t n = shape.GetDim(0);
    const int64_t c = shape.GetDim(1);
    if (n > std::numeric_limits<int64_t>::max() / c) {
        OP_LOGE(context->GetNodeName(), "N*C overflows int64");
        return ge::GRAPH_FAILED;
    }

    info.dim0 = n * c;
    info.predBytes = DtypeBytes(info.predDtype);
    info.doutBytes = DtypeBytes(info.doutDtype);
    info.weightBytes = info.hasWeight ? DtypeBytes(info.weightDtype) : 0;
    return ge::GRAPH_SUCCESS;
}

bool ReadPlatformResources(gert::TilingContext* context, int64_t& availableCoreNum, int64_t& platformUbBytes)
{
    const auto* compileInfo = context->GetCompileInfo<SigmoidFocalLossGradCompileInfo>();
    if (compileInfo != nullptr && compileInfo->availableCoreNum > 0 && compileInfo->platformUbBytes > 0) {
        availableCoreNum = compileInfo->availableCoreNum;
        platformUbBytes = compileInfo->platformUbBytes;
        return true;
    }

    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return false;
    }
    const platform_ascendc::PlatformAscendC platform(platformInfo);
    const uint64_t coreNum = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (coreNum == 0 || ubBytes == 0 || coreNum > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        ubBytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return false;
    }
    availableCoreNum = std::min<int64_t>(static_cast<int64_t>(coreNum), kMaxLaunchBlockDim);
    platformUbBytes = static_cast<int64_t>(ubBytes);
    return true;
}

bool ComputeMultiCoreSplit(int64_t dim0, int64_t minDtypeBits, int64_t availableCoreNum,
                           SigmoidFocalLossGradTilingData& td)
{
    if (dim0 <= 0 || availableCoreNum <= 0 || (minDtypeBits != 16 && minDtypeBits != 32)) {
        return false;
    }

    const int64_t minElemsPerCore = kMinBitsPerCore / minDtypeBits;
    const int64_t requestedCoreNum = CeilDiv(dim0, minElemsPerCore);
    const int64_t launchCoreNum = std::min(availableCoreNum, kMaxLaunchBlockDim);
    const int64_t coreNum = std::max<int64_t>(1, std::min(requestedCoreNum, launchCoreNum));
    if (coreNum > std::numeric_limits<int32_t>::max()) {
        return false;
    }

    int64_t blockFormer = 0;
    if (!AlignUp(CeilDiv(dim0, coreNum), kElemAlign, blockFormer)) {
        return false;
    }
    const int64_t blockNum = CeilDiv(dim0, blockFormer);

    td.coreNum = static_cast<int32_t>(coreNum);
    td.blockFormer = blockFormer;
    td.blockNum = blockNum;
    return true;
}

bool ComputeUbSplit(const ShapeInfo& info, int64_t platformUbBytes, SigmoidFocalLossGradTilingData& td)
{
    const bool isBranch8 = info.mode == kBranch8TilingKey;
    const bool isBranch9 = info.mode == kBranch9TilingKey;
    const bool isBranch10 = info.mode == kBranch10TilingKey;
    const bool isBranch11 = info.mode == kBranch11TilingKey;
    if (isBranch8 && (info.hasWeight != kBranch8HasWeight || info.predBytes != kBranch8PredBytes ||
                      info.doutBytes != kBranch8DoutBytes)) {
        return false;
    }
    if (isBranch9 && (info.hasWeight != kBranch9HasWeight || info.predBytes != kBranch9PredBytes ||
                      info.doutBytes != kBranch9DoutBytes)) {
        return false;
    }
    if (isBranch10 && (info.hasWeight != kBranch10HasWeight || info.predBytes != kBranch10PredBytes ||
                       info.doutBytes != kBranch10DoutBytes)) {
        return false;
    }
    if (isBranch11 && (info.hasWeight != kBranch11HasWeight || info.predBytes != kBranch11PredBytes ||
                       info.doutBytes != kBranch11DoutBytes)) {
        return false;
    }
    const int64_t ubAvailableBytes = AlignDown(platformUbBytes, kUbAlignBytes);
    const int64_t minElemBytes = info.hasWeight ?
                                     std::min({info.predBytes, int64_t{4}, info.doutBytes, info.weightBytes}) :
                                     std::min({info.predBytes, int64_t{4}, info.doutBytes});
    const int64_t alignElems = isBranch8 ? kBranch8AlignElems :
                                           (isBranch9 ? kBranch9AlignElems :
                                                        (isBranch10 ? kBranch10AlignElems :
                                                                      (isBranch11 ? kBranch11AlignElems :
                                                                                    kUbAlignBytes / minElemBytes)));
    const int64_t perElemBytes = isBranch8 ?
                                     kBranch8PerElemBytes :
                                     (isBranch9 ?
                                          kBranch9PerElemBytes :
                                          (isBranch10 ? kBranch10PerElemBytes :
                                                        (isBranch11 ? kBranch11PerElemBytes :
                                                                      (info.hasWeight ?
                                                                           76 + 2 * info.predBytes + info.doutBytes +
                                                                               info.weightBytes :
                                                                           72 + 2 * info.predBytes + info.doutBytes))));
    const int64_t maxTileElems = ubAvailableBytes / perElemBytes;
    const int64_t ubFormer = std::min(td.blockFormer, AlignDown(maxTileElems, alignElems));
    if (ubFormer < alignElems || perElemBytes * ubFormer > ubAvailableBytes) {
        return false;
    }

    const int64_t blockTail = info.dim0 - (td.blockNum - 1) * td.blockFormer;
    td.ubFormer = ubFormer;
    td.ubLoopOfFormerBlock = CeilDiv(td.blockFormer, ubFormer);
    td.ubTailOfFormerBlock = td.blockFormer - (td.ubLoopOfFormerBlock - 1) * ubFormer;
    td.ubLoopOfTailBlock = CeilDiv(blockTail, ubFormer);
    td.ubTailOfTailBlock = blockTail - (td.ubLoopOfTailBlock - 1) * ubFormer;
    return true;
}

ge::graphStatus FillAndCommitTiling(gert::TilingContext* context, const ShapeInfo& info,
                                    SigmoidFocalLossGradTilingData& td)
{
    td.dim0 = info.dim0;
    td.alpha = info.alpha;
    td.gamma = info.gamma;
    td.reduceMeanCoef = info.reduction == Reduction::MEAN ? 1.0F / static_cast<float>(info.dim0) : 1.0F;

    auto* raw = context->GetRawTilingData();
    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    auto* platformInfo = context->GetPlatformInfo();
    if (raw == nullptr || raw->GetData() == nullptr || platformInfo == nullptr || workspaceSizes == nullptr ||
        raw->GetCapacity() < sizeof(td)) {
        OP_LOGE(context->GetNodeName(), "tiling buffer or workspace is invalid");
        return ge::GRAPH_FAILED;
    }

    if (memcpy_s(raw->GetData(), raw->GetCapacity(), &td, sizeof(td)) != EOK) {
        OP_LOGE(context->GetNodeName(), "Failed to copy tiling data");
        return ge::GRAPH_FAILED;
    }
    raw->SetDataSize(sizeof(td));

    if (context->SetBlockDim(static_cast<uint32_t>(td.blockNum)) != ge::GRAPH_SUCCESS ||
        context->SetTilingKey(info.mode) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set tiling launch metadata");
        return ge::GRAPH_FAILED;
    }
    const platform_ascendc::PlatformAscendC platform(platformInfo);
    workspaceSizes[0] = platform.GetLibApiWorkSpaceSize();

    OP_LOGI(context->GetNodeName(),
            "mode=%u dim0=%ld coreNum=%d blockFormer=%ld blockNum=%ld "
            "ubFormer=%ld formerLoop=%ld formerTail=%ld tailLoop=%ld "
            "tailTail=%ld alpha=%f gamma=%f meanCoef=%f",
            info.mode, td.dim0, td.coreNum, td.blockFormer, td.blockNum, td.ubFormer, td.ubLoopOfFormerBlock,
            td.ubTailOfFormerBlock, td.ubLoopOfTailBlock, td.ubTailOfTailBlock, td.alpha, td.gamma, td.reduceMeanCoef);
    return ge::GRAPH_SUCCESS;
}

} // namespace

ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGI(context->GetNodeName(), "Enter SigmoidFocalLossGradTilingFunc");

    int64_t availableCoreNum = 0;
    int64_t platformUbBytes = 0;
    if (!ReadPlatformResources(context, availableCoreNum, platformUbBytes)) {
        OP_LOGE(context->GetNodeName(), "platform resources are invalid");
        return ge::GRAPH_FAILED;
    }

    ShapeInfo info;
    if (ValidateAndFlatten(context, info) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    SigmoidFocalLossGradTilingData td{};
    const bool hasFp16 = info.predDtype == ge::DT_FLOAT16 || info.doutDtype == ge::DT_FLOAT16 ||
                         (info.hasWeight && info.weightDtype == ge::DT_FLOAT16);
    const int64_t minDtypeBits = info.mode == kBranch8TilingKey ?
                                     kBranch8MinDtypeBits :
                                     (info.mode == kBranch9TilingKey ?
                                          kBranch9MinDtypeBits :
                                          (info.mode == kBranch10TilingKey ?
                                               kBranch10MinDtypeBits :
                                               (info.mode == kBranch11TilingKey ? kBranch11MinDtypeBits :
                                                                                  (hasFp16 ? 16 : 32))));
    if (!ComputeMultiCoreSplit(info.dim0, minDtypeBits, availableCoreNum, td) ||
        !ComputeUbSplit(info, platformUbBytes, td)) {
        OP_LOGE(context->GetNodeName(), "tiling resource split failed");
        return ge::GRAPH_FAILED;
    }

    return FillAndCommitTiling(context, info, td);
}

ge::graphStatus TilingPrepareForSigmoidFocalLossGrad(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* platformInfo = context->GetPlatformInfo();
    auto* compileInfo = context->GetCompiledInfo<SigmoidFocalLossGradCompileInfo>();
    if (platformInfo == nullptr || compileInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const platform_ascendc::PlatformAscendC platform(platformInfo);
    const uint64_t coreNum = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (coreNum == 0 || ubBytes == 0 || coreNum > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        ubBytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return ge::GRAPH_FAILED;
    }
    compileInfo->availableCoreNum = static_cast<int64_t>(coreNum);
    compileInfo->platformUbBytes = static_cast<int64_t>(ubBytes);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SigmoidFocalLossGrad)
    .Tiling(TilingFunc)
    .TilingParse<SigmoidFocalLossGradCompileInfo>(TilingPrepareForSigmoidFocalLossGrad);

} // namespace optiling
