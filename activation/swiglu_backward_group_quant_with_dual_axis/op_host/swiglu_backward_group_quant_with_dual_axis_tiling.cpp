/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#include "swiglu_backward_group_quant_with_dual_axis_tiling.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstring>
#include "error_util.h"
#include "log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"
#include "../op_kernel/swiglu_backward_group_quant_with_dual_axis_tiling_key.h"

using namespace ge;
using namespace SwigluGroupQuantBackwardOp;

namespace optiling {
namespace {
constexpr int64_t INPUT_GRAD_Y = 0;
constexpr int64_t INPUT_X = 1;
constexpr int64_t INPUT_WEIGHT = 2;
constexpr int64_t INPUT_Y_ORIGIN = 3;
constexpr int64_t INPUT_GROUP_INDEX = 4;
constexpr int64_t OUTPUT_Y1 = 0;
constexpr int64_t OUTPUT_SCALE1 = 1;
constexpr int64_t OUTPUT_Y2 = 2;
constexpr int64_t OUTPUT_SCALE2 = 3;
constexpr int64_t OUTPUT_GRAD_WEIGHT = 4;
constexpr int64_t ATTR_CLAMP_LIMIT = 0;
constexpr int64_t ATTR_ALPHA = 1;
constexpr int64_t ATTR_BIAS = 2;
constexpr int64_t ATTR_QUANT_MODE = 3;
constexpr int64_t ATTR_DST_TYPE = 4;
constexpr int64_t QUANT_DUAL_AXIS_MX = 1;
constexpr int64_t FP8_E4M3FN = 36;
constexpr int64_t FP8_E5M2 = 35;
constexpr int64_t MX_BLOCK_SIZE = 32;
constexpr int64_t SCALE_PAIR = 2;
constexpr int64_t TILE_M = 64;
constexpr int64_t TILE_N = 128;
constexpr int64_t DB = 2;
constexpr int64_t GRAD_WEIGHT_MAX_TILE_H = 2048;
constexpr int64_t GRAD_WEIGHT_MAX_TILE_TOKENS = TILE_M;
constexpr int64_t VF_LEN_FP32 = 64;
constexpr int64_t UB_BLOCK_SIZE = 32;

bool IsXType(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16;
}

bool IsWeightType(ge::DataType dtype)
{
    return IsXType(dtype) || dtype == ge::DT_FLOAT;
}
} // namespace

ge::graphStatus SwigluGroupQuantBackwardMxTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    param_.totalCoreNum = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    param_.ubSize = static_cast<int64_t>(ubSize);
    OP_CHECK_IF(param_.totalCoreNum <= 0 || param_.ubSize <= 0,
                OP_LOGE(context_->GetNodeName(), "invalid AIV core or UB size"), return ge::GRAPH_FAILED);
    auto workspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspace);
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantBackwardMxTiling::ParseAttrs()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto clampLimit = attrs->GetAttrPointer<float>(ATTR_CLAMP_LIMIT);
    auto alpha = attrs->GetAttrPointer<float>(ATTR_ALPHA);
    auto bias = attrs->GetAttrPointer<float>(ATTR_BIAS);
    auto quantMode = attrs->GetAttrPointer<int64_t>(ATTR_QUANT_MODE);
    auto dstType = attrs->GetAttrPointer<int64_t>(ATTR_DST_TYPE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, clampLimit);
    OP_CHECK_NULL_WITH_CONTEXT(context_, alpha);
    OP_CHECK_NULL_WITH_CONTEXT(context_, bias);
    OP_CHECK_NULL_WITH_CONTEXT(context_, quantMode);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dstType);

    param_.clampLimit = *clampLimit;
    param_.hasClampLimit = param_.clampLimit > 0.0f;
    param_.alpha = *alpha;
    param_.bias = *bias;
    param_.quantMode = *quantMode;
    param_.dstType = *dstType;
    OP_CHECK_IF(param_.clampLimit != -1.0f && param_.clampLimit <= 0.0f,
                OP_LOGE(context_->GetNodeName(), "clamp_limit must be -1 or positive"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(param_.alpha <= 0.0f, OP_LOGE(context_->GetNodeName(), "alpha must be positive"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(param_.quantMode != QUANT_DUAL_AXIS_MX,
                OP_LOGE(context_->GetNodeName(), "quant_mode must be 1"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(param_.dstType != FP8_E5M2 && param_.dstType != FP8_E4M3FN,
                OP_LOGE(context_->GetNodeName(), "dst_type must be FLOAT8_E5M2(35) or FLOAT8_E4M3FN(36)"),
                return ge::GRAPH_FAILED);

    auto x = context_->GetInputShape(INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, x);
    const auto& shape = x->GetStorageShape();
    const int64_t rank = shape.GetDimNum();
    OP_CHECK_IF(rank < 2 || rank > 8, OP_LOGE(context_->GetNodeName(), "x rank must be in [2, 8]"),
                return ge::GRAPH_FAILED);
    param_.totalRows = 1;
    param_.dimBatch = 1;
    for (int64_t i = 0; i < rank - 1; ++i) {
        OP_CHECK_IF(shape.GetDim(i) <= 0, OP_LOGE(context_->GetNodeName(), "x dimensions must be positive"),
                    return ge::GRAPH_FAILED);
        param_.totalRows *= shape.GetDim(i);
        if (i < rank - 2) {
            param_.dimBatch *= shape.GetDim(i);
        }
    }
    param_.dimM = shape.GetDim(rank - 2);
    const int64_t width = shape.GetDim(rank - 1);
    OP_CHECK_IF(width <= 0 || width % 64 != 0,
                OP_LOGE(context_->GetNodeName(), "x last dimension must be a positive multiple of 64"),
                return ge::GRAPH_FAILED);
    param_.dimN = width / SCALE_PAIR;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantBackwardMxTiling::CheckDtypes()
{
    auto gradY = context_->GetInputDesc(INPUT_GRAD_Y);
    auto x = context_->GetInputDesc(INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradY);
    OP_CHECK_NULL_WITH_CONTEXT(context_, x);
    const auto xType = x->GetDataType();
    OP_CHECK_IF(!IsXType(xType) || gradY->GetDataType() != xType,
                OP_LOGE(context_->GetNodeName(), "x and grad_y must have matching FLOAT16/BF16 dtype"),
                return ge::GRAPH_FAILED);

    auto weight = context_->GetOptionalInputDesc(INPUT_WEIGHT);
    auto yOrigin = context_->GetOptionalInputDesc(INPUT_Y_ORIGIN);
    param_.hasWeight = weight != nullptr;
    OP_CHECK_IF((weight == nullptr) != (yOrigin == nullptr),
                OP_LOGE(context_->GetNodeName(), "weight and y_origin must be provided together"),
                return ge::GRAPH_FAILED);
    if (weight != nullptr) {
        OP_CHECK_IF(!IsWeightType(weight->GetDataType()),
                    OP_LOGE(context_->GetNodeName(), "weight must be FLOAT16, BFLOAT16 or FLOAT32"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(yOrigin->GetDataType() != xType,
                    OP_LOGE(context_->GetNodeName(), "y_origin dtype must match x"), return ge::GRAPH_FAILED);
        auto gradWeight = context_->GetOutputDesc(OUTPUT_GRAD_WEIGHT);
        OP_CHECK_NULL_WITH_CONTEXT(context_, gradWeight);
        OP_CHECK_IF(gradWeight->GetDataType() != weight->GetDataType(),
                    OP_LOGE(context_->GetNodeName(), "grad_weight dtype must match weight"), return ge::GRAPH_FAILED);
        if (weight->GetDataType() == ge::DT_FLOAT16) {
            param_.weightDtype = TPL_WEIGHT_FP16;
        } else if (weight->GetDataType() == ge::DT_BF16) {
            param_.weightDtype = TPL_WEIGHT_BF16;
        } else {
            param_.weightDtype = TPL_WEIGHT_FP32;
        }
    }

    auto groupIndex = context_->GetOptionalInputDesc(INPUT_GROUP_INDEX);
    param_.hasGroupIndex = groupIndex != nullptr;
    OP_CHECK_IF(groupIndex == nullptr && weight != nullptr,
                OP_LOGE(context_->GetNodeName(), "weight requires group_index"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(groupIndex != nullptr && groupIndex->GetDataType() != ge::DT_INT64,
                OP_LOGE(context_->GetNodeName(), "group_index must be INT64"), return ge::GRAPH_FAILED);

    auto y1 = context_->GetOutputDesc(OUTPUT_Y1);
    auto scale1 = context_->GetOutputDesc(OUTPUT_SCALE1);
    auto y2 = context_->GetOutputDesc(OUTPUT_Y2);
    auto scale2 = context_->GetOutputDesc(OUTPUT_SCALE2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, y1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scale1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, y2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scale2);
    const auto yType = param_.dstType == FP8_E5M2 ? ge::DT_FLOAT8_E5M2 : ge::DT_FLOAT8_E4M3FN;
    OP_CHECK_IF(y1->GetDataType() != yType || y2->GetDataType() != yType,
                OP_LOGE(context_->GetNodeName(), "y1/y2 dtype must match dst_type"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(scale1->GetDataType() != ge::DT_FLOAT8_E8M0 || scale2->GetDataType() != ge::DT_FLOAT8_E8M0,
                OP_LOGE(context_->GetNodeName(), "scale1/scale2 must be FLOAT8_E8M0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantBackwardMxTiling::CheckShapes()
{
    auto x = context_->GetInputShape(INPUT_X);
    auto gradY = context_->GetInputShape(INPUT_GRAD_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context_, x);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradY);
    const auto& xs = x->GetStorageShape();
    const auto& gs = gradY->GetStorageShape();
    const int64_t rank = xs.GetDimNum();
    OP_CHECK_IF(gs.GetDimNum() != rank, OP_LOGE(context_->GetNodeName(), "grad_y rank must match x"),
                return ge::GRAPH_FAILED);
    for (int64_t i = 0; i < rank - 1; ++i) {
        OP_CHECK_IF(gs.GetDim(i) != xs.GetDim(i),
                    OP_LOGE(context_->GetNodeName(), "grad_y prefix dimensions must match x"),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(gs.GetDim(rank - 1) != param_.dimN,
                OP_LOGE(context_->GetNodeName(), "x last dimension must be twice grad_y last dimension"),
                return ge::GRAPH_FAILED);

    auto groupIndex = context_->GetOptionalInputShape(INPUT_GROUP_INDEX);
    param_.numGroups = 1;
    if (groupIndex != nullptr) {
        const auto& shape = groupIndex->GetStorageShape();
        OP_CHECK_IF(shape.GetDimNum() != 1 || shape.GetDim(0) <= 0,
                    OP_LOGE(context_->GetNodeName(), "group_index must be a non-empty 1D tensor"),
                    return ge::GRAPH_FAILED);
        param_.numGroups = shape.GetDim(0);
    }

    auto weight = context_->GetOptionalInputShape(INPUT_WEIGHT);
    auto yOrigin = context_->GetOptionalInputShape(INPUT_Y_ORIGIN);
    if (weight != nullptr) {
        auto gradWeight = context_->GetOutputShape(OUTPUT_GRAD_WEIGHT);
        OP_CHECK_NULL_WITH_CONTEXT(context_, yOrigin);
        OP_CHECK_NULL_WITH_CONTEXT(context_, gradWeight);
        OP_CHECK_IF(weight->GetStorageShape().GetShapeSize() != param_.totalRows,
                    OP_LOGE(context_->GetNodeName(), "weight must contain T elements"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(yOrigin->GetStorageShape() != gs,
                    OP_LOGE(context_->GetNodeName(), "y_origin shape must match grad_y"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(gradWeight->GetStorageShape() != weight->GetStorageShape(),
                    OP_LOGE(context_->GetNodeName(), "grad_weight shape must match weight"), return ge::GRAPH_FAILED);
    }

    auto y1 = context_->GetOutputShape(OUTPUT_Y1);
    auto scale1 = context_->GetOutputShape(OUTPUT_SCALE1);
    auto y2 = context_->GetOutputShape(OUTPUT_Y2);
    auto scale2 = context_->GetOutputShape(OUTPUT_SCALE2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, y1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scale1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, y2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scale2);
    OP_CHECK_IF(y1->GetStorageShape() != xs || y2->GetStorageShape() != xs,
                OP_LOGE(context_->GetNodeName(), "y1/y2 shape must match x"), return ge::GRAPH_FAILED);

    const auto& s1 = scale1->GetStorageShape();
    OP_CHECK_IF(s1.GetDimNum() != rank + 1, OP_LOGE(context_->GetNodeName(), "scale1 rank must be x rank + 1"),
                return ge::GRAPH_FAILED);
    for (int64_t i = 0; i < rank - 1; ++i) {
        OP_CHECK_IF(s1.GetDim(i) != xs.GetDim(i),
                    OP_LOGE(context_->GetNodeName(), "scale1 prefix dimensions must match x"),
                    return ge::GRAPH_FAILED);
    }
    const int64_t width = param_.dimN * SCALE_PAIR;
    OP_CHECK_IF(s1.GetDim(rank - 1) != Ops::Base::CeilDiv(width, MX_BLOCK_SIZE * SCALE_PAIR) ||
                    s1.GetDim(rank) != SCALE_PAIR,
                OP_LOGE(context_->GetNodeName(), "scale1 tail dimensions are invalid"), return ge::GRAPH_FAILED);

    const auto& s2 = scale2->GetStorageShape();
    if (param_.hasGroupIndex != 0) {
        const int64_t scale2Rows = param_.totalRows / (MX_BLOCK_SIZE * SCALE_PAIR) + param_.numGroups;
        OP_CHECK_IF(s2.GetDimNum() != 3 || s2.GetDim(0) != scale2Rows || s2.GetDim(1) != width ||
                        s2.GetDim(2) != SCALE_PAIR,
                    OP_LOGE(context_->GetNodeName(), "group scale2 shape must be [T/64 + G, 2H, 2]"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(s2.GetDimNum() != rank + 1,
                    OP_LOGE(context_->GetNodeName(), "batch scale2 rank must be x rank + 1"),
                    return ge::GRAPH_FAILED);
        for (int64_t i = 0; i < rank - 2; ++i) {
            OP_CHECK_IF(s2.GetDim(i) != xs.GetDim(i),
                        OP_LOGE(context_->GetNodeName(), "scale2 batch dimensions must match x"),
                        return ge::GRAPH_FAILED);
        }
        OP_CHECK_IF(s2.GetDim(rank - 2) != Ops::Base::CeilDiv(param_.dimM, MX_BLOCK_SIZE * SCALE_PAIR) ||
                        s2.GetDim(rank - 1) != width || s2.GetDim(rank) != SCALE_PAIR,
                    OP_LOGE(context_->GetNodeName(), "batch scale2 tail dimensions are invalid"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantBackwardMxTiling::ComputeTiling()
{
    const int64_t nTiles = Ops::Base::CeilDiv(param_.dimN, TILE_N);
    const int64_t rowBlocks = param_.hasGroupIndex != 0 ? Ops::Base::CeilDiv(param_.totalRows, TILE_M) :
                                                         param_.dimBatch * Ops::Base::CeilDiv(param_.dimM, TILE_M);
    const int64_t workBlocks = rowBlocks * nTiles;
    param_.usedCoreNum = std::min(param_.totalCoreNum, std::max<int64_t>(1, workBlocks));
    if (param_.hasGroupIndex != 0) {
        param_.usedCoreNum = param_.totalCoreNum;
        param_.mode = nTiles < param_.totalCoreNum ? TPL_MODE_ROTATE : TPL_MODE_BLOCK;
    } else {
        param_.mode = TPL_MODE_BLOCK;
    }

    const int64_t elementBytes = 2;
    const int64_t halfTile = TILE_M * TILE_N;
    const int64_t inputQueueBytes = halfTile * elementBytes * (DB * 2 + DB);
    const int64_t weightQueueBytes = param_.hasWeight == 0 ? 0 : TILE_M * sizeof(float) * DB;
    const int64_t quantScratchBytes = halfTile * SCALE_PAIR * elementBytes;
    const int64_t quantOutputQueueBytes = halfTile * SCALE_PAIR * DB * 2;
    const int64_t scale1Bytes = TILE_M * MX_BLOCK_SIZE;
    const int64_t scale1QueueBytes = scale1Bytes * SCALE_PAIR * DB;
    const int64_t scale2Bytes = TILE_N * SCALE_PAIR * (TILE_M / 64 * 3) + 128;
    const int64_t scale2QueueBytes = scale2Bytes * DB;
    const int64_t scale2ReciprocalBytes = TILE_N * SCALE_PAIR * (TILE_M / 64 * SCALE_PAIR) * elementBytes;
    const int64_t fixedUbBytes = inputQueueBytes + weightQueueBytes + quantOutputQueueBytes + scale1QueueBytes +
        scale2QueueBytes + scale1Bytes + scale2ReciprocalBytes;
    int64_t gradXScratchBytes = quantScratchBytes;
    param_.gradWeightTileTokens = 1;
    if (param_.hasWeight != 0) {
        const int64_t gradWeightFixedBytes = VF_LEN_FP32 * sizeof(float) + SCALE_PAIR * UB_BLOCK_SIZE;
        const int64_t gradWeightBytesPerH = SCALE_PAIR * elementBytes + sizeof(float);
        const int64_t availableH =
            (param_.ubSize - fixedUbBytes - gradWeightFixedBytes) / gradWeightBytesPerH;
        const int64_t alignedAvailableH = availableH / VF_LEN_FP32 * VF_LEN_FP32;
        param_.gradWeightTileH = std::min(
            {std::max(param_.dimN, VF_LEN_FP32), alignedAvailableH, GRAD_WEIGHT_MAX_TILE_H});
        OP_CHECK_IF(param_.gradWeightTileH < VF_LEN_FP32,
                    OP_LOGE(context_->GetNodeName(), "insufficient UB for gradWeight: availableH=%ld", availableH),
                    return ge::GRAPH_FAILED);

        // For small H, process several tokens in one gradWeight input
        // transfer. The arithmetic for each token remains unchanged, but
        // the per-token MTE2/V synchronization overhead is amortized.
        if (param_.dimN >= VF_LEN_FP32 && param_.dimN < TILE_N * 8 &&
            param_.gradWeightTileH == param_.dimN) {
            const int64_t gradWeightInputBytesPerToken =
                param_.dimN * SCALE_PAIR * elementBytes;
            const int64_t gradWeightAccumBytes = param_.dimN * sizeof(float);
            for (int64_t tokens = 1; tokens <= GRAD_WEIGHT_MAX_TILE_TOKENS; ++tokens) {
                // The kernel finalizes each token with an aligned vector store.
                const int64_t outputBytes = tokens * UB_BLOCK_SIZE;
                const int64_t gradWeightFixedBytesForBatch =
                    gradWeightAccumBytes + VF_LEN_FP32 * sizeof(float) +
                    UB_BLOCK_SIZE + outputBytes;
                const int64_t candidateBytes =
                    tokens * gradWeightInputBytesPerToken +
                    gradWeightFixedBytesForBatch;
                if (fixedUbBytes + candidateBytes <= param_.ubSize) {
                    param_.gradWeightTileTokens = tokens;
                    gradXScratchBytes = std::max(quantScratchBytes, candidateBytes);
                } else {
                    break;
                }
            }
        }

        if (param_.gradWeightTileTokens == 1) {
            const int64_t gradWeightScratchBytes = param_.gradWeightTileH * gradWeightBytesPerH +
                gradWeightFixedBytes;
            gradXScratchBytes = std::max(quantScratchBytes, gradWeightScratchBytes);
        }
    }
    const int64_t needUb = fixedUbBytes + gradXScratchBytes;
    OP_CHECK_IF(needUb > param_.ubSize,
                OP_LOGE(context_->GetNodeName(), "MX base tile exceeds UB: need=%ld, ub=%ld", needUb, param_.ubSize),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void SwigluGroupQuantBackwardMxTiling::SetTilingKey()
{
    const uint64_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint32_t>(param_.mode), TPL_MX_MODE,
                                                  static_cast<uint32_t>(param_.hasGroupIndex),
                                                  static_cast<uint32_t>(param_.hasWeight),
                                                  static_cast<uint32_t>(param_.weightDtype),
                                                  static_cast<uint32_t>(param_.hasClampLimit));
    context_->SetTilingKey(tilingKey);
    context_->SetBlockDim(param_.usedCoreNum);
}

ge::graphStatus SwigluGroupQuantBackwardMxTiling::SaveTiling()
{
    SwigluGroupQuantBackwardMxTilingData tilingData{};
    tilingData.usedCoreNum = param_.usedCoreNum;
    tilingData.totalRows = param_.totalRows;
    tilingData.dimBatch = param_.dimBatch;
    tilingData.dimM = param_.dimM;
    tilingData.dimN = param_.dimN;
    tilingData.numGroups = param_.numGroups;
    tilingData.quantMode = param_.quantMode;
    tilingData.tileM = TILE_M;
    tilingData.tileN = TILE_N;
    tilingData.nTiles = Ops::Base::CeilDiv(param_.dimN, TILE_N);
    tilingData.scale1PairStride = Ops::Base::CeilDiv(param_.dimN * SCALE_PAIR, MX_BLOCK_SIZE * SCALE_PAIR) * SCALE_PAIR;
    tilingData.gradWeightTileH = param_.gradWeightTileH;
    tilingData.gradWeightTileTokens = param_.gradWeightTileTokens;
    tilingData.alpha = param_.alpha;
    tilingData.clampLimit = param_.clampLimit;
    tilingData.bias = param_.bias;
    auto raw = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, raw);
    OP_CHECK_IF(sizeof(tilingData) > raw->GetCapacity(),
                OP_LOGE(context_->GetNodeName(), "tiling data exceeds capacity"), return ge::GRAPH_FAILED);
    auto ret = memcpy_s(raw->GetData(), raw->GetCapacity(), &tilingData, sizeof(tilingData));
    OP_CHECK_IF(ret != EOK, OP_LOGE(context_->GetNodeName(), "failed to save tiling data"),
                return ge::GRAPH_FAILED);
    raw->SetDataSize(sizeof(tilingData));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantBackwardMxTiling::DoTiling()
{
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS || ParseAttrs() != ge::GRAPH_SUCCESS ||
        CheckDtypes() != ge::GRAPH_SUCCESS || CheckShapes() != ge::GRAPH_SUCCESS ||
        ComputeTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    SetTilingKey();
    return SaveTiling();
}

ge::graphStatus TilingForSwigluGroupQuantBackwardMx(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("SwigluGroupQuantBackwardMx", "tiling context is null"),
                return ge::GRAPH_FAILED);
    SwigluGroupQuantBackwardMxTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus Tiling4SwigluGroupQuantBackward(gert::TilingContext* context)
{
    return TilingForSwigluGroupQuantBackwardMx(context);
}

static ge::graphStatus TilingPrepare4SwigluGroupQuantBackward(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SwigluGroupQuantBackward)
    .Tiling(Tiling4SwigluGroupQuantBackward)
    .TilingParse<CoreCompileInfo>(TilingPrepare4SwigluGroupQuantBackward);

} // namespace optiling
