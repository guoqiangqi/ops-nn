/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#include "swiglu_group_quant_grad_with_dual_axis_tiling.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstring>
#include "error_util.h"
#include "log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"
#include "activation/swiglu_group_quant_grad_with_dual_axis/op_kernel/swiglu_group_quant_grad_with_dual_axis_tiling_key.h"

using namespace ge;
using namespace SwigluGroupQuantGradWithDualAxisOp;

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
constexpr int64_t ATTR_DIM = 1;
constexpr int64_t ATTR_ALPHA = 2;
constexpr int64_t ATTR_BIAS = 3;
constexpr int64_t ATTR_INTERLEAVED = 4;
constexpr int64_t ATTR_QUANT_MODE = 5;
constexpr int64_t ATTR_DST_TYPE = 6;
constexpr int64_t ATTR_BLOCK_SIZE = 7;
constexpr int64_t QUANT_DUAL_AXIS_MX = 1;
constexpr int64_t FP8_E4M3FN = 36;
constexpr int64_t FP8_E5M2 = 35;
constexpr int64_t MX_BLOCK_SIZE = 32;
constexpr int64_t SCALE_PAIR = 2;
constexpr int64_t TILE_M = 64;
constexpr int64_t TILE_N = 128;
constexpr int64_t DB = 2;

bool IsFloatInput(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16;
}

bool IsFp8Output(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT8_E5M2;
}
} // namespace

ge::graphStatus SwigluGroupQuantGradWithDualAxisMxTiling::GetPlatformInfo()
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

ge::graphStatus SwigluGroupQuantGradWithDualAxisMxTiling::ParseAttrs()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto clampLimit = attrs->GetAttrPointer<float>(ATTR_CLAMP_LIMIT);
    auto dim = attrs->GetAttrPointer<int64_t>(ATTR_DIM);
    auto alpha = attrs->GetAttrPointer<float>(ATTR_ALPHA);
    auto bias = attrs->GetAttrPointer<float>(ATTR_BIAS);
    auto interleaved = attrs->GetAttrPointer<bool>(ATTR_INTERLEAVED);
    auto quantMode = attrs->GetAttrPointer<int64_t>(ATTR_QUANT_MODE);
    auto dstType = attrs->GetAttrPointer<int64_t>(ATTR_DST_TYPE);
    auto blockSize = attrs->GetAttrPointer<int64_t>(ATTR_BLOCK_SIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, clampLimit);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dim);
    OP_CHECK_NULL_WITH_CONTEXT(context_, alpha);
    OP_CHECK_NULL_WITH_CONTEXT(context_, bias);
    OP_CHECK_NULL_WITH_CONTEXT(context_, interleaved);
    OP_CHECK_NULL_WITH_CONTEXT(context_, quantMode);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dstType);
    OP_CHECK_NULL_WITH_CONTEXT(context_, blockSize);

    param_.clampLimit = *clampLimit;
    param_.hasClampLimit = param_.clampLimit > 0.0f ? 1 : 0;
    param_.alpha = *alpha;
    param_.bias = *bias;
    param_.quantMode = *quantMode;
    param_.dstType = *dstType;
    OP_CHECK_IF(param_.clampLimit != -1.0f && param_.clampLimit <= 0.0f,
                OP_LOGE(context_->GetNodeName(), "clamp_limit must be -1 or positive"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(param_.alpha <= 0.0f, OP_LOGE(context_->GetNodeName(), "alpha must be positive"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*interleaved, OP_LOGE(context_->GetNodeName(), "interleaved=true is not supported"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(param_.quantMode != QUANT_DUAL_AXIS_MX,
                OP_LOGE(context_->GetNodeName(), "MX tiling requires quant_mode=1"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(param_.dstType != FP8_E5M2 && param_.dstType != FP8_E4M3FN,
                OP_LOGE(context_->GetNodeName(), "dst_type must be FLOAT8_E5M2(35) or FLOAT8_E4M3FN(36)"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*blockSize != 0 && *blockSize != MX_BLOCK_SIZE,
                OP_LOGE(context_->GetNodeName(), "block_size must be 0 or 32"), return ge::GRAPH_FAILED);

    auto xShape = context_->GetInputShape(INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    int64_t rank = xShape->GetStorageShape().GetDimNum();
    OP_CHECK_IF(*dim != -1, OP_LOGE(context_->GetNodeName(), "only dim=-1 is supported"),
                return ge::GRAPH_FAILED);
    int64_t normalizedDim = rank - 1;

    const auto& shape = xShape->GetStorageShape();
    param_.totalRows = 1;
    for (int64_t i = 0; i < normalizedDim; ++i) {
        param_.totalRows *= shape.GetDim(i);
    }
    int64_t cut = shape.GetDim(normalizedDim);
    OP_CHECK_IF(cut <= 0 || cut % 2 != 0 || param_.totalRows <= 0,
                OP_LOGE(context_->GetNodeName(), "x has an invalid split shape"), return ge::GRAPH_FAILED);
    param_.dimN = cut / 2;
    OP_CHECK_IF(param_.dimN <= 0 || (param_.dimN * 2) % 64 != 0,
                OP_LOGE(context_->GetNodeName(), "the merged 2H width must be a positive multiple of 64"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantGradWithDualAxisMxTiling::CheckDtypes()
{
    auto gradY = context_->GetInputDesc(INPUT_GRAD_Y);
    auto x = context_->GetInputDesc(INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradY);
    OP_CHECK_NULL_WITH_CONTEXT(context_, x);
    auto xType = x->GetDataType();
    OP_CHECK_IF(!IsFloatInput(xType) || gradY->GetDataType() != xType,
                OP_LOGE(context_->GetNodeName(),
                        "quant_mode=1 supports only matching FLOAT16/BF16 grad_y and x"),
                return ge::GRAPH_FAILED);

    auto weight = context_->GetOptionalInputDesc(INPUT_WEIGHT);
    auto yOrigin = context_->GetOptionalInputDesc(INPUT_Y_ORIGIN);
    param_.hasWeight = weight == nullptr ? 0 : 1;
    param_.hasYOrigin = yOrigin == nullptr ? 0 : 1;
    OP_CHECK_IF(param_.hasWeight != param_.hasYOrigin,
                OP_LOGE(context_->GetNodeName(), "weight and y_origin must be provided together"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(weight != nullptr && yOrigin == nullptr,
                OP_LOGE(context_->GetNodeName(), "y_origin must be provided when weight exists"),
                return ge::GRAPH_FAILED);
    if (yOrigin != nullptr) {
        OP_CHECK_IF(yOrigin->GetDataType() != xType,
                    OP_LOGE(context_->GetNodeName(), "y_origin dtype must match x"), return ge::GRAPH_FAILED);
    }
    if (weight != nullptr) {
        OP_CHECK_IF(weight->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE(context_->GetNodeName(), "weight must be float32"),
                    return ge::GRAPH_FAILED);
        auto gradWeight = context_->GetOutputDesc(OUTPUT_GRAD_WEIGHT);
        OP_CHECK_NULL_WITH_CONTEXT(context_, gradWeight);
        OP_CHECK_IF(gradWeight->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE(context_->GetNodeName(), "grad_weight must be float32"), return ge::GRAPH_FAILED);
    }

    auto groupIndex = context_->GetOptionalInputDesc(INPUT_GROUP_INDEX);
    param_.hasGroupIndex = groupIndex == nullptr ? 0 : 1;
    OP_CHECK_IF(groupIndex == nullptr && (weight != nullptr || yOrigin != nullptr),
                OP_LOGE(context_->GetNodeName(), "weight and y_origin require group_index"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(groupIndex != nullptr && groupIndex->GetDataType() != ge::DT_INT64,
                OP_LOGE(context_->GetNodeName(), "group_index must be int64"), return ge::GRAPH_FAILED);

    auto y1 = context_->GetOutputDesc(OUTPUT_Y1);
    auto scale1 = context_->GetOutputDesc(OUTPUT_SCALE1);
    auto y2 = context_->GetOutputDesc(OUTPUT_Y2);
    auto scale2 = context_->GetOutputDesc(OUTPUT_SCALE2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, y1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scale1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, y2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scale2);
    const auto expectedYType = param_.dstType == FP8_E5M2 ? ge::DT_FLOAT8_E5M2 : ge::DT_FLOAT8_E4M3FN;
    OP_CHECK_IF(!IsFp8Output(y1->GetDataType()) || y1->GetDataType() != expectedYType ||
                    y2->GetDataType() != expectedYType,
                OP_LOGE(context_->GetNodeName(), "y1/y2 dtype must match dst_type"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(scale1->GetDataType() != ge::DT_FLOAT8_E8M0 || scale2->GetDataType() != ge::DT_FLOAT8_E8M0,
                OP_LOGE(context_->GetNodeName(), "mxscale1/mxscale2 must be FLOAT8_E8M0"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantGradWithDualAxisMxTiling::CheckShapes()
{
    auto x = context_->GetInputShape(INPUT_X);
    auto gradY = context_->GetInputShape(INPUT_GRAD_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context_, x);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradY);
    const auto& xShape = x->GetStorageShape();
    OP_CHECK_IF(xShape.GetDimNum() < 1 || xShape.GetDimNum() > 8 || xShape.GetShapeSize() <= 0,
                OP_LOGE(context_->GetNodeName(), "x rank must be in [1, 8] and x must be non-empty"),
                return ge::GRAPH_FAILED);
    int64_t gradYSize = gradY->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(gradYSize <= 0 || gradYSize % param_.dimN != 0,
                OP_LOGE(context_->GetNodeName(), "grad_y cannot be reshaped to [keep, H]"),
                return ge::GRAPH_FAILED);
    param_.keepRows = gradYSize / param_.dimN;
    OP_CHECK_IF(param_.keepRows != param_.totalRows,
                OP_LOGE(context_->GetNodeName(),
                        "quant_mode=1 requires grad_y to cover all T rows; group_index only groups MX quantization"),
                return ge::GRAPH_FAILED);

    auto groupIndex = context_->GetOptionalInputShape(INPUT_GROUP_INDEX);
    param_.numGroups = 1;
    if (groupIndex != nullptr) {
        const auto& shape = groupIndex->GetStorageShape();
        OP_CHECK_IF(shape.GetDimNum() != 1 || shape.GetDim(0) <= 0,
                    OP_LOGE(context_->GetNodeName(), "group_index must be a non-empty 1D tensor"),
                    return ge::GRAPH_FAILED);
        param_.numGroups = shape.GetDim(0);
        const gert::Tensor* groupIndexTensor = context_->GetOptionalInputTensor(INPUT_GROUP_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context_, groupIndexTensor);
        const int64_t* groupEnds = groupIndexTensor->GetData<int64_t>();
        OP_CHECK_NULL_WITH_CONTEXT(context_, groupEnds);
        int64_t previous = 0;
        for (int64_t i = 0; i < param_.numGroups; ++i) {
            OP_CHECK_IF(groupEnds[i] <= previous || groupEnds[i] > param_.totalRows,
                        OP_LOGE(context_->GetNodeName(),
                                "group_index must contain strictly increasing cumsum endpoints in (0, T]"),
                        return ge::GRAPH_FAILED);
            previous = groupEnds[i];
        }
        OP_CHECK_IF(previous != param_.totalRows,
                    OP_LOGE(context_->GetNodeName(), "the last group_index endpoint must equal T"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(param_.keepRows != param_.totalRows,
                    OP_LOGE(context_->GetNodeName(), "without group_index, grad_y must cover all T rows"),
                    return ge::GRAPH_FAILED);
    }

    auto yOrigin = context_->GetOptionalInputShape(INPUT_Y_ORIGIN);
    if (yOrigin != nullptr) {
        OP_CHECK_IF(yOrigin->GetStorageShape() != gradY->GetStorageShape(),
                    OP_LOGE(context_->GetNodeName(), "y_origin shape must equal grad_y shape"),
                    return ge::GRAPH_FAILED);
    }
    auto weight = context_->GetOptionalInputShape(INPUT_WEIGHT);
    if (weight != nullptr) {
        auto gradWeight = context_->GetOutputShape(OUTPUT_GRAD_WEIGHT);
        OP_CHECK_NULL_WITH_CONTEXT(context_, yOrigin);
        OP_CHECK_NULL_WITH_CONTEXT(context_, gradWeight);
        OP_CHECK_IF(weight->GetStorageShape().GetShapeSize() != param_.totalRows ||
                        gradWeight->GetStorageShape() != weight->GetStorageShape(),
                    OP_LOGE(context_->GetNodeName(), "weight/y_origin/grad_weight shape is invalid"),
                    return ge::GRAPH_FAILED);
    }

    auto y1 = context_->GetOutputShape(OUTPUT_Y1);
    auto scale1 = context_->GetOutputShape(OUTPUT_SCALE1);
    auto y2 = context_->GetOutputShape(OUTPUT_Y2);
    auto scale2 = context_->GetOutputShape(OUTPUT_SCALE2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, y1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scale1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, y2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scale2);
    int64_t width = param_.dimN * 2;
    const auto& y1Shape = y1->GetStorageShape();
    const auto& y2Shape = y2->GetStorageShape();
    OP_CHECK_IF(y1Shape.GetDimNum() != 2 || y1Shape.GetDim(0) != param_.keepRows || y1Shape.GetDim(1) != width ||
                    y2Shape != y1Shape,
                OP_LOGE(context_->GetNodeName(), "y1/y2 shape must be [keep, 2H]"), return ge::GRAPH_FAILED);
    const auto& s1 = scale1->GetStorageShape();
    OP_CHECK_IF(s1.GetDimNum() != 3 || s1.GetDim(0) != param_.keepRows ||
                    s1.GetDim(1) != Ops::Base::CeilDiv(width, MX_BLOCK_SIZE * SCALE_PAIR) ||
                    s1.GetDim(2) != SCALE_PAIR,
                OP_LOGE(context_->GetNodeName(), "mxscale1 shape is invalid"), return ge::GRAPH_FAILED);
    const auto& s2 = scale2->GetStorageShape();
    const int64_t scale2Rows = groupIndex == nullptr ?
        Ops::Base::CeilDiv(param_.totalRows, MX_BLOCK_SIZE * SCALE_PAIR) :
        param_.totalRows / (MX_BLOCK_SIZE * SCALE_PAIR) + param_.numGroups;
    OP_CHECK_IF(s2.GetDimNum() != 3 || s2.GetDim(0) != scale2Rows || s2.GetDim(1) != width ||
                    s2.GetDim(2) != SCALE_PAIR,
                OP_LOGE(context_->GetNodeName(), "mxscale2 shape must match grouped_dynamic_mx_quant layout"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantGradWithDualAxisMxTiling::ComputeTiling()
{
    int64_t nTiles = Ops::Base::CeilDiv(param_.dimN, TILE_N);
    int64_t workBlocks = Ops::Base::CeilDiv(param_.keepRows, TILE_M) * nTiles;
    param_.usedCoreNum = std::min(param_.totalCoreNum, std::max<int64_t>(1, workBlocks));
    if (param_.hasGroupIndex != 0) {
        param_.usedCoreNum = param_.totalCoreNum;
    }
    const int64_t elementBytes = context_->GetInputDesc(INPUT_X)->GetDataType() == ge::DT_FLOAT ? 4 : 2;
    const int64_t halfTile = TILE_M * TILE_N;
    const int64_t inputQueueBytes = halfTile * elementBytes * (DB * 2 + DB);
    const int64_t weightQueueBytes = param_.hasWeight == 0 ? 0 : TILE_M * sizeof(float) * DB;
    const int64_t gradXScratchBytes = halfTile * SCALE_PAIR * elementBytes;
    const int64_t quantOutputQueueBytes = halfTile * SCALE_PAIR * DB * 2;
    const int64_t scale1Bytes = TILE_M * MX_BLOCK_SIZE;
    const int64_t scale1QueueBytes = scale1Bytes * SCALE_PAIR * DB;
    const int64_t scale2Bytes = TILE_N * SCALE_PAIR * (TILE_M / (MX_BLOCK_SIZE * SCALE_PAIR) * 3) + 128;
    const int64_t scale2QueueBytes = scale2Bytes * DB;
    const int64_t scale2ReciprocalBytes = TILE_N * SCALE_PAIR *
        (TILE_M / (MX_BLOCK_SIZE * SCALE_PAIR) * SCALE_PAIR) * elementBytes;
    const int64_t needUb = inputQueueBytes + weightQueueBytes + gradXScratchBytes + quantOutputQueueBytes +
        scale1QueueBytes + scale2QueueBytes + scale1Bytes + scale2ReciprocalBytes;
    OP_CHECK_IF(needUb > param_.ubSize,
                OP_LOGE(context_->GetNodeName(), "MX base tile exceeds UB: need=%ld, ub=%ld", needUb, param_.ubSize),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void SwigluGroupQuantGradWithDualAxisMxTiling::SetTilingKey()
{
    const uint64_t tilingKey = GET_TPL_TILING_KEY(TPL_MX_MODE, static_cast<uint32_t>(param_.hasGroupIndex),
                                                  static_cast<uint32_t>(param_.hasWeight),
                                                  static_cast<uint32_t>(param_.hasYOrigin),
                                                  static_cast<uint32_t>(param_.hasClampLimit));
    context_->SetTilingKey(tilingKey);
    context_->SetBlockDim(param_.usedCoreNum);
}

ge::graphStatus SwigluGroupQuantGradWithDualAxisMxTiling::SaveTiling()
{
    SwigluGroupQuantGradWithDualAxisMxTilingData tilingData{};
    tilingData.usedCoreNum = param_.usedCoreNum;
    tilingData.totalRows = param_.totalRows;
    tilingData.keepRows = param_.keepRows;
    tilingData.dimN = param_.dimN;
    tilingData.numGroups = param_.numGroups;
    tilingData.quantMode = param_.quantMode;
    tilingData.tileM = TILE_M;
    tilingData.tileN = TILE_N;
    tilingData.nTiles = Ops::Base::CeilDiv(param_.dimN, TILE_N);
    tilingData.scale1PairStride =
        Ops::Base::CeilDiv(param_.dimN * 2, MX_BLOCK_SIZE * SCALE_PAIR) * SCALE_PAIR;
    tilingData.alpha = param_.alpha;
    tilingData.clampLimit = param_.clampLimit;
    tilingData.bias = param_.bias;
    auto rawTilingData = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawTilingData);
    OP_CHECK_IF(sizeof(tilingData) > rawTilingData->GetCapacity(),
                OP_LOGE(context_->GetNodeName(), "MX tiling data exceeds capacity"), return ge::GRAPH_FAILED);
    auto ret = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), &tilingData, sizeof(tilingData));
    OP_CHECK_IF(ret != EOK, OP_LOGE(context_->GetNodeName(), "failed to save MX tiling data"),
                return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tilingData));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantGradWithDualAxisMxTiling::DoTiling()
{
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS) { return ge::GRAPH_FAILED; }
    if (ParseAttrs() != ge::GRAPH_SUCCESS) { return ge::GRAPH_FAILED; }
    if (CheckDtypes() != ge::GRAPH_SUCCESS) { return ge::GRAPH_FAILED; }
    if (CheckShapes() != ge::GRAPH_SUCCESS) { return ge::GRAPH_FAILED; }
    if (ComputeTiling() != ge::GRAPH_SUCCESS) { return ge::GRAPH_FAILED; }
    SetTilingKey();
    return SaveTiling();
}

ge::graphStatus TilingForSwigluGroupQuantGradWithDualAxisMx(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("SwigluGroupQuantGradWithDualAxisMx", "tiling context is null"),
                return ge::GRAPH_FAILED);
    SwigluGroupQuantGradWithDualAxisMxTiling tiling(context);
    return tiling.DoTiling();
}


static ge::graphStatus Tiling4SwigluGroupQuantGradWithDualAxis(gert::TilingContext* context)
{
    return TilingForSwigluGroupQuantGradWithDualAxisMx(context);
}

static ge::graphStatus TilingPrepare4SwigluGroupQuantGradWithDualAxis(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SwigluGroupQuantGradWithDualAxis)
    .Tiling(Tiling4SwigluGroupQuantGradWithDualAxis)
    .TilingParse<CoreCompileInfo>(TilingPrepare4SwigluGroupQuantGradWithDualAxis)
    .TilingInputsDataDependency({INPUT_GROUP_INDEX});

} // namespace optiling
