/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include <cmath>
#include "../../op_kernel/arch35/fake_quant_with_min_max_args_tiling_data.h"
#include "../../op_kernel/arch35/fake_quant_with_min_max_args_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t FLOOR_TMP_SIZE = 4096;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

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

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FakeQuantWithMinMaxArgsTilingFunc(gert::TilingContext* context)
{
    // 1. Get platform info
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2. Get input shape
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    int64_t totalIdx = inputShapeX.GetShapeSize();

    // 3. Get attributes
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* minPtr = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, minPtr);
    const float* maxPtr = attrs->GetAttrPointer<float>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxPtr);
    const int64_t* numBitsPtr = attrs->GetAttrPointer<int64_t>(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, numBitsPtr);
    const bool* narrowRangePtr = attrs->GetAttrPointer<bool>(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, narrowRangePtr);

    float minVal = *minPtr;
    float maxVal = *maxPtr;
    int64_t numBits = *numBitsPtr;
    bool narrowRange = *narrowRangePtr;

    // Input validation
    OP_CHECK_IF(numBits < 2 || numBits > 16,
        OP_LOGE(context, "numBits must be in [2,16], got %ld", numBits),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(minVal >= maxVal,
        OP_LOGE(context, "min must be less than max, got min=%f max=%f", minVal, maxVal),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(std::isnan(minVal) || std::isinf(minVal) || std::isnan(maxVal) || std::isinf(maxVal),
        OP_LOGE(context, "min/max must be finite, got min=%f max=%f", minVal, maxVal),
        return ge::GRAPH_FAILED);

    // 4. Nudge precomputation (double precision to avoid float rounding errors)
    double quantMin = narrowRange ? 1.0 : 0.0;
    double quantMax = static_cast<double>((1LL << numBits) - 1);
    double scale = (static_cast<double>(maxVal) - static_cast<double>(minVal)) / (quantMax - quantMin);
    double zeroPointFromMin = quantMin - static_cast<double>(minVal) / scale;
    double nudgedZeroPoint;
    if (zeroPointFromMin < quantMin) {
        nudgedZeroPoint = quantMin;
    } else if (zeroPointFromMin > quantMax) {
        nudgedZeroPoint = quantMax;
    } else {
        nudgedZeroPoint = std::round(zeroPointFromMin);
    }
    double nudgedMin = (quantMin - nudgedZeroPoint) * scale;
    double nudgedMax = (quantMax - nudgedZeroPoint) * scale;
    double invScale = 1.0 / scale;

    // 5. Get workspace
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 6. Set tiling data
    FakeQuantWithMinMaxArgsTilingData* tiling = context->GetTilingData<FakeQuantWithMinMaxArgsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(FakeQuantWithMinMaxArgsTilingData), 0, sizeof(FakeQuantWithMinMaxArgsTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);

    // Multi-core split
    tiling->totalLength = totalIdx;
    int64_t blockFactor = CeilAlign(CeilDiv(totalIdx, coreNum), ubBlockSize);
    int64_t usedCoreNum = CeilDiv(totalIdx, blockFactor);
    int64_t perCoreLength = blockFactor;

    // UB split - calculate single and double buffer tile lengths
    int64_t ubAvail = static_cast<int64_t>(ubSize) - FLOOR_TMP_SIZE;
    // Double buffer: 2 in + 2 out = 4 buffers
    int64_t tileLengthDouble = FloorAlign(FloorDiv(ubAvail / TYPE_SIZE, static_cast<int64_t>(4)), ubBlockSize);
    // Single buffer: 1 in + 1 out = 2 buffers
    int64_t tileLengthSingle = FloorAlign(FloorDiv(ubAvail / TYPE_SIZE, static_cast<int64_t>(2)), ubBlockSize);

    // Choose buffer mode
    bool useDoubleBuf;
    int64_t tileLength;
    if (perCoreLength <= tileLengthSingle) {
        useDoubleBuf = false;
        tileLength = tileLengthSingle;
    } else {
        useDoubleBuf = true;
        tileLength = tileLengthDouble;
    }

    tiling->tileLength = static_cast<uint32_t>(tileLength);
    tiling->tileNum = static_cast<uint32_t>(CeilDiv(perCoreLength, tileLength));
    tiling->tailLength = static_cast<uint32_t>(perCoreLength % tileLength == 0 ? tileLength : perCoreLength % tileLength);
    tiling->nudgedMin = static_cast<float>(nudgedMin);
    tiling->nudgedMax = static_cast<float>(nudgedMax);
    tiling->scale = static_cast<float>(scale);
    tiling->invScale = static_cast<float>(invScale);
    tiling->floorTmpSize = static_cast<uint32_t>(FLOOR_TMP_SIZE);
    tiling->useDoubleBuf = useDoubleBuf;

    context->SetBlockDim(usedCoreNum);

    // 7. Set TilingKey
    uint32_t dTypeX = static_cast<uint32_t>(ge::DT_FLOAT);
    uint64_t bufferMode = useDoubleBuf ? 1 : 0;
    ASCENDC_TPL_SEL_PARAM(context, dTypeX, bufferMode);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForFakeQuantWithMinMaxArgs([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct FakeQuantWithMinMaxArgsCompileInfo {};

IMPL_OP_OPTILING(FakeQuantWithMinMaxArgs)
    .Tiling(FakeQuantWithMinMaxArgsTilingFunc)
    .TilingParse<FakeQuantWithMinMaxArgsCompileInfo>(TilingParseForFakeQuantWithMinMaxArgs);

} // namespace optiling
