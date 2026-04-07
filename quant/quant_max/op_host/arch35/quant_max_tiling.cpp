#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../op_kernel/arch35/quant_max_tiling_data.h"
#include "../../op_kernel/arch35/quant_max_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;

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

static uint32_t MapRoundMode(const char* roundModeStr)
{
    // Default: CAST_RINT = 1 (round to nearest even, standard for fp8 quantization)
    if (roundModeStr == nullptr) return 1;
    // "0" -> CAST_RINT (default fp8 rounding)
    // "1" -> CAST_RINT (round to nearest even)
    // "2" -> CAST_ROUND (round away from zero)
    // "3" -> CAST_TRUNC (truncate toward zero)
    if (roundModeStr[0] == '2') return 2;
    if (roundModeStr[0] == '3') return 3;
    return 1;  // Default to CAST_RINT for fp8 quantization
}

static ge::graphStatus QuantMaxTilingFunc(gert::TilingContext* context)
{
    // 1. 平台信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. 输入信息
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    int64_t totalLength = inputX->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalLength <= 0, OP_LOGE(context, "totalLength <= 0"), return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtypeX = inputDesc->GetDataType();

    // 3. 算子属性
    const auto* dstTypePtr = context->GetAttrs()->GetInt(0);  // dst_type
    OP_CHECK_NULL_WITH_CONTEXT(context, dstTypePtr);
    int64_t dstTypeVal = *dstTypePtr;
    OP_CHECK_IF(dstTypeVal < 0 || dstTypeVal > 2,
        OP_LOGE(context, "dstType must be 0/1/2, got %ld", dstTypeVal), return ge::GRAPH_FAILED);
    uint32_t dstType = static_cast<uint32_t>(dstTypeVal);

    const auto* roundModePtr = context->GetAttrs()->GetStr(1);  // round_mode
    uint32_t roundMode = MapRoundMode(roundModePtr);

    // 4. 多核切分
    int64_t blockFactor = CeilDiv(totalLength, coreNum);
    int64_t usedCoreNum = CeilDiv(totalLength, blockFactor);

    // 5. UB 切分 (双缓冲)
    // FP32 mode: 2×inQueue(4B) + 2×outQueue(align32(1B)) + fp32Buf(4B) = ~14B/elem
    // FP16/BF16 mode: 2×inQueue(2B) + 2×outQueue(align32(1B)) + fp32Buf(4B) = ~10B/elem
    constexpr uint32_t fixedBufSize = 4096 + 256;  // reduceTmpBuf + scalarBuf
    uint64_t perElemSize;
    int64_t alignElems;  // 32B alignment in elements

    if (dtypeX == ge::DT_FLOAT) {
        perElemSize = 2 * 4 + 2 * 1 + 4;  // 14
        alignElems = 32 / sizeof(float);  // 8
    } else {
        perElemSize = 2 * 2 + 2 * 1 + 4;  // 10
        alignElems = 32 / sizeof(uint16_t);  // 16
    }
    // Reserve extra 64 bytes for alignment padding on outBuf and inBuf
    int64_t ubFactor = FloorAlign(
        static_cast<int64_t>((ubSize - fixedBufSize - 64) / perElemSize), alignElems);
    // Cap ubFactor so that ubFactor * sizeof(float) fits in uint16_t (DataCopyParams.len limit)
    // 65535 / 4 = 16383, floor-aligned to 8 = 16376
    constexpr int64_t MAX_UB_FACTOR = 16376;
    if (ubFactor > MAX_UB_FACTOR) {
        ubFactor = FloorAlign(MAX_UB_FACTOR, alignElems);
    }

    // 6. TilingData
    QuantMaxTilingData* tiling = context->GetTilingData<QuantMaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalLength = static_cast<uint64_t>(totalLength);
    tiling->blockFactor = static_cast<uint64_t>(blockFactor);
    tiling->ubFactor = static_cast<uint64_t>(ubFactor);
    tiling->coreNum = static_cast<uint32_t>(usedCoreNum);
    tiling->dstType = dstType;
    tiling->roundMode = roundMode;

    // 7. BlockDim
    context->SetBlockDim(usedCoreNum);

    // 8. Workspace (跨核 amax 合并: coreNum 个 float + 1 个 int32 计数器)
    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = static_cast<size_t>(usedCoreNum + 1) * sizeof(float);

    // 9. TilingKey
    uint32_t dTypeX = static_cast<uint32_t>(dtypeX);
    ASCENDC_TPL_SEL_PARAM(context, dTypeX, dstType);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForQuantMax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct QuantMaxCompileInfo {};

IMPL_OP_OPTILING(QuantMax).Tiling(QuantMaxTilingFunc).TilingParse<QuantMaxCompileInfo>(TilingParseForQuantMax);

} // namespace optiling
