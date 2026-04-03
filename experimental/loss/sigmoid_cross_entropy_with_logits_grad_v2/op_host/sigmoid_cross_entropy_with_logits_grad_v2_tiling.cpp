#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/sigmoid_cross_entropy_with_logits_grad_v2_tiling_data.h"
#include <string>
#include <algorithm>
#include <cctype>
#include <cstdio>

namespace optiling {

const uint32_t UB_SIZE = 248 * 1024;
const uint32_t SMALL_SHAPE_THRESHOLD = 128 * 1024;
const uint32_t LARGE_SHAPE_THRESHOLD = 1024 * 1020;
struct SigmoidCrossEntropyWithLogitsGradV2CompileInfo {};

static uint32_t GetMaxAivCoreNum(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return 8;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = static_cast<uint32_t>(ascendcPlatform.GetCoreNumAiv());
    return (coreNum == 0) ? 8 : coreNum;
}

static uint32_t SelectAlignedBlockDimForSmallShape(uint32_t totalLength, uint32_t preferredBlockDim, uint32_t maxCoreNum)
{
    if (preferredBlockDim == 0) {
        preferredBlockDim = 1;
    }
    if (preferredBlockDim > maxCoreNum) {
        preferredBlockDim = maxCoreNum;
    }

    uint32_t bestBlockDim = 0;
    uint32_t bestDistance = 0xFFFFFFFF;
    for (uint32_t candidate = 1; candidate <= maxCoreNum; ++candidate) {
        uint32_t dataPerCore = (totalLength + candidate - 1) / candidate;
        if ((dataPerCore % 16) != 0) {
            continue;
        }
        uint32_t distance = (candidate > preferredBlockDim) ? (candidate - preferredBlockDim)
                                                             : (preferredBlockDim - candidate);
        if (bestBlockDim == 0 || distance < bestDistance || (distance == bestDistance && candidate > bestBlockDim)) {
            bestBlockDim = candidate;
            bestDistance = distance;
        }
    }

    if (bestBlockDim == 0 || bestDistance > 2) {
        return preferredBlockDim;
    }
    return bestBlockDim;
}

static uint32_t SelectDivisibleBlockDim(uint32_t totalLength, uint32_t preferredBlockDim, uint32_t maxCoreNum)
{
    if (preferredBlockDim == 0) {
        preferredBlockDim = 1;
    }
    if (preferredBlockDim > maxCoreNum) {
        preferredBlockDim = maxCoreNum;
    }

    uint32_t best = 0;
    uint32_t bestDist = 0xFFFFFFFF;
    for (uint32_t c = 1; c <= maxCoreNum; ++c) {
        if ((totalLength % c) != 0) {
            continue;
        }
        uint32_t dist = (c > preferredBlockDim) ? (c - preferredBlockDim) : (preferredBlockDim - c);
        if (best == 0 || dist < bestDist || (dist == bestDist && c > best)) {
            best = c;
            bestDist = dist;
        }
    }
    if (best == 0) {
        return preferredBlockDim;
    }
    return best;
}

static uint32_t SelectDivisibleBlockDimAtLeast(
    uint32_t totalLength, uint32_t preferredBlockDim, uint32_t maxCoreNum, uint32_t minBlockDim)
{
    if (preferredBlockDim == 0) {
        preferredBlockDim = 1;
    }
    if (minBlockDim == 0) {
        minBlockDim = 1;
    }
    if (minBlockDim > maxCoreNum) {
        minBlockDim = maxCoreNum;
    }
    if (preferredBlockDim < minBlockDim) {
        preferredBlockDim = minBlockDim;
    }
    if (preferredBlockDim > maxCoreNum) {
        preferredBlockDim = maxCoreNum;
    }

    uint32_t best = 0;
    uint32_t bestDist = 0xFFFFFFFF;
    for (uint32_t c = minBlockDim; c <= maxCoreNum; ++c) {
        if ((totalLength % c) != 0) {
            continue;
        }
        uint32_t dist = (c > preferredBlockDim) ? (c - preferredBlockDim) : (preferredBlockDim - c);
        if (best == 0 || dist < bestDist || (dist == bestDist && c > best)) {
            best = c;
            bestDist = dist;
        }
    }

    if (best == 0) {
        return preferredBlockDim;
    }
    return best;
}

static uint32_t GetTileNumCapByDtype(ge::DataType inputDtype)
{
    if (inputDtype == ge::DT_FLOAT) {
        return 320;
    }
    if (inputDtype == ge::DT_BF16) {
        return 256;
    }
    return 256;
}

static uint32_t GetUbSafeMaxTileLength(ge::DataType inputDtype)
{
    // Use a UB-safe but not over-conservative cap to avoid excessive tile loops.
    uint32_t maxTileLength = (inputDtype == ge::DT_FLOAT) ? 3072 : 4608;
    uint32_t elemBytes = (inputDtype == ge::DT_FLOAT) ? 4 : 2;
    // Kernel UB usage per element:
    // - 6 queues (predict/target/dout/weight/pos_weight/out), each double-buffered.
    // - 6 fp32 calc buffers in VECCALC.
    // Use the worst case (weight and pos_weight present) for safety.
    constexpr uint32_t kQueueCount = 6;
    constexpr uint32_t kBufferNum = 2;
    constexpr uint32_t kFp32CalcBufNum = 5;
    uint32_t bytesPerElem = kQueueCount * kBufferNum * elemBytes + kFp32CalcBufNum * sizeof(float);
    uint32_t ubGuardBytes = 32 * 1024;
    uint32_t ubUsable = (UB_SIZE > ubGuardBytes) ? (UB_SIZE - ubGuardBytes) : UB_SIZE;
    uint32_t ubCapTile = (bytesPerElem == 0) ? 128 : (ubUsable / bytesPerElem);
    ubCapTile = (ubCapTile / 16) * 16;
    if (ubCapTile < 128) {
        ubCapTile = 128;
    }
    if (maxTileLength > ubCapTile) {
        maxTileLength = ubCapTile;
    }
    return maxTileLength;
}

static uint32_t SelectTailFreeTileLength(uint32_t dataPerCore, uint32_t maxTileLength)
{
    uint32_t upper = (dataPerCore < maxTileLength) ? dataPerCore : maxTileLength;
    upper = (upper / 16) * 16;
    if (upper < 128) {
        upper = 128;
    }

    for (uint32_t cand = upper; cand >= 128; cand -= 16) {
        if ((dataPerCore % cand) == 0) {
            return cand;
        }
        if (cand == 128) {
            break;
        }
    }
    return upper;
}

static uint32_t SelectBlockDim(uint32_t totalLength, uint32_t maxCoreNum, ge::DataType inputDtype)
{
    (void)inputDtype;
    // Prefer balanced splitting across cores without forcing totalLength divisibility.
    constexpr uint32_t kMinDataPerCore = 2048;
    uint32_t expectedBlocks = (totalLength + kMinDataPerCore - 1) / kMinDataPerCore;
    uint32_t blockDim = std::min(expectedBlocks, maxCoreNum);
    return (blockDim == 0) ? 1 : blockDim;
}

static uint32_t SelectTileLength(uint32_t totalLength, uint32_t blockDim, ge::DataType inputDtype)
{
    uint32_t dataPerCore = (totalLength + blockDim - 1) / blockDim;
    if (dataPerCore == 0) {
        return 128;
    }

    uint32_t maxTileLength = GetUbSafeMaxTileLength(inputDtype);

    if (inputDtype == ge::DT_FLOAT && totalLength >= LARGE_SHAPE_THRESHOLD) {
        // Stability-first for large fp32: use a medium tile to avoid both UB risk and excessive loop count.
        uint32_t tileLength = maxTileLength;
        if (tileLength > dataPerCore) {
            tileLength = dataPerCore;
        }
        if (tileLength < 128) {
            tileLength = 128;
        }
        tileLength = (tileLength / 16) * 16;
        if (tileLength == 0) {
            tileLength = 16;
        }
        if (tileLength > maxTileLength) {
            tileLength = maxTileLength;
        }
        return tileLength;
    }

    if (totalLength <= SMALL_SHAPE_THRESHOLD) {
        uint32_t tileLength = dataPerCore;
        if (tileLength > maxTileLength) {
            tileLength = maxTileLength;
        }
        if (tileLength < 128) {
            tileLength = 128;
        }

        if (tileLength < dataPerCore) {
            tileLength = dataPerCore;
            if (tileLength > maxTileLength) {
                tileLength = maxTileLength;
            }
        }

        if (inputDtype == ge::DT_FLOAT && totalLength <= 32768 && tileLength > 1024) {
            tileLength = 1024;
        }
        if (inputDtype != ge::DT_FLOAT && totalLength <= 8192 && tileLength > 1024) {
            tileLength = 1024;
        }

        if (tileLength > dataPerCore) {
            tileLength = dataPerCore;
        }

        tileLength = (tileLength / 16) * 16;
        if (tileLength == 0) {
            tileLength = 16;
        }
        return tileLength;
    }

    uint32_t tileLength = 128;
    if (totalLength > SMALL_SHAPE_THRESHOLD) {
        // Large-shape path: use the largest safe tile to minimize loop count.
        tileLength = SelectTailFreeTileLength(dataPerCore, maxTileLength);
    } else {
        tileLength = (inputDtype == ge::DT_FLOAT) ? 512 : 1024;
        if (totalLength <= 8192) {
            tileLength = 128;
        }
        tileLength = SelectTailFreeTileLength(dataPerCore, tileLength);
    }

    if (tileLength > dataPerCore) {
        tileLength = dataPerCore;
    }

    if (tileLength < 128) {
        tileLength = 128;
    }

    tileLength = (tileLength / 16) * 16;
    if (tileLength == 0) {
        tileLength = 16;
    }

    if (tileLength > maxTileLength) {
        tileLength = maxTileLength;
    }

    if (totalLength > SMALL_SHAPE_THRESHOLD) {
        uint32_t tileNum = (dataPerCore + tileLength - 1) / tileLength;
        uint32_t tileNumCap = GetTileNumCapByDtype(inputDtype);
        if (tileNum > tileNumCap) {
            uint32_t requiredTileLength = (dataPerCore + tileNumCap - 1) / tileNumCap;
            requiredTileLength = ((requiredTileLength + 15) / 16) * 16;
            if (requiredTileLength > maxTileLength) {
                requiredTileLength = maxTileLength;
            }
            if (requiredTileLength > tileLength) {
                tileLength = requiredTileLength;
            }
        }
    }

    return tileLength;
}

static void PrintDebugTilingInfo(uint32_t totalLength, uint32_t dtypeEnum, ge::DataType inputDtype,
                                 uint32_t blockDim, uint32_t tileNum, uint32_t tileLength)
{
    std::printf("[SigmoidCEGradV2][Tiling] total=%u dtype_enum=%u input_dtype=%d block=%u tileNum=%u tileLen=%u\n",
                totalLength, dtypeEnum, static_cast<int>(inputDtype), blockDim, tileNum, tileLength);
    std::fflush(stdout);
}

static bool IsSameShape(const gert::Shape& lhs, const gert::Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}

static int32_t GetReductionType(gert::TilingContext* context)
{
    // 0:none, 1:mean, 2:sum. Default to mean for compatibility.
    if (context == nullptr || context->GetAttrs() == nullptr) {
        return 1;
    }
    auto attrs = context->GetAttrs();

    auto strAttr = attrs->GetStr(0);
    if (strAttr != nullptr) {
        std::string reduction = strAttr;
        std::transform(reduction.begin(), reduction.end(), reduction.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (reduction == "none" || reduction == "n") {
            return 0;
        }
        if (reduction == "mean" || reduction == "m") {
            return 1;
        }
        if (reduction == "sum" || reduction == "s") {
            return 2;
        }
    }

    auto intAttr = attrs->GetInt(0);
    if (intAttr != nullptr) {
        if (*intAttr == 0) {
            return 0;
        }
        if (*intAttr == 1) {
            return 1;
        }
        if (*intAttr == 2) {
            return 2;
        }
    }
    return 1;
}

static ge::graphStatus TilingParseForSigmoidCrossEntropyWithLogitsGradV2([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SigmoidCrossEntropyWithLogitsGradV2TilingFunc(gert::TilingContext* context)
{
    SigmoidCrossEntropyWithLogitsGradV2TilingData tiling;

    const gert::StorageShape* predictShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, predictShape);
    const gert::StorageShape* targetShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetShape);
    const gert::StorageShape* doutShape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, doutShape);

    const gert::Shape& predictOriginShape = predictShape->GetOriginShape();
    const gert::Shape& targetOriginShape = targetShape->GetOriginShape();
    const gert::Shape& doutOriginShape = doutShape->GetOriginShape();
    OP_CHECK_IF(!IsSameShape(predictOriginShape, targetOriginShape),
                OP_LOGE(context, "predict and target must have same shape"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsSameShape(predictOriginShape, doutOriginShape),
                OP_LOGE(context, "predict and dout must have same shape"), return ge::GRAPH_FAILED);

    uint32_t totalLength = predictOriginShape.GetShapeSize();

    auto inputDtype = context->GetInputDesc(0)->GetDataType();
    uint32_t maxCoreNum = GetMaxAivCoreNum(context);
    uint32_t blockDim = SelectBlockDim(totalLength, maxCoreNum, inputDtype);
    uint32_t tileLength = SelectTileLength(totalLength, blockDim, inputDtype);
    uint32_t dataPerCore = (totalLength + blockDim - 1) / blockDim;
    uint32_t tileNum = (dataPerCore + tileLength - 1) / tileLength;

    bool isLargeFp32 = (inputDtype == ge::DT_FLOAT && totalLength >= LARGE_SHAPE_THRESHOLD);
    if (totalLength > SMALL_SHAPE_THRESHOLD && !isLargeFp32) {
        uint32_t tileNumCap = GetTileNumCapByDtype(inputDtype);
        if (tileNum > tileNumCap) {
            uint32_t maxTileLength = GetUbSafeMaxTileLength(inputDtype);
            uint64_t maxDataPerCore = static_cast<uint64_t>(tileNumCap) * static_cast<uint64_t>(maxTileLength);
            if (maxDataPerCore > 0) {
                uint32_t requiredBlockDim = static_cast<uint32_t>(
                    (static_cast<uint64_t>(totalLength) + maxDataPerCore - 1) / maxDataPerCore);
                if (requiredBlockDim > 0 && requiredBlockDim > blockDim) {
                    blockDim = (requiredBlockDim > maxCoreNum) ? maxCoreNum : requiredBlockDim;

                    tileLength = SelectTileLength(totalLength, blockDim, inputDtype);
                    dataPerCore = (totalLength + blockDim - 1) / blockDim;
                    tileNum = (dataPerCore + tileLength - 1) / tileLength;
                }
            }
        }
    }

    context->SetBlockDim(blockDim);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);
    tiling.set_tileLength(tileLength);

    float globalScale = 1.0f;
    int32_t reductionType = GetReductionType(context);
    bool isMean = (reductionType == 1);
    if (isMean && totalLength > 0) {
        globalScale = 1.0f / static_cast<float>(totalLength);
    }
    tiling.set_globalScale(globalScale);

    const gert::StorageShape* weightShape = context->GetOptionalInputShape(3);
    if (weightShape == nullptr) {
        weightShape = context->GetInputShape(3);
    }
    if (weightShape != nullptr) {
        OP_CHECK_IF(!IsSameShape(weightShape->GetOriginShape(), predictOriginShape),
                    OP_LOGE(context, "weight must have same shape as predict when broadcast is disabled"),
                    return ge::GRAPH_FAILED);
        tiling.set_has_weight(1);
    } else {
        tiling.set_has_weight(0);
    }

    const gert::StorageShape* posWeightShape = context->GetOptionalInputShape(4);
    if (posWeightShape == nullptr) {
        posWeightShape = context->GetInputShape(4);
    }
    if (posWeightShape != nullptr) {
        OP_CHECK_IF(!IsSameShape(posWeightShape->GetOriginShape(), predictOriginShape),
                    OP_LOGE(context, "pos_weight must have same shape as predict when broadcast is disabled"),
                    return ge::GRAPH_FAILED);
        tiling.set_has_pos_weight(1);
    } else {
        tiling.set_has_pos_weight(0);
    }

    // Keep legacy fields zeroed for compatibility with existing tiling struct.
    tiling.set_bcast_mode_weight(0);
    tiling.set_bcast_vec_len_weight(0);
    tiling.set_bcast_mode_pos(0);
    tiling.set_bcast_vec_len_pos(0);

    if (inputDtype == ge::DT_FLOAT) {
        tiling.set_dtype_enum(1);
    } else if (inputDtype == ge::DT_BF16) {
        tiling.set_dtype_enum(2);
    } else {
        tiling.set_dtype_enum(0);
    }
    PrintDebugTilingInfo(totalLength, tiling.get_dtype_enum(), inputDtype, blockDim, tileNum, tileLength);

    OP_LOGI(context,
        "SigmoidGradV2 tiling: total=%u maxCore=%u block=%u tileNum=%u tileLen=%u scale=%f has_weight=%u has_pos_weight=%u dtype=%u",
        totalLength, maxCoreNum, blockDim, tileNum, tileLength, globalScale,
        tiling.get_has_weight(), tiling.get_has_pos_weight(), tiling.get_dtype_enum());

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SigmoidCrossEntropyWithLogitsGradV2)
    .Tiling(SigmoidCrossEntropyWithLogitsGradV2TilingFunc)
    .TilingParse<SigmoidCrossEntropyWithLogitsGradV2CompileInfo>(TilingParseForSigmoidCrossEntropyWithLogitsGradV2);

} // namespace optiling
