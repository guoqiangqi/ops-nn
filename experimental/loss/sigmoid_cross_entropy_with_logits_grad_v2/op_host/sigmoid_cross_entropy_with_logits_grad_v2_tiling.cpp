#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/sigmoid_cross_entropy_with_logits_grad_v2_tiling_data.h"
#include <string>
#include <cstdio>

namespace optiling {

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

static uint32_t SelectBlockDim(uint32_t totalLength, uint32_t maxCoreNum, ge::DataType inputDtype)
{
    uint32_t blockDim = 1;
    if (totalLength >= LARGE_SHAPE_THRESHOLD) {
        if (totalLength <= 2 * 1024 * 1024) {
            blockDim = (inputDtype == ge::DT_FLOAT) ? maxCoreNum : 40;
        } else {
            blockDim = maxCoreNum;
        }
    } else {
        if (totalLength <= 8192) {
            blockDim = 4;
        } else if (totalLength <= 32768) {
            blockDim = (inputDtype == ge::DT_FLOAT) ? 8 : 4;
        } else if (totalLength <= 131072) {
            blockDim = 8;
        } else if (totalLength <= 524288) {
            blockDim = 12;
        } else {
            blockDim = 16;
        }

        if (totalLength <= SMALL_SHAPE_THRESHOLD) {
            blockDim = SelectAlignedBlockDimForSmallShape(totalLength, blockDim, maxCoreNum);
        }
    }

    if (blockDim > maxCoreNum) {
        blockDim = maxCoreNum;
    }
    return (blockDim == 0) ? 1 : blockDim;
}

static uint32_t SelectTileLength(uint32_t totalLength, uint32_t blockDim, ge::DataType inputDtype)
{
    uint32_t dataPerCore = (totalLength + blockDim - 1) / blockDim;
    if (dataPerCore == 0) {
        return 128;
    }

    uint32_t maxTileLength = (inputDtype == ge::DT_FLOAT) ? 2048 : 4096;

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
        if (tileLength > dataPerCore) {
            tileLength = dataPerCore;
        }
        return tileLength;
    }

    // Large-shape conservative tile strategy to preserve runtime stability.
    uint32_t tileLength = (inputDtype == ge::DT_FLOAT) ? 1024 : 1024;
    if (totalLength <= 8192) {
        tileLength = 128;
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
    return tileLength;
}

static void PrintDebugTilingInfo(uint32_t totalLength, uint32_t dtypeEnum, ge::DataType inputDtype)
{
    std::printf("[SigmoidCEGradV2][Tiling] total=%u dtype_enum=%u input_dtype=%d\n",
                totalLength, dtypeEnum, static_cast<int>(inputDtype));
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

    context->SetBlockDim(blockDim);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);
    tiling.set_tileLength(tileLength);

    float globalScale = 1.0f;
    bool isMean = true;
    const char* reductionStr = context->GetAttrs()->GetAttrPointer<char>(0);
    if (reductionStr != nullptr) {
        std::string reduction(reductionStr);
        if (reduction == "none" || reduction == "sum") {
            isMean = false;
        }
    }
    if (isMean && totalLength > 0) {
        globalScale = 1.0f / static_cast<float>(totalLength);
    }
    tiling.set_globalScale(globalScale);

    const gert::StorageShape* weightShape = context->GetOptionalInputShape(3);
    if (weightShape != nullptr) {
        OP_CHECK_IF(!IsSameShape(weightShape->GetOriginShape(), predictOriginShape),
                    OP_LOGE(context, "weight must have same shape as predict when broadcast is disabled"),
                    return ge::GRAPH_FAILED);
        tiling.set_has_weight(1);
    } else {
        tiling.set_has_weight(0);
    }

    const gert::StorageShape* posWeightShape = context->GetOptionalInputShape(4);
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
        PrintDebugTilingInfo(totalLength, tiling.get_dtype_enum(), inputDtype);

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
