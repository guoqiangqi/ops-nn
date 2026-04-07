#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/sigmoid_cross_entropy_with_logits_grad_v2_tiling_data.h"
#include <string>
#include <algorithm>
#include <cctype>

namespace optiling {

#define BLOCK_SIZE_32 32U

struct SigmoidCrossEntropyWithLogitsGradV2CompileInfo {};

static ge::graphStatus CalculateCoreBlockNums(
    uint64_t inputLengthAlgin, int64_t coreNum, uint64_t tileBlockNum, uint64_t inputBytes,
    uint64_t tileDataNum, uint64_t& smallCoreDataNum, uint64_t& bigCoreDataNum, uint64_t& smallTailDataNum,
    uint64_t& bigTailDataNum, uint64_t& finalSmallTileNum, uint64_t& finalBigTileNum, uint64_t& tailBlockNum)
{
    uint64_t everyCoreInputBlockNum = inputLengthAlgin / BLOCK_SIZE_32 / coreNum;
    tailBlockNum = (inputLengthAlgin / BLOCK_SIZE_32) % coreNum;

    smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE_32 / inputBytes;
    uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
    smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
    smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;

    everyCoreInputBlockNum += 1;
    bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE_32 / inputBytes;
    uint64_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
    finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
    bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;

    return ge::GRAPH_SUCCESS;
}

static int32_t GetReductionType(gert::TilingContext* context)
{
    if (context == nullptr || context->GetAttrs() == nullptr) {
        return 2;
    }
    auto attrs = context->GetAttrs();

    // Prefer string attr because runtime may materialize integer attr with internal enum values.
    auto strAttr = attrs->GetStr(0);
    if (strAttr != nullptr) {
        std::string reduction = strAttr;
        std::transform(reduction.begin(), reduction.end(), reduction.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (reduction == "none" || reduction == "n") {
            return 0;
        }
        if (reduction == "sum" || reduction == "s") {
            return 1;
        }
        if (reduction == "mean" || reduction == "m") {
            return 2;
        }
    }

    auto intAttr = attrs->GetInt(0);
    if (intAttr != nullptr) {
        return *intAttr;
    }

    return 2;
}

static ge::graphStatus TilingParseForSigmoidCrossEntropyWithLogitsGradV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SigmoidCrossEntropyWithLogitsGradV2TilingFunc(gert::TilingContext* context)
{
    SigmoidCrossEntropyWithLogitsGradV2TilingData tiling;
    constexpr uint64_t RESERVED_UB_SIZE = 64U * 1024U;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    uint64_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    auto inputDtype = context->GetInputDesc(0)->GetDataType();

    uint32_t dtypeEnum = 0;
    uint64_t inputBytes = 2;
    if (inputDtype == ge::DT_FLOAT) {
        dtypeEnum = 1;
        inputBytes = 4;
    } else if (inputDtype == ge::DT_BF16) {
        dtypeEnum = 2;
    }

    bool hasWeight = context->GetOptionalInputShape(3) != nullptr;
    bool hasPosWeight = context->GetOptionalInputShape(4) != nullptr;
    tiling.set_has_weight(hasWeight ? 1 : 0);
    tiling.set_has_pos_weight(hasPosWeight ? 1 : 0);
    tiling.set_dtype_enum(dtypeEnum);

    float globalScale = 1.0f;
    if (GetReductionType(context) == 2 && totalLength > 0) {
        globalScale = 1.0f / static_cast<float>(totalLength);
    }
    tiling.set_globalScale(globalScale);

    uint32_t numTensors = 4 + (hasWeight ? 1 : 0) + (hasPosWeight ? 1 : 0);
    uint32_t calcBlocks = (5 * 4) / inputBytes;
    uint32_t currentUbBlockNum = numTensors * 2 + calcBlocks;

    uint64_t inputLength = totalLength * inputBytes;
    uint64_t inputLengthAlgin = ((inputLength + BLOCK_SIZE_32 - 1) / BLOCK_SIZE_32) * BLOCK_SIZE_32;

    int64_t aivNum = ascendcPlatform.GetCoreNumAiv();
    if (aivNum == 0) {
        aivNum = ascendcPlatform.GetCoreNum();
    }
    int64_t optimalCoreNum = static_cast<int64_t>((totalLength + 1023) / 1024);
    if (optimalCoreNum == 0) {
        optimalCoreNum = 1;
    }
    uint64_t totalBlocks = inputLengthAlgin / BLOCK_SIZE_32;
    if (totalBlocks == 0) {
        totalBlocks = 1;
    }

    int64_t coreNum = std::min(optimalCoreNum, aivNum);
    coreNum = std::min(static_cast<uint64_t>(coreNum), totalBlocks);
    coreNum = 1;

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ubSize = ubSize > RESERVED_UB_SIZE ? ubSize - RESERVED_UB_SIZE : ubSize / 2;

    uint64_t tileBlockNum = (ubSize / BLOCK_SIZE_32) / currentUbBlockNum;
    if (tileBlockNum == 0) {
        tileBlockNum = 1;
    }
    uint64_t tileDataNum = (tileBlockNum * BLOCK_SIZE_32) / inputBytes;

    uint64_t smallCoreDataNum = 0;
    uint64_t bigCoreDataNum = 0;
    uint64_t smallTailDataNum = 0;
    uint64_t bigTailDataNum = 0;
    uint64_t finalSmallTileNum = 0;
    uint64_t finalBigTileNum = 0;
    uint64_t tailBlockNum = 0;

    CalculateCoreBlockNums(
        inputLengthAlgin, coreNum, tileBlockNum, inputBytes, tileDataNum, smallCoreDataNum,
        bigCoreDataNum, smallTailDataNum, bigTailDataNum, finalSmallTileNum, finalBigTileNum, tailBlockNum);

    tiling.set_smallCoreDataNum(smallCoreDataNum);
    tiling.set_bigCoreDataNum(bigCoreDataNum);
    tiling.set_tileDataNum(tileDataNum);
    tiling.set_smallTailDataNum(smallTailDataNum);
    tiling.set_bigTailDataNum(bigTailDataNum);
    tiling.set_finalSmallTileNum(finalSmallTileNum);
    tiling.set_finalBigTileNum(finalBigTileNum);
    tiling.set_tailBlockNum(tailBlockNum);

    context->SetBlockDim(coreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // context->SetWorkspaceNum(1);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = sysWorkspaceSize;
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SigmoidCrossEntropyWithLogitsGradV2)
    .Tiling(SigmoidCrossEntropyWithLogitsGradV2TilingFunc)
    .TilingParse<SigmoidCrossEntropyWithLogitsGradV2CompileInfo>(TilingParseForSigmoidCrossEntropyWithLogitsGradV2);

} // namespace optiling
