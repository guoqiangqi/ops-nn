/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*! 
 * \file smooth_l1_loss_v2_tiling.cpp
 * \brief SmoothL1LossV2 tiling
 */
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/smooth_l1_loss_v2_tiling_data.h"
#include "../op_kernel/smooth_l1_loss_v2_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

#define BLOCK_SIZE 32U
#define UB_DATA_NUM_FLOAT_NONE 5U
#define UB_DATA_NUM_FLOAT_REDUCE 4U
#define UB_DATA_NUM_OTHER_NONE 6U
#define UB_DATA_NUM_OTHER_REDUCE 5U
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t TILE_SPLIT_NUM_NONE = 4096;
constexpr uint32_t TILE_SPLIT_NUM_REDUCE = 2048;
constexpr uint32_t SINGLE_CORE_THRESHOLD = 8192;
constexpr uint32_t SYNC_WORKSPACE_REGION_NUM = 2;
constexpr uint32_t WS_SYS_SIZE = 0;
struct SmoothL1LossV2CompileInfo {};

static ge::graphStatus TilingParseForSmoothL1LossV2([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    // Prefer AIV core number in runtime, and fall back to generic core number for compatibility.
    coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum <= 0) {
        coreNum = ascendcPlatform.GetCoreNum();
    }
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context, int64_t coreNum, int reductionType)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    size_t usrSize = 0;
    if (reductionType != 0) {
        OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);
        size_t syncSize = static_cast<size_t>(coreNum) * BLOCK_SIZE * SYNC_WORKSPACE_REGION_NUM;
        // Reserve 8 float lanes per core for cross-core reduction staging.
        size_t reduceSize = static_cast<size_t>(coreNum) * 8U * sizeof(float);
        usrSize = syncSize + reduceSize;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static std::string GetReductionAttr(gert::TilingContext* context)
{
    std::string reduction;
    if (context == nullptr) {
        return reduction;
    }
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        // Attr order in op_def: sigma(0), reduction(1)
        auto attr = attrs->GetStr(1);
        if (attr == nullptr) {
            // Some UT/runtime paths may provide only reduction as the first string attr.
            attr = attrs->GetStr(0);
        }
        if (attr != nullptr) {
            reduction = *attr;
        }
    }
    std::transform(reduction.begin(), reduction.end(), reduction.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return reduction;
}

static int GetReductionTypeFromString(const std::string& reduction)
{
    if (reduction == "none" || reduction == "n") {
        return 0;
    }
    if (reduction == "sum" || reduction == "s") {
        return 1;
    }
    if (reduction == "mean" || reduction == "m") {
        return 2;
    }
    return -1;
}

static int GetReductionType(gert::TilingContext* context)
{
    // Internal mapping: 0:none, 1:sum, 2:mean.
    int reductionType = 2;
    if (context == nullptr) {
        return reductionType;
    }
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return reductionType;
    }

    // Eager/op_api path passes reduction as string attr (index 1). Prefer string only when present.
    std::string reductionStr = GetReductionAttr(context);
    if (!reductionStr.empty()) {
        reductionType = GetReductionTypeFromString(reductionStr);
        if (reductionType >= 0) {
            return reductionType;
        }
    }

    // Compatibility for int-based reduction attrs from aclnn/case flow (0:none, 1:mean, 2:sum).
    // Only check index 1 (reduction slot in op_def). Index 0 is sigma(float)
    // and may be permissively exposed as int in some runtimes.
    auto pickReductionFromIndex = [&](int idx, bool &ok) -> int {
        ok = false;
        auto iv = attrs->GetInt(idx);
        if (iv == nullptr) {
            return -1;
        }
        int v = *iv;
        if (v < 0 || v > 2) {
            return -1;
        }
        auto fv = attrs->GetFloat(idx);
        if (fv != nullptr) {
            float f = *fv;
            // If the same slot clearly looks like a non-integer float, treat it as beta/sigma, not reduction.
            if (std::fabs(f - static_cast<float>(v)) > 1e-6f) {
                return -1;
            }
        }
        ok = true;
        return v;
    };

    bool ok1 = false;
    int raw1 = pickReductionFromIndex(1, ok1);
    bool ok0 = false;
    int raw0 = pickReductionFromIndex(0, ok0);

    int rawReduction = -1;
    // Prefer op_def slot reduction(1), fall back to index 0 for legacy case order.
    if (ok1) {
        rawReduction = raw1;
    } else if (ok0) {
        rawReduction = raw0;
    }

    if (rawReduction >= 0) {
        if (rawReduction == 0) {
            return 0;
        }
        if (rawReduction == 1) {
            return 2;
        }
        return 1; // rawReduction == 2
    }
    return -1;
}

static float GetSigmaAttr(gert::TilingContext* context)
{
    float sigma = 1.0f;
    if (context == nullptr) {
        return sigma;
    }
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        // Prefer the float slot that is not an obvious integer reduction value.
        auto pickSigmaFromIndex = [&](int idx, bool &ok) -> float {
            ok = false;
            auto fv = attrs->GetFloat(idx);
            if (fv == nullptr) {
                return 1.0f;
            }
            float f = *fv;
            auto iv = attrs->GetInt(idx);
            if (iv != nullptr) {
                int v = *iv;
                if (v >= 0 && v <= 2 && std::fabs(f - static_cast<float>(v)) <= 1e-6f) {
                    return 1.0f;
                }
            }
            ok = true;
            return f;
        };

        bool ok0 = false;
        float s0 = pickSigmaFromIndex(0, ok0);
        bool ok1 = false;
        float s1 = pickSigmaFromIndex(1, ok1);

        // Op def order is sigma(0), reduction(1). Prefer index 0 in float-compat path.
        if (ok0) {
            sigma = s0;
        } else if (ok1) {
            sigma = s1;
        }
    }
    if (!std::isfinite(sigma) || sigma <= 0.0f) {
        sigma = 1.0f;
    }
    return sigma;
}

static ge::graphStatus GetShapeAttrsInfo(
    gert::TilingContext* context, uint64_t ubSize, uint64_t& inputNum, uint64_t& inputBytes, uint64_t& tileBlockNum,
    uint64_t& tileDataNum, uint64_t& inputLengthAlgin32, int reductionType)
{
    OP_CHECK_IF(context == nullptr || context->GetInputShape(0) == nullptr,
                OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    auto labelShape = context->GetInputShape(1);
    OP_CHECK_IF(labelShape == nullptr, OP_LOGE(context, "label shape is nullptr"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->GetInputShape(0)->GetStorageShape() != labelShape->GetStorageShape(),
                OP_LOGE(context, "predict and label shapes must match"), return ge::GRAPH_FAILED);

    auto predictDesc = context->GetInputDesc(0);
    auto labelDesc = context->GetInputDesc(1);
    OP_CHECK_IF(predictDesc == nullptr || labelDesc == nullptr,
                OP_LOGE(context, "input desc is nullptr"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(predictDesc->GetDataType() != labelDesc->GetDataType(),
                OP_LOGE(context, "predict and label dtypes must match"), return ge::GRAPH_FAILED);

    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(predictDesc->GetDataType(), typeLength);
    uint64_t inputLength = inputNum * typeLength;
    if (inputNum == 0) {
        return ge::GRAPH_FAILED;
    }
    inputBytes = inputLength / inputNum;
    uint64_t ubDataNumber = 0;
    if (predictDesc->GetDataType() == ge::DT_FLOAT) {
        ubDataNumber = (reductionType == 0) ? UB_DATA_NUM_FLOAT_NONE : UB_DATA_NUM_FLOAT_REDUCE;
    } else {
        ubDataNumber = (reductionType == 0) ? UB_DATA_NUM_OTHER_NONE : UB_DATA_NUM_OTHER_REDUCE;
    }
    tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber / BUFFER_NUM;
    if (inputBytes == 0) {
        return ge::GRAPH_FAILED;
    }
    tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes;
    if (tileBlockNum == 0 || tileDataNum == 0) {
        return ge::GRAPH_FAILED;
    }
    inputLengthAlgin32 = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CalculateCoreBlockNums(
    uint64_t inputLengthAlgin32, int64_t coreNum, uint64_t tileBlockNum, uint64_t inputBytes, uint64_t tileDataNum,
    uint64_t& smallCoreDataNum, uint64_t& bigCoreDataNum, uint64_t& smallTailDataNum, uint64_t& bigTailDataNum,
    uint64_t& finalSmallTileNum, uint64_t& finalBigTileNum, uint64_t& tailBlockNum)
{
    if (BLOCK_SIZE == 0 || coreNum == 0 || tileBlockNum == 0 || inputBytes == 0) {
        return ge::GRAPH_FAILED;
    }
    uint64_t everyCoreInputBlockNum = inputLengthAlgin32 / BLOCK_SIZE / coreNum;
    tailBlockNum = (inputLengthAlgin32 / BLOCK_SIZE) % coreNum;
    smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
    smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
    smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;

    everyCoreInputBlockNum += 1;
    bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    uint64_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
    finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
    bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SmoothL1LossV2TilingFunc(gert::TilingContext* context)
{
    SmoothL1LossV2TilingData* tiling = context->GetTilingData<SmoothL1LossV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(SmoothL1LossV2TilingData), 0, sizeof(SmoothL1LossV2TilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    uint64_t ubSize;
    int64_t coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int reductionType = GetReductionType(context);
    OP_CHECK_IF(reductionType < 0, OP_LOGE(context, "Invalid reduction attr"), return ge::GRAPH_FAILED);
    float sigma = GetSigmaAttr(context);

    uint64_t inputNum, inputBytes, tileBlockNum, tileDataNum, inputLengthAlgin32;
    ret = GetShapeAttrsInfo(
        context, ubSize, inputNum, inputBytes, tileBlockNum, tileDataNum, inputLengthAlgin32, reductionType);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    uint64_t tileSplitNum = (reductionType == 0) ? TILE_SPLIT_NUM_NONE : TILE_SPLIT_NUM_REDUCE;
    uint64_t calcCoreNum = inputNum / tileSplitNum;
    if (inputNum % tileSplitNum) {
        calcCoreNum += 1;
    }

    if (reductionType == 0) {
        // Non-reduction path is launch-latency sensitive for short shapes.
        if (inputNum <= 128) {
            calcCoreNum = 1;
        } else if (inputNum <= 1024) {
            calcCoreNum = 2;
        } else if (inputNum <= 8192) {
            calcCoreNum = 8;
        } else if (inputNum <= 32768) {
            calcCoreNum = 12;
        }

        // Keep fp32 short-shape parallelism lighter to avoid split overhead.
        if (inputBytes == sizeof(float) && inputNum <= 8192 && calcCoreNum > 4) {
            calcCoreNum = 4;
        }
    } else {
        // Reduction path: keep tiny shapes on one core, enable dynamic multicore for larger shapes.
        if (inputNum <= SINGLE_CORE_THRESHOLD) {
            calcCoreNum = 1;
        } else if (inputNum <= 131072) {
            calcCoreNum = std::min<uint64_t>(calcCoreNum, 16);
        } else if (inputNum <= 524288) {
            calcCoreNum = std::min<uint64_t>(calcCoreNum, 32);
        }
    }

    if (calcCoreNum == 0) {
        calcCoreNum = 1;
    }
    coreNum = (calcCoreNum < static_cast<uint64_t>(coreNum)) ? static_cast<int64_t>(calcCoreNum) : coreNum;
    coreNum = (coreNum <= 0) ? 1 : coreNum;

    // 统一通过 workspace + core0 汇总完成 sum/mean，避免全局原子带来的抖动。
    context->SetNeedAtomic(false);

    uint64_t smallCoreDataNum, bigCoreDataNum, smallTailDataNum, bigTailDataNum;
    uint64_t finalSmallTileNum, finalBigTileNum, tailBlockNum;
    ret = CalculateCoreBlockNums(
        inputLengthAlgin32, coreNum, tileBlockNum, inputBytes, tileDataNum, smallCoreDataNum, bigCoreDataNum,
        smallTailDataNum, bigTailDataNum, finalSmallTileNum, finalBigTileNum, tailBlockNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "CalculateCoreBlockNums error"), return ge::GRAPH_FAILED);

    tiling->smallCoreDataNum = static_cast<uint64_t>(smallCoreDataNum);
    tiling->bigCoreDataNum = static_cast<uint64_t>(bigCoreDataNum);
    tiling->tileDataNum = static_cast<uint64_t>(tileDataNum);
    tiling->smallTailDataNum = static_cast<uint64_t>(smallTailDataNum);
    tiling->bigTailDataNum = static_cast<uint64_t>(bigTailDataNum);
    tiling->finalSmallTileNum = static_cast<uint64_t>(finalSmallTileNum);
    tiling->finalBigTileNum = static_cast<uint64_t>(finalBigTileNum);
    tiling->tailBlockNum = static_cast<uint64_t>(tailBlockNum);
    tiling->totalDataNum = static_cast<uint64_t>(inputNum);
    tiling->sigma = sigma;
    tiling->reduction = reductionType;

    OP_CHECK_IF(
        GetWorkspaceSize(context, coreNum, reductionType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);
    uint64_t tilingKey = GET_TPL_TILING_KEY(0);
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(coreNum);
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(SmoothL1LossV2).Tiling(SmoothL1LossV2TilingFunc).TilingParse<SmoothL1LossV2CompileInfo>(TilingParseForSmoothL1LossV2);
} // namespace optiling
