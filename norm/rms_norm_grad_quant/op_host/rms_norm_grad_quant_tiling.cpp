/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_grad_quant_tiling.cpp
 * \brief RmsNormGradQuant Tiling file
 */
#include "rms_norm_grad_quant_tiling.h"
#include "register/op_def_registry.h"
#include "op_host/tiling_util.h"
#include "tiling/tiling_api.h"

using namespace Ops::Base;

namespace optiling {
using namespace Ops::NN::OpTiling;

constexpr size_t MAX_LEN_SIMPLIFIED_KEY = 256;
static constexpr uint64_t DY_INDEX = 0;
static constexpr uint64_t X_INDEX = 1;
static constexpr uint64_t RSTD_INDEX = 2;
static constexpr uint64_t GAMMA_INDEX = 3;
static constexpr uint64_t SCALES1_INDEX = 4;
static constexpr uint64_t ZERO_POINTS1_INDEX = 5;
static constexpr uint64_t DX_INDEX = 0;
static constexpr uint64_t DGAMMA_INDEX = 1;
constexpr size_t DEST_MAX = 100;

struct RmsNormGradQuantCompileInfo {
    uint32_t totalCoreNum;
    uint64_t totalUbSize;
};

static ge::graphStatus Tiling4RmsNormGradQuant(gert::TilingContext* context)
{
    if (Ops::NN::OpTiling::IsRegbaseSocVersion(context)) {
        return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
    }
    OP_LOGE(context, "RmsNormGradQuant is not supported on the current chip!");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4RmsNormGradQuant(gert::TilingParseContext* context)
{
    OP_CHECK_IF(nullptr == context, OP_LOGE("RmsNormGradQuant", "Context is null"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Enter TilingPrepare4RmsNormGradQuant.");

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto compileInfoPtr = context->GetCompiledInfo<RmsNormGradQuantCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (compileInfoPtr->totalCoreNum <= 0),
        OP_LOGE(
            context, "Get core num failed, core num: %u", static_cast<uint32_t>(compileInfoPtr->totalCoreNum)),
        return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->totalUbSize);
    OP_CHECK_IF(
        (compileInfoPtr->totalUbSize <= 0),
        OP_LOGE(
            context, "Get block Size failed, block size: %u",
            static_cast<uint32_t>(compileInfoPtr->totalUbSize)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus GenSimplifiedKey4RmsNormGradQuant(gert::TilingContext* context, ge::char_t* simplifiedKey)
{
    OP_CHECK_IF(nullptr == context, OP_LOGE("RmsNormGradQuant", "Context is null"), return ge::GRAPH_FAILED);
    OP_LOGW(context, "Enter RmsNormGradQuant genSimplifiedKey.");

    OP_CHECK_IF(nullptr == simplifiedKey, OP_LOGE(context, "SimplifiedKey is null"), return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(DY_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(X_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(RSTD_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(GAMMA_INDEX));

    int32_t dyDtype = static_cast<int32_t>(context->GetInputDesc(DY_INDEX)->GetDataType());
    int32_t xDtype = static_cast<int32_t>(context->GetInputDesc(X_INDEX)->GetDataType());
    int32_t rstdDtype = static_cast<int32_t>(context->GetInputDesc(RSTD_INDEX)->GetDataType());
    int32_t gammaDtype = static_cast<int32_t>(context->GetInputDesc(GAMMA_INDEX)->GetDataType());

    int32_t scales1Dtype = -1;
    int32_t zeroPoints1Dtype = -1;

    int32_t dxDtype = static_cast<int32_t>(context->GetOutputDesc(DX_INDEX)->GetDataType());
    int32_t dgammaDtype = static_cast<int32_t>(context->GetOutputDesc(DGAMMA_INDEX)->GetDataType());

    OP_CHECK_IF(
        context->GetOptionalInputDesc(SCALES1_INDEX) != nullptr, OP_LOGW(context, "Optional input scale1 exist"),
        scales1Dtype = static_cast<int32_t>(context->GetOptionalInputDesc(SCALES1_INDEX)->GetDataType()));
    OP_CHECK_IF(
        context->GetOptionalInputDesc(ZERO_POINTS1_INDEX) != nullptr,
        OP_LOGW(context, "Optional input zeroPoints1 exist"),
        zeroPoints1Dtype = static_cast<int32_t>(context->GetOptionalInputDesc(ZERO_POINTS1_INDEX)->GetDataType()));

    std::string simpleKeyTemp = "";
    strcat_s(simplifiedKey, DEST_MAX, "diy,");
    simpleKeyTemp
        .append(std::to_string(dyDtype)) // dy
        .append("/")
        .append(std::to_string(xDtype)) // x
        .append("/")
        .append(std::to_string(rstdDtype)) // rstd
        .append("/")
        .append(std::to_string(gammaDtype)) // gamma
        .append("/")
        .append(std::to_string(scales1Dtype)) // scales1
        .append("/")
        .append(std::to_string(zeroPoints1Dtype)) // zeroPoints1
        .append("/")
        .append(std::to_string(dxDtype)) // dx
        .append("/")
        .append(std::to_string(dgammaDtype)) // dgamma
        .append("/");
    OP_LOGW(context, "SimpleKeyTemp: %s", simpleKeyTemp.c_str());
    errno_t err = strcat_s(simplifiedKey, DEST_MAX, simpleKeyTemp.c_str());
    OP_CHECK_IF(
        (err != 0), OP_LOGE(context, "Error: strcat_s failed with error code %d.", err), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        strlen(simplifiedKey) > MAX_LEN_SIMPLIFIED_KEY, OP_LOGE(context, "Len of simplifiedKey exceeds max length."),
        return ge::GRAPH_FAILED);
    OP_LOGW(context, "Finish RmsNormGradQuant genSimplifiedKey.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RmsNormGradQuant)
    .Tiling(Tiling4RmsNormGradQuant)
    .TilingParse<RmsNormGradQuantCompileInfo>(TilingPrepare4RmsNormGradQuant)
    .GenSimplifiedKey(GenSimplifiedKey4RmsNormGradQuant);
    
} // namespace optiling