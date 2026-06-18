/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_quant_v2_tiling.cpp
 * \brief Tiling entry for AddRmsNormQuantV2 — fully independent from V1 (AddRmsNormQuant).
 */
#include "add_rms_norm_quant_v2_tiling.h"
#include "norm/add_rms_norm_quant/op_host/add_rms_norm_quant_tiling_data.h"
#include "op_host/tiling_util.h"

namespace optiling {

constexpr size_t V2_DEST_MAX = 100;
constexpr size_t V2_MAX_LEN_SIMPLIFIED_KEY = 256;
constexpr uint32_t V2_BIAS_INDEX = 7;
constexpr uint32_t V2_MODEKEY_WEIGHT = 10000;
constexpr uint32_t V2_BIAS_WEIGHT = 1000;
constexpr uint32_t V2_OUT_SECOND_WEIGHT = 100;
constexpr uint32_t V2_OUT_THIRD_WEIGHT = 10;

static uint32_t CalcTilingKeyWithOptionalInput(gert::TilingContext* context)
{
    std::cout << "[V2 TILING] CalcTilingKeyWithOptionalInput for A2/A3 NotRegbase path" << std::endl;
    uint32_t modeKy = context->GetTilingKey();
    uint32_t biasKey = 0;
    uint32_t out2Key = 0;
    uint32_t out3Key = 0;
    uint32_t quantTypeKey = 0;
    int64_t mode = static_cast<int64_t>(-1);
    if (context->GetOptionalInputDesc(V2_BIAS_INDEX) != nullptr) {
        biasKey = 1U;
    }
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    if (attrs != nullptr) {
        mode = *attrs->GetInt(0);
    }
    if (mode == 0) {
        out2Key = 1U;
    } else if (mode == 1) {
        out3Key = 1U;
    }
    if (context->GetInputDesc(SCALES1_INDEX) != nullptr &&
        context->GetInputShape(SCALES1_INDEX)->GetStorageShape().GetDimNum() == 1 &&
        context->GetInputShape(SCALES1_INDEX)->GetStorageShape().GetShapeSize() == 1) {
        quantTypeKey = 1U;
    }
    modeKy = modeKy * V2_MODEKEY_WEIGHT + biasKey * V2_BIAS_WEIGHT + out2Key * V2_OUT_SECOND_WEIGHT +
             out3Key * V2_OUT_THIRD_WEIGHT + quantTypeKey;
    std::cout << "[V2 TILING] A2/A3 NotRegbase tilingKey=" << modeKy 
              << " (modeKy=" << context->GetTilingKey() << " biasKey=" << biasKey 
              << " out2Key=" << out2Key << " out3Key=" << out3Key 
              << " quantTypeKey=" << quantTypeKey << ")" << std::endl;
    OP_LOGD("Tiling4AddRmsNormQuantV2", "tiling_ky value is: %u", modeKy);
    context->SetTilingKey(modeKy);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4AddRmsNormQuantV2(gert::TilingContext* context)
{
    std::cout << "============================================================" << std::endl;
    std::cout << "[V2 TILING] Tiling4AddRmsNormQuantV2 CALLED!" << std::endl;
    std::cout << "[V2 TILING] Operator: AddRmsNormQuantV2" << std::endl;
    std::cout << "============================================================" << std::endl;
    
    if (Ops::NN::OpTiling::IsRegbaseSocVersion(context)) {
        std::cout << "[V2 TILING] Detected regbase SoC, calling V2 regbase tiling" << std::endl;
        return Tiling4AddRmsNormQuantV2Regbase(context);
    }
    std::cout << "[V2 TILING] Detected non-regbase SoC (A2/A3), calling NotRegbase tiling path" << std::endl;
    OP_CHECK_IF(
        Tiling4AddRmsNormQuantNotRegbase(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Tiling4AddRmsNormQuantNotRegbase failed."), return ge::GRAPH_FAILED);
    CalcTilingKeyWithOptionalInput(context);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4AddRmsNormQuantV2(gert::TilingParseContext* context)
{
    OP_CHECK_IF(nullptr == context, OP_LOGE("AddRmsNormQuantV2", "Context is null"), return ge::GRAPH_FAILED);
    OP_LOGD(context, "Enter TilingPrepare4AddRmsNormQuantV2.");
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(
        platformInfoPtr == nullptr, OP_LOGE("AddRmsNormQuantV2", "PlatformInfoPtr is null"), return ge::GRAPH_FAILED);

    auto compileInfoPtr = context->GetCompiledInfo<AddRmsNormQuantV2CompileInfo>();
    OP_CHECK_IF(
        compileInfoPtr == nullptr, OP_LOGE("AddRmsNormQuantV2", "CompileInfoPtr is null"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->curSocVersion = ascendcPlatform.GetSocVersion();
    compileInfoPtr->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->maxUbSize);
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus GenSimplifiedKey4AddRmsNormQuantV2(gert::TilingContext* context, ge::char_t* simplifiedKey)
{
    OP_CHECK_IF(nullptr == context, OP_LOGE("AddRmsNormQuantV2", "Context is null"), return ge::GRAPH_FAILED);
    OP_LOGW(context, "Enter AddRmsNormQuantV2 genSimplifiedKey.");
    
    std::cout << "============================================================" << std::endl;
    std::cout << "[V2 TILING] GenSimplifiedKey4AddRmsNormQuantV2 CALLED!" << std::endl;
    std::cout << "============================================================" << std::endl;

    OP_CHECK_IF(nullptr == simplifiedKey, OP_LOGE(context, "SimplifiedKey is null"), return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(X1_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(X2_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(GAMMA_INDEX));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(SCALES1_INDEX));

    int32_t x1Dtype = static_cast<int32_t>(context->GetInputDesc(X1_INDEX)->GetDataType());
    int32_t x2Dtype = static_cast<int32_t>(context->GetInputDesc(X2_INDEX)->GetDataType());
    int32_t gammaDtype = static_cast<int32_t>(context->GetInputDesc(GAMMA_INDEX)->GetDataType());
    int32_t scales1Dtype = static_cast<int32_t>(context->GetInputDesc(SCALES1_INDEX)->GetDataType());

    std::cout << "[V2 TILING] Input dtypes: x1=" << x1Dtype << ", x2=" << x2Dtype 
              << ", gamma=" << gammaDtype << ", scales1=" << scales1Dtype << std::endl;

    int32_t scales2Dtype = -1;
    int32_t zeroPoints1Dtype = -1;
    int32_t zeroPoints2Dtype = -1;
    int32_t biasDtype = -1;

    int32_t y1Dtype = static_cast<int32_t>(context->GetOutputDesc(Y1_INDEX)->GetDataType());
    std::cout << "[V2 TILING] Output dtype: y1=" << y1Dtype << std::endl;

    OP_CHECK_IF(
        context->GetOptionalInputDesc(SCALES2_INDEX) != nullptr,
        OP_LOGW(context, "Optional input scale2 exist"),
        scales2Dtype = static_cast<int32_t>(context->GetOptionalInputDesc(SCALES2_INDEX)->GetDataType()));
    OP_CHECK_IF(
        context->GetOptionalInputDesc(ZERO_POINTS1_INDEX) != nullptr,
        OP_LOGW(context, "Optional input zeroPoints1 exist"),
        zeroPoints1Dtype = static_cast<int32_t>(context->GetOptionalInputDesc(ZERO_POINTS1_INDEX)->GetDataType()));
    OP_CHECK_IF(
        context->GetOptionalInputDesc(ZERO_POINTS2_INDEX) != nullptr,
        OP_LOGW(context, "Optional input zeroPoints2 exist"),
        zeroPoints2Dtype = static_cast<int32_t>(context->GetOptionalInputDesc(ZERO_POINTS2_INDEX)->GetDataType()));
    OP_CHECK_IF(
        context->GetOptionalInputDesc(V2_BIAS_INDEX) != nullptr,
        OP_LOGW(context, "Optional input bias exist"),
        biasDtype = static_cast<int32_t>(context->GetOptionalInputDesc(V2_BIAS_INDEX)->GetDataType()));

    std::cout << "[V2 TILING] Optional dtypes: scales2=" << scales2Dtype 
              << ", zp1=" << zeroPoints1Dtype << ", zp2=" << zeroPoints2Dtype 
              << ", bias=" << biasDtype << std::endl;

    std::string simpleKeyTemp = "";
    strcat_s(simplifiedKey, V2_DEST_MAX, "diy,");
    simpleKeyTemp
        .append(std::to_string(x1Dtype))       // x1
        .append("/")
        .append(std::to_string(x2Dtype))       // x2
        .append("/")
        .append(std::to_string(gammaDtype))    // gamma
        .append("/")
        .append(std::to_string(scales1Dtype))  // scales1
        .append("/")
        .append(std::to_string(scales2Dtype))  // scales2
        .append("/")
        .append(std::to_string(zeroPoints1Dtype))  // zeroPoints1
        .append("/")
        .append(std::to_string(zeroPoints2Dtype))  // zeroPoints2
        .append("/")
        .append(std::to_string(biasDtype))     // bias (V2 specific, replaces beta)
        .append("/")
        .append(std::to_string(y1Dtype))       // y1Dtype
        .append("/");
    OP_LOGW(context, "SimpleKeyTemp: %s", simpleKeyTemp.c_str());
    std::cout << "[V2 TILING] Generated simplifiedKey: diy," << simpleKeyTemp << std::endl;
    errno_t err = strcat_s(simplifiedKey, V2_DEST_MAX, simpleKeyTemp.c_str());
    OP_CHECK_IF(
        (err != 0), OP_LOGE(context, "Error: strcat_s failed with error code %d.", err), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        strlen(simplifiedKey) > V2_MAX_LEN_SIMPLIFIED_KEY,
        OP_LOGE(context, "Len of simplifiedKey exceeds max length."),
        return ge::GRAPH_FAILED);
    OP_LOGW(context, "Finish AddRmsNormQuantV2 genSimplifiedKey.");
    std::cout << "[V2 TILING] GenSimplifiedKey completed successfully" << std::endl;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AddRmsNormQuantV2)
    .Tiling(Tiling4AddRmsNormQuantV2)
    .TilingParse<AddRmsNormQuantV2CompileInfo>(TilingPrepare4AddRmsNormQuantV2)
    .GenSimplifiedKey(GenSimplifiedKey4AddRmsNormQuantV2);

} // namespace optiling
