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

REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1000, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1010, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1020, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1030, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1040, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1050, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1060, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1070, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1100, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1110, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1120, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1130, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1140, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1150, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1160, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1170, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1001, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1011, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1021, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1031, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1041, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1051, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1061, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1071, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1101, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1111, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1121, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1131, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1141, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1151, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1161, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1171, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1002, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1012, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1022, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1032, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1042, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1052, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1062, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1072, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1102, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1112, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1122, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1132, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1142, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1152, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1162, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_1172, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2000, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2010, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2020, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2030, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2040, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2050, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2060, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2070, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2100, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2110, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2120, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2130, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2140, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2150, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2160, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2170, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2001, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2011, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2021, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2031, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2041, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2051, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2061, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2071, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2101, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2111, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2121, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2131, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2141, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2151, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2161, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2171, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2002, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2012, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2022, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2032, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2042, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2052, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2062, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2072, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2102, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2112, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2122, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2132, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2142, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2152, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2162, AddRmsNormQuantRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2_2172, AddRmsNormQuantRegbaseTilingData)

constexpr size_t V2_DEST_MAX = 100;
constexpr size_t V2_MAX_LEN_SIMPLIFIED_KEY = 256;
constexpr uint32_t V2_BIAS_INDEX = 7;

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
    OP_LOGE(context, "AddRmsNormQuantV2 does not support the current chip architecture.");
    return ge::GRAPH_FAILED;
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
