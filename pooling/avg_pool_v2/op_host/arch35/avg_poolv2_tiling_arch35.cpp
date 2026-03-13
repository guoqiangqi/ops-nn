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
 * \file avg_pool_v2.cc
 * \brief tiling function of avg_pool_v2
 */
#include <map>
#include <string>
#include <nlohmann/json.hpp>
//#include "op_tiling.h"
//#include "op_tiling_util.h"
#include "graph/debug/ge_log.h"
#include "graph/utils/type_utils.h"
#include "external/graph/operator.h"
#include "cube_tiling_new.h"
#include "cube_tiling.h"
#include "op_log.h"
#include "error_util.h"
#include "error_log.h"
#include "graph/node.h"
#include "graph/op_desc.h"
//#include "graph/utils/op_desc_utils.h"
#include "register/op_impl_registry.h"
#include "auto_tiling_context.h"
#include "avg_pool_v2_tiling_common.h"
//#include "runtime/runtime2_util.h"

using namespace ge;
using namespace std;

const int32_t MAX_STRIDE = 63;

struct AvgPoolV2TilingParseInfo: optiling::CubeTilingCommonParseInfo {
    int64_t stridesH = 0;
    int64_t stridesW = 0;
};

struct AvgPoolV2ShapesInfo {
    int32_t batch = -1;
    int32_t hi = -1;
    int32_t wi = -1;
    int32_t ho = -1;
    int32_t wo = -1;
};

namespace gert {
// declaration of calling function
ge::graphStatus SelectCubeTilingCommon(TilingContext* context, const std::vector<int32_t>& varValue,
                                       const optiling::CubeTilingCommonParseInfo* opInfoPtr);
}

namespace optiling {
// proto input
const size_t X_IDX_AVGPOOLV2 = 0;
// proto output
const size_t OUT_IDX_AVGPOOLV2 = 0;
// NC1HWC0 index
const int32_t NC1HWC0_IDX_N = 0;
const int32_t NC1HWC0_IDX_H = 2;
const int32_t NC1HWC0_IDX_W = 3;
// NHWC index
const int32_t NHWC_IDX_N = 0;
const int32_t NHWC_IDX_H = 1;
const int32_t NHWC_IDX_W = 2;

// declaration of calling function
vector<int32_t> SetValValue(const vector<string>& varMap, int32_t nDim, int32_t hDim,int32_t wDim,
                            gert::TilingContext* context);

/*
 * @brief: tiling function of avg_pool
 * @param [in] op_type: op_type of the avg_pool
 * @param [in] op_paras: inputs/outputs/atts of the avg_pool
 * @param [in] op_compile_info: compile time generated info of the avg_pool
 * @param [out] run_info: result data
 * @return bool: success or not
 */
bool AvgPoolV2TilingCube(const std::string& opType, const ge::Operator& opParas, const nlohmann::json& opCompileInfo,
                         utils::OpRunInfo& runInfo) {
    ge::OpDescPtr op_desc = ge::OpDescUtils::GetOpDescFromOperator(opParas);
    ge::ConstGeTensorDescPtr input_desc = op_desc->GetInputDescPtr(0);
    if (input_desc == nullptr) {
        return false;
    }
    const GeShape &input_shape = input_desc->GetShape();
    ge::GeTensorDescPtr output_desc = op_desc->MutableOutputDesc(0);
    if (output_desc == nullptr) {
        return false;
    }
    GeShape &output_shape = output_desc->MutableShape();
    if (input_shape.GetDimNum() == 0 || output_shape.GetDimNum() == 0) {
        return false;
    }
    ge::Format input_format = static_cast<ge::Format>(ge::GetPrimaryFormat(input_desc->GetFormat()));
    std::string x_format = ge::TypeUtils::FormatToAscendString(input_format).GetString();
    if (x_format != "NC1HWC0" && x_format != "NHWC") {
        OP_LOGE(opType.c_str(), "only support NC1HWC0 or NHWC format.");
    }

    // default format NC1HWC0
    int32_t nDim = 0;
    int32_t hDim = 2;
    int32_t wDim = 3;
    if (x_format == "NHWC") {
        nDim = x_format.find("N");
        hDim = x_format.find("H");
        wDim = x_format.find("W");
    }
    GELOGD("optiling x_format is %s, nDim = %d, hDim = %d, wDim = %d", x_format.c_str(), nDim, hDim, wDim);

    if (opCompileInfo.empty()) {
        GELOGD("op compile info is empty");
        return false;
    }
    // accurate build has only one item
    // fuzzy build has multiple items
    GELOGD("original compile info is: %s", opCompileInfo.dump().c_str());

    std::vector<std::string> varMap = opCompileInfo.at("_vars").begin().value().get<std::vector<std::string>>();
    int64_t batch = input_shape.GetDim(nDim);
    int64_t hi = input_shape.GetDim(hDim);
    int64_t ho = output_shape.GetDim(hDim);
    int64_t wi = input_shape.GetDim(wDim);
    int64_t wo = output_shape.GetDim(wDim);
    std::vector<int64_t> var_value;
    for (auto var:varMap) {
        if (var == "batch_n") {
            var_value.insert(var_value.end(), batch);
        } else if (var == "fmap_h") {
            var_value.insert(var_value.end(), hi);
        } else if (var == "ho") {
            var_value.insert(var_value.end(), ho);
        } else if (var == "fmap_w") {
            var_value.insert(var_value.end(), wi);
        } else if (var == "wo") {
            var_value.insert(var_value.end(), wo);
        }
    }
    GELOGD("avgpoolv2 tiling_data is %d, %d, %d, %d, %d, %d", runInfo.GetTilingKey(), batch, hi, ho, wi, wo);
    return cube_tiling1(opType, opParas.GetInputDesc(0).GetShape().GetDims(), x_format,
                        var_value, opCompileInfo, runInfo);
}

ge::graphStatus AvgPoolV2TilingCube(gert::TilingContext* context, const string opType,
                                    const AvgPoolV2TilingParseInfo* opInfoPtr)
{
    // Check x shape
    const gert::CompileTimeTensorDesc* inputDesc = context->GetInputDesc(X_IDX_AVGPOOLV2);
    OP_LOGE_IF(inputDesc == nullptr, GRAPH_FAILED, opType, "Get input failed.");

    auto inputShape = context->GetInputShape(X_IDX_AVGPOOLV2);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto shapeIn = inputShape->GetStorageShape();
    // Check y shape
    const gert::CompileTimeTensorDesc* OutputDesc = context->GetOutputDesc(OUT_IDX_AVGPOOLV2);
    OP_LOGE_IF(OutputDesc == nullptr, GRAPH_FAILED, opType, "Get output failed.");

    auto outShape = context->GetOutputShape(OUT_IDX_AVGPOOLV2);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    auto shapeOut = outShape->GetStorageShape();
    if (shapeIn.GetDimNum() == 0 || shapeOut.GetDimNum() == 0) {
        return GRAPH_FAILED;
    }

    Format xFormat = static_cast<ge::Format>(GetPrimaryFormat(inputDesc->GetStorageFormat()));
    if (xFormat != Format::FORMAT_NC1HWC0 && xFormat != Format::FORMAT_NHWC) {
        OP_LOGE(opType.c_str(), "only support NC1HWC0 or NHWC format.");
        return GRAPH_FAILED;
    }

    // default format NC1HWC0
    int32_t nDim = NC1HWC0_IDX_N;
    int32_t hDim = NC1HWC0_IDX_H;
    int32_t wDim = NC1HWC0_IDX_W;
    if (xFormat == Format::FORMAT_NHWC) {
        nDim = NHWC_IDX_N;
        hDim = NHWC_IDX_H;
        wDim = NHWC_IDX_W;
    }
    GELOGD("optiling xFormat is %s, nDim = %d, hDim = %d, wDim = %d",
           TypeUtils::FormatToAscendString(xFormat).GetString(), nDim, hDim, wDim);

    AvgPoolV2ShapesInfo info;
    const vector<string> varMap = opInfoPtr->varMap;

    vector<int32_t> varValue = SetValValue(varMap, nDim, hDim, wDim, context);
    graphStatus res = SelectCubeTilingCommon(context, varValue, opInfoPtr);

    return res;
}

// register tiling interface of the avgpool
bool AvgPoolTilingV2(const std::string& opType, const ge::Operator& opParas, const nlohmann::json& opCompileInfo,
                     utils::OpRunInfo& runInfo)
{
    int32_t strides_h = opCompileInfo.at("strides_h");
    int32_t strides_w = opCompileInfo.at("strides_w");
    bool result = true;

    if (strides_h <= MAX_STRIDE && strides_w <= MAX_STRIDE) {
        result = AvgPoolV2TilingCube(opType, opParas, opCompileInfo, runInfo);
    } else {
        GELOGW("optiling is not support AvgPoolV2TilingVector");
    }
    return result;
}
}  // namespace optiling

namespace gert {
template <typename T>
void getCompileInfoList(const nlohmann::json& compileInfo, const std::string& name, std::vector<T>& list)
{
    if (compileInfo.count(name) != 0) {
        for (auto& item: compileInfo[name].items()) {
            list.push_back(item.value().get<T>());
        }
    }
    return;
}

bool getParseInfo(const string& opType, const nlohmann::json& opCompileInfo, AvgPoolV2TilingParseInfo& opInfo)
{
    // Get fmapC1
    optiling::GetCompileValue(opCompileInfo, "fmap_c1", opInfo.fmapC1, 0);
    // Get correctRangeFlag
    optiling::GetCompileValue(opCompileInfo, "correct_range_flag", opInfo.correctRangeFlag, false);
    // Get tilingType
    optiling::GetCompileValue(opCompileInfo, "tiling_type", opInfo.tilingType, "");
    // Get strides
    optiling::GetCompileValue(opCompileInfo, "strides_h", opInfo.stridesH, 1);
    optiling::GetCompileValue(opCompileInfo, "strides_w", opInfo.stridesW, 1);
    // Get VarMap
    if (opCompileInfo.count("_vars") == 0) {
        GELOGD("Op compile info json doesn't contain _vars info.");
        return false;
    }
    // get tilingKeyList
    for (auto& item: opCompileInfo["_vars"].items()) {
        OP_CHECK_IF(!optiling::GetCompileValue(opCompileInfo["_vars"], item.key(), opInfo.varMap),
            CUBE_INNER_ERR_REPORT(opType.c_str(), "AvgPoolV2TilingParseFunc, getParseInfo, get varMap error."),
                                  return false);
        opInfo.tilingKeyList.push_back(item.key());
    }
    // get customVarsList
    getCompileInfoList(opCompileInfo, "_custom_vars", opInfo.customVarsList);
    // get defaultRangeList
    getCompileInfoList(opCompileInfo, "default_range", opInfo.defaultRangeList);
    // get tilingRangeList
    getCompileInfoList(opCompileInfo, "tiling_range", opInfo.tilingRangeList);
    // get blockDimList
    if (opCompileInfo.count("block_dim") != 0) {
        for (auto& item: opCompileInfo["block_dim"].items()) {
            opInfo.blockDimList.push_back(item.value().get<int32_t>());
        }
    }
    // get repoSeedsList
    if (opCompileInfo.count("repo_seeds") != 0) {
        for (auto& item: opCompileInfo["repo_seeds"].items()) {
            if (item.value().is_number()) {
                break;
            }
            opInfo.repoSeedsList.push_back(item.value().get<std::vector<int32_t>>());
        }
    }
    // get repoRangeList
    getCompileInfoList(opCompileInfo, "repo_range", opInfo.repoRangeList);
    // get costRangeList
    getCompileInfoList(opCompileInfo, "cost_range", opInfo.costRangeList);
    return true;
}

/**
 * @brief Op tiling compile info parse function of AvgPoolV2 (runtime2.0).
 * @param [inout] context
 * @return succeeded or not
 */
ge::graphStatus TilingPrepareForAvgPoolV2(TilingParseContext* context)
{
    if (optiling::IsRegbaseSocVersion(context)) {
        return ge::GRAPH_SUCCESS;
    }
    // get op type
    const ComputeNodeInfo* computeNode = reinterpret_cast<const ComputeNodeInfo*>(reinterpret_cast<gert::KernelContext *>(context)->GetComputeNodeExtend());
    OP_LOGE_IF(computeNode == nullptr, ge::GRAPH_FAILED, "nil", "Compute node is null.");
    const char* opType = computeNode->GetNodeType();

    // get compile info json
    const char* compileStrPtr = reinterpret_cast<gert::KernelContext *>(context)->GetInputValue<char *>(0);
    OP_LOGE_IF(compileStrPtr == nullptr, ge::GRAPH_FAILED, opType, "Get compileStr from KernelContext failed.");
    unique_ptr<nlohmann::json> opCompileInfoJsonPtr(new nlohmann::json(nlohmann::json::parse(compileStrPtr)));
    OP_LOGE_IF(opCompileInfoJsonPtr == nullptr, ge::GRAPH_FAILED, opType, "Change compile info str to json failed.");

    // get compile info struct defined by AvgPoolV2
    AvgPoolV2TilingParseInfo* opInfoPtr = reinterpret_cast<gert::KernelContext *>(context)->GetOutputPointer<AvgPoolV2TilingParseInfo>(0);
    OP_LOGE_IF(opInfoPtr == nullptr, ge::GRAPH_FAILED, opType, "Get op tiling info struct failed.");

    if ((*opCompileInfoJsonPtr).empty()) {
        GELOGD("op compile info is empty.");
        return GRAPH_FAILED;
    }
    GELOGD("original compile info is: %s", compileStrPtr);

    // accurate build has only one item
    // fuzzy build has multiple items
    if (!getParseInfo(opType, *opCompileInfoJsonPtr, *opInfoPtr)) {
        GELOGD("%s Tiling, can not get parse info.", opType);
        return GRAPH_FAILED;
    }

    GELOGD("Parse %s CompileInfo successed.", opType);
    return GRAPH_SUCCESS;
}

/**
 * @brief Op tiling function of AvgPoolV2 (runtime2.0).
 * @param [inout] context
 * @return ucceeded or not
 */
ge::graphStatus TilingForAvgPoolV2(TilingContext* context)
{
    const string opType = context->GetNodeType();
    ge::graphStatus result = ge::GRAPH_FAILED;
    if (optiling::IsRegbaseSocVersion(context)) {
        result = optiling::Tiling4AvgPoolV2RegBase(context);  
        return result;   
    }
    const AvgPoolV2TilingParseInfo* opInfoPtr =
        reinterpret_cast<const AvgPoolV2TilingParseInfo*>(context->GetCompileInfo());
    OP_LOGE_IF(opInfoPtr == nullptr, GRAPH_FAILED, opType.c_str(), "The parsed op info is null.");
    if (opInfoPtr->stridesH <= MAX_STRIDE && opInfoPtr->stridesW <= MAX_STRIDE) {
        result = optiling::AvgPoolV2TilingCube(context, opType, opInfoPtr);
    } else {
        GELOGW("optiling is not support AvgPoolV2TilingVector.");
    }
    return result;
}

// register op tiling interface of AvgPoolV2 (runtime2.0)
IMPL_OP_OPTILING(AvgPoolV2).Tiling(TilingForAvgPoolV2).TilingParse<AvgPoolV2TilingParseInfo>(TilingPrepareForAvgPoolV2);
} // namespace gert