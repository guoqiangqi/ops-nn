/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file avg_pool.cc
 * \brief tiling function of avg_pool
 */
#include <map>
#include <nlohmann/json.hpp>
#include <string>

#include "cube_tiling_new.h"
#include "cube_tiling.h"
#include "error_log.h"
#include "error_util.h"
#include "graph/debug/ge_log.h"
#include "graph/node.h"
#include "graph/op_desc.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/type_utils.h"
#include "op_log.h"
#include "op_tiling.h"
#include "op_tiling_util.h"
#include "register/op_impl_registry.h"
#include "auto_tiling_context.h"
#include "avg_pool_tiling_common.h"
#include "runtime/runtime2_util.h"

struct AvgPoolTilingParseInfo : optiling::CubeTilingCommonParseInfo {
  int64_t stridesH = 0;
  int64_t stridesW = 0;
  int64_t kSizeH = 0;
  int64_t kSizeW = 0;
  int64_t filter = 0;
  int64_t ub_ele = 0;
  int64_t core_num = 0;
  int64_t ksize_h = 0;
  int64_t ksize_w = 0;
  int64_t strides_h = 0;
  int64_t strides_w = 0;
  int64_t padding = 0;
};

struct AvgPoolShapesInfo {
    int32_t batch = -1;
    int32_t hi = -1;
    int32_t wi = -1;
    int32_t ho = -1;
    int32_t wo = -1;
};

const int32_t MAX_STRIDE = 63;
const int32_t MAX_K_SIZE = 255;

namespace gert {
// NC1HWC0 Dim
const std::vector<int32_t> rangeNHWDim = {0, 1, 2, 3, 4, 5};
const std::vector<int32_t> shapeNHWDimNC1HWC0 = {0, 2, 3};
const size_t kOneRangeSize = 2;
const int32_t kHDimNC1HWC0Idx = 2;
const int32_t kWDimNC1HWC0Idx = 3;

/**
 * @brief Check if shape is in given range or not.
 * @param [in] context
 * @param [in] range
 * @return shape is in range or not
 */
static bool IsShapeInRangeCube(TilingContext* context, const std::vector<int64_t>& range)
{
    auto inputShape0 = context->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, inputShape0);
    const gert::Shape& xStorageShape = inputShape0->GetStorageShape();
    const std::vector<int32_t>& shapeDim = shapeNHWDimNC1HWC0;

    if (range.size() == rangeNHWDim.size()) {
        for (size_t i = 0; i < shapeDim.size(); ++i) {
            if (xStorageShape.GetDim(shapeDim[i]) < range[rangeNHWDim[i * kOneRangeSize]] ||
                xStorageShape.GetDim(shapeDim[i]) > range[rangeNHWDim[i * kOneRangeSize + 1]]) {
                return false;
            }
        }
    } else if (range.size() == kOneRangeSize) {
        if (xStorageShape.GetDim(shapeDim[0]) < range[0] || xStorageShape.GetDim(shapeDim[0]) > range[1]) {
            return false;
        }
    } else {
        return false;
    }

    return true;
}

/**
 * @brief Select tiling key using height, width.
 * @param [in] context
 * @param [in] opInfoPtr: parsed compile info pointer
 * @param [in] tilingIdIndex: index of the current tiling ID
 * @return index of the selected tiling ID
 */
static size_t GetTilingIndexNHW(TilingContext* context, const AvgPoolTilingParseInfo* opInfoPtr,
                                size_t tilingIdIndex)
{
    auto inputShape0 = context->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, inputShape0);
    const gert::Shape& xStorageShape = inputShape0->GetStorageShape();
    size_t seedHDim = 1;
    size_t seedWDim = 2;
    size_t hDim = kHDimNC1HWC0Idx;
    size_t wDim = kWDimNC1HWC0Idx;

    size_t rangeIndex = 0;
    int64_t minDist = std::numeric_limits<int64_t>::max();
    for (size_t i = 0; i < opInfoPtr->repoSeedsList.size(); i++) {
        const std::vector<int32_t>& seeds = opInfoPtr->repoSeedsList[i];
        auto& range = opInfoPtr->repoRangeList[i];
        if (IsShapeInRangeCube(context, range)) {
            int32_t dist = abs(xStorageShape.GetDim(hDim) - seeds[seedHDim]) +
                           abs(xStorageShape.GetDim(wDim) - seeds[seedWDim]);
            if (dist < minDist) {
                tilingIdIndex = rangeIndex;
                minDist = dist;
            }
        }
        rangeIndex++;
    }

    if (tilingIdIndex >= opInfoPtr->tilingKeyList.size()) {
        if (opInfoPtr->costRangeList.size() == 0) {
            CUBE_INNER_ERR_REPORT(context->GetNodeType(), "no cost_range in compile info struct.");
            return tilingIdIndex;
        }
        for (size_t i = 0; i < opInfoPtr->costRangeList.size(); i++) {
            auto& range = opInfoPtr->costRangeList[i];
            if (IsShapeInRangeCube(context, range)) {
                tilingIdIndex = rangeIndex;
                break;
            }
            rangeIndex++;
        }
    }

    return tilingIdIndex;
}

/**
 * @brief Select tiling key using batch.
 * @param [in] context
 * @param [in] opInfoPtr: parsed compile info pointer
 * @param [in] tilingIdIndex: index of the current tiling ID
 * @return index of the selected tiling ID
 */
static size_t GetTilingIndexBatch(TilingContext* context, const AvgPoolTilingParseInfo* opInfoPtr,
                                  size_t tilingIdIndex)
{
    auto inputShape0 = context->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, inputShape0);
    const gert::Shape& xStorageShape = inputShape0->GetStorageShape();
    if (xStorageShape.GetDimNum() == 0) {
        return tilingIdIndex;
    }
    if (opInfoPtr->tilingRangeList.size() == 0) {
        CUBE_INNER_ERR_REPORT(context->GetNodeType(), "no tiling_range in compile info struct.");
        return tilingIdIndex;
    }
    for (size_t i = 0; i < opInfoPtr->tilingRangeList.size(); i++) {
        if (IsShapeInRangeCube(context, opInfoPtr->tilingRangeList[i])) {
            tilingIdIndex = i;
        }
    }
    return tilingIdIndex;
}

/**
 * @brief Select tiling.
 * @param [inout] context
 * @param [in] varValue
 * @param [in] opInfoPtr: parsed compile info pointer
 * @return succeeded or not
 */
ge::graphStatus SelectAvgPoolTiling(TilingContext* context, const std::vector<int32_t>& varValue,
                                    const AvgPoolTilingParseInfo* opInfoPtr)
{
    const char* opType = context->GetNodeType();

    OP_LOGE_IF(opInfoPtr->varMap.size() == 0, ge::GRAPH_FAILED, opType, "Invalid vars.");
    size_t varsSize = opInfoPtr->varMap.size();

    size_t tilingIdIndex = opInfoPtr->tilingKeyList.size();
    if (opInfoPtr->tilingType.compare("default_tiling") == 0) {
        OP_LOGE_IF(opInfoPtr->defaultRangeList.size() == 0, ge::GRAPH_FAILED, opType, "Invalid default range.");
        if (IsShapeInRangeCube(context, opInfoPtr->defaultRangeList.at(0))) {
            tilingIdIndex = 0;
        }
    } else if (varsSize != 1) {
        tilingIdIndex = GetTilingIndexNHW(context, opInfoPtr, tilingIdIndex);
    } else {
        tilingIdIndex = GetTilingIndexBatch(context, opInfoPtr, tilingIdIndex);
    }
    // Check selected tiling index
    if (tilingIdIndex >= opInfoPtr->tilingKeyList.size()) { // invalid tilingIdIndex
        if (opInfoPtr->correctRangeFlag) {
            CUBE_INNER_ERR_REPORT(opType, "The original range does not meet requirements,"
                "new range is generated during op compile, but the shape is not covered by new range.");
        }
        CUBE_INNER_ERR_REPORT(opType, "This shape is not covered by any tiling,"
            "please modify range and recompile.");
        return ge::GRAPH_FAILED;
    }
    if (opInfoPtr->blockDimList.size() == 0 || opInfoPtr->blockDimList.size() <= tilingIdIndex) {
        CUBE_INNER_ERR_REPORT(opType, "invalid block_dim in compile info struct.");
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(opType, "get tiling_id: %s", opInfoPtr->tilingKeyList[tilingIdIndex].c_str());
    context->SetBlockDim(opInfoPtr->blockDimList[tilingIdIndex]);
    int tilingKey = 0;
    try {
        tilingKey = std::stoi(opInfoPtr->tilingKeyList[tilingIdIndex]);
    } catch (...) {
        CUBE_INNER_ERR_REPORT(opType, "tilingKey str cannot be converted to int, tilingKey str:%s",
                              opInfoPtr->tilingKeyList[tilingIdIndex].c_str());
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);
    TilingData* tilingData = context->GetRawTilingData();
    OP_LOGE_IF(tilingData == nullptr, ge::GRAPH_FAILED, context->GetNodeType(), "GetRawTilingData failed.");
    for (int32_t var : varValue) {
        tilingData->Append<int32_t>(var);
    }
    tilingData->SetDataSize(sizeof(int32_t) * varValue.size());

    GELOGD("[%s] tiling_data: tilingKey=%s", context->GetNodeName(), opInfoPtr->tilingKeyList[tilingIdIndex].c_str());

    return ge::GRAPH_SUCCESS;
}
}

namespace optiling {
/*
 * @brief: tiling function of avg_pool
 * @param [in] op_type: op_type of the avg_pool
 * @param [in] op_paras: inputs/outputs/atts of the avg_pool
 * @param [in] op_compile_info: compile time generated info of the avg_pool
 * @param [out] run_info: result data
 * @return bool: success or not
 */
using namespace ge;
using namespace std;

struct TilingParamAvgPool {
  int32_t tiling_mode = 0;
  int32_t act_core_num = 0;
  int32_t one_core_ele = 0;
  int32_t last_core_ele = 0;
  int32_t input_h = 0;
  int32_t input_w = 0;
  int32_t output_h = 0;
  int32_t output_w = 0;
  int32_t pad_h = 0;
  int32_t pad_w = 0;
  int32_t pad_t = 0;
  int32_t pad_b = 0;
  int32_t pad_l = 0;
  int32_t pad_r = 0;
  int32_t c_factor = 1;
  int32_t h_factor = 1;
  int32_t w_factor = 1;
  int32_t one_core_loop_num = 0;
  int32_t one_core_loop_left = 0;
  int32_t last_core_loop_num = 0;
  int32_t last_core_loop_left = 0;
};

// proto input
const size_t X_IDX_AVGPOOL = 0;
// proto output
const size_t OUT_IDX_AVGPOOL = 0;
// NC1HWC0 index
const int32_t NC1HWC0_IDX_N = 0;
const int32_t NC1HWC0_IDX_H = 2;
const int32_t NC1HWC0_IDX_W = 3;

void PrintTilingParam(const TilingParamAvgPool &param)
{
    OP_LOGD("AvgPoolTiling", "tiling_mode=%d.", param.tiling_mode);
    OP_LOGD("AvgPoolTiling", "act_core_num=%d.", param.act_core_num);
    OP_LOGD("AvgPoolTiling", "one_core_ele=%d.", param.one_core_ele);
    OP_LOGD("AvgPoolTiling", "last_core_ele=%d.", param.last_core_ele);
    OP_LOGD("AvgPoolTiling", "input_h=%d.", param.input_h);
    OP_LOGD("AvgPoolTiling", "input_w=%d.", param.input_w);
    OP_LOGD("AvgPoolTiling", "output_h=%d.", param.output_h);
    OP_LOGD("AvgPoolTiling", "output_w=%d.", param.output_w);
    OP_LOGD("AvgPoolTiling", "pad_h=%d.", param.pad_h);
    OP_LOGD("AvgPoolTiling", "pad_w=%d.", param.pad_w);
    OP_LOGD("AvgPoolTiling", "pad_t=%d.", param.pad_t);
    OP_LOGD("AvgPoolTiling", "pad_b=%d.", param.pad_b);
    OP_LOGD("AvgPoolTiling", "pad_l=%d.", param.pad_l);
    OP_LOGD("AvgPoolTiling", "pad_r=%d.", param.pad_r);
    OP_LOGD("AvgPoolTiling", "c_factor=%d.", param.c_factor);
    OP_LOGD("AvgPoolTiling", "h_factor=%d.", param.h_factor);
    OP_LOGD("AvgPoolTiling", "w_factor=%d.", param.w_factor);
    OP_LOGD("AvgPoolTiling", "one_core_loop_num=%d.", param.one_core_loop_num);
    OP_LOGD("AvgPoolTiling", "one_core_loop_left=%d.", param.one_core_loop_left);
    OP_LOGD("AvgPoolTiling", "last_core_loop_num=%d.", param.last_core_loop_num);
    OP_LOGD("AvgPoolTiling", "last_core_loop_left=%d.", param.last_core_loop_left);
}
void SetTilingParam(const TilingParamAvgPool &param, utils::OpRunInfo &runInfo)
{
    runInfo.AddTilingData(param.tiling_mode);
    runInfo.AddTilingData(param.act_core_num);
    runInfo.AddTilingData(param.one_core_ele);
    runInfo.AddTilingData(param.last_core_ele);
    runInfo.AddTilingData(param.input_h);
    runInfo.AddTilingData(param.input_w);
    runInfo.AddTilingData(param.output_h);
    runInfo.AddTilingData(param.output_w);
    runInfo.AddTilingData(param.pad_h);
    runInfo.AddTilingData(param.pad_w);
    runInfo.AddTilingData(param.pad_t);
    runInfo.AddTilingData(param.pad_b);
    runInfo.AddTilingData(param.pad_l);
    runInfo.AddTilingData(param.pad_r);
    runInfo.AddTilingData(param.c_factor);
    runInfo.AddTilingData(param.h_factor);
    runInfo.AddTilingData(param.w_factor);
    runInfo.AddTilingData(param.one_core_loop_num);
    runInfo.AddTilingData(param.one_core_loop_left);
    runInfo.AddTilingData(param.last_core_loop_num);
    runInfo.AddTilingData(param.last_core_loop_left);
}

static void CalCoreNum(TilingParamAvgPool &param, int32_t total_ele, int32_t core_num)
{
    param.one_core_ele = (total_ele + core_num - 1) / core_num;
    param.act_core_num = total_ele / param.one_core_ele;
    if (total_ele % param.one_core_ele != 0) {
        param.act_core_num++;
    }
    param.last_core_ele = total_ele - (param.act_core_num - 1) * param.one_core_ele;
}

static void CalTilingParam(TilingParamAvgPool &param, const GeShape &input_shape, int32_t ub_ele, int32_t core_num,
                           int32_t ksize_h, int32_t ksize_w, int32_t strides_h, int32_t strides_w, int32_t padding)
{
    if (padding == 0) {
        param.output_h = (param.input_h + strides_h - 1) / strides_h;
        param.output_w = (param.input_w + strides_w - 1) / strides_w;
        param.pad_h = (param.output_h - 1) * strides_h + ksize_h;
        param.pad_w = (param.output_w - 1) * strides_w + ksize_w;
        // divide pad_h by 2 to get top_pad, then calculate bottom_pad base on top_pad
        param.pad_t = (param.pad_h - param.input_h) / 2 > 0 ? (param.pad_h - param.input_h) / 2 : 0;
        param.pad_b = (param.pad_h - param.input_h - param.pad_t) > 0 ? (param.pad_h - param.input_h - param.pad_t) : 0;
        // divide pad_w by 2 to get left_pad, then calculate right_pad base on left_pad
        param.pad_l = (param.pad_w - param.input_w) / 2 > 0 ? (param.pad_w - param.input_w) / 2 : 0;
        param.pad_r = (param.pad_w - param.input_w - param.pad_l) > 0 ? (param.pad_w - param.input_w - param.pad_l) : 0;
    } else {
        param.output_h = (param.input_h - (ksize_h - 1) + strides_h - 1) / strides_h;
        param.output_w = (param.input_w - (ksize_w - 1) + strides_w - 1) / strides_w;
        param.pad_h = (param.output_h - 1) * strides_h + ksize_h;
        param.pad_w = (param.output_w - 1) * strides_w + ksize_w;
        param.pad_t = 0;
        param.pad_b = 0;
        param.pad_l = 0;
        param.pad_r = 0;
    }

    // format is NC1HWC0
    int64_t input_shape_n = input_shape.GetDim(0);  // N at place 0
    int64_t input_shape_c1 = input_shape.GetDim(1); // C1 at place 1
    int64_t input_shape_c0 = input_shape.GetDim(4); // C0 at place 4

    int32_t one_fourth_ub_ele = ub_ele / 4;
    int32_t total_ele = input_shape_n * input_shape_c1;
    CalCoreNum(param, total_ele, core_num);
    if (param.pad_h * param.pad_w * input_shape_c0 <= one_fourth_ub_ele) {
        param.tiling_mode = 1; // mode 1 - compute_argxxx_last_axis_fp16_copy_one_time
        param.c_factor = one_fourth_ub_ele / (param.pad_h * param.pad_w * input_shape_c0);
        param.one_core_loop_num = param.one_core_ele / param.c_factor;
        param.one_core_loop_left = param.one_core_ele % param.c_factor;
        param.last_core_loop_num = param.last_core_ele / param.c_factor;
        param.last_core_loop_left = param.last_core_ele % param.c_factor;
    } else if (ksize_h * param.pad_w * input_shape_c0 <= one_fourth_ub_ele) {
        param.tiling_mode = 2; // mode 2 - compute_argxxx_last_axis_fp16_more_vector
        param.h_factor = (one_fourth_ub_ele / (param.pad_w * input_shape_c0) - ksize_h) / strides_h + 1;
        param.one_core_loop_num = param.output_h / param.h_factor;
        param.one_core_loop_left = param.output_h % param.h_factor;
        param.last_core_loop_num = param.one_core_loop_num;
        param.last_core_loop_left = param.one_core_loop_left;
    } else {
        param.tiling_mode = 3; // mode 3 - compute_argxxx_last_axis_fp16
        param.w_factor = (one_fourth_ub_ele / input_shape_c0 / ksize_h - ksize_w) / strides_w + 1;
        param.one_core_loop_num = param.output_w / param.w_factor;
        param.one_core_loop_left = param.output_w % param.w_factor;
        param.last_core_loop_num = param.one_core_loop_num;
        param.last_core_loop_left = param.one_core_loop_left;
    }
}

template <typename T> static bool GetCompileInfoInVars(const nlohmann::json &opInfo, const string &name, T &value)
{
    const nlohmann::json &allVars = opInfo["vars"];
    if (allVars.empty()) {
        return false;
    }
    if (allVars.count(name) == 0) {
        return false;
    }
    value = allVars[name].get<T>();
    return true;
}

bool AvgPoolTilingVector(const std::string &op_type, const ge::Operator &op_paras, const nlohmann::json &opInfo,
                         utils::OpRunInfo &run_info)
{
    OP_LOGI(op_type.c_str(), "AvgPoolTilingVector running.");
    ge::OpDescPtr opDesc = ge::OpDescUtils::GetOpDescFromOperator(op_paras);
    ge::ConstGeTensorDescPtr inputDesc = opDesc->GetInputDescPtr(0);
    if (inputDesc == nullptr) {
        return false;
    }
    const GeShape &input_shape = inputDesc->GetShape();
    ge::Format inputFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(inputDesc->GetFormat()));
    OP_TILING_CHECK(inputFormat != ge::FORMAT_NC1HWC0,
                    VECTOR_INNER_ERR_REPORT_TILIING(op_type,
                                                    "Get input format failed, only support NC1HWC0, but got %s",
                                                    ge::TypeUtils::FormatToAscendString(inputFormat).GetString()),
                    return false);

    ge::GeTensorDescPtr outputDesc = opDesc->MutableOutputDesc(0);
    if (outputDesc == nullptr) {
        return false;
    }

    OP_TILING_CHECK(input_shape.GetDimNum() != 5,
                    VECTOR_INNER_ERR_REPORT_TILIING(
                        op_type, "Get input shape failed, the length of input shape must be 5, but got %lu",
                        op_paras.GetInputDesc(0).GetShape().GetDimNum()),
                    return false);

    int32_t ub_ele = 0;
    int32_t core_num = 1;
    int32_t ksize_h = 1;
    int32_t ksize_w = 1;
    int32_t strides_h = 1;
    int32_t strides_w = 1;
    int32_t padding = 0;
    OP_TILING_CHECK(!GetCompileInfoInVars<int32_t>(opInfo, "ub_ele", ub_ele),
                    VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars ub_ele failed"), return false);
    OP_TILING_CHECK(!GetCompileInfoInVars<int32_t>(opInfo, "core_num", core_num),
                    VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars core_num failed"), return false);
    OP_TILING_CHECK(!GetCompileInfoInVars<int32_t>(opInfo, "ksize_h", ksize_h),
                    VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars ksize_h failed"), return false);
    OP_TILING_CHECK(!GetCompileInfoInVars<int32_t>(opInfo, "ksize_w", ksize_w),
                    VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars ksize_w failed"), return false);
    OP_TILING_CHECK(!GetCompileInfoInVars<int32_t>(opInfo, "strides_h", strides_h),
                    VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars strides_h failed"), return false);
    OP_TILING_CHECK(!GetCompileInfoInVars<int32_t>(opInfo, "strides_w", strides_w),
                    VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars strides_w failed"), return false);
    OP_TILING_CHECK(!GetCompileInfoInVars<int32_t>(opInfo, "padding", padding),
                    VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars padding failed"), return false);

    TilingParamAvgPool param;
    param.input_h = input_shape.GetDim(2); // 2 : index of H
    param.input_w = input_shape.GetDim(3); // 3 : index of W
    OP_TILING_CHECK(
        (padding == 1) && ((ksize_h > param.input_h) || (ksize_w > param.input_w)),
        VECTOR_INNER_ERR_REPORT_TILIING(
            op_type, "Input height or width must greater than or equal to ksize when padding mode is valid."),
        return false);
    int32_t one_fourth_ub_ele = ub_ele / 4;
    OP_TILING_CHECK((one_fourth_ub_ele / input_shape.GetDim(4) / ksize_h < ksize_w),
                    VECTOR_INNER_ERR_REPORT_TILIING(
                        op_type, "Get tiling failed, minimum processing unit must be ksize_h * ksize_w."),
                    return false);

    OP_TILING_CHECK((core_num <= 0), VECTOR_INNER_ERR_REPORT_TILIING(op_type, "core_num must be more than 0."),
                    return false);
    OP_TILING_CHECK((strides_h <= 0), VECTOR_INNER_ERR_REPORT_TILIING(op_type, "strides_h must be more than 0."),
                    return false);
    OP_TILING_CHECK((strides_w <= 0), VECTOR_INNER_ERR_REPORT_TILIING(op_type, "strides_w must be more than 0."),
                    return false);

    CalTilingParam(param, input_shape, ub_ele, core_num, ksize_h, ksize_w, strides_h, strides_w, padding);
    SetTilingParam(param, run_info);
    PrintTilingParam(param);
    run_info.SetBlockDim(param.act_core_num);
    vector<int64_t> workspace;
    for (auto i : workspace) {
        run_info.AddWorkspace(i);
    }

    OP_LOGI(op_type.c_str(), "AvgPoolTiling run success.");
    return true;
}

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

bool getParseInfo(const string& opType, const nlohmann::json& opCompileInfo, AvgPoolTilingParseInfo& opInfo)
{
    // Get fmapC1
    optiling::GetCompileValue(opCompileInfo, "fmap_c1", opInfo.fmapC1, 0);
    // Get correctRangeFlag
    optiling::GetCompileValue(opCompileInfo, "correct_range_flag", opInfo.correctRangeFlag, false);
    // Get tilingType
    optiling::GetCompileValue(opCompileInfo, "tiling_type", opInfo.tilingType, "");
    // Get strides, ksize, filter
    optiling::GetCompileValue(opCompileInfo, "strides_h", opInfo.stridesH, 1);
    optiling::GetCompileValue(opCompileInfo, "strides_w", opInfo.stridesW, 1);
    optiling::GetCompileValue(opCompileInfo, "k_size_h", opInfo.kSizeH, 1);
    optiling::GetCompileValue(opCompileInfo, "k_size_w", opInfo.kSizeW, 1);
    optiling::GetCompileValue(opCompileInfo, "filter", opInfo.filter, 1);
    // Get VarMap
    if (opCompileInfo.count("_vars") == 0) {
        GELOGD("Op compile info json doesn't contain _vars info.");
        return false;
    }
    // get tilingKeyList
    for (auto& item: opCompileInfo["_vars"].items()) {
        OP_TILING_CHECK(!optiling::GetCompileValue(opCompileInfo["_vars"], item.key(), opInfo.varMap),
            CUBE_INNER_ERR_REPORT(opType.c_str(), "AvgPoolTilingParseFunc, getParseInfo, get varMap error."),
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

bool AvgPoolTilingCube(const std::string &opType, const ge::Operator &opParas, const nlohmann::json &opCompileInfo,
                       utils::OpRunInfo &runInfo)
{
    ge::OpDescPtr opDesc = ge::OpDescUtils::GetOpDescFromOperator(opParas);
    ge::ConstGeTensorDescPtr inputDesc = opDesc->GetInputDescPtr(0);
    if (inputDesc == nullptr) {
        return false;
    }
    const GeShape &input_shape = inputDesc->GetShape();
    ge::GeTensorDescPtr outputDesc = opDesc->MutableOutputDesc(0);
    if (outputDesc == nullptr) {
        return false;
    }
    GeShape &output_shape = outputDesc->MutableShape();

    int32_t nDim = 0;
    int32_t hDim = 2;
    int32_t wDim = 3;
    if (input_shape.GetDimNum() == 0 || output_shape.GetDimNum() == 0) {
        return false;
    }
    std::vector<std::string> varMap;
    varMap = opCompileInfo.at("_vars").begin().value().get<std::vector<std::string>>();

    std::vector<int64_t> varValue;
    if (std::find(varMap.begin(), varMap.end(), "batch_n") != varMap.end()) {
        varValue.insert(varValue.cend(), input_shape.GetDim(nDim));
    }
    if (std::find(varMap.begin(), varMap.end(), "fmap_h") != varMap.end()) {
        varValue.insert(varValue.cend(), input_shape.GetDim(hDim));
        varValue.insert(varValue.cend(), output_shape.GetDim(hDim));
    }
    if (std::find(varMap.begin(), varMap.end(), "fmap_w") != varMap.end()) {
        varValue.insert(varValue.cend(), input_shape.GetDim(wDim));
        varValue.insert(varValue.cend(), output_shape.GetDim(wDim));
    }

    return cube_tiling(opType, input_shape.GetDims(), varValue, opCompileInfo, runInfo);
}

ge::graphStatus AvgPoolTilingCube(gert::TilingContext* context, const string opType,
                                  const AvgPoolTilingParseInfo* opInfoPtr)
{
    // Check x shape
    const gert::CompileTimeTensorDesc* inputDesc = context->GetInputDesc(X_IDX_AVGPOOL);
    OP_LOGE_IF(inputDesc == nullptr, false, opType, "Get input failed.");
    auto inputShape = context->GetInputShape(X_IDX_AVGPOOL);
    OPS_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& shapeIn = inputShape->GetStorageShape();
    // Check y shape
    const gert::CompileTimeTensorDesc* OutputDesc = context->GetOutputDesc(OUT_IDX_AVGPOOL);
    OP_LOGE_IF(OutputDesc == nullptr, false, opType, "Get output failed.");
    auto outputShape = context->GetOutputShape(OUT_IDX_AVGPOOL);
    OPS_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    const gert::Shape& shapeOut = outputShape->GetStorageShape();
    OP_LOGE_IF(context->GetComputeNodeInfo()->GetInputsNum() == 0 ||
        context->GetComputeNodeInfo()->GetOutputsNum() == 0 || shapeIn.GetDimNum() == 0 ||
        shapeOut.GetDimNum() == 0, false, opType, "inputsize or outputsize is zero.");

    // default format NC1HWC0
    int32_t nDim = NC1HWC0_IDX_N;
    int32_t hDim = NC1HWC0_IDX_H;
    int32_t wDim = NC1HWC0_IDX_W;

    AvgPoolShapesInfo info;
    info.batch = shapeIn.GetDim(nDim);
    info.hi = shapeIn.GetDim(hDim);
    info.ho = shapeOut.GetDim(hDim);
    info.wi = shapeIn.GetDim(wDim);
    info.wo = shapeOut.GetDim(wDim);
    std::vector<int32_t> varValue;
    const std::vector<std::string> varMap = opInfoPtr->varMap;
    for (auto var: varMap) {
        if (var == "batch_n") {
            varValue.insert(varValue.cend(), info.batch);
        } else if (var == "fmap_h") {
            varValue.insert(varValue.cend(), info.hi);
            varValue.insert(varValue.cend(), info.ho);
        } else if (var == "fmap_w") {
            varValue.insert(varValue.cend(), info.wi);
            varValue.insert(varValue.cend(), info.wo);
        }
    }

    GELOGD("[%s] tiling data is %d, %d, %d, %d, %d",
        context->GetNodeName(), info.batch, info.hi, info.ho, info.wi, info.wo);
    ge::graphStatus res = SelectAvgPoolTiling(context, varValue, opInfoPtr);
    GELOGD("[%s] tiling data after been selected is %d, %d, %d, %d, %d",
        context->GetNodeName(), info.batch, info.hi, info.ho, info.wi, info.wo);

    return res;
}

bool getParseInfoVector(const std::string& op_type, const nlohmann::json& parsed_object_cinfo,
                        AvgPoolTilingParseInfo& compile_info) {
  OP_TILING_CHECK(parsed_object_cinfo.count("vars") == 0,
                  GELOGD("AvgPool vector compile info json doesn't contain vars info."), return false);

  OP_TILING_CHECK(!optiling::GetCompileValue(parsed_object_cinfo, "strides_h", compile_info.stridesH),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfo strides_h failed"), return false);
  OP_TILING_CHECK(!optiling::GetCompileValue(parsed_object_cinfo, "strides_w", compile_info.stridesW),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfo strides_w failed"), return false);
  OP_TILING_CHECK(!optiling::GetCompileValue(parsed_object_cinfo, "k_size_h", compile_info.kSizeH),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfo k_size_h failed"), return false);
  OP_TILING_CHECK(!optiling::GetCompileValue(parsed_object_cinfo, "k_size_w", compile_info.kSizeW),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfo k_size_w failed"), return false);
  OP_TILING_CHECK(!optiling::GetCompileValue(parsed_object_cinfo, "filter", compile_info.filter),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfo filter failed"), return false);

  OP_TILING_CHECK(!optiling::GetCompileValue(parsed_object_cinfo["vars"], "ub_ele", compile_info.ub_ele, 0),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars ub_ele failed"), return false);
  OP_TILING_CHECK(!optiling::GetCompileValue(parsed_object_cinfo["vars"], "core_num", compile_info.core_num, 1),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars core_num failed"), return false);
  OP_TILING_CHECK(!optiling::GetCompileValue(parsed_object_cinfo["vars"], "ksize_h", compile_info.ksize_h, 1),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars ksize_h failed"), return false);
  OP_TILING_CHECK(!optiling::GetCompileValue(parsed_object_cinfo["vars"], "ksize_w", compile_info.ksize_w, 1),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars ksize_w failed"), return false);
  OP_TILING_CHECK(!optiling::GetCompileValue(parsed_object_cinfo["vars"], "strides_h", compile_info.strides_h, 1),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars strides_h failed"), return false);
  OP_TILING_CHECK(!optiling::GetCompileValue(parsed_object_cinfo["vars"], "strides_w", compile_info.strides_w, 1),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars strides_w failed"), return false);
  OP_TILING_CHECK(!optiling::GetCompileValue(parsed_object_cinfo["vars"], "padding", compile_info.padding, 0),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "GetCompileInfoInVars padding failed"), return false);

  OP_TILING_CHECK((compile_info.core_num <= 0),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "core_num must be more than 0."), return false);
  OP_TILING_CHECK((compile_info.strides_h <= 0),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "strides_h must be more than 0."), return false);
  OP_TILING_CHECK((compile_info.strides_w <= 0),
                  VECTOR_INNER_ERR_REPORT_TILIING(op_type, "strides_w must be more than 0."), return false);

  return true;
}

static void CalCoreNumRt2(TilingParamAvgPool* param, int32_t total_ele, int32_t core_num) {
  param->one_core_ele = (total_ele + core_num - 1) / core_num;
  param->act_core_num = total_ele / param->one_core_ele;
  if (total_ele % param->one_core_ele != 0) {
    param->act_core_num++;
  }
  param->last_core_ele = total_ele - (param->act_core_num - 1) * param->one_core_ele;
}

static void CalTilingParamRt2(TilingParamAvgPool* param, const gert::Shape input_shape,
                              const AvgPoolTilingParseInfo* compile_info) {
  if (compile_info->padding == 0) {
    param->output_h = (param->input_h + compile_info->strides_h - 1) / compile_info->strides_h;
    param->output_w = (param->input_w + compile_info->strides_w - 1) / compile_info->strides_w;
    param->pad_h = (param->output_h - 1) * compile_info->strides_h + compile_info->ksize_h;
    param->pad_w = (param->output_w - 1) * compile_info->strides_w + compile_info->ksize_w;
    // divide pad_h by 2 to get top_pad, then calculate bottom_pad base on top_pad
    param->pad_t = (param->pad_h - param->input_h) / 2 > 0 ? (param->pad_h - param->input_h) / 2 : 0;
    param->pad_b =
        (param->pad_h - param->input_h - param->pad_t) > 0 ? (param->pad_h - param->input_h - param->pad_t) : 0;
    // divide pad_w by 2 to get left_pad, then calculate right_pad base on left_pad
    param->pad_l = (param->pad_w - param->input_w) / 2 > 0 ? (param->pad_w - param->input_w) / 2 : 0;
    param->pad_r =
        (param->pad_w - param->input_w - param->pad_l) > 0 ? (param->pad_w - param->input_w - param->pad_l) : 0;
  } else {
    param->output_h =
        (param->input_h - (compile_info->ksize_h - 1) + compile_info->strides_h - 1) / compile_info->strides_h;
    param->output_w =
        (param->input_w - (compile_info->ksize_w - 1) + compile_info->strides_w - 1) / compile_info->strides_w;
    param->pad_h = (param->output_h - 1) * compile_info->strides_h + compile_info->ksize_h;
    param->pad_w = (param->output_w - 1) * compile_info->strides_w + compile_info->ksize_w;
    param->pad_t = 0;
    param->pad_b = 0;
    param->pad_l = 0;
    param->pad_r = 0;
  }
  param->c_factor = 1;
  param->h_factor = 1;
  param->w_factor = 1;

  // format is NC1HWC0
  int64_t input_shape_n = input_shape.GetDim(0);   // N at place 0
  int64_t input_shape_c1 = input_shape.GetDim(1);  // C1 at place 1
  int64_t input_shape_c0 = input_shape.GetDim(4);  // C0 at place 4

  int32_t one_fourth_ub_ele = compile_info->ub_ele / 4;
  int32_t total_ele = input_shape_n * input_shape_c1;
  CalCoreNumRt2(param, total_ele, compile_info->core_num);

  if (param->pad_h * param->pad_w * input_shape_c0 <= one_fourth_ub_ele) {
    param->tiling_mode = 1;  // mode 1 - compute_argxxx_last_axis_fp16_copy_one_time
    param->c_factor = one_fourth_ub_ele / (param->pad_h * param->pad_w * input_shape_c0);
    param->one_core_loop_num = param->one_core_ele / param->c_factor;
    param->one_core_loop_left = param->one_core_ele % param->c_factor;
    param->last_core_loop_num = param->last_core_ele / param->c_factor;
    param->last_core_loop_left = param->last_core_ele % param->c_factor;
  } else if (compile_info->ksize_h * param->pad_w * input_shape_c0 <= one_fourth_ub_ele) {
    param->tiling_mode = 2;  // mode 2 - compute_argxxx_last_axis_fp16_more_vector
    param->h_factor =
        (one_fourth_ub_ele / (param->pad_w * input_shape_c0) - compile_info->ksize_h) / compile_info->strides_h + 1;
    param->one_core_loop_num = param->output_h / param->h_factor;
    param->one_core_loop_left = param->output_h % param->h_factor;
    param->last_core_loop_num = param->one_core_loop_num;
    param->last_core_loop_left = param->one_core_loop_left;
  } else {
    param->tiling_mode = 3;  // mode 3 - compute_argxxx_last_axis_fp16
    param->w_factor =
        (one_fourth_ub_ele / input_shape_c0 / compile_info->ksize_h - compile_info->ksize_w) / compile_info->strides_w +
        1;
    param->one_core_loop_num = param->output_w / param->w_factor;
    param->one_core_loop_left = param->output_w % param->w_factor;
    param->last_core_loop_num = param->one_core_loop_num;
    param->last_core_loop_left = param->one_core_loop_left;
  }
}

ge::graphStatus AvgPoolTilingVector(gert::TilingContext* context, const std::string& op_type,
                                    const AvgPoolTilingParseInfo* compile_info) {
  OP_LOGI(op_type.c_str(), "AvgPoolTiling Vector running.");
  const gert::CompileTimeTensorDesc* inputDesc = context->GetInputDesc(X_IDX_AVGPOOL);
  OP_LOGE_IF(inputDesc == nullptr, ge::GRAPH_FAILED, op_type, "Get input x failed.");
  OP_LOGE_IF(static_cast<ge::Format>(ge::GetPrimaryFormat(inputDesc->GetStorageFormat())) != ge::FORMAT_NC1HWC0,
             ge::GRAPH_FAILED, op_type, "Get input format failed, only support NC1HWC0.");

  const gert::Shape& input_shape = context->GetInputShape(X_IDX_AVGPOOL)->GetStorageShape();
  OP_TILING_CHECK(input_shape.GetDimNum() != 5, // x rank is 5
                    VECTOR_INNER_ERR_REPORT_TILIING(
                        op_type, "Check input shape rank failed, x rank must be 5, but got %lu",
                        input_shape.GetDimNum()),
                    return ge::GRAPH_FAILED);

  const gert::CompileTimeTensorDesc* OutputDesc = context->GetOutputDesc(OUT_IDX_AVGPOOL);
  OP_LOGE_IF(OutputDesc == nullptr, ge::GRAPH_FAILED, op_type, "Get output failed.");

  auto param = context->GetTilingData<TilingParamAvgPool>();
  OP_LOGE_IF(param == nullptr, ge::GRAPH_FAILED, context->GetNodeType(), "GetRawTilingData failed.");

  param->input_h = input_shape.GetDim(2);  // 2 : index of H
  param->input_w = input_shape.GetDim(3);  // 3 : index of W
  OP_TILING_CHECK((compile_info->padding == 1) &&
                      ((compile_info->ksize_h > param->input_h) || (compile_info->ksize_w > param->input_w)),
                  VECTOR_INNER_ERR_REPORT_TILIING(
                      op_type, "Input height or width must greater than or equal to ksize when padding mode is valid."),
                  return ge::GRAPH_FAILED);
  int32_t one_fourth_ub_ele = compile_info->ub_ele / 4;
  OP_TILING_CHECK(
      (one_fourth_ub_ele / input_shape.GetDim(4) / compile_info->ksize_h < compile_info->ksize_w),
      VECTOR_INNER_ERR_REPORT_TILIING(op_type, "Get tiling failed, minimum processing unit must be ksize_h * ksize_w."),
      return ge::GRAPH_FAILED);

  CalTilingParamRt2(param, input_shape, compile_info);
  context->SetBlockDim(param->act_core_num);
  PrintTilingParam(*param);
  vector<int64_t> workspace;
  size_t* workspace_size = context->GetWorkspaceSizes(workspace.size());
  OPS_CHECK_NULL_WITH_CONTEXT(context, workspace_size);
  for (size_t i = 0; i < workspace.size(); i++) {
    workspace_size[i] = workspace[i];
  }

  OP_LOGI(op_type.c_str(), "AvgPoolTiling Vector run success.");
  return ge::GRAPH_SUCCESS;
}

// register tiling interface of the avgpool
bool AvgPoolTiling(const std::string &opType, const ge::Operator &opParas, const nlohmann::json &opCompileInfo,
                   utils::OpRunInfo &runInfo)
{
    if (opCompileInfo.empty()) {
        GELOGD("op compile info is empty");
        return false;
    }
    // accurate build has only one item
    // fuzzy build has multiple items
    nlohmann::json opInfo;
    std::vector<std::string> varMap;
    GELOGD("original compile info is: %s", opCompileInfo.dump().c_str());

    if (opCompileInfo.is_array()) {
        // >>> start: splice compile info
        opInfo = opCompileInfo[0];
        nlohmann::json item;
        for (size_t i = 1; i < opCompileInfo.size(); ++i) {
            item = opCompileInfo[i];
            std::vector<std::string> keyList = {"repo_seeds", "repo_range", "cost_range"};
            for (auto key : keyList) {
                if (item[key].is_object() && !item[key].empty()) {
                    std::vector<int32_t> listValue = item[key].begin().value().get<std::vector<int32_t>>();
                    opInfo[key][item[key].begin().key()] = listValue;
                }
            }
            std::vector<std::string> keyInt = {"block_dim"};
            for (auto key : keyInt) {
                if (item[key].is_object() && !item[key].empty()) {
                    int32_t intValue = item[key].begin().value().get<int32_t>();
                    opInfo[key][item[key].begin().key()] = intValue;
                }
            }
        }
        // <<< end: put together compile info
        GELOGD("compile info after splice is: %s", opInfo.dump().c_str());
    } else if (opCompileInfo.is_object()) {
        opInfo = opCompileInfo;
    }

    int32_t strides_h = opInfo.at("strides_h");
    int32_t strides_w = opInfo.at("strides_w");
    int32_t kSizeH = opInfo.at("k_size_h");
    int32_t kSizeW = opInfo.at("k_size_w");
    int32_t filter = opInfo.at("filter");
    bool result = true;

    if (strides_h <= MAX_STRIDE && strides_w <= MAX_STRIDE && kSizeH * kSizeW <= MAX_K_SIZE && filter == 1) {
        result = AvgPoolTilingCube(opType, opParas, opInfo, runInfo);
    } else {
        result = AvgPoolTilingVector(opType, opParas, opInfo, runInfo);
    }

    return result;
}
} // namespace optiling

namespace gert {
/**
 * @brief Get Op tiling parse info for AvgPool (runtime2.0).
 * @param [in] opType: type of op
 * @param [in] opCompileInfo: compile time generated info of the avg_pool
 * @param [out] opInfo: The op information parsed from compile_info json
 * @return succeeded or not
 */
ge::graphStatus GetTilingParseInfo(const std::string &opType,
    const nlohmann::json& opCompileInfo, AvgPoolTilingParseInfo& opInfo)
{
    // accurate build has only one item
    // fuzzy build has multiple items
    if ((opCompileInfo).is_array()) {
        const auto& firstOpCompileInfo = opCompileInfo[0];
        OP_TILING_CHECK(!getParseInfo(opType, firstOpCompileInfo, opInfo),
            CUBE_INNER_ERR_REPORT(opType,
                "AvgPoolTilingParseFunc, getFuzzyBuildParseInfo, get firstOpCompileInfo error."),
            return ge::GRAPH_FAILED);
        for (size_t i = 1; i < opCompileInfo.size(); ++i) {
            auto& info = opCompileInfo[i];
            // get tilingKeyList
            opInfo.tilingKeyList.push_back(info["_vars"].begin().key());
            // get blockDimList
            opInfo.blockDimList.push_back(info["block_dim"].begin().value().get<int32_t>());
            // get repoSeedsList
            if (info.contains("repo_seeds") && !info["repo_seeds"].empty()) {
                auto& repoSeeds = info["repo_seeds"].begin().value();
                if (repoSeeds.is_array()) {
                    opInfo.repoSeedsList.push_back(repoSeeds.get<std::vector<int32_t>>());
                }
            }
            // get repoRangeList
            if (info.contains("repo_range") && !info["repo_range"].empty()) {
                opInfo.repoRangeList.push_back(info["repo_range"].begin().value().get<std::vector<int64_t>>());
            }
            // get costRangeList
            if (info.contains("cost_range") && !info["cost_range"].empty()) {
                opInfo.costRangeList.push_back(info["cost_range"].begin().value().get<std::vector<int64_t>>());
            }
        }
        GELOGD("compile info after splice is: %s", opCompileInfo.dump().c_str());
    } else if ((opCompileInfo).is_object()) {
        if (!getParseInfoVector(opType, opCompileInfo, opInfo)) {
           if (!getParseInfo(opType, opCompileInfo, opInfo)) {
                GELOGE(ge::GRAPH_FAILED, "%s Tiling, get parse info failed.", opType.c_str());
                return ge::GRAPH_FAILED;
            }
        }
    }
    GELOGD("Parse %s CompileInfo successed.", opType);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief Op tiling compile info parse function of AvgPool (runtime2.0).
 * @param [inout] context
 * @return succeeded or not
 */
ge::graphStatus TilingPrepareForAvgPool(TilingParseContext* context)
{
    if (optiling::IsRegbaseSocVersion(context)) {
        return ge::GRAPH_SUCCESS;
    }
    // get op type
    const ComputeNodeInfo* computeNode = reinterpret_cast<const ComputeNodeInfo*>(reinterpret_cast<gert::KernelContext *>(context)->GetComputeNodeExtend());
    OP_LOGE_IF(computeNode == nullptr, ge::GRAPH_FAILED, "nil", "Compute node is null.");
    const char* opType = computeNode->GetNodeType();

    // get compile info json
    std::string compileStrPtr = reinterpret_cast<gert::KernelContext *>(context)->GetInputValue<char*>(0);
    OP_LOGE_IF(compileStrPtr.empty(), ge::GRAPH_FAILED, opType, "Get compileStr from KernelContext failed.");
    unique_ptr<nlohmann::json> opCompileInfoJsonPtr(
        new (std::nothrow) nlohmann::json(nlohmann::json::parse(compileStrPtr)));
    OP_LOGE_IF(opCompileInfoJsonPtr == nullptr, ge::GRAPH_FAILED, opType, "Change compile info str to json failed.");

    // get compile info struct defined by AvgPool
    AvgPoolTilingParseInfo* opInfoPtr = reinterpret_cast<gert::KernelContext *>(context)->GetOutputPointer<AvgPoolTilingParseInfo>(0);
    OP_LOGE_IF(opInfoPtr == nullptr, ge::GRAPH_FAILED, opType, "Get op tiling info struct failed.");

    if ((*opCompileInfoJsonPtr).empty()) {
        GELOGD("op compile info is empty.");
        return ge::GRAPH_FAILED;
    }
    GELOGD("original compile info is: %s", compileStrPtr.c_str());

    OP_TILING_CHECK(GetTilingParseInfo(opType, *opCompileInfoJsonPtr, *opInfoPtr) == ge::GRAPH_FAILED,
        CUBE_INNER_ERR_REPORT(opType, "AvgPoolTilingParseFunc, getTilingParseInfo, get TilingParseInfo error."),
        return ge::GRAPH_FAILED);
    GELOGD("Prepare %s Tiling successed.", opType);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief Op tiling function of AvgPool (runtime2.0).
 * @param [inout] context
 * @return ucceeded or not
 */
ge::graphStatus TilingForAvgPool(TilingContext* context)
{
    const string opType = context->GetNodeType();
    ge::graphStatus result = ge::GRAPH_FAILED;
    if (optiling::IsRegbaseSocVersion(context)) {
        result = optiling::Tiling4AvgPoolRegBase(context);  
        return result;   
    }
    const AvgPoolTilingParseInfo* opInfoPtr =
        reinterpret_cast<const AvgPoolTilingParseInfo*>(context->GetCompileInfo());
    OP_LOGE_IF(opInfoPtr == nullptr, ge::GRAPH_FAILED, opType.c_str(), "The parsed op info is null.");
    if (opInfoPtr->stridesH <= MAX_STRIDE && opInfoPtr->stridesW <= MAX_STRIDE
        && opInfoPtr->kSizeH * opInfoPtr->kSizeW <= MAX_K_SIZE && opInfoPtr->filter == 1) {
        result = optiling::AvgPoolTilingCube(context, opType, opInfoPtr);
    } else {
        result = optiling::AvgPoolTilingVector(context, opType, opInfoPtr);
    }
    return result;
}

// register op tiling interface of AvgPool (runtime2.0)
IMPL_OP_OPTILING(AvgPool).Tiling(TilingForAvgPool).TilingParse<AvgPoolTilingParseInfo>(TilingPrepareForAvgPool);
} // namespace gert
