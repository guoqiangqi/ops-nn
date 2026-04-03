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
 * \file reduce_log_sum_infershape.h
 * \brief
*/
#include "platform/platform_info.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include <vector>
#include <algorithm>
#include <sstream>

using namespace ge;

namespace ops {

constexpr size_t MAX_DIM_NUM = 20;
constexpr int64_t NUM_ZERO = 0;
constexpr int64_t NUM_ONE = 1;

template <typename T>
static std::string ConcatString(const T& arg)
{
    std::ostringstream oss;
    oss << arg;
    return oss.str();
}

template <typename T, typename... Ts>
static std::string ConcatString(const T& arg, const Ts&... arg_left)
{
    std::ostringstream oss;
    oss << arg;
    oss << ConcatString(arg_left...);
    return oss.str();
}

static ge::graphStatus ParseAxes(gert::InferShapeContext* context,
                                 uint32_t& axesNum,
                                 std::vector<int64_t>& axes,
                                 uint32_t shapeDimNum)
{
    auto axesShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesShape);
    
    auto axesDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesDesc);
    
    axesNum = axesShape->GetDimNum() > 0 ? axesShape->GetShapeSize() : 0;
    
    if (axesNum == 0) {
        return ge::GRAPH_SUCCESS;
    }
    
    axes.resize(axesNum, 0);
    
    auto axesDtype = axesDesc->GetDataType();
    
    std::string dtypeErrorMsg = ConcatString("axes data type must be int32 or int64, got ", 
                                             static_cast<int>(axesDtype));
    OP_CHECK_IF(axesDtype != ge::DT_INT32 && axesDtype != ge::DT_INT64,
                OP_LOGE(context->GetNodeName(), "%s", dtypeErrorMsg.c_str()),
                return ge::GRAPH_FAILED);
    
    auto axesTensor = context->GetInputTensor(1);
    if (axesTensor == nullptr) {
        for (uint32_t i = 0; i < axesNum; i++) {
            axes[i] = static_cast<int64_t>(i);
        }
    } else {
        if (axesDtype == ge::DT_INT32) {
            const int32_t* axesData = axesTensor->GetData<int32_t>();
            if (axesData == nullptr) {
                OP_LOGE(context->GetNodeName(), "axes tensor data is null!");
                return ge::GRAPH_FAILED;
            }
            for (uint32_t i = 0; i < axesNum; i++) {
                axes[i] = static_cast<int64_t>(axesData[i]);
            }
        } else {
            const int64_t* axesData = axesTensor->GetData<int64_t>();
            if (axesData == nullptr) {
                OP_LOGE(context->GetNodeName(), "axes tensor data is null!");
                return ge::GRAPH_FAILED;
            }
            for (uint32_t i = 0; i < axesNum; i++) {
                axes[i] = axesData[i];
            }
        }
    }
    
    for (uint32_t i = 0; i < axesNum; i++) {
        if (axes[i] < 0) {
            axes[i] = axes[i] + static_cast<int64_t>(shapeDimNum);
        }
        
        std::string rangeErrorMsg = ConcatString("axis ", axes[i], " out of range [", 
                                                 -static_cast<int64_t>(shapeDimNum), ", ", 
                                                 static_cast<int64_t>(shapeDimNum), ")");
        OP_CHECK_IF(axes[i] < 0 || axes[i] >= static_cast<int64_t>(shapeDimNum),
                    OP_LOGE(context->GetNodeName(), "%s", rangeErrorMsg.c_str()),
                    return ge::GRAPH_FAILED);
    }
    
    std::sort(axes.begin(), axes.end());
    auto last = std::unique(axes.begin(), axes.end());
    axes.erase(last, axes.end());
    axesNum = static_cast<uint32_t>(axes.size());
    
    return ge::GRAPH_SUCCESS;
}

static void ComputeOutputShape(const gert::Shape* inShape,
                               const std::vector<int64_t>& axes,
                               gert::Shape* outShape,
                               bool keepDims)
{
    uint32_t dimNum = inShape->GetDimNum();
    outShape->SetDimNum(0);
    
    size_t axesIdx = 0;
    for (uint32_t i = 0; i < dimNum; i++) {
        bool isReduceAxis = (axesIdx < axes.size() && 
                            static_cast<int64_t>(i) == axes[axesIdx]);
        if (isReduceAxis) {
            if (keepDims) {
                outShape->AppendDim(1);
            }
            axesIdx++;
        } else {
            outShape->AppendDim(inShape->GetDim(i));
        }
    }
}

static ge::graphStatus InferShape4ReduceLogSum(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "ReduceLogSum InferShape begin");
    
    auto xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    
    auto xDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    
    auto xDtype = xDesc->GetDataType();
    
    std::string dtypeErrorMsg = ConcatString("input x data type must be float16 or float32, got ", 
                                             static_cast<int>(xDtype));
    OP_CHECK_IF(xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT,
                OP_LOGE(context->GetNodeName(), "%s", dtypeErrorMsg.c_str()),
                return ge::GRAPH_FAILED);
    
    uint32_t shapeDimNum = xShape->GetDimNum();
    
    std::string dimNumErrorMsg = ConcatString("dim num ", shapeDimNum, 
                                              " exceeds max ", MAX_DIM_NUM);
    OP_CHECK_IF(shapeDimNum > MAX_DIM_NUM,
                OP_LOGE(context->GetNodeName(), "%s", dimNumErrorMsg.c_str()),
                return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(shapeDimNum == 0,
                OP_LOGE(context->GetNodeName(), "input x cannot be scalar!"),
                return ge::GRAPH_FAILED);
    
    for (uint32_t i = 0; i < shapeDimNum; i++) {
        int64_t dimSize = xShape->GetDim(i);
        std::string dimErrorMsg = ConcatString("dim ", i, " size ", dimSize, 
                                               " must be positive");
        OP_CHECK_IF(dimSize <= 0,
                    OP_LOGE(context->GetNodeName(), "%s", dimErrorMsg.c_str()),
                    return ge::GRAPH_FAILED);
    }
    
    uint32_t axesNum = 0;
    std::vector<int64_t> axes;
    ge::graphStatus ret = ParseAxes(context, axesNum, axes, shapeDimNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "ParseAxes failed!"),
                return ge::GRAPH_FAILED);
    
    // 修正：使用指针操作符 -> 和 GetAttrPointer 方法
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    
    const bool* keepDimsPtr = attrs->GetAttrPointer<bool>(0);
    bool keepDims = (keepDimsPtr != nullptr) ? *keepDimsPtr : false;
    
    auto yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    
    if (axesNum == 0) {
        if (keepDims) {
            for (uint32_t i = 0; i < shapeDimNum; i++) {
                yShape->AppendDim(1);
            }
        } else {
            yShape->AppendDim(1);
        }
        
        OP_LOGD(context->GetNodeName(), "ReduceLogSum InferShape end (reduce all)");
        return ge::GRAPH_SUCCESS;
    }
    
    ComputeOutputShape(xShape, axes, yShape, keepDims);
    
    OP_LOGD(context->GetNodeName(), "ReduceLogSum InferShape end");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4ReduceLogSum(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "ReduceLogSum InferDataType begin");
    
    auto inputDtype = context->GetInputDataType(0);
    
    std::string dtypeErrorMsg = ConcatString("input data type must be float16 or float32, got ", 
                                             static_cast<int>(inputDtype));
    OP_CHECK_IF(inputDtype != ge::DT_FLOAT16 && inputDtype != ge::DT_FLOAT,
                OP_LOGE(context->GetNodeName(), "%s", dtypeErrorMsg.c_str()),
                return ge::GRAPH_FAILED);
    
    context->SetOutputDataType(0, inputDtype);
    
    OP_LOGD(context->GetNodeName(), "ReduceLogSum InferDataType end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ReduceLogSum)
    .InferShape(InferShape4ReduceLogSum)
    .InferDataType(InferDataType4ReduceLogSum);

} // namespace ops
