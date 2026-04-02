/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "platform/platform_info.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include <vector>
#include <algorithm>

using namespace ge;

namespace ops {

constexpr size_t MAX_DIM_NUM = 20;      // 最大维度数，与tiling一致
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

/**
 * @brief 解析axes输入，支持int32和int64类型
 * @param context 推导上下文
 * @param axesNum 返回axes数量
 * @param axes 返回解析后的axes数组（已转换为正索引）
 * @param shapeDimNum 输入维度数，用于处理负索引
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus ParseAxes(gert::InferShapeContext* context,
                                 uint32_t& axesNum,
                                 std::vector<int64_t>& axes,
                                 uint32_t shapeDimNum)
{
    // 获取axes输入的shape和data type
    auto axesShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesShape);
    
    auto axesDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesDesc);
    
    axesNum = axesShape->GetStorageShape().GetDimNum() > 0 ? 
              axesShape->GetStorageShape().GetShapeSize() : 0;
    
    // axes为空表示全维度规约，后面特殊处理
    if (axesNum == 0) {
        return ge::GRAPH_SUCCESS;
    }
    
    axes.resize(axesNum, 0);
    
    auto axesDtype = axesDesc->GetDataType();
    OP_CHECK_IF(axesDtype != ge::DT_INT32 && axesDtype != ge::DT_INT64,
                OP_LOGE(context->GetNodeName(), "axes data type must be int32 or int64!"),
                return ge::GRAPH_FAILED);
    
    // 从tensor data中读取axes值
    auto axesTensor = context->GetInputTensor(1);
    if (axesTensor == nullptr || axesTensor->GetData() == nullptr) {
        // 编译期axes可能未知，使用shape推导占位
        for (uint32_t i = 0; i < axesNum; i++) {
            axes[i] = static_cast<int64_t>(i); // 默认占位
        }
    } else {
        if (axesDtype == ge::DT_INT32) {
            const int32_t* axesData = axesTensor->GetData<int32_t>();
            for (uint32_t i = 0; i < axesNum; i++) {
                axes[i] = static_cast<int64_t>(axesData[i]);
            }
        } else {
            const int64_t* axesData = axesTensor->GetData<int64_t>();
            for (uint32_t i = 0; i < axesNum; i++) {
                axes[i] = axesData[i];
            }
        }
    }
    
    // 处理负索引并排序
    for (uint32_t i = 0; i < axesNum; i++) {
        if (axes[i] < 0) {
            axes[i] = axes[i] + static_cast<int64_t>(shapeDimNum);
        }
        OP_CHECK_IF(axes[i] < 0 || axes[i] >= static_cast<int64_t>(shapeDimNum),
                    OP_LOGE(context->GetNodeName(), 
                            ConcatString("axis ", axes[i], " out of range [", 
                                        -static_cast<int64_t>(shapeDimNum), ", ", 
                                        shapeDimNum, ")").c_str()),
                    return ge::GRAPH_FAILED);
    }
    
    // 去重并排序（与tiling一致）
    std::sort(axes.begin(), axes.end());
    auto last = std::unique(axes.begin(), axes.end());
    axes.erase(last, axes.end());
    axesNum = static_cast<uint32_t>(axes.size());
    
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 计算输出形状（去掉规约轴）
 * @param inShape 输入形状
 * @param axes 规约轴索引（已排序、去重、非负）
 * @param outShape 输出形状
 * @param keepDims 是否保留维度（长度为1）
 */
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
                outShape->AppendDim(1); // 保留维度，长度为1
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
    
    // 检查输入x
    auto xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    
    auto xDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    
    // 检查数据类型
    auto xDtype = xDesc->GetDataType();
    OP_CHECK_IF(xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT,
                OP_LOGE(context->GetNodeName(), 
                        "input x data type must be float16 or float32!"),
                return ge::GRAPH_FAILED);
    
    // 检查维度限制（与tiling一致）
    uint32_t shapeDimNum = xShape->GetDimNum();
    OP_CHECK_IF(shapeDimNum > MAX_DIM_NUM,
                OP_LOGE(context->GetNodeName(),
                        ConcatString("dim num ", shapeDimNum, 
                                    " exceeds max ", MAX_DIM_NUM).c_str()),
                return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(shapeDimNum == 0,
                OP_LOGE(context->GetNodeName(), "input x cannot be scalar!"),
                return ge::GRAPH_FAILED);
    
    // 检查各维度大小
    for (uint32_t i = 0; i < shapeDimNum; i++) {
        int64_t dimSize = xShape->GetDim(i);
        OP_CHECK_IF(dimSize <= 0,
                    OP_LOGE(context->GetNodeName(),
                            ConcatString("dim ", i, " size ", dimSize, 
                                        " must be positive").c_str()),
                    return ge::GRAPH_FAILED);
    }
    
    // 解析axes
    uint32_t axesNum = 0;
    std::vector<int64_t> axes;
    ge::graphStatus ret = ParseAxes(context, axesNum, axes, shapeDimNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "ParseAxes failed!"),
                return ge::GRAPH_FAILED);
    
    // 获取keepDims属性（默认false）
    bool keepDims = false;
    auto keepDimsAttr = context->GetAttrs()->GetAttr("keepdims");
    if (keepDimsAttr != nullptr) {
        keepDims = keepDimsAttr->GetBool();
    }
    
    // 处理axes为空的情况（全维度规约）
    if (axesNum == 0) {
        // 所有维度都规约
        auto yShape = context->GetOutputShape(0);
        OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
        
        if (keepDims) {
            // 输出为全1向量
            for (uint32_t i = 0; i < shapeDimNum; i++) {
                yShape->AppendDim(1);
            }
        } else {
            // 输出为标量（0维或1维长度为1，根据框架约定）
            yShape->AppendDim(1);
        }
        
        OP_LOGD(context->GetNodeName(), "ReduceLogSum InferShape end (reduce all)");
        return ge::GRAPH_SUCCESS;
    }
    
    // 计算输出形状
    auto yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    ComputeOutputShape(xShape, axes, yShape, keepDims);
    
    OP_LOGD(context->GetNodeName(), 
            ConcatString("ReduceLogSum InferShape end: input ", 
                        Ops::Base::ToString(*xShape).c_str(),
                        " -> output ", 
                        Ops::Base::ToString(*yShape).c_str()).c_str());
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4ReduceLogSum(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "ReduceLogSum InferDataType begin");
    
    auto inputDtype = context->GetInputDataType(0);
    
    // 检查输入数据类型
    OP_CHECK_IF(inputDtype != ge::DT_FLOAT16 && inputDtype != ge::DT_FLOAT,
                OP_LOGE(context->GetNodeName(),
                        "input data type must be float16 or float32!"),
                return ge::GRAPH_FAILED);
    
    // 输出类型与输入类型相同
    context->SetOutputDataType(0, inputDtype);
    
    OP_LOGD(context->GetNodeName(), "ReduceLogSum InferDataType end");
    return ge::GRAPH_SUCCESS;
}

// 注册算子推导函数
IMPL_OP_INFERSHAPE(ReduceLogSum)
    .InferShape(InferShape4ReduceLogSum)
    .InferDataType(InferDataType4ReduceLogSum);

} // namespace ops
