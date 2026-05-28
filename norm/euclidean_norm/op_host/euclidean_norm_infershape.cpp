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
 * \file euclidean_norm_infershape.cpp
 * \brief EuclideanNorm 算子的 output shape / dtype 推理。
 *
 * 输出 shape 由 `axes` (const tensor) 与 `keep_dims` 属性共同决定：
 *   - keep_dims=true ：将每个 reduce 轴的 dim 替换为 1
 *   - keep_dims=false：从输出 shape 中删除每个 reduce 轴
 * 当 axes 为运行时未知值（非 const）时，按 unknown rank 处理。
 *
 * 输出 dtype 与输入 x 一致。
 */

#include <set>
#include <vector>
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr size_t kInputXIdx     = 0;
static constexpr size_t kInputAxesIdx  = 1;
static constexpr size_t kOutputYIdx    = 0;
static constexpr size_t kAttrKeepDimsIdx = 0;

/*!
 * \brief 把 axes tensor 内容解析成归一化（[0, rank)）后的轴集合。
 *
 * 支持 int32 / int64 两种 dtype。归一化：负数 + rank → 非负。
 * 错误情况：超界（< -rank 或 ≥ rank）/ 重复 → 返回 false 表明非法。
 */
static bool ParseAxes(const gert::Tensor* axesTensor, int64_t xRank,
                      std::vector<int64_t>& reduceAxesOut)
{
    if (axesTensor == nullptr) {
        return false;
    }
    const int64_t axesNum = axesTensor->GetShapeSize();
    reduceAxesOut.clear();
    if (axesNum == 0) {
        return true; // 空 axes 合法（kernel 走 PadAraIfPureA 退化）
    }

    // op_def 中 axes 支持 DT_INT32 / DT_INT64（IndexNumberType），两条解析分支必须并存。
    std::set<int64_t> seen;
    auto pushOne = [&](int64_t v) -> bool {
        if (v < -xRank || v >= xRank) {
            return false;
        }
        const int64_t norm = (v < 0) ? (v + xRank) : v;
        if (!seen.insert(norm).second) {
            return false; // 重复
        }
        reduceAxesOut.push_back(norm);
        return true;
    };

    const ge::DataType dt = axesTensor->GetDataType();
    if (dt == ge::DT_INT32) {
        const int32_t* data = axesTensor->GetData<int32_t>();
        if (data == nullptr) return false;
        for (int64_t i = 0; i < axesNum; ++i) {
            if (!pushOne(static_cast<int64_t>(data[i]))) return false;
        }
    } else if (dt == ge::DT_INT64) {
        const int64_t* data = axesTensor->GetData<int64_t>();
        if (data == nullptr) return false;
        for (int64_t i = 0; i < axesNum; ++i) {
            if (!pushOne(data[i])) return false;
        }
    } else {
        return false;
    }
    return true;
}

/*!
 * \brief 按 axes / keep_dims 推 output shape。
 *
 * keep_dims=true ：output[i] = (i ∈ reduceAxes) ? 1 : x[i]，rank 不变
 * keep_dims=false：output 由所有 i ∉ reduceAxes 的 x[i] 顺序拼接，rank = xRank − |reduceAxes|
 * 全 reduce 且 keep_dims=false 时输出为 0 维标量（rank=0）。
 */
static void BuildOutputShape(const gert::Shape& xShape,
                              const std::vector<int64_t>& reduceAxes,
                              bool keepDims,
                              gert::Shape* yShape)
{
    const int64_t xRank = static_cast<int64_t>(xShape.GetDimNum());
    std::vector<bool> isReduce(static_cast<size_t>(xRank), false);
    for (int64_t a : reduceAxes) {
        isReduce[static_cast<size_t>(a)] = true;
    }

    if (keepDims) {
        yShape->SetDimNum(static_cast<size_t>(xRank));
        for (int64_t i = 0; i < xRank; ++i) {
            yShape->SetDim(static_cast<size_t>(i),
                           isReduce[static_cast<size_t>(i)] ? 1 : xShape.GetDim(static_cast<size_t>(i)));
        }
    } else {
        size_t outIdx = 0;
        yShape->SetDimNum(0);
        for (int64_t i = 0; i < xRank; ++i) {
            if (!isReduce[static_cast<size_t>(i)]) {
                yShape->SetDimNum(outIdx + 1);
                yShape->SetDim(outIdx, xShape.GetDim(static_cast<size_t>(i)));
                ++outIdx;
            }
        }
    }
}

static ge::graphStatus InferShapeEuclideanNorm(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeEuclideanNorm");

    const gert::Shape* xShape = context->GetInputShape(kInputXIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(kOutputYIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    const int64_t xRank = static_cast<int64_t>(xShape->GetDimNum());

    // 读 keep_dims attr
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool* keepDimsPtr = attrs->GetAttrPointer<bool>(kAttrKeepDimsIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, keepDimsPtr);
    const bool keepDims = *keepDimsPtr;

    // 读 axes tensor（const-tensor at compile time）
    const gert::Tensor* axesTensor = context->GetInputTensor(kInputAxesIdx);
    std::vector<int64_t> reduceAxes;
    if (axesTensor == nullptr) {
        // 运行时未知 → 按 unknown rank 兜底（这里给保守的 -1 dims）
        yShape->SetDimNum(1);
        yShape->SetDim(0, -2); // -2 表示 unknown rank
        OP_LOGW(context->GetNodeName(), "axes tensor is unknown at infer time; set output as unknown rank");
        return GRAPH_SUCCESS;
    }
    if (!ParseAxes(axesTensor, xRank, reduceAxes)) {
        OP_LOGE(context->GetNodeName(),
                "axes tensor is invalid (out of range or duplicated); xRank=%ld, axes size=%ld",
                xRank, axesTensor->GetShapeSize());
        return GRAPH_FAILED;
    }

    BuildOutputShape(*xShape, reduceAxes, keepDims, yShape);

    OP_LOGD(context->GetNodeName(),
            "End InferShape: keepDims=%d, xRank=%ld, reduceAxes.size=%zu, outDim=%zu",
            static_cast<int>(keepDims), xRank, reduceAxes.size(), yShape->GetDimNum());
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeEuclideanNorm(gert::InferDataTypeContext* context)
{
    // 输出 dtype 与输入 x 相同
    ge::DataType xDt = context->GetInputDataType(kInputXIdx);
    context->SetOutputDataType(kOutputYIdx, xDt);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(EuclideanNorm)
    .InferShape(InferShapeEuclideanNorm)
    .InferDataType(InferDataTypeEuclideanNorm)
    .InputsDataDependency({1});   // axes（索引 1）值依赖：infershape 阶段需读取张量内容

} // namespace ops
