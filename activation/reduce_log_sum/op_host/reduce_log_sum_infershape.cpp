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
 * \file reduce_log_sum_infershape.cpp
 * \brief ReduceLogSum operator shape and data type inference
 *
 * Infershape follows reduce-op-infershape-design.md section 2.2 (tensor-axes, full custom).
 * Steps:
 *   1. Unknown rank -> SetUnknownRank for output
 *   2. Parse keep_dims attr (OPTIONAL, default false)
 *   3. Parse axes tensor (index 1): empty -> all-reduce [0..rank-1]; normalize negative; dedup check
 *   4. Calculate output shape using Ops::Base::ReduceDimsWithKeepDims / ReduceDimsWithoutKeepDims
 *   5. Set output data type same as input x
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_host/infershape_reduce_util.h"

using namespace ge;

namespace ops {

// Input/output indices
static constexpr int64_t kInputXIdx = 0;
static constexpr int64_t kInputAxesIdx = 1;
static constexpr int64_t kOutputYIdx = 0;

// Attr index (ordered by REG_OP declaration)
static constexpr int64_t kAttrKeepDimsIdx = 0;

// Default value for keep_dims (matches op_def)
static constexpr bool kKeepDimsDefault = false;

/*!
 * \brief Load axes from input tensor with validation
 *
 * Parses axes tensor data, validates bounds, normalizes negative axes,
 * and checks for duplicates.
 *
 * @param axesTensor  Pointer to the axes input tensor
 * @param xRank       Rank of input x
 * @param axes        [out] Parsed and normalized axes values
 * @param errMsg      [out] Error message on failure
 * @return true on success, false on failure
 */
static bool LoadAxesFromTensor(const gert::Tensor* axesTensor, int64_t xRank, std::vector<int64_t>& axes,
                               std::string& errMsg)
{
    axes.clear();
    int64_t axesNum = axesTensor->GetShapeSize();

    // Empty axes -> all-reduce [0..rank-1]
    if (axesNum == 0) {
        axes.resize(xRank);
        for (int64_t i = 0; i < xRank; i++) {
            axes[i] = i;
        }
        return true;
    }

    ge::DataType axesDtype = axesTensor->GetDataType();
    std::set<int64_t> seen;

    if (axesDtype == ge::DT_INT32) {
        const int32_t* data = static_cast<const int32_t*>(axesTensor->GetData());
        if (data == nullptr) {
            errMsg = "axes tensor data is null";
            return false;
        }
        for (int64_t i = 0; i < axesNum; i++) {
            int64_t v = static_cast<int64_t>(data[i]);
            // Check bounds
            if (v < -xRank || v >= xRank) {
                errMsg = "axes value " + std::to_string(v) + " out of range [-" + std::to_string(xRank) + ", " +
                         std::to_string(xRank - 1) + "]";
                return false;
            }
            // Normalize negative
            if (v < 0) {
                v += xRank;
            }
            // Check duplicate
            if (seen.count(v) > 0) {
                errMsg = "duplicate axis " + std::to_string(v);
                return false;
            }
            seen.insert(v);
            axes.push_back(v);
        }
    } else if (axesDtype == ge::DT_INT64) {
        const int64_t* data = static_cast<const int64_t*>(axesTensor->GetData());
        if (data == nullptr) {
            errMsg = "axes tensor data is null";
            return false;
        }
        for (int64_t i = 0; i < axesNum; i++) {
            int64_t v = data[i];
            if (v < -xRank || v >= xRank) {
                errMsg = "axes value " + std::to_string(v) + " out of range [-" + std::to_string(xRank) + ", " +
                         std::to_string(xRank - 1) + "]";
                return false;
            }
            if (v < 0) {
                v += xRank;
            }
            if (seen.count(v) > 0) {
                errMsg = "duplicate axis " + std::to_string(v);
                return false;
            }
            seen.insert(v);
            axes.push_back(v);
        }
    } else {
        errMsg = "unsupported axes dtype";
        return false;
    }

    return true;
}

/*!
 * \brief Infer output shape for ReduceLogSum
 *
 * @param context Pointer to the shape inference context
 * @return GRAPH_SUCCESS on success, error code otherwise
 */
static ge::graphStatus InferShapeReduceLogSum(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferShapeReduceLogSum");

    // Get input x shape
    const gert::Shape* xShape = context->GetInputShape(kInputXIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // Get output y shape
    gert::Shape* yShape = context->GetOutputShape(kOutputYIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // Step 1: Unknown rank -> SetUnknownRank for output
    if (Ops::Base::IsUnknownRank(*xShape)) {
        Ops::Base::SetUnknownRank(*yShape);
        OP_LOGD(context->GetNodeName(), "Unknown rank, set unknown rank for output");
        return GRAPH_SUCCESS;
    }

    // Step 2: Parse keep_dims (OPTIONAL, default false)
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool* keepDimsPtr = attrs->GetAttrPointer<bool>(kAttrKeepDimsIdx);
    const bool keepDims = (keepDimsPtr == nullptr) ? kKeepDimsDefault : *keepDimsPtr;

    // Step 3: Parse axes tensor
    int64_t xRank = static_cast<int64_t>(xShape->GetDimNum());

    // If axes tensor is null at runtime, treat as unknown rank
    const gert::Tensor* axesTensor = context->GetInputTensor(kInputAxesIdx);
    if (axesTensor == nullptr) {
        Ops::Base::SetUnknownRank(*yShape);
        OP_LOGD(context->GetNodeName(), "Axes tensor is null, set unknown rank for output");
        return GRAPH_SUCCESS;
    }

    std::vector<int64_t> axes;
    std::string errMsg;
    if (!LoadAxesFromTensor(axesTensor, xRank, axes, errMsg)) {
        OP_LOGE(context, "LoadAxesFromTensor failed: %s", errMsg.c_str());
        return GRAPH_FAILED;
    }

    // Step 4: Calculate output shape
    if (axes.empty()) {
        // All-reduce: output is scalar (or 1D with keep_dims)
        if (keepDims) {
            yShape->SetDimNum(xRank);
            for (int64_t i = 0; i < xRank; i++) {
                yShape->SetDim(i, 1);
            }
        } else {
            yShape->SetDimNum(0);
            yShape->SetIsScalar(true);
        }
    } else {
        ge::graphStatus stat;
        if (keepDims) {
            stat = Ops::Base::ReduceDimsWithKeepDims<int64_t>(xShape, axes.data(), static_cast<int64_t>(axes.size()),
                                                              yShape);
        } else {
            stat = Ops::Base::ReduceDimsWithoutKeepDims<int64_t>(xShape, axes.data(), static_cast<int64_t>(axes.size()),
                                                                 yShape);
        }
        if (stat != GRAPH_SUCCESS) {
            OP_LOGE(context, "ReduceDims failed");
            return stat;
        }
    }

    OP_LOGD(context->GetNodeName(), "End InferShapeReduceLogSum");
    return GRAPH_SUCCESS;
}

/*!
 * \brief Infer output data type for ReduceLogSum
 *
 * @param context Pointer to the data type inference context
 * @return GRAPH_SUCCESS on success, error code otherwise
 */
static ge::graphStatus InferDataTypeReduceLogSum(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferDataTypeReduceLogSum");

    // Output dtype is same as input x
    ge::DataType xDtype = context->GetInputDataType(kInputXIdx);
    context->SetOutputDataType(kOutputYIdx, xDtype);

    OP_LOGD(context->GetNodeName(), "End InferDataTypeReduceLogSum");
    return GRAPH_SUCCESS;
}

// Register infershape with InputsDataDependency({1}) for value-dependent axes
IMPL_OP_INFERSHAPE(ReduceLogSum)
    .InferShape(InferShapeReduceLogSum)
    .InferDataType(InferDataTypeReduceLogSum)
    .InputsDataDependency({1});

} // namespace ops
