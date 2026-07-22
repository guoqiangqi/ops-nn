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
 * \file max_pool_grad_grad_with_argmax_infershape.cpp
 * \brief InferShape and InferDataType implementation for
 *        MaxPoolGradGradWithArgmax.
 *
 * Output shape:
 *   y.shape = MaxPool(x).shape
 *   y.shape should also be consistent with argmax.shape.
 *
 * Output dtype:
 *   y.dtype = x.dtype.
 */

#include <array>
#include <iostream>
#include <string>

#include "error_util.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t INDEX_X = 0;
constexpr size_t INDEX_GRAD = 1;
constexpr size_t INDEX_ARGMAX = 2;
constexpr size_t INDEX_OUTPUT = 0;

constexpr size_t ATTR_INDEX_KSIZE = 0;
constexpr size_t ATTR_INDEX_STRIDES = 1;
constexpr size_t ATTR_INDEX_PADDING = 2;

constexpr size_t EXPECTED_RANK = 4;
constexpr size_t EXPECTED_ATTR_SIZE = 4;

constexpr int64_t UNKNOWN_DIM_VALUE = -1;
constexpr int64_t NON_SPATIAL_VALUE = 1;

inline bool IsKnownDim(const int64_t dim)
{
    return dim >= 0;
}

ge::graphStatus MergeDim(const int64_t lhs, const int64_t rhs, int64_t& mergedDim)
{
    if (!IsKnownDim(lhs) && !IsKnownDim(rhs)) {
        mergedDim = UNKNOWN_DIM_VALUE;
        return ge::GRAPH_SUCCESS;
    }

    if (!IsKnownDim(lhs)) {
        mergedDim = rhs;
        return ge::GRAPH_SUCCESS;
    }

    if (!IsKnownDim(rhs)) {
        mergedDim = lhs;
        return ge::GRAPH_SUCCESS;
    }

    if (lhs != rhs) {
        return ge::GRAPH_FAILED;
    }

    mergedDim = lhs;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CalcPoolOutputDim(const int64_t inputDim,
                                  const int64_t kernel,
                                  const int64_t stride,
                                  const std::string& padding,
                                  int64_t& outputDim)
{
    if (kernel <= 0 || stride <= 0) {
        return ge::GRAPH_FAILED;
    }

    if (!IsKnownDim(inputDim)) {
        outputDim = UNKNOWN_DIM_VALUE;
        return ge::GRAPH_SUCCESS;
    }

    if (padding == "SAME") {
        outputDim = (inputDim + stride - 1) / stride;
        return ge::GRAPH_SUCCESS;
    }

    if (padding == "VALID") {
        if (inputDim < kernel) {
            outputDim = 0;
        } else {
            outputDim = (inputDim - kernel) / stride + 1;
        }
        return ge::GRAPH_SUCCESS;
    }

    return ge::GRAPH_FAILED;
}
} // namespace

static ge::graphStatus InferShapeForMaxPoolGradGradWithArgmax(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const char* opName = "MaxPoolGradGradWithArgmax";
    const char* nodeName = context->GetNodeName();

    std::cout << "[MPGG_INFERSHAPE] =================================================="
              << std::endl;
    std::cout << "[MPGG_INFERSHAPE] InferShape begin, nodeName="
              << (nodeName == nullptr ? "nullptr" : nodeName)
              << std::endl;

    /*
     * 1. 获取输入和输出 shape。
     */
    const gert::Shape* xShape = context->GetInputShape(INDEX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    const gert::Shape* gradShape = context->GetInputShape(INDEX_GRAD);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);

    const gert::Shape* argmaxShape = context->GetInputShape(INDEX_ARGMAX);
    OP_CHECK_NULL_WITH_CONTEXT(context, argmaxShape);

    gert::Shape* yShape = context->GetOutputShape(INDEX_OUTPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    std::cout << "[MPGG_INFERSHAPE][STEP1] Input shapes:"
              << " x=" << Ops::Base::ToString(*xShape)
              << ", grad=" << Ops::Base::ToString(*gradShape)
              << ", argmax=" << Ops::Base::ToString(*argmaxShape)
              << ", output_before=" << Ops::Base::ToString(*yShape)
              << std::endl;

    /*
     * 2. 获取输入原始格式。
     */
    auto xDesc = context->GetInputDesc(INDEX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);

    const ge::Format xOriFormat = xDesc->GetOriginFormat();

    std::cout << "[MPGG_INFERSHAPE][STEP2] x origin format="
              << ge::TypeUtils::FormatToSerialString(xOriFormat)
              << ", format enum=" << static_cast<int32_t>(xOriFormat)
              << std::endl;

    if (xOriFormat != ge::FORMAT_ND &&
        xOriFormat != ge::FORMAT_NHWC &&
        xOriFormat != ge::FORMAT_NCHW) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
            opName,
            "x",
            ge::TypeUtils::FormatToSerialString(xOriFormat).c_str(),
            "format only supports ND, NHWC and NCHW");
        return ge::GRAPH_FAILED;
    }

    /*
     * 3. 获取属性。
     */
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    auto ksize =
        attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_INDEX_KSIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, ksize);

    auto strides =
        attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_INDEX_STRIDES);
    OP_CHECK_NULL_WITH_CONTEXT(context, strides);

    const char* paddingPtr =
        attrs->GetAttrPointer<char>(ATTR_INDEX_PADDING);
    OP_CHECK_NULL_WITH_CONTEXT(context, paddingPtr);

    std::cout << "[MPGG_INFERSHAPE][STEP3] Attribute sizes:"
              << " ksize_size=" << ksize->GetSize()
              << ", strides_size=" << strides->GetSize()
              << std::endl;

    if (ksize->GetSize() != EXPECTED_ATTR_SIZE) {
        OP_LOGE_FOR_INVALID_LISTSIZE(
            opName,
            "ksize",
            std::to_string(ksize->GetSize()).c_str(),
            "4");
        return ge::GRAPH_FAILED;
    }

    if (strides->GetSize() != EXPECTED_ATTR_SIZE) {
        OP_LOGE_FOR_INVALID_LISTSIZE(
            opName,
            "strides",
            std::to_string(strides->GetSize()).c_str(),
            "4");
        return ge::GRAPH_FAILED;
    }

    const auto* ksizeData =
        static_cast<const int64_t*>(ksize->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, ksizeData);

    const auto* stridesData =
        static_cast<const int64_t*>(strides->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, stridesData);

    const std::string padding(paddingPtr);

    std::cout << "[MPGG_INFERSHAPE][STEP3] Attributes:"
              << " ksize=["
              << ksizeData[0] << ", "
              << ksizeData[1] << ", "
              << ksizeData[2] << ", "
              << ksizeData[3] << "]"
              << ", strides=["
              << stridesData[0] << ", "
              << stridesData[1] << ", "
              << stridesData[2] << ", "
              << stridesData[3] << "]"
              << ", padding=" << padding
              << std::endl;

    if (padding != "SAME" && padding != "VALID") {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName,
            "padding",
            padding.c_str(),
            "padding must be SAME or VALID");
        return ge::GRAPH_FAILED;
    }

    /*
     * 4. 判断三个输入是否为 unknown rank。
     */
    const bool xUnknownRank = Ops::Base::IsUnknownRank(*xShape);
    const bool gradUnknownRank = Ops::Base::IsUnknownRank(*gradShape);
    const bool argmaxUnknownRank = Ops::Base::IsUnknownRank(*argmaxShape);

    std::cout << "[MPGG_INFERSHAPE][STEP4] Unknown-rank flags:"
              << " x=" << static_cast<int32_t>(xUnknownRank)
              << ", grad=" << static_cast<int32_t>(gradUnknownRank)
              << ", argmax=" << static_cast<int32_t>(argmaxUnknownRank)
              << std::endl;

    if (xUnknownRank && gradUnknownRank) {
        if (argmaxUnknownRank) {
            Ops::Base::SetUnknownRank(*yShape);

            std::cout << "[MPGG_INFERSHAPE][STEP4] "
                      << "x, grad and argmax are all unknown rank; "
                      << "output is set to unknown rank."
                      << std::endl;
        } else {
            *yShape = *argmaxShape;

            std::cout << "[MPGG_INFERSHAPE][STEP4] "
                      << "x and grad are unknown rank; use argmax shape directly."
                      << " output=" << Ops::Base::ToString(*yShape)
                      << std::endl;
        }

        std::cout << "[MPGG_INFERSHAPE] InferShape end."
                  << std::endl;
        std::cout << "[MPGG_INFERSHAPE] =================================================="
                  << std::endl;

        return ge::GRAPH_SUCCESS;
    }

    /*
     * 5. 校验已知输入 rank。
     */
    std::cout << "[MPGG_INFERSHAPE][STEP5] Input ranks:"
              << " x=" << xShape->GetDimNum()
              << ", grad=" << gradShape->GetDimNum()
              << ", argmax=" << argmaxShape->GetDimNum()
              << ", expected=" << EXPECTED_RANK
              << std::endl;

    if (!xUnknownRank && xShape->GetDimNum() != EXPECTED_RANK) {
        OP_LOGE(nodeName,
                "x rank must be 4, but current x rank=%zu, x shape=%s.",
                xShape->GetDimNum(),
                Ops::Base::ToString(*xShape).c_str());
        return ge::GRAPH_FAILED;
    }

    if (!gradUnknownRank && gradShape->GetDimNum() != EXPECTED_RANK) {
        OP_LOGE(nodeName,
                "grad rank must be 4, but current grad rank=%zu, grad shape=%s.",
                gradShape->GetDimNum(),
                Ops::Base::ToString(*gradShape).c_str());
        return ge::GRAPH_FAILED;
    }

    if (!argmaxUnknownRank && argmaxShape->GetDimNum() != EXPECTED_RANK) {
        OP_LOGE(nodeName,
                "argmax rank must be 4, but current argmax rank=%zu, argmax shape=%s.",
                argmaxShape->GetDimNum(),
                Ops::Base::ToString(*argmaxShape).c_str());
        return ge::GRAPH_FAILED;
    }

    /*
     * 6. 合并 x 和 grad 的维度。
     */
    std::array<int64_t, EXPECTED_RANK> inputDims = {
        UNKNOWN_DIM_VALUE,
        UNKNOWN_DIM_VALUE,
        UNKNOWN_DIM_VALUE,
        UNKNOWN_DIM_VALUE
    };

    for (size_t i = 0; i < EXPECTED_RANK; ++i) {
        const int64_t xDim =
            xUnknownRank ? UNKNOWN_DIM_VALUE : xShape->GetDim(i);

        const int64_t gradDim =
            gradUnknownRank ? UNKNOWN_DIM_VALUE : gradShape->GetDim(i);

        int64_t mergedDim = UNKNOWN_DIM_VALUE;

        const ge::graphStatus mergeStatus =
            MergeDim(xDim, gradDim, mergedDim);

        std::cout << "[MPGG_INFERSHAPE][STEP6] Merge x/grad dim[" << i << "]:"
                  << " xDim=" << xDim
                  << ", gradDim=" << gradDim
                  << ", mergeStatus=" << static_cast<int32_t>(mergeStatus)
                  << ", mergedDim=" << mergedDim
                  << std::endl;

        if (mergeStatus != ge::GRAPH_SUCCESS) {
            OP_LOGE(nodeName,
                    "x and grad shape mismatch at dim[%zu]: "
                    "xDim=%lld, gradDim=%lld.",
                    i,
                    static_cast<long long>(xDim),
                    static_cast<long long>(gradDim));
            return ge::GRAPH_FAILED;
        }

        inputDims[i] = mergedDim;
    }

    std::cout << "[MPGG_INFERSHAPE][STEP6] Merged input shape=["
              << inputDims[0] << ", "
              << inputDims[1] << ", "
              << inputDims[2] << ", "
              << inputDims[3] << "]"
              << std::endl;

    /*
     * 7. 确定数据布局。
     */
    bool isNchw = false;

    if (xOriFormat == ge::FORMAT_NCHW) {
        isNchw = true;

        std::cout << "[MPGG_INFERSHAPE][STEP7] "
                  << "Origin format explicitly selects NCHW."
                  << std::endl;
    } else if (xOriFormat == ge::FORMAT_NHWC) {
        isNchw = false;

        std::cout << "[MPGG_INFERSHAPE][STEP7] "
                  << "Origin format explicitly selects NHWC."
                  << std::endl;
    } else {
        const bool looksLikeNhwc =
            ksizeData[0] == NON_SPATIAL_VALUE &&
            stridesData[0] == NON_SPATIAL_VALUE &&
            ksizeData[3] == NON_SPATIAL_VALUE &&
            stridesData[3] == NON_SPATIAL_VALUE;

        const bool looksLikeNchw =
            ksizeData[0] == NON_SPATIAL_VALUE &&
            stridesData[0] == NON_SPATIAL_VALUE &&
            ksizeData[1] == NON_SPATIAL_VALUE &&
            stridesData[1] == NON_SPATIAL_VALUE;

        std::cout << "[MPGG_INFERSHAPE][STEP7] FORMAT_ND inference:"
                  << " looksLikeNhwc=" << static_cast<int32_t>(looksLikeNhwc)
                  << ", looksLikeNchw=" << static_cast<int32_t>(looksLikeNchw)
                  << std::endl;

        if (looksLikeNhwc && !looksLikeNchw) {
            isNchw = false;
        } else if (looksLikeNchw && !looksLikeNhwc) {
            isNchw = true;
        } else {
            isNchw = false;

            std::cout << "[MPGG_INFERSHAPE][STEP7] "
                      << "FORMAT_ND layout is ambiguous; default to NHWC."
                      << std::endl;
        }
    }

    const size_t nIndex = 0;
    const size_t cIndex = isNchw ? 1 : 3;
    const size_t hIndex = isNchw ? 2 : 1;
    const size_t wIndex = isNchw ? 3 : 2;

    std::cout << "[MPGG_INFERSHAPE][STEP7] Selected layout="
              << (isNchw ? "NCHW" : "NHWC")
              << ", indexes:"
              << " N=" << nIndex
              << ", C=" << cIndex
              << ", H=" << hIndex
              << ", W=" << wIndex
              << std::endl;

    /*
     * 8. 校验 batch/channel 维。
     */
    std::cout << "[MPGG_INFERSHAPE][STEP8] Non-spatial attributes:"
              << " ksize[N]=" << ksizeData[nIndex]
              << ", strides[N]=" << stridesData[nIndex]
              << ", ksize[C]=" << ksizeData[cIndex]
              << ", strides[C]=" << stridesData[cIndex]
              << std::endl;

    if (ksizeData[nIndex] != NON_SPATIAL_VALUE ||
        stridesData[nIndex] != NON_SPATIAL_VALUE) {
        OP_LOGE(nodeName,
                "Pooling on batch dimension is not supported: "
                "ksize[%zu]=%lld, strides[%zu]=%lld.",
                nIndex,
                static_cast<long long>(ksizeData[nIndex]),
                nIndex,
                static_cast<long long>(stridesData[nIndex]));
        return ge::GRAPH_FAILED;
    }

    if (ksizeData[cIndex] != NON_SPATIAL_VALUE ||
        stridesData[cIndex] != NON_SPATIAL_VALUE) {
        OP_LOGE(nodeName,
                "Pooling on channel dimension is not supported: "
                "ksize[%zu]=%lld, strides[%zu]=%lld.",
                cIndex,
                static_cast<long long>(ksizeData[cIndex]),
                cIndex,
                static_cast<long long>(stridesData[cIndex]));
        return ge::GRAPH_FAILED;
    }

    /*
     * 9. 计算输出 shape。
     */
    std::array<int64_t, EXPECTED_RANK> calculatedOutputDims = {
        UNKNOWN_DIM_VALUE,
        UNKNOWN_DIM_VALUE,
        UNKNOWN_DIM_VALUE,
        UNKNOWN_DIM_VALUE
    };

    calculatedOutputDims[nIndex] = inputDims[nIndex];
    calculatedOutputDims[cIndex] = inputDims[cIndex];

    ge::graphStatus calcStatus = CalcPoolOutputDim(
        inputDims[hIndex],
        ksizeData[hIndex],
        stridesData[hIndex],
        padding,
        calculatedOutputDims[hIndex]);

    std::cout << "[MPGG_INFERSHAPE][STEP9] Calculate output H:"
              << " inputH=" << inputDims[hIndex]
              << ", kernelH=" << ksizeData[hIndex]
              << ", strideH=" << stridesData[hIndex]
              << ", padding=" << padding
              << ", status=" << static_cast<int32_t>(calcStatus)
              << ", outputH=" << calculatedOutputDims[hIndex]
              << std::endl;

    if (calcStatus != ge::GRAPH_SUCCESS) {
        OP_LOGE(nodeName, "Failed to calculate output H.");
        return ge::GRAPH_FAILED;
    }

    calcStatus = CalcPoolOutputDim(
        inputDims[wIndex],
        ksizeData[wIndex],
        stridesData[wIndex],
        padding,
        calculatedOutputDims[wIndex]);

    std::cout << "[MPGG_INFERSHAPE][STEP9] Calculate output W:"
              << " inputW=" << inputDims[wIndex]
              << ", kernelW=" << ksizeData[wIndex]
              << ", strideW=" << stridesData[wIndex]
              << ", padding=" << padding
              << ", status=" << static_cast<int32_t>(calcStatus)
              << ", outputW=" << calculatedOutputDims[wIndex]
              << std::endl;

    if (calcStatus != ge::GRAPH_SUCCESS) {
        OP_LOGE(nodeName, "Failed to calculate output W.");
        return ge::GRAPH_FAILED;
    }

    std::cout << "[MPGG_INFERSHAPE][STEP9] "
              << "Calculated pool output before merging argmax=["
              << calculatedOutputDims[0] << ", "
              << calculatedOutputDims[1] << ", "
              << calculatedOutputDims[2] << ", "
              << calculatedOutputDims[3] << "]"
              << std::endl;

    /*
     * 10. 与 argmax shape 合并。
     */
    std::array<int64_t, EXPECTED_RANK> finalOutputDims =
        calculatedOutputDims;

    if (!argmaxUnknownRank) {
        for (size_t i = 0; i < EXPECTED_RANK; ++i) {
            const int64_t calculatedDim = calculatedOutputDims[i];
            const int64_t argmaxDim = argmaxShape->GetDim(i);
            int64_t mergedDim = UNKNOWN_DIM_VALUE;

            const ge::graphStatus argmaxMergeStatus =
                MergeDim(calculatedDim, argmaxDim, mergedDim);

            std::cout << "[MPGG_INFERSHAPE][STEP10] "
                      << "Merge output/argmax dim[" << i << "]:"
                      << " calculatedDim=" << calculatedDim
                      << ", argmaxDim=" << argmaxDim
                      << ", mergeStatus="
                      << static_cast<int32_t>(argmaxMergeStatus)
                      << ", mergedDim=" << mergedDim
                      << std::endl;

            if (argmaxMergeStatus != ge::GRAPH_SUCCESS) {
                OP_LOGE(nodeName,
                        "Calculated output shape and argmax shape mismatch "
                        "at dim[%zu]: calculatedDim=%lld, argmaxDim=%lld.",
                        i,
                        static_cast<long long>(calculatedDim),
                        static_cast<long long>(argmaxDim));
                return ge::GRAPH_FAILED;
            }

            finalOutputDims[i] = mergedDim;
        }
    } else {
        std::cout << "[MPGG_INFERSHAPE][STEP10] "
                  << "argmax rank is unknown; skip argmax shape merge."
                  << std::endl;
    }

    /*
     * 11. 设置最终输出 shape。
     */
    yShape->SetDimNum(EXPECTED_RANK);

    for (size_t i = 0; i < EXPECTED_RANK; ++i) {
        yShape->SetDim(i, finalOutputDims[i]);

        std::cout << "[MPGG_INFERSHAPE][STEP11] Set yShape.dim["
                  << i << "]=" << finalOutputDims[i]
                  << std::endl;
    }

    std::cout << "[MPGG_INFERSHAPE][STEP11] FINAL output dims array=["
              << finalOutputDims[0] << ", "
              << finalOutputDims[1] << ", "
              << finalOutputDims[2] << ", "
              << finalOutputDims[3] << "]"
              << std::endl;

    std::cout << "[MPGG_INFERSHAPE][STEP11] FINAL inferred output shape="
              << Ops::Base::ToString(*yShape)
              << std::endl;

    std::cout << "[MPGG_INFERSHAPE][SUMMARY]"
              << " x=" << Ops::Base::ToString(*xShape)
              << ", grad=" << Ops::Base::ToString(*gradShape)
              << ", argmax=" << Ops::Base::ToString(*argmaxShape)
              << ", output=" << Ops::Base::ToString(*yShape)
              << std::endl;

    std::cout << "[MPGG_INFERSHAPE] InferShape end."
              << std::endl;
    std::cout << "[MPGG_INFERSHAPE] =================================================="
              << std::endl;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForMaxPoolGradGradWithArgmax(
    gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const char* nodeName = context->GetNodeName();

    const ge::DataType xDtype =
        context->GetInputDataType(INDEX_X);

    const ge::DataType gradDtype =
        context->GetInputDataType(INDEX_GRAD);

    const ge::DataType argmaxDtype =
        context->GetInputDataType(INDEX_ARGMAX);

    std::cout << "[MPGG_INFERSHAPE][DTYPE] InferDataType begin, nodeName="
              << (nodeName == nullptr ? "nullptr" : nodeName)
              << std::endl;

    std::cout << "[MPGG_INFERSHAPE][DTYPE]"
              << " x=" << ge::TypeUtils::DataTypeToSerialString(xDtype)
              << ", grad=" << ge::TypeUtils::DataTypeToSerialString(gradDtype)
              << ", argmax=" << ge::TypeUtils::DataTypeToSerialString(argmaxDtype)
              << std::endl;

    if (xDtype != ge::DT_FLOAT &&
        xDtype != ge::DT_FLOAT16 &&
        xDtype != ge::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE(
            nodeName,
            "x data type",
            ge::TypeUtils::DataTypeToSerialString(xDtype).c_str(),
            "float, float16, bfloat16");
        return ge::GRAPH_FAILED;
    }

    if (gradDtype != xDtype) {
        OP_LOGE(nodeName,
                "x dtype and grad dtype must be the same, "
                "but x dtype=%s, grad dtype=%s.",
                ge::TypeUtils::DataTypeToSerialString(xDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(gradDtype).c_str());
        return ge::GRAPH_FAILED;
    }

    if (argmaxDtype != ge::DT_INT32 &&
        argmaxDtype != ge::DT_INT64) {
        OP_LOGE_FOR_INVALID_DTYPE(
            nodeName,
            "argmax data type",
            ge::TypeUtils::DataTypeToSerialString(argmaxDtype).c_str(),
            "int32, int64");
        return ge::GRAPH_FAILED;
    }

    context->SetOutputDataType(INDEX_OUTPUT, xDtype);

    std::cout << "[MPGG_INFERSHAPE][DTYPE] output dtype="
              << ge::TypeUtils::DataTypeToSerialString(xDtype)
              << std::endl;

    std::cout << "[MPGG_INFERSHAPE][DTYPE] InferDataType end."
              << std::endl;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaxPoolGradGradWithArgmax)
    .InferShape(InferShapeForMaxPoolGradGradWithArgmax)
    .InferDataType(InferDataTypeForMaxPoolGradGradWithArgmax);

} // namespace ops
