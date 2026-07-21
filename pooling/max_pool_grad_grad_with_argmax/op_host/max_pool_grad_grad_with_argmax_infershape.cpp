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

/**
 * 判断某个维度是否为已知维。
 */
inline bool IsKnownDim(const int64_t dim)
{
    return dim >= 0;
}

/**
 * 合并两个维度。
 *
 * 规则：
 *   - lhs 和 rhs 都已知且相等：返回该维度。
 *   - lhs 已知、rhs 未知：返回 lhs。
 *   - lhs 未知、rhs 已知：返回 rhs。
 *   - lhs 和 rhs 都未知：返回 -1。
 *   - lhs 和 rhs 都已知但不相等：返回失败。
 */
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

/**
 * 计算 MaxPool 单个空间维的输出长度。
 *
 * SAME：
 *   output = ceil(input / stride)
 *
 * VALID：
 *   output = floor((input - kernel) / stride) + 1
 */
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

    OP_LOGI(nodeName,
            "========== MaxPoolGradGradWithArgmax InferShape begin ==========");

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

    OP_LOGI(nodeName,
            "Input shapes: x=%s, grad=%s, argmax=%s.",
            Ops::Base::ToString(*xShape).c_str(),
            Ops::Base::ToString(*gradShape).c_str(),
            Ops::Base::ToString(*argmaxShape).c_str());

    /*
     * 2. 获取输入原始格式。
     */
    auto xDesc = context->GetInputDesc(INDEX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);

    const ge::Format xOriFormat = xDesc->GetOriginFormat();

    OP_LOGI(nodeName,
            "x origin format=%s, format enum=%d.",
            ge::TypeUtils::FormatToSerialString(xOriFormat).c_str(),
            static_cast<int32_t>(xOriFormat));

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
     *
     * 属性顺序：
     *   0: ksize
     *   1: strides
     *   2: padding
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

    OP_LOGI(nodeName,
            "Attribute sizes: ksize size=%zu, strides size=%zu.",
            ksize->GetSize(),
            strides->GetSize());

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

    OP_LOGI(nodeName,
            "Attributes: ksize=[%lld, %lld, %lld, %lld], "
            "strides=[%lld, %lld, %lld, %lld], padding=%s.",
            static_cast<long long>(ksizeData[0]),
            static_cast<long long>(ksizeData[1]),
            static_cast<long long>(ksizeData[2]),
            static_cast<long long>(ksizeData[3]),
            static_cast<long long>(stridesData[0]),
            static_cast<long long>(stridesData[1]),
            static_cast<long long>(stridesData[2]),
            static_cast<long long>(stridesData[3]),
            padding.c_str());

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

    OP_LOGI(nodeName,
            "Unknown rank flags: x=%d, grad=%d, argmax=%d.",
            static_cast<int32_t>(xUnknownRank),
            static_cast<int32_t>(gradUnknownRank),
            static_cast<int32_t>(argmaxUnknownRank));

    /*
     * 如果 x 和 grad 都是 unknown rank，则无法根据池化参数计算输出。
     * 此时优先使用 argmax shape。
     */
    if (xUnknownRank && gradUnknownRank) {
        if (argmaxUnknownRank) {
            Ops::Base::SetUnknownRank(*yShape);

            OP_LOGI(nodeName,
                    "x, grad and argmax are all unknown rank, "
                    "set output to unknown rank.");
        } else {
            *yShape = *argmaxShape;

            OP_LOGI(nodeName,
                    "x and grad are unknown rank, use argmax shape directly, "
                    "output=%s.",
                    Ops::Base::ToString(*yShape).c_str());
        }

        OP_LOGI(nodeName,
                "========== MaxPoolGradGradWithArgmax InferShape end ==========");

        return ge::GRAPH_SUCCESS;
    }

    /*
     * 5. 校验已知输入的 rank。
     */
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
     *
     * MaxPoolGradGradWithArgmax 要求 x 和 grad shape 相同。
     * 动态场景下可以通过合并恢复部分已知维。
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

        OP_LOGI(nodeName,
                "Merge x/grad dim[%zu]: xDim=%lld, gradDim=%lld, "
                "mergeStatus=%d, mergedDim=%lld.",
                i,
                static_cast<long long>(xDim),
                static_cast<long long>(gradDim),
                static_cast<int32_t>(mergeStatus),
                static_cast<long long>(mergedDim));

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

    OP_LOGI(nodeName,
            "Merged input shape from x and grad: "
            "[%lld, %lld, %lld, %lld].",
            static_cast<long long>(inputDims[0]),
            static_cast<long long>(inputDims[1]),
            static_cast<long long>(inputDims[2]),
            static_cast<long long>(inputDims[3]));

    /*
     * 7. 确定数据布局。
     *
     * NHWC:
     *   N=0, H=1, W=2, C=3
     *
     * NCHW:
     *   N=0, C=1, H=2, W=3
     *
     * 对 FORMAT_ND，根据 ksize/strides 的非空间维进行判断。
     */
    bool isNchw = false;

    if (xOriFormat == ge::FORMAT_NCHW) {
        isNchw = true;
    } else if (xOriFormat == ge::FORMAT_NHWC) {
        isNchw = false;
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

        OP_LOGI(nodeName,
                "FORMAT_ND layout inference: looksLikeNhwc=%d, "
                "looksLikeNchw=%d.",
                static_cast<int32_t>(looksLikeNhwc),
                static_cast<int32_t>(looksLikeNchw));

        if (looksLikeNhwc && !looksLikeNchw) {
            isNchw = false;
        } else if (looksLikeNchw && !looksLikeNhwc) {
            isNchw = true;
        } else {
            /*
             * TensorFlow MaxPoolGradGradWithArgmax 常用属性排列为 NHWC。
             * FORMAT_ND 且两种布局无法唯一判断时，默认按 NHWC 处理，
             * 同时打印日志。
             */
            isNchw = false;

            OP_LOGI(nodeName,
                    "FORMAT_ND layout is ambiguous, use NHWC as default.");
        }
    }

    const size_t nIndex = 0;
    const size_t cIndex = isNchw ? 1 : 3;
    const size_t hIndex = isNchw ? 2 : 1;
    const size_t wIndex = isNchw ? 3 : 2;

    OP_LOGI(nodeName,
            "Selected layout=%s, indexes: N=%zu, C=%zu, H=%zu, W=%zu.",
            isNchw ? "NCHW" : "NHWC",
            nIndex,
            cIndex,
            hIndex,
            wIndex);

    /*
     * 8. 校验 batch 和 channel 维不能做池化。
     */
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
     * 9. 根据输入 shape 和池化属性计算输出 shape。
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

    OP_LOGI(nodeName,
            "Calculate output H: inputH=%lld, kernelH=%lld, strideH=%lld, "
            "padding=%s, status=%d, outputH=%lld.",
            static_cast<long long>(inputDims[hIndex]),
            static_cast<long long>(ksizeData[hIndex]),
            static_cast<long long>(stridesData[hIndex]),
            padding.c_str(),
            static_cast<int32_t>(calcStatus),
            static_cast<long long>(calculatedOutputDims[hIndex]));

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

    OP_LOGI(nodeName,
            "Calculate output W: inputW=%lld, kernelW=%lld, strideW=%lld, "
            "padding=%s, status=%d, outputW=%lld.",
            static_cast<long long>(inputDims[wIndex]),
            static_cast<long long>(ksizeData[wIndex]),
            static_cast<long long>(stridesData[wIndex]),
            padding.c_str(),
            static_cast<int32_t>(calcStatus),
            static_cast<long long>(calculatedOutputDims[wIndex]));

    if (calcStatus != ge::GRAPH_SUCCESS) {
        OP_LOGE(nodeName, "Failed to calculate output W.");
        return ge::GRAPH_FAILED;
    }

    OP_LOGI(nodeName,
            "Calculated pool output shape before merging argmax: "
            "[%lld, %lld, %lld, %lld].",
            static_cast<long long>(calculatedOutputDims[0]),
            static_cast<long long>(calculatedOutputDims[1]),
            static_cast<long long>(calculatedOutputDims[2]),
            static_cast<long long>(calculatedOutputDims[3]));

    /*
     * 10. 将计算结果与 argmax shape 逐维合并。
     *
     * 例如动态编译阶段：
     *   calculated = [1, -1, -1, 8]
     *   argmax     = [1, -1, -1, 8]
     *   output     = [1, -1, -1, 8]
     *
     * 运行阶段：
     *   calculated = [1, 25, 4, 8]
     *   argmax     = [1, 25, 4, 8]
     *   output     = [1, 25, 4, 8]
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

            OP_LOGI(nodeName,
                    "Merge output/argmax dim[%zu]: "
                    "calculatedDim=%lld, argmaxDim=%lld, "
                    "mergeStatus=%d, mergedDim=%lld.",
                    i,
                    static_cast<long long>(calculatedDim),
                    static_cast<long long>(argmaxDim),
                    static_cast<int32_t>(argmaxMergeStatus),
                    static_cast<long long>(mergedDim));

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
        OP_LOGI(nodeName,
                "argmax rank is unknown, skip merging argmax shape.");
    }

    /*
     * 11. 设置最终输出 shape。
     */
    yShape->SetDimNum(EXPECTED_RANK);

    for (size_t i = 0; i < EXPECTED_RANK; ++i) {
        yShape->SetDim(i, finalOutputDims[i]);
    }

    OP_LOGI(nodeName,
            "FINAL output dims array: [%lld, %lld, %lld, %lld].",
            static_cast<long long>(finalOutputDims[0]),
            static_cast<long long>(finalOutputDims[1]),
            static_cast<long long>(finalOutputDims[2]),
            static_cast<long long>(finalOutputDims[3]));

    OP_LOGI(nodeName,
            "FINAL inferred output shape=%s.",
            Ops::Base::ToString(*yShape).c_str());

    OP_LOGI(nodeName,
            "Summary: x=%s, grad=%s, argmax=%s, output=%s.",
            Ops::Base::ToString(*xShape).c_str(),
            Ops::Base::ToString(*gradShape).c_str(),
            Ops::Base::ToString(*argmaxShape).c_str(),
            Ops::Base::ToString(*yShape).c_str());

    OP_LOGI(nodeName,
            "========== MaxPoolGradGradWithArgmax InferShape end ==========");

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

    OP_LOGI(nodeName,
            "MaxPoolGradGradWithArgmax InferDataType: "
            "x=%s, grad=%s, argmax=%s.",
            ge::TypeUtils::DataTypeToSerialString(xDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(gradDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(argmaxDtype).c_str());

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

    OP_LOGI(nodeName,
            "MaxPoolGradGradWithArgmax output dtype=%s.",
            ge::TypeUtils::DataTypeToSerialString(xDtype).c_str());

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaxPoolGradGradWithArgmax)
    .InferShape(InferShapeForMaxPoolGradGradWithArgmax)
    .InferDataType(InferDataTypeForMaxPoolGradGradWithArgmax);

} // namespace ops
