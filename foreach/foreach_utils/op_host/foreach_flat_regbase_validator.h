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
 * \file foreach_flat_regbase_validator.h
 * \brief Reusable validation helpers. Operators opt in through their own validator function.
 */
#ifndef FOREACH_FLAT_REGBASE_VALIDATOR_H
#define FOREACH_FLAT_REGBASE_VALIDATOR_H

#include <cstdint>
#include <limits>
#include <string>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/arch35/foreach_flat_tiling_data.h"

namespace optiling {
namespace ForeachFlatRegbaseValidation {

using DtypePredicate = bool (*)(ge::DataType);
constexpr int32_t MAX_DIM_NUM = 8;

inline ge::graphStatus ValidateShape(gert::TilingContext* context, const gert::Shape& shape, const char* valueName,
                                     uint32_t tensorIndex)
{
    const std::string tensorParamName = std::string(valueName) + "[" + std::to_string(tensorIndex) + "]";
    if (shape.GetDimNum() > MAX_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            context->GetNodeName(), tensorParamName.c_str(), std::to_string(shape.GetDimNum()).c_str(),
            (tensorParamName + " supports at most " + std::to_string(MAX_DIM_NUM) + " dimensions").c_str());
        return ge::GRAPH_FAILED;
    }
    for (size_t dimIndex = 0; dimIndex < shape.GetDimNum(); ++dimIndex) {
        if (shape.GetDim(dimIndex) < 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), tensorParamName.c_str(),
                                                  Ops::Base::ToString(shape).c_str(),
                                                  (tensorParamName + " contains a negative dimension").c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

template <uint32_t INPUT_FLOW_COUNT>
ge::graphStatus ValidateHomogeneous(gert::TilingContext* context, DtypePredicate acceptsDtype,
                                    uint32_t listInputIndex = 0U)
{
    static_assert(INPUT_FLOW_COUNT > 0U, "a flat foreach validator needs at least one tensor-list input");
    auto computeNodeInfo = context->GetComputeNodeInfo();
    if (computeNodeInfo == nullptr || acceptsDtype == nullptr) {
        OP_LOGE(context, "invalid compute-node metadata or dtype predicate");
        return ge::GRAPH_FAILED;
    }

    auto firstListInfo = computeNodeInfo->GetInputInstanceInfo(listInputIndex);
    if (firstListInfo == nullptr) {
        OP_LOGE(context, "input tensor-list metadata is null");
        return ge::GRAPH_FAILED;
    }
    uint64_t tensorCount = firstListInfo->GetInstanceNum();
    if (tensorCount == 0U || tensorCount > FOREACH_FLAT_MAX_TENSOR_COUNT) {
        OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
            context->GetNodeName(), "x", std::to_string(tensorCount).c_str(),
            ("tensor-list size must be in [1, " + std::to_string(FOREACH_FLAT_MAX_TENSOR_COUNT) + "]").c_str());
        return ge::GRAPH_FAILED;
    }

    for (uint32_t flow = 1; flow < INPUT_FLOW_COUNT; ++flow) {
        auto listInfo = computeNodeInfo->GetInputInstanceInfo(listInputIndex + flow);
        if (listInfo == nullptr || listInfo->GetInstanceNum() != tensorCount) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "x",
                                                     "all tensor-list inputs must have the same list size");
            return ge::GRAPH_FAILED;
        }
    }
    if (context->GetComputeNodeOutputNum() != tensorCount) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "x and y",
                                                 "input and output tensor lists must have the same list size");
        return ge::GRAPH_FAILED;
    }

    ge::DataType listDtype = ge::DT_UNDEFINED;
    int64_t totalElements = 0;
    for (uint32_t tensorIndex = 0; tensorIndex < tensorCount; ++tensorIndex) {
        auto firstDesc = context->GetDynamicInputDesc(listInputIndex, tensorIndex);
        auto firstShape = context->GetDynamicInputShape(listInputIndex, tensorIndex);
        if (firstDesc == nullptr || firstShape == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context->GetNodeName(), "x",
                ("the descriptor or shape of tensor x[" + std::to_string(tensorIndex) +
                 "] is missing in the tiling context")
                    .c_str());
            return ge::GRAPH_FAILED;
        }

        ge::DataType currentDtype = firstDesc->GetDataType();
        if (!acceptsDtype(currentDtype)) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context->GetNodeName(), ("x[" + std::to_string(tensorIndex) + "]").c_str(),
                Ops::Base::ToString(currentDtype).c_str(),
                ("x[" + std::to_string(tensorIndex) + "] has an unsupported dtype").c_str());
            return ge::GRAPH_FAILED;
        }
        if (listDtype == ge::DT_UNDEFINED) {
            listDtype = currentDtype;
        } else if (currentDtype != listDtype) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context->GetNodeName(), "x", Ops::Base::ToString(currentDtype).c_str(),
                ("all tensors in a tensor list must have the same dtype: the dtype of x[" +
                 std::to_string(tensorIndex) + "] differs from the list dtype " + Ops::Base::ToString(listDtype))
                    .c_str());
            return ge::GRAPH_FAILED;
        }

        const gert::Shape& storageShape = firstShape->GetStorageShape();
        if (ValidateShape(context, storageShape, "x", tensorIndex) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        int64_t dataCount = storageShape.GetShapeSize();
        if (dataCount < 0 || totalElements > std::numeric_limits<int64_t>::max() - dataCount) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                context->GetNodeName(), "x", std::to_string(dataCount).c_str(),
                "tensor element counts must be nonnegative and their total must fit in int64");
            return ge::GRAPH_FAILED;
        }
        totalElements += dataCount;

        for (uint32_t flow = 1; flow < INPUT_FLOW_COUNT; ++flow) {
            auto inputDesc = context->GetDynamicInputDesc(listInputIndex + flow, tensorIndex);
            auto inputShape = context->GetDynamicInputShape(listInputIndex + flow, tensorIndex);
            if (inputDesc == nullptr || inputShape == nullptr) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context->GetNodeName(), "inputs",
                    "the descriptor or shape of a same-position input tensor is missing");
                return ge::GRAPH_FAILED;
            }
            if (inputDesc->GetDataType() != listDtype) {
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "inputs",
                                                      Ops::Base::ToString(inputDesc->GetDataType()),
                                                      "same-position input tensors must have identical dtype");
                return ge::GRAPH_FAILED;
            }
            if (inputShape->GetStorageShape() != storageShape) {
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "inputs",
                                                      Ops::Base::ToString(inputShape->GetStorageShape()).c_str(),
                                                      "same-position input tensors must have identical storage shape");
                return ge::GRAPH_FAILED;
            }
        }

        auto outputDesc = context->GetOutputDesc(tensorIndex);
        auto outputShape = context->GetOutputShape(tensorIndex);
        if (outputDesc == nullptr || outputShape == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "y",
                                                     "the output descriptor or shape is missing in the tiling context");
            return ge::GRAPH_FAILED;
        }
        if (outputDesc->GetDataType() != listDtype) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "y",
                                                  Ops::Base::ToString(outputDesc->GetDataType()),
                                                  "same-position output must match the first input dtype");
            return ge::GRAPH_FAILED;
        }
        const gert::Shape& outputStorageShape = outputShape->GetStorageShape();
        if (ValidateShape(context, outputStorageShape, "y", tensorIndex) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        // Match the Membase contract: the output storage may be represented differently
        // (notably scalar () versus (1,)), but it must have enough flat capacity for x.
        if (outputStorageShape.GetShapeSize() < dataCount) {
            OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                context->GetNodeName(), "x and y",
                (std::to_string(dataCount) + ", " + std::to_string(outputStorageShape.GetShapeSize())).c_str(),
                "same-position output storage must contain at least as many elements as the input");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

// Validates that the tensor list bound to PAIRED_LIST_IDX can be walked with exactly the same
// iteration plan as the reference list bound to REFERENCE_LIST_IDX.
//
// The Ascend950 SIMT kernels derive a single flat offset table from the first tensor list and then
// reuse it for every other list (see foreach_*_list_simt.h: the element count of x1[t] drives the
// loop that reads x2[t], and the template parameter T comes from the x1 dtype). A second list that
// is shorter than the reference therefore walks past the end of its ListTensorDesc, while a tensor
// that is smaller or has another dtype is read out of bounds through the reference tensor's element
// count and dtype. Nothing upstream prevents this on the graph path: the GE proto declares x1 and
// x2 as independent DYNAMIC_INPUTs and the foreach infershape only compares the instance count of
// input 0 with the output list, so the coupling has to be enforced here, the same way the arch22
// path does it in ForeachCommonTiling::CheckInputTensorlistSize / CheckInputTensorlistShape /
// CheckTensorListDtype.
template <uint32_t REFERENCE_LIST_IDX, uint32_t PAIRED_LIST_IDX>
ge::graphStatus ValidateTensorListPair(gert::TilingContext* context, const char* referenceName,
                                       const char* pairedName)
{
    auto computeNodeInfo = context->GetComputeNodeInfo();
    if (computeNodeInfo == nullptr) {
        OP_LOGE(context, "compute-node metadata is null while checking the %s/%s tensor-list pair", referenceName,
                pairedName);
        return ge::GRAPH_FAILED;
    }
    auto referenceListInfo = computeNodeInfo->GetInputInstanceInfo(REFERENCE_LIST_IDX);
    auto pairedListInfo = computeNodeInfo->GetInputInstanceInfo(PAIRED_LIST_IDX);
    if (referenceListInfo == nullptr || pairedListInfo == nullptr) {
        OP_LOGE(context, "%s or %s tensor-list metadata is null", referenceName, pairedName);
        return ge::GRAPH_FAILED;
    }

    uint64_t tensorCount = referenceListInfo->GetInstanceNum();
    uint64_t pairedCount = pairedListInfo->GetInstanceNum();
    if (pairedCount != tensorCount) {
        OP_LOGE(context, "%s and %s must contain the same number of tensors, but got %lu and %lu", referenceName,
                pairedName, tensorCount, pairedCount);
        return ge::GRAPH_FAILED;
    }

    for (uint64_t tensorIndex = 0; tensorIndex < tensorCount; ++tensorIndex) {
        auto referenceDesc = context->GetDynamicInputDesc(REFERENCE_LIST_IDX, tensorIndex);
        auto pairedDesc = context->GetDynamicInputDesc(PAIRED_LIST_IDX, tensorIndex);
        if (referenceDesc == nullptr || pairedDesc == nullptr) {
            OP_LOGE(context, "%s[%lu] or %s[%lu] descriptor is null", referenceName, tensorIndex, pairedName,
                    tensorIndex);
            return ge::GRAPH_FAILED;
        }
        if (referenceDesc->GetDataType() != pairedDesc->GetDataType()) {
            OP_LOGE(context, "%s[%lu] and %s[%lu] must have the same dtype, but got %d and %d", referenceName,
                    tensorIndex, pairedName, tensorIndex, static_cast<int32_t>(referenceDesc->GetDataType()),
                    static_cast<int32_t>(pairedDesc->GetDataType()));
            return ge::GRAPH_FAILED;
        }

        auto referenceShape = context->GetDynamicInputShape(REFERENCE_LIST_IDX, tensorIndex);
        auto pairedShape = context->GetDynamicInputShape(PAIRED_LIST_IDX, tensorIndex);
        if (referenceShape == nullptr || pairedShape == nullptr) {
            OP_LOGE(context, "%s[%lu] or %s[%lu] shape is null", referenceName, tensorIndex, pairedName, tensorIndex);
            return ge::GRAPH_FAILED;
        }
        if (referenceShape->GetStorageShape() != pairedShape->GetStorageShape()) {
            OP_LOGE(context, "%s[%lu] and %s[%lu] must have the same storage shape", referenceName, tensorIndex,
                    pairedName, tensorIndex);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

inline bool IsFloatFamily(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT16 || dtype == ge::DT_FLOAT || dtype == ge::DT_BF16;
}

} // namespace ForeachFlatRegbaseValidation
} // namespace optiling

#endif // FOREACH_FLAT_REGBASE_VALIDATOR_H
