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
    if (shape.GetDimNum() > MAX_DIM_NUM) {
        OP_LOGE(context, "%s[%u] supports at most %d dimensions", valueName, tensorIndex, MAX_DIM_NUM);
        return ge::GRAPH_FAILED;
    }
    for (size_t dimIndex = 0; dimIndex < shape.GetDimNum(); ++dimIndex) {
        if (shape.GetDim(dimIndex) < 0) {
            OP_LOGE(context, "%s[%u] contains a negative dimension", valueName, tensorIndex);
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
        OP_LOGE(context, "tensor-list size must be in [1, %u], but got %lu", FOREACH_FLAT_MAX_TENSOR_COUNT,
                tensorCount);
        return ge::GRAPH_FAILED;
    }

    for (uint32_t flow = 1; flow < INPUT_FLOW_COUNT; ++flow) {
        auto listInfo = computeNodeInfo->GetInputInstanceInfo(listInputIndex + flow);
        if (listInfo == nullptr || listInfo->GetInstanceNum() != tensorCount) {
            OP_LOGE(context, "all tensor-list inputs must have the same list size");
            return ge::GRAPH_FAILED;
        }
    }
    if (context->GetComputeNodeOutputNum() != tensorCount) {
        OP_LOGE(context, "input and output tensor lists must have the same list size");
        return ge::GRAPH_FAILED;
    }

    ge::DataType listDtype = ge::DT_UNDEFINED;
    int64_t totalElements = 0;
    for (uint32_t tensorIndex = 0; tensorIndex < tensorCount; ++tensorIndex) {
        auto firstDesc = context->GetDynamicInputDesc(listInputIndex, tensorIndex);
        auto firstShape = context->GetDynamicInputShape(listInputIndex, tensorIndex);
        if (firstDesc == nullptr || firstShape == nullptr) {
            OP_LOGE(context, "x[%u] descriptor or shape is null", tensorIndex);
            return ge::GRAPH_FAILED;
        }

        ge::DataType currentDtype = firstDesc->GetDataType();
        if (!acceptsDtype(currentDtype)) {
            OP_LOGE(context, "x[%u] has an unsupported dtype", tensorIndex);
            return ge::GRAPH_FAILED;
        }
        if (listDtype == ge::DT_UNDEFINED) {
            listDtype = currentDtype;
        } else if (currentDtype != listDtype) {
            OP_LOGE(context, "all tensors in a tensor list must have the same dtype");
            return ge::GRAPH_FAILED;
        }

        const gert::Shape& storageShape = firstShape->GetStorageShape();
        if (ValidateShape(context, storageShape, "x", tensorIndex) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        int64_t dataCount = storageShape.GetShapeSize();
        if (dataCount < 0 || totalElements > std::numeric_limits<int64_t>::max() - dataCount) {
            OP_LOGE(context, "invalid or overflowing tensor-list element count");
            return ge::GRAPH_FAILED;
        }
        totalElements += dataCount;

        for (uint32_t flow = 1; flow < INPUT_FLOW_COUNT; ++flow) {
            auto inputDesc = context->GetDynamicInputDesc(listInputIndex + flow, tensorIndex);
            auto inputShape = context->GetDynamicInputShape(listInputIndex + flow, tensorIndex);
            if (inputDesc == nullptr || inputShape == nullptr || inputDesc->GetDataType() != listDtype ||
                inputShape->GetStorageShape() != storageShape) {
                OP_LOGE(context, "same-position input tensors must have identical dtype and storage shape");
                return ge::GRAPH_FAILED;
            }
        }

        auto outputDesc = context->GetOutputDesc(tensorIndex);
        auto outputShape = context->GetOutputShape(tensorIndex);
        if (outputDesc == nullptr || outputShape == nullptr || outputDesc->GetDataType() != listDtype) {
            OP_LOGE(context, "same-position output must match the first input dtype");
            return ge::GRAPH_FAILED;
        }
        const gert::Shape& outputStorageShape = outputShape->GetStorageShape();
        if (ValidateShape(context, outputStorageShape, "y", tensorIndex) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        // Match the Membase contract: the output storage may be represented differently
        // (notably scalar () versus (1,)), but it must have enough flat capacity for x.
        if (outputStorageShape.GetShapeSize() < dataCount) {
            OP_LOGE(context, "y[%u] storage must contain at least as many elements as x[%u]", tensorIndex, tensorIndex);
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
