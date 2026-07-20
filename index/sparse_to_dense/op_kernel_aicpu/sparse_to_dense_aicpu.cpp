/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sparse_to_dense_aicpu.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>

#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "unsupported/Eigen/CXX11/Tensor"
#include "utils/kernel_util.h"

namespace {
const char* const kSparseToDense = "SparseToDense";
constexpr uint32_t kInputNum = 4;
constexpr uint32_t kOutputNum = 1;
constexpr uint32_t kIndicesIndex = 0;
constexpr uint32_t kOutputShapeIndex = 1;
constexpr uint32_t kValuesIndex = 2;
constexpr uint32_t kDefaultValueIndex = 3;
constexpr uint32_t kOutputIndex = 0;
constexpr int32_t kMaxIndicesRank = 2;

bool IsIndexType(aicpu::DataType dtype) { return dtype == aicpu::DT_INT32 || dtype == aicpu::DT_INT64; }

bool IsValueType(aicpu::DataType dtype)
{
    return dtype == aicpu::DT_INT8 || dtype == aicpu::DT_UINT8 || dtype == aicpu::DT_INT16 ||
           dtype == aicpu::DT_UINT16 || dtype == aicpu::DT_INT32 || dtype == aicpu::DT_INT64 ||
           dtype == aicpu::DT_FLOAT16 || dtype == aicpu::DT_FLOAT || dtype == aicpu::DT_DOUBLE ||
           dtype == aicpu::DT_BOOL;
}

int64_t GetIndicesElementCount(const std::shared_ptr<aicpu::TensorShape>& indicesShape)
{
    return indicesShape->GetDims() > 0 ? indicesShape->GetDimSize(0) : 1;
}

int64_t GetIndicesDenseRank(const std::shared_ptr<aicpu::TensorShape>& indicesShape)
{
    return indicesShape->GetDims() > 1 ? indicesShape->GetDimSize(1) : 1;
}

template <typename ShapeT>
std::vector<int64_t> GetDenseShape(const aicpu::Tensor* shapeTensor)
{
    const auto* shapeData = reinterpret_cast<const ShapeT*>(shapeTensor->GetData());
    std::vector<int64_t> denseShape;
    denseShape.reserve(static_cast<size_t>(shapeTensor->NumElements()));
    for (int64_t i = 0; i < shapeTensor->NumElements(); ++i) {
        denseShape.push_back(static_cast<int64_t>(shapeData[i]));
    }
    return denseShape;
}
} // namespace

namespace aicpu {
KernelStatus SparseToDenseCpuKernel::CheckParam(CpuKernelContext& ctx) const
{
    if (NormalCheck(ctx, kInputNum, kOutputNum) != KERNEL_STATUS_OK) {
        return KERNEL_STATUS_PARAM_INVALID;
    }

    Tensor* indices = ctx.Input(kIndicesIndex);
    Tensor* outputShape = ctx.Input(kOutputShapeIndex);
    Tensor* values = ctx.Input(kValuesIndex);
    Tensor* defaultValue = ctx.Input(kDefaultValueIndex);
    Tensor* output = ctx.Output(kOutputIndex);
    if (indices == nullptr || outputShape == nullptr || values == nullptr || defaultValue == nullptr ||
        output == nullptr || indices->GetData() == nullptr || outputShape->GetData() == nullptr ||
        values->GetData() == nullptr || defaultValue->GetData() == nullptr || output->GetData() == nullptr) {
        KERNEL_LOG_ERROR("SparseToDense got null input or output.");
        return KERNEL_STATUS_PARAM_INVALID;
    }

    auto indicesShape = indices->GetTensorShape();
    auto outputShapeShape = outputShape->GetTensorShape();
    auto valuesShape = values->GetTensorShape();
    auto defaultValueShape = defaultValue->GetTensorShape();
    auto yShape = output->GetTensorShape();
    if (indicesShape == nullptr || outputShapeShape == nullptr || valuesShape == nullptr ||
        defaultValueShape == nullptr || yShape == nullptr) {
        KERNEL_LOG_ERROR("SparseToDense got null tensor shape.");
        return KERNEL_STATUS_PARAM_INVALID;
    }

    if (indicesShape->GetDims() > kMaxIndicesRank) {
        KERNEL_LOG_ERROR("indices should be a scalar, vector, or matrix, got rank [%d].", indicesShape->GetDims());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const int64_t elemCount = GetIndicesElementCount(indicesShape);
    const int64_t denseRank = GetIndicesDenseRank(indicesShape);
    if (denseRank <= 0 || elemCount < 0) {
        KERNEL_LOG_ERROR("indices shape is invalid.");
        return KERNEL_STATUS_PARAM_INVALID;
    }

    if (outputShapeShape->GetDims() != 1 || outputShape->NumElements() != denseRank) {
        KERNEL_LOG_ERROR("output_shape must be a vector with [%ld] elements.", denseRank);
        return KERNEL_STATUS_PARAM_INVALID;
    }

    if (!IsIndexType(indices->GetDataType()) || !IsIndexType(outputShape->GetDataType())) {
        KERNEL_LOG_ERROR("indices and output_shape only support int32 or int64.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (!IsValueType(values->GetDataType()) || values->GetDataType() != defaultValue->GetDataType() ||
        values->GetDataType() != output->GetDataType()) {
        KERNEL_LOG_ERROR("values, default_value and y must use the same supported dtype.");
        return KERNEL_STATUS_PARAM_INVALID;
    }

    const int32_t valuesRank = valuesShape->GetDims();
    if (valuesRank != 0 && valuesRank != 1) {
        KERNEL_LOG_ERROR("values should be a scalar or vector, got rank [%d].", valuesRank);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (valuesRank == 1 && values->NumElements() != elemCount) {
        KERNEL_LOG_ERROR("values has [%ld] elements, should be [%ld].", values->NumElements(), elemCount);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (defaultValueShape->GetDims() != 0 || defaultValue->NumElements() != 1) {
        KERNEL_LOG_ERROR("default_value should be a scalar.");
        return KERNEL_STATUS_PARAM_INVALID;
    }

    AttrValue* validateIndices = ctx.GetAttr("validate_indices");
    if (validateIndices == nullptr) {
        KERNEL_LOG_ERROR("get attr validate_indices failed.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}

template <typename IndexT, typename ValueT>
uint32_t SparseToDenseCpuKernel::SparseToDenseCompute(CpuKernelContext& ctx, Tensor* indices, Tensor* values,
                                                      Tensor* defaultValue, Tensor* output,
                                                      const std::vector<int64_t>& denseShape) const
{
    const auto* indicesData = reinterpret_cast<const IndexT*>(indices->GetData());
    const auto* valuesData = reinterpret_cast<const ValueT*>(values->GetData());
    const auto* defaultData = reinterpret_cast<const ValueT*>(defaultValue->GetData());
    auto* outputData = reinterpret_cast<ValueT*>(output->GetData());
    auto indicesShape = indices->GetTensorShape();
    auto valuesShape = values->GetTensorShape();

    const int64_t elemCount = GetIndicesElementCount(indicesShape);
    const int64_t denseRank = GetIndicesDenseRank(indicesShape);
    int64_t outputSize = 1;
    for (int64_t dim : denseShape) {
        if (dim < 0 || (dim != 0 && outputSize > std::numeric_limits<int64_t>::max() / dim)) {
            KERNEL_LOG_ERROR("output_shape contains invalid dim [%ld].", dim);
            return KERNEL_STATUS_PARAM_INVALID;
        }
        outputSize *= dim;
    }
    if (output->NumElements() != outputSize || output->GetTensorShape()->GetDims() != denseRank) {
        KERNEL_LOG_ERROR("output tensor shape does not match output_shape.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    for (int64_t i = 0; i < denseRank; ++i) {
        if (output->GetTensorShape()->GetDimSize(static_cast<int32_t>(i)) != denseShape[static_cast<size_t>(i)]) {
            KERNEL_LOG_ERROR("output tensor dim [%ld] does not match output_shape.", i);
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }

    std::fill(outputData, outputData + outputSize, defaultData[0]);
    std::vector<int64_t> strides(static_cast<size_t>(denseRank), 1);
    for (int64_t i = denseRank - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * denseShape[static_cast<size_t>(i + 1)];
    }

    const bool validateIndices = ctx.GetAttr("validate_indices")->GetBool();
    const bool valuesScalar = valuesShape->GetDims() == 0;
    for (int64_t n = 0; n < elemCount; ++n) {
        int64_t offset = 0;
        bool repeated = false;
        bool increasing = false;
        for (int64_t d = 0; d < denseRank; ++d) {
            const IndexT current = indicesData[n * denseRank + d];
            if (current < 0 || static_cast<int64_t>(current) >= denseShape[static_cast<size_t>(d)]) {
                KERNEL_LOG_ERROR("indices is out of bounds.");
                return KERNEL_STATUS_PARAM_INVALID;
            }
            if (validateIndices && n > 0) {
                const IndexT previous = indicesData[(n - 1) * denseRank + d];
                if (current > previous && !increasing) {
                    increasing = true;
                }
                if (current != previous) {
                    repeated = false;
                } else if (d == 0) {
                    repeated = true;
                }
                if (!increasing && current < previous) {
                    KERNEL_LOG_ERROR("indices is out of order.");
                    return KERNEL_STATUS_PARAM_INVALID;
                }
            }
            offset += static_cast<int64_t>(current) * strides[static_cast<size_t>(d)];
        }
        if (validateIndices && n > 0 && repeated && !increasing) {
            KERNEL_LOG_ERROR("indices is repeated.");
            return KERNEL_STATUS_PARAM_INVALID;
        }
        outputData[offset] = valuesData[valuesScalar ? 0 : n];
    }
    return KERNEL_STATUS_OK;
}

uint32_t SparseToDenseCpuKernel::Compute(CpuKernelContext& ctx)
{
    if (this->CheckParam(ctx) != KERNEL_STATUS_OK) {
        return KERNEL_STATUS_PARAM_INVALID;
    }

    Tensor* indices = ctx.Input(kIndicesIndex);
    Tensor* outputShape = ctx.Input(kOutputShapeIndex);
    Tensor* values = ctx.Input(kValuesIndex);
    Tensor* defaultValue = ctx.Input(kDefaultValueIndex);
    Tensor* output = ctx.Output(kOutputIndex);
    std::vector<int64_t> denseShape = outputShape->GetDataType() == DT_INT32 ? GetDenseShape<int32_t>(outputShape) :
                                                                               GetDenseShape<int64_t>(outputShape);

#define SPARSE_TO_DENSE_COMPUTE_CASE(DTYPE, TYPE)                                                               \
    case (DTYPE): {                                                                                             \
        if (indices->GetDataType() == DT_INT32) {                                                               \
            return SparseToDenseCompute<int32_t, TYPE>(ctx, indices, values, defaultValue, output, denseShape); \
        }                                                                                                       \
        return SparseToDenseCompute<int64_t, TYPE>(ctx, indices, values, defaultValue, output, denseShape);     \
    }

    switch (values->GetDataType()) {
        SPARSE_TO_DENSE_COMPUTE_CASE(DT_INT8, int8_t)
        SPARSE_TO_DENSE_COMPUTE_CASE(DT_UINT8, uint8_t)
        SPARSE_TO_DENSE_COMPUTE_CASE(DT_INT16, int16_t)
        SPARSE_TO_DENSE_COMPUTE_CASE(DT_UINT16, uint16_t)
        SPARSE_TO_DENSE_COMPUTE_CASE(DT_INT32, int32_t)
        SPARSE_TO_DENSE_COMPUTE_CASE(DT_INT64, int64_t)
        SPARSE_TO_DENSE_COMPUTE_CASE(DT_FLOAT16, Eigen::half)
        SPARSE_TO_DENSE_COMPUTE_CASE(DT_FLOAT, float)
        SPARSE_TO_DENSE_COMPUTE_CASE(DT_DOUBLE, double)
        SPARSE_TO_DENSE_COMPUTE_CASE(DT_BOOL, bool)
        default:
            KERNEL_LOG_ERROR("SparseToDense does not support dtype [%d].", values->GetDataType());
            return KERNEL_STATUS_PARAM_INVALID;
    }
#undef SPARSE_TO_DENSE_COMPUTE_CASE
}

REGISTER_CPU_KERNEL(kSparseToDense, SparseToDenseCpuKernel);
} // namespace aicpu
