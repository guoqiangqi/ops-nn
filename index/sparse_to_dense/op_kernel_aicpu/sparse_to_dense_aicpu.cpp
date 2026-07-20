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
#include <numeric>

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "securec.h"
#include "status.h"
#include "unsupported/Eigen/CXX11/Tensor"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace aicpu {
const char* const SPARSETODENSE = "SparseToDense";
constexpr int64_t kParallelDataSize = 16 * 1024;
constexpr int64_t kCopyDataSize = 1024;
constexpr uint32_t kInput0 = 0;
constexpr uint32_t kInput1 = 1;
constexpr uint32_t kInput2 = 2;
constexpr uint32_t kInput3 = 3;
constexpr uint32_t kOutput0 = 0;
constexpr int32_t kRank = 2;

uint32_t SparseToDenseCpuKernel::SparseToDense(const CpuKernelContext& ctx, SparseTensor& st, const Tensor* indices,
                                               Tensor* output)
{
    KERNEL_LOG_INFO("Start to execute SparseToDense");
    if (indices == nullptr || output == nullptr) {
        KERNEL_LOG_ERROR("Indices or output tensor is nullptr.");
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }

    DataType dt = static_cast<DataType>(output->GetDataType());
    switch (dt) {
        case DT_INT8:
            return EigenSparseToDense<int8_t>(ctx, st, indices, output);
        case DT_UINT8:
            return EigenSparseToDense<uint8_t>(ctx, st, indices, output);
        case DT_INT16:
            return EigenSparseToDense<int16_t>(ctx, st, indices, output);
        case DT_UINT16:
            return EigenSparseToDense<uint16_t>(ctx, st, indices, output);
        case DT_INT32:
            return EigenSparseToDense<int32_t>(ctx, st, indices, output);
        case DT_INT64:
            return EigenSparseToDense<int64_t>(ctx, st, indices, output);
        case DT_FLOAT16:
            return EigenSparseToDense<Eigen::half>(ctx, st, indices, output);
        case DT_FLOAT:
            return EigenSparseToDense<float>(ctx, st, indices, output);
        case DT_BOOL:
            return EigenSparseToDense<bool>(ctx, st, indices, output);
        case DT_DOUBLE:
            return EigenSparseToDense<double>(ctx, st, indices, output);
        default:
            KERNEL_LOG_ERROR("Sparse to dense can't support this data type [%d].", static_cast<int32_t>(dt));
            return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
}

KernelStatus SparseToDenseCpuKernel::ValidParam(const CpuKernelContext& ctx)
{
    KERNEL_LOG_INFO("Start to execute ValidParam");
    Tensor* indicesTensor = ctx.Input(0);
    Tensor* shapeTensor = ctx.Input(1);
    Tensor* sparseValues = ctx.Input(2);
    Tensor* defaultValueTensor = ctx.Input(3);
    Tensor* outputTensor = ctx.Output(0);
    bool validNull = ((outputTensor == nullptr) || defaultValueTensor == nullptr || (sparseValues == nullptr) ||
                      (indicesTensor == nullptr) || (shapeTensor == nullptr));
    if (validNull) {
        KERNEL_LOG_ERROR("Got input or output param is nullptr.");
        return KERNEL_STATUS_PARAM_INVALID;
    }

    auto outputShape = shapeTensor->GetTensorShape();
    auto valuesShape = sparseValues->GetTensorShape();
    auto defaultValueShape = defaultValueTensor->GetTensorShape();
    auto indicesShape = indicesTensor->GetTensorShape();
    bool validShapeNull = ((defaultValueShape == nullptr) || valuesShape == nullptr || (outputShape == nullptr) ||
                           (indicesShape == nullptr));
    if (validShapeNull) {
        KERNEL_LOG_ERROR("Got input shape is nullptr.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (sparseValues->GetDataType() != defaultValueTensor->GetDataType()) {
        KERNEL_LOG_ERROR("Values dtype and default_value dtype must be same.");
        return KERNEL_STATUS_PARAM_INVALID;
    }

    if (indicesShape->GetDims() > kRank) {
        KERNEL_LOG_ERROR("Sparse_indices should be a scalar, vector, or matrix, got dim size [%d].",
                         indicesShape->GetDims());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const int64_t elemsNum = indicesShape->GetDims() > 0 ? indicesShape->GetDimSize(0) : 1;
    const int64_t dimsNum = indicesShape->GetDims() > 1 ? indicesShape->GetDimSize(1) : 1;

    if (outputShape->GetDims() != 1) {
        KERNEL_LOG_ERROR("Output_shape should be a vector, and got dim size [%d].", outputShape->GetDims());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (shapeTensor->NumElements() != dimsNum) {
        KERNEL_LOG_ERROR("Output_shape has incorrect number of elements [%ld], should be [%ld]",
                         shapeTensor->NumElements(), dimsNum);
        return KERNEL_STATUS_PARAM_INVALID;
    }

    DataType indiceType = indicesTensor->GetDataType();
    DataType outShapeType = shapeTensor->GetDataType();
    bool validIndiceType = ((indiceType != DT_INT32) && (indiceType != DT_INT64));
    bool validShapeType = ((outShapeType != DT_INT32) && (outShapeType != DT_INT64));
    if (validShapeType || validIndiceType) {
        KERNEL_LOG_ERROR("Valid indice or output shape data type failed, indiceType [%d], shapeType [%d].",
                         static_cast<int>(indiceType), static_cast<int>(outShapeType));
        return KERNEL_STATUS_PARAM_INVALID;
    }

    int32_t valuesDimsSize = valuesShape->GetDims();
    if ((valuesDimsSize != 0) && (valuesDimsSize != 1)) {
        KERNEL_LOG_ERROR("Values_shape should be a scalar or a vector, got dim size [%d].", valuesShape->GetDims());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if ((valuesDimsSize == 1) && (sparseValues->NumElements() != elemsNum)) {
        KERNEL_LOG_ERROR("Values_shape has incorrect number of elements [%ld], should be [%ld]",
                         sparseValues->NumElements(), elemsNum);
        return KERNEL_STATUS_PARAM_INVALID;
    }

    if (defaultValueShape->GetDims() != 0) {
        KERNEL_LOG_ERROR("Default_value should be a scalar, and got dim size [%d].", defaultValueShape->GetDims());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    KERNEL_LOG_INFO("Execute ValidParam end.");
    return KERNEL_STATUS_OK;
}

uint32_t SparseToDenseCpuKernel::ParallelSetDefaultValue(const CpuKernelContext& ctx, const Tensor* defaultValueTensor,
                                                         const Tensor* outputTensor, int64_t outputSize)
{
    auto typeSize = GetSizeByDataType(static_cast<DataType>(outputTensor->GetDataType()));
    char* defaultValueAddr = reinterpret_cast<char*>(defaultValueTensor->GetData());
    char* outputAddr = reinterpret_cast<char*>(outputTensor->GetData());
    uint32_t minCoreNum = 1;
    int64_t maxCoreNum = std::max(minCoreNum, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);
    auto defaultValue = [&](std::int64_t begin, std::int64_t end) {
        int64_t total = end - begin;
        int64_t remainder = total % kCopyDataSize;
        int64_t piece = total / kCopyDataSize;
        if (piece == 0) {
            for (int64_t index = begin; index < end; index++) {
                (void)memcpy_s(outputAddr + (index * typeSize), static_cast<size_t>(typeSize), defaultValueAddr,
                               static_cast<size_t>(typeSize));
            }
        } else {
            for (int64_t index = begin; index < begin + kCopyDataSize; index++) {
                (void)memcpy_s(outputAddr + (index * typeSize), static_cast<size_t>(typeSize), defaultValueAddr,
                               static_cast<size_t>(typeSize));
            }
            char* tempAddr = outputAddr + (begin * typeSize);
            size_t dataSize = static_cast<size_t>(typeSize * kCopyDataSize);
            for (int64_t loop = 1; loop < piece; loop++) {
                (void)memcpy_s(tempAddr + (loop * typeSize * kCopyDataSize), dataSize, tempAddr, dataSize);
            }
            char* tempAddr1 = outputAddr + (begin * typeSize) + (piece * typeSize * kCopyDataSize);
            for (int64_t loop1 = 0; loop1 < remainder; loop1++) {
                (void)memcpy_s(tempAddr1 + (loop1 * typeSize), static_cast<size_t>(typeSize), defaultValueAddr,
                               static_cast<size_t>(typeSize));
            }
        }
    };
    return CpuKernelUtils::ParallelFor(ctx, outputSize, outputSize / maxCoreNum, defaultValue);
}

uint32_t SparseToDenseCpuKernel::SetDefaultValue(const CpuKernelContext& ctx, const Tensor* defaultValueTensor,
                                                 const Tensor* outputTensor, int64_t outputSize)
{
    auto typeSize = GetSizeByDataType(static_cast<DataType>(outputTensor->GetDataType()));
    if (typeSize < 1) {
        KERNEL_LOG_ERROR("Don't support output tensor types");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    char* defaultValueAddr = reinterpret_cast<char*>(defaultValueTensor->GetData());
    char* outputAddr = reinterpret_cast<char*>(outputTensor->GetData());
    if (outputSize < kParallelDataSize) {
        int64_t remainder = outputSize % kCopyDataSize;
        int64_t piece = outputSize / kCopyDataSize;
        if (piece == 0) {
            for (int index = 0; index < outputSize; index++) {
                (void)memcpy_s(outputAddr + (index * typeSize), static_cast<size_t>(typeSize), defaultValueAddr,
                               static_cast<size_t>(typeSize));
            }
        } else {
            for (int index = 0; index < kCopyDataSize; index++) {
                (void)memcpy_s(outputAddr + (index * typeSize), static_cast<size_t>(typeSize), defaultValueAddr,
                               static_cast<size_t>(typeSize));
            }
            size_t dataSize = static_cast<size_t>(typeSize * kCopyDataSize);
            for (int loop = 1; loop < piece; loop++) {
                (void)memcpy_s(outputAddr + (loop * typeSize * kCopyDataSize), dataSize, outputAddr, dataSize);
            }
            char* tempAddr = outputAddr + (piece * typeSize * kCopyDataSize);
            for (int loop1 = 0; loop1 < remainder; loop1++) {
                (void)memcpy_s(tempAddr + (loop1 * typeSize), static_cast<size_t>(typeSize), defaultValueAddr,
                               static_cast<size_t>(typeSize));
            }
        }
        return KERNEL_STATUS_OK;
    }
    return ParallelSetDefaultValue(ctx, defaultValueTensor, outputTensor, outputSize);
}

uint32_t SparseToDenseCpuKernel::Compute(CpuKernelContext& ctx)
{
    if (ValidParam(ctx) != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("Valid sparse to dense param error.");
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    Tensor* indicesTensor = ctx.Input(kInput0);
    KERNEL_CHECK_NULLPTR(indicesTensor, static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID), "Indices_tensor is null")
    Tensor* shapeTensor = ctx.Input(kInput1);
    KERNEL_CHECK_NULLPTR(shapeTensor, static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID), "Shape_tensor is null")
    Tensor* sparseValues = ctx.Input(kInput2);
    KERNEL_CHECK_NULLPTR(sparseValues, static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID), "Sparse_values is null")
    Tensor* defaultValueTensor = ctx.Input(kInput3);
    KERNEL_CHECK_NULLPTR(defaultValueTensor, static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID),
                         "Default_value_tensor is null")
    Tensor* outputTensor = ctx.Output(kOutput0);
    KERNEL_CHECK_NULLPTR(outputTensor, static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID), "Output_tensor is null")

    auto outputShape = shapeTensor->GetTensorShape();
    std::vector<int64_t> denseShape;
    std::vector<int64_t> order;
    int64_t outputSize = 1;
    size_t outputZeroDimSize = static_cast<size_t>(outputShape->GetDimSize(0));
    for (size_t index = 0; index < outputZeroDimSize; ++index) {
        if (shapeTensor->GetDataType() == DT_INT32) {
            int32_t* tempDim = reinterpret_cast<int32_t*>(shapeTensor->GetData());
            denseShape.emplace_back(static_cast<int64_t>(tempDim[index]));
        } else {
            int64_t* tempDim = reinterpret_cast<int64_t*>(shapeTensor->GetData());
            denseShape.emplace_back(tempDim[index]);
        }
        if (denseShape[index] < 0) {
            KERNEL_LOG_ERROR("Output_shape value [%ld] is invalid.", denseShape[index]);
            return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
        }
        order.push_back(denseShape[index]);
        outputSize *= denseShape[index];
    }

    std::iota(order.begin(), order.end(), 0);

    SparseTensor st;
    if (st.CreateSparseTensor(indicesTensor, sparseValues, denseShape, order) !=
        static_cast<uint32_t>(KERNEL_STATUS_OK)) {
        KERNEL_LOG_ERROR("Create sparse tensor failed.");
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    AttrValue* validateIndices = ctx.GetAttr("validate_indices");
    if (validateIndices == nullptr) {
        KERNEL_LOG_ERROR("Get attr:validate_indices failed.");
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    if (validateIndices->GetBool()) {
        if (st.IndicesValid(ctx) != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
            KERNEL_LOG_ERROR("Indices is invalid.");
            return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
        }
    }

    if (SetDefaultValue(ctx, defaultValueTensor, outputTensor, outputSize) != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
        KERNEL_LOG_ERROR("Sparse_to_dense set default value failed.");
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }

    if (SparseToDense(ctx, st, indicesTensor, outputTensor) != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
        KERNEL_LOG_ERROR("Sparse_to_dense excute failed.");
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

REGISTER_CPU_KERNEL(SPARSETODENSE, SparseToDenseCpuKernel);
} // namespace aicpu
