/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BUILT_IN_OP_KERNEL_AICPU_SPARSE_TENSOR_H_
#define OPS_BUILT_IN_OP_KERNEL_AICPU_SPARSE_TENSOR_H_

#include <algorithm>
#include <memory>
#include <vector>

#include "cpu_kernel_utils.h"
#include "cpu_tensor.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace aicpu {
class SparseTensor {
public:
    SparseTensor() : dims_(0), valuesScalar_(false) {}
    ~SparseTensor() = default;

    uint32_t CreateSparseTensor(Tensor* ix, Tensor* tensorvals, std::vector<int64_t> shape, std::vector<int64_t> order);
    uint32_t IndicesValid(CpuKernelContext& ctx) const;
    bool ValidateToDense(const Tensor* out) const;

    template <typename T>
    uint32_t EigenTensorIndicesValidCheck(int64_t dimsSize) const
    {
        const auto ixT = ix_->matrix<T>();
        for (int64_t n = 1; n < dimsSize; ++n) {
            bool valid = true;
            bool different = false;
            bool increasing = true;
            for (int32_t di = 0; di < dims_; ++di) {
                if (ixT(n, di) < 0 || ixT(n, di) >= shape_[di]) {
                    valid = false;
                }
                int64_t diff = ixT(n, order_[di]) - ixT(n - 1, order_[di]);
                if (diff > 0) {
                    different = true;
                }
                if (!different && diff < 0) {
                    increasing = false;
                }
            }
            if (!valid) {
                KERNEL_LOG_ERROR("Indices is out of bounds, index=%ld.", n);
                return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
            }
            if (!increasing) {
                KERNEL_LOG_ERROR("indices is out of order, index=%ld.", n);
                return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
            }
            if (!different) {
                KERNEL_LOG_ERROR("indices is repeated, index=%ld.", n);
                return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
            }
        }
        return static_cast<uint32_t>(KERNEL_STATUS_OK);
    }

    template <typename T>
    uint32_t EigenTensorIndicesValidParaCheck(const CpuKernelContext& ctx, int64_t dimsSize) const
    {
        uint32_t minCoreNum = 1;
        int64_t maxCoreNum = std::max(minCoreNum, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);
        uint32_t result = static_cast<uint32_t>(KERNEL_STATUS_OK);
        (void)aicpu::CpuKernelUtils::ParallelFor(
            ctx, dimsSize, dimsSize / maxCoreNum, [&](std::int64_t begin, std::int64_t end) {
                int64_t start = begin;
                if (begin == 0) {
                    start = begin + 1;
                }
                const auto ixT = ix_->matrix<T>();
                for (int64_t n = start; n < end; ++n) {
                    bool valid = true;
                    bool different = false;
                    bool increasing = true;
                    for (int32_t di = 0; di < dims_; ++di) {
                        if (ixT(n, di) < 0 || ixT(n, di) >= shape_[di]) {
                            valid = false;
                        }
                        int64_t diff = ixT(n, order_[di]) - ixT(n - 1, order_[di]);
                        if (diff > 0) {
                            different = true;
                        }
                        if (!different && diff < 0) {
                            increasing = false;
                        }
                    }
                    if (!valid) {
                        KERNEL_LOG_ERROR("Indices is out of bounds, index=%ld.", n);
                        result = static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
                        return;
                    }
                    if (!increasing) {
                        KERNEL_LOG_ERROR("indices is out of order, index=%ld.", n);
                        result = static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
                        return;
                    }
                    if (!different) {
                        KERNEL_LOG_ERROR("indices is repeated, index=%ld.", n);
                        result = static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
                        return;
                    }
                }
            });
        return result;
    }

    template <typename T>
    uint32_t EigenTensorIndicesValid(const CpuKernelContext& ctx) const
    {
        const auto ixT = ix_->matrix<T>();
        int64_t dimsSize = (ix_->GetTensor()->GetTensorShape()->GetDims() == 0) ?
                               1 :
                               ix_->GetTensor()->GetTensorShape()->GetDimSize(0);
        if (dimsSize > 0) {
            for (int32_t di = 0; di < dims_; ++di) {
                if ((ixT(0, di) < 0) || (ixT(0, di) >= shape_[di])) {
                    KERNEL_LOG_ERROR("Indices is out of bounds, index=0.");
                    return KERNEL_STATUS_PARAM_INVALID;
                }
            }
        }
        const int64_t paralledDataSize = 16 * 1024;
        if (dimsSize < paralledDataSize) {
            return EigenTensorIndicesValidCheck<T>(dimsSize);
        }
        return EigenTensorIndicesValidParaCheck<T>(ctx, dimsSize);
    }

    template <typename IndiceT, typename ValueT>
    uint32_t ToDenseParallel(const CpuKernelContext& ctx, Tensor* output)
    {
        EigenTensor outputEigenTensor(output, output->GetData());
        auto outputT = outputEigenTensor.flat<ValueT>();
        std::vector<int64_t> strides(dims_);
        auto ixT = ix_->matrix<IndiceT>();
        const auto& outShape = output->GetTensorShape();
        if (dims_ > 0) {
            strides[dims_ - 1] = 1;
        }
        for (int32_t d = dims_ - 2; d >= 0; --d) {
            strides[d] = strides[d + 1] * outShape->GetDimSize(d + 1);
        }
        auto valsT = vals_->vec<ValueT>();
        int64_t sparseSize = (ix_->GetTensor()->GetTensorShape()->GetDims() == 0) ?
                                 1 :
                                 ix_->GetTensor()->GetTensorShape()->GetDimSize(0);
        uint32_t minCoreNum = 1;
        int64_t maxCoreNum = std::max(minCoreNum, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);
        uint32_t result = static_cast<uint32_t>(KERNEL_STATUS_OK);
        auto parallelProc = [&](std::int64_t begin, std::int64_t end) {
            for (int64_t n = begin; n < end; ++n) {
                bool invalidDims = false;
                int64_t ix = 0;
                for (int d = 0; d < dims_; ++d) {
                    const int64_t ixND = ixT(n, d);
                    if (ixND > outShape->GetDimSize(d)) {
                        invalidDims = true;
                    }
                    ix += strides[d] * ixND;
                }
                if (invalidDims) {
                    result = static_cast<uint32_t>(KERNEL_STATUS_INNER_ERROR);
                    KERNEL_LOG_ERROR("Sparse to dense got invalid dims.");
                    return;
                }
                outputT(ix) = valsT(valuesScalar_ ? 0 : n);
            }
            return;
        };
        KERNEL_HANDLE_ERROR(aicpu::CpuKernelUtils::ParallelFor(ctx, sparseSize, sparseSize / maxCoreNum, parallelProc),
                            "SparseToDense Compute failed.")
        return result;
    }

    template <typename IndiceT, typename ValueT>
    uint32_t ToDense(const CpuKernelContext& ctx, Tensor* output)
    {
        KERNEL_LOG_INFO("Start to execute ToDense.");
        if (output == nullptr || output->GetData() == nullptr) {
            KERNEL_LOG_ERROR("Output tensor is nullptr.");
            return KERNEL_STATUS_INNER_ERROR;
        }
        if (!ValidateToDense(output)) {
            KERNEL_LOG_ERROR("Validate to dense param failed.");
            return KERNEL_STATUS_INNER_ERROR;
        }
        auto valsT = vals_->vec<ValueT>();
        int64_t sparseSize = (ix_->GetTensor()->GetTensorShape()->GetDims() == 0) ?
                                 1 :
                                 ix_->GetTensor()->GetTensorShape()->GetDimSize(0);
        const int64_t paralledDataSize = 16 * 1024;
        if (sparseSize >= paralledDataSize) {
            return ToDenseParallel<IndiceT, ValueT>(ctx, output);
        }
        EigenTensor outputEigenTensor(output, output->GetData());
        auto outputT = outputEigenTensor.flat<ValueT>();
        auto ixT = ix_->matrix<IndiceT>();
        std::vector<int64_t> strides(dims_);
        const auto& outShape = output->GetTensorShape();
        if (dims_ > 0) {
            strides[dims_ - 1] = 1;
        }
        for (int32_t d = dims_ - 2; d >= 0; --d) {
            strides[d] = strides[d + 1] * outShape->GetDimSize(d + 1);
        }
        for (int64_t n = 0; n < sparseSize; ++n) {
            bool invalidDims = false;
            int64_t ix = 0;
            for (int d = 0; d < dims_; ++d) {
                const int64_t ixND = ixT(n, d);
                if (ixND > outShape->GetDimSize(d)) {
                    invalidDims = true;
                }
                ix += strides[d] * ixND;
            }
            if (invalidDims) {
                KERNEL_LOG_ERROR("Sparse to dense got invalid dims.");
                return KERNEL_STATUS_INNER_ERROR;
            }
            outputT(ix) = valsT(valuesScalar_ ? 0 : n);
        }
        return KERNEL_STATUS_OK;
    }

private:
    std::shared_ptr<EigenTensor> ix_;
    std::shared_ptr<EigenTensor> vals_;
    std::vector<int64_t> shape_;
    std::vector<int64_t> order_;
    int32_t dims_;
    bool valuesScalar_;
};

inline uint32_t SparseTensor::CreateSparseTensor(Tensor* ix, Tensor* tensorvals, std::vector<int64_t> shape,
                                                 std::vector<int64_t> order)
{
    KERNEL_LOG_INFO("Start to execute CreateSparseTensor.");
    if (ix == nullptr || ix->GetData() == nullptr) {
        KERNEL_LOG_ERROR("Ix is nullptr.");
        return KERNEL_STATUS_INNER_ERROR;
    }
    if (tensorvals == nullptr || tensorvals->GetData() == nullptr) {
        KERNEL_LOG_ERROR("Vals is nullptr.");
        return KERNEL_STATUS_INNER_ERROR;
    }

    if (ix->GetTensorShape()->GetDims() > 2) {
        KERNEL_LOG_ERROR("Index tensor dim size less than 2 or equal to 2, got size [%d] ",
                         ix->GetTensorShape()->GetDims());
        return KERNEL_STATUS_INNER_ERROR;
    }

    int64_t dims = (ix->GetTensorShape()->GetDims() == 0) ? 1 : ix->GetTensorShape()->GetDimSize(0);
    valuesScalar_ = tensorvals->GetTensorShape()->GetDims() == 0;
    int64_t valsDim0 = valuesScalar_ ? 1 : tensorvals->GetTensorShape()->GetDimSize(0);
    if (!valuesScalar_ && dims != valsDim0) {
        KERNEL_LOG_ERROR("Ix dim_size_0 [%ld] != tensorvals dim_size_0 [%ld]", dims, valsDim0);
        return KERNEL_STATUS_INNER_ERROR;
    }
    dims = ix->GetTensorShape()->GetDims() == 2 ? ix->GetTensorShape()->GetDimSize(1) : 1;
    int64_t orderSize = static_cast<int64_t>(order.size());
    int64_t shapeSize = static_cast<int64_t>(shape.size());
    if (orderSize != dims) {
        KERNEL_LOG_ERROR("order size [%ld] != dims [%ld]", orderSize, dims);
        return KERNEL_STATUS_INNER_ERROR;
    }
    if (shapeSize != dims) {
        KERNEL_LOG_ERROR("shape size [%ld] != dims [%ld]", shapeSize, dims);
        return KERNEL_STATUS_INNER_ERROR;
    }
    ix_ = std::make_shared<EigenTensor>(ix, ix->GetData());
    vals_ = std::make_shared<EigenTensor>(tensorvals, tensorvals->GetData());
    if (ix_ == nullptr || vals_ == nullptr) {
        KERNEL_LOG_ERROR("Indices or values creat eigen tensor failed.");
        return KERNEL_STATUS_INNER_ERROR;
    }

    shape_.assign(shape.begin(), shape.end());
    order_.assign(order.begin(), order.end());
    dims_ = static_cast<int32_t>(dims);
    KERNEL_LOG_INFO("Execute CreateSparseTensor end");
    return KERNEL_STATUS_OK;
}

inline uint32_t SparseTensor::IndicesValid(CpuKernelContext& ctx) const
{
    if (std::any_of(order_.begin(), order_.end(), [](int64_t ord) { return ord < 0; })) {
        KERNEL_LOG_ERROR("Order was not provided.");
        return KERNEL_STATUS_INNER_ERROR;
    }
    if (ix_->GetTensor()->GetDataType() == DT_INT32) {
        if (EigenTensorIndicesValid<int32_t>(ctx) != KERNEL_STATUS_OK) {
            KERNEL_LOG_ERROR("Indices valid failed.");
            return KERNEL_STATUS_PARAM_INVALID;
        }
    } else {
        if (EigenTensorIndicesValid<int64_t>(ctx) != KERNEL_STATUS_OK) {
            KERNEL_LOG_ERROR("Indices valid failed.");
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }
    return KERNEL_STATUS_OK;
}

inline bool SparseTensor::ValidateToDense(const Tensor* out) const
{
    KERNEL_LOG_INFO("Start execute ValidateToDense.");
    if (out->GetDataType() != vals_->GetTensor()->GetDataType()) {
        KERNEL_LOG_ERROR("Output data type must match vals, got out [%d], vals [%d].", out->GetDataType(),
                         vals_->GetTensor()->GetDataType());
        return false;
    }
    if (out->GetTensorShape()->GetDims() != dims_) {
        KERNEL_LOG_ERROR("Output dims must match idx, got output dims [%d], idx dims [%d].",
                         out->GetTensorShape()->GetDims(), dims_);
        return false;
    }
    const auto outShape = out->GetTensorShape();
    int32_t shapeSize = static_cast<int32_t>(shape_.size());
    if (shapeSize != outShape->GetDims()) {
        KERNEL_LOG_ERROR("output dims must match shape dims, got output dim [%d], shape dim [%d].", outShape->GetDims(),
                         shapeSize);
        return false;
    }
    for (size_t d = 0; d < shape_.size(); ++d) {
        if (shape_[d] > outShape->GetDimSize(static_cast<int32_t>(d))) {
            KERNEL_LOG_ERROR(
                "Valid output shape dims value falied, index [%zu], shape value [%ld], greater than output shape value "
                "[%ld].",
                d, shape_[d], outShape->GetDimSize(static_cast<int32_t>(d)));
            return false;
        }
    }
    KERNEL_LOG_INFO("Execute Validate dense end.");
    return true;
}
} // namespace aicpu

#endif // OPS_BUILT_IN_OP_KERNEL_AICPU_SPARSE_TENSOR_H_
