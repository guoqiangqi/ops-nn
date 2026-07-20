/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sparse_tensor.h"

#include <algorithm>

#include "cpu_types.h"

namespace aicpu {
uint32_t SparseTensor::CreateSparseTensor(Tensor* ix, Tensor* tensorvals, std::vector<int64_t> shape,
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

uint32_t SparseTensor::IndicesValid(CpuKernelContext& ctx) const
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

bool SparseTensor::ValidateToDense(const Tensor* out) const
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
