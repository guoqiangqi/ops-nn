/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include "aclnnop/aclnn_scatter_add_bwd.h"
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace index {
namespace {
constexpr int64_t kYgradDim = 2;
constexpr int64_t kXDim = 2;
constexpr int64_t kSDim = 1;
constexpr int64_t kIndicesDim = 1;

void CheckNpuTensor(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(tensor.device().type() == at::kPrivateUse1, name, " must be on NPU device, but got ", tensor.device());
}

void CheckInputs(const at::Tensor& y_grad, const at::Tensor& x, const at::Tensor& s, const at::Tensor& indices)
{
    CheckNpuTensor(y_grad, "y_grad");
    CheckNpuTensor(x, "x");
    CheckNpuTensor(s, "s");
    CheckNpuTensor(indices, "indices");

    TORCH_CHECK(y_grad.is_contiguous(), "y_grad must be contiguous");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(s.is_contiguous(), "s must be contiguous");
    TORCH_CHECK(indices.is_contiguous(), "indices must be contiguous");

    TORCH_CHECK(y_grad.dim() == kYgradDim, "y_grad must be 2-dimensional, but got ", y_grad.dim(), "-d");
    TORCH_CHECK(x.dim() == kXDim, "x must be 2-dimensional, but got ", x.dim(), "-d");
    TORCH_CHECK(s.dim() == kSDim, "s must be 1-dimensional, but got ", s.dim(), "-d");
    TORCH_CHECK(indices.dim() == kIndicesDim, "indices must be 1-dimensional, but got ", indices.dim(), "-d");

    const auto input_dtype = y_grad.scalar_type();
    TORCH_CHECK(input_dtype == at::kHalf || input_dtype == at::kBFloat16,
                "y_grad dtype must be float16 or bfloat16, but got ", input_dtype);
    TORCH_CHECK(x.scalar_type() == input_dtype, "x dtype must match y_grad dtype: ", input_dtype, " vs ",
                x.scalar_type());
    TORCH_CHECK(s.scalar_type() == input_dtype, "s dtype must match y_grad dtype: ", input_dtype, " vs ",
                s.scalar_type());
    TORCH_CHECK(indices.scalar_type() == at::kInt, "indices dtype must be int32, but got ", indices.scalar_type());

    TORCH_CHECK(y_grad.size(1) == x.size(1), "y_grad and x must share hidden dim: ", y_grad.size(1), " vs ", x.size(1));
    TORCH_CHECK(x.size(0) == s.size(0) && x.size(0) == indices.size(0),
                "x, s and indices must share row count: ", x.size(0), " vs ", s.size(0), " vs ", indices.size(0));
}
} // namespace

std::tuple<at::Tensor, at::Tensor> scatter_add_bwd(const at::Tensor& y_grad, const at::Tensor& x, const at::Tensor& s,
                                                   const at::Tensor& indices)
{
    CheckInputs(y_grad, x, s, indices);

    at::Tensor x_grad = at::empty_like(x);
    at::Tensor s_grad = at::empty_like(s);

    ACLNN_CMD(aclnnScatterAddBwd, y_grad, x, s, indices, x_grad, s_grad);

    return std::make_tuple(std::move(x_grad), std::move(s_grad));
}

} // namespace index
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("scatter_add_bwd", &cann_ops_nn::index::scatter_add_bwd, "ScatterAddBwd on NPU");
}
