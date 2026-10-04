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

#include <cstdint>
#include <limits>
#include <vector>

#include "aclnn_common.h"

namespace cann_ops_nn {
namespace matmul {
namespace {
constexpr int64_t MATRIX_DIM_NUM = 2;
constexpr int64_t VECTOR_DIM_NUM = 1;
constexpr int64_t MAX_DIM_SIZE = std::numeric_limits<uint32_t>::max();

void CheckGemvSigmoidInputs(const at::Tensor& x, const at::Tensor& weight)
{
    TORCH_CHECK(x.defined() && weight.defined(), "x and weight must be defined");
    TORCH_CHECK(x.device().type() == at::kPrivateUse1, "x must be on NPU device, but got ", x.device());
    TORCH_CHECK(weight.device() == x.device(), "x and weight must be on the same NPU device, but got ", x.device(),
                " and ", weight.device());
    TORCH_CHECK(x.layout() == at::kStrided && weight.layout() == at::kStrided, "x and weight must have strided layout");
    TORCH_CHECK(x.dim() == MATRIX_DIM_NUM, "x must be 2-dimensional [N, K], but got ", x.dim());
    TORCH_CHECK(weight.dim() == VECTOR_DIM_NUM, "weight must be 1-dimensional [K], but got ", weight.dim());
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must have bfloat16 dtype, but got ", x.scalar_type());
    TORCH_CHECK(weight.scalar_type() == at::kBFloat16, "weight must have bfloat16 dtype, but got ",
                weight.scalar_type());
    TORCH_CHECK(x.size(1) == weight.size(0), "x and weight K dimensions must match, but got ", x.size(1), " and ",
                weight.size(0));
    TORCH_CHECK(x.size(0) <= MAX_DIM_SIZE && x.size(1) <= MAX_DIM_SIZE,
                "x dimensions must not exceed UINT32_MAX, but got ", x.sizes());
}
} // namespace

at::Tensor gemv_sigmoid(const at::Tensor& x, const at::Tensor& weight)
{
    // Validate before allocating the output; ACLNN handles non-contiguous and empty inputs.
    CheckGemvSigmoidInputs(x, weight);
    const c10::OptionalDeviceGuard device_guard(x.device());
    const std::vector<int64_t> output_shape = {x.size(0)};
    at::Tensor out = at_npu::native::OpPreparation::apply_tensor_without_format(output_shape,
                                                                                x.options().dtype(at::kFloat));
    ACLNN_CMD(aclnnGemvSigmoid, x, weight, out);
    return out;
}

} // namespace matmul
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("gemv_sigmoid", &cann_ops_nn::matmul::gemv_sigmoid, "GemvSigmoid on NPU");
}
