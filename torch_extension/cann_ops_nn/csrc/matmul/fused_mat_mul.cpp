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
#include "aclnnop/aclnn_fused_matmul.h"
#include "../common/aclnn_common.h"

namespace cann_ops_nn {
namespace matmul {

at::Tensor fused_mat_mul(
    const at::Tensor& x1, const at::Tensor& x2, const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& x3, const std::string& fused_op_type, int64_t cube_math_type = 0)
{
    TORCH_CHECK(x1.device().type() == at::kPrivateUse1, "x1 must be on NPU device");
    TORCH_CHECK(x2.device().type() == at::kPrivateUse1, "x2 must be on NPU device");

    TORCH_CHECK(x1.dim() >= 2 && x1.dim() <= 6, "x1 must be 2-6 dimensional");
    TORCH_CHECK(x2.dim() >= 2 && x2.dim() <= 6, "x2 must be 2-6 dimensional");
    TORCH_CHECK(
        x1.size(-1) == x2.size(-2), "x1 and x2 dimensions must match for matmul: ", x1.size(-1), " vs ", x2.size(-2));

    auto output_dtype = x1.scalar_type();
    TORCH_CHECK(
        output_dtype == at::kHalf || output_dtype == at::kBFloat16 || output_dtype == at::kFloat,
        "Unsupported dtype: ", output_dtype);

    std::vector<int64_t> output_shape;
    if (x1.dim() == 2 && x2.dim() == 2) {
        output_shape = {x1.size(0), x2.size(1)};
    } else if (x1.dim() >= 2 && x2.dim() >= 2) {
        auto x1_batch = x1.sizes().vec();
        x1_batch.pop_back();
        x1_batch.pop_back();
        auto x2_batch = x2.sizes().vec();
        x2_batch.pop_back();
        x2_batch.pop_back();
        auto batch_shape = at::infer_size(x1_batch, x2_batch);
        batch_shape.push_back(x1.size(-2));
        batch_shape.push_back(x2.size(-1));
        output_shape = batch_shape;
    }

    at::Tensor y = at::empty(output_shape, at::TensorOptions().dtype(output_dtype).device(at::kPrivateUse1));

    const char* fused_op_ptr = fused_op_type.c_str();
    TORCH_CHECK(
        cube_math_type == 0 || cube_math_type == 1 || cube_math_type == 3,
        "Invalid cube_math_type: ", cube_math_type, ". Valid values: 0, 1, 3");

    int8_t cube_math_type_i8 = static_cast<int8_t>(cube_math_type);

    ACLNN_CMD(aclnnFusedMatmul, x1, x2, bias, x3, fused_op_ptr, cube_math_type_i8, y);

    return y;
}

} // namespace matmul
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("fused_mat_mul", &cann_ops_nn::matmul::fused_mat_mul, "FusedMatmul operator on NPU");
}