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
#include "aclnnop/aclnn_matmul.h"
#include "../common/aclnn_common.h"

namespace cann_ops_nn {
namespace matmul {

at::Tensor mat_mul_v3(const at::Tensor& self, const at::Tensor& mat2, int64_t cube_math_type = 0)
{
    TORCH_CHECK(self.device().type() == at::kPrivateUse1, "self must be on NPU device");
    TORCH_CHECK(mat2.device().type() == at::kPrivateUse1, "mat2 must be on NPU device");

    TORCH_CHECK(self.dim() >= 1 && self.dim() <= 6, "self must be 1-6 dimensional, but got ", self.dim());
    TORCH_CHECK(mat2.dim() >= 1 && mat2.dim() <= 6, "mat2 must be 1-6 dimensional, but got ", mat2.dim());

    auto output_dtype = self.scalar_type();
    TORCH_CHECK(
        output_dtype == at::kHalf || output_dtype == at::kBFloat16 || output_dtype == at::kFloat,
        "Unsupported dtype: ", output_dtype);
    TORCH_CHECK(
        mat2.scalar_type() == output_dtype, "self and mat2 must have the same dtype: ", output_dtype, " vs ",
        mat2.scalar_type());

    if (self.dim() >= 2 && mat2.dim() >= 2) {
        TORCH_CHECK(
            self.size(-1) == mat2.size(-2),
            "inner dimensions must match: ", self.size(-1), " vs ", mat2.size(-2));
    }

    std::vector<int64_t> output_shape;
    if (self.dim() == 1 && mat2.dim() == 1) {
        output_shape = {};
    } else if (self.dim() == 1 && mat2.dim() == 2) {
        output_shape = {mat2.size(1)};
    } else if (self.dim() == 2 && mat2.dim() == 1) {
        output_shape = {self.size(0)};
    } else if (self.dim() == 2 && mat2.dim() == 2) {
        output_shape = {self.size(0), mat2.size(1)};
    } else if (self.dim() == 1) {
        auto self_batch = std::vector<int64_t>{};
        auto mat2_batch = mat2.sizes().vec();
        mat2_batch.pop_back();
        mat2_batch.pop_back();
        auto batch_shape = at::infer_size(self_batch, mat2_batch);
        batch_shape.push_back(mat2.size(-1));
        output_shape = batch_shape;
    } else if (mat2.dim() == 1) {
        auto self_batch = self.sizes().vec();
        self_batch.pop_back();
        self_batch.pop_back();
        auto mat2_batch = std::vector<int64_t>{};
        auto batch_shape = at::infer_size(self_batch, mat2_batch);
        batch_shape.push_back(self.size(-2));
        output_shape = batch_shape;
    } else if (self.dim() >= 2 && mat2.dim() >= 2) {
        auto self_batch = self.sizes().vec();
        self_batch.pop_back();
        self_batch.pop_back();
        auto mat2_batch = mat2.sizes().vec();
        mat2_batch.pop_back();
        mat2_batch.pop_back();
        auto batch_shape = at::infer_size(self_batch, mat2_batch);
        batch_shape.push_back(self.size(-2));
        batch_shape.push_back(mat2.size(-1));
        output_shape = batch_shape;
    }

    at::Tensor out = at::empty(output_shape, at::TensorOptions().dtype(output_dtype).device(at::kPrivateUse1));

    TORCH_CHECK(
        cube_math_type == 0 || cube_math_type == 1 || cube_math_type == 3,
        "Invalid cube_math_type: ", cube_math_type, ". Valid values: 0, 1, 3");

    int8_t cube_math_type_i8 = static_cast<int8_t>(cube_math_type);

    ACLNN_CMD(aclnnMatmul, self, mat2, out, cube_math_type_i8);

    return out;
}

} // namespace matmul
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("mat_mul_v3", &cann_ops_nn::matmul::mat_mul_v3, "MatMulV3 operator on NPU");
}