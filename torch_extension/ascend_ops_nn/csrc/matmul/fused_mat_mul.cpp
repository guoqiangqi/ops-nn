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

namespace ascend_ops_nn {
namespace matmul {

at::Tensor npu_fused_mat_mul(
    const at::Tensor& x1, const at::Tensor& x2, const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& x3, const std::string& fusedOpType, int64_t cubeMathType)
{
    TORCH_CHECK(x1.dim() >= 2 && x1.dim() <= 6, "x1维度必须在2-6之间");
    TORCH_CHECK(x2.dim() >= 2 && x2.dim() <= 6, "x2维度必须在2-6之间");
    TORCH_CHECK(x1.size(-1) == x2.size(-2), "x1和x2维度必须匹配: ", x1.size(-1), " vs ", x2.size(-2));

    auto output_dtype = x1.scalar_type();
    TORCH_CHECK(
        output_dtype == at::kHalf || output_dtype == at::kBFloat16 || output_dtype == at::kFloat,
        "不支持的数据类型: ", output_dtype);

    std::vector<int64_t> output_shape = x1.sizes().vec();
    output_shape.back() = x2.size(-1);

    at::Tensor y = at::empty(output_shape, x1.options().dtype(output_dtype));

    const char* fused_op_ptr = fusedOpType.c_str();
    int8_t cube_math_type = static_cast<int8_t>(cubeMathType);

    ACLNN_CMD(aclnnFusedMatmul, x1, x2, bias, x3, fused_op_ptr, cube_math_type, y);

    return y;
}

} // namespace matmul
} // namespace ascend_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("npu_fused_mat_mul", &ascend_ops_nn::matmul::npu_fused_mat_mul, "NPU上的FusedMatmul算子");
}