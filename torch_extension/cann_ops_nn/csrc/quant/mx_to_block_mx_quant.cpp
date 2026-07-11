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
namespace quant {

constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t DEFAULT_DST_TYPE = 36;  // FP8_E4M3FN
constexpr int64_t DEFAULT_SRC_TYPE = 296;  // FP4_E2M1

std::tuple<at::Tensor, at::Tensor, at::Tensor> mx_to_block_mx_quant(
    const at::Tensor& x,
    const at::Tensor& mxscale,
    int64_t dst_type,
    int64_t src_type)
{
    TORCH_CHECK(x.numel() > 0, "Input tensor x should not be empty.");
    TORCH_CHECK(mxscale.numel() > 0, "Input tensor mxscale should not be empty.");
    TORCH_CHECK(x.dim() == 2 || x.dim() == 3, "Input x rank must be 2 or 3, got ", x.dim());
    TORCH_CHECK(mxscale.dim() == x.dim() + 1, "Input mxscale rank must be x rank + 1.");

    at::Tensor y;
    at::Tensor scale1;
    at::Tensor scale2;
    auto y_shape = op_infer::array_to_small_vector(x.sizes());

    aclDataType src_acltype = GetAclDataType(src_type);
    bool special_input_type = (src_acltype == ACL_FLOAT4_E2M1) ||
                              (src_acltype == ACL_FLOAT4_E1M2);
    if (special_input_type) {
        TORCH_CHECK(x.scalar_type() == at::ScalarType::Byte,
            "When src_type is float4, x dtype must be uint8");
        int64_t last_dim_val = x.size(x.dim() - 1);
        y_shape[x.dim() - 1] = last_dim_val * 2;
    }

    aclDataType x_acltype = ACL_FLOAT4_E2M1;
    if (src_acltype == ACL_FLOAT4_E1M2) {
        x_acltype = ACL_FLOAT4_E1M2;
    }

    aclDataType y_acltype = GetAclDataType(dst_type);
    at::ScalarType dtype = convert_to_scalar_type(y_acltype);
    y = at::empty(y_shape, x.options().dtype(dtype));

    auto scale1_shape = op_infer::array_to_small_vector(mxscale.sizes());
    scale1 = at::empty(scale1_shape, x.options().dtype(at::ScalarType::Byte));

    int64_t rank = x.dim();
    int64_t last_dim = y.size(rank - 1);
    int64_t second_last_dim = x.size(rank - 2);
    int64_t scale2_dim0 = ((second_last_dim + BLOCK_SIZE - 1) / BLOCK_SIZE + 1) / 2;
    c10::SmallVector<int64_t, op_infer::SIZE> scale2_shape;
    if (rank == 3) {
        scale2_shape.push_back(x.size(0));
    }
    scale2_shape.push_back(scale2_dim0);
    scale2_shape.push_back(last_dim);
    scale2_shape.push_back(2);
    scale2 = at::empty(scale2_shape, x.options().dtype(at::ScalarType::Byte));

    at::ScalarType stype = convert_to_scalar_type(src_acltype);
    at::Tensor x_reshape;

    if (special_input_type) {
        TORCH_CHECK(x.is_contiguous(), "Input x must be contiguous for fp4 input.");
        x_reshape = at::empty(y_shape, x.options().dtype(stype));
        x_reshape.view({-1}).narrow(0, 0, x.numel()).copy_(x.view({-1}));
    } else {
        x_reshape = x;
    }

    TensorWrapper x_wrapper = {x_reshape, x_acltype};
    TensorWrapper mxscale_wrapper = {mxscale, ACL_FLOAT8_E8M0};
    TensorWrapper y_wrapper = {y, y_acltype};
    TensorWrapper scale1_wrapper = {scale1, ACL_FLOAT8_E8M0};
    TensorWrapper scale2_wrapper = {scale2, ACL_FLOAT8_E8M0};

    // Execute the NPU operation
    ACLNN_CMD(aclnnMxToBlockMxQuant, x_wrapper, mxscale_wrapper, y_acltype, y_wrapper, scale1_wrapper, scale2_wrapper);

    return std::make_tuple(y, scale1, scale2);
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("mx_to_block_mx_quant", &cann_ops_nn::quant::mx_to_block_mx_quant, "MxToBlockMxQuant operator on NPU");
}