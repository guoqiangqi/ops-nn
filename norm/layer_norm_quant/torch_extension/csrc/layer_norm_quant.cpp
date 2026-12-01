/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace norm {

// 入参校验与 aclnn_layer_norm_quant.cpp 的 CheckDtype / CheckShape 保持同口径；更细的错误码由 aclnn 层上报。
std::tuple<at::Tensor, at::Tensor> layer_norm_quant(const at::Tensor& x, const at::Tensor& gamma,
                                                    const at::Tensor& beta, const at::Tensor& scale,
                                                    const at::Tensor& zero_points, double epsilon, int64_t quant_mode)
{
    // 1. 设备检查
    TORCH_CHECK(x.device().type() == at::kPrivateUse1, "x must be on NPU device");
    TORCH_CHECK(gamma.device().type() == at::kPrivateUse1, "gamma must be on NPU device");
    TORCH_CHECK(beta.device().type() == at::kPrivateUse1, "beta must be on NPU device");
    TORCH_CHECK(scale.device().type() == at::kPrivateUse1, "scale must be on NPU device");
    TORCH_CHECK(zero_points.device().type() == at::kPrivateUse1, "zero_points must be on NPU device");

    // 2. 维度 / 形状检查
    TORCH_CHECK(x.dim() >= 1 && x.dim() <= 8, "x must be 1-8 dimensional, but got ", x.dim());
    TORCH_CHECK(gamma.dim() == 1 || (gamma.dim() == 2 && gamma.size(0) == 1),
                "gamma must be 1D or 2D with first dim 1, but got ", gamma.sizes());
    TORCH_CHECK(gamma.size(-1) == x.size(-1), "gamma last dim (", gamma.size(-1), ") must match x last dim (",
                x.size(-1), ")");
    TORCH_CHECK(beta.sizes() == gamma.sizes(), "beta shape ", beta.sizes(), " must match gamma shape ", gamma.sizes());
    TORCH_CHECK(scale.dim() == 1 && scale.size(0) == 1, "scale must have shape [1], but got ", scale.sizes());
    TORCH_CHECK(zero_points.scalar_type() == at::kChar, "zero_points dtype must be int8, but got ",
                zero_points.scalar_type());
    TORCH_CHECK(zero_points.sizes() == scale.sizes(), "zero_points shape ", zero_points.sizes(),
                " must match scale shape ", scale.sizes());

    // 3. 数据类型检查
    const auto input_dtype = x.scalar_type();
    TORCH_CHECK(input_dtype == at::kHalf || input_dtype == at::kBFloat16 || input_dtype == at::kFloat,
                "x dtype must be float16 / bfloat16 / float32, but got ", input_dtype);
    TORCH_CHECK(gamma.scalar_type() == input_dtype, "gamma dtype must match x dtype: ", input_dtype, " vs ",
                gamma.scalar_type());
    TORCH_CHECK(beta.scalar_type() == input_dtype, "beta dtype must match x dtype: ", input_dtype, " vs ",
                beta.scalar_type());
    TORCH_CHECK(scale.scalar_type() == input_dtype, "scale dtype must match x dtype: ", input_dtype, " vs ",
                scale.scalar_type());

    // 4. 属性检查：当前仅支持静态量化
    TORCH_CHECK(quant_mode == 0, "quant_mode only supports 0 (static) currently, but got ", quant_mode);

    // 5. 输出形状：res 同 x（INT8）；scale_out = x 去掉最后一维（FLOAT）。
    //    当前仅支持静态量化（quant_mode=0），aclnn 不写 scaleOut；用 zeros 初始化，避免把未初始化
    //    显存返回给调用方（golden 同样以全 0 作为该输出的契约值）。
    std::vector<int64_t> res_shape(x.sizes().begin(), x.sizes().end());
    std::vector<int64_t> scale_out_shape(x.sizes().begin(), x.sizes().end() - 1);
    at::Tensor res = at::empty(res_shape, x.options().dtype(at::kChar));
    at::Tensor scale_out = at::zeros(scale_out_shape, x.options().dtype(at::kFloat));

    // 6. ACLNN 调用：入参顺序与 aclnn_layer_norm_quant.h 一致。C 接口的 quantMode 形参为 int，
    //    须按 int 透传——ACLNN_CMD 按参数 tuple 的类型推导函数指针，类型不符会按 ABI 错位读参。
    const int quantMode = static_cast<int>(quant_mode);
    ACLNN_CMD(aclnnLayerNormQuant, x, gamma, beta, scale, zero_points, quantMode, epsilon, res, scale_out);

    return std::make_tuple(res, scale_out);
}

} // namespace norm
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("layer_norm_quant", &cann_ops_nn::norm::layer_norm_quant, "LayerNormQuant on NPU");
}
