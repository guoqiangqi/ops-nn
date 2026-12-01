/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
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

namespace {
constexpr int64_t DST_INT8 = 2;
constexpr int64_t DST_HIFLOAT8 = 34;
constexpr int64_t DST_FLOAT8_E5M2 = 35;
constexpr int64_t DST_FLOAT8_E4M3FN = 36;

at::ScalarType OutScalarType(int64_t dst_type)
{
    switch (dst_type) {
        case DST_INT8:
            return at::kChar;
        case DST_FLOAT8_E5M2:
            return at::ScalarType::Float8_e5m2;
        case DST_FLOAT8_E4M3FN:
            return at::ScalarType::Float8_e4m3fn;
        default:
            TORCH_CHECK(false, "unsupported dst_type ", dst_type,
                        " (hifloat8 has no torch dtype); expected 2 (int8) / 35 (float8_e5m2) / 36 (float8_e4m3fn)");
    }
    return at::kChar;
}

void CheckOptionalOnNpu(const c10::optional<at::Tensor>& tensor, const char* name, at::ScalarType dtype, int64_t hidden)
{
    if (!tensor.has_value() || !tensor->defined()) {
        return;
    }
    TORCH_CHECK(tensor->device().type() == at::kPrivateUse1, name, " must be on NPU device");
    TORCH_CHECK(tensor->scalar_type() == dtype, name, " dtype must match x dtype: ", dtype, " vs ",
                tensor->scalar_type());
    TORCH_CHECK(tensor->dim() == 1 && tensor->size(0) == hidden, name, " must have shape [", hidden, "], but got ",
                tensor->sizes());
}
} // namespace

// 入参校验与 aclnn_ada_layer_norm_quant.cpp 的 CheckDtypeValid / CheckShape 保持同口径；更细的错误码由 aclnn 层上报。
std::tuple<at::Tensor, at::Tensor> ada_layer_norm_quant(const at::Tensor& x, const at::Tensor& scale,
                                                        const at::Tensor& shift,
                                                        const c10::optional<at::Tensor>& weight,
                                                        const c10::optional<at::Tensor>& bias,
                                                        const c10::optional<at::Tensor>& smooth_scales, double epsilon,
                                                        int64_t dst_type)
{
    // 1. 设备检查
    TORCH_CHECK(x.device().type() == at::kPrivateUse1, "x must be on NPU device");
    TORCH_CHECK(scale.device().type() == at::kPrivateUse1, "scale must be on NPU device");
    TORCH_CHECK(shift.device().type() == at::kPrivateUse1, "shift must be on NPU device");

    // 2. 维度 / 形状检查：scale / shift 为 [B..., 1, H] 或 [B..., H]
    const int64_t x_dim = x.dim();
    TORCH_CHECK(x_dim >= 2 && x_dim <= 8, "x must be 2-8 dimensional, but got ", x_dim);
    const int64_t hidden = x.size(-1);
    // 两种合法形态 [B..., 1, H] / [B..., H] 的前 x_dim-2 维均须与 x 一致
    auto check_scale_shift = [&](const char* name, const at::Tensor& t) {
        const int64_t t_dim = t.dim();
        bool ok = (t_dim == x_dim && t.size(x_dim - 2) == 1) || t_dim == x_dim - 1;
        for (int64_t i = 0; ok && i < x_dim - 2; ++i) {
            ok = t.size(i) == x.size(i);
        }
        TORCH_CHECK(ok && t.size(-1) == hidden, name, " shape ", t.sizes(),
                    " must match x leading dims with last dim [", hidden, "], x = ", x.sizes());
    };
    check_scale_shift("scale", scale);
    check_scale_shift("shift", shift);
    CheckOptionalOnNpu(weight, "weight", x.scalar_type(), hidden);
    CheckOptionalOnNpu(bias, "bias", x.scalar_type(), hidden);
    CheckOptionalOnNpu(smooth_scales, "smooth_scales", x.scalar_type(), hidden);

    // 3. 数据类型检查
    const auto input_dtype = x.scalar_type();
    TORCH_CHECK(input_dtype == at::kHalf || input_dtype == at::kBFloat16,
                "x dtype must be float16 or bfloat16, but got ", input_dtype);
    TORCH_CHECK(scale.scalar_type() == input_dtype, "scale dtype must match x dtype: ", input_dtype, " vs ",
                scale.scalar_type());
    TORCH_CHECK(shift.scalar_type() == input_dtype, "shift dtype must match x dtype: ", input_dtype, " vs ",
                shift.scalar_type());
    const at::ScalarType out_dtype = OutScalarType(dst_type);

    // 4. 输出形状：out 同 x（dst_type）；quant_scale = x 去掉最后一维（FLOAT）
    std::vector<int64_t> quant_scale_shape(x.sizes().begin(), x.sizes().end() - 1);
    at::Tensor out = at::empty(x.sizes(), x.options().dtype(out_dtype));
    at::Tensor quant_scale = at::empty(quant_scale_shape, x.options().dtype(at::kFloat));

    // 5. ACLNN 调用：入参顺序与 aclnn_ada_layer_norm_quant.h 一致。quantMode 固定 "dynamic"（当前唯一支持值），
    //    quantOffsetOptional 当前版本不支持、必须传 nullptr（经空 optional 转换）。
    std::string quant_mode = "dynamic";
    const char* quantModePtr = quant_mode.c_str();
    const c10::optional<at::Tensor> quant_offset_optional;
    ACLNN_CMD(aclnnAdaLayerNormQuant, x, scale, shift, weight, bias, smooth_scales, epsilon, quantModePtr, out,
              quant_scale, quant_offset_optional);

    return std::make_tuple(out, quant_scale);
}

} // namespace norm
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("ada_layer_norm_quant", &cann_ops_nn::norm::ada_layer_norm_quant, "AdaLayerNormQuant on NPU");
}
