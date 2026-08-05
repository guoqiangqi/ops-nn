/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include "aclnn_common.h"
// 注：aclnnL2normGated API 原型见
//   ${ASCEND_HOME_PATH}/opp/vendors/<vendor>_nn/op_api/include/aclnnop/aclnn_l2norm_gated.h
// ACLNN_CMD 宏通过 dlsym(libcust_opapi.so) 按 "aclnnL2normGated" 字符串解析符号，
// 编译期无需引用该头文件，故此处不 #include（避免依赖 vendor include 路径）。

namespace cann_ops_nn {
namespace norm {

at::Tensor l2norm_gated(const at::Tensor& x, const at::Tensor& weight,
                        const c10::optional<at::Tensor>& bias, const c10::optional<at::Tensor>& z,
                        double eps, int64_t group_size, bool norm_before_gate, bool is_rms_norm)
{
    // 1. 设备检查
    TORCH_CHECK(x.device().type() == at::kPrivateUse1, "x must be on NPU device");
    TORCH_CHECK(weight.device().type() == at::kPrivateUse1, "weight must be on NPU device");

    // 2. 维度检查
    TORCH_CHECK(x.dim() >= 1 && x.dim() <= 8, "x must be 1-8 dimensional, but got ", x.dim());
    TORCH_CHECK(weight.dim() == 1, "weight must be 1-dimensional, but got ", weight.dim());
    TORCH_CHECK(weight.size(0) == x.size(-1),
                "weight size (", weight.size(0), ") must match x last dimension (", x.size(-1), ")");

    // 3. 数据类型检查（bf16/fp16）
    auto input_dtype = x.scalar_type();
    TORCH_CHECK(input_dtype == at::kHalf || input_dtype == at::kBFloat16,
                "x dtype must be float16 or bfloat16, but got ", input_dtype);
    TORCH_CHECK(weight.scalar_type() == input_dtype,
                "weight dtype must match x dtype: ", input_dtype, " vs ", weight.scalar_type());

    // 4. 可选输入检查
    if (bias.has_value() && bias->defined()) {
        TORCH_CHECK(bias->device().type() == at::kPrivateUse1, "bias must be on NPU");
        TORCH_CHECK(bias->scalar_type() == input_dtype, "bias dtype mismatch");
        TORCH_CHECK(bias->dim() == 1 && bias->size(0) == x.size(-1), "bias must be 1D matching x last dim");
    }
    if (z.has_value() && z->defined()) {
        TORCH_CHECK(z->device().type() == at::kPrivateUse1, "z must be on NPU");
        TORCH_CHECK(z->scalar_type() == input_dtype, "z dtype mismatch");
        TORCH_CHECK(z->sizes() == x.sizes(), "z shape must match x shape");
    }

    // 5. 输出：y 与 x 同 shape / 同 dtype
    at::Tensor y = at::empty(x.sizes(), x.options());

    // 6. ACLNN 调用（ACLNN_CMD 自动 dlopen libcust_opapi.so 解析 aclnnL2normGated）
    ACLNN_CMD(aclnnL2normGated, x, weight, bias, z, eps, group_size, norm_before_gate, is_rms_norm, y);

    return y;
}

} // namespace norm
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("l2norm_gated", &cann_ops_nn::norm::l2norm_gated,
          "L2normGated (gated RMS/LayerNorm) on NPU");
}
