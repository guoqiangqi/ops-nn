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
#include "aclnnop/aclnn_avgpool3d_backward.h"
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace pooling {

at::Tensor &avg_pool3_d_grad_grad_input(const at::Tensor &grad_output, const at::Tensor &self,
                                        at::IntArrayRef kernel_size, at::IntArrayRef stride,
                                        at::IntArrayRef padding, bool ceil_mode, bool count_include_pad,
                                        c10::optional<int64_t> divisor_override, at::Tensor &grad_input)
{
    TORCH_CHECK(grad_output.device().type() == at::kPrivateUse1, "grad_output must be on NPU device");
    TORCH_CHECK(self.device().type() == at::kPrivateUse1, "self must be on NPU device");
    TORCH_CHECK(kernel_size.size() == 3, "kernel_size must be of size 3, but got ", kernel_size.size());
    TORCH_CHECK(stride.size() == 3, "stride must be of size 3, but got ", stride.size());
    TORCH_CHECK(padding.size() == 3, "padding must be of size 3, but got ", padding.size());

    int64_t new_divisor_override = divisor_override.has_value() ? divisor_override.value() : 0;
    ACLNN_CMD(aclnnAvgPool3dBackward, grad_output, self, kernel_size, stride, padding, ceil_mode,
              count_include_pad, new_divisor_override, grad_input);
    return grad_input;
}

at::Tensor avg_pool3_d_grad(const at::Tensor &grad_output, const at::Tensor &self, at::IntArrayRef kernel_size,
                            at::IntArrayRef stride, at::IntArrayRef padding, bool ceil_mode, bool count_include_pad,
                            c10::optional<int64_t> divisor_override)
{
    TORCH_CHECK(grad_output.device().type() == at::kPrivateUse1, "grad_output must be on NPU device");
    TORCH_CHECK(self.device().type() == at::kPrivateUse1, "self must be on NPU device");

    auto input_size = self.sizes();
    at::Tensor grad_input = at::empty(input_size, grad_output.options());
    avg_pool3_d_grad_grad_input(grad_output, self, kernel_size, stride, padding, ceil_mode, count_include_pad,
                                divisor_override, grad_input);
    return grad_input;
}

} // namespace pooling
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("avg_pool3_d_grad", &cann_ops_nn::pooling::avg_pool3_d_grad, "AvgPool3DGrad operator on NPU");
    m.def("avg_pool3_d_grad_grad_input", &cann_ops_nn::pooling::avg_pool3_d_grad_grad_input,
          "AvgPool3DGrad operator (out variant) on NPU");
}