/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "cross_entropy_loss_v2_checks.h"
namespace cann_ops_nn::loss {
void cross_entropy_loss_grad_v2_out(const at::Tensor& x, const at::Tensor& target, const at::Tensor& grad,
                                    const at::Tensor& lse, at::Tensor out, int64_t ignore)
{
    ce_v2::CheckInput(x, target);
    ce_v2::CheckVector(x, grad);
    ce_v2::CheckVector(x, lse);
    ce_v2::CheckGradient(x, out);
    if (x.data_ptr() != out.data_ptr())
        at::assert_no_overlap(x, out);
    for (const auto* vector : {&target, &grad, &lse})
        at::assert_no_overlap(out, *vector);
    if (x.size(0) != 0)
        ACLNN_CMD(aclnnCrossEntropyLossGradV2, x, target, grad, lse, ignore, out);
}
at::Tensor cross_entropy_loss_grad_v2(const at::Tensor& x, const at::Tensor& target, const at::Tensor& grad,
                                      const at::Tensor& lse, int64_t ignore)
{
    auto out = at::empty_like(x);
    cross_entropy_loss_grad_v2_out(x, target, grad, lse, out, ignore);
    return out;
}
} // namespace cann_ops_nn::loss
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("cross_entropy_loss_grad_v2", &cann_ops_nn::loss::cross_entropy_loss_grad_v2);
    m.def("cross_entropy_loss_grad_v2_out", &cann_ops_nn::loss::cross_entropy_loss_grad_v2_out);
}
