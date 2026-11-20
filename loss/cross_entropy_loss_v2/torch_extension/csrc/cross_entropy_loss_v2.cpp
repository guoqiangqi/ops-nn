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
void cross_entropy_loss_v2_out(const at::Tensor& x, const at::Tensor& target, at::Tensor loss, at::Tensor lse,
                               int64_t ignore)
{
    ce_v2::CheckInput(x, target);
    ce_v2::CheckVector(x, loss, x.scalar_type());
    ce_v2::CheckVector(x, lse);
    for (const auto* out : {&loss, &lse}) {
        at::assert_no_overlap(*out, x);
        at::assert_no_overlap(*out, target);
    }
    at::assert_no_overlap(loss, lse);
    if (x.size(0) != 0)
        ACLNN_CMD(aclnnCrossEntropyLossV2, x, target, ignore, loss, lse);
}
std::tuple<at::Tensor, at::Tensor> cross_entropy_loss_v2(const at::Tensor& x, const at::Tensor& target, int64_t ignore)
{
    ce_v2::CheckInput(x, target);
    auto loss = at::empty({x.size(0)}, x.options());
    auto lse = at::empty({x.size(0)}, x.options().dtype(at::kFloat));
    cross_entropy_loss_v2_out(x, target, loss, lse, ignore);
    return {loss, lse};
}
} // namespace cann_ops_nn::loss
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("cross_entropy_loss_v2", &cann_ops_nn::loss::cross_entropy_loss_v2);
    m.def("cross_entropy_loss_v2_out", &cann_ops_nn::loss::cross_entropy_loss_v2_out);
}
