/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include <torch/library.h>
#include "torch_aclnn_helper.h"

namespace {
at::Tensor ChunkLossGrad(const at::Tensor& hidden, const at::Tensor& weight, const at::Tensor& labels,
                         const at::Tensor& alpha, const at::Tensor& maximum, const at::Tensor& sum,
                         const at::Tensor& grad)
{
    for (const auto& tensor : {hidden, weight, labels, alpha, maximum, sum, grad}) {
        TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, "ChunkLossGrad requires NPU tensors");
        TORCH_CHECK(tensor.device() == hidden.device(), "All inputs must share a device");
        TORCH_CHECK(tensor.is_contiguous(), "ChunkLossGrad requires contiguous ND tensors");
    }
    auto out = at_npu::native::empty_with_format(weight.sizes(), weight.options(), ACL_FORMAT_ND);
    EXEC_NPU_CMD(aclnnChunkLossBackward, hidden, weight, labels, alpha, maximum, sum, grad, out);
    return out;
}
} // namespace
TORCH_LIBRARY_FRAGMENT(npu, m)
{
    m.def("chunk_loss_grad(Tensor hidden, Tensor weight, Tensor labels, Tensor alpha, "
          "Tensor saved_max, Tensor saved_sum, Tensor grad_output) -> Tensor");
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m) { m.impl("chunk_loss_grad", TORCH_FN(ChunkLossGrad)); }
