/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include "aclnnop/aclnn_confidence_head_fused.h"
#include "aclnn_common.h"

namespace cann_ops_nn::matmul {
namespace {
constexpr int64_t MAX_DIM = std::numeric_limits<uint32_t>::max();

void CheckTensor(const at::Tensor& tensor, at::ScalarType dtype, int64_t rank, const c10::Device& device,
                 const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(tensor.device() == device, name, " must be on the same NPU as hidden");
    TORCH_CHECK(tensor.layout() == at::kStrided, name, " must be strided");
    TORCH_CHECK(tensor.scalar_type() == dtype && tensor.dim() == rank, name, " has an invalid dtype or rank");
    for (auto dim : tensor.sizes()) {
        TORCH_CHECK(dim <= MAX_DIM, name, " dimensions must fit UINT32");
    }
}

bool IsPresent(const c10::optional<at::Tensor>& tensor) { return tensor.has_value() && tensor->defined(); }

void CheckScalar(const c10::optional<at::Tensor>& tensor, const c10::Device& device, const char* name)
{
    if (IsPresent(tensor)) {
        CheckTensor(*tensor, at::kFloat, 1, device, name);
        TORCH_CHECK(tensor->size(0) == 1, name, " must have shape [1]");
    }
}
} // namespace

at::Tensor confidence_head_fused(const at::Tensor& hidden, const at::Tensor& weight,
                                 const c10::optional<at::Tensor>& markov_emb,
                                 const c10::optional<at::Tensor>& temperature,
                                 const c10::optional<at::Tensor>& clamp_low,
                                 const c10::optional<at::Tensor>& clamp_high)
{
    TORCH_CHECK(hidden.defined() && hidden.device().type() == at::kPrivateUse1, "hidden must be on NPU");
    CheckTensor(hidden, at::kBFloat16, 2, hidden.device(), "hidden");
    CheckTensor(weight, at::kBFloat16, 1, hidden.device(), "weight");
    int64_t kMarkov = 0;
    if (IsPresent(markov_emb)) {
        CheckTensor(*markov_emb, at::kBFloat16, 2, hidden.device(), "markov_emb");
        TORCH_CHECK(markov_emb->size(0) == hidden.size(0), "hidden and markov_emb batch sizes must match");
        kMarkov = markov_emb->size(1);
    }
    TORCH_CHECK(hidden.size(1) <= MAX_DIM - kMarkov, "K1+K2 must fit UINT32");
    TORCH_CHECK(weight.size(0) == hidden.size(1) + kMarkov, "weight length must equal K1+K2");
    CheckScalar(temperature, hidden.device(), "temperature");
    CheckScalar(clamp_low, hidden.device(), "clamp_low");
    CheckScalar(clamp_high, hidden.device(), "clamp_high");
    const c10::OptionalDeviceGuard guard(hidden.device());
    auto out = at::empty({hidden.size(0)}, hidden.options().dtype(at::kFloat));
    ACLNN_CMD(aclnnConfidenceHeadFused, hidden, weight, markov_emb, temperature, clamp_low, clamp_high, out);
    return out;
}

} // namespace cann_ops_nn::matmul

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("confidence_head_fused", &cann_ops_nn::matmul::confidence_head_fused, "ConfidenceHeadFused on NPU");
}
