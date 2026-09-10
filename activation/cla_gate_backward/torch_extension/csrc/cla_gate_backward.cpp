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
#include <string>
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace activation {
namespace {

void CheckNpuTensor(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(torch_npu::utils::is_npu(tensor), name, " must be on NPU device");
}

void CheckSameDevice(const at::Tensor& ref, const at::Tensor& other, const char* ref_name, const char* other_name)
{
    TORCH_CHECK(ref.device() == other.device(), other_name, " must be on the same device as ", ref_name);
}

void CheckShapeMatch(const at::Tensor& ref, const at::Tensor& other, const char* ref_name, const char* other_name)
{
    TORCH_CHECK(other.sizes() == ref.sizes(), other_name, " shape must match ", ref_name);
}

} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
cla_gate_backward(
    const at::Tensor& grad_merged,
    const at::Tensor& global_out,
    const at::Tensor& local_out,
    const at::Tensor& global_gate_logits,
    const at::Tensor& local_gate_logits,
    const std::string& layout)
{
    CheckNpuTensor(grad_merged, "grad_merged");
    CheckNpuTensor(global_out, "global_out");
    CheckNpuTensor(local_out, "local_out");
    CheckNpuTensor(global_gate_logits, "global_gate_logits");
    CheckNpuTensor(local_gate_logits, "local_gate_logits");

    CheckSameDevice(global_out, grad_merged, "global_out", "grad_merged");
    CheckSameDevice(global_out, local_out, "global_out", "local_out");
    CheckSameDevice(global_out, global_gate_logits, "global_out", "global_gate_logits");
    CheckSameDevice(global_out, local_gate_logits, "global_out", "local_gate_logits");

    // 三路 TND 输入必须同为 [T, N, D]
    TORCH_CHECK(global_out.dim() == 3, "global_out must be 3D [T,N,D], but got ", global_out.dim(), "D");
    TORCH_CHECK(local_out.dim() == 3, "local_out must be 3D [T,N,D], but got ", local_out.dim(), "D");
    CheckShapeMatch(global_out, local_out, "global_out", "local_out");

    // grad_merged 允许 [T,N,D] 或等价 view [T,N*D]
    TORCH_CHECK(grad_merged.dim() >= 2, "grad_merged must be >=2D, but got ", grad_merged.dim(), "D");
    const int64_t t = global_out.size(0);
    const int64_t n = global_out.size(1);
    const int64_t d = global_out.size(2);
    TORCH_CHECK(grad_merged.size(0) == t, "grad_merged dim 0 must equal T=", t);
    if (grad_merged.dim() == 3) {
        TORCH_CHECK(grad_merged.size(1) == n && grad_merged.size(2) == d,
                    "grad_merged [T,N,D] must match global_out");
    } else if (grad_merged.dim() == 2) {
        TORCH_CHECK(grad_merged.size(1) == n * d, "grad_merged [T,N*D] last dim must equal N*D=", n * d);
    }

    // gate logits：[T, N] 或 [T, N, 1]
    const int64_t gate_dim = global_gate_logits.dim();
    TORCH_CHECK(gate_dim == 2 || gate_dim == 3,
                "global_gate_logits must be [T,N] or [T,N,1], but got ", gate_dim, "D");
    TORCH_CHECK(local_gate_logits.dim() == gate_dim,
                "local_gate_logits rank must match global_gate_logits rank");
    CheckShapeMatch(global_gate_logits, local_gate_logits, "global_gate_logits", "local_gate_logits");
    TORCH_CHECK(global_gate_logits.size(0) == t && global_gate_logits.size(1) == n,
                "gate logits must match [T,N]");
    if (gate_dim == 3) {
        TORCH_CHECK(global_gate_logits.size(2) == 1, "3D gate logits must be [T,N,1]");
    }

    // dtype 校验：5 路同 dtype（BF16/FP16）
    const auto input_dtype = global_out.scalar_type();
    TORCH_CHECK(input_dtype == at::kHalf || input_dtype == at::kBFloat16,
                "global_out dtype must be float16 or bfloat16, but got ", input_dtype);
    TORCH_CHECK(grad_merged.scalar_type() == input_dtype, "grad_merged dtype must match global_out dtype");
    TORCH_CHECK(local_out.scalar_type() == input_dtype, "local_out dtype must match global_out dtype");
    TORCH_CHECK(global_gate_logits.scalar_type() == input_dtype,
                "global_gate_logits dtype must match global_out dtype");
    TORCH_CHECK(local_gate_logits.scalar_type() == input_dtype,
                "local_gate_logits dtype must match global_out dtype");

    TORCH_CHECK(layout == "TND", "layout only supports \"TND\", but got ", layout);

    // 高进高出：输出与对应输入同 shape/dtype
    at::Tensor d_global_out = at::empty_like(global_out);
    at::Tensor d_local_out = at::empty_like(local_out);
    at::Tensor d_global_gate_logits = at::empty_like(global_gate_logits);
    at::Tensor d_local_gate_logits = at::empty_like(local_gate_logits);

    ACLNN_CMD(aclnnClaGateBackward,
              grad_merged, global_out, local_out, global_gate_logits, local_gate_logits, layout.c_str(),
              d_global_out, d_local_out, d_global_gate_logits, d_local_gate_logits);

    return std::make_tuple(std::move(d_global_out), std::move(d_local_out),
                           std::move(d_global_gate_logits), std::move(d_local_gate_logits));
}

} // namespace activation
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("cla_gate_backward",
          &cann_ops_nn::activation::cla_gate_backward,
          "ClaGateBackward operator on NPU");
}
