/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CROSS_ENTROPY_LOSS_V2_CHECKS_H
#define CROSS_ENTROPY_LOSS_V2_CHECKS_H
#include <climits>
#include <ATen/MemoryOverlap.h>
#include "aclnn_common.h"
namespace cann_ops_nn::loss::ce_v2 {
inline void CheckInput(const at::Tensor& x, const at::Tensor& target)
{
    TORCH_CHECK(torch_npu::utils::is_npu(x) && x.dim() == 2 && x.is_contiguous(),
                "logits must be contiguous NPU [N,C]");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat,
                "logits must be BF16/FP16/FP32");
    TORCH_CHECK(x.size(0) <= INT_MAX && x.size(1) <= INT_MAX && (x.size(0) == 0 || x.size(1) > 0),
                "invalid logits dimensions");
    TORCH_CHECK(target.device() == x.device() && target.is_contiguous() && target.dim() == 1 &&
                    target.size(0) == x.size(0) &&
                    (target.scalar_type() == at::kInt || target.scalar_type() == at::kLong),
                "target must be matching INT32/INT64 [N]");
}
inline void CheckVector(const at::Tensor& x, const at::Tensor& v, at::ScalarType dtype = at::kFloat)
{
    TORCH_CHECK(v.device() == x.device() && v.scalar_type() == dtype && v.is_contiguous() && v.dim() == 1 &&
                    v.size(0) == x.size(0),
                "vector must have matching rows/device and the expected dtype");
}
inline void CheckGradient(const at::Tensor& x, const at::Tensor& out)
{
    TORCH_CHECK(out.device() == x.device() && out.scalar_type() == x.scalar_type() && out.sizes() == x.sizes() &&
                    out.is_contiguous(),
                "x_grad must match logits dtype/shape and be contiguous");
}
} // namespace cann_ops_nn::loss::ce_v2
#endif
