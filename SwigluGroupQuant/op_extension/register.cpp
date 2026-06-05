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
#include <torch/library.h>
#include "ops.h"

namespace {

// 注册算子签名
TORCH_LIBRARY_FRAGMENT(npu_test, m)
{
    m.def("swiglu_group_quant("
          "Tensor x, *, "
          "Tensor? topk_weight=None, "
          "Tensor? group_index=None, "
          "ScalarType dst_type, "
          "int quant_mode=1, "
          "int group_size=128, "
          "bool round_scale=False, "
          "bool ue8m0_scale=False, "
          "bool output_origin=False, "
          "int group_list_type=0, "
          "float clamp_value=0.0"
          ") -> (Tensor, Tensor, Tensor)");
}

// 绑定 NPU 实现
TORCH_LIBRARY_IMPL(npu_test, PrivateUse1, m)
{
    m.impl("swiglu_group_quant", TORCH_FN(ascend_kernel::swiglu_group_quant_torch));
}

// Meta 实现（torch.compile / fx 需要）
std::tuple<at::Tensor, at::Tensor, at::Tensor> swiglu_group_quant_meta(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& topk_weight,
    const c10::optional<at::Tensor>& group_index,
    at::ScalarType dst_type,
    int64_t quant_mode,
    int64_t group_size,
    bool round_scale,
    bool ue8m0_scale,
    bool output_origin,
    int64_t group_list_type,
    double clamp_value)
{
    auto sizes = x.sizes();
    int64_t d = sizes.back();
    int64_t dHalf = d / 2;
    int64_t totalRows = x.numel() / d;

    std::vector<int64_t> yShape(sizes.begin(), sizes.end());
    yShape.back() = dHalf;
    at::Tensor y = at::empty(yShape, x.options().dtype(at::kFloat8_e4m3fn));

    int64_t gs = group_size;
    int64_t nGroups = dHalf / gs;
    std::vector<int64_t> scaleShape = {totalRows, nGroups};
    at::Tensor scale = at::empty(scaleShape, x.options().dtype(at::kFloat));

    at::Tensor yOrigin;
    if (output_origin) {
        yOrigin = at::empty(yShape, x.options().dtype(x.scalar_type()));
    } else {
        yOrigin = at::empty({0}, x.options());
    }

    return std::make_tuple(y, scale, yOrigin);
}

TORCH_LIBRARY_IMPL(npu_test, Meta, m)
{
    m.impl("swiglu_group_quant", &swiglu_group_quant_meta);
}

} // namespace
