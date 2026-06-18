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

// Register swiglu_group_grad in the custom namespace.
// Each new custom aten ir requires adding definition here first.
// step1, add definition for new custom operators
TORCH_LIBRARY(custom, m) {
    // swiglu_group_grad backward operator
    // Required inputs: grad_y (T,H), x (T,2H)
    // Optional inputs: weight (T,1) FP32, y_origin (T,H), group_index (G,) INT64
    // Required output: grad_x (T,2H)
    // Optional output: grad_weight (T,1) FP32
    // Attribute: clamp_limit (Float, default=0 -> no clamp)
    m.def("npu_swiglu_group_grad(Tensor grad_y, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)");
}

// Pybind11 binding for the extension module (empty, operators are registered via TORCH_LIBRARY)
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
}
