/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include "aclnnop/aclnn_gemm_syrk.h"
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace matmul {
namespace {
constexpr int64_t MIN_DIM_NUM = 2;
constexpr int64_t MAX_DIM_NUM = 3;
} // namespace

// GemmSyrk: C = alpha * (A @ A^T) + beta * C, in-place on the symmetric c
// (the aclnn layer binds c as both the op input and output, so the result is
// written back into c's storage). transpose_x binds the transposed
// (..., k, m) storage of a and computes C = alpha * (A^T @ A) + beta * C.
// Returns c itself (the computation is in-place).
at::Tensor gemm_syrk(const at::Tensor& a, const at::Tensor& c, const c10::optional<at::Scalar>& alpha,
                     const c10::optional<at::Scalar>& beta, bool transpose_x, const std::string& fill_mode)
{
    TORCH_CHECK(a.device().type() == at::kPrivateUse1, "a must be on NPU device, but got ", a.device());
    TORCH_CHECK(c.device().type() == at::kPrivateUse1, "c must be on NPU device, but got ", c.device());

    TORCH_CHECK(a.dim() >= MIN_DIM_NUM && a.dim() <= MAX_DIM_NUM, "a must be 2-3 dimensional, but got ", a.dim(), "-d");
    TORCH_CHECK(a.dim() == c.dim(), "a and c must have the same number of dimensions, but got ", a.dim(), "-d vs ",
                c.dim(), "-d");

    auto input_dtype = a.scalar_type();
    TORCH_CHECK(input_dtype == at::kHalf || input_dtype == at::kBFloat16,
                "a dtype must be float16 or bfloat16, but got ", input_dtype);
    TORCH_CHECK(c.scalar_type() == input_dtype, "c dtype must match a dtype, but got ", c.scalar_type(), " vs ",
                input_dtype);

    // a is [..., m, k] (or the transposed [..., k, m] when transpose_x is set),
    // c is the square [..., m, m]; the batch-axis must match (no broadcast).
    const int64_t m = transpose_x ? a.size(-1) : a.size(-2);
    TORCH_CHECK(c.size(-1) == m && c.size(-2) == m, "c must be the square matrix [..., m, m] with m = ", m,
                ", but got shape ", c.sizes());
    for (int64_t i = 0; i + 2 < a.dim(); ++i) {
        TORCH_CHECK(a.size(i) == c.size(i), "the batch-axis of a and c must be the same, but got ", a.sizes(), " vs ",
                    c.sizes());
    }

    TORCH_CHECK(fill_mode == "full",
                "fill_mode only supports \"full\" currently, \"up\"/\"low\" are not implemented, but got ", fill_mode);

    // Normalize the scalars to float32: the aclnn layer only accepts
    // FLOAT/FLOAT16/BFLOAT16 scalars, while Python floats arrive as double.
    c10::optional<at::Scalar> alpha_scalar;
    if (alpha.has_value() && alpha->defined()) {
        alpha_scalar = alpha->to<float>();
    }
    c10::optional<at::Scalar> beta_scalar;
    if (beta.has_value() && beta->defined()) {
        beta_scalar = beta->to<float>();
    }

    // The same tensor c is bound as both the c input and the c output (the
    // aclnn layer aliases them to one device buffer, in-place update).
    ACLNN_CMD(aclnnGemmSyrk, a, c, alpha_scalar, beta_scalar, transpose_x, fill_mode);

    return c;
}

} // namespace matmul
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("gemm_syrk", &cann_ops_nn::matmul::gemm_syrk,
          "GemmSyrk operator on NPU: C = alpha * (A @ A^T) + beta * C, in-place on C (returns C)");
}
