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

#include <cstdint>
#include <string>

#include "../common/aclnn_common.h"

namespace cann_ops_nn {
namespace matmul {
namespace {
constexpr int64_t kBatchMatmulRank = 3;

void CheckInputTensor(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(torch_npu::utils::is_npu(tensor), name, " must be on NPU device");
    TORCH_CHECK(tensor.scalar_type() == at::kBFloat16, name, " dtype must be bfloat16");
    TORCH_CHECK(tensor.dim() == kBatchMatmulRank, name, " must be 3-dimensional, but got ", tensor.dim(), "-d");
    TORCH_CHECK(tensor.numel() > 0, name, " must not be empty");
}

void CheckTensorContract(const at::Tensor& x1, const at::Tensor& x2, const at::Tensor& bias)
{
    CheckInputTensor(x1, "x1");
    CheckInputTensor(x2, "x2");
    CheckInputTensor(bias, "bias");

    TORCH_CHECK(x1.device() == x2.device() && x1.device() == bias.device(),
                "x1, x2 and bias must be on the same NPU device");
    TORCH_CHECK(x1.size(0) == x2.size(0), "x1 and x2 batch dimensions must match");
    TORCH_CHECK(x1.size(2) == x2.size(1), "x1 K dimension must match x2 K dimension");
    TORCH_CHECK(bias.size(0) == x1.size(0) && bias.size(1) == x1.size(1) && bias.size(2) == x2.size(2),
                "bias shape must be [B, M, N]");
}
} // namespace

at::Tensor muon_bmm_scale_add(const at::Tensor& x1, const at::Tensor& x2, const at::Tensor& bias, double alpha,
                              double beta)
{
    CheckTensorContract(x1, x2, bias);

    const c10::SmallVector<int64_t, op_infer::SIZE> outputShape = {x1.size(0), x1.size(1), x2.size(2)};
    at::Tensor y = at::empty(outputShape, x1.options());

    const at::Scalar alphaScalar(alpha);
    const at::Scalar betaScalar(beta);
    c10::optional<at::Tensor> matmulBias = c10::nullopt;
    std::string fusedOpType = "fused_matmul_v2";
    int8_t cubeMathType = 0;
    const auto aclDtype = ConvertToAclDataType(x1.scalar_type());
    const TensorWrapper x1Nd{x1, aclDtype, ACL_FORMAT_ND};
    const TensorWrapper x2Nd{x2, aclDtype, ACL_FORMAT_ND};
    const TensorWrapper x3Nd{bias, aclDtype, ACL_FORMAT_ND};
    const TensorWrapper yNd{y, aclDtype, ACL_FORMAT_ND};
    ACLNN_CMD(aclnnFusedMatmulV2, x1Nd, x2Nd, matmulBias, x3Nd, alphaScalar, betaScalar, fusedOpType, cubeMathType,
              yNd);
    return y;
}

} // namespace matmul
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("muon_bmm_scale_add", &cann_ops_nn::matmul::muon_bmm_scale_add, "MuonBmmScaleAdd on NPU");
}
