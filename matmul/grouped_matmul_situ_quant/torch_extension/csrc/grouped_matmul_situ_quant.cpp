/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file grouped_matmul_situ_quant.cpp
 * \brief Torch extension wrapper of aclnnGroupedMatmulSituQuant (MoE W4A8 grouped
 *        matmul + Situ activation + per-row dynamic INT8 quant, ascend950).
 *
 * Follows the pattern of quant_matmul_activation_quant/torch_extension. Two
 * business-side input conventions are handled here:
 *   - weight: passed as the legacy C0=64 KN-NZ int4 carrier, i.e. a torch int32
 *     5D tensor (E, ceil(N/64), ceil(K/16), 16, 8). The aclTensor is created with
 *     the logical 3D view (E, K, N), dtype INT4, format FRACTAL_NZ and the physical
 *     storage shape (E, ceil(N/64), ceil(K/16), 16, 64), sharing the carrier bytes
 *     (zero-copy, same convention as examples/arch35/test_aclnn_grouped_matmul_situ_quant.cpp).
 *   - deq_scale: fp32 scales pre-encoded into the 950 FixPipe uint64 convention
 *     (fp32 bits in the low 32 half-word, bit46 = M1 mode). Callers pass the encoded
 *     values in a torch int64 tensor (E, 1, N) which is reinterpreted as UINT64.
 */

#include <torch/extension.h>
#include "aclnn_common.h"

#if __has_include("aclnnop/aclnn_grouped_matmul_situ_quant.h")
#include "aclnnop/aclnn_grouped_matmul_situ_quant.h"
#endif

#include <tuple>
#include <vector>

namespace cann_ops_nn {
namespace matmul {
namespace {
constexpr int64_t NZ_CARRIER_RANK = 5;   // (E, n1, k2, 16, 8) int32 words
constexpr int64_t NZ_N0 = 64;            // int4 elements per N block (C0=64)
constexpr int64_t NZ_K0 = 16;            // K rows per K block
constexpr int64_t NZ_WORDS_PER_KROW = 8; // 64 nibbles / 8 per uint32

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }
    return strides;
}

// Build the INT4 FRACTAL_NZ aclTensor over the int32 carrier storage.
aclTensor* CreateInt4NzWeightTensor(const at::Tensor& carrier, int64_t e, int64_t k, int64_t n)
{
    static const auto aclCreateTensor = GET_OP_API_FUNC(CreateTensor);
    TORCH_CHECK(aclCreateTensor != nullptr, "aclCreateTensor is not available.");

    const std::vector<int64_t> viewShape = {e, k, n};
    const std::vector<int64_t> viewStrides = ContiguousStrides(viewShape);
    const int64_t n1 = (n + NZ_N0 - 1) / NZ_N0;
    const int64_t k2 = (k + NZ_K0 - 1) / NZ_K0;
    const std::vector<int64_t> storageShape = {e, n1, k2, NZ_K0, NZ_N0}; // int4 elements

    return aclCreateTensor(viewShape.data(), viewShape.size(), ACL_INT4, viewStrides.data(), 0,
                           ACL_FORMAT_FRACTAL_NZ, storageShape.data(), storageShape.size(),
                           const_cast<void*>(carrier.data_ptr()));
}

void ParseWeightDims(const at::Tensor& carrier, const c10::optional<std::vector<int64_t>>& weightDims, int64_t& e,
                     int64_t& k, int64_t& n)
{
    TORCH_CHECK(carrier.dim() == NZ_CARRIER_RANK, "weight_carrier must be the int32 5D NZ carrier "
                                                  "(E, ceil(N/64), ceil(K/16), 16, 8), got rank ",
                carrier.dim());
    TORCH_CHECK(carrier.scalar_type() == at::kInt, "weight_carrier must be int32, got ",
                carrier.scalar_type());
    TORCH_CHECK(carrier.is_contiguous(), "weight_carrier must be contiguous.");
    if (weightDims.has_value()) {
        const auto& dims = weightDims.value();
        TORCH_CHECK(dims.size() == 3, "weight_dims must be (E, K, N), got size ", dims.size());
        e = dims[0];
        k = dims[1];
        n = dims[2];
        TORCH_CHECK(e > 0 && k > 0 && n > 0, "weight_dims must be positive, got (", e, ", ", k, ", ", n, ")");
        const int64_t expectN1 = (n + NZ_N0 - 1) / NZ_N0;
        const int64_t expectK2 = (k + NZ_K0 - 1) / NZ_K0;
        TORCH_CHECK(carrier.size(0) == e && carrier.size(1) == expectN1 && carrier.size(2) == expectK2 &&
                        carrier.size(3) == NZ_K0 && carrier.size(4) == NZ_WORDS_PER_KROW,
                    "weight_carrier shape (", carrier.size(0), ", ", carrier.size(1), ", ", carrier.size(2), ", ",
                    carrier.size(3), ", ", carrier.size(4), ") does not match weight_dims (E=", e, ", K=", k,
                    ", N=", n, ")");
        return;
    }
    // Derive from the carrier: only exact when K % 16 == 0 and N % 64 == 0.
    e = carrier.size(0);
    n = carrier.size(1) * NZ_N0;
    k = carrier.size(2) * NZ_K0;
    TORCH_CHECK(carrier.size(3) == NZ_K0 && carrier.size(4) == NZ_WORDS_PER_KROW,
                "weight_carrier trailing dims must be (16, 8), got (", carrier.size(3), ", ", carrier.size(4), ")");
}
} // namespace

std::tuple<at::Tensor, at::Tensor> grouped_matmul_situ_quant(
    const at::Tensor& x, const at::Tensor& weightCarrier, const at::Tensor& deqScale,
    const at::Tensor& perTokenScale, const at::Tensor& groupList, double beta, double linearBeta,
    bool activateLeft, int64_t groupListType, const c10::optional<std::vector<int64_t>>& weightDims)
{
    int64_t e = 0;
    int64_t k = 0;
    int64_t n = 0;
    ParseWeightDims(weightCarrier, weightDims, e, k, n);
    TORCH_CHECK(n % 2 == 0, "weight N (", n, ") must be even for the Situ gate/up split.");

    TORCH_CHECK(x.dim() == 2, "x must be 2D (totalM, K), got rank ", x.dim());
    TORCH_CHECK(x.scalar_type() == at::kChar, "x must be int8, got ", x.scalar_type());
    const int64_t totalM = x.size(0);
    TORCH_CHECK(x.size(1) == k, "x K (", x.size(1), ") must equal weight K (", k, ").");

    TORCH_CHECK(deqScale.scalar_type() == at::kLong, "deq_scale must be an int64 tensor holding the encoded "
                                                     "uint64 FixPipe scales, got ",
                deqScale.scalar_type());
    TORCH_CHECK(deqScale.numel() == e * n, "deq_scale numel (", deqScale.numel(), ") must equal E*N (", e * n, ").");

    TORCH_CHECK(perTokenScale.scalar_type() == at::kFloat, "per_token_scale must be float32.");
    TORCH_CHECK(perTokenScale.numel() == totalM, "per_token_scale numel (", perTokenScale.numel(),
                ") must equal totalM (", totalM, ").");

    TORCH_CHECK(groupList.scalar_type() == at::kLong, "group_list must be int64.");
    TORCH_CHECK(groupList.numel() == e, "group_list numel (", groupList.numel(), ") must equal E (", e, ").");

    auto y = at::empty({totalM, n / 2}, at::TensorOptions().dtype(at::kChar).device(x.device()));
    auto yScale = at::empty({totalM}, at::TensorOptions().dtype(at::kFloat).device(x.device()));

    TensorWrapper xWrapper = {x, ACL_INT8};
    TensorWrapper deqScaleWrapper = {deqScale, ACL_UINT64};
    TensorWrapper perTokenScaleWrapper = {perTokenScale, ACL_FLOAT};
    TensorWrapper groupListWrapper = {groupList, ACL_INT64};
    TensorWrapper yWrapper = {y, ACL_INT8};
    TensorWrapper yScaleWrapper = {yScale, ACL_FLOAT};
    aclTensor* weightAcl = CreateInt4NzWeightTensor(weightCarrier, e, k, n);

    ACLNN_CMD(aclnnGroupedMatmulSituQuant, xWrapper, weightAcl, deqScaleWrapper, perTokenScaleWrapper,
              groupListWrapper, beta, linearBeta, activateLeft, groupListType, yWrapper, yScaleWrapper);

    return std::make_tuple(y, yScale);
}
} // namespace matmul
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("grouped_matmul_situ_quant", &cann_ops_nn::matmul::grouped_matmul_situ_quant,
          "GroupedMatmulSituQuant on NPU");
}
