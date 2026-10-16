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
 * \brief MXFP8 x MXFP4-only Torch wrapper of aclnnGroupedMatmulSituQuant.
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
constexpr int64_t MX_K0 = 32;
constexpr int64_t MX_N0 = 16;

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }
    return strides;
}

// Build the exact ZN descriptor consumed by GroupedWeightPrologueMx.  A uint8
// tensor is accepted as an opaque byte carrier so callers can pass a model-load
// time format-cast result without another copy; native float4_e2m1fn_x2 is also
// accepted.  weight_dims supplies the logical (E,K,N) view in both cases.
aclTensor* CreateMxWeightTensor(const at::Tensor& carrier, int64_t e, int64_t k, int64_t n)
{
    static const auto aclCreateTensor = GET_OP_API_FUNC(CreateTensor);
    TORCH_CHECK(aclCreateTensor != nullptr, "aclCreateTensor is not available.");
    const std::vector<int64_t> viewShape = {e, k, n};
    const std::vector<int64_t> viewStrides = ContiguousStrides(viewShape);
    // ops-tensor format_weight_zn order: (E, K/32, N/16, 16, 32)
    // in FP4 elements; the last K0 axis is packed two values per byte.
    const std::vector<int64_t> storageShape = {e, k / MX_K0, n / MX_N0, MX_N0, MX_K0};
    return aclCreateTensor(viewShape.data(), viewShape.size(), ACL_FLOAT4_E2M1, viewStrides.data(), 0,
                           ACL_FORMAT_FRACTAL_NZ, storageShape.data(), storageShape.size(),
                           const_cast<void*>(carrier.data_ptr()));
}

// Preserve logical multi-dimensional shapes in ACL metadata. scaleB may be a
// non-contiguous logical view over the required N-major physical storage.
aclTensor* CreateAclTensorWithTrueStorage(const at::Tensor& tensor, aclDataType dtype,
                                          bool requireContiguous = true)
{
    static const auto aclCreateTensor = GET_OP_API_FUNC(CreateTensor);
    TORCH_CHECK(aclCreateTensor != nullptr, "aclCreateTensor is not available.");
    TORCH_CHECK(!requireContiguous || tensor.is_contiguous(), "tensor must be contiguous.");

    const auto sizes = tensor.sizes();
    const std::vector<int64_t> shape(sizes.begin(), sizes.end());
    const std::vector<int64_t> strides = ContiguousStrides(shape);
    aclFormat format = ACL_FORMAT_ND;
    switch (shape.size()) {
        case 4:
            format = ACL_FORMAT_NCHW;
            break;
        case 5:
            format = ACL_FORMAT_NCDHW;
            break;
        default:
            format = ACL_FORMAT_ND;
            break;
    }
    // Rank-3 MX scaleA and yScale are registered as ND in this fusion's
    // OpDef. Their rank alone must not silently change the format to NCL.
    return aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, format, shape.data(),
                           shape.size(), const_cast<void*>(tensor.data_ptr()));
}

void ParseWeightDims(const at::Tensor& carrier, const c10::optional<std::vector<int64_t>>& weightDims, int64_t& e,
                     int64_t& k, int64_t& n)
{
    TORCH_CHECK(carrier.scalar_type() == at::kFloat4_e2m1fn_x2 || carrier.scalar_type() == at::kByte,
                "weight_carrier must be native FLOAT4_E2M1 or uint8 raw packed codes.");
    TORCH_CHECK(carrier.is_contiguous(), "weight_carrier must be contiguous.");
    TORCH_CHECK(weightDims.has_value(), "MXFP4 weight requires weight_dims=(E,K,N).");
    const auto& dims = weightDims.value();
    TORCH_CHECK(dims.size() == 3, "weight_dims must be (E, K, N), got size ", dims.size());
    e = dims[0];
    k = dims[1];
    n = dims[2];
    TORCH_CHECK(e > 0 && k > 0 && n > 0, "weight_dims must be positive.");
    TORCH_CHECK(k % 64 == 0 && n % 64 == 0,
                "MXFP8xMXFP4 requires K and N multiples of 64, got K=", k, " N=", n);
    const int64_t expectedBytes = e * k * n / 2;
    const int64_t actualBytes = carrier.numel() * static_cast<int64_t>(carrier.element_size());
    TORCH_CHECK(actualBytes == expectedBytes, "MXFP4 carrier bytes (", actualBytes,
                ") must equal E*K*N/2 (", expectedBytes, ").");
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
    TORCH_CHECK(x.scalar_type() == at::kFloat8_e4m3fn || x.scalar_type() == at::kByte,
                "x must be float8_e4m3fn or uint8 raw E4M3 codes; got ",
                x.scalar_type());
    const int64_t totalM = x.size(0);
    TORCH_CHECK(x.size(1) == k, "x K (", x.size(1), ") must equal weight K (", k, ").");

    const int64_t scaleK = k / 32;
    TORCH_CHECK(deqScale.scalar_type() == at::kFloat8_e8m0fnu || deqScale.scalar_type() == at::kByte,
                "scaleB must be float8_e8m0fnu or uint8 raw codes.");
    TORCH_CHECK(perTokenScale.scalar_type() == at::kFloat8_e8m0fnu || perTokenScale.scalar_type() == at::kByte,
                "scaleA must be float8_e8m0fnu or uint8 raw codes.");
    TORCH_CHECK(deqScale.dim() == 4 && deqScale.size(0) == e && deqScale.size(1) == n &&
                    deqScale.size(2) == k / 64 && deqScale.size(3) == 2,
                "scaleB must have shape [E,N,K/64,2].");
    TORCH_CHECK(perTokenScale.dim() == 3 && perTokenScale.size(0) == totalM &&
                    perTokenScale.size(1) == k / 64 && perTokenScale.size(2) == 2,
                "scaleA must have shape [M,K/64,2].");
    TORCH_CHECK(deqScale.numel() == e * n * scaleK, "scaleB numel must equal E*N*(K/32).");
    TORCH_CHECK(perTokenScale.numel() == totalM * scaleK, "scaleA numel must equal M*(K/32).");

    TORCH_CHECK(groupList.scalar_type() == at::kLong, "group_list must be int64.");
    TORCH_CHECK(groupList.numel() == e, "group_list numel (", groupList.numel(), ") must equal E (", e, ").");

    const int64_t outputWidth = n / 2;
    // Raw byte carriers keep this extension usable on torch_npu versions that
    // expose E8M0 only as an ACL enum.  The ACL descriptors below carry the
    // real FP8/E8M0 mathematical dtype without a data copy.
    auto y = at::empty({totalM, outputWidth}, at::TensorOptions().dtype(at::kByte).device(x.device()));
    auto yScale = at::empty({totalM, (outputWidth + 63) / 64, 2},
                            at::TensorOptions().dtype(at::kByte).device(x.device()));

    // Keep logical shapes in ACL metadata instead of flattening storage dims;
    // this also makes profiler records match the MX business interface.
    aclTensor* xAcl = CreateAclTensorWithTrueStorage(x, ACL_FLOAT8_E4M3FN);
    // vLLM exposes MX scaleB as a transposed logical view while intentionally
    // retaining the component's N-major physical storage.  Do not materialize
    // a contiguous copy in the forward path.
    aclTensor* deqScaleAcl = CreateAclTensorWithTrueStorage(
        deqScale, ACL_FLOAT8_E8M0, false);
    aclTensor* perTokenScaleAcl = CreateAclTensorWithTrueStorage(perTokenScale, ACL_FLOAT8_E8M0);
    // Keep one TensorWrapper argument so ACLNN_CMD can discover the NPU device.
    // groupList is rank-1, therefore its generic storage shape remains [E].
    TensorWrapper groupListWrapper = {groupList, ACL_INT64};
    aclTensor* yAcl = CreateAclTensorWithTrueStorage(y, ACL_FLOAT8_E4M3FN);
    aclTensor* yScaleAcl = CreateAclTensorWithTrueStorage(yScale, ACL_FLOAT8_E8M0);
    aclTensor* weightAcl = CreateMxWeightTensor(weightCarrier, e, k, n);

    // Do not use the generic TensorWrapper for MX scale tensors here.  For a
    // base-format PyTorch tensor it records storageDims as a flattened
    // [storage_numel] buffer.  Host tiling consumes the ACL origin/storage
    // metadata, so scaleA would arrive as rank 1 even though its PyTorch view
    // is [M,K/64,2].  The explicit descriptors preserve both view and storage
    // rank without copying data.
    ACLNN_CMD(aclnnGroupedMatmulSituQuant, xAcl, weightAcl, deqScaleAcl, perTokenScaleAcl,
              groupListWrapper, beta, linearBeta, activateLeft, groupListType, yAcl, yScaleAcl);

    return std::make_tuple(y, yScale);
}
} // namespace matmul
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("grouped_matmul_situ_quant", &cann_ops_nn::matmul::grouped_matmul_situ_quant,
          "GroupedMatmulSituQuant on NPU");
}
