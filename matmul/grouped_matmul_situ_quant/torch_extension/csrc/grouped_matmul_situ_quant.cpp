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
 * \brief Torch extension wrapper of aclnnGroupedMatmulSituQuant (integer W4A8 or
 *        MXFP8 x MXFP4 grouped matmul + Situ + INT8 quant, ascend950).
 *
 * Follows the pattern of quant_matmul_activation_quant/torch_extension. Two
 * business-side input conventions are handled here:
 *   - weight: either the legacy C0=64 KN-NZ int4 carrier (torch int32 5D
 *     (E, ceil(N/64), ceil(K/16), 16, 8)), or a model-load-time pre-expanded
 *     C0=32 INT8 NZ carrier (torch int8 5D (E, ceil(N/32), ceil(K/16), 16, 32)).
 *     The latter skips the per-inference INT4 expansion and is the low-latency path.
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
constexpr int64_t NZ_INT8_N0 = 32;       // int8 elements per N block (C0=32)
constexpr int64_t NZ_K0 = 16;            // K rows per K block
constexpr int64_t NZ_WORDS_PER_KROW = 8; // 64 nibbles / 8 per uint32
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

// Build a logical (E,K,N) FRACTAL_NZ aclTensor over either packed INT4 C0=64
// or pre-expanded INT8 C0=32 carrier storage.
aclTensor* CreateNzWeightTensor(const at::Tensor& carrier, int64_t e, int64_t k, int64_t n)
{
    static const auto aclCreateTensor = GET_OP_API_FUNC(CreateTensor);
    TORCH_CHECK(aclCreateTensor != nullptr, "aclCreateTensor is not available.");

    const std::vector<int64_t> viewShape = {e, k, n};
    const std::vector<int64_t> viewStrides = ContiguousStrides(viewShape);
    const bool preExpanded = carrier.scalar_type() == at::kChar;
    const int64_t innerN = preExpanded ? NZ_INT8_N0 : NZ_N0;
    const int64_t n1 = (n + innerN - 1) / innerN;
    const int64_t k2 = (k + NZ_K0 - 1) / NZ_K0;
    const std::vector<int64_t> storageShape = {e, n1, k2, NZ_K0, innerN};
    const aclDataType dtype = preExpanded ? ACL_INT8 : ACL_INT4;

    return aclCreateTensor(viewShape.data(), viewShape.size(), dtype, viewStrides.data(), 0,
                           ACL_FORMAT_FRACTAL_NZ, storageShape.data(), storageShape.size(),
                           const_cast<void*>(carrier.data_ptr()));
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

// Create a base-format aclTensor whose storage dims are the tensor's ORIGINAL
// multi-dimensional shape instead of the flattened element count.
//
// Why: the default TensorWrapper path goes through aclnn_common.h
// PrepareTensorMeta, which records base-format (ND/NCL) tensors with
// storageDims = [total_elements]. The op profiler (msprof) reports those
// storage dims, so the operator shows up as "3670016;...;86016;1024;14"
// instead of the business shapes. Passing the true blocking (same base
// pointer, same total bytes, identical memory contract) makes the op record
// match the A3 pre-fusion baseline interface conventions:
//   x         (M, K)      INT8   ND     (baseline: "1024,3584" INT8 ND)
//   deq_scale (E, 1, N)   UINT64 NCL    (baseline weight_scale_bx "14,1,6144" UINT64 NCL)
//   y         (M, N/2)    INT8   ND
// The weight keeps its 3D logical view + 5D NZ storage (physical fractal
// layout), exactly like the baseline "14,3584,6144" INT4 FRACTAL_NZ.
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
        case 3:
            format = ACL_FORMAT_NCL; // matches the baseline weight_scale_bx convention
            break;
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
    return aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, format, shape.data(),
                           shape.size(), const_cast<void*>(tensor.data_ptr()));
}

void ParseWeightDims(const at::Tensor& carrier, const c10::optional<std::vector<int64_t>>& weightDims, int64_t& e,
                     int64_t& k, int64_t& n)
{
    const bool mxFp4 = carrier.scalar_type() == at::kFloat4_e2m1fn_x2 || carrier.scalar_type() == at::kByte;
    if (mxFp4) {
        TORCH_CHECK(weightDims.has_value(), "MXFP4 weight requires weight_dims=(E,K,N).");
        const auto& dims = weightDims.value();
        TORCH_CHECK(dims.size() == 3, "weight_dims must be (E, K, N), got size ", dims.size());
        e = dims[0];
        k = dims[1];
        n = dims[2];
        TORCH_CHECK(e > 0 && k > 0 && n > 0, "weight_dims must be positive.");
        TORCH_CHECK(k % 64 == 0 && n % 64 == 0,
                    "MXFP8xMXFP4 minimal path requires K and N multiples of 64, got K=", k, " N=", n);
        const int64_t expectedBytes = e * k * n / 2;
        const int64_t actualBytes = carrier.numel() * static_cast<int64_t>(carrier.element_size());
        TORCH_CHECK(actualBytes == expectedBytes, "MXFP4 carrier bytes (", actualBytes,
                    ") must equal E*K*N/2 (", expectedBytes, ").");
        return;
    }

    TORCH_CHECK(carrier.dim() == NZ_CARRIER_RANK, "integer weight_carrier must be a 5D NZ carrier, got rank ",
                carrier.dim());
    const bool packedInt4 = carrier.scalar_type() == at::kInt;
    const bool preExpanded = carrier.scalar_type() == at::kChar;
    TORCH_CHECK(packedInt4 || preExpanded,
                "weight_carrier must be packed int32/INT4 or pre-expanded int8, got ", carrier.scalar_type());
    TORCH_CHECK(carrier.is_contiguous(), "weight_carrier must be contiguous.");
    const int64_t innerN = preExpanded ? NZ_INT8_N0 : NZ_N0;
    const int64_t trailingN = preExpanded ? NZ_INT8_N0 : NZ_WORDS_PER_KROW;
    if (weightDims.has_value()) {
        const auto& dims = weightDims.value();
        TORCH_CHECK(dims.size() == 3, "weight_dims must be (E, K, N), got size ", dims.size());
        e = dims[0];
        k = dims[1];
        n = dims[2];
        TORCH_CHECK(e > 0 && k > 0 && n > 0, "weight_dims must be positive, got (", e, ", ", k, ", ", n, ")");
        const int64_t expectN1 = (n + innerN - 1) / innerN;
        const int64_t expectK2 = (k + NZ_K0 - 1) / NZ_K0;
        TORCH_CHECK(carrier.size(0) == e && carrier.size(1) == expectN1 && carrier.size(2) == expectK2 &&
                        carrier.size(3) == NZ_K0 && carrier.size(4) == trailingN,
                    "weight_carrier shape (", carrier.size(0), ", ", carrier.size(1), ", ", carrier.size(2), ", ",
                    carrier.size(3), ", ", carrier.size(4), ") does not match weight_dims (E=", e, ", K=", k,
                    ", N=", n, ")");
        return;
    }
    // Derive from the carrier: exact when K and N are aligned to the carrier's C0.
    e = carrier.size(0);
    n = carrier.size(1) * innerN;
    k = carrier.size(2) * NZ_K0;
    TORCH_CHECK(carrier.size(3) == NZ_K0 && carrier.size(4) == trailingN,
                "weight_carrier trailing dims must be (16, ", trailingN, "), got (", carrier.size(3), ", ",
                carrier.size(4), ")");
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
    const bool isMx = weightCarrier.scalar_type() == at::kFloat4_e2m1fn_x2 ||
                      weightCarrier.scalar_type() == at::kByte;
    TORCH_CHECK(n % 2 == 0, "weight N (", n, ") must be even for the Situ gate/up split.");

    TORCH_CHECK(x.dim() == 2, "x must be 2D (totalM, K), got rank ", x.dim());
    TORCH_CHECK((isMx && (x.scalar_type() == at::kFloat8_e4m3fn || x.scalar_type() == at::kByte)) ||
                    (!isMx && x.scalar_type() == at::kChar),
                "MX x must be float8_e4m3fn or uint8 raw E4M3 codes; integer x must be int8; got ",
                x.scalar_type());
    const int64_t totalM = x.size(0);
    TORCH_CHECK(x.size(1) == k, "x K (", x.size(1), ") must equal weight K (", k, ").");

    if (isMx) {
        const int64_t scaleK = k / 32;
        const bool scaleBIsE8M0 = deqScale.scalar_type() == at::kFloat8_e8m0fnu ||
                                  deqScale.scalar_type() == at::kByte;
        const bool scaleAIsE8M0 = perTokenScale.scalar_type() == at::kFloat8_e8m0fnu ||
                                  perTokenScale.scalar_type() == at::kByte;
        TORCH_CHECK(scaleBIsE8M0,
                    "MX scaleB must be float8_e8m0fnu or a uint8 raw-code carrier.");
        TORCH_CHECK(scaleAIsE8M0,
                    "MX scaleA must be float8_e8m0fnu or a uint8 raw-code carrier.");
        TORCH_CHECK(deqScale.numel() == e * n * scaleK, "MX scaleB numel must equal E*N*(K/32).");
        TORCH_CHECK(perTokenScale.numel() == totalM * scaleK, "MX scaleA numel must equal M*(K/32).");
    } else {
        TORCH_CHECK(deqScale.scalar_type() == at::kLong, "deq_scale must be an int64 tensor holding the encoded "
                                                         "uint64 FixPipe scales, got ",
                    deqScale.scalar_type());
        TORCH_CHECK(deqScale.numel() == e * n, "deq_scale numel (", deqScale.numel(), ") must equal E*N (", e * n,
                    ").");
        TORCH_CHECK(perTokenScale.scalar_type() == at::kFloat, "per_token_scale must be float32.");
        TORCH_CHECK(perTokenScale.numel() == totalM, "per_token_scale numel (", perTokenScale.numel(),
                    ") must equal totalM (", totalM, ").");
    }

    TORCH_CHECK(groupList.scalar_type() == at::kLong, "group_list must be int64.");
    TORCH_CHECK(groupList.numel() == e, "group_list numel (", groupList.numel(), ") must equal E (", e, ").");

    auto y = at::empty({totalM, n / 2}, at::TensorOptions().dtype(at::kChar).device(x.device()));
    auto yScale = at::empty({totalM}, at::TensorOptions().dtype(at::kFloat).device(x.device()));

    // Base-format tensors are created with their ORIGINAL shapes as both view and
    // storage dims (see CreateAclTensorWithTrueStorage) so the operator is recorded
    // and profiled with the business shapes - x (M,K) INT8 ND, deq_scale (E,1,N)
    // UINT64 NCL, y (M,N/2) INT8 ND - matching the A3 pre-fusion baseline interface.
    // 1-D tensors (per_token_scale, group_list, y_scale) are unchanged by the
    // flattened-storage convention, so the wrapper path is equivalent for them and
    // provides the device anchor for ACLNN_CMD.
    aclTensor* xAcl = CreateAclTensorWithTrueStorage(x, isMx ? ACL_FLOAT8_E4M3FN : ACL_INT8);
    // vLLM exposes MX scaleB as a transposed logical view while intentionally
    // retaining the component's N-major physical storage.  Do not materialize
    // a contiguous copy in the forward path.
    aclTensor* deqScaleAcl = CreateAclTensorWithTrueStorage(
        deqScale, isMx ? ACL_FLOAT8_E8M0 : ACL_UINT64, !isMx);
    aclTensor* yAcl = CreateAclTensorWithTrueStorage(y, ACL_INT8);
    TensorWrapper perTokenScaleWrapper = {perTokenScale, isMx ? ACL_FLOAT8_E8M0 : ACL_FLOAT};
    TensorWrapper groupListWrapper = {groupList, ACL_INT64};
    TensorWrapper yScaleWrapper = {yScale, ACL_FLOAT};
    aclTensor* weightAcl = isMx ? CreateMxWeightTensor(weightCarrier, e, k, n) :
                                  CreateNzWeightTensor(weightCarrier, e, k, n);

    ACLNN_CMD(aclnnGroupedMatmulSituQuant, xAcl, weightAcl, deqScaleAcl, perTokenScaleWrapper,
              groupListWrapper, beta, linearBeta, activateLeft, groupListType, yAcl, yScaleWrapper);

    return std::make_tuple(y, yScale);
}
} // namespace matmul
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("grouped_matmul_situ_quant", &cann_ops_nn::matmul::grouped_matmul_situ_quant,
          "GroupedMatmulSituQuant on NPU");
}
