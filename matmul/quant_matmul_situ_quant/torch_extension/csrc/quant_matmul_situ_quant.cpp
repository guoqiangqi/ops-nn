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
#include "aclnn_common.h"

namespace {
constexpr int64_t ALIGN_NUM = 2;
constexpr int64_t MX_BLOCK_SIZE = 32;
constexpr int64_t DEFAULT_SCALE_ALG = 0;
constexpr int64_t DTYPE_FLOAT4_E2M1 = static_cast<int64_t>(DType::FLOAT4_E2M1);
static const size_t OFFSET_32_BITS = 32;
static const size_t OFFSET_16_BITS = 16;
static const uint64_t GROUP_MAX = 65535UL;
static const size_t GROUP_DIM = 3;

int64_t CeilDiv(int64_t value, int64_t factor)
{
    int64_t value_num = 0;
    if (factor == 0) {
        return value_num;
    }
    if (value % factor == 0) {
        value_num = value / factor;
    } else {
        value_num = value / factor + 1;
    }

    return value_num;
}

int64_t check_and_get_group_size(at::IntArrayRef group_size_list)
{
    int64_t groups = 0;
    if (group_size_list.empty()) {
        return groups;
    }
    size_t group_dim = group_size_list.size();
    TORCH_CHECK(group_dim == GROUP_DIM, "group_sizes only support input with three elements, but got ", group_dim);
    int64_t group_m = static_cast<int64_t>(group_size_list[0]);
    int64_t group_n = static_cast<int64_t>(group_size_list[1]);
    int64_t group_k = static_cast<int64_t>(group_size_list[2]);
    bool invalid_group_param = ((group_m <= GROUP_MAX && group_m >= 0) && (group_n <= GROUP_MAX && group_n >= 0) &&
                                (group_k <= GROUP_MAX && group_k >= 0));
    TORCH_CHECK(invalid_group_param, "group param value must conform to range [0, 65535]");
    groups = static_cast<int64_t>((static_cast<uint64_t>(group_m) << OFFSET_32_BITS) +
                                  (static_cast<uint64_t>(group_n) << OFFSET_16_BITS) + static_cast<uint64_t>(group_k));
    return groups;
}

static bool IsTransposeLastTwoDims(const at::Tensor& tensor)
{
    if (tensor.dim() < 2 || tensor.dim() > 6) {
        return false;
    }
    int64_t dim1 = tensor.dim() - 1;
    int64_t dim2 = tensor.dim() - 2;
    if (tensor.stride(dim2) == 1 && tensor.stride(dim1) == tensor.size(dim2)) {
        int64_t tmpNxD = tensor.size(dim1) * tensor.size(dim2);
        for (int64_t batchDim = tensor.dim() - 3; batchDim >= 0; batchDim--) {
            if (tensor.stride(batchDim) != tmpNxD) {
                return false;
            }
            tmpNxD *= tensor.size(batchDim);
        }
        if (tensor.size(dim1) == 1 && tensor.size(dim2) == 1) {
            return false;
        }
        return true;
    }
    return false;
}

// 当前算子通路只支持非转置形态：transpose 标志固定 false，M/N 与 aclnn 侧推导口径一致。
constexpr bool TRANSPOSE_X1 = false;
constexpr bool TRANSPOSE_X2 = false;

// 与 infershape InferShape4QuantMatmulSituQuant 保持一致：
// M = x1.size(-2)，x2 逻辑内维为全宽 2N，输出逻辑 N 取其一半。返回 output_size = batch + [M, N]。
// isMXFP4：x1/x2 均为 FLOAT4_E2M1 时为真。fp4 在 torch 侧按打包字节存储（两元素/字节），
// 传入 aclnn 的 TensorWrapper 会用 CollectB4ShapeInfo 对尾维 ×FP4_IN_INT8 还原逻辑维；
// 因此这里必须先做同样的物理→逻辑还原，才能与 infershape 的逻辑口径对齐：
//   - M 取自 x1 倒数第二维（非打包维，phys == logical），无需折算（TRANSPOSE_X1 恒 false）；
//   - N 维（x2 尾维）为打包维，fp4 时 phys = logical/2，需 ×FP4_IN_INT8 还原逻辑融合宽度。
// 还原后再做 situ 融合折算 n = 逻辑融合宽度 / 2；fp4 下进一步要求逻辑 N 为偶数（输出再打包），
// 即逻辑融合宽度为 4 的倍数。fp8 保持原有 %2 校验，行为不变。
c10::SmallVector<int64_t, op_infer::SIZE> GetOutputSize(const at::Tensor& x1, const at::Tensor& x2, bool isMXFP4)
{
    auto x1_dim_num = x1.dim();
    auto x2_dim_num = x2.dim();

    int64_t x1_a = x1.size(x1_dim_num - 2);
    int64_t x2_b = x2.size(x2_dim_num - 1);

    int64_t m = 0;
    int64_t n = 0;

    if (isMXFP4) {
        bool transX1 = IsTransposeLastTwoDims(x1);
        bool transX2 = IsTransposeLastTwoDims(x2);
        m = !transX1 ? x1_a : x1_a * FP4_IN_INT8;
        n = transX2 ? x2_b : x2_b * FP4_IN_INT8;
    } else {
        m = x1_a;
        n = x2_b;
    }

    if (isMXFP4) {
        TORCH_CHECK(n % 4 == 0,
                    "fused x2 logical inner dim must be divisible by 4 when inputs are FLOAT4_E2M1, but got ", n);
    } else {
        TORCH_CHECK(n % 2 == 0, "fused x2 inner dim must be even, but got ", n);
    }
    // situ 融合权重布局：逻辑 x2 = [k, 2n]，输出逻辑 N 为融合宽度的一半。
    n = n / 2;

    c10::SmallVector<int64_t, op_infer::SIZE> output_size;
    auto x1_batch_num = x1_dim_num - 2;
    auto x2_batch_num = x2_dim_num - 2;
    auto max_batch_num = std::max(x1_batch_num, x2_batch_num);
    for (int64_t i = 0; i < max_batch_num; i++) {
        int64_t x1_idx = x1_batch_num - (max_batch_num - i);
        int64_t x2_idx = x2_batch_num - (max_batch_num - i);
        int64_t x1_dim = (x1_idx >= 0) ? x1.size(x1_idx) : 1;
        int64_t x2_dim = (x2_idx >= 0) ? x2.size(x2_idx) : 1;
        TORCH_CHECK(x1_dim == x2_dim || x1_dim == 1 || x2_dim == 1,
                    "batch dims are not broadcastable: x1 batch dim = ", x1_dim, ", x2 batch dim = ", x2_dim);
        output_size.push_back(std::max(x1_dim, x2_dim));
    }
    output_size.push_back(m);
    output_size.push_back(n);

    return output_size;
}

} // namespace

namespace cann_ops_nn {
namespace matmul {

std::tuple<at::Tensor, at::Tensor> quant_matmul_situ_quant(
    const at::Tensor& x1, const at::Tensor& x2, const at::Tensor& x2_scale, const c10::optional<at::Tensor>& x1_scale,
    const c10::optional<at::Tensor>& bias, c10::optional<int64_t> output_dtype, c10::optional<int64_t> x1_dtype,
    c10::optional<int64_t> x2_dtype, c10::optional<int64_t> x1scale_dtype, c10::optional<int64_t> x2scale_dtype,
    c10::optional<std::vector<int64_t>>& group_sizes, c10::string_view situ_type, bool activate_left, double beta,
    double linear_beta, c10::string_view quant_mode, c10::string_view round_mode, c10::optional<int64_t> scale_alg,
    double dst_type_max)
{
    int64_t x1_dtype_val = x1_dtype.value_or(0);
    int64_t x2_dtype_val = x2_dtype.value_or(0);
    bool isMXFP4 = x1_dtype_val == DTYPE_FLOAT4_E2M1 && x2_dtype_val == DTYPE_FLOAT4_E2M1;
    auto output_size = GetOutputSize(x1, x2, isMXFP4);

    c10::SmallVector<int64_t, op_infer::SIZE> scale_size = op_infer::array_to_small_vector(output_size);
    int64_t axis_change = output_size.size() - 1;
    int64_t dim_size = CeilDiv(scale_size[axis_change], MX_BLOCK_SIZE);
    dim_size = (dim_size + ALIGN_NUM - 1) / ALIGN_NUM;
    scale_size[axis_change] = dim_size;
    scale_size.emplace_back(ALIGN_NUM);

    at::Tensor output;
    aclDataType output_acltype;
    int64_t output_dtype_val = output_dtype.value_or(0);
    bool special_output_type = output_dtype_val == DTYPE_FLOAT4_E2M1;

    if (special_output_type) {
        // fp4 输出打包：torch 侧按 uint8 存储（两元素/字节），逻辑尾维需为偶数。
        // scale 已在上方按逻辑 N 计算，此处的 /2 仅影响 y 的物理存储，不改变 scale。
        int64_t last_dim_val = output_size[output_size.size() - 1];
        TORCH_CHECK(last_dim_val % 2 == 0,
                    "The last dim output shape must be divisible by 2 if output dtype is FLOAT4_E2M1");
        output_size[output_size.size() - 1] = last_dim_val / 2;
        output = at::empty(output_size, at::TensorOptions().dtype(c10::ScalarType::Byte).device(at::kPrivateUse1));
        output_acltype = GetAclDataType(output_dtype_val);
    } else if (output_dtype.has_value()) {
        output_acltype = GetAclDataType(output_dtype_val);
        at::ScalarType scalar_dtype;
        if (output_acltype == ACL_FLOAT8_E5M2) {
            scalar_dtype = at::ScalarType::Float8_e5m2;
        } else if (output_acltype == ACL_FLOAT8_E4M3FN) {
            scalar_dtype = at::ScalarType::Float8_e4m3fn;
        } else {
            TORCH_CHECK(false,
                        "unsupport output_dtype, only support output_dtype FLOAT8_E5M2, FLOAT8_E4M3FN or "
                        "FLOAT4_E2M1");
        }
        output = at::empty(output_size, at::TensorOptions().dtype(scalar_dtype).device(at::kPrivateUse1));
    } else {
        output_acltype = ConvertToAclDataType(x1.scalar_type());
        output = at::empty(output_size, at::TensorOptions().dtype(x1.scalar_type()).device(at::kPrivateUse1));
    }

    at::Tensor scale_cpu = at::zeros(scale_size, at::TensorOptions().dtype(c10::ScalarType::Float8_e8m0fnu));
    at::Tensor scale = scale_cpu.to(at::TensorOptions().device(at::kPrivateUse1));

    TensorWrapper output_wrapper = {output, output_acltype};
    TensorWrapper scale_wrapper = {scale, aclDataType::ACL_FLOAT8_E8M0};
    TensorWrapper x1_wrapper = {
        x1, x1_dtype.has_value() ? GetAclDataType(x1_dtype.value()) : ConvertToAclDataType(x1.scalar_type())};
    TensorWrapper x2_wrapper = {
        x2, x2_dtype.has_value() ? GetAclDataType(x2_dtype.value()) : ConvertToAclDataType(x2.scalar_type())};

    at::Tensor x1_scale_real = x1_scale.has_value() ? x1_scale.value() : at::Tensor();

    aclDataType x1_scale_acltype = ACL_DT_UNDEFINED;
    if (x1scale_dtype.has_value()) {
        x1_scale_acltype = GetAclDataType(x1scale_dtype.value());
    } else if (x1_scale_real.defined()) {
        x1_scale_acltype = ConvertToAclDataType(x1_scale_real.scalar_type());
    }
    TensorWrapper x1_scale_wrapper = {x1_scale_real, x1_scale_acltype};
    TensorWrapper x2_scale_wrapper = {x2_scale, x2scale_dtype.has_value() ?
                                                     GetAclDataType(x2scale_dtype.value()) :
                                                     ConvertToAclDataType(x2_scale.scalar_type())};

    int64_t scale_alg_optional = scale_alg.has_value() ? scale_alg.value() : DEFAULT_SCALE_ALG;

    at::IntArrayRef group_size_ref = group_sizes.has_value() ? at::IntArrayRef(group_sizes.value()) : at::IntArrayRef{};
    int64_t group_size = check_and_get_group_size(group_size_ref);

    char* situ_type_ptr = const_cast<char*>(situ_type.data());
    char* quant_mode_ptr = const_cast<char*>(quant_mode.data());
    char* round_mode_ptr = const_cast<char*>(round_mode.data());

    bool isX2Nz = at_npu::native::get_npu_format(x2) == static_cast<int64_t>(ACL_FORMAT_FRACTAL_NZ);
    if (isX2Nz) {
        ACLNN_CMD(aclnnQuantMatmulSituQuantWeightNz, x1_wrapper, x2_wrapper, x1_scale_wrapper, x2_scale_wrapper, bias,
                  TRANSPOSE_X1, TRANSPOSE_X2, group_size, situ_type_ptr, activate_left, beta, linear_beta, quant_mode_ptr,
                  round_mode_ptr, scale_alg_optional, dst_type_max, output_wrapper, scale_wrapper);
    } else {
        ACLNN_CMD(aclnnQuantMatmulSituQuant, x1_wrapper, x2_wrapper, x1_scale_wrapper, x2_scale_wrapper, bias,
                  TRANSPOSE_X1, TRANSPOSE_X2, group_size, situ_type_ptr, activate_left, beta, linear_beta, quant_mode_ptr,
                  round_mode_ptr, scale_alg_optional, dst_type_max, output_wrapper, scale_wrapper);
    }

    return std::make_tuple(output, scale);
}
} // namespace matmul
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("quant_matmul_situ_quant", &cann_ops_nn::matmul::quant_matmul_situ_quant, "QuantMatmulSituQuant on NPU");
}
