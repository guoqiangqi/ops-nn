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
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace quant {
namespace {
// Situ激活gate/up拆分因子：x最后一维为2*EPR，激活输出最后一维为EPR
constexpr int64_t kSplitFactor = 2;
// MX量化块大小：每32个元素共享一个scale
constexpr int64_t kMxBlockSize = 32;
// mxscale最后一维交错因子：相邻两组的E8M0字节交错打包
constexpr int64_t kScaleAlignNum = 2;
// 整行kernel闭合域约束：EPR为256的倍数且不超过3072（UB整行缓冲不越界）
constexpr int64_t kEprMultiple = 256;
constexpr int64_t kEprMax = 3072;

void CheckNpuTensor(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(torch_npu::utils::is_npu(tensor), name, " must be on NPU device");
}
} // namespace

std::tuple<at::Tensor, at::Tensor> grouped_situ_mx_quant(const at::Tensor& x, const at::Tensor& expert_tokens,
                                                         double beta, double alpha, bool high_precision)
{
    // 入参校验：设备/维度/数据类型/取值范围。
    // 空Tensor与确定性shape类约束由aclnn外层校验拦截（返回161002）；
    // 非连续Tensor由def侧AutoContiguous处理。
    CheckNpuTensor(x, "x");
    CheckNpuTensor(expert_tokens, "expert_tokens");
    TORCH_CHECK(x.dim() >= 1, "x must be at least 1-dimensional, but got ", x.dim());
    const int64_t lastDim = x.size(x.dim() - 1);
    TORCH_CHECK(lastDim > 0 && lastDim % kSplitFactor == 0, "x last dim must be positive and even, but got ", lastDim);
    const int64_t epr = lastDim / kSplitFactor;
    TORCH_CHECK(epr % kEprMultiple == 0 && epr <= kEprMax, "EPR (x last dim / 2 = ", epr, ") must be a multiple of ",
                kEprMultiple, " and not exceed ", kEprMax);
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "x dtype must be float16 or bfloat16, but got ", x.scalar_type());
    TORCH_CHECK(expert_tokens.scalar_type() == at::kLong, "expert_tokens dtype must be int64, but got ",
                expert_tokens.scalar_type());
    TORCH_CHECK(beta > 0.0, "beta must be greater than 0, but got ", beta);
    TORCH_CHECK(alpha > 0.0, "alpha must be greater than 0, but got ", alpha);

    // 输出y：shape与x一致，最后一维减半
    auto yShape = op_infer::array_to_small_vector(x.sizes());
    yShape[x.dim() - 1] = epr;

    // 输出mxscale：最后一维替换为ceil(ceil(EPR/32)/2)，再追加长度为kScaleAlignNum的维度
    const int64_t groupCount = (epr + kMxBlockSize - 1) / kMxBlockSize;
    const int64_t scaleNum = (groupCount + kScaleAlignNum - 1) / kScaleAlignNum;
    auto mxScaleShape = yShape;
    mxScaleShape[x.dim() - 1] = scaleNum;
    mxScaleShape.push_back(kScaleAlignNum);

    // y为FP8_E4M3FN，mxscale为E8M0。两者均用at::empty按目标dtype直接申请：
    // NPU zero_算子不支持FP8/E8M0 dtype，禁止用at::zeros初始化FP8类输出；
    // ACLNN_CMD内部按scalar_type完成at::ScalarType->aclDataType的映射（E8M0->ACL_FLOAT8_E8M0）。
    at::Tensor y = at::empty(yShape, x.options().dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor mxScale = at::empty(mxScaleShape, x.options().dtype(at::ScalarType::Float8_e8m0fnu));

    // 拉起aclnnGroupedSituMxQuant kernel，入参顺序与aclnn接口定义一致。
    // 注意：aclnn C接口的浮点标量原型为double（与本仓其他算子一致，勿按文档float截断，
    // 否则按ABI错位读参会导致beta/alpha变为非正规数，激活结果错误）。
    ACLNN_CMD(aclnnGroupedSituMxQuant, x, expert_tokens, beta, alpha, high_precision, y, mxScale);

    return std::make_tuple(y, mxScale);
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("grouped_situ_mx_quant", &cann_ops_nn::quant::grouped_situ_mx_quant, "GroupedSituMxQuant on NPU");
}
