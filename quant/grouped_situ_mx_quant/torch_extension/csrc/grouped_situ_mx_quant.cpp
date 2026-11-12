/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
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
// Situ激活gate/up拆分因子：x最后一维为2H，激活输出最后一维为H
constexpr int64_t kSplitFactor = 2;
// MX量化块大小：每32个元素共享一个scale；scale最后一维对齐数=2
constexpr int64_t kMxBlockSize = 32;
constexpr int64_t kScaleAlignNum = 2;

void CheckNpuTensor(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(torch_npu::utils::is_npu(tensor), name, " must be on NPU device");
}

bool TensorAbsent(const c10::optional<at::Tensor>& tensor) { return !tensor.has_value() || !tensor->defined(); }
} // namespace

std::tuple<at::Tensor, at::Tensor> grouped_situ_mx_quant(const at::Tensor& x,
                                                         const c10::optional<at::Tensor>& expert_tokens,
                                                         const c10::optional<at::Tensor>& weight, double beta,
                                                         double alpha, bool high_precision, bool activate_left)
{
    // 入参校验：设备/维度/数据类型/取值范围；更全的约束由 aclnn 壳防呆拦截。
    // expert_tokens 可选（owner 决策）：不传 = 全行模式（所有行参与计算，由
    // kernel fullRowsMode 处理）；传 = recipes 分组稀疏语义（sum 钳制 + padding 跳行）。
    const bool isGrouped = !TensorAbsent(expert_tokens);
    const bool hasWeight = !TensorAbsent(weight);
    CheckNpuTensor(x, "x");
    TORCH_CHECK(x.dim() >= 1, "x must be at least 1-dimensional, but got ", x.dim());
    const int64_t lastDim = x.size(x.dim() - 1);
    const int64_t epr = lastDim / kSplitFactor;
    TORCH_CHECK(lastDim > 0 && lastDim % kSplitFactor == 0, "x last dim must be positive and even, but got ", lastDim);
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "x dtype must be float16 or bfloat16, but got ", x.scalar_type());
    if (isGrouped) {
        TORCH_CHECK(expert_tokens->scalar_type() == at::kLong, "expert_tokens must be int64, but got ",
                    expert_tokens->scalar_type());
    }
    if (hasWeight) {
        TORCH_CHECK(weight->scalar_type() == at::kFloat, "weight must be float32, but got ", weight->scalar_type());
    }
    TORCH_CHECK(beta > 0.0, "beta must be greater than 0, but got ", beta);
    TORCH_CHECK(alpha > 0.0, "alpha must be greater than 0, but got ", alpha);

    // 输出y：shape与x一致，最后一维减半（gate/up激活输出）
    auto yShape = op_infer::array_to_small_vector(x.sizes());
    yShape[x.dim() - 1] = epr;

    // 输出mxscale：最后一维替换为ceil(EPR / 64)，再追加长度为kScaleAlignNum的维度
    constexpr int64_t scaleGroupSize = kScaleAlignNum * kMxBlockSize;
    auto mxscaleShape = yShape;
    mxscaleShape[x.dim() - 1] = (epr + scaleGroupSize - 1) / scaleGroupSize;
    mxscaleShape.push_back(kScaleAlignNum);

    // y固定e4m3fn、mxscale固定e8m0。均用at::empty按目标dtype直接申请：
    // NPU zero_算子不支持FP8/E8M0 dtype，禁止用at::zeros初始化FP8类输出。
    at::Tensor y = at::empty(yShape, x.options().dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor mxscale = at::empty(mxscaleShape, x.options().dtype(at::ScalarType::Float8_e8m0fnu));

    // 拉起aclnnGroupedSituMxQuant kernel，入参顺序与aclnn接口定义一致。
    // 注意：aclnn C接口的浮点标量原型为double（勿按文档float截断，否则按ABI错位读参）。
    ACLNN_CMD(aclnnGroupedSituMxQuant, x, expert_tokens, weight, beta, alpha, high_precision, activate_left, y,
              mxscale);

    return std::make_tuple(y, mxscale);
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("grouped_situ_mx_quant", &cann_ops_nn::quant::grouped_situ_mx_quant, "GroupedSituMxQuant on NPU");
}
