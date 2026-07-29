/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file torch_adapter.cpp
 * @brief PyTorch 适配层 - fused_sgd ACLNN 两段式封装 + PyTorch 算子注册
 *
 * fused_sgd 是 aclnn-only 算子（无 torch_npu Python 绑定），本 adapter 从 PyTorch 侧
 * 直调 aclnn 两段式接口：
 *   aclnnFusedSgdGetWorkspaceSize(params, grads, momentumBuffer?, gradScale?, attrs..., &ws, &exec)
 *   aclnnFusedSgd(workspace, ws, exec, stream)
 *
 * 输入：3 个 DYNAMIC TensorList（params/grads/x=momentum_buffer，同索引 shape/dtype 一致）
 *       + 1 个 OPTIONAL 标量 grad_scale=[1]/float32。
 * 输出：全部 inplace —— params←θ_next、grads←g̃、y←v_{t+1}（y 别名输入 x）。
 *       adapter 直接在传入的 device tensor 上原地更新，并把这些 tensor 作为返回值回传。
 *
 * 三态空边界（对齐 docs/TEST.md §2.2）：
 *   - 空 List（size==0）→ no-op 成功返回（returns_empty）
 *   - 纯空 tensor list {{0}} → GetWorkspaceSize 返回 561103（raises_error），映射为 TORCH_CHECK 抛错
 *   - 混合 list {{0},{4}} → 跳过空槽、有效槽正常计算（matches_oracle）
 *
 * 内存管理：workspace 由 PyTorch tensor（torch::empty kByte）托管，不用 aclrtMalloc。
 *
 * 使用：
 *   import torch, torch_npu
 *   torch.ops.load_library("libtorch_adapter.so")
 *   op = torch.ops.fused_sgd.forward
 *   params_out, grads_out, y_out = op(params, grads, momentum_buffer, grad_scale,
 *                                     weight_decay, momentum, lr, dampening,
 *                                     nesterov, maximize, is_first_step)
 */

#include <vector>

#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>

#include "acl/acl.h"
#include "aclnn_fused_sgd.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#ifndef ACLNN_STATUS_DEFINED
typedef int aclnnStatus;
#define ACLNN_STATUS_DEFINED
#endif

namespace {

// ============================================================================
// PyTorch c10::ScalarType -> CANN aclDataType 映射
// ============================================================================

aclDataType ScalarTypeToAclDType(c10::ScalarType st) {
    switch (st) {
        case c10::ScalarType::Byte:     return ACL_UINT8;
        case c10::ScalarType::Char:     return ACL_INT8;
        case c10::ScalarType::Int:      return ACL_INT32;
        case c10::ScalarType::Long:     return ACL_INT64;
        case c10::ScalarType::Half:     return ACL_FLOAT16;
        case c10::ScalarType::Float:    return ACL_FLOAT;
        case c10::ScalarType::Double:   return ACL_DOUBLE;
        case c10::ScalarType::Bool:     return ACL_BOOL;
        case c10::ScalarType::BFloat16: return ACL_BF16;
        default:                        return ACL_DT_UNDEFINED;
    }
}

static std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

// 从裸指针创建 aclTensor（ND，contiguous）
aclTensor* CreateAclTensor(const void* data_ptr,
                           const std::vector<int64_t>& shape,
                           aclDataType dtype) {
    auto strides = ComputeStrides(shape);
    return aclCreateTensor(
        shape.data(), shape.size(), dtype,
        strides.data(), 0, ACL_FORMAT_ND,
        shape.data(), shape.size(),
        const_cast<void*>(data_ptr));
}

// ============================================================================
// TensorList 封装 -> aclTensorList
// 保存 aclTensor 指针数组，析构时统一释放。
// ============================================================================

struct AclListHolder {
    std::vector<aclTensor*> items;
    aclTensorList* list = nullptr;

    ~AclListHolder() {
        if (list) {
            aclDestroyTensorList(list);   // 释放 list 与其内 tensor
            list = nullptr;
            items.clear();
        } else {
            for (auto* t : items) {
                if (t) aclDestroyTensor(t);
            }
            items.clear();
        }
    }
};

// 由一组 device tensor 构造 aclTensorList（原地读写 data_ptr）。
// 允许 size==0（空 List）。空 tensor（numel==0）也会被建成 aclTensor 交给 host 侧决定行为，
// 以复现三态空边界的真机语义。
bool BuildAclTensorList(const std::vector<torch::Tensor>& tensors, AclListHolder& holder) {
    holder.items.reserve(tensors.size());
    for (const auto& t : tensors) {
        auto shape = t.sizes().vec();
        auto dtype = ScalarTypeToAclDType(t.scalar_type());
        if (dtype == ACL_DT_UNDEFINED) {
            return false;
        }
        aclTensor* at = CreateAclTensor(t.data_ptr(), shape, dtype);
        if (!at) {
            return false;
        }
        holder.items.push_back(at);
    }
    holder.list = aclCreateTensorList(holder.items.data(), holder.items.size());
    return holder.list != nullptr;
}

// ============================================================================
// Workspace 封装
// ============================================================================

struct OpWorkspace {
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    AclListHolder params;
    AclListHolder grads;
    AclListHolder momentum;
    aclTensor* grad_scale_acl = nullptr;

    ~OpWorkspace() {
        if (grad_scale_acl) { aclDestroyTensor(grad_scale_acl); grad_scale_acl = nullptr; }
        executor = nullptr;
        // params/grads/momentum holder 析构自动释放 aclTensorList
    }
};

} // anonymous namespace

// ============================================================================
// NPU 实现：两段式调用
// ============================================================================

static std::vector<std::vector<torch::Tensor>> forward_npu(
    std::vector<torch::Tensor> params,
    std::vector<torch::Tensor> grads,
    c10::optional<std::vector<torch::Tensor>> momentum_buffer_opt,
    c10::optional<torch::Tensor> grad_scale_opt,
    double weight_decay,
    double momentum,
    double lr,
    double dampening,
    bool nesterov,
    bool maximize,
    bool is_first_step) {

    // params / grads 必填非空指针（list 可为空 -> no-op）
    TORCH_CHECK(params.size() == grads.size(),
                "forward_npu: params/grads TensorList 长度不一致: ",
                params.size(), " vs ", grads.size());

    // 空 List（size==0）：no-op 成功返回（returns_empty），直接回传空 list。
    if (params.empty()) {
        return {std::vector<torch::Tensor>{}, std::vector<torch::Tensor>{}, std::vector<torch::Tensor>{}};
    }

    // 保证 contiguous（inplace 语义要求 data_ptr 可直接读写）
    for (auto& t : params) { t = t.contiguous(); }
    for (auto& t : grads) { t = t.contiguous(); }

    bool has_momentum = momentum_buffer_opt.has_value() && !momentum_buffer_opt->empty();
    std::vector<torch::Tensor> momentum_buffer;
    if (has_momentum) {
        momentum_buffer = momentum_buffer_opt.value();
        for (auto& t : momentum_buffer) { t = t.contiguous(); }
        TORCH_CHECK(momentum_buffer.size() == params.size(),
                    "forward_npu: momentum_buffer 长度须与 params 一致");
    }

    auto ws = std::make_unique<OpWorkspace>();

    TORCH_CHECK(BuildAclTensorList(params, ws->params), "forward_npu: 构造 params aclTensorList 失败");
    TORCH_CHECK(BuildAclTensorList(grads, ws->grads), "forward_npu: 构造 grads aclTensorList 失败");

    const aclTensorList* momentum_list = nullptr;
    if (has_momentum) {
        TORCH_CHECK(BuildAclTensorList(momentum_buffer, ws->momentum),
                    "forward_npu: 构造 momentum_buffer aclTensorList 失败");
        momentum_list = ws->momentum.list;
    }

    // grad_scale（OPTIONAL，恒 float32，shape=[1]）
    const aclTensor* grad_scale_tensor = nullptr;
    torch::Tensor grad_scale_contig;
    if (grad_scale_opt.has_value() && grad_scale_opt->numel() > 0) {
        grad_scale_contig = grad_scale_opt->contiguous();
        TORCH_CHECK(grad_scale_contig.scalar_type() == c10::ScalarType::Float,
                    "forward_npu: grad_scale 必须为 float32");
        auto gs_shape = grad_scale_contig.sizes().vec();
        ws->grad_scale_acl = CreateAclTensor(grad_scale_contig.data_ptr(), gs_shape, ACL_FLOAT);
        TORCH_CHECK(ws->grad_scale_acl != nullptr, "forward_npu: 构造 grad_scale aclTensor 失败");
        grad_scale_tensor = ws->grad_scale_acl;
    }

    // ---- 第一段：GetWorkspaceSize ----
    aclnnStatus status = aclnnFusedSgdGetWorkspaceSize(
        ws->params.list, ws->grads.list, momentum_list, grad_scale_tensor,
        static_cast<float>(weight_decay), static_cast<float>(momentum),
        static_cast<float>(lr), static_cast<float>(dampening),
        nesterov, maximize, is_first_step,
        &ws->workspace_size, &ws->executor);

    TORCH_CHECK(status == ACL_SUCCESS,
                "aclnnFusedSgdGetWorkspaceSize failed, aclnnStatus=", status);

    // workspace 由 PyTorch tensor 托管
    torch::Tensor workspace_tensor;
    void* workspace_ptr = nullptr;
    if (ws->workspace_size > 0) {
        workspace_tensor = torch::empty({static_cast<int64_t>(ws->workspace_size)},
                                        torch::dtype(torch::kByte).device(params[0].device()));
        workspace_ptr = workspace_tensor.data_ptr();
    }

    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);

    // ---- 第二段：execute（通过 OpCommand 异步入 queue）----
    OpWorkspace* ws_raw = ws.release();
    uint64_t ws_size = ws_raw->workspace_size;
    aclOpExecutor* exec = ws_raw->executor;

    auto acl_call = [ws_raw, workspace_ptr, ws_size, exec, acl_stream]() -> int {
        aclnnStatus st = aclnnFusedSgd(workspace_ptr, ws_size, exec, acl_stream);
        delete ws_raw;   // 执行完释放 aclTensorList / executor 相关封装
        return st == ACL_SUCCESS ? 0 : 1;
    };

    at_npu::native::OpCommand::RunOpApiV2("ascendc_fused_sgd", acl_call);

    // 输出全部 inplace：直接回传（params←θ_next、grads←g̃、y←momentum_buffer(v_{t+1})）
    std::vector<torch::Tensor> y_out = has_momentum ? momentum_buffer : std::vector<torch::Tensor>{};
    return {params, grads, y_out};
}

// ============================================================================
// Meta 函数：形状推导（inplace，输出 shape 透传输入）
// ============================================================================

static std::vector<std::vector<torch::Tensor>> forward_meta(
    std::vector<torch::Tensor> params,
    std::vector<torch::Tensor> grads,
    c10::optional<std::vector<torch::Tensor>> momentum_buffer_opt,
    c10::optional<torch::Tensor> grad_scale_opt,
    double weight_decay,
    double momentum,
    double lr,
    double dampening,
    bool nesterov,
    bool maximize,
    bool is_first_step) {
    TORCH_CHECK(params.size() == grads.size(),
                "forward_meta: params/grads 长度不一致");
    std::vector<torch::Tensor> y_out;
    if (momentum_buffer_opt.has_value()) {
        y_out = momentum_buffer_opt.value();
    }
    return {params, grads, y_out};
}

// ============================================================================
// PyTorch 算子注册
// ============================================================================

TORCH_LIBRARY_FRAGMENT(fused_sgd, m) {
    m.def(
        "forward(Tensor[] params, Tensor[] grads, Tensor[]? momentum_buffer, "
        "Tensor? grad_scale, float weight_decay, float momentum, float lr, "
        "float dampening, bool nesterov, bool maximize, bool is_first_step) "
        "-> Tensor[][]");
}

TORCH_LIBRARY_IMPL(fused_sgd, Meta, m) {
    m.impl("forward", forward_meta);
}

TORCH_LIBRARY_IMPL(fused_sgd, PrivateUse1, m) {
    m.impl("forward", forward_npu);
}
