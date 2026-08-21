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
 * @brief apply_ftrl PyTorch 适配层 —— ACLNN 两段式调用 + PyTorch 算子注册。
 *
 * 被测接口：自定义算子包（vendor customize_nn）自动生成的 Inner ACLNN：
 *     aclnnInnerApplyFtrlGetWorkspaceSize / aclnnInnerApplyFtrl
 *   （部署包 op_api 头 aclnn_ops_nn_customize.h 为空聚合头，符号见 libcust_opapi.so；
 *     签名对齐 ops-nn/build/autogen/inner/aclnnInner_apply_ftrl.h，此处按 extern "C" 内联声明。）
 *
 * 算子语义（Inplace 逐元素 FTRL 更新，见 op_kernel/arch35/apply_ftrl.cpp）：
 *     输入  : var, accum, linear, grad, lr, l1, l2, lr_power
 *     写回  : var_out -> var 输出口；accum_out -> accum 输入 GM；linear_out -> linear 输入 GM
 *   即 var/accum/linear 三个 buffer 在 kernel 内被原地覆盖为更新结果。
 *
 * 适配层策略：对 var/accum/linear 各 clone 一份 NPU contiguous buffer 作为 Ref 端口，
 *   kernel 原地写回后，这三个 buffer 即 [var_out, accum_out, linear_out]，直接返回。
 *   grad/lr/l1/l2/lr_power 为只读输入。空 tensor（numel==0）按算子契约早退，直接返回 clone。
 *
 * 两段式 + 内存：主线程分配输出/workspace tensor（torch::empty，NPU 内存由 PyTorch 管理），
 *   GetWorkspaceSize 后经 OpCommand 入 queue 执行。
 *
 * 使用：
 *   import torch, torch_npu
 *   torch.ops.load_library("libtorch_adapter.so")
 *   vo, ao, lo = torch.ops.apply_ftrl.forward(var, accum, linear, grad, lr, l1, l2, lr_power)
 */

#include <vector>

#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>

#include "acl/acl.h"
#include "aclnn/acl_meta.h" // aclTensor / aclOpExecutor / aclCreateTensor / aclDestroyTensor
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#ifndef ACLNN_STATUS_DEFINED
typedef int aclnnStatus;
#define ACLNN_STATUS_DEFINED
#endif

// ============================================================================
// Inner ACLNN 两段式接口声明（对齐 autogen inner header；实现在 libcust_opapi.so）
// ============================================================================
extern "C" {
aclnnStatus aclnnInnerApplyFtrlGetWorkspaceSize(aclTensor* varRef, const aclTensor* accum, const aclTensor* linear,
                                                const aclTensor* grad, const aclTensor* lr, const aclTensor* l1,
                                                const aclTensor* l2, const aclTensor* lrPower, uint64_t* workspaceSize,
                                                aclOpExecutor** executor);

aclnnStatus aclnnInnerApplyFtrl(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}

namespace {

// ---------------------------------------------------------------------------
// PyTorch c10::ScalarType -> CANN aclDataType（本算子仅 fp32/fp16/bf16）
// ---------------------------------------------------------------------------
aclDataType ScalarTypeToAclDType(c10::ScalarType st)
{
    switch (st) {
        case c10::ScalarType::Half:
            return ACL_FLOAT16;
        case c10::ScalarType::Float:
            return ACL_FLOAT;
        case c10::ScalarType::BFloat16:
            return ACL_BF16;
        default:
            return ACL_DT_UNDEFINED;
    }
}

// ND 连续 strides
static std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

// 从裸指针创建 aclTensor（支持 0-D 标量：shape 为空 vector）
aclTensor* CreateAclTensor(const void* data_ptr, const std::vector<int64_t>& shape, aclDataType dtype)
{
    auto strides = ComputeStrides(shape);
    return aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                           shape.size(), const_cast<void*>(data_ptr));
}

// ---------------------------------------------------------------------------
// Workspace 封装（内存指针由 PyTorch tensor 管理，此处仅持 aclTensor 句柄）
// ---------------------------------------------------------------------------
struct OpWorkspace {
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclTensor* var = nullptr;
    aclTensor* accum = nullptr;
    aclTensor* linear = nullptr;
    aclTensor* grad = nullptr;
    aclTensor* lr = nullptr;
    aclTensor* l1 = nullptr;
    aclTensor* l2 = nullptr;
    aclTensor* lr_power = nullptr;

    ~OpWorkspace()
    {
        for (aclTensor** t : {&var, &accum, &linear, &grad, &lr, &l1, &l2, &lr_power}) {
            if (*t) {
                aclDestroyTensor(*t);
                *t = nullptr;
            }
        }
        executor = nullptr;
    }
};

} // anonymous namespace

// ============================================================================
// Meta 函数：形状/类型推导（3 输出与 var/accum/linear 同形同类型）
// ============================================================================
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> forward_meta(
    const torch::Tensor& var, const torch::Tensor& accum, const torch::Tensor& linear, const torch::Tensor& grad,
    const torch::Tensor& lr, const torch::Tensor& l1, const torch::Tensor& l2, const torch::Tensor& lr_power)
{
    TORCH_CHECK(var.sizes() == accum.sizes() && var.sizes() == linear.sizes() && var.sizes() == grad.sizes(),
                "apply_ftrl: var/accum/linear/grad must share shape");
    TORCH_CHECK(var.scalar_type() == accum.scalar_type() && var.scalar_type() == linear.scalar_type() &&
                    var.scalar_type() == grad.scalar_type(),
                "apply_ftrl: dtypes must match");
    return std::make_tuple(torch::empty_like(var), torch::empty_like(accum), torch::empty_like(linear));
}

// ============================================================================
// NPU 实现：clone Ref buffer -> 两段式 -> 原地写回 -> 返回 (var_o, accum_o, linear_o)
// ============================================================================
static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> forward_npu(
    const torch::Tensor& var, const torch::Tensor& accum, const torch::Tensor& linear, const torch::Tensor& grad,
    const torch::Tensor& lr, const torch::Tensor& l1, const torch::Tensor& l2, const torch::Tensor& lr_power)
{
    // var/accum/linear -> 各 clone 一份 contiguous NPU buffer，作为原地写回端口
    auto var_o = var.contiguous().clone();
    auto accum_o = accum.contiguous().clone();
    auto linear_o = linear.contiguous().clone();

    // 空 tensor（N=0）：算子契约 returns_empty，早退不下发 kernel（避免空指针端口）
    if (var.numel() == 0) {
        return std::make_tuple(var_o, accum_o, linear_o);
    }

    auto grad_c = grad.contiguous();
    auto lr_c = lr.contiguous();
    auto l1_c = l1.contiguous();
    auto l2_c = l2.contiguous();
    auto lrp_c = lr_power.contiguous();

    auto dtype = ScalarTypeToAclDType(var.scalar_type());
    TORCH_CHECK(dtype != ACL_DT_UNDEFINED, "apply_ftrl: unsupported dtype ", var.scalar_type());

    auto t_shape = var.sizes().vec(); // 四张量同 shape
    auto s_shape = lr.sizes().vec();  // 标量 shape（() 或 (1,)）

    auto ws = new OpWorkspace();
    ws->var = CreateAclTensor(var_o.data_ptr(), t_shape, dtype);
    ws->accum = CreateAclTensor(accum_o.data_ptr(), t_shape, dtype);
    ws->linear = CreateAclTensor(linear_o.data_ptr(), t_shape, dtype);
    ws->grad = CreateAclTensor(grad_c.data_ptr(), t_shape, dtype);
    ws->lr = CreateAclTensor(lr_c.data_ptr(), s_shape, dtype);
    ws->l1 = CreateAclTensor(l1_c.data_ptr(), l1_c.sizes().vec(), dtype);
    ws->l2 = CreateAclTensor(l2_c.data_ptr(), l2_c.sizes().vec(), dtype);
    ws->lr_power = CreateAclTensor(lrp_c.data_ptr(), lrp_c.sizes().vec(), dtype);

    TORCH_CHECK(ws->var && ws->accum && ws->linear && ws->grad && ws->lr && ws->l1 && ws->l2 && ws->lr_power,
                "apply_ftrl: CreateAclTensor failed");

    aclnnStatus status = aclnnInnerApplyFtrlGetWorkspaceSize(ws->var, ws->accum, ws->linear, ws->grad, ws->lr, ws->l1,
                                                             ws->l2, ws->lr_power, &ws->workspace_size, &ws->executor);
    TORCH_CHECK(status == ACL_SUCCESS, "apply_ftrl: GetWorkspaceSize failed, aclnnStatus=", status);

    torch::Tensor workspace_tensor;
    void* workspace_ptr = nullptr;
    if (ws->workspace_size > 0) {
        workspace_tensor = torch::empty({static_cast<int64_t>(ws->workspace_size)},
                                        torch::dtype(torch::kByte).device(var.device()));
        workspace_ptr = workspace_tensor.data_ptr();
    }

    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);
    auto acl_call = [ws, workspace_ptr, acl_stream]() -> int {
        aclnnStatus st = aclnnInnerApplyFtrl(workspace_ptr, ws->workspace_size, ws->executor, acl_stream);
        delete ws; // 释放 aclTensor 句柄（不影响已写回的 NPU buffer）
        return st == ACL_SUCCESS ? 0 : 1;
    };
    at_npu::native::OpCommand::RunOpApiV2("ascendc_apply_ftrl", acl_call);

    // var_o/accum_o/linear_o buffer 已被 kernel 原地写回为 [var_out, accum_out, linear_out]
    return std::make_tuple(var_o, accum_o, linear_o);
}

// ============================================================================
// PyTorch 算子注册
// ============================================================================
TORCH_LIBRARY_FRAGMENT(apply_ftrl, m)
{
    m.def("forward(Tensor var, Tensor accum, Tensor linear, Tensor grad, "
          "Tensor lr, Tensor l1, Tensor l2, Tensor lr_power) "
          "-> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(apply_ftrl, Meta, m) { m.impl("forward", forward_meta); }

TORCH_LIBRARY_IMPL(apply_ftrl, PrivateUse1, m) { m.impl("forward", forward_npu); }
