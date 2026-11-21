/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of the
 * CANN Open Software License Agreement Version 2.0.
 * Please refer to the License for details. You should have received a copy of the License along with
 * this program. If not, see <http://opensource.org/licenses/MIT>.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
 * PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * ============================================================================
 * fused_linear_cross_entropy_loss_grad — PyTorch 适配层（ST 测试工程 torch/）
 * ============================================================================
 * PyTorch 算子注册 + ACLNN 两段式封装：
 *   第一段（主线程）  ：分配全部内存（输出 tensor + workspace tensor）+
 *                      aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize
 *   第二段（lambda）  ：aclnnFusedLinearCrossEntropyLossGrad 经 OpCommand 入 queue
 *
 * 注册算子（namespace flceg）：
 *   1) flceg.forward —— 正常执行路径（matches_oracle 等计算类用例）：
 *      forward(grad, input, weight, targetMask, maskedTarget, labelSmoothing,
 *              logitsMax?, sumExpLogits?, softmax?) -> (inputGradOut, weightGradOut)
 *      输出由适配层按 spec shape_rule 分配：inputGradOut=[BT,H]、weightGradOut=[V,H]，
 *      dtype 跟随 input（spec outputs[].dtype_rule）。
 *      GetWorkspaceSize 失败抛 c10::Error（message 携带 aclnnStatus）。
 *
 *   2) flceg.forward_status —— 错误语义探测路径（SPC-ERR-001~010 错误码断言）：
 *      forward_status(grad, input, weight, targetMask, maskedTarget, labelSmoothing,
 *                     logitsMax?, sumExpLogits?, softmax?, inputGradOut, weightGradOut,
 *                     nullSlot) -> int
 *      仅执行第一段 GetWorkspaceSize，返回原始 aclnnStatus（161001/161002 精确断言，
 *      不执行第二段、不抛异常）。输出 tensor 由测试侧按用例构造（违规面即被测输入）。
 *      nullSlot ∈ [-1,7]：指定槽位向 aclnn 传 nullptr（SPC-ERR-008a~e 非可选输入
 *      空指针注入；5/6/7 也可由测试传 None 触发，双通道等价）。
 *
 * 可选输入（logitsMax/sumExp/softmax）以 Tensor?（std::optional<at::Tensor>）承载：
 *   softmax 非 None → 高性能模式（P=softmax 直通）；
 *   softmax 为 None → 省显存模式（logitsMax/sumExp 必须有效，否则 161001）。
 *
 * 【符号劫持防护】（C++ ST CMakeLists P2-6 先例、白盒 runner 同款）：
 *   官方 libopapi.so 内置同名算子 aclnnFusedLinearCrossEntropyLossGrad*（旧平台
 *   白名单 910B/910_93，Ascend950 调用被 361001 拦截）。构建时 vendor
 *   libcust_opapi.so 置于链接序列最前 + -Wl,--no-as-needed 强制保留（见 CMakeLists），
 *   运行时 rpath 指向 vendor lib 目录，保证 aclnn 符号优先解析到 vendors 实现。
 *
 * 数据管理：workspace 与输出内存均由 PyTorch tensor 承载（caching allocator
 * 流序语义保证入队后释放安全），不使用 aclrtMalloc/aclrtFree。
 *
 * 空指针数据兜底：numel==0 且 data_ptr()==nullptr 的空 tensor（BT=0）以 1 字节
 * 哑元 device tensor 提供合法指针（shape 仍为 [0,...]，与 C++ ST 的 32B 哑元路径
 * 同语义；keepalive 生命周期覆盖至 OpCommand 入队之后）。
 * ============================================================================
 */

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>

// 【头文件包含顺序——实测踩坑】torch_npu 头必须先于 CANN 的 acl/acl.h：
//   NPUStream.h -> NPUException.h -> AclInterface.h 引入 torch_npu 自带的 vendored
//   acl 头（third_party/acl/inc/acl/，含 aclmdlRICondTaskParams 等新类型）；vendored
//   acl_rt.h 与 CANN 9.0.1 的 acl_rt.h 共用 include guard INC_EXTERNAL_ACL_ACL_RT_H_，
//   若 CANN 头先包含，vendored acl_rt.h 被 guard 跳过 → AclInterface.h:262 的
//   aclmdlRICondTaskParams 未声明 → 编译失败（头版本错配）。
// 【vendored 头尾块类型缺失实测踩坑】torch_npu 2.14 dev 的 vendored acl_rt.h 尾部
//   （AclGraph RI API，行 3677+）引用 aclmdlRITask，但 vendored 与 CANN 9.0.1 头集中
//   均无该声明（dev wheel 头集不自洽；aclmdlRITaskParams 于行 617 已有声明，无需占位）。
//   本适配层不使用这些 API，以 void* 别名满足声明性编译；未引用对应符号，不影响链接。
typedef void *aclmdlRITask;

#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "acl/acl.h"
#include "aclnn_fused_linear_cross_entropy_loss_grad.h"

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
        case c10::ScalarType::Char:      return ACL_INT8;
        case c10::ScalarType::Int:       return ACL_INT32;
        case c10::ScalarType::Long:      return ACL_INT64;
        case c10::ScalarType::Half:      return ACL_FLOAT16;
        case c10::ScalarType::Float:     return ACL_FLOAT;
        case c10::ScalarType::Double:    return ACL_DOUBLE;
        case c10::ScalarType::Bool:      return ACL_BOOL;
        case c10::ScalarType::BFloat16:  return ACL_BF16;
        default: return ACL_DT_UNDEFINED;
    }
}

// ============================================================================
// 从 torch::Tensor 创建 aclTensor（保留真实 strides；空 tensor 哑元指针兜底）
// ============================================================================

struct TensorKeepalive {
    std::vector<at::Tensor> dummies;  // 空 tensor 的哑元 device tensor（BT=0）
};

aclTensor* CreateAclTensor(const at::Tensor& t, TensorKeepalive* keepalive) {
    const aclDataType dt = ScalarTypeToAclDType(t.scalar_type());
    TORCH_CHECK(dt != ACL_DT_UNDEFINED, "CreateAclTensor: unsupported dtype ",
                t.scalar_type());
    auto sizes = t.sizes().vec();
    auto strides = t.strides().vec();
    void* ptr = t.data_ptr();
    if (t.numel() == 0 && ptr == nullptr) {
        // 空 tensor（BT=0）data_ptr 可能为 nullptr：以 1 字节哑元提供合法 device 指针
        auto dummy = at::empty({1}, t.options());
        keepalive->dummies.push_back(dummy);
        ptr = dummy.data_ptr();
    }
    aclTensor* tensor = aclCreateTensor(
        sizes.data(), static_cast<int32_t>(sizes.size()), dt,
        strides.data(), t.storage_offset(), ACL_FORMAT_ND,
        sizes.data(), static_cast<int32_t>(sizes.size()), ptr);
    TORCH_CHECK(tensor != nullptr, "CreateAclTensor: aclCreateTensor failed for shape ",
                sizes);
    return tensor;
}

// ============================================================================
// 两段式封装：全部 aclTensor 描述符的持有与销毁
// ============================================================================

constexpr int kSlotNone = -1;  // nullSlot 无注入

struct OpWorkspace {
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    std::vector<aclTensor*> owned;   // 全部已创建的 aclTensor（销毁用）
    TensorKeepalive keepalive;       // 空 tensor 哑元（生命周期覆盖至入队后）

    ~OpWorkspace() {
        for (auto* t : owned) {
            if (t != nullptr) {
                aclDestroyTensor(t);
            }
        }
        owned.clear();
        executor = nullptr;  // executor 由两段式框架管理（错误路径无 executor）
    }

    void Own(aclTensor* t) {
        if (t != nullptr) {
            owned.push_back(t);
        }
    }
};

// 第一段：GetWorkspaceSize（nullSlot>=0 时对应槽位向 aclnn 传 nullptr）
int64_t CallGetWorkspaceSize(OpWorkspace* ws,
                             const at::Tensor& grad, const at::Tensor& input,
                             const at::Tensor& weight, const at::Tensor& targetMask,
                             const at::Tensor& maskedTarget, double labelSmoothing,
                             const std::optional<at::Tensor>& logitsMax,
                             const std::optional<at::Tensor>& sumExp,
                             const std::optional<at::Tensor>& softmax,
                             const at::Tensor& inputGradOut,
                             const at::Tensor& weightGradOut,
                             int64_t nullSlot) {
    auto* tGrad = (nullSlot == 0) ? nullptr : CreateAclTensor(grad, &ws->keepalive);
    auto* tInput = (nullSlot == 1) ? nullptr : CreateAclTensor(input, &ws->keepalive);
    auto* tWeight = (nullSlot == 2) ? nullptr : CreateAclTensor(weight, &ws->keepalive);
    auto* tMask = (nullSlot == 3) ? nullptr : CreateAclTensor(targetMask, &ws->keepalive);
    auto* tMt = (nullSlot == 4) ? nullptr : CreateAclTensor(maskedTarget, &ws->keepalive);
    auto* tMax = (logitsMax.has_value() && nullSlot != 5)
                     ? CreateAclTensor(*logitsMax, &ws->keepalive) : nullptr;
    auto* tSum = (sumExp.has_value() && nullSlot != 6)
                     ? CreateAclTensor(*sumExp, &ws->keepalive) : nullptr;
    auto* tSm = (softmax.has_value() && nullSlot != 7)
                    ? CreateAclTensor(*softmax, &ws->keepalive) : nullptr;
    auto* tIg = CreateAclTensor(inputGradOut, &ws->keepalive);
    auto* tWg = CreateAclTensor(weightGradOut, &ws->keepalive);
    ws->Own(tGrad);
    ws->Own(tInput);
    ws->Own(tWeight);
    ws->Own(tMask);
    ws->Own(tMt);
    ws->Own(tMax);
    ws->Own(tSum);
    ws->Own(tSm);
    ws->Own(tIg);
    ws->Own(tWg);

    return static_cast<int64_t>(aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(
        tGrad, tInput, tWeight, tMask, tMt, static_cast<float>(labelSmoothing),
        tMax, tSum, tSm, tIg, tWg, &ws->workspace_size, &ws->executor));
}

} // anonymous namespace

// ============================================================================
// Meta 实现：形状/类型推导（spec outputs[].shape_rule / dtype_rule）
// ============================================================================

static std::tuple<at::Tensor, at::Tensor> forward_meta(
    const at::Tensor& grad, const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& targetMask, const at::Tensor& maskedTarget,
    double labelSmoothing,
    const std::optional<at::Tensor>& logitsMaxOptional,
    const std::optional<at::Tensor>& sumExpLogitsOptional,
    const std::optional<at::Tensor>& softmaxOptional) {
    (void)grad;
    (void)targetMask;
    (void)maskedTarget;
    (void)labelSmoothing;
    (void)logitsMaxOptional;
    (void)sumExpLogitsOptional;
    (void)softmaxOptional;
    TORCH_CHECK(input.dim() == 2, "forward: input must be 2-D [BT,H], got ", input.sizes());
    TORCH_CHECK(weight.dim() == 2, "forward: weight must be 2-D [V,H], got ", weight.sizes());
    // inputGradOut = [BT, H]；weightGradOut = [V, H]（REQUIREMENTS §12 疑点 2 采纳）
    auto ig = at::empty({input.size(0), weight.size(1)}, input.options());
    auto wg = at::empty({weight.size(0), input.size(1)}, input.options());
    return std::make_tuple(std::move(ig), std::move(wg));
}

// ============================================================================
// NPU 实现：两段式 + OpCommand 入 queue（内存全由 PyTorch tensor 管理）
// ============================================================================

static std::tuple<at::Tensor, at::Tensor> forward_npu(
    const at::Tensor& grad, const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& targetMask, const at::Tensor& maskedTarget,
    double labelSmoothing,
    const std::optional<at::Tensor>& logitsMaxOptional,
    const std::optional<at::Tensor>& sumExpLogitsOptional,
    const std::optional<at::Tensor>& softmaxOptional) {
    const int64_t BT = input.size(0);
    const int64_t H = weight.size(1);
    const int64_t V = weight.size(0);
    // 输出预分配（spec shape_rule：inputGradOut=[BT,H]、weightGradOut=[V,H]）
    auto inputGradOut = at::empty({BT, H}, input.options());
    auto weightGradOut = at::empty({V, input.size(1)}, input.options());

    auto ws = std::make_unique<OpWorkspace>();
    const int64_t st = CallGetWorkspaceSize(ws.get(), grad, input, weight, targetMask,
                                             maskedTarget, labelSmoothing, logitsMaxOptional,
                                             sumExpLogitsOptional, softmaxOptional,
                                             inputGradOut, weightGradOut, kSlotNone);
    TORCH_CHECK(st == 0, "flceg.forward: GetWorkspaceSize failed, aclnnStatus=", st,
                " (161001=null_input, 161002=param_invalid)");

    torch::Tensor workspaceTensor;
    void* workspacePtr = nullptr;
    if (ws->workspace_size > 0) {
        workspaceTensor = torch::empty(
            {static_cast<int64_t>(ws->workspace_size)},
            torch::dtype(torch::kByte).device(input.device()));
        workspacePtr = workspaceTensor.data_ptr();
    }

    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    OpWorkspace* rawWs = ws.release();
    // RunOpApiV2 同步执行 lambda（op-plugin EXEC_NPU_V2 同款模式）：
    // 第二段失败经 TORCH_CHECK 抛 c10::Error 上抛到调用方
    auto aclCall = [rawWs, workspacePtr, workspaceTensor, aclStream]() -> int {
        const aclnnStatus status = aclnnFusedLinearCrossEntropyLossGrad(
            workspacePtr, rawWs->workspace_size, rawWs->executor, aclStream);
        delete rawWs;
        TORCH_CHECK(status == ACL_SUCCESS,
                    "flceg.forward: Run failed, aclnnStatus=", status);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("flceg_forward", aclCall);

    return std::make_tuple(std::move(inputGradOut), std::move(weightGradOut));
}

// ============================================================================
// NPU 实现：错误语义探测（仅第一段，返回原始 aclnnStatus）
// ============================================================================

static int64_t forward_status_npu(
    const at::Tensor& grad, const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& targetMask, const at::Tensor& maskedTarget,
    double labelSmoothing,
    const std::optional<at::Tensor>& logitsMaxOptional,
    const std::optional<at::Tensor>& sumExpLogitsOptional,
    const std::optional<at::Tensor>& softmaxOptional,
    const at::Tensor& inputGradOut, const at::Tensor& weightGradOut,
    int64_t nullSlot) {
    OpWorkspace ws;
    return CallGetWorkspaceSize(&ws, grad, input, weight, targetMask, maskedTarget,
                                 labelSmoothing, logitsMaxOptional, sumExpLogitsOptional,
                                 softmaxOptional, inputGradOut, weightGradOut, nullSlot);
}

// ============================================================================
// PyTorch 算子注册（namespace flceg）
// ============================================================================

TORCH_LIBRARY(flceg, m) {
    m.def("forward(Tensor grad, Tensor input, Tensor weight, Tensor targetMask, "
          "Tensor maskedTarget, float labelSmoothing, Tensor? logitsMaxOptional, "
          "Tensor? sumExpLogitsOptional, Tensor? softmaxOptional) "
          "-> (Tensor inputGradOut, Tensor weightGradOut)");
    m.def("forward_status(Tensor grad, Tensor input, Tensor weight, Tensor targetMask, "
          "Tensor maskedTarget, float labelSmoothing, Tensor? logitsMaxOptional, "
          "Tensor? sumExpLogitsOptional, Tensor? softmaxOptional, "
          "Tensor inputGradOut, Tensor weightGradOut, int nullSlot) -> int");
}

TORCH_LIBRARY_IMPL(flceg, Meta, m) {
    m.impl("forward", forward_meta);
}

TORCH_LIBRARY_IMPL(flceg, PrivateUse1, m) {
    m.impl("forward", forward_npu);
    m.impl("forward_status", forward_status_npu);
}
