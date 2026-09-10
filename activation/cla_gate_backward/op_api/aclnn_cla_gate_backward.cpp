/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_cla_gate_backward.cpp
 * \brief ClaGateBackward level2 aclnn entry.
 */
#include "aclnn_cla_gate_backward.h"
#include "cla_gate_backward.h"
#include <cstring>
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn/aclnn_base.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const int64_t MAX_SUPPORT_DIM = 8;
constexpr const char* LAYOUT_TND = "TND";

static bool CheckLayoutValid(const char* layout)
{
    // layout 可选，缺省（nullptr）等价于 "TND"；当前仅支持 "TND"。
    if (layout == nullptr || std::strcmp(layout, LAYOUT_TND) == 0) {
        return true;
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "layout only supports \"TND\", but got %s.", layout);
    return false;
}

static bool CheckNotNull(const aclTensor* gradMerged, const aclTensor* globalOut, const aclTensor* localOut,
                         const aclTensor* globalGateLogits, const aclTensor* localGateLogits,
                         aclTensor* dGlobalOut, aclTensor* dLocalOut, aclTensor* dGlobalGateLogits,
                         aclTensor* dLocalGateLogits)
{
    OP_CHECK_NULL(gradMerged, return false);
    OP_CHECK_NULL(globalOut, return false);
    OP_CHECK_NULL(localOut, return false);
    OP_CHECK_NULL(globalGateLogits, return false);
    OP_CHECK_NULL(localGateLogits, return false);
    OP_CHECK_NULL(dGlobalOut, return false);
    OP_CHECK_NULL(dLocalOut, return false);
    OP_CHECK_NULL(dGlobalGateLogits, return false);
    OP_CHECK_NULL(dLocalGateLogits, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* gradMerged, const aclTensor* globalOut, const aclTensor* localOut,
                            const aclTensor* globalGateLogits, const aclTensor* localGateLogits,
                            const aclTensor* dGlobalOut, const aclTensor* dLocalOut,
                            const aclTensor* dGlobalGateLogits, const aclTensor* dLocalGateLogits)
{
    // 5 输入 dtype 必须在支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(gradMerged, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(globalOut, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(localOut, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(globalGateLogits, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(localGateLogits, DTYPE_SUPPORT_LIST, return false);

    // 高进高出：5 路输入同 dtype，输出与对应输入一致
    auto gradDtype = gradMerged->GetDataType();
    OP_CHECK(globalOut->GetDataType() == gradDtype && localOut->GetDataType() == gradDtype &&
                 globalGateLogits->GetDataType() == gradDtype &&
                 localGateLogits->GetDataType() == gradDtype,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "all input dtype must be the same as grad_merged."),
             return false);
    OP_CHECK(dGlobalOut->GetDataType() == gradDtype && dLocalOut->GetDataType() == gradDtype &&
                 dGlobalGateLogits->GetDataType() == gradDtype &&
                 dLocalGateLogits->GetDataType() == gradDtype,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "all output dtype must be the same as grad_merged."),
             return false);
    return true;
}

static bool CheckMaxDimension(const aclTensor* gradMerged, const aclTensor* globalOut, const aclTensor* localOut,
                              const aclTensor* globalGateLogits, const aclTensor* localGateLogits)
{
    OP_CHECK_MAX_DIM(gradMerged, MAX_SUPPORT_DIM, return false);
    OP_CHECK_MAX_DIM(globalOut, MAX_SUPPORT_DIM, return false);
    OP_CHECK_MAX_DIM(localOut, MAX_SUPPORT_DIM, return false);
    OP_CHECK_MAX_DIM(globalGateLogits, MAX_SUPPORT_DIM, return false);
    OP_CHECK_MAX_DIM(localGateLogits, MAX_SUPPORT_DIM, return false);
    return true;
}

static bool CheckShapeValid(const aclTensor* gradMerged, const aclTensor* globalOut, const aclTensor* localOut,
                            const aclTensor* globalGateLogits, const aclTensor* localGateLogits,
                            const aclTensor* dGlobalOut, const aclTensor* dLocalOut,
                            const aclTensor* dGlobalGateLogits, const aclTensor* dLocalGateLogits)
{
    // 三路 TND 输入 shape 必须完全相同
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(globalOut, gradMerged->GetViewShape(), return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(localOut, gradMerged->GetViewShape(), return false);

    // 两路 logits shape 必须相同
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(localGateLogits, globalGateLogits->GetViewShape(), return false);

    // 输出 shape 与对应输入一致
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(dGlobalOut, gradMerged->GetViewShape(), return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(dLocalOut, gradMerged->GetViewShape(), return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(dGlobalGateLogits, globalGateLogits->GetViewShape(), return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(dLocalGateLogits, localGateLogits->GetViewShape(), return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* gradMerged, const aclTensor* globalOut, const aclTensor* localOut,
                              const aclTensor* globalGateLogits, const aclTensor* localGateLogits, const char* layout,
                              aclTensor* dGlobalOut, aclTensor* dLocalOut, aclTensor* dGlobalGateLogits,
                              aclTensor* dLocalGateLogits)
{
    CHECK_RET(CheckNotNull(gradMerged, globalOut, localOut, globalGateLogits, localGateLogits, dGlobalOut,
                           dLocalOut, dGlobalGateLogits, dLocalGateLogits),
              ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(gradMerged, globalOut, localOut, globalGateLogits, localGateLogits, dGlobalOut,
                              dLocalOut, dGlobalGateLogits, dLocalGateLogits),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckMaxDimension(gradMerged, globalOut, localOut, globalGateLogits, localGateLogits),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeValid(gradMerged, globalOut, localOut, globalGateLogits, localGateLogits, dGlobalOut,
                              dLocalOut, dGlobalGateLogits, dLocalGateLogits),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckLayoutValid(layout), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static void CheckFormat(const aclTensor* gradMerged)
{
    if (gradMerged->GetStorageFormat() == ge::Format::FORMAT_FRACTAL_NZ) {
        OP_LOGW("aclnnClaGateBackward doesn't support format NZ.");
    }
}

aclnnStatus aclnnClaGateBackwardGetWorkspaceSize(
    const aclTensor* grad_merged, const aclTensor* global_out, const aclTensor* local_out,
    const aclTensor* global_gate_logits, const aclTensor* local_gate_logits, const char* layout,
    aclTensor* d_global_out, aclTensor* d_local_out, aclTensor* d_global_gate_logits,
    aclTensor* d_local_gate_logits, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnClaGateBackward,
                   DFX_IN(grad_merged, global_out, local_out, global_gate_logits, local_gate_logits, layout),
                   DFX_OUT(d_global_out, d_local_out, d_global_gate_logits, d_local_gate_logits));

    auto ret = CheckParams(grad_merged, global_out, local_out, global_gate_logits, local_gate_logits, layout,
                           d_global_out, d_local_out, d_global_gate_logits, d_local_gate_logits);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    CheckFormat(grad_merged);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 空 tensor 处理
    if (grad_merged->IsEmpty() || global_out->IsEmpty() || local_out->IsEmpty() ||
        global_gate_logits->IsEmpty() || local_gate_logits->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 输入连续化
    auto gradMergedCont = l0op::Contiguous(grad_merged, uniqueExecutor.get());
    CHECK_RET(gradMergedCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto globalOutCont = l0op::Contiguous(global_out, uniqueExecutor.get());
    CHECK_RET(globalOutCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto localOutCont = l0op::Contiguous(local_out, uniqueExecutor.get());
    CHECK_RET(localOutCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto globalGateLogitsCont = l0op::Contiguous(global_gate_logits, uniqueExecutor.get());
    CHECK_RET(globalGateLogitsCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto localGateLogitsCont = l0op::Contiguous(local_gate_logits, uniqueExecutor.get());
    CHECK_RET(localGateLogitsCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 下发 AICore kernel（本算子仅交付 A5/ascend950，无 AICPU fallback）
    auto out = l0op::ClaGateBackward(gradMergedCont, globalOutCont, localOutCont, globalGateLogitsCont,
                                     localGateLogitsCont, layout, uniqueExecutor.get());
    CHECK_RET(out.dGlobalOut != nullptr && out.dLocalOut != nullptr && out.dGlobalGateLogits != nullptr &&
                  out.dLocalGateLogits != nullptr,
              ACLNN_ERR_INNER_NULLPTR);

    // 输出 ViewCopy 到用户输出（用户输出可能非连续）
    auto vc1 = l0op::ViewCopy(out.dGlobalOut, d_global_out, uniqueExecutor.get());
    CHECK_RET(vc1 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto vc2 = l0op::ViewCopy(out.dLocalOut, d_local_out, uniqueExecutor.get());
    CHECK_RET(vc2 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto vc3 = l0op::ViewCopy(out.dGlobalGateLogits, d_global_gate_logits, uniqueExecutor.get());
    CHECK_RET(vc3 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto vc4 = l0op::ViewCopy(out.dLocalGateLogits, d_local_gate_logits, uniqueExecutor.get());
    CHECK_RET(vc4 != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnClaGateBackward(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                   aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnClaGateBackward);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
