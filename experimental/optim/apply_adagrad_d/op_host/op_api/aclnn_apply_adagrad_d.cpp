/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 #include "aclnn_apply_adagrad_d.h"
 #include "aclnn_kernels/contiguous.h"
 #include "apply_adagrad_d.h"
 #include "aclnn_kernels/common/op_error_check.h"
 #include "opdev/common_types.h"
 #include "opdev/data_type_utils.h"
 #include "opdev/format_utils.h"
 #include "opdev/op_dfx.h"
 #include "opdev/op_executor.h"
 #include "opdev/make_op_executor.h"
 #include "opdev/op_log.h"
 #include "opdev/shape_utils.h"
 #include "opdev/tensor_view_utils.h"
 #include "opdev/platform.h"
 
 using namespace op;
 
 #ifdef __cplusplus
 extern "C" {
 #endif
 
 // 仅支持 910B
 static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
     op::DataType::DT_FLOAT,
     op::DataType::DT_FLOAT16,
     op::DataType::DT_BF16
 };
 
 static inline const std::initializer_list<op::DataType>& GetDtypeSupportListFromSocVersion()
 {
     return ASCEND910B_DTYPE_SUPPORT_LIST;
 }
 
 static bool CheckNotNull(const aclTensor* var, const aclTensor* accum, const aclTensor* lr, const aclTensor* grad,
                          aclTensor* varOut, aclTensor* accumOut, uint64_t* workspaceSize, aclOpExecutor** executor)
 {
     OP_CHECK_NULL(var, return false);
     OP_CHECK_NULL(accum, return false);
     OP_CHECK_NULL(lr, return false);
     OP_CHECK_NULL(grad, return false);
     OP_CHECK_NULL(varOut, return false);
     OP_CHECK_NULL(accumOut, return false);
     OP_CHECK_NULL(workspaceSize, return false);
     OP_CHECK_NULL(executor, return false);
     return true;
 }
 
 static bool CheckDatatype(const aclTensor* var, const aclTensor* accum, const aclTensor* lr, const aclTensor* grad,
                           const aclTensor* varOut, const aclTensor* accumOut)
 {
     const std::initializer_list<op::DataType> dtypeSupportList = GetDtypeSupportListFromSocVersion();
 
     OP_CHECK_DTYPE_NOT_SUPPORT(var, dtypeSupportList, return false);
     OP_CHECK_DTYPE_NOT_SUPPORT(accum, dtypeSupportList, return false);
     OP_CHECK_DTYPE_NOT_SUPPORT(lr, dtypeSupportList, return false);
     OP_CHECK_DTYPE_NOT_SUPPORT(grad, dtypeSupportList, return false);
     OP_CHECK_DTYPE_NOT_SUPPORT(varOut, dtypeSupportList, return false);
     OP_CHECK_DTYPE_NOT_SUPPORT(accumOut, dtypeSupportList, return false);
 
     OP_CHECK_DTYPE_NOT_SAME(var, accum, return false);
     OP_CHECK_DTYPE_NOT_SAME(var, lr, return false);
     OP_CHECK_DTYPE_NOT_SAME(var, grad, return false);
     OP_CHECK_DTYPE_NOT_SAME(var, varOut, return false);
     OP_CHECK_DTYPE_NOT_SAME(var, accumOut, return false);
 
     return true;
 }
 
 static bool CheckShape(const aclTensor* var, const aclTensor* accum, const aclTensor* lr, const aclTensor* grad,
                        const aclTensor* varOut, const aclTensor* accumOut)
 {
     OP_CHECK_SHAPE_NOT_EQUAL(accum, var, return false);
     OP_CHECK_SHAPE_NOT_EQUAL(grad, var, return false);
     OP_CHECK_SHAPE_NOT_EQUAL(varOut, var, return false);
     OP_CHECK_SHAPE_NOT_EQUAL(accumOut, accum, return false);
 
     if (lr->Numel() != 1) {
         return false;
     }
 
     return true;
 }
 
 static aclnnStatus CheckParams(const aclTensor* var, const aclTensor* accum, const aclTensor* lr,
                                const aclTensor* grad, aclTensor* varOut, aclTensor* accumOut,
                                uint64_t* workspaceSize, aclOpExecutor** executor)
 {
     // 1. 空指针检查
     CHECK_RET(CheckNotNull(var, accum, lr, grad, varOut, accumOut, workspaceSize, executor),
               ACLNN_ERR_PARAM_NULLPTR);
 
     // 2. dtype 检查
     CHECK_RET(CheckDatatype(var, accum, lr, grad, varOut, accumOut),
               ACLNN_ERR_PARAM_INVALID);
 
     // 3. shape 检查
     CHECK_RET(CheckShape(var, accum, lr, grad, varOut, accumOut),
               ACLNN_ERR_PARAM_INVALID);
 
     return ACLNN_SUCCESS;
 }
 
 aclnnStatus aclnnApplyAdagradDGetWorkspaceSize(const aclTensor* var, const aclTensor* accum, const aclTensor* lr,
                                                const aclTensor* grad, bool update_slots,
                                                aclTensor* varOut, aclTensor* accumOut,
                                                uint64_t* workspaceSize, aclOpExecutor** executor)
 {
     L2_DFX_PHASE_1(aclnnApplyAdagradD,
                    DFX_IN(var, accum, lr, grad, update_slots),
                    DFX_OUT(varOut, accumOut));
 
     // 固定写法，创建 OpExecutor
     auto uniqueExecutor = CREATE_EXECUTOR();
     CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
 
     // 参数检查
     auto ret = CheckParams(var, accum, lr, grad, varOut, accumOut, workspaceSize, executor);
     CHECK_RET(ret == ACLNN_SUCCESS, ret);
 
     // 空 tensor 场景
     if (var->IsEmpty() || accum->IsEmpty() || grad->IsEmpty()) {
         *workspaceSize = 0;
         uniqueExecutor.ReleaseTo(executor);
         return ACLNN_SUCCESS;
     }
 
     // 转连续
     auto varContiguous = l0op::Contiguous(var, uniqueExecutor.get());
     CHECK_RET(varContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
 
     auto accumContiguous = l0op::Contiguous(accum, uniqueExecutor.get());
     CHECK_RET(accumContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

     auto lrContiguous = l0op::Contiguous(lr, uniqueExecutor.get());
     CHECK_RET(lrContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
     
     auto gradContiguous = l0op::Contiguous(grad, uniqueExecutor.get());
     CHECK_RET(gradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
 
     // 调用 ApplyAdagradD
     auto [varResult, accumResult] = l0op::ApplyAdagradD(
        varContiguous, accumContiguous, lrContiguous, gradContiguous,
        update_slots, varOut, accumOut, uniqueExecutor.get());
    CHECK_RET(varResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(accumResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
 
     *workspaceSize = uniqueExecutor->GetWorkspaceSize();
     uniqueExecutor.ReleaseTo(executor);
     return ACLNN_SUCCESS;
 }
 
 aclnnStatus aclnnApplyAdagradD(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
 {
     L2_DFX_PHASE_2(aclnnApplyAdagradD);
     return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
 }
 
 #ifdef __cplusplus
 }
 #endif
 