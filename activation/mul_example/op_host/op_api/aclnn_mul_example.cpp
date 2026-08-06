/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

#include "aclnn_mul_example.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "mul_example_op.h"
#include "op_api/aclnn_util.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

constexpr size_t MAX_DIM_LEN = 8;

static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_INT32};

static bool CheckNotNull(const aclTensor *x1, const aclTensor *x2,
                         const aclTensor *out) {
  OP_CHECK_NULL(x1, return false);
  OP_CHECK_NULL(x2, return false);
  OP_CHECK_NULL(out, return false);
  return true;
}

static bool CheckDtypeValid(const aclTensor *x1, const aclTensor *x2,
                            const aclTensor *out) {
  OP_CHECK_DTYPE_NOT_SUPPORT(x1, DTYPE_SUPPORT_LIST, return false);
  OP_CHECK_DTYPE_NOT_SUPPORT(x2, DTYPE_SUPPORT_LIST, return false);
  OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST, return false);
  OP_CHECK_DTYPE_NOT_MATCH(x1, x2->GetDataType(), return false);
  OP_CHECK_DTYPE_NOT_MATCH(x1, out->GetDataType(), return false);
  return true;
}

static bool CheckShape(const aclTensor *x1, const aclTensor *x2,
                       const aclTensor *out) {
  OP_CHECK_MAX_DIM(x1, MAX_DIM_LEN, return false);
  OP_CHECK_MAX_DIM(x2, MAX_DIM_LEN, return false);
  OP_CHECK_MAX_DIM(out, MAX_DIM_LEN, return false);
  return true;
}

static aclnnStatus CheckParams(const aclTensor *x1, const aclTensor *x2,
                               const aclTensor *out) {
  CHECK_RET(CheckNotNull(x1, x2, out), ACLNN_ERR_PARAM_NULLPTR);
  CHECK_RET(CheckDtypeValid(x1, x2, out), ACLNN_ERR_PARAM_INVALID);
  CHECK_RET(CheckShape(x1, x2, out), ACLNN_ERR_PARAM_INVALID);
  return ACLNN_SUCCESS;
}

static aclnnStatus ExecMulExampleGetWorkspaceSize(const aclTensor *x1,
                                                  const aclTensor *x2,
                                                  const aclTensor *out,
                                                  uint64_t *workspaceSize,
                                                  aclOpExecutor **executor) {
  auto uniqueExecutor = CREATE_EXECUTOR();
  CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

  auto ret = CheckParams(x1, x2, out);
  CHECK_RET(ret == ACLNN_SUCCESS, ret);

  if (x1->IsEmpty()) {
    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
  }

  auto x1Contiguous = l0op::Contiguous(x1, uniqueExecutor.get());
  CHECK_RET(x1Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto x2Contiguous = l0op::Contiguous(x2, uniqueExecutor.get());
  CHECK_RET(x2Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto mulOut =
      l0op::MulExample(x1Contiguous, x2Contiguous, uniqueExecutor.get());
  CHECK_RET(mulOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto viewCopyResult = l0op::ViewCopy(mulOut, out, uniqueExecutor.get());
  CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

  *workspaceSize = uniqueExecutor->GetWorkspaceSize();
  uniqueExecutor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnMulExampleGetWorkspaceSize(const aclTensor *x1,
                                            const aclTensor *x2,
                                            const aclTensor *out,
                                            uint64_t *workspaceSize,
                                            aclOpExecutor **executor) {
  OP_CHECK_COMM_INPUT(workspaceSize, executor);
  L2_DFX_PHASE_1(aclnnMulExample, DFX_IN(x1, x2), DFX_OUT(out));
  return ExecMulExampleGetWorkspaceSize(x1, x2, out, workspaceSize, executor);
}

aclnnStatus aclnnMulExample(void *workspace, uint64_t workspaceSize,
                            aclOpExecutor *executor, const aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnMulExample);
  return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
