/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_glu_backward.h"
#include "glu_grad.h"
#include "sigmoid.h"
#include "level0/split_v.h"
#include "level0/mul.h"
#include "level0/sub.h"
#include "level0/concat.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/aclnn_util.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

/* GLU反向算子的完整计算流程如下:
 *
 * A2路径 (SplitV + Sigmoid + Mul + Sub + ConcatD):
 *                                     x
 *                                      |
 *           yGrad        Contiguous(workspace_8)
 *              \                       |-----------------------|
 *               \                      |             dim        \
 *                \                     |            /  \         \
 *     Contiguous(workspace_0)   SplitV(workspace_1)     SplitV(workspace_1)
 *                         \         /   \                              / \
 *                          \          Sigmoid(workspace_2)            /   \
 *                           \            /        \         /--------/
 *                          Mul(workspace_3)      Mul(workspace_4)   /
 *                                    |  \                \         /
 *                                    |   \           Sub(workspace_5)
 *                                    |    \             /
 *                            dim     |    Mul(workspace_6)
 *                             \      |      /
 *                              \     |     /
 *                            ConcatD(workspace_7)
 *                                    |
 *                                ViewCopy
 *                                    |
 *                                  xGrad
 *
 * A5路径 (GluGrad单kernel):
 *           yGrad                x
 *              |                  |
 *     Contiguous(workspace_0)  Contiguous(workspace_1)
 *              \                /
 *               \              /
 *                GluGrad(workspace_2)
 *                       |
 *                    ViewCopy
 *                       |
 *                     xGrad
 */

constexpr size_t MAX_DIM_LEN = 8;
constexpr int64_t SPLIT_NUM = 2;

static bool CheckNotNull(const aclTensor *yGrad, const aclTensor *x, const aclTensor *xGrad) {
  OP_CHECK_NULL(x, return false);
  OP_CHECK_NULL(yGrad, return false);
  OP_CHECK_NULL(xGrad, return false);
  return true;
}

static const std::initializer_list<op::DataType> ASCEND910_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_DOUBLE};

static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_DOUBLE, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> ASCEND950_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16, op::DataType::DT_DOUBLE};

static const std::initializer_list<DataType>& GetDtypeSupportList() {
  auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
  if (Ops::NN::AclnnUtil::IsRegbase(curArch)) {
    return ASCEND950_DTYPE_SUPPORT_LIST;
  } else if (GetCurrentPlatformInfo().GetSocVersion() >= SocVersion::ASCEND910B &&
             GetCurrentPlatformInfo().GetSocVersion() <= SocVersion::ASCEND910E) {
    return ASCEND910B_DTYPE_SUPPORT_LIST;
  } else {
    return ASCEND910_DTYPE_SUPPORT_LIST;
  }
}

static bool CheckDtypeValid(const aclTensor *yGrad, const aclTensor *x, const aclTensor *xGrad) {
  const auto& supportList = GetDtypeSupportList();
  OP_CHECK_DTYPE_NOT_SUPPORT(x, supportList, return false);
  OP_CHECK_DTYPE_NOT_MATCH(yGrad, x->GetDataType(), return false);
  OP_CHECK_DTYPE_NOT_MATCH(xGrad, x->GetDataType(), return false);
  return true;
}

static bool CheckParamsDataAndShape(const aclTensor *yGrad, const aclTensor *x,
                                    int64_t dim, const aclTensor *xGrad) {
  OP_CHECK_MAX_DIM(x, MAX_DIM_LEN, return false);
  OP_CHECK_MAX_DIM(xGrad, MAX_DIM_LEN, return false);
  OP_CHECK_MAX_DIM(yGrad, MAX_DIM_LEN, return false);

  OP_CHECK_MIN_DIM(x, 1, return false);

  int64_t xDim = static_cast<int64_t>(x->GetViewShape().GetDimNum());
  if (dim < -xDim || dim >= xDim) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dimension out of range (expected to be in range of [%ld, %ld], but got %ld).",
            -xDim, (xDim - 1), dim);
    return false;
  }

  int64_t positiveDim = dim;
  if (dim < 0) {
    positiveDim += xDim;
  }

  int64_t splitShape = x->GetViewShape().GetDim(positiveDim);
  if (splitShape % SPLIT_NUM != 0) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Halving dimension must be even, but dimension %ld is size %ld.", dim, splitShape);
    return false;
  }

  op::Shape yGradShapeExpect = x->GetViewShape();
  int64_t yGradShapeExpectForDim = yGradShapeExpect.GetDim(static_cast<size_t>(positiveDim)) / SPLIT_NUM;
  yGradShapeExpect.SetDim(static_cast<size_t>(positiveDim), yGradShapeExpectForDim);
  if (yGradShapeExpect != yGrad->GetViewShape()) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The shape of yGrad must be %s, but got %s.",
            op::ToString(yGradShapeExpect).GetString(), op::ToString(yGrad->GetViewShape()).GetString());
    return false;
  }

  OP_CHECK_SHAPE_NOT_EQUAL(xGrad, x, return false);

    return true;
}

static aclnnStatus CheckParams(const aclTensor *yGrad, const aclTensor *x, int64_t dim, const aclTensor *xGrad) {
  CHECK_RET(CheckNotNull(yGrad, x, xGrad), ACLNN_ERR_PARAM_NULLPTR);
  CHECK_RET(CheckDtypeValid(yGrad, x, xGrad), ACLNN_ERR_PARAM_INVALID);
  CHECK_RET(CheckParamsDataAndShape(yGrad, x, dim, xGrad), ACLNN_ERR_PARAM_INVALID);
  return ACLNN_SUCCESS;
}

static bool IsRegbaseArch() {
  auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
  return Ops::NN::AclnnUtil::IsRegbase(curArch);
}

static inline aclIntArray *getDimAndSplitSize(const aclTensor *x, int64_t &positiveDim, int64_t dim,
                                              aclOpExecutor *executor) {
  int64_t xDim = static_cast<int64_t>(x->GetViewShape().GetDimNum());
  if (dim < 0) {
    positiveDim += xDim;
  }
  int64_t splitShape = x->GetViewShape().GetDim(positiveDim) / SPLIT_NUM;
  int64_t splitSizeValue[] = {splitShape, splitShape};
  return executor->AllocIntArray(splitSizeValue, SPLIT_NUM);
}

static aclnnStatus PrepareInputs(const aclTensor *x, const aclTensor *yGrad, bool needCast,
                                 const aclTensor **xContiguous, const aclTensor **yGradContiguous,
                                 aclOpExecutor *executor) {
  *xContiguous = l0op::Contiguous(x, executor);
  CHECK_RET(*xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  *yGradContiguous = l0op::Contiguous(yGrad, executor);
  CHECK_RET(*yGradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  if (needCast) {
    *xContiguous = l0op::Cast(*xContiguous, op::DataType::DT_FLOAT, executor);
    CHECK_RET(*xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *yGradContiguous = l0op::Cast(*yGradContiguous, op::DataType::DT_FLOAT, executor);
    CHECK_RET(*yGradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
  }
  return ACLNN_SUCCESS;
}

static aclnnStatus ComputeGluBackward(const aclTensor *xContiguous, const aclTensor *yGradContiguous,
                                      aclIntArray *splitSize, int64_t positiveDim,
                                      const aclTensor **gradA, const aclTensor **gradB,
                                      aclOpExecutor *executor) {
  auto splitResult = l0op::SplitV(xContiguous, splitSize, positiveDim, executor);
  CHECK_RET(splitResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (splitResult->Size() != static_cast<size_t>(SPLIT_NUM)) {
        OP_LOGE(ACLNN_ERR_INNER, "The result of SplitV must be equal 2, but get %zu.", splitResult->Size());
        return ACLNN_ERR_INNER;
    }

    auto splitFirst = (*splitResult)[0];
    auto splitSecond = (*splitResult)[1];
    splitSecond = l0op::Sigmoid(splitSecond, executor);
    CHECK_RET(splitSecond != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto aGrad = l0op::Mul(yGradContiguous, splitSecond, executor);
  CHECK_RET(aGrad != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto sigmoidBA = l0op::Mul(splitFirst, splitSecond, executor);
    CHECK_RET(sigmoidBA != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto subResult = l0op::Sub(splitFirst, sigmoidBA, executor);
    CHECK_RET(subResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *gradB = l0op::Mul(subResult, aGrad, executor);
    CHECK_RET(*gradB != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *gradA = aGrad;
    return ACLNN_SUCCESS;
}

static aclnnStatus AssembleOutput(const aclTensor *gradA, const aclTensor *gradB, int64_t positiveDim,
                                  bool needCast, const aclTensor *xGrad, aclOpExecutor *executor) {
  op::FVector<const aclTensor*> tensorListVector;
  tensorListVector.emplace_back(gradA);
  tensorListVector.emplace_back(gradB);
  auto tensorList = executor->AllocTensorList(tensorListVector.data(), tensorListVector.size());
  auto concatTensor = l0op::ConcatD(tensorList, positiveDim, executor);
  CHECK_RET(concatTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* gluBackwardOut = concatTensor;
    if (needCast) {
        gluBackwardOut = l0op::Cast(concatTensor, op::DataType::DT_FLOAT16, executor);
        CHECK_RET(gluBackwardOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

  auto viewCopyResult = l0op::ViewCopy(gluBackwardOut, xGrad, executor);
  CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
  return ACLNN_SUCCESS;
}

static aclnnStatus ExecGluBackwardA2(const aclTensor *yGrad, const aclTensor *x, int64_t dim,
                                     const aclTensor *xGrad, aclOpExecutor *executor) {
  int64_t positiveDim = dim;
  auto splitSize = getDimAndSplitSize(x, positiveDim, dim, executor);
  bool needCast = (x->GetDataType() == op::DataType::DT_FLOAT16);

  const aclTensor *xContiguous = nullptr;
  const aclTensor *yGradContiguous = nullptr;
  auto status = PrepareInputs(x, yGrad, needCast, &xContiguous, &yGradContiguous, executor);
  CHECK_RET(status == ACLNN_SUCCESS, status);

  const aclTensor *gradA = nullptr;
  const aclTensor *gradB = nullptr;
  status = ComputeGluBackward(xContiguous, yGradContiguous, splitSize, positiveDim,
                              &gradA, &gradB, executor);
  CHECK_RET(status == ACLNN_SUCCESS, status);

  status = AssembleOutput(gradA, gradB, positiveDim, needCast, xGrad, executor);
  CHECK_RET(status == ACLNN_SUCCESS, status);

  return ACLNN_SUCCESS;
}

static aclnnStatus ExecGluBackwardA5(const aclTensor *yGrad, const aclTensor *x, int64_t dim,
                                     const aclTensor *xGrad, aclOpExecutor *executor) {
  auto xContiguous = l0op::Contiguous(x, executor);
  CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto yGradContiguous = l0op::Contiguous(yGrad, executor);
  CHECK_RET(yGradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto result = l0op::GluGrad(yGradContiguous, xContiguous, dim, executor);
  CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto viewCopyResult = l0op::ViewCopy(result, xGrad, executor);
  CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

  return ACLNN_SUCCESS;
}

aclnnStatus aclnnGluBackwardGetWorkspaceSize(const aclTensor *yGrad, const aclTensor *x, int64_t dim,
                                             const aclTensor *xGrad, uint64_t *workspaceSize, aclOpExecutor **executor) {
  L2_DFX_PHASE_1(aclnnGluBackward, DFX_IN(yGrad, x, dim), DFX_OUT(xGrad));
  auto uniqueExecutor = CREATE_EXECUTOR();
  CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

  auto ret = CheckParams(yGrad, x, dim, xGrad);
  CHECK_RET(ret == ACLNN_SUCCESS, ret);

  if (x->IsEmpty()) {
    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
  }

  aclnnStatus status;
  if (IsRegbaseArch() && yGrad->GetDataType() != op::DataType::DT_DOUBLE) {
    status = ExecGluBackwardA5(yGrad, x, dim, xGrad, uniqueExecutor.get());
  } else {
    status = ExecGluBackwardA2(yGrad, x, dim, xGrad, uniqueExecutor.get());
  }
  CHECK_RET(status == ACLNN_SUCCESS, status);

  *workspaceSize = uniqueExecutor->GetWorkspaceSize();
  uniqueExecutor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnGluBackward(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnGluBackward);
  return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
