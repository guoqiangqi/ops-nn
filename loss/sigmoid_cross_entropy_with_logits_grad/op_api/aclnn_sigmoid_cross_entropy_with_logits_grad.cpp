/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_sigmoid_cross_entropy_with_logits_grad.h"
#include "sigmoid_cross_entropy_with_logits_grad.h"
#include "level0/ones_like.h"
#include "level0/broadcast_to.h"

#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/transdata.h"
#include "op_api/op_api_def.h"
#include "op_api/aclnn_util.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/platform.h"

using namespace op;

template<typename T, typename... Ts>
static bool CheckDimension(const T &t, const Ts &... args) {
  if constexpr (std::is_same_v<std::remove_const_t<T>, aclTensor *>) {
    if (t) {
      OP_CHECK_MAX_DIM(t, MAX_SUPPORT_DIMS_NUMS, return false);
    }
  }

  if constexpr (sizeof...(args) > 0) {
    return CheckDimension(args...);
  }
  return true;
}

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_WITH_BF16 = {
  DataType::DT_FLOAT16,
  DataType::DT_FLOAT,
  DataType::DT_BF16
};

static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {
  DataType::DT_FLOAT16,
  DataType::DT_FLOAT
};

static const std::initializer_list<DataType>& GetDtypeSupportList() {
  if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
      GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93 ||
      Ops::NN::AclnnUtil::IsRegbase()) {
    return DTYPE_SUPPORT_LIST_WITH_BF16;
  }
  return DTYPE_SUPPORT_LIST;
}

static bool CheckNotNull(const aclTensor *predict, const aclTensor *target,
    const aclTensor *dout, const char *reduction, aclTensor *gradient) {
  OP_CHECK_NULL(predict, return false);
  OP_CHECK_NULL(target, return false);
  OP_CHECK_NULL(dout, return false);
  OP_CHECK_NULL(reduction, return false);
  OP_CHECK_NULL(gradient, return false);

  return true;
}

static bool CheckDtypeValid(const aclTensor* predict, const aclTensor* target, const aclTensor* dout,
                            const aclTensor* weightOptional, const aclTensor* posWeightOptional,
                            const aclTensor* gradient) {
  auto supportList = GetDtypeSupportList();
  OP_CHECK_DTYPE_NOT_SUPPORT(predict, supportList, return false);
  OP_CHECK_DTYPE_NOT_SUPPORT(target, supportList, return false);
  OP_CHECK_DTYPE_NOT_SUPPORT(dout, supportList, return false);
  if (weightOptional != nullptr) {
    OP_CHECK_DTYPE_NOT_SUPPORT(weightOptional, supportList, return false);
  }
  if (posWeightOptional != nullptr) {
    OP_CHECK_DTYPE_NOT_SUPPORT(posWeightOptional, supportList, return false);
  }
  OP_CHECK_DTYPE_NOT_SUPPORT(gradient, supportList, return false);

  OP_CHECK_DTYPE_NOT_MATCH(target, predict->GetDataType(), return false);
  OP_CHECK_DTYPE_NOT_MATCH(dout, predict->GetDataType(), return false);
  OP_CHECK_DTYPE_NOT_MATCH(gradient, predict->GetDataType(), return false);

  return true;
}

static bool CheckShape(const aclTensor* predict, const aclTensor* target, const aclTensor* dout,
                       const aclTensor* weightOptional, const aclTensor* posWeightOptional,
                       const aclTensor* gradient) {
  if (predict->IsEmpty()) {
    return true;
  }

  OP_CHECK_SHAPE_NOT_EQUAL(predict, target, return false);
  OP_CHECK_SHAPE_NOT_EQUAL(predict, gradient, return false);

  const op::Shape& predictShape = predict->GetViewShape();
  op::Shape broadcastShape;
  OP_CHECK_BROADCAST_AND_INFER_SHAPE(dout, predict, broadcastShape, return false);
  CHECK_RET(predictShape == broadcastShape, false);

  if (weightOptional) {
    OP_CHECK_BROADCAST_AND_INFER_SHAPE(weightOptional, predict, broadcastShape, return false);
    CHECK_RET(predictShape == broadcastShape, false);
  }

  if (posWeightOptional) {
    OP_CHECK_BROADCAST_AND_INFER_SHAPE(posWeightOptional, predict, broadcastShape, return false);
    CHECK_RET(predictShape == broadcastShape, false);
  }

  return true;
}

static bool CheckReduction(const char* reduction) {
  if (strcmp(reduction, "none") != 0 && strcmp(reduction, "mean") != 0 && strcmp(reduction, "sum") != 0) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Reduction should be one of ['none', 'mean', 'sum'], but got '%s'", reduction);
    return false;
  }
  return true;
}

static aclnnStatus CheckParams(const aclTensor* predict, const aclTensor* target, const aclTensor* dout,
                               const aclTensor* weightOptional, const aclTensor* posWeightOptional,
                               const char* reduction, aclTensor* gradient) {
  CHECK_RET(CheckNotNull(predict, target, dout, reduction, gradient), ACLNN_ERR_PARAM_NULLPTR);
  CHECK_RET(CheckDimension(predict, target, dout, weightOptional, posWeightOptional, gradient), ACLNN_ERR_PARAM_INVALID);
  CHECK_RET(CheckDtypeValid(predict, target, dout, weightOptional, posWeightOptional, gradient), ACLNN_ERR_PARAM_INVALID);
  CHECK_RET(CheckShape(predict, target, dout, weightOptional, posWeightOptional, gradient), ACLNN_ERR_PARAM_INVALID);
  CHECK_RET(CheckReduction(reduction), ACLNN_ERR_PARAM_INVALID);

  return ACLNN_SUCCESS;
}

// getBroadcastShape for l0op::BroadcastTo
static aclIntArray* GetBroadcastShape(const op::Shape& broadcastShape, aclOpExecutor* executor) {
  int64_t tensorSize = static_cast<int64_t>(broadcastShape.GetDimNum());
  std::vector<int64_t> tensorShape(tensorSize);
  for (int64_t i = 0; i < tensorSize; i++) {
    tensorShape[i] = broadcastShape[i];
  }
  return executor->AllocIntArray(tensorShape.data(), tensorSize);
}

// 若 self 的 shape 与目标 broadcastShape 不一致，则进行 BroadcastTo
static const aclTensor* BroadcastTensor(const aclTensor* self, const op::Shape& broadcastShape,
                                        aclOpExecutor* executor) {
  if (self->GetViewShape() != broadcastShape) {
    auto broadcastShapeIntArray = GetBroadcastShape(broadcastShape, executor);
    if (broadcastShapeIntArray != nullptr) {
      return l0op::BroadcastTo(self, broadcastShapeIntArray, executor);
    }
  }
  return self;
}

static aclnnStatus SigmoidCrossEntropyWithLogitsGradStub(
    const aclTensor *predict,
    const aclTensor *target,
    const aclTensor *dout,
    const aclTensor *weightOptional,
    const aclTensor *posWeightOptional,
    const char *reduction,
    aclTensor *gradient,
    aclOpExecutor *executor) {

  auto predictCont = l0op::Contiguous(predict, executor);
  CHECK_RET(predictCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto targetCont = l0op::Contiguous(target, executor);
  CHECK_RET(targetCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto doutCont = l0op::Contiguous(dout, executor);
  CHECK_RET(doutCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto weightTensor = (weightOptional == nullptr) ? l0op::OnesLike(predictCont, executor)
                                                   : l0op::Contiguous(weightOptional, executor);
  CHECK_RET(weightTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto posWeightTensor = (posWeightOptional == nullptr) ? l0op::OnesLike(predictCont, executor)
                                                         : l0op::Contiguous(posWeightOptional, executor);
  CHECK_RET(posWeightTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

  // spec 要求 dout / weight / pos_weight broadcastable to predict.shape。
  // kernel 按与 predict 等 shape 全量读取，故在下发 kernel 前将这三个输入显式广播到 predict.shape。
  // OnesLike(predictCont) 产生的 weight/pos_weight 已是 predict shape，BroadcastTensor 内部会跳过；
  // 只有用户传入的 dout / weight / pos_weight 才会实际执行 BroadcastTo。
  const op::Shape& predictShape = predictCont->GetViewShape();
  doutCont = BroadcastTensor(doutCont, predictShape, executor);
  CHECK_RET(doutCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

  weightTensor = BroadcastTensor(weightTensor, predictShape, executor);
  CHECK_RET(weightTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

  posWeightTensor = BroadcastTensor(posWeightTensor, predictShape, executor);
  CHECK_RET(posWeightTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

  std::string reductionStr(reduction);
  auto result = l0op::SigmoidCrossEntropyWithLogitsGrad(
      predictCont, targetCont, doutCont, weightTensor, posWeightTensor, reductionStr, executor);
  CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

  auto viewCopied = l0op::ViewCopy(result, gradient, executor);
  CHECK_RET(viewCopied != nullptr, ACLNN_ERR_INNER_NULLPTR);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnSigmoidCrossEntropyWithLogitsGradGetWorkspaceSize(
    const aclTensor *predict,
    const aclTensor *target,
    const aclTensor *dout,
    const aclTensor *weight,
    const aclTensor *posWeight,
    const char *reduction,
    aclTensor *gradient,
    uint64_t *workspaceSize,
    aclOpExecutor **executor) {
  L2_DFX_PHASE_1(aclnnSigmoidCrossEntropyWithLogitsGrad,
      DFX_IN(predict, target, dout, weight, posWeight, reduction),
      DFX_OUT(gradient));

  auto uniqueExecutor = CREATE_EXECUTOR();
  CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

  auto ret = CheckParams(predict, target, dout, weight, posWeight, reduction, gradient);
  CHECK_RET(ret == ACLNN_SUCCESS, ret);

  if (predict->IsEmpty()) {
    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
  }

  ret = SigmoidCrossEntropyWithLogitsGradStub(predict, target, dout, weight, posWeight,
                                               reduction, gradient, uniqueExecutor.get());
  CHECK_RET(ret == ACLNN_SUCCESS, ret);

  *workspaceSize = uniqueExecutor->GetWorkspaceSize();
  uniqueExecutor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnSigmoidCrossEntropyWithLogitsGrad(void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, const aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnSigmoidCrossEntropyWithLogitsGrad);
  return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
