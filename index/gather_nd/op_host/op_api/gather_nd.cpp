/**
* Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
 */

#include "gather_nd.h"
#include "opdev/make_op_executor.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;
namespace l0op {

OP_TYPE_REGISTER(GatherNd);

const aclTensor *GatherNd(const aclTensor *self, const aclTensor *indices, aclOpExecutor *executor,
                          bool negativeIndexSupport) {
  L0_DFX(GatherNd, self, indices, negativeIndexSupport);
  // 根据算子语义，推导算子输出shape
  op::Shape outShape;
  int64_t rankSelf = self->GetViewShape().GetDimNum();
  int64_t rankIndices = indices->GetViewShape().GetDimNum();
  int64_t indicesLastElement = indices->GetViewShape().GetDim(rankIndices - 1);

  for (int64_t i = 0; i < rankIndices - 1; ++i) {
    outShape.AppendDim(indices->GetViewShape().GetDim(i));
  }
  for (int64_t i = indicesLastElement; i < rankSelf; ++i) {
    outShape.AppendDim(self->GetViewShape().GetDim(i));
  }

  // 根据推导出的输出shape申请输出tensor
  auto gatherNdOut = executor->AllocTensor(outShape, self->GetDataType(), op::Format::FORMAT_ND);
  auto retAicore = 
    ADD_TO_LAUNCHER_LIST_AICORE(GatherNd,
                                OP_INPUT(self, indices),
                                OP_OUTPUT(gatherNdOut),
                                OP_ATTR(negativeIndexSupport));
  OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(retAicore != ACLNN_SUCCESS, return nullptr,
                                       "GatherNd add to aicore launch list failed.");
  return gatherNdOut;
}
} // l0op