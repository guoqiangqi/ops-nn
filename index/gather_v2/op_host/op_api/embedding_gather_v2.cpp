/**
* Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
 */

#include "embedding_gather_v2.h"
#include "opdev/make_op_executor.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(EmbeddingGatherV2);

static constexpr size_t MODE_GatherV2_NUM = 3;

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST_SELF = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_INT32, op::DataType::DT_INT8,
    op::DataType::DT_UINT8, op::DataType::DT_INT64, op::DataType::DT_INT16, op::DataType::DT_UINT16,
    op::DataType::DT_UINT32, op::DataType::DT_UINT64, op::DataType::DT_BOOL};

static const std::initializer_list<op::DataType> ASCEND910_95_AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT,  DataType::DT_INT32,     DataType::DT_INT64,      DataType::DT_FLOAT16, DataType::DT_BF16,
    DataType::DT_INT16,  DataType::DT_UINT16,    DataType::DT_INT8,       DataType::DT_UINT8,   DataType::DT_BOOL,
    DataType::DT_DOUBLE, DataType::DT_COMPLEX64, DataType::DT_BF16};

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST_INDICES = {
    op::DataType::DT_INT32, op::DataType::DT_INT64};

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST_AXIS = {
    op::DataType::DT_INT32, op::DataType::DT_INT64};

/*static bool IsAiCoreSupport(const aclTensor *self,
                            const aclTensor *indices) {
  if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_95) {
    auto checkSelfTypeD = CheckType(self->GetDataType(), ASCEND910_95_AICORE_DTYPE_SUPPORT_LIST);
    auto checkIndicesTypeD = CheckType(indices->GetDataType(), AICORE_DTYPE_SUPPORT_LIST_INDICES);
    auto checkAxisTypeD = CheckType(axis->GetDataType(), AICORE_DTYPE_SUPPORT_LIST_AXIS);
    return (checkSelfTypeD && checkIndicesTypeD && checkAxisTypeD);
  }
  auto checkSelfType = CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST_SELF);
  auto checkIndicesType = CheckType(indices->GetDataType(), AICORE_DTYPE_SUPPORT_LIST_INDICES);
  auto checkAxisType = CheckType(axis->GetDataType(), AICORE_DTYPE_SUPPORT_LIST_AXIS);
  bool supportBF16 = self->GetDataType() == op::DataType::DT_BF16
                     && (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
                         GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93);
  return ((checkSelfType || supportBF16) && checkIndicesType && checkAxisType);
}*/

const aclTensor* EmbeddingGatherV2AiCore(
    const aclTensor* self, const aclTensor* indices, aclTensor* gatherV2Out, aclOpExecutor* executor)
{
    L0_DFX(EmbeddingGatherV2AiCore, self, indices);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        EmbeddingGatherV2, OP_INPUT(self, indices), OP_OUTPUT(gatherV2Out));
    OP_CHECK(
        ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "EmbeddingGatherV2AiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    return gatherV2Out;
}

const aclTensor *EmbeddingGatherV2(const aclTensor *self, const aclTensor *indices, aclOpExecutor *executor) {
  int64_t selfDim = self->GetViewShape().GetDimNum() > 0 ? self->GetViewShape().GetDimNum() : 1;
  int64_t axis = 0;
  int64_t batchDims = 0;
  // 根据算子语义，推导算子输出shape
  op::Shape outShape;
  for (int64_t i = 0; i < axis; i++) {
    outShape.AppendDim(self->GetViewShape().GetDim(i));
  }
  for (size_t i = batchDims; i < indices->GetViewShape().GetDimNum(); i++) {
    outShape.AppendDim(indices->GetViewShape().GetDim(i));
  }
  for (size_t i = axis + 1; i < self->GetViewShape().GetDimNum(); i++) {
    outShape.AppendDim(self->GetViewShape().GetDim(i));
  }

  // 当self是零维tensor时，上述推导公式不再适用，不管一维indices中有多少个0，out始终是零维tensor
  if (self->GetViewShape().GetDimNum() == 0) {
    outShape = self->GetViewShape();
  }

  // 根据推导出的输出shape申请输出tensor
  auto gatherV2Out = executor->AllocTensor(outShape, self->GetDataType(), op::Format::FORMAT_ND);
  //if (IsAiCoreSupport(self, indices)) {
  return EmbeddingGatherV2AiCore(self, indices, gatherV2Out, executor);
  //}
}
} // l0op
