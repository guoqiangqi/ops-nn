/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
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

#include "scatter_nd_update.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_def.h"
#include "opdev/op_executor.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(ScatterNdUpdate);

// AiCore支持的ScatterUpdate类型
static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BOOL};

static const std::initializer_list<op::DataType> ASCEND910B_AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BOOL, op::DataType::DT_BF16,
    op::DataType::DT_INT64, op::DataType::DT_INT8};

static const std::initializer_list<op::DataType> ASCEND950_AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BOOL, op::DataType::DT_BF16,
    op::DataType::DT_INT64, op::DataType::DT_INT8,
    op::DataType::DT_FLOAT8_E5M2, op::DataType::DT_FLOAT8_E4M3FN, op::DataType::DT_FLOAT8_E8M0};

inline static bool IsAiCoreSupport(const aclTensor* self) {
  // ScatterNdUpdate只需要判断self
  auto socVersion = op::GetCurrentPlatformInfo().GetCurNpuArch();
  if (socVersion == NpuArch::DAV_3510) {
    return CheckType(self->GetDataType(), ASCEND950_AICORE_DTYPE_SUPPORT_LIST);
  }
  if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
      GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93) {
    return CheckType(self->GetDataType(), ASCEND910B_AICORE_DTYPE_SUPPORT_LIST);
  }
  return CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
}

// AiCore的执行逻辑
inline static const aclTensor* ScatterNdUpdateAiCore(const aclTensor* self, const aclTensor* indices,
                                                     const aclTensor* updates, bool use_locking,
                                                     aclOpExecutor* executor) {
  L0_DFX(ScatterNdUpdateAiCore, self, indices, updates, use_locking);
  auto retAicore = 
    ADD_TO_LAUNCHER_LIST_AICORE(ScatterNdUpdate,
                                OP_INPUT(self, indices, updates), OP_OUTPUT(self), OP_ATTR(use_locking));
  CHECK_RET(retAicore == ACLNN_SUCCESS, nullptr);
  return self; 
}

// AiCPU的执行逻辑
inline static const aclTensor* ScatterNdUpdateAiCPU(const aclTensor* self, const aclTensor* indices,
                                                    const aclTensor* updates, bool use_locking,
                                                    aclOpExecutor* executor) {
  L0_DFX(ScatterNdUpdateAiCPU, self, indices, updates, use_locking);

  static internal::AicpuTaskSpace space("ScatterNdUpdate", ge::DEPEND_IN_SHAPE, true);
  space.SetRef(0);
  auto ret = ADD_TO_LAUNCHER_LIST_AICPU(ScatterNdUpdate, OP_ATTR_NAMES({"Tindices", "T", "use_locking"}),
                                        OP_INPUT(self, indices, updates), OP_OUTPUT(self),
                                        OP_ATTR(indices->GetDataType(), updates->GetDataType(), use_locking));
  CHECK_RET(ret == ACLNN_SUCCESS, nullptr);       
  return self;
}

const aclTensor* ScatterNdUpdate(const aclTensor* self, const aclTensor* indices, const aclTensor* updates,
                                 bool use_locking, aclOpExecutor* executor) {
  if (IsAiCoreSupport(self)) {
    return ScatterNdUpdateAiCore(self, indices, updates, use_locking, executor);
  } else {
    return ScatterNdUpdateAiCPU(self, indices, updates, use_locking, executor);
  }
}
}  // namespace l0op