/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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

#include "group_quant.h"
#include "opdev/data_type_utils.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(GroupQuant);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
              op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT, op::DataType::DT_BF16};

static inline const std::initializer_list<op::DataType>& GetDtypeSupportListBySocVersion() {
  const std::map<op::SocVersion, const std::initializer_list<op::DataType>*> socSupportDtypes = {
    {SocVersion::ASCEND910B, &AICORE_DTYPE_SUPPORT_LIST},
    {SocVersion::ASCEND910_93, &AICORE_DTYPE_SUPPORT_LIST}
  };
  auto socVersion = GetCurrentPlatformInfo().GetSocVersion();
  auto found = socSupportDtypes.find(socVersion);
  if (found != socSupportDtypes.end()) {
    return *(found->second);
  }
  return AICORE_DTYPE_SUPPORT_LIST;
}

const aclTensor *GroupQuantAiCore(const aclTensor *x, const aclTensor *scale, const aclTensor *groupIndex,
                                  const aclTensor *offsetOptional, int32_t dstType, aclTensor *out,
                                  aclOpExecutor *executor) {
  L0_DFX(GroupQuantAiCore, x, scale, groupIndex, offsetOptional, dstType, out);
  auto ret = ADD_TO_LAUNCHER_LIST_AICORE(GroupQuant,
                                         OP_INPUT(x, scale, groupIndex, offsetOptional),
                                         OP_OUTPUT(out),
                                         OP_ATTR(dstType));
  OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return nullptr,
                                       "GroupQuant ADD_TO_LAUNCHER_LIST_AICORE failed.");
  return out;
}

const aclTensor *GroupQuant(const aclTensor *x, const aclTensor *scale, const aclTensor *groupIndex,
                            const aclTensor *offsetOptional, int32_t dstType, aclOpExecutor *executor) {
  op::Shape outShape = x->GetViewShape();
  auto out = executor->AllocTensor(outShape, op::DataType(dstType));

  if (!CheckType(x->GetDataType(), GetDtypeSupportListBySocVersion())) {
    OP_LOGE(ACL_ERROR_INVALID_PARAM, "dtype of input x is not supported");
    return nullptr;
  }

  return GroupQuantAiCore(x, scale, groupIndex, offsetOptional, dstType, out, executor);
}
} // namespace l0op
