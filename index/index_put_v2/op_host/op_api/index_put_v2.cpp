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

/*!
 * \file index_put_v2.cpp
 * \brief
 */
#include "index_put_v2.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
using namespace op;

namespace l0op {

OP_TYPE_REGISTER(IndexPutV2);

const aclTensor *IndexPutV2(const aclTensor *selfRef, const aclTensorList *indices, const aclTensor *values,
                            const aclTensor *masks, const bool accumulate, aclTensor *out, aclOpExecutor *executor) {
  L0_DFX(IndexPutV2, selfRef, values, masks, indices, out, accumulate);
  
  auto ret = ADD_TO_LAUNCHER_LIST_AICORE(IndexPutV2,
                                         OP_INPUT(selfRef, values, masks, masks, indices),
                                         OP_OUTPUT(out),
                                         OP_ATTR(accumulate));
  OP_CHECK(ret ==  ACL_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "IndexPutV2 ADD_TO_LAUNCHER_LIST_AICORE failed."), return nullptr);
  return out;
}
}  // namespace l0op

