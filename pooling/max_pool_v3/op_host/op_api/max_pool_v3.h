/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef OP_API_INC_LEVEL0_MAX_POOL_V3_H_
#define OP_API_INC_LEVEL0_MAX_POOL_V3_H_

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor *MaxPoolV3(const aclTensor *self, const aclIntArray *kernelShape, const aclIntArray *strides,
                           const aclIntArray *pads, const std::string &dataFormat, const int64_t ceilMode,
                           aclOpExecutor *executor);
} // l0op

#endif // OP_API_INC_LEVEL0_MAX_POOL_V3_H_
