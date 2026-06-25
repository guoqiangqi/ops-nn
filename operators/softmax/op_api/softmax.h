/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Source Software License Version 1.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.ascend.com/license
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef OP_API_SOFTMAX_H
#define OP_API_SOFTMAX_H

#include "opdev/op_def.h"
#include "aclnn/acl_meta.h"

namespace l0op {

/**
 * @brief Softmax L0 操作
 * 
 * @param x 输入张量
 * @param dim 归一化维度
 * @param executor 执行器
 * @return const aclTensor* 输出张量
 */
const aclTensor* Softmax(const aclTensor* x, int64_t dim, aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_SOFTMAX_H
