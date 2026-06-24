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

#ifndef SOFTMAX_ACLNN_H_
#define SOFTMAX_ACLNN_H_

#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include <aclnn/acl_meta.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 获取Softmax算子的workspace大小
 * 
 * @param self_desc 输入张量描述符
 * @param dim 进行softmax归一化的维度
 * @param out_desc 输出张量描述符
 * @param workspace_size 输出的workspace大小（字节）
 * @param executor 输出的算子执行器
 * @return aclnnStatus 返回状态
 */
aclnnStatus aclnnSoftmaxGetWorkspaceSize(
    const aclTensor* self_desc,
    int64_t dim,
    aclTensor* out_desc,
    uint64_t* workspace_size,
    aclOpExecutor** executor);

/**
 * @brief 执行Softmax计算
 * 
 * @param workspace workspace内存指针
 * @param workspace_size workspace大小（字节）
 * @param executor 算子执行器
 * @param stream 执行流
 * @return aclnnStatus 返回状态
 */
aclnnStatus aclnnSoftmax(
    void* workspace,
    uint64_t workspace_size,
    aclOpExecutor* executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // SOFTMAX_ACLNN_H_
