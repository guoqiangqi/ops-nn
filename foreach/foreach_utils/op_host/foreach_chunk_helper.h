/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FOREACH_CHUNK_HELPER_H_
#define FOREACH_CHUNK_HELPER_H_

#include <vector>
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

/*!
 * \brief 单个 kernel 下发支持的 TensorList 最大长度。aclnn 层按该长度分片，
 *        使超过上限的 list 可以分多次下发；tiling/kernel 的 256 校验保持不变作为兜底。
 */
constexpr uint64_t FOREACH_MAX_TENSOR_NUM = 256;

/*!
 * \brief 从 TensorList 中截取 [begin, begin + count) 区间，构造新的 TensorList。
 *        只复制 tensor 指针，不拷贝数据；返回的 list 由 executor 管理生命周期。
 *        区间非法或分配失败返回 nullptr。
 */
inline aclTensorList* ForeachMakeSubTensorList(const aclTensorList* tensorList, uint64_t begin, uint64_t count,
                                               aclOpExecutor* executor)
{
    if (tensorList == nullptr || executor == nullptr || begin > tensorList->Size() ||
        count > tensorList->Size() - begin) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Invalid tensor list chunk range: begin=%lu, count=%lu, size=%lu.", begin,
                count, tensorList == nullptr ? 0UL : tensorList->Size());
        return nullptr;
    }
    std::vector<const aclTensor*> subTensors;
    subTensors.reserve(count);
    for (uint64_t i = begin; i < begin + count; ++i) {
        subTensors.emplace_back((*tensorList)[i]);
    }
    return executor->AllocTensorList(subTensors.data(), subTensors.size());
}

#endif // FOREACH_CHUNK_HELPER_H_
