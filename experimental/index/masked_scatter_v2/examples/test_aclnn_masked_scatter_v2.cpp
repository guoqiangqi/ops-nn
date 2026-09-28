/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_masked_scatter_v2.cpp
 * \brief aclnnMaskedScatterV2 两段式调用示例
 *
 * [TODO-CONTRIB] 提交前需按仓内 examples 审查规范对齐资源创建/释放写法
 * （本示例为功能骨架：CreateContext/Tensor/两段式调用/结果回读）。
 */
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn/acl_nn.h"
#include "aclnn_masked_scatter_v2.h"

#define CHECK_RET(cond, expr) \
    do {                      \
        if (cond) {           \
            (expr);           \
        }                     \
    } while (0)

int main()
{
    // 1. 环境
    CHECK_RET(aclInit(nullptr) != ACL_SUCCESS, return 1);
    CHECK_RET(aclrtSetDevice(0) != ACL_SUCCESS, return 1);
    aclrtStream stream = nullptr;
    CHECK_RET(aclrtCreateStream(&stream) != ACL_SUCCESS, return 1);

    // 2. 输入：x=[4,8] fp32，mask=[4,8] bool，updates 长度 >= true 数
    std::vector<int64_t> shape = {4, 8};
    // ... aclTensor 创建（FP32/BOOL，ND）与 Host->Device 拷贝、out 同 x shape
    //     （与仓内其他 examples 的 aclCreateTensor 用法保持一致，此处省略）

    // 3. 两段式调用
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // CHECK_RET(aclnnMaskedScatterV2GetWorkspaceSize(selfTensor, maskTensor, updatesTensor,
    //                                                 outTensor, &workspaceSize, &executor) != ACL_SUCCESS, return 1);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_NORMAL) != ACL_SUCCESS, return 1);
        // [注意] tiling 的跨核计数槽要求零初始化 workspace
        CHECK_RET(aclrtMemset(workspace, workspaceSize, 0, workspaceSize) != ACL_SUCCESS, return 1);
    }
    // CHECK_RET(aclnnMaskedScatterV2(workspace, workspaceSize, executor, stream) != ACL_SUCCESS, return 1);
    CHECK_RET(aclrtSynchronizeStream(stream) != ACL_SUCCESS, return 1);

    // 4. 结果回读与比对（torch 参考：out = x.clone(); out[mask] = updates[:cnt]）
    // ... Device->Host + memcmp

    // 5. 资源释放
    // aclDestroyTensor / aclrtFree / DestroyStream / aclrtResetDevice / aclFinalize
    (void)workspace;
    return 0;
}
