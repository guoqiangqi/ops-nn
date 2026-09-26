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
 * \file scatter_add_bwd.h
 * \brief
 */
#ifndef OP_API_INC_LEVEL0_OP_SCATTER_ADD_BWD_H
#define OP_API_INC_LEVEL0_OP_SCATTER_ADD_BWD_H

#include "opdev/op_executor.h"

namespace l0op {
// L0 ScatterAddBwd：调用 Ascend C kernel，输出 (x_grad, s_grad)
// 调用前 y_grad/x/s 必须已转为连续内存
std::tuple<const aclTensor*, const aclTensor*> ScatterAddBwd(const aclTensor* yGrad, const aclTensor* x,
                                                             const aclTensor* s, const aclTensor* indices,
                                                             aclOpExecutor* executor);
} // namespace l0op

#endif // OP_API_INC_LEVEL0_OP_SCATTER_ADD_BWD_H
