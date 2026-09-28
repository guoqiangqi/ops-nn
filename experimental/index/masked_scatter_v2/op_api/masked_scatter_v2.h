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
 * \file masked_scatter_v2.h
 * \brief L0 definition of masked_scatter_v2
 */
#ifndef __MASKED_SCATTER_V2_L0_H__
#define __MASKED_SCATTER_V2_L0_H__
#include "opdev/op_executor.h"
#include "opdev/acl/acl_tensor.h"

namespace l0op {
const aclTensor* MaskedScatterV2(const aclTensor* self, const aclTensor* mask, const aclTensor* updates,
                                 aclOpExecutor* executor);
} // namespace l0op
#endif // __MASKED_SCATTER_V2_L0_H__
