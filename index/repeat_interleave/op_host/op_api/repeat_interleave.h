/**
 * Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
 * This File is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
 * Please refer to the Licence for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file repeat_interleave.h
 * \brief
 */
#ifndef PTA_NPU_OP_API_INC_LEVEL0_OP_REPEAT_INTERLEAVE_OP_H_
#define PTA_NPU_OP_API_INC_LEVEL0_OP_REPEAT_INTERLEAVE_OP_H_

#include "opdev/op_executor.h"

namespace l0op {
    const aclTensor *RepeatInterleave(const aclTensor* x, const aclTensor* repeats, int64_t axis, int64_t outputSize,
        aclOpExecutor *executor);
    
    const aclTensor *RepeatInterleaveV2(const aclTensor* x, const aclTensor* repeats, int64_t axis, int64_t outputSize,
        aclOpExecutor *executor);
}

#endif // PTA_NPU_OP_API_INC_LEVEL0_OP_REPEAT_INTERLEAVE_OP_H_