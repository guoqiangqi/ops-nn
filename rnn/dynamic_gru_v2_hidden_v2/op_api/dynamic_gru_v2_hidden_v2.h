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
 * \file dynamic_gru_v2_hidden_v2.h
 * \brief l0op declaration of DynamicGRUV2HiddenV2.
 */

#ifndef OP_API_INC_LEVEL0_DYNAMIC_GRU_V2_HIDDEN_V2_H_
#define OP_API_INC_LEVEL0_DYNAMIC_GRU_V2_HIDDEN_V2_H_

#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "aclnn/acl_meta.h"

namespace l0op {
const std::tuple<aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*, aclTensor*> DynamicGruV2HiddenV2(
    const aclTensor* xWeightInput, const aclTensor* weightHidden, const aclTensor* biasHidden,
    const aclTensor* seqLength, const aclTensor* initH, const char* direction, int64_t cellDepth, double keepProb,
    double cellClip, int64_t numProj, bool timeMajor, const char* activation, const char* gateOrder, bool resetAfter,
    bool isTraining, aclTensor* yOut, aclTensor* outputHOut, aclTensor* updateOut, aclTensor* resetOut,
    aclTensor* newOut, aclTensor* hiddenNewOut, aclOpExecutor* executor);
} // namespace l0op

#endif // OP_API_INC_LEVEL0_DYNAMIC_GRU_V2_HIDDEN_V2_H_
