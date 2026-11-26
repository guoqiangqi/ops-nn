/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hbm_stress_test_pi.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(HbmStressTestPi);

const aclTensor* HbmStressTestPi(const aclTensor* inputGm, int64_t modeCount, int64_t jumpType, int64_t mteTime,
                                 int64_t nopTime, int64_t duration, aclOpExecutor* executor, int64_t shapeout)
{
    L0_DFX(HbmStressTestPi, inputGm, modeCount, jumpType, mteTime, nopTime, duration);
    op::Shape indexShape = {shapeout};
    auto outTensor = executor->AllocTensor(indexShape, inputGm->GetDataType());
    ADD_TO_LAUNCHER_LIST_AICORE(HbmStressTestPi, OP_INPUT(inputGm), OP_OUTPUT(outTensor),
                                OP_ATTR(modeCount, jumpType, mteTime, nopTime, duration));
    return outTensor;
}
} // namespace l0op
