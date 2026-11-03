/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/operator_reg.h"
#include "log/log.h"
namespace ge {
static graphStatus VerifyLambNextRightInputTypes(Operator& op)
{
    static const char* kInputNames[] = {"input_square", "input_mul2", "mul2_x", "mul3_x", "truediv1_recip", "add2_y"};
    auto firstType = op.GetInputDescByName(kInputNames[0]).GetDataType();
    for (const auto* name : kInputNames) {
        auto dtype = op.GetInputDescByName(name).GetDataType();
        if (dtype != DT_FLOAT16 && dtype != DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE("LambNextRight", name, Ops::Base::ToString(dtype).c_str(), "fp16 or fp32");
            return GRAPH_FAILED;
        }
        if (dtype != firstType) {
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON("LambNextRight", name, Ops::Base::ToString(dtype).c_str(),
                                                   "All GEIR inputs must have the same dtype as input_square");
            return GRAPH_FAILED;
        }
    }
    return GRAPH_SUCCESS;
}
static const VerifyFuncRegister kLambNextRightVerifyRegister("LambNextRight", VerifyLambNextRightInputTypes);
} // namespace ge
