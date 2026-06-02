/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "shrink.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"

using namespace op;
namespace l0op{
OP_TYPE_REGISTER(Shrink);

// Ascend910 / Ascend310P: FP16/FP32
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_910 = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16
};

// Ascend910B (arch32): FP16/FP32 only (BF16 Kernel仅arch35实例化)
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_910B = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16
};

// Ascend950 (arch35): FP16/FP32 + BF16
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST_950 = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16
};

static inline const std::initializer_list<DataType>& GetDtypeSupportList()
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (curArch == NpuArch::DAV_3510) {
        return DTYPE_SUPPORT_LIST_950;
    }
    if (curArch == NpuArch::DAV_2201) {
        return DTYPE_SUPPORT_LIST_910B;
    }
    return DTYPE_SUPPORT_LIST_910;
}

//根据芯片类型、dtype判断算子是否支持走aicore
static inline bool IsAiCoreSupport(DataType inputDtype) {
    return CheckType(inputDtype, GetDtypeSupportList());
}

//AICORE算子kernel
static inline const aclTensor* ShrinkAiCore(const aclTensor* input, float lambd, float bias, aclTensor* output, aclOpExecutor* executor){
    L0_DFX(ShrinkAiCore, input, lambd, bias, output);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Shrink, OP_INPUT(input), OP_OUTPUT(output), OP_ATTR(lambd, bias));
    OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ShrinkAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."), return nullptr);
    return output;
}

const aclTensor* Shrink(const aclTensor* input, float lambd, float bias, aclOpExecutor* executor){
    auto output = executor->AllocTensor(input->GetViewShape(), input->GetDataType());

    if(IsAiCoreSupport(input->GetDataType())) {
        return ShrinkAiCore(input, lambd, bias, output, executor);
    }
    return nullptr;
}
} //namespace l0op