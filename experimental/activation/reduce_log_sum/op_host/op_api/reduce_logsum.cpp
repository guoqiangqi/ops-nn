/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "reduce_logsum.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ReduceLogSum);

// ========== 1. 修改：仅支持浮点型（LogSum 输入必须为正数）==========
static const std::initializer_list<op::DataType> aicore_dtype_support_list = {
    DataType::DT_FLOAT,      // FP32
    DataType::DT_FLOAT16     // FP16
};

// 根据芯片类型、dtype 判断算子是否支持走 AICore
static bool IsAiCoreSupport(const aclTensor* self)
{
    return CheckType(self->GetDataType(), aicore_dtype_support_list);
}

// ========== 2. 生成维度 Tensor（与原版相同）==========
static const aclTensor* GenerateDimTensor(const aclTensor* self, const aclIntArray* dim, aclOpExecutor* executor)
{
    if (dim->Size() == 0) {
        // dim 为空：对所有维度规约
        FVector<int64_t> dimVector;
        for (size_t i = 0; i < self->GetViewShape().GetDimNum(); i++) {
            dimVector.emplace_back(i);
        }
        return executor->ConvertToTensor(dimVector.data(), dimVector.size(), DataType::DT_INT64);
    }
    return executor->ConvertToTensor(dim, DataType::DT_INT64);
}

// ========== 3. AICORE 算子 Kernel（核心修改）==========
static const aclTensor* ReduceLogSumAiCore(
    const aclTensor* self, const aclTensor* dim, bool keepDim, const aclTensor* logSumOut, aclOpExecutor* executor)
{
    L0_DFX(ReduceLogSumAiCore, self, dim, keepDim, logSumOut);
    
    // 使用框架宏 ADD_TO_LAUNCHER_LIST_AICORE，将 ReduceLogSum 算子加入任务队列
    // 注意：noopWithEmptyAxes 是无用属性，避免动态编译错误
    bool noopWithEmptyAxes = true;
    
    ADD_TO_LAUNCHER_LIST_AICORE(
        ReduceLogSum,                    // 算子名：改为 ReduceLogSum
        OP_INPUT(self, dim),             // 输入：self, dim
        OP_OUTPUT(logSumOut),            // 输出：logSumOut
        OP_ATTR(keepDim, noopWithEmptyAxes)  // 属性：keepDim, noopWithEmptyAxes
    );
    
    return logSumOut;
}

// ========== 4. 主入口函数（核心修改）==========
const aclTensor* ReduceLogSum(
    const aclTensor* self, const aclIntArray* dim, bool keepDim, aclOpExecutor* executor)
{
    // self 如果为标量，不调用算子，直接返回
    if (self->GetViewShape().GetDimNum() == 0) {
        return self;
    }
    
    // 分配输出 tensor
    auto logSumOut = executor->AllocTensor(
        self->GetDataType(),           // 保持输入数据类型
        op::Format::FORMAT_ND,         // 输入格式
        op::Format::FORMAT_ND          // 输出格式
    );
    
    // 生成维度 tensor
    auto dimTensor = GenerateDimTensor(self, dim, executor);
    
    // 形状推导
    INFER_SHAPE(ReduceLogSum, OP_INPUT(self, dimTensor), OP_OUTPUT(logSumOut), OP_ATTR(keepDim));
    
    // 判断是否走 AICore
    if (IsAiCoreSupport(self)) {
        return ReduceLogSumAiCore(self, dimTensor, keepDim, logSumOut, executor);
    }
    
    // 不支持 AICore 时的处理（可扩展为 AICPU 路径）
    // 注意：当前实现假设一定支持 AICore，如需 AICPU 需额外实现
    OP_LOGW("ReduceLogSum: AiCore not supported for current dtype, fallback needed");
    
    return logSumOut;
}

} // namespace l0op

