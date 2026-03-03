/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file scatter_nd_update_v2.cpp
 * \brief
 */

#include "scatter_nd_update_v2.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_def.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "op_api/aclnn_util.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(ScatterNdUpdateV2);

// ScatterNdUpdateV2 支持的数据类型
static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BOOL,
    op::DataType::DT_BF16, op::DataType::DT_INT64, op::DataType::DT_INT32,
    op::DataType::DT_INT16, op::DataType::DT_INT8};

// ScatterNdUpdateV2 支持的索引数据类型
static const std::initializer_list<op::DataType> AICORE_INDEX_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_INT32, op::DataType::DT_INT64};

inline static bool IsAiCoreSupport(const aclTensor* self, const aclTensor* indices) {
    return CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST) &&
           CheckType(indices->GetDataType(), AICORE_INDEX_DTYPE_SUPPORT_LIST);
}

// AiCore的执行逻辑
inline static const aclTensor* ScatterNdUpdateV2AiCore(const aclTensor* self, const aclTensor* indices,
                                                       const aclTensor* updates, aclOpExecutor* executor) {
    L0_DFX(ScatterNdUpdateV2AiCore, self, indices, updates);
    auto retAicore =
        ADD_TO_LAUNCHER_LIST_AICORE(ScatterNdUpdateV2,
                                    OP_INPUT(self, indices, updates), OP_OUTPUT(self));
    CHECK_RET(retAicore == ACLNN_SUCCESS, nullptr);
    return self;
}

const aclTensor* ScatterNdUpdateV2(const aclTensor* self, const aclTensor* indices, const aclTensor* updates,
                                   aclOpExecutor* executor) {
    if (IsAiCoreSupport(self, indices)) {
        return ScatterNdUpdateV2AiCore(self, indices, updates, executor);
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ScatterNdUpdateV2 not support dtype: self=%s, indices=%s",
            op::ToString(self->GetDataType()).GetString(), op::ToString(indices->GetDataType()).GetString());
    return nullptr;
}

}  // namespace l0op
