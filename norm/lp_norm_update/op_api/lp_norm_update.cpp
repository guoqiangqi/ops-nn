/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file lp_norm_update.cpp
 * \brief
 */
#include "level0/lp_norm_update.h"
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

// *******************************************************************************************************
// ******************************** [AI CORE] LpNormUpdate 算子入口 ***************************************
// *******************************************************************************************************


namespace l0op {
    OP_TYPE_REGISTER(LpNormUpdate);

    static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
        op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_DOUBLE,
        op::DataType::DT_COMPLEX64, op::DataType::DT_COMPLEX128
    };

    static bool IsAiCoreSupport(const aclTensor *self) {
        return CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
    }

    // AI CORE算子kernel
    static const aclTensor *LpNormUpdateAiCore(
        const aclTensor *self, int64_t p, float eps, const op::DataType relType,
        const aclTensor *updateOut, aclOpExecutor *executor) {
        L0_DFX(LpNormUpdateAiCore, self, p, eps, relType, updateOut);
        auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
            LpNormUpdate,
            OP_INPUT(self),
            OP_OUTPUT(updateOut),
            OP_ATTR(p, eps)
        );
        OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "LpNormUpdateAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
            return nullptr);
        return updateOut;
    }

    // AI CPU算子kernel
    static const aclTensor *LpNormUpdateAiCpu(
        const aclTensor *self, int64_t p, float eps,
        const op::DataType relType, const aclTensor *updateOut,
        aclOpExecutor *executor) {
        L0_DFX(LpNormUpdateAiCpu, self, p, eps, relType);
        static internal::AicpuTaskSpace space("LpNormUpdate");
        auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
            LpNormUpdate,
            OP_ATTR_NAMES({"p", "eps"}),
            OP_INPUT(self),
            OP_OUTPUT(updateOut),
            OP_ATTR(p, eps)
        );
        OP_CHECK(ret == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "LpNormUpdateAiCpu ADD_TO_LAUNCHER_LIST_AICPU failed."), return nullptr);
        return updateOut;
    }

    const aclTensor *LpNormUpdate(const aclTensor *self,
                                  int64_t p,
                                  float eps,
                                  const op::DataType relType,
                                  aclOpExecutor *executor) {
        if (self->GetDataType() != static_cast<op::DataType>(ACL_FLOAT)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "LpNormUpdate selftype [%s] && current shape [%s].",
                    op::ToString(self->GetDataType()).GetString(), op::ToString(self->GetViewShape()).GetString());
            return nullptr;
        }

        // 调用INNER_SHAPE计算输出大小
        auto updateOut = executor->AllocTensor(self->GetViewShape(), self->GetDataType(), self->GetViewFormat());

        if (IsAiCoreSupport(self)) {
            return LpNormUpdateAiCore(self, p, eps, relType, updateOut, executor);
        } else {
            return LpNormUpdateAiCpu(self, p, eps, relType, updateOut, executor);
        }
    }
}   // namespace l0op的使用