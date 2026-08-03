/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhang Taining <@Ja_Morant__>
 * - Su Tonghua <@sutonghua>
 * - Li Xing <@li-xingHIT>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 * @file sigmoid_grad_v2.cpp
 */

#include "sigmoid_grad_v2.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(SigmoidGradV2);

const aclTensor* SigmoidGradV2(const aclTensor* y, const aclTensor* dy, aclOpExecutor* executor)
{
    CHECK_RET(y != nullptr, nullptr);
    CHECK_RET(dy != nullptr, nullptr);
    CHECK_RET(executor != nullptr, nullptr);

    OP_CHECK(y->GetDataType() == dy->GetDataType(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y and dy must have the same dtype."), return nullptr);
    OP_CHECK(y->GetViewShape() == dy->GetViewShape(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y and dy must have the same shape."), return nullptr);

    auto dx = executor->AllocTensor(y->GetViewShape(), y->GetDataType(), y->GetViewFormat());
    CHECK_RET(dx != nullptr, nullptr);

    L0_DFX(SigmoidGradV2, y, dy, dx);
    const auto ret = ADD_TO_LAUNCHER_LIST_AICORE(SigmoidGradV2, OP_INPUT(y, dy), OP_OUTPUT(dx));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SigmoidGradV2 ADD_TO_LAUNCHER_LIST_AICORE failed."), return nullptr);
    return dx;
}
}  // namespace l0op
