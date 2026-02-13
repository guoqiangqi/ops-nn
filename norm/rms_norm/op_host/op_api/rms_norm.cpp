/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rms_norm.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(RmsNorm);

constexpr size_t MODE_V3_NUM = 2;

const std::array<aclTensor*, MODE_V3_NUM> RmsNorm(
    const RmsNormParams& params, aclOpExecutor* executor)
{
    L0_DFX(RmsNorm, params.input, params.gamma, params.rstd, params.eps);
    Shape meanOutShape = params.input->GetViewShape();
    Shape gammaShape = params.gamma->GetViewShape();
    auto output = executor->AllocTensor(params.input->GetViewShape(), params.input->GetDataType(), Format::FORMAT_ND);
    auto rstdOut = executor->AllocTensor(params.rstd->GetViewShape(), params.rstd->GetDataType(), Format::FORMAT_ND);

    ADD_TO_LAUNCHER_LIST_AICORE(
        RmsNorm, OP_INPUT(params.input, params.gamma), OP_OUTPUT(output, rstdOut),
        OP_ATTR(static_cast<float>(params.eps)));

    return {output, rstdOut};
}

} // namespace l0op
