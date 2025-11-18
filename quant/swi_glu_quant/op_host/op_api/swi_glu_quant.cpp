/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swi_glu_quant.cpp
 * \brief
 */

#include "swi_glu_quant.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;
namespace l0op {

OP_TYPE_REGISTER(SwiGluQuant);

const std::tuple<const aclTensor*, const aclTensor*> SwiGluQuant(const aclTensor *x, const aclTensor *smoothScalesOptional,
                             const aclTensor *offsetsOptional, const aclTensor *groupIndexOptional,
                             bool activateLeft, const std::string& quantModeOptional, int64_t groupListTYPE, int64_t dstType,
                             const aclTensor *yOut, const aclTensor *scaleOut,
                             aclOpExecutor* executor)
{
    L0_DFX(SwiGluQuant, x, smoothScalesOptional, offsetsOptional, groupIndexOptional,
           activateLeft, quantModeOptional, groupListTYPE, dstType, yOut, scaleOut);

    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(SwiGluQuant,
                                            OP_INPUT(x, smoothScalesOptional, offsetsOptional, groupIndexOptional),
                                            OP_OUTPUT(yOut, scaleOut),
                                            OP_ATTR(activateLeft, quantModeOptional, groupListTYPE, dstType));
    if (retAicore != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "SwiGluQuant ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return std::tuple<aclTensor*, aclTensor*>(nullptr, nullptr);
    }
    return std::tuple<const aclTensor*, const aclTensor*>(yOut, scaleOut);
}

}