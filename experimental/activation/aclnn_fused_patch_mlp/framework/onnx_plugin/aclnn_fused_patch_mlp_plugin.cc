/* -------------------------------------------------------------------------
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ------------------------------------------------------------------------- */

#include "register/register.h"

namespace domi {

// Parse parameters for aclnnFusedPatchMlp operator from ONNX format
Status ParseParamsAclnnFusedPatchMlp(const ge::Operator& op_src, ge::Operator& op_dest)
{
    // Parse operator parameters from ONNX to GE format
    // TODO: Implement specific parameter mapping as needed
    (void)op_src;
    (void)op_dest;
    return SUCCESS;
}

// Register custom operator to GE framework
REGISTER_CUSTOM_OP("aclnnFusedPatchMlp")
    .FrameworkType(ONNX)
    .OriginOpType("")
    .ParseParamsByOperatorFn(ParseParamsAclnnFusedPatchMlp);

} // namespace domi
