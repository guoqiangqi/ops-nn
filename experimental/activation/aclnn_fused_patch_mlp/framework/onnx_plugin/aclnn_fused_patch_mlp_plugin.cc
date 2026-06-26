/* -------------------------------------------------------------------------
 * This file is part of the MindStudio project.
 * Copyright (c) 2025 Huawei Technologies Co.,Ltd.
 *
 * MindStudio is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 *          http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 * ------------------------------------------------------------------------- */

#include "register/register.h"

namespace domi {
// ★ 修复: Onnx ParseParams 函数名拼写错误
// 原: ParseParamaclnnFusedPatchMlp (缺少 's')
// 改为: ParseParamsAclnnFusedPatchMlp
Status ParseParamsAclnnFusedPatchMlp(const ge::Operator& op_src, ge::Operator& op_dest)
{
    // To do: Implement the operator plugin by referring to the Onnx Operator Development Guide.
    return SUCCESS;
}

// ★ 修复: 注册时同步更新函数名引用
// register aclnnFusedPatchMlp op info to GE
REGISTER_CUSTOM_OP("aclnnFusedPatchMlp") // Set the registration name of operator
    .FrameworkType(ONNX)                 // Operator name with the original framework
    .OriginOpType("")                    // Set the original frame type of the operator
    .ParseParamsByOperatorFn(
        ParseParamsAclnnFusedPatchMlp); // Registering the callback function for parsing operator parameters
} // namespace domi