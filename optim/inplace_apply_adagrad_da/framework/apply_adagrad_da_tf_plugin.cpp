/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_adagrad_da_tf_plugin.cpp
 * \brief TF adapter for tf.raw_ops.ApplyAdagradDA / ResourceApplyAdagradDA.
 *
 * Ascend950 devices map directly onto InplaceApplyAdagradDA (the kernel of
 * this repository); every other soc keeps the built-in ApplyAdagradDA. The
 * target is resolved once at .so load time.
 */
#include <vector>

#include "register/register.h"
#include "framework/plugin_util.h"                                  /* SocVersionStartsWith */

namespace domi {

static bool g_isInplaceTarget = SocVersionStartsWith("Ascend950");

/* Hand-rolled REGISTER_CUSTOM_OP: the target name is a runtime expression. */
static OpReceiver register_apply_adagrad_da =
    OpRegistrationData(g_isInplaceTarget ? "InplaceApplyAdagradDA" : "ApplyAdagradDA")
        .FrameworkType(TENSORFLOW)
        .OriginOpType(std::vector<ge::AscendString>{"ApplyAdagradDA", "ResourceApplyAdagradDA"})
        .ParseParamsByOperatorFn(AutoMappingByOpFn)
        .ImplyType(ImplyType::TVM);
} // namespace domi
