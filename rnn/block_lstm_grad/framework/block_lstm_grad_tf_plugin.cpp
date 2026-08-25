/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_lstm_grad_tf_plugin.cpp
 * \brief TF plugin: maps tf.raw_ops.BlockLSTMGrad (V1) and tf.raw_ops.BlockLSTMGradV2 (V2)
 *        to the unified CANN op "BlockLstmGrad".
 *
 * V1 (BlockLSTMGrad):   gate_order="icfo"
 * V2 (BlockLSTMGradV2): gate_order="ifco"
 *
 * The TF grad ops do not carry forget_bias, so V1 vs V2 is distinguished by
 * checking the source op type name.
 */
#include "register/register.h"
#include "framework/plugin_util.h"

namespace domi {

static Status ParseParamsBlockLstmGrad(const ge::Operator& src, ge::Operator& dst)
{
    if (AutoMappingByOpFn(src, dst) != SUCCESS) {
        OP_LOGE(GetOpName(dst).c_str(), "auto mapping failed.");
        return FAILED;
    }

    ge::AscendString opType;
    if (src.GetOpType(opType) == ge::GRAPH_SUCCESS && opType == "BlockLSTMGrad") {
        (void)dst.SetAttr("gate_order", ge::AscendString("icfo"));
    } else {
        (void)dst.SetAttr("gate_order", ge::AscendString("ifco"));
    }

    return SUCCESS;
}

REGISTER_CUSTOM_OP("BlockLstmGrad")
    .FrameworkType(TENSORFLOW)
    .OriginOpType(std::vector<ge::AscendString>{ge::AscendString("BlockLSTMGrad"), ge::AscendString("BlockLSTMGradV2")})
    .ParseParamsByOperatorFn(ParseParamsBlockLstmGrad)
    .ImplyType(ImplyType::TVM);

} // namespace domi
