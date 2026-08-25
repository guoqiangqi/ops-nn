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
 * \file block_lstm_tf_plugin.cpp
 * \brief TF plugin: maps tf.raw_ops.BlockLSTM (V1) and tf.raw_ops.BlockLSTMV2 (V2)
 *        to the unified CANN op "BlockLstm".
 *
 * V1 (BlockLSTM):   gate_order="icfo", has forget_bias attribute
 * V2 (BlockLSTMV2): gate_order="ifco", no forget_bias (fixed 0.0)
 *
 * AutoMappingByOpFn maps all common attributes (forget_bias, cell_clip, use_peephole)
 * by name; this plugin only adds the gate_order attribute that TF does not have.
 * V1 vs V2 is distinguished by checking whether forget_bias exists on the source op.
 */
#include "register/register.h"
#include "framework/plugin_util.h"

namespace domi {

static Status ParseParamsBlockLstm(const ge::Operator& src, ge::Operator& dst)
{
    if (AutoMappingByOpFn(src, dst) != SUCCESS) {
        OP_LOGE(GetOpName(dst).c_str(), "auto mapping failed.");
        return FAILED;
    }

    float forgetBias = 0.0f;
    if (src.GetAttr("forget_bias", forgetBias) == ge::GRAPH_SUCCESS) {
        (void)dst.SetAttr("gate_order", ge::AscendString("icfo"));
    } else {
        (void)dst.SetAttr("gate_order", ge::AscendString("ifco"));
    }

    return SUCCESS;
}

REGISTER_CUSTOM_OP("BlockLstm")
    .FrameworkType(TENSORFLOW)
    .OriginOpType(std::vector<ge::AscendString>{ge::AscendString("BlockLSTM"), ge::AscendString("BlockLSTMV2")})
    .ParseParamsByOperatorFn(ParseParamsBlockLstm)
    .ImplyType(ImplyType::TVM);

} // namespace domi
