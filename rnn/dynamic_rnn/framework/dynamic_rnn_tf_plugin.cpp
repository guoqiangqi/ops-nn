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
 * \file dynamic_rnn_tf_plugin.cpp
 * \brief
 */

#include "register/register.h"
#include "framework/plugin_util.h"
#include "graph/operator.h"
#include "log/log.h"

using google::protobuf::Message;
using std::vector;

namespace domi {
uint32_t wRnnInputPosition = 1;

static Status DynamicRNNParserParams(const std::vector<const google::protobuf::Message*> inside_nodes, ge::Operator& op)
{
    OP_LOGI(GetOpName(op).c_str(), "Enter DynamicRNN fusion parser.");

    // 旧实现基于 TF protobuf NodeDef 提取 forget_bias / time_major（node_def.pb.h 在新工具链已不存在），
    // 此处保留默认值；如需恢复该解析逻辑，需在新仓融合框架下基于 ge::Operator 重写。
    bool time_major = true;
    float forget_bias = 0.0f;
    op.SetAttr("time_major", time_major);
    op.SetAttr("forget_bias", forget_bias);
    OP_LOGD(GetOpName(op).c_str(), "parser stage set DynamicRNN's attr time_major is %s forget_bias is %.1f",
            time_major ? "true" : "false", forget_bias);

    ge::TensorDesc input_desc = op.GetInputDesc(wRnnInputPosition);
    input_desc.SetOriginFormat(ge::FORMAT_HWCN);
    input_desc.SetFormat(ge::FORMAT_HWCN);

    if (op.UpdateInputDesc(wRnnInputPosition, input_desc) != ge::GRAPH_SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "Update input desc fail, index:%u.", wRnnInputPosition);
        return FAILED;
    }

    return SUCCESS;
}

// 来自 dynamic_rnn_plugin.cc：TF 原生 DynamicRNN
REGISTER_CUSTOM_OP("DynamicRNN")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("DynamicRNN")
    .ParseParamsByOperatorFn(AutoMappingByOpFn)
    .FusionParseParamsFn(DynamicRNNParserParams)
    .ImplyType(ImplyType::TVM);

// 来自 dynamic_rnn_tf_plugin.cc：DynamicRnn（保持原独立注册语义，不附加融合解析）
REGISTER_CUSTOM_OP("DynamicRNN")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("DynamicRnn")
    .ParseParamsByOperatorFn(AutoMappingByOpFn)
    .ImplyType(ImplyType::TVM);
} // namespace domi
