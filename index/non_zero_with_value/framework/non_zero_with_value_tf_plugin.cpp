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
 * \file non_zero_with_value_tf_plugin.cpp
 * \brief TensorFlow plugin for NonZeroWithValue. Mirrors canndev's nonzero_with_value_plugin.cc:
 *        AutoMappingFn + output_type -> dtype attribute remap.
 */
#include "register/register.h"
#include "framework/plugin_util.h"
#include "log/log.h"

namespace domi {
static Status AutoMappingFnNonZeroWithValue(const google::protobuf::Message* op_src, ge::Operator& op)
{
    Status ret = AutoMappingFn(op_src, op);
    if (ret != SUCCESS) {
        return FAILED;
    }
    // 初值取 IR 声明的默认值（proto `ATTR(dtype, Type, DT_INT32)`、def `Attr("dtype").Int(ge::DT_INT32)`）：
    // TF 图里 output_type 是可选的，缺省时必须落到这个默认值，**不能读未初始化值**再写进 dtype。
    // 这里不因取不到属性而返回 FAILED —— 那会让原本合法（未显式给 output_type）的图建不起来，
    // 属于把支持面改窄。
    ge::DataType outputDataType = ge::DT_INT32;
    if (op.GetAttr("output_type", outputDataType) != ge::GRAPH_SUCCESS) {
        OP_LOGI(GetOpName(op).c_str(), "attr output_type not set, fall back to default DT_INT32.");
    }
    (void)op.SetAttr("dtype", outputDataType);
    return ret;
}

REGISTER_CUSTOM_OP("NonZeroWithValue")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("NonZeroWithValue")
    .ParseParamsFn(AutoMappingFnNonZeroWithValue)
    .ImplyType(ImplyType::TVM);
} // namespace domi
