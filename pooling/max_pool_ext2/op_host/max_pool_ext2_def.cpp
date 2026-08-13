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
 * \file max_pool_ext2_def.cpp
 * \brief OpDef for MaxPoolExt2 (compatible with TensorFlow tf.nn.max_pool2d)
 */

#include "register/op_def_registry.h"

namespace ops {
class MaxPoolExt2 : public OpDef {
public:
    // 8 种 dtype（MaxPoolExt2 REG_OP ∩ MaxPoolV3 ascend950 binary_config 交集）
    const std::vector<ge::DataType> maxPoolExt2XDataType = {ge::DT_FLOAT16, ge::DT_FLOAT,   ge::DT_INT8,
                                                             ge::DT_INT16,   ge::DT_INT32,   ge::DT_INT64,
                                                             ge::DT_UINT8,   ge::DT_UINT16};
    const std::vector<ge::Format> maxPoolExt2XFormat = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                         ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

    explicit MaxPoolExt2(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(maxPoolExt2XDataType)
            .Format(maxPoolExt2XFormat)
            .UnknownShapeFormat(maxPoolExt2XFormat)
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(maxPoolExt2XDataType)
            .Format(maxPoolExt2XFormat)
            .UnknownShapeFormat(maxPoolExt2XFormat)
            .AutoContiguous();
        // ATTR 布局: ksize(0), strides(1), padding(2), data_format(3)
        // ksize/strides 是 ATTR（与 MaxPoolV2 的 INPUT 不同，无值依赖）
        this->Attr("ksize").AttrType(REQUIRED).ListInt();
        this->Attr("strides").AttrType(REQUIRED).ListInt();
        this->Attr("padding").AttrType(REQUIRED).String();
        this->Attr("data_format").AttrType(OPTIONAL).String("NHWC"); // 默认 NHWC（与 TensorFlow 一致）

        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "max_pool_ext2_apt");
        this->AICore().AddConfig("ascend950", aiCoreConfig);
    }
};

OP_ADD(MaxPoolExt2);
} // namespace ops
