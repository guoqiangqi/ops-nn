/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_ext2_v2_def.cpp
 * \brief OpDef for MaxPoolExt2V2 (compatible with TensorFlow tf.nn.max_pool2d)
 */

#include "register/op_def_registry.h"

namespace ops {
class MaxPoolExt2V2 : public OpDef {
public:
    // 8 种 dtype（与 SE 文档 5.3 节数据类型组合一致）
    const std::vector<ge::DataType> maxPoolExt2V2XDataType = {ge::DT_FLOAT16, ge::DT_FLOAT,   ge::DT_INT8,
                                                              ge::DT_INT16,   ge::DT_INT32,   ge::DT_INT64,
                                                              ge::DT_UINT8,   ge::DT_UINT16};
    const std::vector<ge::Format> maxPoolExt2V2XFormat = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                           ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

    explicit MaxPoolExt2V2(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(maxPoolExt2V2XDataType)
            .Format(maxPoolExt2V2XFormat)
            .UnknownShapeFormat(maxPoolExt2V2XFormat)
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(maxPoolExt2V2XDataType)
            .Format(maxPoolExt2V2XFormat)
            .UnknownShapeFormat(maxPoolExt2V2XFormat)
            .AutoContiguous();
        // ATTR 布局: ksize(0), strides(1), padding(2), data_format(3)
        this->Attr("ksize").AttrType(REQUIRED).ListInt();
        this->Attr("strides").AttrType(REQUIRED).ListInt();
        this->Attr("padding").AttrType(REQUIRED).String();
        this->Attr("data_format").AttrType(OPTIONAL).String("NHWC");

        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "max_pool_ext2_v2_apt");
        this->AICore().AddConfig("ascend950", aiCoreConfig);
    }
};

OP_ADD(MaxPoolExt2V2);
} // namespace ops
