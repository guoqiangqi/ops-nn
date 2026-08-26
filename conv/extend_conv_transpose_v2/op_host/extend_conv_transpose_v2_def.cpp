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
 * \file extend_conv_transpose_v2_def.cpp
 * \brief
 */

#include <register/op_def_registry.h>

namespace ops {
class ExtendConvTransposeV2 : public OpDef {
public:
    explicit ExtendConvTransposeV2(const char* name) : OpDef(name)
    {
        this->Attr("strides").AttrType(REQUIRED).ListInt();
        this->Attr("pads").AttrType(REQUIRED).ListInt();
        this->Attr("dilations").AttrType(OPTIONAL).ListInt({1, 1, 1, 1, 1});
        this->Attr("groups").AttrType(OPTIONAL).Int(1);
        this->Attr("data_format").AttrType(OPTIONAL).String("NDHWC");
        this->Attr("output_padding").AttrType(OPTIONAL).ListInt({0, 0, 0, 0, 0});
        this->Attr("offset_x").AttrType(OPTIONAL).Int(0);
        this->Attr("fusion_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("y_quant_mode").AttrType(OPTIONAL).Int(0);
    }
};
OP_ADD(ExtendConvTransposeV2);
} // namespace ops
