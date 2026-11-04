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
 * \file ascend_dequant_def.cpp
 * \brief AscendDequant operator definition.
 *
 *   AscendDequant(x:int32, deq_scale:uint64) -> y:float16
 *   attrs: sqrt_mode:Bool=false, relu_flag:Bool=false, dtype:Int=1
 *
 *   deq_scale is a uint64 container whose low 32 bits carry the IEEE-754 bit
 *   pattern of the fp32 scale; the high 32 bits are ignored by the kernel.
 */
#include "register/op_def_registry.h"

namespace ops {
class AscendDequant : public OpDef {
public:
    explicit AscendDequant(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("deq_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("sqrt_mode").AttrType(OPTIONAL).Bool(false);
        this->Attr("relu_flag").AttrType(OPTIONAL).Bool(false);
        this->Attr("dtype").AttrType(OPTIONAL).Int(1L);

        OpAICoreConfig config_950;
        config_950.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "ascend_dequant_apt");
        this->AICore().AddConfig("ascend950", config_950);
        this->AICore().AddConfig("ascend960dt", config_950);
    }
};

OP_ADD(AscendDequant);
} // namespace ops
