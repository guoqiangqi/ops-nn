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
 *   The DataType / Format support lists of x, deq_scale and y are parallel and
 *   the operator is ND only (arch35), so every entry uses FORMAT_ND. The four
 *   dtype combinations keep this order:
 *
 *     combo 0: x int32, deq_scale uint64,  y float16
 *     combo 1: x int32, deq_scale uint64,  y float32
 *     combo 2: x int32, deq_scale float16, y float16
 *     combo 3: x int32, deq_scale float16, y float32
 *
 *   y dtype is selected by attr `dtype` (0 -> float32, 1 -> float16) and must
 *   agree with the registered combination. The operator is element-wise, so
 *   the channel axis that deq_scale binds to is derived from the rank of x.
 *
 *   A uint64 deq_scale carries the IEEE-754 bit pattern of the fp32 scale in
 *   its low 32 bits; the high 32 bits are ignored by the kernel. A float16
 *   deq_scale is the scale value itself (cast to fp32, no bit reinterpretation).
 *
 *   attrs: sqrt_mode:Bool=false, relu_flag:Bool=false, dtype:Int=1 (float16).
 */
#include "register/op_def_registry.h"

namespace ops {
class AscendDequant : public OpDef {
public:
    explicit AscendDequant(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("deq_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64, ge::DT_UINT64, ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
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
        this->AICore().AddConfig("mc62", config_950);
        this->AICore().AddConfig("ascend350", config_950);
        this->AICore().AddConfig("ascend960dt", config_950);
    }
};

OP_ADD(AscendDequant);
} // namespace ops
