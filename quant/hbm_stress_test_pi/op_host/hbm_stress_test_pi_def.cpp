/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hbm_stress_test_pi_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
class HbmStressTestPi : public OpDef {
public:
    explicit HbmStressTestPi(const char* name) : OpDef(name)
    {
        this->Input("input_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("output_gm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("mode_count").Int();
        this->Attr("jump_type").Int();
        this->Attr("mte_time").Int();
        this->Attr("nop_time").Int();
        this->Attr("duration").Int();

        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(HbmStressTestPi);
} // namespace ops
