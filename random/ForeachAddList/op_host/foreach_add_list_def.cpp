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
 * \file foreach_add_list_def.cpp
 * \brief Operator definition for ForeachAddList
 */

#include "register/op_def_registry.h"

namespace ops {

class ForeachAddList : public OpDef {
public:
    explicit ForeachAddList(const char* name) : OpDef(name)
    {
        this->Input("inputs1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({
                {ge::DT_FLOAT, ge::FORMAT_ND, ge::DT_FLOAT, ge::FORMAT_ND, ge::DT_FLOAT, ge::FORMAT_ND},
                {ge::DT_FLOAT16, ge::FORMAT_ND, ge::DT_FLOAT16, ge::FORMAT_ND, ge::DT_FLOAT16, ge::FORMAT_ND},
                {ge::DT_INT32, ge::FORMAT_ND, ge::DT_INT32, ge::FORMAT_ND, ge::DT_INT32, ge::FORMAT_ND}
            })
            .AutoContiguous();
        
        this->Input("inputs2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({
                {ge::DT_FLOAT, ge::FORMAT_ND, ge::DT_FLOAT, ge::FORMAT_ND, ge::DT_FLOAT, ge::FORMAT_ND},
                {ge::DT_FLOAT16, ge::FORMAT_ND, ge::DT_FLOAT16, ge::FORMAT_ND, ge::DT_FLOAT16, ge::FORMAT_ND},
                {ge::DT_INT32, ge::FORMAT_ND, ge::DT_INT32, ge::FORMAT_ND, ge::DT_INT32, ge::FORMAT_ND}
            })
            .AutoContiguous();
        
        this->Output("outputs")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({
                {ge::DT_FLOAT, ge::FORMAT_ND, ge::DT_FLOAT, ge::FORMAT_ND, ge::DT_FLOAT, ge::FORMAT_ND},
                {ge::DT_FLOAT16, ge::FORMAT_ND, ge::DT_FLOAT16, ge::FORMAT_ND, ge::DT_FLOAT16, ge::FORMAT_ND},
                {ge::DT_INT32, ge::FORMAT_ND, ge::DT_INT32, ge::FORMAT_ND, ge::DT_INT32, ge::FORMAT_ND}
            })
            .AutoContiguous();
        
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "foreach_add_list");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(ForeachAddList);

} // namespace ops
