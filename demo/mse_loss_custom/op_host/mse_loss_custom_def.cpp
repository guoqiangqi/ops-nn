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
 * \file mse_loss_custom_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
class MseLossCustom : public OpDef {
public:
    explicit MseLossCustom(const char* name) : OpDef(name)
    {
        // 输入参数说明 - input
        this->Input("input")                                    
            .ParamType(REQUIRED)                                
            .DataType({ge::DT_FLOAT})             
            .Format({ge::FORMAT_ND})             
            .UnknownShapeFormat({ge::FORMAT_ND}) 
            .AutoContiguous();                                  
        
        // 输入参数说明 - target
        this->Input("target")                                    
            .ParamType(REQUIRED)                                
            .DataType({ge::DT_FLOAT})             
            .Format({ge::FORMAT_ND})             
            .UnknownShapeFormat({ge::FORMAT_ND}) 
            .AutoContiguous();                                  

        // 输出参数说明
        this->Output("output") 
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        
        // reduction属性: mean/sum/none
        this->Attr("reduction")
            .AttrType(OPTIONAL)
            .String("mean");

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "mse_loss_custom_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(MseLossCustom); // 添加算子信息库
} // namespace ops
