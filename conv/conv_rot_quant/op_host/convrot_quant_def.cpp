/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file convrot_quant_def.cpp
 * \brief ConvRotQuant算子定义文件，定义算子的输入输出、数据类型、格式等
 */
#include "register/op_def_registry.h"

namespace ops {
class ConvRotQuant : public OpDef {
public:
    explicit ConvRotQuant(const char* name) : OpDef(name)
    {
        /*=====================================================================
         * 输入Tensor定义
         *=====================================================================*/

        // 输入x: [M, K] 2维矩阵，数据类型为BF16
        // DataType数量必须与Format数量、UnknownShapeFormat数量一致
        this->Input("x")
            .ParamType(REQUIRED)                    // 必需参数
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})    // 动态Shape时的格式
            .AutoContiguous();                       // 确保内存连续

        // 输入rot: [K, N] 2维旋转矩阵，数据类型为BF16
        // K和N必须相等（支持值：16, 64, 256, 1024, 4096）
        this->Input("rot")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        /*=====================================================================
         * 输出Tensor定义
         *=====================================================================*/

        // 输出y: [M, N] 量化后的结果，数据类型为INT4或INT8
        // 根据dst_type属性决定输出类型
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT4, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        // 输出scale: [M] 每行的量化缩放因子，数据类型为FLOAT
        // 用于反量化时恢复原始值
        this->Output("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        /*=====================================================================
         * 属性定义（可选）
         *=====================================================================*/

        // dst_type: 指定输出y的数据类型（DT_INT4=29, DT_INT8=2）
        // 当前版本中此属性已预留，实际数据类型在InferShape中确定
        // this->Attr("dst_type")
        //     .AttrType(OPTIONAL)
        //     .Int(ge::DT_INT8);

        /*=====================================================================
         * OpAICoreConfig原型注册与管理
         *=====================================================================*/

        OpAICoreConfig aicoreConfig;
        // 标识该算子是否支持入图时的静态Shape编译
        aicoreConfig.DynamicCompileStaticFlag(true)
            // 用于标识是否自动推导算子输入输出支持的dtype和format
            .DynamicFormatFlag(false)
            // 标识算子是否支持dynamicRank（动态维度）
            .DynamicRankSupportFlag(true)
            // 标识算子是否支持入图时的动态Shape场景
            .DynamicShapeSupportFlag(true)
            // 标识是否在算子融合阶段调用算子参数校验函数
            .NeedCheckSupportFlag(false)
            // 标识是否开启精度优化
            .PrecisionReduceFlag(true)
            // 指定kernel入口文件名（对应文件名 conv_rot_quant.cpp）
            .ExtendCfgInfo("opFile.value", "conv_rot_quant");

        // 注册支持的芯片型号
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

// 注册算子ConvRotQuant
OP_ADD(ConvRotQuant);

} // namespace ops