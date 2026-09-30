/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You should obtain a copy of the License at
 *
 * http://www.hiascend.com/hiascend/cann_open_source
 */

/*!
 * \file fused_weight_quant_mat_mul_def.cpp
 * \brief FusedWeightQuantMatMul OpDef 注册。
 *        原型注册完整能力面（proto 层）；本文件仅注册一期实现的 dtype 组合
 *        （A16W8：x fp16 × weight int8 × antiquant_scale uint64 × y fp16 × bias{fp16,int32}），
 *        A16W4 / 输出量化等组合待后续阶段实现时再扩展注册。
 *        仅 mc62（1952），仅图模式。
 *        注意：各输入的 dtype/format 列表长度必须一致（矩形，每组代表一个 dtype 组合），
 *        否则 ini 生成器会丢弃全部 dtype/format 信息导致二进制编译失败。
 */

#include "register/op_def_registry.h"

namespace ops {
class FusedWeightQuantMatMul : public OpDef {
public:
    explicit FusedWeightQuantMatMul(const char* name) : OpDef(name)
    {
        OpAICoreConfig aicoreConfig;
        // 组合0：bias fp16；组合1：bias int32（bias 缺省场景由 HAS_BIAS=0 实例化覆盖）
        aicoreConfig.Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.Input("antiquant_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        // 一期不支持 antiquant_offset/quant_scale/quant_offset（checker 强制为空），
        // dtype 仅为编译占位，与底座 mc62 行为一致
        aicoreConfig.Input("antiquant_offset")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.Input("quant_scale")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.Input("quant_offset")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_UINT64, ge::DT_UINT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.Input("bias")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT16, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true);
        this->AICore().AddConfig("mc62", aicoreConfig);
    }
};

OP_ADD(FusedWeightQuantMatMul);
} // namespace ops
