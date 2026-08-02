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
 * \file apply_adam_with_amsgrad_def.cpp
 * \brief ApplyAdamWithAmsgrad 算子定义（对齐 canndev REG_OP(ApplyAdamWithAmsgrad)）
 *
 * 输入 (11): var, m, v, vhat, beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad
 *   - var/m/v/vhat/grad: 主张量 (shape = var shape)
 *   - beta1_power/beta2_power/lr/beta1/beta2/epsilon: 标量 (1,)，ValueDepend(REQUIRED, TILING)
 *     让 host Tiling 阶段直读 const 值（用于 host 预计算 lr_t）
 * 输出 (1): var（m / v / vhat 通过 inplace 语义随输入 GM 地址更新，无显式输出端口）
 * 属性 (1): use_locking (bool, default=false, 语义占位)
 *
 * dtype: 仅 FLOAT32（对齐同族 ApplyAdamWithAmsgradV2 的 A2 支持范围：var/m/v/vhat/grad
 *   与标量均为 fp32）。仅适配 Ascend950 (arch35 / DAV_3510)。
 */
#include "register/op_def_registry.h"

namespace ops {
class ApplyAdamWithAmsgrad : public OpDef {
public:
    explicit ApplyAdamWithAmsgrad(const char* name) : OpDef(name)
    {
        // ---- 状态张量输入（var/m/v/vhat）+ grad，dtype 随 var（fp32） ----
        this->Input("var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("m")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("v")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("vhat")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // ---- 标量 (1,) 输入：ValueDepend(REQUIRED, TILING) 让 host 直读 const ----
        this->Input("beta1_power")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .ValueDepend(REQUIRED, DependScope::TILING)
            .AutoContiguous();
        this->Input("beta2_power")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .ValueDepend(REQUIRED, DependScope::TILING)
            .AutoContiguous();
        this->Input("lr")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .ValueDepend(REQUIRED, DependScope::TILING)
            .AutoContiguous();
        this->Input("beta1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .ValueDepend(REQUIRED, DependScope::TILING)
            .AutoContiguous();
        this->Input("beta2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .ValueDepend(REQUIRED, DependScope::TILING)
            .AutoContiguous();
        this->Input("epsilon")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .ValueDepend(REQUIRED, DependScope::TILING)
            .AutoContiguous();
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // ---- 输出 (单输出 var；m / v / vhat 通过 inplace 语义随输入 GM 地址更新) ----
        this->Output("var")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        // ---- 属性 (use_locking, 语义占位，与 proto REG_OP 一致；不参与计算) ----
        this->Attr("use_locking").AttrType(OPTIONAL).Bool(false);

        // ---- AICore 配置：仅 ascend950（arch35 / DAV_3510） ----
        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "apply_adam_with_amsgrad");
        this->AICore().AddConfig("ascend950", aiCoreConfig);
    }
};
OP_ADD(ApplyAdamWithAmsgrad);
} // namespace ops
