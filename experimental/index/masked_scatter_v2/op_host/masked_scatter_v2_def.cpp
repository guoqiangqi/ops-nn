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
 * \file masked_scatter_v2_def.cpp
 * \brief MaskedScatterV2 ophost (Ascend 950PR enhanced variant)
 *
 * v2 语义补充：
 *   - mask 支持相对 x 的右对齐广播（kernel 原生分段直读，准入限制见 README「约束说明」）；
 *   - updates 按 mask=true 的扁平顺序依次消耗，长度须覆盖广播展开后的 true 元素数。
 */
#include "register/op_def_registry.h"

namespace ops {
namespace {
// v2 首批 dtype：950PR kernel 已验证的 4 种；其余 A2 支持的 dtype 为后续扩展项（README）。
constexpr std::initializer_list<ge::DataType> kValueDtypes = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                                                              ge::DT_INT32};
constexpr std::initializer_list<ge::Format> kNdFormats4 = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                           ge::FORMAT_ND};

// 950PR AICore 配置工厂：动态 shape/rank 打开；位等语义算子，无精度回退路径故关闭 need-check。
OpAICoreConfig BuildAscend950Config()
{
    OpAICoreConfig cfg;
    cfg.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(false)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .PrecisionReduceFlag(true)
        .ExtendCfgInfo("opFile.value", "masked_scatter_v2");
    return cfg;
}
}  // namespace

class MaskedScatterV2 : public OpDef {
public:
    explicit MaskedScatterV2(const char *name) : OpDef(name)
    {
        // x：值张量，dtype/updates/out 三侧一致性由 infershape 与 tiling 校验
        this->Input("x")
            .ParamType(REQUIRED)
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND})
            .DataType(kValueDtypes)
            .Format(kNdFormats4);
        // mask：布尔掩码，仅 BOOL；广播能力见 README 约束说明（右对齐、native 准入）
        this->Input("mask")
            .ParamType(REQUIRED)
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND})
            .DataType({ge::DT_BOOL})
            .Format({ge::FORMAT_ND});
        // updates：按 mask=true 扁平顺序消耗
        this->Input("updates")
            .ParamType(REQUIRED)
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND})
            .DataType(kValueDtypes)
            .Format(kNdFormats4);
        // y：shape/dtype 跟随 x（infershape 保证）
        this->Output("y")
            .ParamType(REQUIRED)
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND})
            .DataType(kValueDtypes)
            .Format(kNdFormats4);

        this->AICore().AddConfig("ascend950pr", BuildAscend950Config());
    }
};

OP_ADD(MaskedScatterV2);
}  // namespace ops
