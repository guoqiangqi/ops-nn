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
 * \brief MaskedScatterV2 ophost（Ascend 950PR 增强版）
 *
 * 语义要点：
 *   - y 为 x 的逐元素条件搬移结果：mask=true 处取 updates 前缀值，否则取 x；
 *   - mask 支持右对齐广播（kernel 原生分段直读，准入见 README「约束说明」）；
 *   - updates 按 mask=true 扁平顺序消耗，长度须覆盖广播展开后的 true 元素数。
 */
#include "register/op_def_registry.h"

namespace ops {
namespace {
// v2 首批 dtype（950PR kernel 已验证）；其余 dtype 为 A2 版支持、v2 后续扩展项。
const std::vector<ge::DataType> kValueDtypes = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT32};
const std::vector<ge::Format> kValueFormats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};

// 值输入（x / updates / y）统一注册：ND 格式、自动连续化。
void BindValuePort(OpDef& def, const char* port, bool output)
{
    OpParamDef& p = output ? def.Output(port) : def.Input(port);
    p.ParamType(REQUIRED);
    p.DataType(kValueDtypes);
    p.Format(kValueFormats);
    p.UnknownShapeFormat(std::vector<ge::Format>{ge::FORMAT_ND});
    p.AutoContiguous();
}

// mask 输入：仅 BOOL 单 dtype，ND 格式。
void BindMaskPort(OpDef& def, const char* port)
{
    OpParamDef& p = def.Input(port);
    p.ParamType(REQUIRED);
    p.DataType(std::vector<ge::DataType>{ge::DT_BOOL});
    p.Format(std::vector<ge::Format>{ge::FORMAT_ND});
    p.UnknownShapeFormat(std::vector<ge::Format>{ge::FORMAT_ND});
    p.AutoContiguous();
}

// 950PR AICore 配置：动态 shape/rank；位等语义算子关闭 need-check。
void ConfigureAscend950(OpDef& def)
{
    OpAICoreConfig cfg;
    cfg.DynamicCompileStaticFlag(true);
    cfg.DynamicFormatFlag(false);
    cfg.DynamicRankSupportFlag(true);
    cfg.DynamicShapeSupportFlag(true);
    cfg.NeedCheckSupportFlag(false);
    cfg.PrecisionReduceFlag(true);
    cfg.ExtendCfgInfo("opFile.value", "masked_scatter_v2");
    def.AICore().AddConfig("ascend950pr", cfg);
}
} // namespace

class MaskedScatterV2 : public OpDef {
public:
    explicit MaskedScatterV2(const char* name) : OpDef(name)
    {
        BindValuePort(*this, "x", false);
        BindMaskPort(*this, "mask");
        BindValuePort(*this, "updates", false);
        BindValuePort(*this, "y", true);
        ConfigureAscend950(*this);
    }
};

OP_ADD(MaskedScatterV2);
} // namespace ops
