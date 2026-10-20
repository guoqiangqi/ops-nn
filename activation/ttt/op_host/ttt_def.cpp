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
 * \file ttt_def.cpp
 * \brief Ttt 算子原型定义（arch35 - Ascend950）
 *
 * 输入 addr/len 均为 uint64 张量，无输出（副作用型算子）：
 *   addr[i] - 第 i 个条目待搬运数据所在的 GM 地址
 *   len[i]  - 第 i 个条目待搬运的 uint64 元素个数
 * 属性：
 *   action - 0: GM -> L2（预取，L2 cache hint PERSISTENT）
 *            1: L2 -> GM（回写，L2 cache hint LAST）
 *   max    - 单条目搬运长度上限（len > max 时截断为 max）
 */

#include "register/op_def_registry.h"

namespace ops {

class Ttt : public OpDef {
public:
    explicit Ttt(const char* name) : OpDef(name)
    {
        this->Input("addr")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("len")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Attr("action").AttrType(REQUIRED).Int();
        this->Attr("max").AttrType(REQUIRED).Int();

        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false);
        this->AICore().AddConfig("ascend950", aiCoreConfig);
    }
};

OP_ADD(Ttt);
} // namespace ops
