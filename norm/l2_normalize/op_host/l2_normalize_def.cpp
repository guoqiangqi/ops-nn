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
 * \file l2_normalize_def.cpp
 * \brief L2Normalize op definition (arch35-only / Ascend950).
 *
 * Prototype identical to the ascend910b baseline (x -> y, attrs axis (ListInt) / eps (Float),
 * dtypes {float16, float32}, format ND), following the built-in REG_OP and the ascend910b
 * ops-info entry. The public prototype needs no per-SoC split, while this implementation is
 * build-time isolated by the ascend950-only AICore config, arch35 sources and CMake compute unit.
 */
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> dataType = {ge::DT_FLOAT16, ge::DT_FLOAT};
static const std::vector<ge::Format> dataFormat = {ge::FORMAT_ND, ge::FORMAT_ND};

class L2Normalize : public OpDef {
public:
    explicit L2Normalize(const char* name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType(dataType).Format(dataFormat);
        this->Output("y").ParamType(REQUIRED).DataType(dataType).Format(dataFormat);
        this->Attr("axis").AttrType(OPTIONAL).ListInt({});
        this->Attr("eps").AttrType(OPTIONAL).Float(1e-4f);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true).DynamicShapeSupportFlag(true).PrecisionReduceFlag(false);
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(L2Normalize);
} // namespace ops
