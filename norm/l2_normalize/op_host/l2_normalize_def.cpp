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
 * Prototype identical to the built-in GE IR baseline (canndev nn_batch_norm_ops.h):
 * (x) -> y, attrs axis (ListInt, default {}) / eps (Float, default 1e-4f),
 * dtypes {float16, float32} (spec dtype_policy: same_as_first_input, no bf16).
 * No prototype diff vs the public IR, so no soc isolation: a single ascend950
 * AICore config is added; the kernel is isolated via op_kernel/arch35 +
 * add_kernel_sources(... ascend950). A2/A3 code paths are not touched.
 *
 * Dynamic-shape capability (spec shape_constraints): known-rank dynamic dims are
 * supported (DynamicShapeSupportFlag), dynamic rank is NOT promised
 * (DynamicRankSupportFlag stays off).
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
