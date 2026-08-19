/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// ascend_requant_package/op_host/ascend_requant_def.cpp
// =============================================================================
//
// ROLE: Operator definition (OpDef) for AscendRequant.
//   This file defines the operator's complete interface to the CANN AICore
//   compilation pipeline. It specifies:
//   - Input/output tensor names, dtypes, formats, and whether they are REQUIRED or OPTIONAL
//   - Operator attributes (axis, num_axes, scale_from_blob) with default values
//   - AICore configuration: dynamic shape/rank support, precision reduction, kernel file link
//
//   The OpDef class is used by op_build to generate stubs and by the tiling
//   infrastructure to understand the operator interface at compile time.
//
// CONTENTS:
//   - class AscendRequant : public OpDef — operator definition
//   - registration macro — registers AscendRequant with the framework
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : AscendRequant   — class name, registration argument
//   snake_case   : ascend_requant  — filename
//   UPPER_SNAKE  : ASCEND_REQUANT  — (not directly used)
//
// NAME REPLACEMENT RULES (to create FooBar operator):
//   AscendRequant → FooBar                           (class name, registration)
//   ascend_requant_def → foo_bar_def                 (filename)
//   ascend_requant_apt → foo_bar_apt                 (kernel file reference)
//   ascend950 → appropriate compute unit for target hardware
//
// =============================================================================

#include "register/op_def_registry.h" // OpDef base class, registration macro

namespace ops {

// ---------------------------------------------------------------------------
// class AscendRequant : public OpDef
//
// Operator definition class. The constructor chain-calls methods to define
// inputs, outputs, and attributes using a builder pattern.
//
// Prototype (from docs/ascend_requant/develop/proto.md):
//   Input  x         : REQUIRED, DT_INT32,  FORMAT_ND
//   Input  req_scale : REQUIRED, DT_UINT64, FORMAT_ND
//   Output y         : REQUIRED, DT_INT8,   FORMAT_ND
//   Attr   relu_flag : OPTIONAL, Bool(default=false)
// ---------------------------------------------------------------------------
class AscendRequant : public OpDef {
public:
    explicit AscendRequant(const char* name) : OpDef(name)
    {
        // --- Input: x ---
        // The primary input tensor (quantized int32). REQUIRED.
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // --- Input: req_scale ---
        // The requantization scale tensor (uint64). REQUIRED.
        // Broadcast-compatible with x via numpy broadcast rules.
        this->Input("req_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // --- Output: y ---
        // The output tensor (int8). REQUIRED.
        // y.shape = x.shape; y.dtype is always int8 (promotion=fixed).
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // --- Attribute: relu_flag (Bool, default=false) ---
        // Controls whether ReLU is applied after requantization.
        this->Attr("relu_flag").AttrType(OPTIONAL).Bool(false);

        // --- AICore Configuration for Ascend 950 ---
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "ascend_requant_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(AscendRequant);
} // namespace ops
