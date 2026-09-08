/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// gru_block_cell_package/op_host/gru_block_cell_def.cpp
// =============================================================================
//
// ROLE: Operator definition (OpDef) for GruBlockCell.
//   Task 18 起本 OpDef 原型与 docs/gru_block_cell/develop/proto.md §1 逐项一致：
//   - 6 输入（x / hPrev / wRu / wC / bRu / bC），全 REQUIRED、DT_FLOAT、FORMAT_ND；
//   - 4 输出（r / u / c / h），全 REQUIRED、DT_FLOAT、FORMAT_ND；
//   - 无 Attr 声明（对齐 TF REGISTER_OP，属性面仅 dtype 约束 T: {float}）；
//   - AICore 配置对齐 proto.md（fp32 单 dtype → 外层枚举 1 个 kernel binary）。
//   原样例（scale_custom 范式）OpDef 整段以 [REF_SAMPLE] 注释保留于下方。
//
//   原有 TilingData 结构体注册（op_kernel 侧 GET_TILING_DATA_WITH_STRUCT 真实调用 +
//   op_host 侧 IMPL_OP_OPTILING/TilingParse 注册链，见 arch35/gru_block_cell_tiling_arch35.cpp）
//   与本文件算子注册语句均保留，未因改原型而丢失。
//
// CONTENTS:
//   - class GruBlockCell : public OpDef — operator definition（对齐 proto.md §1）
//   - 算子注册宏调用（GruBlockCell）
//
// OPERATOR NAME VARIANTS:
//   PascalCase   : GruBlockCell   — class name, 注册宏参数
//   snake_case   : gru_block_cell  — filename
// =============================================================================

#include "register/op_def_registry.h" // OpDef base class, 注册宏

namespace ops {

// ---------------------------------------------------------------------------
// [REF_SAMPLE] 原样例 OpDef（scale_custom 范式：x/scale/bias 3 入 + y 1 出 +
// axis/num_axes/scale_from_blob 3 Attr，fp16/fp32/bf16 三 dtype → 3 个 kernel
// binary）——Task 18 原型改造时整段降级为注释保留，供后续任务对照样例结构；
// 生产原型以下方 proto.md 对齐版为准。
// ---------------------------------------------------------------------------
// class GruBlockCell : public OpDef {
// public:
//     explicit GruBlockCell(const char* name) : OpDef(name)
//     {
//         // --- Input: x ---
//         this->Input("x")
//             .ParamType(REQUIRED)
//             .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
//             .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
//             .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
//             .AutoContiguous();
//
//         // --- Input: scale ---
//         this->Input("scale")
//             .ParamType(REQUIRED)
//             .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
//             .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
//             .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
//             .AutoContiguous();
//
//         // --- Input: bias (OPTIONAL) ---
//         this->Input("bias")
//             .ParamType(OPTIONAL)
//             .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
//             .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
//             .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
//             .AutoContiguous();
//
//         // --- Output: y ---
//         this->Output("y")
//             .ParamType(REQUIRED)
//             .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
//             .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
//             .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
//             .AutoContiguous();
//
//         // --- Attributes: axis / num_axes / scale_from_blob ---
//         this->Attr("axis").Int(1L);
//         this->Attr("num_axes").Int(1L);
//         this->Attr("scale_from_blob").Bool(true);
//
//         // --- AICore Configuration for Ascend 950 (sample) ---
//         OpAICoreConfig aiCoreConfig;
//         aiCoreConfig.DynamicCompileStaticFlag(true)
//             .DynamicFormatFlag(false)
//             .DynamicRankSupportFlag(true)
//             .DynamicShapeSupportFlag(true)
//             .NeedCheckSupportFlag(false)
//             .PrecisionReduceFlag(true)
//             .ExtendCfgInfo("opFile.value", "gru_block_cell");
//         this->AICore().AddConfig("ascend950", aiCoreConfig);
//     }
// };
// （原样例末尾的算子注册调用行，注释保留）

// ---------------------------------------------------------------------------
// class GruBlockCell : public OpDef — GruBlockCell 算子定义（对齐 proto.md §1）
//
// 接口（GRU 单步 cell，B = batch、I = inputSize、H = hiddenSize）：
//   输入  x [B,I] / hPrev [B,H] / wRu [I+H,2H] / wC [I+H,H] / bRu (2H,) / bC (H,)
//   输出  r / u / c / h 恒为 [B,H]（4 输出同形，对齐 TF SetShapeFn）
//   约束  全部张量 fp32 + ND；无 Attr（属性面仅 dtype 约束 T: {float}）
//
// 注册面（分离注册，非本类内联）：
//   InferShape / InferDataType 经 IMPL_OP_INFERSHAPE（op_host/gru_block_cell_infershape.cpp
//   与 op_graph/gru_block_cell_graph_infer.cpp，当前为 Task 18 接口桩）；
//   Tiling 经 IMPL_OP_OPTILING（op_host/arch35/gru_block_cell_tiling_arch35.cpp）。
// ---------------------------------------------------------------------------
class GruBlockCell : public OpDef {
public:
    explicit GruBlockCell(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("hPrev")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("wRu")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("wC")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bRu")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bC")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("r")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("u")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("c")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("h")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 无 Attr 声明（对齐 TF REGISTER_OP，属性面仅 dtype 约束 T: {float}）
        // InferShape/InferDataType 经 IMPL_OP_INFERSHAPE、Tiling 经 IMPL_OP_OPTILING 分离注册（见 DESIGN §3/§9.8）

        OpAICoreConfig aiCoreConfig;
        aiCoreConfig
            .DynamicCompileStaticFlag(true) // 静态 shape 统一 kernel
            .DynamicFormatFlag(false)       // 固定 ND
            .DynamicRankSupportFlag(false)  // rank 恒 2/1
            .DynamicShapeSupportFlag(true)  // B/I/H 可变
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false) // 禁止编译器降精度（fp32 路径保真）
            .ExtendCfgInfo("opInterface.value", "gru_block_cell")
            .ExtendCfgInfo("opFile.value", "gru_block_cell");
        this->AICore().AddConfig("ascend950", aiCoreConfig);
    }
};

// 算子注册（GruBlockCell）:
//   Registers the GruBlockCell OpDef class with the CANN operator definition registry.
//   This makes the operator visible to op_build and the rest of the CANN toolchain.
OP_ADD(GruBlockCell);
} // namespace ops
