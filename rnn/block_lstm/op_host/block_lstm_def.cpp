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
 * \file block_lstm_def.cpp
 * \brief Unified TF BlockLSTM (V1+V2) -- OpDef only. fp32, Ascend 950PR.
 *
 *     IN : seq_len_max(int64), x, cs_prev, h_prev, w, wci, wcf, wco, b
 *     OUT: i, cs, f, o, ci, co, h                       each [T, B, H]
 *     ATTR: forget_bias=0.0, cell_clip=0.0, use_peephole=false, gate_order="ifco"
 *
 * gate_order="icfo" -> TF BlockLSTM (V1): forget_bias defaults 1.0, cell_clip defaults 3.0
 * gate_order="ifco" -> TF BlockLSTMV2 (V2): forget_bias defaults 0.0, cell_clip defaults 0.0
 *
 * InferShape/InferDataType are in block_lstm_infershape.cpp (collected by build
 * system into proto .so for GEIR/GE FE loading).
 */
#include "register/op_def_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "graph/operator.h"

namespace ge {

static ge::graphStatus InferShape4BlockLstmDef(gert::InferShapeContext* context)
{
    const gert::Shape* x = context->GetInputShape(1);
    const gert::Shape* csPrev = context->GetInputShape(2);
    if (x == nullptr || csPrev == nullptr || x->GetDimNum() != 3 || csPrev->GetDimNum() != 2) {
        return GRAPH_FAILED;
    }
    for (size_t k = 0; k < 7; ++k) {
        gert::Shape* out = context->GetOutputShape(k);
        if (out == nullptr) {
            return GRAPH_FAILED;
        }
        out->SetDimNum(3);
        out->SetDim(0, x->GetDim(0));
        out->SetDim(1, x->GetDim(1));
        out->SetDim(2, csPrev->GetDim(1));
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4BlockLstmDef(gert::InferDataTypeContext* context)
{
    /* Strict dtype uniformity (interface contract, 2026-09-15 decision):
     * mirror of op_graph/block_lstm_graph_infer.cpp -- all float operands
     * (x..b, indices 1..8) must share x's dtype; GE would otherwise insert an
     * implicit Cast and silently accept mixed inputs. */
    const auto dt = context->GetInputDataType(1);
    for (size_t k = 2; k <= 8; ++k) {
        if (context->GetInputDataType(k) != dt) {
            return GRAPH_FAILED;
        }
    }
    for (size_t k = 0; k < 7; ++k) {
        context->SetOutputDataType(k, dt);
    }
    return ge::GRAPH_SUCCESS;
}

}   // namespace ge

namespace ops {

class BlockLstm : public OpDef {
public:
    explicit BlockLstm(const char* name) : OpDef(name)
    {
        this->Input("seq_len_max")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        auto in = [this](const char* n) -> OpParamDef& {
            return this->Input(n)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        };
        auto out = [this](const char* n) -> OpParamDef& {
            return this->Output(n)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        };

        in("x");            // [T, B, I]
        in("cs_prev");      // [B, H]
        in("h_prev");       // [B, H]
        in("w");            // [I+H, 4H]  TF's fused layout
        in("wci");          // [H]  REQUIRED even when use_peephole=false (TF always passes them)
        in("wcf");          // [H]
        in("wco");          // [H]
        in("b");            // [4H]

        out("i");
        out("cs");
        out("f");
        out("o");
        out("ci");
        out("co");
        out("h");

        this->Attr("forget_bias").AttrType(OPTIONAL).Float(0.0);
        this->Attr("cell_clip").AttrType(OPTIONAL).Float(0.0);
        this->Attr("use_peephole").AttrType(OPTIONAL).Bool(false);
        this->Attr("gate_order").AttrType(OPTIONAL).String("ifco");

        this->SetInferShape(ge::InferShape4BlockLstmDef).SetInferDataType(ge::InferDataType4BlockLstmDef);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(BlockLstm);

}   // namespace ops
