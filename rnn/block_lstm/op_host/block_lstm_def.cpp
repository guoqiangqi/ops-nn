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
 * InferShape/InferDataType are registered once via IMPL_OP: InferShape in
 * op_host/block_lstm_infershape.cpp, InferDataType in op_graph/block_lstm_graph_infer.cpp.
 */
#include "register/op_def_registry.h"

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

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(BlockLstm);

}   // namespace ops
