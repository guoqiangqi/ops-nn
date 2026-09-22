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
 * \file block_lstm_grad_def.cpp
 * \brief Unified TF BlockLSTMGrad (V1+V2) -- OpDef only. fp32, Ascend 950PR.
 *
 * IN : seq_len_max, x, cs_prev, h_prev, w, wci, wcf, wco, b,
 * i, cs, f, o, ci, co, h, cs_grad, h_grad
 * OUT: x_grad, cs_prev_grad, h_prev_grad, w_grad, wci_grad, wcf_grad, wco_grad, b_grad
 * ATTR: use_peephole=false, gate_order="ifco"
 *
 * InferShape/InferDataType are in block_lstm_grad_infershape.cpp (single registration).
 */
#include "register/op_def_registry.h"

namespace ops {

class BlockLstmGrad : public OpDef {
public:
    explicit BlockLstmGrad(const char* name) : OpDef(name)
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

        in("x");
        in("cs_prev");
        in("h_prev");
        in("w");
        in("wci");
        in("wcf");
        in("wco");
        in("b");
        in("i");
        in("cs");
        in("f");
        in("o");
        in("ci");
        in("co");
        in("h");
        in("cs_grad");
        in("h_grad");

        out("x_grad");
        out("cs_prev_grad");
        out("h_prev_grad");
        out("w_grad");
        out("wci_grad");
        out("wcf_grad");
        out("wco_grad");
        out("b_grad");

        this->Attr("use_peephole").AttrType(OPTIONAL).Bool(false);
        this->Attr("gate_order").AttrType(OPTIONAL).String("ifco");

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(BlockLstmGrad);

} // namespace ops
