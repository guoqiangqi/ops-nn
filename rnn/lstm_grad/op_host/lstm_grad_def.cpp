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
 * \file lstm_grad_def.cpp
 * \brief LstmGrad prototype: single-layer, single-direction LSTM backward (BPTT) for ascend950.
 *
 * THE INPUT LIST IS EXACTLY WHAT Lstm PRODUCES, PLUS THE THREE INCOMING GRADIENTS. h, c, i, j, f, o
 * and tanhc are the forward's archive outputs, consumed here without reshaping. That is why the pair
 * is defined together: an archive whose layout has to be rearranged between the two nodes is a place
 * for the gate order to be permuted silently.
 *
 * dy AGAINST dh / dc -- these are three different gradients and conflating them double-counts one:
 *   dy [T, B, H]  the loss gradient with respect to the OUTPUT SEQUENCE, present at every step
 *   dh [B, H]     the gradient with respect to the returned FINAL hidden state h_n
 *   dc [B, H]     the gradient with respect to the returned FINAL cell state c_n
 * Since h_n is y[T-1], the kernel seeds its carry from dh and adds dy[t] inside the loop, which
 * yields dy[T-1] + dh at the last step. See RecVector in lstm_grad_impl.h.
 *
 * dw AND db MUST BE ZERO ON ENTRY. They are accumulated into with a GM atomic add, because the batch
 * axis is the cluster axis and every cluster holds only a partial. aclnnLstmBackwardV2 zeroes them
 * before launching; a caller driving this node directly must do the same. The consequence of the same
 * design is that dw and db are NOT bit-reproducible run to run -- atomic add fixes no summation
 * order. dx has no cross-cluster reduction and is bit-identical.
 */

#include "register/op_def_registry.h"

namespace ops {

class LstmGrad : public OpDef {
public:
    explicit LstmGrad(const char* name) : OpDef(name)
    {
        auto input = [this](const char* n) -> OpParamDef& {
            return this->Input(n)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        };
        auto output = [this](const char* n) -> OpParamDef& {
            return this->Output(n)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        };

        input("x"); // [T, B, I]
        input("w"); // [I+H, 4H]  the same fused weight Lstm takes
        /* REQUIRED although its VALUE is never read: db has b's shape, and declaring the tensor is how
         * that shape reaches this node without a second attribute to carry it. */
        input("b");      // [4H]
        input("init_h"); // [B, H]
        input("init_c"); // [B, H]
        input("h");      // [T, B, H]  Lstm's output_h
        input("c");      // [T, B, H]  Lstm's output_c
        input("i");      // [T, B, H]  archive
        input("j");      // [T, B, H]  archive
        input("f");      // [T, B, H]  archive
        input("o");      // [T, B, H]  archive
        input("tanhc");  // [T, B, H]  archive
        input("dy");     // [T, B, H]  gradient of the output sequence
        input("dh");     // [B, H]     gradient of the returned final hidden state
        input("dc");     // [B, H]     gradient of the returned final cell state

        this->Input("seq_length")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .ValueDepend(OPTIONAL);

        output("dw");      // [I+H, 4H]  MUST BE ZERO ON ENTRY -- accumulated with an atomic add
        output("db");      // [4H]       MUST BE ZERO ON ENTRY -- likewise
        output("dx");      // [T, B, I]
        output("dh_prev"); // [B, H]
        output("dc_prev"); // [B, H]

        /* Both attributes are REFUSED rather than ignored when they differ from the value below -- see
         * CheckAttrs in lstm_grad_tiling.cpp. gate_order selects the column order of w, b and dw, and
         * a wrong permutation leaves the gradient smooth and plausible. */
        this->Attr("direction").AttrType(OPTIONAL).String("UNIDIRECTIONAL");
        this->Attr("gate_order").AttrType(OPTIONAL).String("ifjo");

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opInterface.value", "lstm_grad")
            .ExtendCfgInfo("opFile.value", "lstm_grad");

        /* TWO-ARGUMENT AddConfig -- the one-argument overload silently discards the flags above. */
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(LstmGrad);

} // namespace ops
