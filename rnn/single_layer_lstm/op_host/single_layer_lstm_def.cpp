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
 * \file single_layer_lstm_def.cpp
 * \brief SingleLayerLstm: one layer, one direction, LSTM forward for ascend950 -- fp32, fp16, bf16.
 *
 * WHY THIS OPERATOR EXISTS
 * ------------------------
 * Ascend 950 has no working LSTM today. In CANN 9.1.0, DynamicRNN appears in the built-in ops-info
 * for ascend910b and ascend910_93 and ZERO times across all five ascend950 ops-info files, and none
 * of the 365 kernels under ascend950/ops_nn matches rnn/lstm. So on A5 the aclnn route builds a
 * DynamicRNN node with no binary behind it, and the aclop route cannot even select the operator.
 * This is a capability gap, not a performance problem.
 *
 * This operator fills it with the narrow case that carries PyTorch's nn.LSTM main path -- one layer,
 * one direction, fp32 -- and takes over from DynamicRNN on ascend950 one capability at a time. The
 * public interface does not change: aclnnLSTM dispatches to l0op::SingleLayerLstm when the call is
 * ascend950 && fp32 && !bidirectional && batchSizes == nullptr, and to l0op::DynamicRNN otherwise.
 *
 * WHY THIS NAME
 * -------------
 * rnn/single_layer_lstm_grad already registers SingleLayerLstmGrad -- for ascend910b, ascend910_93
 * and ascend950, with an arch35 kernel -- and has no forward counterpart of that name. This is that
 * counterpart: the same scope, the same input ordering convention (x, w, b, ..., seq_length last),
 * and the eight outputs below are the archive its fifteen inputs consume, with no reshaping between.
 * The backward is therefore NOT part of this work; nothing on that side changes.
 *
 * WHAT IS DELIBERATELY ABSENT
 * ---------------------------
 * Multi-layer, bidirectional and packed sequences are composed above this operator, one node per
 * (layer, direction), which is how aclnnLSTM already drives DynamicRNN. They stay out of the
 * prototype because the kernel's design rests on there being no cross-cluster dependency inside a
 * launch, and a layer loop in the prototype would put one there.
 *
 * There is no op_graph/ and no framework/. An L0 operator that only aclnn reaches needs no GEIR
 * prototype -- single_layer_lstm_grad ships without one -- and a REG_OP is added the day graph mode
 * wants it, not before, when op_graph/ and framework/ each bring their own review gate.
 *
 * TENSOR CONTRACT
 * ---------------
 *   w [I+H, 4H]  FUSED, input rows first. Rows [I, I+H) are the hidden weight ALREADY TRANSPOSED,
 *                which is exactly the operand the recurrence's cube wants, so the kernel reaches it
 *                with a pointer offset and copies nothing. DynamicRNN's forward uses this layout and
 *                this orientation (its tiling checks w[0] == I+H, w[1] == 4H); so does the BlockLstm
 *                of PR 9170. A caller holding a PyTorch weight_hh [4H, H] transposes once per layer
 *                per forward, at the aclnn level.
 *   y            the same quantity as output_h. Both are declared because DynamicRNN declares both
 *                and a drop-in replacement has to; the kernel writes them from one buffer.
 *
 * THE ARCHIVE IS FOUR SEPARATE GATE TENSORS, not one packed [T, B, 4H] buffer. That makes the
 * gate-order trap unrepresentable at the interface: a wrong permutation inside a packed buffer leaves
 * the result smooth and plausible and nothing downstream reports it. All four are always written --
 * an output the kernel skipped would return whatever was already in that memory, which is not the
 * same thing as returning zero.
 *
 * THREE DTYPES, ALL IMPLEMENTED, AND THE ARITHMETIC IS FP32 IN ALL THREE. aclnnLSTM's callers are
 * not all fp32, so half precision is part of what taking over this node means, not a later phase.
 * One binary is built per combination; the kernel reads the width as DTYPE_W -- w, not x, because
 * x is DT_FLOAT in all three combinations (see the note on Input("x") below). Which parts of the
 * kernel see that width and which stay fp32 -- and why -- is stated once, in
 * op_kernel/arch35/single_layer_lstm_layout.h. The consequence visible HERE is the dtype lists
 * below, plus input_size's alignment rule, which follows the width where hidden_size's does not.
 *
 * `b` IS DT_FLOAT IN ALL THREE COMBINATIONS. It is the one input whose dtype does not follow x, and
 * that is not an oversight: it reaches the cube through the bias table, which takes fp32 and
 * nothing else, and it is [4H] -- small enough that converting it once at the aclnn level costs
 * less than a cross-core widening round inside phase A's handshake would. The positional lists
 * below express that directly; DynamicRNN spells the same shape with its uint8 `mask`.
 */

#include "register/op_def_registry.h"

namespace ops {

class SingleLayerLstm : public OpDef {
public:
    explicit SingleLayerLstm(const char* name) : OpDef(name)
    {
        /* THESE LISTS ARE POSITIONAL, NOT SETS. Entry k of DataType/Format/UnknownShapeFormat on
         * EVERY input and output together describe the k-th supported combination, so all of them
         * must have the same length -- including inputs whose dtype does not vary. DynamicRNN spells
         * this out by declaring its uint8 `mask` as {DT_UINT8, DT_UINT8} against its two float
         * combinations.
         *
         * Get it wrong and the failure is in the PACKAGE build, not here: scripts/util/
         * ascendc_bin_param_build.py takes the combination count from input 0 and then indexes every
         * other input with it, so a short list is an IndexError halfway through gen_bin_scripts with
         * no mention of which parameter was short. */
        auto input = [this](const char* n) -> OpParamDef& {
            return this->Input(n)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        };
        auto output = [this](const char* n) -> OpParamDef& {
            return this->Output(n)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        };

        /* x IS DT_FLOAT IN EVERY COMBINATION, like `b` and like the saved outputs below. In a
         * stacked LSTM layer l+1's x is layer l's h, which this operator hands over at fp32, and
         * layer 0's is an exact widening of the caller's tensor; materialising it at the operator's
         * width in between is an intermediate rounding the reference does not do. The kernel reads
         * it straight into the cube at every width, so it also removes the x half of the widening
         * prologue. Three entries, not one: the lists are positional. */
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND}); // [T, B, I]
        input("w"); // [I+H, 4H]  fused, input rows first, hidden rows already transposed

        /* b [4H] = b_ih + b_hh, DT_FLOAT in every combination -- see the note on `b` above.
         *
         * DECLARED HERE, THIRD, AND NOT MOVED TO THE END WHERE THE OTHER HAND-WRITTEN INPUT SITS.
         * The order of these calls IS the IR input order, which the kernel entry's parameter list,
         * the IDX_IN_* constants in single_layer_lstm_tiling.cpp and l0op::SingleLayerLstm's
         * OP_INPUT all index positionally. Reordering it builds and then reads the bias out of
         * init_h.
         *
         * Three entries, not one: the lists are positional (see the note above the input lambda),
         * so a shorter one is indexed past its end during the package build. */
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        input("init_h"); // [B, H]
        input("init_c"); // [B, H]

        /* A SCALAR maximum sequence length, not DynamicRNN's per-sample length vector: the recurrence
         * runs the full T and the steps at or past this value are written as zero. That is the
         * BlockLstm seq_len_max semantics, and it is the only masking a persistent kernel can do
         * without a per-step batch contraction. INT64, matching BlockLstm's seq_len_max rather than
         * DynamicRNN's {INT32, FLOAT16, FLOAT}.
         *
         * ValueDepend is what lets tiling read the VALUE; declaring the dtype alone does not move the
         * data to the host. It is safe to switch on here in a way it is not on DynamicRNN, because
         * ValueDepend is an operator-TYPE level flag: setting it on a new type binds nobody, setting
         * it on DynamicRNN would change what 910b compiles. Tiling still guards the read and falls
         * back to T, because an absent optional input has no value to depend on. */
        /* INT64 three times, not once: the lists are positional (see the note above the input
         * lambda). seq_length's dtype does not vary with the others, but its list still has to be as
         * long as theirs or the package build indexes past its end. */
        this->Input("seq_length")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .ValueDepend(OPTIONAL);

        /* Eight outputs, same names and same order as DynamicRNN, so that the aclnnLSTM dispatch
         * point differs in one l0op call and in nothing else.
         *
         * ONLY `y` FOLLOWS x's WIDTH. The other seven are the state SingleLayerLstmGrad reads back,
         * and they are DT_FLOAT in every combination, exactly as `b` is: the recurrence computes
         * them in fp32 and narrowing them on the way out costs precision the backward cannot get
         * back. Measured with the project's L2 cross-check, the backward's worst mare over its five
         * gradients is 0.82 - 0.99 against a limit of 2.0 with fp32 state, and 13 - 105 with the
         * state narrowed to x's width, at both float16 and bfloat16.
         *
         * Three entries each, not one: the lists are positional (see the note above the input
         * lambda), so a shorter one is indexed past its end during the package build. */
        auto saved = [this](const char* n) -> OpParamDef& {
            return this->Output(n)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        };
        output("y");       // [T, B, H]   the layer's result, at x's width
        saved("output_h"); // [T, B, H]   the same quantity as y, kept fp32 for the backward
        saved("output_c"); // [T, B, H]
        saved("i");        // [T, B, H]   sigmoid(input gate)
        saved("j");        // [T, B, H]   tanh(cell input gate)
        saved("f");        // [T, B, H]   sigmoid(forget gate)
        saved("o");        // [T, B, H]   sigmoid(output gate)
        saved("tanhc");    // [T, B, H]   tanh(c_t)

        /* Direction and gate_order are OPTIONAL and REFUSED rather than ignored when they differ from the
         * default. A silently ignored non-default trains a plausible wrong model; a refusal costs the
         * caller one error message.
         *
         * There are not more of them on purpose. DynamicRNN carries twelve, all REQUIRED, most of
         * which its kernel refuses to vary; declaring an attribute whose only accepted value is its
         * default is a promise the operator does not keep, and that criticism applies to us
         * symmetrically. forget_bias, cell_clip, use_peephole and num_proj are therefore absent, not
         * present-and-refused.
         *
         * gate_order is "ifjo", and the two attributes are PAIRED rather than independent. Every
         * dynamic_rnn binary config in this repository -- ascend910b, ascend910_93 and ascend950
         * alike -- prebuilds exactly two specializations: ("ifjo", UNIDIRECTIONAL) and
         * ("ijfo", REDIRECTIONAL). There is no ("ijfo", UNIDIRECTIONAL) binary on any chip. And every
         * caller passes "ifjo": aclnnLSTM's l0op wrapper in dynamic_rnn.cpp, aclnnLstmBackward in
         * aclnn_lstm_backward.cpp, and the ONNX plugin in npu_lstm_onnx_plugin.cpp. The "ijfo" in
         * DynamicRNN's and SingleLayerLstmGrad's def files is a GEIR default that the aclnn path
         * overrides on every call and that the binary configs pair with the OTHER direction.
         *
         * When REDIRECTIONAL arrives it therefore brings "ijfo" with it, and the second gate order
         * becomes real work at that point and not before. SingleLayerLstmGrad's arch35 tiling shows
         * the mapping idiom when it does: strcmp to an int, anything else falls through to the path
         * that validates and reports. */
        this->Attr("direction").AttrType(OPTIONAL).String("UNIDIRECTIONAL");
        this->Attr("gate_order").AttrType(OPTIONAL).String("ifjo");
        // -1 preserves callers whose logical and physical extents coincide. Explicit values
        // describe zero-padded storage without changing tensor shapes or allocation sizes.
        this->Attr("logical_input_size").AttrType(OPTIONAL).Int(-1);
        this->Attr("logical_hidden_size").AttrType(OPTIONAL).Int(-1);

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opInterface.value", "single_layer_lstm")
            .ExtendCfgInfo("opFile.value", "single_layer_lstm");

        /* TWO-ARGUMENT AddConfig. The one-argument overload discards the config:
         * single_layer_lstm_grad_def.cpp builds an OpAICoreConfig, calls AddConfig("ascend910b") /
         * ("ascend910_93") / ("ascend950") with one argument each, and its three flags therefore
         * never take effect. Declaring a SoC and building for it are the same act -- a packaged
         * operator is indexed by socVersion, and a missing entry is refused before the kernel is
         * reached ("EZ1001 ... binary_info_config.json of socVersion [ascend950] does not support
         * opType"). */
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(SingleLayerLstm);

} // namespace ops
