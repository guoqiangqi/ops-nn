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
 * \file lstm_def.cpp
 * \brief Lstm prototype: single-layer, single-direction LSTM forward for ascend950.
 *
 * TENSOR CONTRACT, AND WHY IT IS THIS ONE
 * ---------------------------------------
 * The inputs are the LSTM subset of the DynamicRNN contract already in this repository, and the
 * eight outputs are exactly the archive that LstmGrad consumes -- so a forward node and a backward
 * node connect with no reshaping layer between them. Two details are load bearing:
 *
 *   w [I+H, 4H]  is the FUSED weight, input rows first. Rows [I, I+H) are the hidden weight ALREADY
 *                TRANSPOSED, which is precisely the operand the recurrence's cube wants, so the
 *                kernel reaches it with a pointer offset and copies nothing. A caller holding a
 *                PyTorch-style weight_hh [4H, H] transposes once per layer per forward; aclnnLstmV2
 *                does that for its callers.
 *   y            is the same quantity as output_h. Both are declared because both are outputs of
 *                the DynamicRNN-shaped contract; the kernel writes them from one buffer.
 *
 * MULTI-LAYER, BIDIRECTIONAL AND PACKED SEQUENCES ARE NOT PART OF THIS PROTOTYPE. They are composed
 * at the aclnn level, one node per (layer, direction), which is how aclnnLSTM already drives
 * DynamicRNN. Putting them in the prototype would put a layer loop inside a kernel whose whole
 * design rests on there being no cross-cluster dependency.
 *
 * fp32 ONLY on this SoC. The gate arithmetic runs in fp32 throughout and the L1 -> L0B fractal
 * parameters differ between 2-byte and 4-byte operands (see ch::SplitB), so a half path is a
 * separate implementation rather than a dtype switch. Tiling refuses any other dtype instead of
 * promoting it.
 */

#include "register/op_def_registry.h"

namespace ops {

class Lstm : public OpDef {
public:
    explicit Lstm(const char* name) : OpDef(name)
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

        input("x");      // [T, B, I]
        input("w");      // [I+H, 4H]  fused, input rows first, hidden rows already transposed
        input("b");      // [4H]
        input("init_h"); // [B, H]
        input("init_c"); // [B, H]

        /* seq_length is a SCALAR maximum sequence length, not the per-sample length vector of the
         * packed-sequence contract. ValueDepend is what would let tiling read its VALUE; declaring
         * the dtype alone does not move the data to the host, so LstmTilingFunc guards the read and
         * falls back to T. See ResolveSeqLenMax. */
        this->Input("seq_length")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .ValueDepend(OPTIONAL);

        output("y");        // [T, B, H]   == output_h
        output("output_h"); // [T, B, H]
        output("output_c"); // [T, B, H]
        /* The archive, as FOUR SEPARATE gate tensors rather than one packed [T, B, 4H] buffer. That
         * makes the gate-order trap unrepresentable at the interface: a wrong permutation inside a
         * packed buffer leaves the result smooth and plausible, and nothing downstream reports it.
         * All four are always written -- an output the kernel skips returns whatever was in the
         * caller's memory, which is not the same thing as returning zero. */
        output("i");     // [T, B, H]   sigmoid(input gate)
        output("j");     // [T, B, H]   tanh(cell input gate)
        output("f");     // [T, B, H]   sigmoid(forget gate)
        output("o");     // [T, B, H]   sigmoid(output gate)
        output("tanhc"); // [T, B, H]   tanh(c_t)

        /* Both attributes are REFUSED rather than ignored when they differ from the value below --
         * see CheckAttrs in lstm_tiling.cpp. A silently ignored non-default trains a plausible wrong
         * model; a refusal costs the caller one error message. */
        this->Attr("direction").AttrType(OPTIONAL).String("UNIDIRECTIONAL");
        this->Attr("gate_order").AttrType(OPTIONAL).String("ifjo");

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opInterface.value", "lstm")
            .ExtendCfgInfo("opFile.value", "lstm");

        /* TWO-ARGUMENT AddConfig. Several operators in this repository build an OpAICoreConfig and
         * then call the ONE-argument overload, so those flags never take effect. Declaring a SoC and
         * building for it are the same act: a packaged operator is indexed by socVersion, and a
         * missing entry is refused before the kernel is reached -- "EZ1001 ...
         * binary_info_config.json of socVersion [ascend950] does not support opType". */
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(Lstm);

} // namespace ops
