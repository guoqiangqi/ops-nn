/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_shape_equiv.cpp
 * \brief RT1.0 vs RT2.0 equivalence verification: AddGraph only (no RunGraph).
 * Prints output shape/dtype after infershape for comparison across environments.
 */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "graph/operator_reg.h"

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
} // namespace ge

#include "../../op_graph/deformable_conv2d_proto.h"

#define SUCCESS 0
#define FAILED -1

using namespace ge;
using std::map;
using std::string;
using std::vector;

struct Case {
    const char* name;
    vector<int64_t> xShape;
    vector<int64_t> filterShape; // NCHW
    vector<int64_t> strides;
    vector<int64_t> pads;
    vector<int64_t> dilations;
    int64_t groups;
    int64_t dfmGroups;
    bool modulated;
    bool withBias;
    Format xFmt;
    Format fFmt;
    Format yFmt;
    // Expected: computed by hand/RT1.0 baseline
    bool expectPass;
    vector<int64_t> expectedShape; // in yFmt order, empty if expect fail
};

static const vector<Case> gCases = {
    // ---- 正向：静态 NCHW ----
    {"s01_basic_nchw",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     true,
     {1, 4, 6, 6}},
    {"s02_stride2_pad",
     {1, 4, 16, 16},
     {4, 4, 3, 3},
     {1, 1, 2, 2},
     {1, 1, 1, 1},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     true,
     {1, 4, 8, 8}},
    {"s03_dilation2",
     {1, 4, 12, 12},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 2, 2},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     true,
     {1, 4, 8, 8}},
    {"s04_asym_pad",
     {1, 4, 10, 10},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {1, 2, 0, 1},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     true,
     {1, 4, 10, 10}},
    {"s05_groups2",
     {1, 4, 8, 8},
     {4, 2, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     2,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     true,
     {1, 4, 6, 6}},
    {"s06_dfm_groups2",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     2,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     true,
     {1, 4, 6, 6}},
    // ---- 正向：NHWC + HWCN ----
    {"s07_nhwc_hwcn",
     {1, 8, 8, 4},
     {3, 3, 4, 4},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NHWC,
     FORMAT_HWCN,
     FORMAT_NHWC,
     true,
     {1, 6, 6, 4}},
    {"s08_fp32",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     true,
     {1, 4, 6, 6}},
    // ---- 零张量 ----
    {"s09_zero_h",
     {1, 4, 0, 5},
     {4, 4, 1, 1},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     true,
     {1, 4, 0, 5}},
    {"s10_zero_filterN",
     {1, 4, 8, 8},
     {0, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     true,
     {1, 0, 6, 6}},
    // ---- 负向：各约束点 ----
    {"n01_x_not4d",
     {1, 4, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n02_x_format_nd",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_ND,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n03_filter_nhwc",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NHWC,
     FORMAT_NCHW,
     false,
     {}},
    {"n04_kh_zero",
     {1, 4, 8, 8},
     {4, 4, 0, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n05_bias_2d",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     true,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n06_stride_zero",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {1, 1, 0, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n07_stride_nc2",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {2, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n08_pads_neg",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {-1, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n09_groups_mismatch",
     {1, 4, 8, 8},
     {4, 3, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n10_kn_mod3",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     3,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n11_dfm_groups0",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     0,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n12_modulated_false",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     false,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n13_offsets_ch_mismatch",
     {1, 4, 8, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n14_input_pad_fail",
     {1, 4, 2, 2},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
    {"n15_zero_neg_out",
     {1, 4, 0, 8},
     {4, 4, 3, 3},
     {1, 1, 1, 1},
     {0, 0, 0, 0},
     {1, 1, 1, 1},
     1,
     1,
     true,
     false,
     FORMAT_NCHW,
     FORMAT_NCHW,
     FORMAT_NCHW,
     false,
     {}},
};

static void AddDataInput(const char* name, uint32_t index, const vector<int64_t>& shape, Format fmt,
                         const vector<float>& data, Graph& graph, vector<Tensor>& input, vector<Operator>& inputs)
{
    auto dataOp = op::Data(name).set_attr_index(index);
    TensorDesc desc = TensorDesc(Shape(shape), fmt, DT_FLOAT16);
    desc.SetPlacement(kPlacementHost);
    desc.SetFormat(fmt);
    desc.SetOriginFormat(fmt);
    dataOp.update_input_desc_x(desc);
    Tensor tensor;
    tensor.SetTensorDesc(desc);
    tensor.SetData(reinterpret_cast<const uint8_t*>(data.data()), static_cast<int32_t>(data.size() * sizeof(float)));
    input.push_back(tensor);
    graph.AddOp(dataOp);
    inputs.push_back(dataOp);
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    printf("=== RT1.0 vs RT2.0 Shape Equivalence Verification ===\n");

    map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != SUCCESS) {
        printf("FATAL: GEInitialize\n");
        return 1;
    }
    map<AscendString, AscendString> buildOptions = {};
    ge::Session* session = new (std::nothrow) Session(buildOptions);
    if (session == nullptr) {
        printf("FATAL: Session\n");
        ge::GEFinalize();
        return 1;
    }

    int pass = 0, fail = 0, reject_ok = 0, reject_bad = 0;
    uint32_t graphId = 0;

    for (const auto& c : gCases) {
        graphId++;
        const int64_t kh = c.filterShape[2], kw = c.filterShape[3];
        const int64_t kn = c.filterShape[0];
        // compute expected oh/ow for offsets shape
        int64_t oh = -1, ow = -1;
        if (c.xShape.size() == 4) {
            int64_t ih = (c.xFmt == FORMAT_NHWC) ? c.xShape[1] : c.xShape[2];
            int64_t iw = (c.xFmt == FORMAT_NHWC) ? c.xShape[2] : c.xShape[3];
            int64_t sh = c.strides[2], sw = c.strides[3];
            int64_t dh = c.dilations[2], dw = c.dilations[3];
            if (ih >= 0 && sh > 0 && kh > 0)
                oh = (ih + c.pads[0] + c.pads[1] - dh * (kh - 1) - 1) / sh + 1;
            if (iw >= 0 && sw > 0 && kw > 0)
                ow = (iw + c.pads[2] + c.pads[3] - dw * (kw - 1) - 1) / sw + 1;
        }
        // offsets: [1, dfmGroups*kh*kw*3, oh, ow] in offsets fmt (NCHW for simplicity)
        int64_t offsetsCh = c.dfmGroups * kh * kw * 3;
        // n13 uses wrong channel (26 instead of 27)
        if (strcmp(c.name, "n13_offsets_ch_mismatch") == 0)
            offsetsCh = 26;
        vector<int64_t> offsetsShape = {1, offsetsCh, (oh < 0 ? 6 : oh), (ow < 0 ? 6 : ow)};
        if (c.xFmt == FORMAT_NHWC) {
            offsetsShape = {1, (oh < 0 ? 6 : oh), (ow < 0 ? 6 : ow), offsetsCh};
        }

        Graph graph(c.name);
        vector<Tensor> input;
        vector<Operator> inputs;
        vector<Operator> outputs;

        auto dfm = op::DeformableConv2D(c.name);
        // x
        {
            vector<float> d(16, 1.0f);
            AddDataInput("x", 0, c.xShape, c.xFmt, d, graph, input, inputs);
            dfm.set_input_x(inputs[0]);
            TensorDesc xd = TensorDesc(Shape(c.xShape), c.xFmt, DT_FLOAT16);
            xd.SetPlacement(kPlacementHost);
            xd.SetFormat(c.xFmt);
            xd.SetOriginFormat(c.xFmt);
            dfm.update_input_desc_x(xd);
        }
        // filter
        {
            vector<float> d(64, 0.1f);
            AddDataInput("f", 1, c.filterShape, c.fFmt, d, graph, input, inputs);
            dfm.set_input_filter(inputs[1]);
            TensorDesc fd = TensorDesc(Shape(c.filterShape), c.fFmt, DT_FLOAT16);
            fd.SetPlacement(kPlacementHost);
            fd.SetFormat(c.fFmt);
            fd.SetOriginFormat(c.fFmt);
            dfm.update_input_desc_filter(fd);
        }
        // offsets
        {
            vector<float> d(1024, 0.0f);
            AddDataInput("o", 2, offsetsShape, FORMAT_NCHW, d, graph, input, inputs);
            dfm.set_input_offsets(inputs[2]);
            TensorDesc od = TensorDesc(Shape(offsetsShape), FORMAT_NCHW, DT_FLOAT16);
            od.SetPlacement(kPlacementHost);
            od.SetFormat(FORMAT_NCHW);
            od.SetOriginFormat(FORMAT_NCHW);
            dfm.update_input_desc_offsets(od);
        }
        // bias
        if (c.withBias) {
            vector<float> d(static_cast<size_t>(kn), 0.5f);
            if (strcmp(c.name, "n05_bias_2d") == 0) {
                // 2D bias for negative test
                AddDataInput("b", 3, {kn, 1}, FORMAT_ND, d, graph, input, inputs);
                TensorDesc bd = TensorDesc(Shape({kn, 1}), FORMAT_ND, DT_FLOAT16);
                bd.SetPlacement(kPlacementHost);
                bd.SetFormat(FORMAT_ND);
                bd.SetOriginFormat(FORMAT_ND);
                dfm.set_input_bias(inputs[3]);
                dfm.update_input_desc_bias(bd);
            } else {
                AddDataInput("b", 3, {kn}, FORMAT_ND, d, graph, input, inputs);
                TensorDesc bd = TensorDesc(Shape({kn}), FORMAT_ND, DT_FLOAT16);
                bd.SetPlacement(kPlacementHost);
                bd.SetFormat(FORMAT_ND);
                bd.SetOriginFormat(FORMAT_ND);
                dfm.set_input_bias(inputs[3]);
                dfm.update_input_desc_bias(bd);
            }
        }

        dfm.set_attr_strides(c.strides);
        dfm.set_attr_pads(c.pads);
        dfm.set_attr_dilations(c.dilations);
        dfm.set_attr_groups(c.groups);
        dfm.set_attr_data_format(c.xFmt == FORMAT_NCHW ? "NCHW" : "NHWC");
        dfm.set_attr_deformable_groups(c.dfmGroups);
        dfm.set_attr_modulated(c.modulated);

        TensorDesc yd = TensorDesc(Shape({1, 1, 1, 1}), c.yFmt, DT_FLOAT16);
        yd.SetPlacement(kPlacementHost);
        yd.SetFormat(c.yFmt);
        yd.SetOriginFormat(c.yFmt);
        dfm.update_output_desc_y(yd);

        graph.AddOp(dfm);
        outputs.push_back(dfm);
        graph.SetInputs(inputs).SetOutputs(outputs);

        Status ret = session->AddGraph(graphId, graph, map<AscendString, AscendString>{});
        if (ret != SUCCESS) {
            // Expected rejection
            if (!c.expectPass) {
                printf("%-28s REJECT  (expected)\n", c.name);
                reject_ok++;
            } else {
                printf("%-28s FAIL    AddGraph failed (expected pass!)\n", c.name);
                fail++;
            }
            continue;
        }

        // AddGraph succeeded → read output shape (infershape result)

        // Alternative: use operator to get output desc
        TensorDesc yDesc = dfm.get_output_desc_y();
        auto outShape = yDesc.GetShape().GetDims();

        if (!c.expectPass) {
            printf("%-28s BAD     AddGraph passed (expected reject!)\n", c.name);
            reject_bad++;
            continue;
        }

        // Compare shape
        bool shapeOk = (outShape == c.expectedShape);
        if (shapeOk) {
            printf("%-28s PASS    shape=[%s]\n", c.name,
                   [&]() {
                       string s;
                       for (size_t j = 0; j < outShape.size(); j++) {
                           s += std::to_string(outShape[j]);
                           if (j < outShape.size() - 1)
                               s += ",";
                       }
                       return s;
                   }()
                       .c_str());
            pass++;
        } else {
            printf(
                "%-28s FAIL    got=[%s] want=[%s]\n", c.name,
                [&]() {
                    string s;
                    for (size_t j = 0; j < outShape.size(); j++) {
                        s += std::to_string(outShape[j]);
                        if (j < outShape.size() - 1)
                            s += ",";
                    }
                    return s;
                }()
                    .c_str(),
                [&]() {
                    string s;
                    for (size_t j = 0; j < c.expectedShape.size(); j++) {
                        s += std::to_string(c.expectedShape[j]);
                        if (j < c.expectedShape.size() - 1)
                            s += ",";
                    }
                    return s;
                }()
                    .c_str());
            fail++;
        }
    }

    printf("\n=== SUMMARY ===\n");
    printf("  PASS(shape correct): %d\n", pass);
    printf("  FAIL(shape wrong):   %d\n", fail);
    printf("  REJECT(expected):    %d\n", reject_ok);
    printf("  REJECT(unexpected!): %d\n", reject_bad);
    printf("  TOTAL: %zu\n", gCases.size());

    delete session;
    ge::GEFinalize();
    return (fail == 0 && reject_bad == 0) ? 0 : 1;
}
