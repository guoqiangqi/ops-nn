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
 * \file lamb_next_mv_geir_probe.cpp
 * \brief 独立 GEIR 构图探针: 直接建 LambNextMV 图, 显式设置并读取 4 个输出。
 *        用于核实 GE 图通路返回的输出数量/形状/元素数/数值, 与 TTK 封装无关。
 * 用法: ./probe <input_prefix>   读取 <prefix>_0.bin .. <prefix>_12.bin (float32, ND)
 * 本示例固定 (2,3,4) 最小广播用例; 输入形状见 kInShapes。
 */

#include "graph.h"
#include "graph/operator.h"
#include "graph/operator_reg.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api.h"
#include "array_ops.h"
#include "lamb_next_mv_proto.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace ge;

static const std::vector<std::vector<int64_t>> kInShapes = {
    {2, 3, 4}, {}, {}, {2, 3, 1}, {2, 1, 1}, {1, 1}, {3, 4}, {1, 3, 4}, {3, 4}, {1}, {1}, {2, 3, 1}, {2, 3, 1}};
static const std::vector<int64_t> kOutShape = {2, 3, 4};

static int64_t Numel(const std::vector<int64_t>& s)
{
    int64_t n = 1;
    for (auto d : s) {
        n *= d;
    }
    return n;
}

static bool ReadBin(const std::string& p, size_t bytes, std::vector<float>& out)
{
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        fprintf(stderr, "[probe] cannot open %s\n", p.c_str());
        return false;
    }
    out.resize(bytes / sizeof(float));
    f.read(reinterpret_cast<char*>(out.data()), bytes);
    return true;
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        fprintf(stderr, "[probe] usage: %s <input_prefix> [device_id]\n", argv[0]);
        return 1;
    }
    std::string prefix = argv[1];
    int dev = (argc > 2) ? atoi(argv[2]) : 0;

    std::map<AscendString, AscendString> global_options;
    global_options["ge.exec.deviceId"] = std::to_string(dev).c_str();
    global_options["ge.graphRunMode"] = "1";
    if (GEInitialize(global_options) != SUCCESS) {
        fprintf(stderr, "[probe] GEInitialize failed\n");
        return 1;
    }

    Graph graph("lamb_probe");
    std::vector<Tensor> input_tensors, output_tensors;
    std::vector<Operator> data_ops;

    auto op_inst = op::LambNextMV("op1");
    for (size_t i = 0; i < kInShapes.size(); i++) {
        std::vector<float> data;
        if (!ReadBin(prefix + "_" + std::to_string(i) + ".bin", Numel(kInShapes[i]) * sizeof(float), data)) {
            GEFinalize();
            return 1;
        }
        Tensor t;
        t.SetTensorDesc(TensorDesc(Shape(kInShapes[i]), FORMAT_ND, DT_FLOAT));
        t.SetData(reinterpret_cast<uint8_t*>(data.data()), data.size() * sizeof(float));
        t.SetPlacement(kPlacementHost);
        input_tensors.push_back(t);

        TensorDesc desc(Shape(kInShapes[i]), FORMAT_ND, DT_FLOAT);
        desc.SetOriginFormat(FORMAT_ND);
        desc.SetOriginShape(Shape(kInShapes[i]));
        auto d = op::Data("ph" + std::to_string(i)).set_attr_index(0);
        d.update_output_desc_y(desc);
        graph.AddOp(d);
        data_ops.push_back(d);
    }
    // connect inputs via generated setters (order follows proto)
    op_inst.set_input_input_mul3(data_ops[0]);
    op_inst.set_input_input_mul2(data_ops[1]);
    op_inst.set_input_input_realdiv1(data_ops[2]);
    op_inst.set_input_input_mul1(data_ops[3]);
    op_inst.set_input_input_mul0(data_ops[4]);
    op_inst.set_input_input_realdiv0(data_ops[5]);
    op_inst.set_input_input_mul4(data_ops[6]);
    op_inst.set_input_mul0_x(data_ops[7]);
    op_inst.set_input_mul1_sub(data_ops[8]);
    op_inst.set_input_mul2_x(data_ops[9]);
    op_inst.set_input_mul3_sub1(data_ops[10]);
    op_inst.set_input_mul4_x(data_ops[11]);
    op_inst.set_input_add2_y(data_ops[12]);
    // explicit output descs: broadcast (2,3,4)
    TensorDesc od(Shape(kOutShape), FORMAT_ND, DT_UNDEFINED);
    od.SetOriginFormat(FORMAT_ND);
    od.SetOriginShape(Shape(kOutShape));
    op_inst.update_output_desc_y1(od);
    op_inst.update_output_desc_y2(od);
    op_inst.update_output_desc_y3(od);
    op_inst.update_output_desc_y4(od);

    // explicit per-output taps: graph output i = Identity(op1:output i)
    auto tap0 = op::Identity("tap0");
    auto tap1 = op::Identity("tap1");
    auto tap2 = op::Identity("tap2");
    auto tap3 = op::Identity("tap3");
    tap0.SetInput(static_cast<uint32_t>(0), op_inst, static_cast<uint32_t>(0));
    tap1.SetInput(static_cast<uint32_t>(0), op_inst, static_cast<uint32_t>(1));
    tap2.SetInput(static_cast<uint32_t>(0), op_inst, static_cast<uint32_t>(2));
    tap3.SetInput(static_cast<uint32_t>(0), op_inst, static_cast<uint32_t>(3));
    graph.AddOp(tap0);
    graph.AddOp(tap1);
    graph.AddOp(tap2);
    graph.AddOp(tap3);
    graph.SetInputs(data_ops).SetOutputs({tap0, tap1, tap2, tap3});

    std::map<AscendString, AscendString> build_options;
    build_options["ge.exec.deviceId"] = std::to_string(dev).c_str();
    std::map<AscendString, AscendString> graph_options;
    Session session(build_options);
    uint32_t graph_id = 0;
    if (session.AddGraph(graph_id, graph, graph_options) != SUCCESS) {
        fprintf(stderr, "[probe] AddGraph failed: %s\n", GEGetErrorMsgV2().GetString());
        GEFinalize();
        return 1;
    }
    if (session.RunGraph(graph_id, input_tensors, output_tensors) != SUCCESS) {
        fprintf(stderr, "[probe] RunGraph failed: %s\n", GEGetErrorMsgV2().GetString());
        GEFinalize();
        return 1;
    }

    printf("[probe] RunGraph returned num_outputs=%zu\n", output_tensors.size());
    for (size_t oi = 0; oi < output_tensors.size(); oi++) {
        Tensor& t = output_tensors[oi];
        auto dims = t.GetTensorDesc().GetShape().GetDims();
        size_t nbytes = t.GetSize();
        const float* p = reinterpret_cast<const float*>(t.GetData());
        printf("  out[%zu] rank=%zu shape=[", oi, dims.size());
        for (auto d : dims) {
            printf("%ld,", d);
        }
        printf("] elems=%zu first=", nbytes / sizeof(float));
        for (size_t k = 0; k < 4 && k * sizeof(float) < nbytes; k++) {
            printf("%.6g ", p[k]);
        }
        printf("\n");
    }
    session.RemoveGraph(graph_id);
    GEFinalize();
    return 0;
}
