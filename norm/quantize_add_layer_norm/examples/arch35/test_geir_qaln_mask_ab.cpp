/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License for details on permissions and limitations.
 * You may use this file in accordance with the License. This file is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 */

/*!
 * \file test_geir_qaln_mask_ab.cpp
 * \brief A/B harness for the arch35 full_load tail-mask investigation (issue: cols%64 != 0).
 *        Deterministic integer-derived fp32 inputs; dumps every input tensor and the y output
 *        to raw little-endian binary files for off-device golden comparison.
 *
 * Usage: ./test_geir_qaln_mask_ab <rows> <cols> <zp 0|1> <epsilon> <outPrefix>
 */

#include <cassert>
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
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../../op_graph/quantize_add_layer_norm_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

namespace {
constexpr int64_t gRowsDefault = 672;
constexpr int64_t gColsDefault = 224;

int32_t WriteBin(const string &path, uint64_t bytes, const uint8_t *data)
{
    FILE *fp = fopen(path.c_str(), "wb");
    if (fp == nullptr) {
        printf("open %s for write failed\n", path.c_str());
        return FAILED;
    }
    fwrite(data, sizeof(uint8_t), bytes, fp);
    fclose(fp);
    printf("[AB] dumped %s (%llu bytes)\n", path.c_str(), static_cast<unsigned long long>(bytes));
    return SUCCESS;
}

// All values are integer * power-of-two: exactly representable in fp32 and trivially
// reproducible by the off-device numpy oracle.
float GenX1(int64_t idx)
{
    return static_cast<float>(((idx * 37) % 199) - 99) * 0.03125f;
}
float GenX2(int64_t idx)
{
    return static_cast<float>(((idx * 53) % 173) - 86) * 0.015625f;
}
float GenGamma(int64_t c)
{
    return 0.5f + static_cast<float>(c % 7) * 0.125f;
}
float GenBeta(int64_t c)
{
    return static_cast<float>(((c * 13) % 41) - 20) * 0.125f;
}
float GenBias(int64_t c)
{
    return static_cast<float>(((c * 29) % 61) - 30) * 0.0625f;
}
// negative per-channel div scales, mirroring bb_l2_941: in [-2.125, -0.125]
float GenScale(int64_t c)
{
    return -(0.125f * static_cast<float>(1 + (c % 16)));
}

int32_t GenFp32Tensor(int64_t elemNum, float (*gen)(int64_t), TensorDesc &desc, Tensor &tensor, const string &dumpPath)
{
    desc.SetRealDimCnt(1);
    uint64_t dataLen = static_cast<uint64_t>(elemNum) * sizeof(float);
    float *pData = new (std::nothrow) float[elemNum];
    if (pData == nullptr) {
        return FAILED;
    }
    for (int64_t i = 0; i < elemNum; i++) {
        pData[i] = gen(i);
    }
    tensor = Tensor(desc, reinterpret_cast<uint8_t *>(pData), dataLen);
    if (!dumpPath.empty()) {
        WriteBin(dumpPath, dataLen, reinterpret_cast<uint8_t *>(pData));
    }
    delete[] pData;
    return SUCCESS;
}

} // namespace

static Status AddProbeInput(Graph &graph, std::vector<ge::Tensor> &inputTensors, std::vector<Operator> &inputs,
                            op::QuantizeAddLayerNorm &add1, const string &name, const vector<int64_t> &shape,
                            float (*gen)(int64_t), const string &dumpPath)
{
    auto data = op::Data("placeholder_" + name).set_attr_index(0);
    TensorDesc desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    Tensor tensor;
    int64_t elem = 1;
    for (auto d : shape) {
        elem *= d;
    }
    TensorDesc genDesc = desc;
    if (GenFp32Tensor(elem, gen, genDesc, tensor, dumpPath) != SUCCESS) {
        printf("gen tensor %s failed\n", name.c_str());
        return FAILED;
    }
    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    inputTensors.push_back(tensor);
    graph.AddOp(data);
    if (name == "x1") {
        add1.set_input_x1(data);
    } else if (name == "x2") {
        add1.set_input_x2(data);
    } else if (name == "gamma") {
        add1.set_input_gamma(data);
    } else if (name == "beta") {
        add1.set_input_beta(data);
    } else if (name == "bias") {
        add1.set_input_bias(data);
    } else if (name == "scales") {
        add1.set_input_scales(data);
    } else if (name == "zero_points") {
        add1.set_input_zero_points(data);
    }
    inputs.push_back(data);
    return SUCCESS;
}

int CreateOppInGraph(int64_t rows, int64_t cols, float epsilon, const string &outPrefix,
                     std::vector<ge::Tensor> &inputTensors, std::vector<Operator> &inputs,
                     std::vector<Operator> &outputs, Graph &graph)
{
    auto add1 = op::QuantizeAddLayerNorm("add1");
    vector<int64_t> xShape = {rows, cols};
    vector<int64_t> colShape = {cols};

    if (AddProbeInput(graph, inputTensors, inputs, add1, "x1", xShape, GenX1, outPrefix + "_x1.bin") != SUCCESS ||
        AddProbeInput(graph, inputTensors, inputs, add1, "x2", xShape, GenX2, outPrefix + "_x2.bin") != SUCCESS ||
        AddProbeInput(graph, inputTensors, inputs, add1, "gamma", colShape, GenGamma, outPrefix + "_gamma.bin") !=
            SUCCESS ||
        AddProbeInput(graph, inputTensors, inputs, add1, "beta", colShape, GenBeta, outPrefix + "_beta.bin") !=
            SUCCESS ||
        AddProbeInput(graph, inputTensors, inputs, add1, "bias", colShape, GenBias, outPrefix + "_bias.bin") !=
            SUCCESS ||
        AddProbeInput(graph, inputTensors, inputs, add1, "scales", colShape, GenScale, outPrefix + "_scales.bin") !=
            SUCCESS) {
        return FAILED;
    }

    add1.set_attr_dtype(static_cast<int64_t>(DT_INT8));
    add1.set_attr_epsilon(epsilon);

    TensorDesc yDesc = TensorDesc(ge::Shape(xShape), FORMAT_ND, DT_INT8);
    add1.update_output_desc_y(yDesc);
    TensorDesc xDesc = TensorDesc(ge::Shape(xShape), FORMAT_ND, DT_FLOAT);
    add1.update_output_desc_x(xDesc);

    outputs.push_back(add1);
    return SUCCESS;
}

int main(int argc, char *argv[])
{
    // argv first, env fallback (build.sh --run_example launches the binary without args,
    // so the A/B runbook steers shape via QALN_ROWS / QALN_COLS / QALN_PREFIX).
    int64_t rows = gRowsDefault;
    int64_t cols = gColsDefault;
    int useZp = 0;
    float epsilon = 1e-5f;
    string outPrefix = "./qaln_ab";
    const char *envRows = getenv("QALN_ROWS");
    const char *envCols = getenv("QALN_COLS");
    const char *envPrefix = getenv("QALN_PREFIX");
    if (envRows != nullptr) {
        rows = strtoll(envRows, nullptr, 10);
    }
    if (envCols != nullptr) {
        cols = strtoll(envCols, nullptr, 10);
    }
    if (envPrefix != nullptr) {
        outPrefix = envPrefix;
    }
    if (argc > 1) {
        rows = strtoll(argv[1], nullptr, 10);
    }
    if (argc > 2) {
        cols = strtoll(argv[2], nullptr, 10);
    }
    if (argc > 3) {
        useZp = atoi(argv[3]);
    }
    if (argc > 4) {
        epsilon = strtof(argv[4], nullptr);
    }
    if (argc > 5) {
        outPrefix = argv[5];
    }
    printf("[AB] rows=%lld cols=%lld zp=%d eps=%e prefix=%s\n", static_cast<long long>(rows),
           static_cast<long long>(cols), useZp, epsilon, outPrefix.c_str());

    const char *graphName = "qaln_mask_ab";
    Graph graph(graphName);
    std::vector<ge::Tensor> inputTensors;
    std::vector<Operator> inputs;
    std::vector<Operator> outputs;

    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != SUCCESS) {
        printf("[AB] GEInitialize failed\n");
        return FAILED;
    }

    Status ret = FAILED;
    if (useZp != 0) {
        // zero_points arm intentionally not wired: the A/B mirrors bb_l2_941 (no zero_points)
        printf("[AB] zp=1 arm not supported by this harness, use zp=0\n");
        GEFinalize();
        return FAILED;
    }
    ret = CreateOppInGraph(rows, cols, epsilon, outPrefix, inputTensors, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("[AB] CreateOppInGraph failed\n");
        GEFinalize();
        return FAILED;
    }

    graph.SetInputs(inputs).SetOutputs(outputs);
    ge::Session *session = new Session(std::map<AscendString, AscendString> {});
    if (session == nullptr) {
        printf("[AB] create session failed\n");
        GEFinalize();
        return FAILED;
    }
    if (session->AddGraph(0, graph, std::map<AscendString, AscendString> {}) != SUCCESS) {
        printf("[AB] AddGraph failed\n");
        delete session;
        GEFinalize();
        return FAILED;
    }
    std::vector<ge::Tensor> output;
    if (session->RunGraph(0, inputTensors, output) != SUCCESS) {
        printf("[AB] RunGraph failed\n");
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("[AB] RunGraph success, output tensor num=%zu\n", output.size());

    for (size_t i = 0; i < output.size(); i++) {
        int64_t sz = output[i].GetTensorDesc().GetShape().GetShapeSize();
        auto dt = output[i].GetTensorDesc().GetDataType();
        printf("[AB] output[%zu] dtype=%d elems=%lld\n", i, static_cast<int>(dt), static_cast<long long>(sz));
    }
    // y is the int8 output: find it and dump
    for (size_t i = 0; i < output.size(); i++) {
        if (output[i].GetTensorDesc().GetDataType() == DT_INT8) {
            int64_t sz = output[i].GetTensorDesc().GetShape().GetShapeSize();
            const uint8_t *data = output[i].GetData();
            if (data != nullptr && WriteBin(outPrefix + "_y.bin", static_cast<uint64_t>(sz), data) == SUCCESS) {
                printf("[AB] OK\n");
            }
            break;
        }
    }

    delete session;
    GEFinalize();
    return SUCCESS;
}
