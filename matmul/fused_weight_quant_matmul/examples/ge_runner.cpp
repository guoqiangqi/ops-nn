/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// GE-only runner: static invocation or one dynamic graph reused across concrete shapes.
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "ge/ge_api.h"
#include "graph/graph.h"
#include "graph/operator_factory.h"
#include "graph/tensor.h"
#include "../op_graph/fused_weight_quant_matmul_proto.h"

struct Input {
    std::string name, file, type, format;
    std::vector<int64_t> logical, storage;
};
struct Case {
    int tx = 0, tw = 0, dtype = -1;
    int64_t group = 0;
    std::string fused, outputType, outputFile;
    std::vector<Input> inputs;
    std::vector<int64_t> outputShape;
};
static ge::DataType Type(const std::string& name)
{
    if (name == "float16")
        return ge::DT_FLOAT16;
    if (name == "float32")
        return ge::DT_FLOAT;
    if (name == "int4")
        return ge::DT_INT4;
    if (name == "int8")
        return ge::DT_INT8;
    if (name == "uint64")
        return ge::DT_UINT64;
    throw std::runtime_error("invalid dtype");
}
static std::vector<int64_t> ReadShape(std::istream& in)
{
    size_t rank = 0;
    in >> rank;
    if (!in || rank > 64)
        throw std::runtime_error("invalid rank");
    std::vector<int64_t> shape(rank);
    for (auto& dim : shape) {
        in >> dim;
        if (!in || dim <= 0)
            throw std::runtime_error("invalid dimension");
    }
    return shape;
}
static void Check(ge::Status status, const char* where)
{
    if (status != ge::SUCCESS)
        throw std::runtime_error(std::string(where) + ": " + std::to_string(status) + "\n" +
                                 ge::GEGetErrorMsgV2().GetString());
}
static Case ReadCase(const std::string& path, const std::string& output)
{
    std::ifstream meta(path);
    Case c;
    size_t count = 0;
    c.outputFile = output;
    meta >> c.tx >> c.tw >> c.group >> c.dtype >> c.fused >> count;
    if (!meta || count < 3 || count > 7)
        throw std::runtime_error("invalid metadata: " + path);
    for (size_t i = 0; i < count; ++i) {
        Input input;
        meta >> input.name >> input.type >> input.format >> input.file;
        input.logical = ReadShape(meta);
        input.storage = ReadShape(meta);
        c.inputs.push_back(input);
    }
    meta >> c.outputType;
    c.outputShape = ReadShape(meta);
    return c;
}
static void Compatible(const Case& a, const Case& b)
{
    if (a.tx != b.tx || a.tw != b.tw || a.dtype != b.dtype || a.group != b.group || a.fused != b.fused ||
        a.outputType != b.outputType || a.inputs.size() != b.inputs.size() ||
        a.outputShape.size() != b.outputShape.size())
        throw std::runtime_error("dynamic cases must share attributes, ports, types and ranks");
    for (size_t i = 0; i < a.inputs.size(); ++i) {
        const auto& x = a.inputs[i];
        const auto& y = b.inputs[i];
        if (x.name != y.name || x.type != y.type || x.format != y.format || x.logical.size() != y.logical.size() ||
            x.storage.size() != y.storage.size())
            throw std::runtime_error("incompatible dynamic input descriptors");
    }
}
static bool UseNzProducer(const Input& input)
{
    const char* producer = std::getenv("FWQM_GE_NZ_PRODUCER");
    return input.format == "FRACTAL_NZ" && producer != nullptr && std::string(producer) == "1";
}
static ge::TensorDesc ConcreteDesc(const Input& input)
{
    // The input file uses compact 16x16 W4 NZ. Generic INT4 NZ may select C0=64
    // during GE shape transfer; preserve the explicit physical contract.
    const char* genericNz = std::getenv("FWQM_GE_GENERIC_NZ");
    const bool useGeneric = genericNz != nullptr && std::string(genericNz) == "1";
    const auto nzFormat = useGeneric ? ge::FORMAT_FRACTAL_NZ : ge::FORMAT_FRACTAL_NZ_C0_16;
    ge::TensorDesc desc(ge::Shape(input.storage), input.format == "FRACTAL_NZ" ? nzFormat : ge::FORMAT_ND,
                        Type(input.type));
    desc.SetOriginShape(ge::Shape(input.logical));
    desc.SetOriginFormat(ge::FORMAT_ND);
    desc.SetPlacement(ge::kPlacementHost);
    return desc;
}
static std::vector<int64_t> Declared(const std::vector<std::vector<int64_t>>& shapes,
                                     std::vector<std::pair<int64_t, int64_t>>& ranges)
{
    auto shape = shapes.front();
    for (size_t dim = 0; dim < shape.size(); ++dim) {
        int64_t lo = shape[dim], hi = shape[dim];
        for (const auto& s : shapes) {
            lo = std::min(lo, s[dim]);
            hi = std::max(hi, s[dim]);
        }
        ranges.emplace_back(lo, hi);
        if (lo != hi)
            shape[dim] = -1;
    }
    return shape;
}
static void Execute(const std::vector<Case>& cases, bool dynamic)
{
    const auto& first = cases.front();
    ge::Session session(std::map<ge::AscendString, ge::AscendString>{});
    ge::Graph graph(dynamic ? "fwqm_dynamic_reuse" : "fwqm_static");
    ge::op::FusedWeightQuantMatmul op("fwqm");
    op.SetAttr("transpose_x", bool(first.tx));
    op.SetAttr("transpose_weight", bool(first.tw));
    op.SetAttr("antiquant_group_size", first.group);
    op.SetAttr("dtype", int64_t(first.dtype));
    op.SetAttr("fused_op_type", first.fused == "none" ? "" : first.fused.c_str());
    std::vector<ge::Operator> inputs;
    for (size_t i = 0; i < first.inputs.size(); ++i) {
        const auto& input = first.inputs[i];
        auto desc = ConcreteDesc(input);
        if (dynamic) {
            std::vector<std::vector<int64_t>> storage, logical;
            for (const auto& c : cases) {
                storage.push_back(c.inputs[i].storage);
                logical.push_back(c.inputs[i].logical);
            }
            std::vector<std::pair<int64_t, int64_t>> storageRange, logicalRange;
            desc.SetShape(ge::Shape(Declared(storage, storageRange)));
            desc.SetOriginShape(ge::Shape(Declared(logical, logicalRange)));
            Check(desc.SetShapeRange(storageRange), "SetShapeRange");
        }
        auto dataDesc = desc;
        if (UseNzProducer(input)) {
            dataDesc.SetShape(desc.GetOriginShape());
            dataDesc.SetFormat(ge::FORMAT_ND);
            if (dynamic) {
                std::vector<std::vector<int64_t>> logical;
                for (const auto& c : cases)
                    logical.push_back(c.inputs[i].logical);
                std::vector<std::pair<int64_t, int64_t>> ranges;
                Declared(logical, ranges);
                Check(dataDesc.SetShapeRange(ranges), "producer Data range");
            }
        }
        auto data = ge::OperatorFactory::CreateOperator(("input_" + input.name).c_str(), "Data");
        data.SetAttr("index", int64_t(inputs.size()));
        Check(data.UpdateInputDesc("x", dataDesc), "Data input descriptor");
        Check(data.UpdateOutputDesc("y", dataDesc), "Data output descriptor");
        if (UseNzProducer(input)) {
            auto producer = ge::OperatorFactory::CreateOperator("weight_to_nz", "TransData");
            producer.SetAttr("src_format", "ND");
            producer.SetAttr("dst_format", "FRACTAL_NZ_C0_16");
            producer.SetInput("src", data, "y");
            Check(producer.UpdateInputDesc("src", dataDesc), "TransData input");
            Check(producer.UpdateOutputDesc("dst", desc), "TransData output");
            op.SetInput(input.name.c_str(), producer, "dst");
        } else {
            op.SetInput(input.name.c_str(), data, "y");
        }
        Check(op.UpdateInputDesc(input.name.c_str(), desc), "operator input descriptor");
        inputs.push_back(data);
    }
    auto outShape = first.outputShape;
    if (dynamic) {
        std::vector<std::vector<int64_t>> shapes;
        for (const auto& c : cases)
            shapes.push_back(c.outputShape);
        std::vector<std::pair<int64_t, int64_t>> ranges;
        outShape = Declared(shapes, ranges);
    }
    Check(op.UpdateOutputDesc("y", ge::TensorDesc(ge::Shape(outShape), ge::FORMAT_ND, Type(first.outputType))),
          "output descriptor");
    graph.SetInputs(inputs).SetOutputs(std::vector<ge::Operator>{op});
    Check(session.AddGraph(0, graph), "AddGraph");
    std::cout << "Added graph=0 dynamic=" << dynamic << " runs=" << cases.size() << std::endl;
    for (size_t run = 0; run < cases.size(); ++run) {
        const auto& c = cases[run];
        std::vector<ge::Tensor> tensors;
        for (const auto& input : c.inputs) {
            const auto feedFile = UseNzProducer(input) ? input.file + ".nd" : input.file;
            std::ifstream stream(feedFile, std::ios::binary);
            if (!stream)
                throw std::runtime_error("cannot open " + input.file);
            std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(stream)), {});
            auto feedDesc = ConcreteDesc(input);
            if (UseNzProducer(input)) {
                feedDesc.SetShape(ge::Shape(input.logical));
                feedDesc.SetFormat(ge::FORMAT_ND);
            }
            tensors.emplace_back(feedDesc, bytes.data(), bytes.size());
        }
        std::vector<ge::Tensor> output;
        Check(session.RunGraph(0, tensors, output), "RunGraph");
        if (output.size() != 1 || output[0].GetTensorDesc().GetShape().GetDims() != c.outputShape ||
            output[0].GetTensorDesc().GetDataType() != Type(c.outputType))
            throw std::runtime_error("output shape/type/count mismatch");
        std::ofstream result(c.outputFile, std::ios::binary);
        result.write(reinterpret_cast<const char*>(output[0].GetData()), output[0].GetSize());
        if (!result)
            throw std::runtime_error("output write failed");
        std::cout << "RunGraph graph=0 run=" << run << " bytes=" << output[0].GetSize() << std::endl;
    }
    Check(session.RemoveGraph(0), "RemoveGraph");
}
int main(int argc, char** argv)
{
    const bool dynamic = argc >= 2 && std::string(argv[1]) == "--dynamic";
    if ((!dynamic && argc != 4) || (dynamic && (argc < 7 || argc % 2 != 1))) {
        std::cerr << "usage: ge_runner META OUTPUT DEVICE\n"
                  << "       ge_runner --dynamic DEVICE META_A OUT_A META_B OUT_B [META OUT ...]\n";
        return 2;
    }
    bool initialized = false;
    try {
        std::vector<Case> cases;
        if (dynamic) {
            for (int i = 3; i < argc; i += 2)
                cases.push_back(ReadCase(argv[i], argv[i + 1]));
            for (const auto& c : cases)
                Compatible(cases.front(), c);
        } else
            cases.push_back(ReadCase(argv[1], argv[2]));
        const char* device = dynamic ? argv[2] : argv[3];
        std::map<ge::AscendString, ge::AscendString> opts{{"ge.exec.deviceId", device}, {"ge.graphRunMode", "1"}};
        const char* binaryOnly = std::getenv("FWQM_GE_BINARY_ONLY");
        if (binaryOnly != nullptr && std::string(binaryOnly) == "1") {
            opts.emplace("ge.jit_compile", "0");
            std::cout << "FWQM_GE_BINARY_ONLY=1: ge.jit_compile=0 (offline package binaries)" << std::endl;
        }
        Check(ge::GEInitialize(opts), "GEInitialize");
        initialized = true;
        Execute(cases, dynamic);
        Check(ge::GEFinalize(), "GEFinalize");
        initialized = false;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        if (initialized)
            ge::GEFinalize();
        return 1;
    }
}
