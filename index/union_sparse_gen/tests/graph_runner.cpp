/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// GE integration-test bridge. BuildGraph runs before any input data is supplied.
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "ge/ge_api.h"
#include "graph/operator_factory.h"
#include "../op_graph/union_sparse_gen_proto.h"

namespace {
std::unique_ptr<ge::Session> session;
std::map<uint32_t, std::vector<ge::TensorDesc>> descriptors;
const char* inputs[] = {"sparse_block_idx", "sparse_block_count", "cu_sqlen_q", "cu_sqlen_kv", "seq_used_q", "seq_used_kv"};
const char* outputs[] = {"union_sparse_idx", "union_sparse_count", "exact_mask"};
int Check(ge::Status status, const char* operation)
{
    if (status != ge::SUCCESS) {
        std::cerr << operation << " failed: " << status << " " << ge::GEGetErrorMsgV2().GetString() << std::endl;
        return 1;
    }
    return 0;
}
}
extern "C" int UsgGraphInit()
{
    const std::map<ge::AscendString, ge::AscendString> options{{"ge.exec.deviceId", "0"},
        {"ge.graphRunMode", "1"}, {"ge.exec.disableReuseMemory", "1"}};
    if (Check(ge::GEInitialize(options), "GEInitialize")) {
        return 1;
    }
    session.reset(new ge::Session(options));
    return 0;
}

extern "C" int UsgGraphCompile(uint32_t id, const int64_t* p)
{
    // H,T,K,B,presence,Y,mask,sorted,residual,maxQ,maxKV,groups,capacity.
    const int64_t h=p[0], t=p[1], k=p[2], b=p[3];
    ge::Graph graph(("usg_graph_" + std::to_string(id)).c_str());
    ge::op::UnionSparseGen op("union");
    op.SetAttr("block_shape", std::vector<int64_t>{1,p[5]});
    op.SetAttr("union_size", int64_t(8));
    const char* attrs[] = {"mask_type","is_input_idx_sorted","residual_block_mode","max_q_seqlen",
                           "max_kv_seqlen","totalq_union_num","max_logical_blocks"};
    for (int i=0; i<7; ++i) {
        if (i==1) { op.SetAttr(attrs[i], bool(p[i+6])); }
        else { op.SetAttr(attrs[i], p[i+6]); }
    }
    op.SetAttr("layout_sparse_pattern", int64_t(4));
    std::vector<ge::Operator> data;
    auto& descs = descriptors[id];
    for (int i=0; i<6; ++i) {
        if (i>=2 && !(p[4] & (1LL << (i-2)))) { continue; }
        const auto dims = i==0 ? std::vector<int64_t>{h,t,k} :
                          i==1 ? std::vector<int64_t>{h,t} : std::vector<int64_t>{i<4 ? b+1 : b};
        ge::TensorDesc desc(ge::Shape(dims), ge::FORMAT_ND, i==2 || i==3 ? ge::DT_INT64 : ge::DT_INT32);
        desc.SetPlacement(ge::kPlacementDevice);
        auto input = ge::OperatorFactory::CreateOperator(inputs[i], "Data");
        input.SetAttr("index", int64_t(data.size()));
        if (Check(input.UpdateInputDesc("x", desc), "Data input") ||
            Check(input.UpdateOutputDesc("y", desc), "Data output")) { return 1; }
        op.SetInput(inputs[i], input, "y");
        if (Check(op.UpdateInputDesc(inputs[i], desc), "operator input")) { return 1; }
        data.push_back(input);
        descs.push_back(desc);
    }
    for (int i=0; i<3; ++i) {
        const auto dims = i==1 ? std::vector<int64_t>{-1,-1} : std::vector<int64_t>{-1,-1,-1};
        if (Check(op.UpdateOutputDesc(outputs[i], ge::TensorDesc(ge::Shape(dims),ge::FORMAT_ND,ge::DT_INT32)),
                  "unknown output")) { return 1; }
    }
    graph.SetInputs(data).SetOutputs(std::vector<ge::Operator>{op});
    if (Check(session->AddGraph(id, graph), "AddGraph") || Check(session->BuildGraph(id, [&descs]() {
            std::vector<ge::Tensor> metadata;
            for (const auto& desc : descs) { metadata.emplace_back(desc); }
            return metadata;
        }()), "BuildGraph without input data")) {
        return 1;
    }
    std::cout << "GE_BUILT_BEFORE_INPUT_DATA id=" << id << std::endl;
    return 0;
}

extern "C" int UsgGraphRun(uint32_t id, void** data, void** hostOutputs, const uint64_t* outputBytes, int64_t* shapes)
{
    std::vector<ge::Tensor> in, out;
    for (size_t i=0; i<descriptors.at(id).size(); ++i) {
        const auto& desc = descriptors.at(id)[i];
        const auto bytes = desc.GetShape().GetShapeSize() * (desc.GetDataType()==ge::DT_INT64 ? 8 : 4);
        ge::Tensor tensor(desc);
        if (Check(tensor.SetData(static_cast<uint8_t*>(data[i]), bytes, [](uint8_t*){}), "SetData") ||
            Check(tensor.SetPlacement(ge::kPlacementDevice), "SetPlacement")) { return 1; }
        in.push_back(tensor);
    }
    if (Check(session->RunGraph(id, in, out), "RunGraph") || out.size()!=3) { return 1; }
    int offset = 0;
    for (size_t i=0; i<out.size(); ++i) {
        const auto dims = out[i].GetTensorDesc().GetShape().GetDims();
        if (dims.size() != (i == 1 ? 2 : 3)) { return 1; }
        for (auto dim : dims) { shapes[offset++] = dim; }
        if (out[i].GetSize() != outputBytes[i]) {
            std::cerr << "output bytes mismatch " << i << ": " << out[i].GetSize() << "/" << outputBytes[i] << std::endl;
            return 1;
        }
        if (out[i].GetPlacement() == ge::kPlacementDevice) {
            if (outputBytes[i] && aclrtMemcpy(hostOutputs[i], outputBytes[i], out[i].GetData(), outputBytes[i], ACL_MEMCPY_DEVICE_TO_HOST)) {
                return 1;
            }
        } else if (outputBytes[i]) { std::memcpy(hostOutputs[i], out[i].GetData(), outputBytes[i]); }
    }
    return 0;
}
extern "C" int UsgGraphRemove(uint32_t id)
{
    descriptors.erase(id);
    return Check(session->RemoveGraph(id), "RemoveGraph");
}
extern "C" int UsgGraphFinalize()
{
    session.reset();
    descriptors.clear();
    return Check(ge::GEFinalize(), "GEFinalize");
}
