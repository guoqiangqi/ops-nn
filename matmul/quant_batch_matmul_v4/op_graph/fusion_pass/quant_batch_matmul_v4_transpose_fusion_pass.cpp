/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_transpose_fusion_pass.cpp
 * \brief QuantBatchMatmulV4 Transpose Fusion Pass
 *
 * Fusion pattern: bypass Transpose/Reshape nodes before QuantBatchMatmulV4's x2 and x2_scale inputs
 * by flipping the transpose_x2 attribute.
 */

#include <algorithm>
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/fusion/graph_rewriter.h"
#include "ge/ge_utils.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "quant_batch_matmul_v4_transpose_fusion_pass.h"

using namespace ge;
using namespace fusion;

namespace ops {

constexpr int64_t kX1 = 0, kX2 = 1, kBias = 2, kX1Scale = 3, kX2Scale = 4, kYScale = 5;
constexpr int64_t kX1Offset = 6, kX2Offset = 7, kYOffset = 8, kX2Table = 9;
static const std::vector<DataType> kLegalX1 = {DT_FLOAT8_E4M3FN}, kLegalX2 = {DT_FLOAT4_E2M1, DT_FLOAT},
                                   kLegalOut = {DT_BF16, DT_FLOAT16};

static GNodePtr In(const GNode& n, int64_t i)
{
    return n.GetInDataNodesAndPortIndexs(i).first;
}
static bool IsTrans(const AscendString& t)
{
    return t == "Transpose" || t == "TransposeD";
}
static bool Legal(DataType d, const std::vector<DataType>& l)
{
    return std::find(l.begin(), l.end(), d) != l.end();
}
static bool UpDesc(const GNode& n, int64_t i, TensorDesc& d)
{
    auto p = n.GetInDataNodesAndPortIndexs(i);
    return p.first && p.first->GetOutputDesc(p.second, d) == GRAPH_SUCCESS;
}

static bool IsReshapeValid(const GNode& n)
{
    auto pack = In(n, 1);
    AscendString t;
    if (!pack || pack->GetType(t) != GRAPH_SUCCESS || t != "Pack")
        return false;
    for (size_t i = 0; i < pack->GetInputsSize(); ++i) {
        auto g = In(*pack, i);
        AscendString gt;
        if (g && g->GetType(gt) == GRAPH_SUCCESS && gt == "Gather") {
            auto s = In(*g, 0);
            AscendString st;
            return s && s->GetType(st) == GRAPH_SUCCESS && st == "Shape";
        }
    }
    return false;
}
static bool IsSimpleReshape(const GNode& n)
{
    TensorDesc d;
    if (!UpDesc(n, 0, d))
        return false;
    auto s = d.GetShape();
    return s.GetDimNum() == 2 && (s.GetDim(0) == 1 || s.GetDim(1) == 1);
}
static bool X2ScaleOk(const GNode& n)
{
    auto x = In(n, kX2Scale);
    AscendString t;
    if (!x || x->GetType(t) != GRAPH_SUCCESS)
        return false;
    if (IsTrans(t))
        return true;
    if (t == "Reshape")
        return IsSimpleReshape(*x) || IsReshapeValid(*x);
    return false;
}
static bool CheckDtype(const GNode& n)
{
    int64_t d = DT_BF16;
    if (n.GetAttr("dtype", d) != GRAPH_SUCCESS || !Legal(static_cast<DataType>(d), kLegalOut))
        return false;
    TensorDesc d1;
    if (UpDesc(n, kX1, d1)) {
        auto dt = d1.GetDataType();
        auto s = d1.GetOriginShape();
        if (dt != DT_UNDEFINED && !Legal(dt, kLegalX1))
            return false;
        if (s.GetDimNum() > 0 && s.GetDimNum() != 2)
            return false;
    }
    auto x2 = In(n, kX2);
    if (!x2)
        return true;
    TensorDesc d2;
    if (UpDesc(*x2, 0, d2)) {
        auto dt = d2.GetDataType();
        auto s = d2.GetOriginShape();
        if (dt != DT_UNDEFINED && !Legal(dt, kLegalX2))
            return false;
        if (s.GetDimNum() > 0 && s.GetDimNum() != 2)
            return false;
    }
    return true;
}
static bool IsTarget(const GNode& n)
{
    AscendString t;
    if (n.GetType(t) != GRAPH_SUCCESS || t != "QuantBatchMatmulV4")
        return false;
    if (!CheckDtype(n))
        return false;
    bool tx2 = false;
    n.GetAttr("transpose_x2", tx2);
    if (tx2)
        return false;
    auto x2 = In(n, kX2);
    AscendString x2t;
    return x2 && x2->GetType(x2t) == GRAPH_SUCCESS && IsTrans(x2t) && X2ScaleOk(n);
}

static auto MakeBoundary(const GNode& n)
{
    auto b = std::make_unique<SubgraphBoundary>();
    SubgraphInput i;
    i.AddInput(NodeIo{n, kX1});
    b->AddInput(0, std::move(i));
    auto x2 = In(n, kX2);
    if (!x2)
        return decltype(b){nullptr};
    i = SubgraphInput();
    i.AddInput(NodeIo{*x2, 0});
    b->AddInput(1, std::move(i));
    size_t idx = 2;
    if (In(n, kBias)) {
        i = SubgraphInput();
        i.AddInput(NodeIo{n, kBias});
        b->AddInput(idx++, std::move(i));
    }
    if (In(n, kX1Scale)) {
        i = SubgraphInput();
        i.AddInput(NodeIo{n, kX1Scale});
        b->AddInput(idx++, std::move(i));
    }
    auto xs = In(n, kX2Scale);
    if (!xs)
        return decltype(b){nullptr};
    i = SubgraphInput();
    i.AddInput(NodeIo{*xs, 0});
    b->AddInput(idx++, std::move(i));
    if (In(n, kYScale)) {
        i = SubgraphInput();
        i.AddInput(NodeIo{n, kYScale});
        b->AddInput(idx++, std::move(i));
    }
    if (In(n, kX1Offset)) {
        i = SubgraphInput();
        i.AddInput(NodeIo{n, kX1Offset});
        b->AddInput(idx++, std::move(i));
    }
    if (In(n, kX2Offset)) {
        i = SubgraphInput();
        i.AddInput(NodeIo{n, kX2Offset});
        b->AddInput(idx++, std::move(i));
    }
    if (In(n, kYOffset)) {
        i = SubgraphInput();
        i.AddInput(NodeIo{n, kYOffset});
        b->AddInput(idx++, std::move(i));
    }
    if (In(n, kX2Table)) {
        i = SubgraphInput();
        i.AddInput(NodeIo{n, kX2Table});
        b->AddInput(idx++, std::move(i));
    }
    b->AddOutput(0, SubgraphOutput(NodeIo{n, 0}));
    return b;
}
static GraphUniqPtr MakeReplacement(const std::vector<SubgraphInput>& in, const GNode& n)
{
    if (in.empty())
        return GraphUniqPtr{nullptr};
    std::vector<Shape> sh;
    std::vector<DataType> dt;
    std::vector<Format> fm;
    for (auto& item : in) {
        auto allInputs = item.GetAllInputs();
        if (allInputs.empty())
            continue;
        TensorDesc desc;
        if (allInputs[0].node.GetInputDesc(allInputs[0].index, desc) != GRAPH_SUCCESS)
            continue;
        sh.emplace_back(desc.GetShape());
        dt.emplace_back(desc.GetDataType());
        fm.emplace_back(desc.GetFormat());
    }
    if (sh.size() != in.size())
        return GraphUniqPtr{nullptr};
    auto builder = es::EsGraphBuilder("replacement");
    std::vector<es::EsTensorHolder> tensors;
    for (size_t i = 0; i < in.size(); ++i)
        tensors.emplace_back(builder.CreateInput(
            static_cast<int64_t>(i), ("input_" + std::to_string(i)).c_str(), dt[i], fm[i], sh[i].GetDims()));
    bool transposeX1 = false;
    int64_t dtypeAttr = DT_BF16, computeType = -1, groupSize = 32;
    n.GetAttr("transpose_x1", transposeX1);
    n.GetAttr("dtype", dtypeAttr);
    n.GetAttr("compute_type", computeType);
    n.GetAttr("group_size", groupSize);

    bool hasBias = In(n, kBias) != nullptr;
    bool hasX1Scale = In(n, kX1Scale) != nullptr;
    bool hasYScale = In(n, kYScale) != nullptr;
    bool hasX1Offset = In(n, kX1Offset) != nullptr;
    bool hasX2Offset = In(n, kX2Offset) != nullptr;
    bool hasYOffset = In(n, kYOffset) != nullptr;
    bool hasX2Table = In(n, kX2Table) != nullptr;

    size_t idx = 2;
    auto biasTensor = hasBias ? tensors[idx++] : es::EsTensorHolder();
    auto x1ScaleTensor = hasX1Scale ? tensors[idx++] : es::EsTensorHolder();
    auto x2ScaleTensor = tensors[idx++];
    auto yScaleTensor = hasYScale ? tensors[idx++] : es::EsTensorHolder();
    auto x1OffsetTensor = hasX1Offset ? tensors[idx++] : es::EsTensorHolder();
    auto x2OffsetTensor = hasX2Offset ? tensors[idx++] : es::EsTensorHolder();
    auto yOffsetTensor = hasYOffset ? tensors[idx++] : es::EsTensorHolder();
    auto x2TableTensor = hasX2Table ? tensors[idx++] : es::EsTensorHolder();

    auto newNode = es::QuantBatchMatmulV4(
        tensors[0], tensors[1], biasTensor, x1ScaleTensor, x2ScaleTensor, yScaleTensor, x1OffsetTensor, x2OffsetTensor,
        yOffsetTensor, x2TableTensor, dtypeAttr, computeType, transposeX1, true, groupSize);
    auto graph = builder.BuildAndReset({newNode});
    if (graph == nullptr || GeUtils::InferShape(*graph, sh) != SUCCESS)
        return GraphUniqPtr{nullptr};
    return graph;
}

Status QuantBatchMatmulV4TransposeFusionPass::Run(GraphPtr& graph, CustomPassContext&)
{
    Graph orig = *graph;
    std::vector<GNode> tg;
    for (auto& n : graph->GetDirectNode())
        if (IsTarget(n))
            tg.emplace_back(n);
    if (tg.empty())
        return SUCCESS;
    for (auto& n : tg) {
        auto b = MakeBoundary(n);
        std::vector<SubgraphInput> in;
        if (!b || b->GetAllInputs(in) != SUCCESS) {
            *graph = orig;
            return FAILED;
        }
        auto r = MakeReplacement(in, n);
        if (!r || SubgraphRewriter::Replace(*b, *r) != SUCCESS) {
            *graph = orig;
            return FAILED;
        }
    }
    return SUCCESS;
}

REG_FUSION_PASS(QuantBatchMatmulV4TransposeFusionPass).Stage(CustomPassStage::kCompatibleInherited);

} // namespace ops