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

constexpr int64_t kX1 = 0, kX2 = 1, kX2Scale = 4, kYScale = 5;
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
    if (In(n, kYScale)) {
        i = SubgraphInput();
        i.AddInput(NodeIo{n, kYScale});
        b->AddInput(idx++, std::move(i));
    }
    auto xs = In(n, kX2Scale);
    if (!xs)
        return decltype(b){nullptr};
    i = SubgraphInput();
    i.AddInput(NodeIo{*xs, 0});
    b->AddInput(idx++, std::move(i));
    b->AddOutput(0, SubgraphOutput(NodeIo{n, 0}));
    return b;
}
static auto MakeReplacement(const std::vector<SubgraphInput>& in, const GNode& n)
{
    if (in.empty())
        return GraphUniqPtr{nullptr};
    std::vector<Shape> sh;
    std::vector<DataType> dt;
    std::vector<Format> fm;
    for (auto& i : in) {
        auto a = i.GetAllInputs();
        if (a.empty())
            continue;
        TensorDesc d;
        a[0].node.GetInputDesc(a[0].index, d);
        sh.emplace_back(d.GetShape());
        dt.emplace_back(d.GetDataType());
        fm.emplace_back(d.GetFormat());
    }
    auto b = es::EsGraphBuilder("replacement");
    std::vector<es::EsTensorHolder> ts;
    for (size_t i = 0; i < in.size(); ++i)
        ts.emplace_back(b.CreateInput(
            static_cast<int64_t>(i), ("input_" + std::to_string(i)).c_str(), i < dt.size() ? dt[i] : DT_FLOAT,
            i < fm.size() ? fm[i] : FORMAT_ND, i < sh.size() ? sh[i].GetDims() : std::vector<int64_t>{}));
    bool tx1 = false;
    int64_t d = DT_BF16, c = -1, g = 32;
    n.GetAttr("transpose_x1", tx1);
    n.GetAttr("dtype", d);
    n.GetAttr("compute_type", c);
    n.GetAttr("group_size", g);
    auto yScale = in.size() > 3 ? ts[2] : es::EsTensorHolder();
    auto node = es::QuantBatchMatmulV4(
        ts[0], ts[1], nullptr, nullptr, ts[in.size() - 1], yScale, nullptr, nullptr, nullptr, nullptr, d, c, tx1, true,
        g);
    auto gr = b.BuildAndReset({node});
    if (GeUtils::InferShape(*gr, sh) != SUCCESS)
        return GraphUniqPtr{nullptr};
    return gr;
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