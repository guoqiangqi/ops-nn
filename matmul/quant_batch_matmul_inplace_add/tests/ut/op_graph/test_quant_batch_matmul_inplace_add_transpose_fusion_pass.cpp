/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <map>
#include <random>
#include <sstream>
#include <gtest/gtest.h>
#include "ge/compliant_node_builder.h"
#define private public
#include "platform/platform_info.h"
#undef private
#include "../../../op_graph/fusion_pass/quant_batch_matmul_inplace_add_transpose_fusion_pass.h"

namespace {
using namespace ge;
using Builder = ge::es::CompliantNodeBuilder;

TensorDesc Desc(std::vector<int64_t> dims, DataType type)
{
    TensorDesc result(Shape(dims), FORMAT_ND, type);
    result.SetOriginShape(Shape(dims));
    result.SetOriginFormat(FORMAT_ND);
    return result;
}

std::string Name(const GNode& node)
{
    AscendString name;
    node.GetName(name);
    return name.GetString();
}

struct Options {
    bool a = true;
    bool b = false;
    bool mx = true;
    bool bitcast = false;
    bool reshape = false;
    bool transposeD = true;
    DataType aType = DT_FLOAT8_E4M3FN;
    DataType bType = DT_FLOAT8_E5M2;
    int64_t m = 16;
    int64_t n = 32;
    int64_t k = 64;
    const char* type = "QuantBatchMatmulInplaceAdd";
};

class InplaceTransposeTest : public testing::Test {
protected:
    GraphPtr graph;
    GNode q;
    std::map<std::string, GNode> nodes;
    decltype(fe::PlatformInfoManager::Instance().platform_info_map_) savedPlatforms;
    fe::OptionalInfo savedOptional;

    void SetUp() override
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        savedPlatforms = manager.platform_info_map_;
        fe::PlatformInfo unused;
        manager.GetPlatformInfoWithOutSocVersion(unused, savedOptional);
        fe::PlatformInfo info;
        info.ai_core_intrinsic_dtype_map["Intrinsic_data_move_l12bt"] = {"bf16"};
        fe::OptionalInfo optional;
        optional.soc_version = "inplace_transpose_ut";
        manager.platform_info_map_.clear();
        manager.platform_info_map_[optional.soc_version] = info;
        manager.SetOptionalCompilationInfo(optional);
    }

    void TearDown() override
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        manager.platform_info_map_ = savedPlatforms;
        manager.SetOptionalCompilationInfo(savedOptional);
    }

    GNode Make(const std::string& name, const char* type, const TensorDesc& desc, int inputs = 1)
    {
        Builder builder(graph.get());
        builder.OpType(type).Name(name.c_str());
        if (inputs == 1) {
            builder.IrDefInputs({{"x", Builder::kEsIrInputRequired, ""}});
        } else if (inputs == 2) {
            builder.IrDefInputs({{"x", Builder::kEsIrInputRequired, ""}, {"perm", Builder::kEsIrInputRequired, ""}});
        }
        auto node = builder.IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                        .InstanceOutputDataType("y", desc.GetDataType())
                        .InstanceOutputShape("y", desc.GetShape().GetDims())
                        .InstanceOutputFormat("y", FORMAT_ND)
                        .Build();
        EXPECT_EQ(node.UpdateOutputDesc(0, desc), GRAPH_SUCCESS);
        nodes[name] = node;
        return node;
    }

    void Link(GNode& source, GNode& destination, int port = 0)
    {
        TensorDesc desc;
        ASSERT_EQ(source.GetOutputDesc(0, desc), GRAPH_SUCCESS);
        ASSERT_EQ(graph->AddDataEdge(source, 0, destination, port), GRAPH_SUCCESS);
        ASSERT_EQ(destination.UpdateInputDesc(port, desc), GRAPH_SUCCESS);
    }

    GNode Chain(const std::string& name, TensorDesc desc, bool fold, bool scale, const Options& o)
    {
        const DataType outputType = desc.GetDataType();
        if (fold && o.bitcast) {
            desc.SetDataType(DT_UINT8);
        }
        auto source = Make(name, "Data", desc, 0);
        if (!fold) {
            return source;
        }
        auto dims = desc.GetShape().GetDims();
        std::swap(dims[0], dims[1]);
        auto out = Desc(dims, desc.GetDataType());
        const bool reshape = scale && o.reshape;
        auto trans = Make(name + "_trans", reshape ? "Reshape" : (o.transposeD ? "TransposeD" : "Transpose"), out,
                          !reshape && o.transposeD ? 1 : 2);
        Link(source, trans);
        std::vector<int64_t> perm = scale ? std::vector<int64_t>{1, 0, 2} : std::vector<int64_t>{1, 0};
        if (o.transposeD && !reshape) {
            EXPECT_EQ(trans.SetAttr("perm", perm), GRAPH_SUCCESS);
        } else {
            if (reshape) {
                perm = dims;
            }
            auto permDesc = Desc({static_cast<int64_t>(perm.size())}, DT_INT64);
            auto constant = Make(name + "_perm", "Const", permDesc, 0);
            Tensor value(permDesc, reinterpret_cast<const uint8_t*>(perm.data()), perm.size() * sizeof(int64_t));
            EXPECT_EQ(constant.SetAttr("value", value), GRAPH_SUCCESS);
            Link(constant, trans, 1);
        }
        if (!o.bitcast) {
            return trans;
        }
        out.SetDataType(outputType);
        auto cast = Make(name + "_bitcast", "Bitcast", out);
        Link(trans, cast);
        auto type = outputType;
        EXPECT_EQ(cast.SetAttr("type", type), GRAPH_SUCCESS);
        return cast;
    }

    void Build(const Options& o = {})
    {
        graph = std::make_shared<Graph>("inplace_transpose");
        const auto group = o.k / 64 + (o.k % 64 != 0);
        auto a = Chain("a", Desc({o.k, o.m}, o.mx ? o.aType : DT_HIFLOAT8), o.a, false, o);
        auto b = Chain("b", Desc({o.k, o.n}, o.mx ? o.bType : DT_HIFLOAT8), o.b, false, o);
        auto sa = Chain("sa",
                        Desc(o.mx ? std::vector<int64_t>{group, o.m, 2} : std::vector<int64_t>{1},
                             o.mx ? DT_FLOAT8_E8M0 : DT_FLOAT),
                        o.mx && o.a, true, o);
        auto sb = Chain("sb",
                        Desc(o.mx ? std::vector<int64_t>{group, o.n, 2} : std::vector<int64_t>{1},
                             o.mx ? DT_FLOAT8_E8M0 : DT_FLOAT),
                        o.mx && o.b, true, o);
        auto y = Make("y", "Data", Desc({o.m, o.n}, DT_FLOAT), 0);
        q = Builder(graph.get())
                .OpType(o.type)
                .Name("q")
                .IrDefInputs({{"x1", Builder::kEsIrInputRequired, ""},
                              {"x2", Builder::kEsIrInputRequired, ""},
                              {"x2_scale", Builder::kEsIrInputRequired, ""},
                              {"y", Builder::kEsIrInputRequired, ""},
                              {"x1_scale", Builder::kEsIrInputOptional, ""}})
                .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                .InstanceOutputDataType("y", DT_FLOAT)
                .InstanceOutputShape("y", {o.m, o.n})
                .InstanceOutputFormat("y", FORMAT_ND)
                .Build();
        Link(a, q, 0);
        Link(b, q, 1);
        Link(sb, q, 2);
        Link(y, q, 3);
        Link(sa, q, 4);
        q.UpdateOutputDesc(0, Desc({o.m, o.n}, DT_FLOAT));
        bool ta = !o.a;
        bool tb = o.b;
        int64_t gs = o.mx ? 32 : 0;
        q.SetAttr("transpose_x1", ta);
        q.SetAttr("transpose_x2", tb);
        q.SetAttr("group_size", gs);
        auto output = Make("consumer", "Identity", Desc({o.m, o.n}, DT_FLOAT));
        Link(q, output);
        nodes["q"] = q;
    }

    Status Run()
    {
        CustomPassContext context;
        ops::QuantBatchMatmulInplaceAddTransposeFusionPass pass;
        return pass.Run(graph, context);
    }

    // Capture edges, descriptions and attributes so a rejected match cannot leave a partial rewrite.
    std::string Snapshot()
    {
        std::map<std::string, std::string> entries;
        for (auto node : graph->GetDirectNode()) {
            std::ostringstream out;
            for (size_t i = 0; i < node.GetInputsSize(); ++i) {
                auto peer = node.GetInDataNodesAndPortIndexs(i);
                out << i << ':' << (peer.first ? Name(*peer.first) : "null") << ':' << peer.second;
                TensorDesc desc;
                node.GetInputDesc(i, desc);
                out << ':' << desc.GetDataType() << ':' << desc.GetFormat();
                for (auto d : desc.GetShape().GetDims()) {
                    out << ',' << d;
                }
            }
            for (const auto& peer : node.GetInControlNodes()) {
                out << " ctrl:" << Name(*peer);
            }
            entries[Name(node)] = out.str();
        }
        bool a = false;
        bool b = false;
        q.GetAttr("transpose_x1", a);
        q.GetAttr("transpose_x2", b);
        std::ostringstream result;
        result << a << b;
        for (const auto& entry : entries) {
            result << entry.first << entry.second;
        }
        return result.str();
    }

    void Rejected()
    {
        const auto before = Snapshot();
        EXPECT_EQ(Run(), GRAPH_NOT_CHANGED);
        EXPECT_EQ(Snapshot(), before);
    }

    using Samples = std::map<std::string, std::vector<double>>;

    // Interpret layout operations on decoded, exactly representable values. This checks the rewrite's
    // mathematics independently of the pass; it is not a substitute for device precision validation.
    std::vector<double> EvaluateInput(const GNode& node, const Samples& samples)
    {
        AscendString type;
        node.GetType(type);
        if (type == "Data") {
            return samples.at(Name(node));
        }
        const auto peer = node.GetInDataNodesAndPortIndexs(0);
        auto values = EvaluateInput(*peer.first, samples);
        if (type == "TransposeD" || type == "Transpose") {
            TensorDesc desc;
            node.GetInputDesc(0, desc);
            const auto dims = desc.GetShape().GetDims();
            const auto inner = dims.size() == 3 ? dims[2] : 1;
            auto transposed = values;
            for (int64_t i = 0; i < dims[0]; ++i) {
                for (int64_t j = 0; j < dims[1]; ++j) {
                    for (int64_t p = 0; p < inner; ++p) {
                        transposed[(j * dims[0] + i) * inner + p] = values[(i * dims[1] + j) * inner + p];
                    }
                }
            }
            return transposed;
        }
        return values; // Same-width Bitcast and singleton Reshape preserve element order.
    }

    std::vector<double> Evaluate(const Options& o, const Samples& samples)
    {
        std::array<std::vector<double>, 5> values;
        for (int i = 0; i < 5; ++i) {
            values[i] = EvaluateInput(*q.GetInDataNodesAndPortIndexs(i).first, samples);
        }
        bool ta = false;
        bool tb = false;
        q.GetAttr("transpose_x1", ta);
        q.GetAttr("transpose_x2", tb);
        auto result = values[3];
        const auto groups = (o.k + 63) / 64;
        for (int64_t m = 0; m < o.m; ++m) {
            for (int64_t n = 0; n < o.n; ++n) {
                for (int64_t k = 0; k < o.k; ++k) {
                    const auto a = values[0][ta ? k * o.m + m : m * o.k + k];
                    const auto b = values[1][tb ? n * o.k + k : k * o.n + n];
                    const auto sa = o.mx ? (ta ? (k / 64 * o.m + m) * 2 + k / 32 % 2 :
                                                 (m * groups + k / 64) * 2 + k / 32 % 2) :
                                           0;
                    const auto sb = o.mx ? (tb ? (n * groups + k / 64) * 2 + k / 32 % 2 :
                                                 (k / 64 * o.n + n) * 2 + k / 32 % 2) :
                                           0;
                    result[m * o.n + n] += a * b * values[4][sa] * values[2][sb];
                }
            }
        }
        return result;
    }

    void Fused(const Options& o)
    {
        ASSERT_EQ(Run(), SUCCESS);
        bool a = false;
        bool b = true;
        q.GetAttr("transpose_x1", a);
        q.GetAttr("transpose_x2", b);
        EXPECT_TRUE(a);
        EXPECT_FALSE(b);
        EXPECT_EQ(Name(*q.GetInDataNodesAndPortIndexs(3).first), "y");
        EXPECT_EQ(Name(*nodes["consumer"].GetInDataNodesAndPortIndexs(0).first), "q");
        TensorDesc desc;
        q.GetInputDesc(0, desc);
        EXPECT_EQ(desc.GetShape().GetDims(), (std::vector<int64_t>{o.k, o.m}));
        q.GetInputDesc(1, desc);
        EXPECT_EQ(desc.GetShape().GetDims(), (std::vector<int64_t>{o.k, o.n}));
        if (o.bitcast) {
            for (const auto& name : {"a", "b", "sa", "sb"}) {
                const std::string key = std::string(name) + "_bitcast";
                if (!nodes.count(key)) {
                    continue;
                }
                auto cast = nodes[key];
                EXPECT_EQ(Name(*cast.GetInDataNodesAndPortIndexs(0).first), name);
                TensorDesc input;
                cast.GetInputDesc(0, input);
                cast.GetOutputDesc(0, desc);
                EXPECT_EQ(input.GetShape().GetDims(), desc.GetShape().GetDims());
                EXPECT_EQ(input.GetDataType(), DT_UINT8);
                EXPECT_NE(desc.GetDataType(), DT_UINT8);
            }
        }
        Rejected(); // Idempotence.
    }
};

TEST_F(InplaceTransposeTest, QuantizationAndPatternMatrix)
{
    for (int mode = 0; mode < 5; ++mode) {
        for (int sides = 1; sides < 4; ++sides) {
            for (int pattern = 0; pattern < 8; ++pattern) {
                SCOPED_TRACE(std::to_string(mode) + "/" + std::to_string(sides) + "/" + std::to_string(pattern));
                Options o;
                o.mx = mode != 4;
                o.aType = mode & 1 ? DT_FLOAT8_E5M2 : DT_FLOAT8_E4M3FN;
                o.bType = mode & 2 ? DT_FLOAT8_E5M2 : DT_FLOAT8_E4M3FN;
                o.a = sides & 1;
                o.b = sides & 2;
                o.bitcast = pattern & 1;
                o.reshape = pattern & 2;
                o.transposeD = pattern & 4;
                nodes.clear();
                Build(o);
                Fused(o);
            }
        }
    }
}

TEST_F(InplaceTransposeTest, InvalidDataPermutationIsUnchanged)
{
    Build();
    std::vector<int64_t> perm = {0, 1};
    nodes["a_trans"].SetAttr("perm", perm);
    Rejected();
}

TEST_F(InplaceTransposeTest, InvalidScalePermutationRejectsBothSides)
{
    Options o;
    o.b = true;
    Build(o);
    std::vector<int64_t> perm = {2, 1, 0};
    nodes["sb_trans"].SetAttr("perm", perm);
    Rejected();
}

TEST_F(InplaceTransposeTest, NonSingletonReshapeIsNotTranspose)
{
    Options o;
    o.reshape = true;
    o.k = 128;
    Build(o);
    Rejected();
}

TEST_F(InplaceTransposeTest, SharedBitcastIsUnchanged)
{
    Options o;
    o.bitcast = true;
    Build(o);
    TensorDesc desc;
    nodes["a_bitcast"].GetOutputDesc(0, desc);
    auto consumer = Make("cast_consumer", "Identity", desc);
    Link(nodes["a_bitcast"], consumer);
    Rejected();
}

TEST_F(InplaceTransposeTest, SharedTransposeKeepsOtherConsumer)
{
    Options o;
    Build(o);
    TensorDesc desc;
    nodes["a_trans"].GetOutputDesc(0, desc);
    auto consumer = Make("trans_consumer", "Identity", desc);
    Link(nodes["a_trans"], consumer);
    Fused(o);
    EXPECT_EQ(Name(*consumer.GetInDataNodesAndPortIndexs(0).first), "a_trans");
    EXPECT_EQ(Name(*q.GetInDataNodesAndPortIndexs(0).first), "a");
}

TEST_F(InplaceTransposeTest, TransformControlDependencyRejectsFusion)
{
    Build();
    ASSERT_EQ(graph->AddControlEdge(nodes["y"], nodes["a_trans"]), GRAPH_SUCCESS);
    Rejected();
}

TEST_F(InplaceTransposeTest, InplaceControlEdgesArePreserved)
{
    Options o;
    Build(o);
    auto before = Make("prior_update", "Identity", Desc({16, 32}, DT_FLOAT));
    auto after = Make("later_read", "Identity", Desc({16, 32}, DT_FLOAT));
    Link(nodes["y"], before);
    Link(nodes["y"], after);
    ASSERT_EQ(graph->AddControlEdge(before, q), GRAPH_SUCCESS);
    ASSERT_EQ(graph->AddControlEdge(q, after), GRAPH_SUCCESS);
    Fused(o);
    ASSERT_EQ(q.GetInControlNodes().size(), 1U);
    ASSERT_EQ(q.GetOutControlNodes().size(), 1U);
    EXPECT_EQ(Name(*q.GetInControlNodes()[0]), "prior_update");
    EXPECT_EQ(Name(*q.GetOutControlNodes()[0]), "later_read");
}

TEST_F(InplaceTransposeTest, UnsupportedGroupIsUnchanged)
{
    Build();
    int64_t group = 64;
    q.SetAttr("group_size", group);
    Rejected();
}

TEST_F(InplaceTransposeTest, MissingScaleIsUnchanged)
{
    Build();
    ASSERT_EQ(graph->RemoveEdge(nodes["sa_trans"], 0, q, 4), GRAPH_SUCCESS);
    Rejected();
}

TEST_F(InplaceTransposeTest, UnsupportedPlatformIsUnchanged)
{
    Build();
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
    Rejected();
}

TEST_F(InplaceTransposeTest, UnknownShapeIsUnchanged)
{
    Options o;
    o.m = -1;
    Build(o);
    Rejected();
}

TEST_F(InplaceTransposeTest, InvalidTargetTransposeCombinationIsUnchanged)
{
    Build();
    bool b = true;
    q.SetAttr("transpose_x2", b); // No matching B transpose: must not partially fold A.
    Rejected();
}

TEST_F(InplaceTransposeTest, MismatchedYShapeIsUnchanged)
{
    Build();
    const auto desc = Desc({17, 32}, DT_FLOAT);
    nodes["y"].UpdateOutputDesc(0, desc);
    q.UpdateInputDesc(3, desc);
    q.UpdateOutputDesc(0, desc);
    Rejected();
}

TEST_F(InplaceTransposeTest, NonNdFormatIsUnchanged)
{
    Build();
    TensorDesc desc;
    nodes["b"].GetOutputDesc(0, desc);
    desc.SetFormat(FORMAT_FRACTAL_NZ);
    nodes["b"].UpdateOutputDesc(0, desc);
    q.UpdateInputDesc(1, desc);
    Rejected();
}

TEST_F(InplaceTransposeTest, WideBitcastIsUnchanged)
{
    Options o;
    o.bitcast = true;
    Build(o);
    TensorDesc desc;
    nodes["a_bitcast"].GetInputDesc(0, desc);
    desc.SetDataType(DT_INT16);
    nodes["a_bitcast"].UpdateInputDesc(0, desc);
    nodes["a_trans"].UpdateOutputDesc(0, desc);
    Rejected();
}

TEST_F(InplaceTransposeTest, DynamicReshapeTargetIsUnchanged)
{
    Options o;
    o.reshape = true;
    Build(o);
    ASSERT_EQ(graph->RemoveEdge(nodes["sa_perm"], 0, nodes["sa_trans"], 1), GRAPH_SUCCESS);
    auto shape = Make("runtime_shape", "Data", Desc({3}, DT_INT64), 0);
    Link(shape, nodes["sa_trans"], 1);
    Rejected();
}

TEST_F(InplaceTransposeTest, ConstantInt32PermutationIsSupported)
{
    Options o;
    o.transposeD = false;
    Build(o);
    std::vector<int32_t> perm = {1, 0};
    auto desc = Desc({2}, DT_INT32);
    Tensor value(desc, reinterpret_cast<const uint8_t*>(perm.data()), perm.size() * sizeof(int32_t));
    nodes["a_perm"].SetAttr("value", value);
    nodes["a_perm"].UpdateOutputDesc(0, desc);
    nodes["a_trans"].UpdateInputDesc(1, desc);
    Fused(o);
}

TEST_F(InplaceTransposeTest, GroupEncodingsArePreserved)
{
    for (int64_t group : {0L, 32L, 4295032864L}) {
        Options o;
        Build(o);
        q.SetAttr("group_size", group);
        Fused(o);
        int64_t actual = -1;
        q.GetAttr("group_size", actual);
        EXPECT_EQ(actual, group);
    }
}

TEST_F(InplaceTransposeTest, PartialKGroupAndNonSingletonScales)
{
    Options o;
    o.k = 65;
    o.b = true;
    o.bitcast = true;
    Build(o);
    Fused(o);
}

TEST_F(InplaceTransposeTest, NullGraphIsUnchanged) { EXPECT_EQ(Run(), GRAPH_NOT_CHANGED); }

TEST_F(InplaceTransposeTest, ScaleSharedAcrossBothSidesIsRemovedOnce)
{
    Options o;
    o.b = true;
    o.n = o.m;
    Build(o);
    ASSERT_EQ(graph->RemoveEdge(nodes["sb_trans"], 0, q, 2), GRAPH_SUCCESS);
    Link(nodes["sa_trans"], q, 2);
    Fused(o);
    EXPECT_EQ(Name(*q.GetInDataNodesAndPortIndexs(2).first), "sa");
    EXPECT_EQ(Name(*q.GetInDataNodesAndPortIndexs(4).first), "sa");
}

TEST_F(InplaceTransposeTest, DoesNotMatchQuantBatchMatmulV3)
{
    Options o;
    o.type = "QuantBatchMatmulV3";
    Build(o);
    Rejected();
}

TEST_F(InplaceTransposeTest, SourceOutputPortIsPreserved)
{
    Options o;
    Build(o);
    auto split = Builder(graph.get())
                     .OpType("Split")
                     .Name("split")
                     .IrDefOutputs({{"y0", Builder::kEsIrOutputRequired, ""}, {"y1", Builder::kEsIrOutputRequired, ""}})
                     .InstanceOutputDataType("y0", DT_FLOAT8_E4M3FN)
                     .InstanceOutputShape("y0", {64, 16})
                     .InstanceOutputFormat("y0", FORMAT_ND)
                     .InstanceOutputDataType("y1", DT_FLOAT8_E4M3FN)
                     .InstanceOutputShape("y1", {64, 16})
                     .InstanceOutputFormat("y1", FORMAT_ND)
                     .Build();
    split.UpdateOutputDesc(1, Desc({64, 16}, DT_FLOAT8_E4M3FN));
    ASSERT_EQ(graph->RemoveEdge(nodes["a"], 0, nodes["a_trans"], 0), GRAPH_SUCCESS);
    ASSERT_EQ(graph->AddDataEdge(split, 1, nodes["a_trans"], 0), GRAPH_SUCCESS);
    Fused(o);
    auto peer = q.GetInDataNodesAndPortIndexs(0);
    EXPECT_EQ(Name(*peer.first), "split");
    EXPECT_EQ(peer.second, 1);
}

TEST_F(InplaceTransposeTest, RandomizedLayoutAndInplaceNumericalEquivalence)
{
    std::mt19937 random(20260911);
    for (int iteration = 0; iteration < 60; ++iteration) {
        SCOPED_TRACE(iteration);
        Options o;
        o.m = 1 + random() % 8;
        o.n = 1 + random() % 8;
        o.reshape = iteration % 3 == 0;
        o.k = 1 + random() % (o.reshape ? 64 : 160);
        o.mx = iteration % 5 != 0;
        const int sides = 1 + iteration % 3;
        o.a = sides & 1;
        o.b = sides & 2;
        o.bitcast = iteration % 2;
        o.transposeD = iteration % 4 < 2;
        nodes.clear();
        Build(o);
        Samples samples;
        for (const auto& name : {"a", "b", "sa", "sb", "y"}) {
            TensorDesc desc;
            nodes[name].GetOutputDesc(0, desc);
            size_t count = 1;
            for (auto dim : desc.GetShape().GetDims()) {
                count *= dim;
            }
            auto& data = samples[name];
            for (size_t i = 0; i < count; ++i) {
                data.push_back(name[0] == 's' ? static_cast<double>(1U << (random() % 3)) :
                                                static_cast<double>(static_cast<int>(random() % 5) - 2));
            }
        }
        std::fill(samples["y"].begin(), samples["y"].end(), 7.0);
        const auto expected = Evaluate(o, samples);
        ASSERT_EQ(Run(), SUCCESS);
        EXPECT_EQ(Evaluate(o, samples), expected);
    }
}
} // namespace
