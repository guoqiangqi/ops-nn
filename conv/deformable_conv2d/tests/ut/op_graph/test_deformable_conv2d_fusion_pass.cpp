/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <functional>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/deformable_conv2d_fusion_pass.h"

#include "version/ge-compiler_version.h"
#if GE_COMPILER_VERSION_NUM >= 90000000U

using namespace ge;
using namespace es;
using namespace fe;
using namespace Ops;
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace DfmConv2dFusion;
using namespace test_conv_fusion_framework;

#define CONV_DEBUG false

class DeformableConv2dFusionPassTest : public testing::Test {
public:
    // 旧 IR: x(0) filter(1) offsets(2) bias?(3) -> y(0)；attrs strides/pads/dilations/groups/data_format/
    //       deformable_groups/modulated
    NodeConfig MakeDfmCfg(const std::string &name, DataType dt, bool withBias, Format fmt = FORMAT_NCHW,
        const std::vector<int64_t> &xShape = {1, 16, 48, 48},
        const std::vector<int64_t> &fShape = {1, 16, 3, 3},
        const std::vector<int64_t> &yShape = {1, 1, 48, 48})
    {
        NodeConfig cfg(name);
        cfg.opType = DFM_CONV2D.GetString();
        cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"offsets", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""}};
        cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
        Format fFmt = (fmt == FORMAT_NHWC) ? FORMAT_HWCN : fmt;
        cfg.SetAttr("strides", std::vector<int64_t>{1, 1, 1, 1});
        cfg.SetAttr("pads", std::vector<int64_t>{0, 0, 0, 0});
        cfg.SetAttr("dilations", std::vector<int64_t>{1, 1, 1, 1});
        cfg.SetAttr("groups", int64_t(1));
        cfg.SetAttr("data_format", std::string(fmt == FORMAT_NHWC ? "NHWC" : "NCHW"));
        cfg.SetAttr(DFM_GROUPS.GetString(), int64_t(1));
        cfg.SetAttr("modulated", true);
        TensorInfo xInfo(dt, fmt, xShape, name + "_x");
        xInfo.SetDesc(BuildTensorDesc(dt, fmt, xShape, fmt, xShape));
        TensorInfo fInfo(dt, fFmt, fShape, name + "_filter");
        fInfo.SetDesc(BuildTensorDesc(dt, fFmt, fShape, fFmt, fShape));
        TensorInfo yInfo(dt, fmt, yShape, "y");
        yInfo.SetDesc(BuildTensorDesc(dt, fmt, yShape, fmt, yShape));
        cfg.AddInput(xInfo).AddInput(fInfo).AddInput(xInfo);
        if (withBias) {
            TensorInfo bInfo(dt, FORMAT_ND, {1}, name + "_bias");
            bInfo.SetDesc(BuildTensorDesc(dt, FORMAT_ND, {1}, FORMAT_ND, {1}));
            cfg.AddInput(bInfo);
        }
        cfg.AddOutput(yInfo);
        return cfg;
    }

    GraphPtr BuildSingleDfmGraph(const std::string &name, bool dav3510, DataType dt, bool withBias,
        Format fmt = FORMAT_NCHW)
    {
        TestGraph builder(name.c_str());
        if (dav3510) {
            builder.SetSocAscend950();
        } else {
            builder.SetSoc(SocConfig("Ascend910B", "Ascend910B1"));
        }
        auto cfg = MakeDfmCfg(name, dt, withBias, fmt);
        std::vector<int> autoInputs = {0, 1, 2};
        if (withBias) {
            autoInputs.push_back(3);
        }
        builder.AddNode(cfg, autoInputs).SetOutput(name).Build();
        return builder.Build();
    }

protected:
    static void SetUpTestCase() { std::cout << "DeformableConv2dFusionPassTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "DeformableConv2dFusionPassTest TearDown" << std::endl; }

    void TestTotalPass(const std::string &passName, GraphPtr &graph, Status expectRes)
    {
        CustomPassContext passContext;
        passContext.SetPassName(passName.c_str());
        DeformableConv2dFusionPass pass({DFM_CONV2D});

        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_before").c_str()));
        }
        auto res = pass.Run(graph, passContext);
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_after").c_str()));
        }
        EXPECT_EQ(res, expectRes);
    }

    GNode GetFirstNodeByType(GraphPtr &graph, const std::string &opType)
    {
        GNode node;
        EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, opType, node));
        return node;
    }
};

// ==========================================================================================
// 成功主路径：DAV_3510 / 非 DAV_3510 × dtype × bias × format
// ==========================================================================================
TEST_F(DeformableConv2dFusionPassTest, dfm_conv2d_fusion_success)
{
    struct {
        const char *pointName;
        bool dav3510;
        DataType dt;
        bool withBias;
        Format fmt;
    } const points[] = {
        {"dav3510_fp16_nchw", true, DT_FLOAT16, false, FORMAT_NCHW},
        {"dav3510_fp16_bias_nchw", true, DT_FLOAT16, true, FORMAT_NCHW},
        {"dav3510_fp32_nhwc", true, DT_FLOAT, false, FORMAT_NHWC},
        {"dav3510_bf16_bias_nhwc", true, DT_BF16, true, FORMAT_NHWC},
        {"non_dav3510_fp16_nchw", false, DT_FLOAT16, false, FORMAT_NCHW},
        {"non_dav3510_fp32_bias", false, DT_FLOAT, true, FORMAT_NCHW},
    };

    for (const auto &p : points) {
        SCOPED_TRACE(p.pointName);
        std::string name = std::string("dfm_fusion_success_") + p.pointName;
        auto graph = BuildSingleDfmGraph(name, p.dav3510, p.dt, p.withBias, p.fmt);
        EXPECT_TRUE(GraphChecker::HasNode(graph, DFM_CONV2D.GetString()));
        TestTotalPass(name, graph, SUCCESS);
        EXPECT_TRUE(GraphChecker::HasNode(graph, "DeformableOffsets"));
        EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
        EXPECT_EQ(GraphChecker::CountNodes(graph, DFM_CONV2D.GetString()), 0);
    }
}

// ==========================================================================================
// 拒绝融合：入度非法 / filter format 非法 / shape 非 4D
// ==========================================================================================
TEST_F(DeformableConv2dFusionPassTest, dfm_conv2d_no_fusion)
{
    struct Point {
        const char *pointName;
        std::function<GraphPtr()> build;
    } const points[] = {
        {"bad_filter_format_nd", [this]() {
             NodeConfig cfg = MakeDfmCfg("dfm_no_fusion_bad_filter", DT_FLOAT16, false);
             TensorInfo badFilter(DT_FLOAT16, FORMAT_ND, {1, 16, 3, 3}, "dfm_no_fusion_bad_filter_filter");
             badFilter.SetDesc(BuildTensorDesc(DT_FLOAT16, FORMAT_ND, {1, 16, 3, 3}, FORMAT_ND, {1, 16, 3, 3}));
             cfg.inputs[1] = badFilter;
             TestGraph builder("dfm_no_fusion_bad_filter");
             builder.SetSocAscend950().AddNode(cfg, {0, 1, 2}).SetOutput("dfm_no_fusion_bad_filter").Build();
             return builder.Build();
         }},
        {"x_not_4d", [this]() {
             NodeConfig cfg = MakeDfmCfg("dfm_no_fusion_x_not_4d", DT_FLOAT16, false);
             TensorInfo badX(DT_FLOAT16, FORMAT_NCHW, {1, 16, 48}, "dfm_no_fusion_x_not_4d_x");
             badX.SetDesc(BuildTensorDesc(DT_FLOAT16, FORMAT_NCHW, {1, 16, 48}, FORMAT_NCHW, {1, 16, 48}));
             cfg.inputs[0] = badX;
             TestGraph builder("dfm_no_fusion_x_not_4d");
             builder.SetSocAscend950().AddNode(cfg, {0, 1, 2}).SetOutput("dfm_no_fusion_x_not_4d").Build();
             return builder.Build();
         }},
        {"output_not_4d", [this]() {
             NodeConfig cfg = MakeDfmCfg("dfm_no_fusion_output_not_4d", DT_FLOAT16, false);
             TensorInfo badOut(DT_FLOAT16, FORMAT_NCHW, {1, 1, 48}, "y");
             badOut.SetDesc(BuildTensorDesc(DT_FLOAT16, FORMAT_NCHW, {1, 1, 48}, FORMAT_NCHW, {1, 1, 48}));
             cfg.outputs[0] = badOut;
             TestGraph builder("dfm_no_fusion_output_not_4d");
             builder.SetSocAscend950().AddNode(cfg, {0, 1, 2}).SetOutput("dfm_no_fusion_output_not_4d").Build();
             return builder.Build();
         }},
    };

    for (const auto &p : points) {
        SCOPED_TRACE(p.pointName);
        auto graph = p.build();
        EXPECT_TRUE(GraphChecker::HasNode(graph, DFM_CONV2D.GetString()));
        TestTotalPass(std::string("dfm_no_fusion_") + p.pointName, graph, GRAPH_NOT_CHANGED);
        EXPECT_TRUE(GraphChecker::HasNode(graph, DFM_CONV2D.GetString()));
        EXPECT_FALSE(GraphChecker::HasNode(graph, "Conv2D"));
    }
}

// ==========================================================================================
// attr/desc 迁移：strides H/W=ksize、pads=0、dilations=1、offset_x(DAV_3510)=0
// ==========================================================================================
TEST_F(DeformableConv2dFusionPassTest, dfm_conv2d_attr_and_desc)
{
    auto buildAndCheck = [this](bool dav3510, std::function<void(GNode&)> verify) {
        std::string name = std::string("dfm_attr_") + (dav3510 ? "dav3510" : "non_dav3510");
        auto graph = BuildSingleDfmGraph(name, dav3510, DT_FLOAT16, true, FORMAT_NCHW);
        TestTotalPass(name, graph, SUCCESS);
        GNode conv2d = GetFirstNodeByType(graph, "Conv2D");
        verify(conv2d);
    };

    // strides 的 H/W 维 = ksize(3,3)；pads=0；dilations=1
    buildAndCheck(true, [](GNode &fused) {
        std::vector<int64_t> strides;
        ASSERT_EQ(fused.GetAttr(AscendString("strides"), strides), GRAPH_SUCCESS);
        EXPECT_EQ(strides, (std::vector<int64_t>{1, 1, 3, 3})); // NCHW: H=2, W=3
    });
    buildAndCheck(true, [](GNode &fused) {
        std::vector<int64_t> pads;
        ASSERT_EQ(fused.GetAttr(AscendString("pads"), pads), GRAPH_SUCCESS);
        EXPECT_EQ(pads, (std::vector<int64_t>{0, 0, 0, 0}));
    });
    buildAndCheck(true, [](GNode &fused) {
        std::vector<int64_t> dilations;
        ASSERT_EQ(fused.GetAttr(AscendString("dilations"), dilations), GRAPH_SUCCESS);
        EXPECT_EQ(dilations, (std::vector<int64_t>{1, 1, 1, 1}));
    });
    // DAV_3510 设 offset_x=0；非 DAV_3510 不设（无 attr）
    buildAndCheck(true, [](GNode &fused) {
        int64_t offsetX = -1;
        ASSERT_EQ(fused.GetAttr(AscendString("offset_x"), offsetX), GRAPH_SUCCESS);
        EXPECT_EQ(offsetX, int64_t{0});
    });
    buildAndCheck(false, [](GNode &fused) {
        int64_t offsetX = -1;
        EXPECT_NE(fused.GetAttr(AscendString("offset_x"), offsetX), GRAPH_SUCCESS);
    });
    // groups/data_format 透传
    buildAndCheck(true, [](GNode &fused) {
        int64_t groups = 0;
        ASSERT_EQ(fused.GetAttr(AscendString("groups"), groups), GRAPH_SUCCESS);
        EXPECT_EQ(groups, int64_t{1});
        AscendString dataFormat;
        ASSERT_EQ(fused.GetAttr(AscendString("data_format"), dataFormat), GRAPH_SUCCESS);
        EXPECT_STREQ(dataFormat.GetString(), "NCHW");
    });
    // desc 透传：filter dtype/format；output dtype
    buildAndCheck(true, [](GNode &fused) {
        TensorDesc filterDesc;
        ASSERT_EQ(fused.GetInputDesc(1, filterDesc), GRAPH_SUCCESS);
        EXPECT_EQ(filterDesc.GetDataType(), DT_FLOAT16);
        TensorDesc outDesc;
        ASSERT_EQ(fused.GetOutputDesc(0, outDesc), GRAPH_SUCCESS);
        EXPECT_EQ(outDesc.GetDataType(), DT_FLOAT16);
    });
    // bias 存在性
    buildAndCheck(true, [](GNode &fused) {
        EXPECT_EQ(fused.GetInputsSize(), size_t{3});
    });
}

// ==========================================================================================
// 拓扑：多节点 / 下游保持 / 空匹配 / 可重入
// ==========================================================================================
TEST_F(DeformableConv2dFusionPassTest, dfm_conv2d_graph_topology)
{
    struct {
        const char *pointName;
        std::function<void(DeformableConv2dFusionPassTest&)> run;
    } const points[] = {
        {"multi_dfm_same_graph", [](DeformableConv2dFusionPassTest &self) {
             auto cfg1 = self.MakeDfmCfg("dfm_1", DT_FLOAT16, false);
             auto cfg2 = self.MakeDfmCfg("dfm_2", DT_FLOAT16, false);
             auto graph = TestGraph("g").SetSocAscend950()
                 .AddNode(cfg1, {0, 1, 2}).AddNode(cfg2, {0, 1, 2})
                 .SetOutput("dfm_1").SetOutput("dfm_2").Build();
             self.TestTotalPass("dfm_topo_multi_same", graph, SUCCESS);
             EXPECT_EQ(GraphChecker::CountNodes(graph, "DeformableOffsets"), 2);
             EXPECT_EQ(GraphChecker::CountNodes(graph, "Conv2D"), 2);
         }},
        {"downstream_relu_preserved", [](DeformableConv2dFusionPassTest &self) {
             auto cfg = self.MakeDfmCfg("dfm", DT_FLOAT16, false);
             auto graph = TestGraph("g").SetSocAscend950()
                 .AddNode(cfg, {0, 1, 2})
                 .AddRelu(ReluConfig::Basic("relu", DT_FLOAT16))
                 .Connect("dfm", 0, "relu", 0)
                 .SetOutput("relu").Build();
             self.TestTotalPass("dfm_topo_downstream", graph, SUCCESS);
             EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
         }},
        {"graph_without_dfm", [](DeformableConv2dFusionPassTest &) {
             auto graph = TestGraph("g").SetSocAscend950()
                 .AddRelu(ReluConfig::Basic("relu", DT_FLOAT16), true)
                 .SetOutput("relu").Build();
             CustomPassContext passContext;
             passContext.SetPassName("dfm_topo_no_match");
             DeformableConv2dFusionPass pass({DFM_CONV2D});
             EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
             EXPECT_FALSE(GraphChecker::HasNode(graph, "Conv2D"));
         }},
        {"reentrant_init_member", [](DeformableConv2dFusionPassTest &self) {
             auto graph1 = self.BuildSingleDfmGraph("dfm_reentrant_1", true, DT_FLOAT16, true);
             self.TestTotalPass("dfm_reentrant_1", graph1, SUCCESS);
             auto graph2 = self.BuildSingleDfmGraph("dfm_reentrant_2", true, DT_FLOAT16, false);
             self.TestTotalPass("dfm_reentrant_2", graph2, SUCCESS);
             EXPECT_EQ(GraphChecker::CountNodes(graph1, "Conv2D"), 1);
             EXPECT_EQ(GraphChecker::CountNodes(graph2, "Conv2D"), 1);
         }},
    };

    for (const auto &p : points) {
        SCOPED_TRACE(p.pointName);
        p.run(*this);
    }
}

#endif
