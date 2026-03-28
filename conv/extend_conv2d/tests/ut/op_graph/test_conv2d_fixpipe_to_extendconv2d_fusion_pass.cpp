/*
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/conv2d_fixpipe_to_extendconv2d_fusion_pass.h"

using namespace ge;
using namespace es;
using namespace fe;
using namespace ops;
using namespace conv_fusion_utils_pass;
using namespace test_conv_fusion_framework;

#define CONV_DEBUG false

class Conv2DFixPipeToExtendConv2DFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "Conv2DFixPipeToExtendConv2DFusionPassTest SetUp" << std::endl;
    }

    static void TearDownTestCase() {
        std::cout << "Conv2DFixPipeToExtendConv2DFusionPassTest TearDown" << std::endl;
    }

    void TestTotalPass(std::string passName, GraphPtr &graph, Status expcetRes) {
        if (CONV_DEBUG) {
            std::string dumpName = passName + "_before";
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString(dumpName.c_str()));
        }
        CustomPassContext passContex;
        passContex.SetPassName(passName.c_str());
        Conv2DFixPipeToExtendConv2DFusionPass pass;
        auto res = pass.Run(graph, passContex);
        if (CONV_DEBUG) {
            std::string dumpName = passName + "_after";
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString(dumpName.c_str()));
        }
        EXPECT_EQ(res, expcetRes);
        if (expcetRes == SUCCESS) {
            EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
        }
    }

    void TestConvFixpipeFusion(TestGraph &testGraphBuilder, std::string passName, GraphPtr &graph) {
        if (CONV_DEBUG) {
            std::string dumpName = passName + "_before";
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString(dumpName.c_str()));
        }
        CustomPassContext passContex;
        passContex.SetPassName(passName.c_str());
        Conv2DFixPipeToExtendConv2DFusionPass pass;
        GNode convNode = testGraphBuilder.GetNode("Conv2D");
        ConvFusionUtilsPass::GetConvDescInfo(convNode, pass.convDescInfo);
        auto boundary = pass.ConstructBoundary(convNode);
        auto replacement = pass.Replacement(convNode);
        auto res = SubgraphRewriter::Replace(*boundary, *replacement);
        if (CONV_DEBUG) {
            std::string dumpName = passName + "_after";
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString(dumpName.c_str()));
        }
        EXPECT_EQ(res, SUCCESS);
        EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
    }

    void TestFixpipeTrans(TestGraph &testGraphBuilder, std::string passName, GraphPtr &graph) {
        if (CONV_DEBUG) {
            std::string dumpName = passName + "_before";
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString(dumpName.c_str()));
        }
        CustomPassContext passContex;
        passContex.SetPassName(passName.c_str());
        Conv2DFixPipeToExtendConv2DFusionPass pass;
        GNode convNode = testGraphBuilder.GetNode("Conv2D");
        ConvFusionUtilsPass::GetConvDescInfo(convNode, pass.convDescInfo);
        auto res = pass.FixpipeFusionImpl(graph, convNode, passContex);
        if (CONV_DEBUG) {
            std::string dumpName = passName + "_after";
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString(dumpName.c_str()));
        }
        EXPECT_EQ(res, true);
        EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));
    }

};

// Conv2D + Dequant -> ExtendConv2D
TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_dequant_fusion_success)
{
    TestGraph testGraphBuilder("conv2d_dequant_fusion_success");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D"))
        .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
        .Connect("Conv2D", 0, "AscendDequant", 0)
        .SetOutput("AscendDequant")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));

    TestTotalPass("conv2d_dequant_fusion_success", graph, SUCCESS);
}

// Conv2D(has bias) + Dequant -> ExtendConv2D
TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_bias_dequant_fusion_success)
{
    TestGraph testGraphBuilder("conv2d_bias_dequant_fusion_success");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D").WithBias())
        .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
        .Connect("Conv2D", 0, "AscendDequant", 0)
        .SetOutput("AscendDequant")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));

    TestTotalPass("conv2d_bias_dequant_fusion_success", graph, SUCCESS);
}

// [FixPipe FusionImpl] Conv2D + Relu -> Conv2D + FixPipe
TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_relu_to_conv2d_fixpipe_fusion_success)
{
    TestGraph testGraphBuilder("conv2d_relu_test");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D"))
        .AddRelu(ReluConfig::Basic("Relu"))
        .Connect("Conv2D", 0, "Relu", 0)
        .SetOutput("Relu")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));

    TestFixpipeTrans(testGraphBuilder, "conv2d_relu_to_conv2d_fixpipe_fusion_success", graph);
}

// MC62CM12A [FixPipe FusionImpl] Conv2D + Relu -> Conv2D + FixPipe
TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_relu_to_conv2d_fixpipe_fusion_success_mc62cm12a)
{
    TestGraph testGraphBuilder("conv2d_relu_mc62cm12a_test");

    auto graph = testGraphBuilder.SetSocMC62CM12A()
        .AddConv2D(Conv2DConfig::Basic("Conv2D"))
        .AddRelu(ReluConfig::Basic("Relu"))
        .Connect("Conv2D", 0, "Relu", 0)
        .SetOutput("Relu")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));

    TestFixpipeTrans(testGraphBuilder, "conv2d_relu_to_conv2d_fixpipe_fusion_success_mc62cm12a", graph);
}

// Conv2D + Requant -> ExtendConv2D
TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_requant_fusion_success)
{
    TestGraph testGraphBuilder("conv2d_requant_fusion_success");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D"))
        .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant"))
        .Connect("Conv2D", 0, "AscendRequant", 0)
        .SetOutput("AscendRequant")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendRequant"));

    TestTotalPass("conv2d_requant_fusion_success", graph, SUCCESS);
}

// Conv2D + Dequant(1) + Requant(2) -> ExtendConv2D
TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_dequant_requant_fusion_success)
{
    TestGraph testGraphBuilder("conv2d_dequant_requant_fusion_success");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D"))
        .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
        .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant"))
        .Connect("Conv2D", 0, "AscendDequant", 0)
        .Connect("Conv2D", 0, "AscendRequant", 0)
        .SetOutput("AscendDequant")
        .SetOutput("AscendRequant")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendRequant"));

    TestTotalPass("conv2d_dequant_requant_fusion_success", graph, SUCCESS);
}

// Conv2D(NHWC) + Dequant -> ExtendConv2D
TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_dequant_fusion_success_nhwc)
{
    TestGraph testGraphBuilder("conv2d_dequant_fusion_success_nhwc");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, FORMAT_NHWC))
        .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NHWC))
        .Connect("Conv2D", 0, "AscendDequant", 0)
        .SetOutput("AscendDequant")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));

    TestTotalPass("conv2d_dequant_fusion_success_nhwc", graph, SUCCESS);
}

// Conv2D(NHWC) + Requant -> ExtendConv2D
TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_requant_fusion_success_nhwc)
{
    TestGraph testGraphBuilder("conv2d_requant_fusion_success_nhwc");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, FORMAT_NHWC))
        .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant", FORMAT_NHWC))
        .Connect("Conv2D", 0, "AscendRequant", 0)
        .SetOutput("AscendRequant")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendRequant"));

    TestTotalPass("conv2d_requant_fusion_success_nhwc", graph, SUCCESS); 
}

// Conv2D(NHWC) + Dequant(1) + Requant(2) -> ExtendConv2D
TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_dequant_requant_fusion_success_nhwc)
{
    TestGraph testGraphBuilder("conv2d_dequant_requant_fusion_success_nhwc");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, FORMAT_NHWC))
        .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NHWC))
        .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant", FORMAT_NHWC))
        .Connect("Conv2D", 0, "AscendDequant", 0)
        .Connect("Conv2D", 0, "AscendRequant", 0)
        .SetOutput("AscendDequant")
        .SetOutput("AscendRequant")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendRequant"));

    TestTotalPass("conv2d_dequant_requant_fusion_success_nhwc", graph, SUCCESS);
}

// [FixPipe FusionImpl] Conv2D + Dequant(1) + Requant(2) + Relu(3) -> Conv2D + FixPipe x 3, not happen in ATC
TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_multi_3_output_to_fixpipe_fusion_success)
{
    TestGraph testGraphBuilder("conv2d_multi_3_output_nhwc_test");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D"))
        .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"))
        .AddAscendRequant(AscendRequantConfig::Basic("AscendRequant"))
        .AddRelu(ReluConfig::Basic("Relu"))
        .Connect("Conv2D", 0, "AscendDequant", 0)
        .Connect("Conv2D", 0, "AscendRequant", 0)
        .Connect("Conv2D", 0, "Relu", 0)
        .SetOutput("AscendDequant")
        .SetOutput("AscendRequant")
        .SetOutput("Relu")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendRequant"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));

    TestFixpipeTrans(testGraphBuilder, "conv2d_multi_3_output_to_fixpipe_fusion_success", graph);
}

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_dequant_relu_to_conv2d_fixpipe_relu_fusion_success_nchw)
// {
//     TestGraph testGraphBuilder("conv2d_dequant_relu_nchw_test");

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddAscendDequant(AscendDequantConfig::Basic())
//         .AddRelu(ReluConfig::Basic())
//         .Connect("Conv2D", 0, "AscendDequant", 0)
//         .Connect("AscendDequant", 0, "Relu", 0)
//         .SetOutput("Relu")
//         .Build();

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));

//     TestTotalPass("conv2d_dequant_relu_nchw_test", graph, SUCCESS);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_dequant_quant_to_conv2d_fixpipe_quant_fusion_success_nchw)
// {
//     TestGraph testGraphBuilder("conv2d_dequant_quant_nchw_test");

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddAscendDequant(AscendDequantConfig::Basic())
//         .AddAscendQuant(AscendQuantConfig::Basic())
//         .Connect("Conv2D", 0, "AscendDequant", 0)
//         .Connect("AscendDequant", 0, "AscendQuant", 0)
//         .SetOutput("AscendQuant")
//         .Build();

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendQuant"));

//     TestTotalPass("conv2d_dequant_quant_nchw_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_relu_quant_to_conv2d_fixpipe_fusion_success_nchw)
// {
//     TestGraph testGraphBuilder("conv2d_relu_quant_nchw_test");

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddRelu(ReluConfig::Basic())
//         .AddAscendQuant(AscendQuantConfig::Basic())
//         .Connect("Conv2D", 0, "Relu", 0)
//         .Connect("Relu", 0, "AscendQuant", 0)
//         .SetOutput("AscendQuant")
//         .Build();

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendQuant"));

//     TestTotalPass("conv2d_relu_quant_nchw_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_quant_relu_to_conv2d_fixpipe_fusion_success_nchw)
// {
//     TestGraph testGraphBuilder("conv2d_quant_relu_nchw_test");

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddAscendQuant(AscendQuantConfig::Basic())
//         .AddRelu(ReluConfig::Basic())
//         .Connect("Conv2D", 0, "AscendQuant", 0)
//         .Connect("AscendQuant", 0, "Relu", 0)
//         .SetOutput("Relu")
//         .Build();

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendQuant"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));

//     TestTotalPass("conv2d_quant_relu_nchw_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_relu_dequant_to_conv2d_fixpipe_fusion_success_nchw)
// {
//     TestGraph testGraphBuilder("conv2d_relu_dequant_nchw_test");

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddRelu(ReluConfig::Basic())
//         .AddAscendDequant(AscendDequantConfig::Basic())
//         .Connect("Conv2D", 0, "Relu", 0)
//         .Connect("Relu", 0, "AscendDequant", 0)
//         .SetOutput("AscendDequant")
//         .Build();

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));

//     TestTotalPass("conv2d_relu_dequant_nchw_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_dequant_relu_quant_to_conv2d_fixpipe_fusion_success_nchw)
// {
//     TestGraph testGraphBuilder("conv2d_dequant_relu_quant_nchw_test");

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddAscendDequant(AscendDequantConfig::Basic())
//         .AddRelu(ReluConfig::Basic())
//         .AddAscendQuant(AscendQuantConfig::Basic())
//         .Connect("Conv2D", 0, "AscendDequant", 0)
//         .Connect("AscendDequant", 0, "Relu", 0)
//         .Connect("Relu", 0, "AscendQuant", 0)
//         .SetOutput("AscendQuant")
//         .Build();

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendQuant"));

//     TestTotalPass("conv2d_dequant_relu_quant_nchw_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_out1_relu_quant_out2_to_conv2d_fixpipe_fusion_success_nchw)
// {
//     TestGraph testGraphBuilder("conv2d_out1_relu_quant_out2_nchw_test");

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddRelu(ReluConfig::Basic())
//         .AddAscendQuant(AscendQuantConfig::Basic())
//         .Connect("Conv2D", 0, "Relu", 0)
//         .Connect("Relu", 0, "AscendQuant", 0)
//         .SetOutput("Conv2D")
//         .SetOutput("AscendQuant")
//         .Build();

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendQuant"));

//     TestTotalPass("conv2d_out1_relu_quant_out2_nchw_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_relu_out1_quant_out2_to_conv2d_fixpipe_fusion_success_nchw)
// {
//     TestGraph testGraphBuilder("conv2d_relu_out1_quant_out2_nchw_test");

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddRelu(ReluConfig::Basic())
//         .AddAscendQuant(AscendQuantConfig::Basic())
//         .Connect("Conv2D", 0, "Relu", 0)
//         .Connect("Relu", 0, "AscendQuant", 0)
//         .SetOutput("Relu")
//         .SetOutput("AscendQuant")
//         .Build();

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendQuant"));

//     TestTotalPass("conv2d_relu_out1_quant_out2_nchw_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_dequant_out1_relu_quant_out2_to_conv2d_fixpipe_fusion_success_nchw)
// {
//     TestGraph testGraphBuilder("conv2d_dequant_out1_relu_quant_out2_nchw_test");

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddAscendDequant(AscendDequantConfig::Basic())
//         .AddRelu(ReluConfig::Basic())
//         .AddAscendQuant(AscendQuantConfig::Basic())
//         .Connect("Conv2D", 0, "AscendDequant", 0)
//         .Connect("AscendDequant", 0, "Relu", 0)
//         .Connect("Relu", 0, "AscendQuant", 0)
//         .SetOutput("AscendDequant")
//         .SetOutput("AscendQuant")
//         .Build();

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendQuant"));

//     TestTotalPass("conv2d_dequant_out1_relu_quant_out2_nchw_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, conv2d_dequant_relu_out1_quant_out2_to_conv2d_fixpipe_fusion_success_nchw)
// {
//     TestGraph testGraphBuilder("conv2d_dequant_relu_out1_quant_out2_nchw_test");

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddAscendDequant(AscendDequantConfig::Basic())
//         .AddRelu(ReluConfig::Basic())
//         .AddAscendQuant(AscendQuantConfig::Basic())
//         .Connect("Conv2D", 0, "AscendDequant", 0)
//         .Connect("AscendDequant", 0, "Relu", 0)
//         .Connect("Relu", 0, "AscendQuant", 0)
//         .SetOutput("Relu")
//         .SetOutput("AscendQuant")
//         .Build();

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendQuant"));

//     TestTotalPass("conv2d_dequant_relu_out1_quant_out2_nchw_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, fusion_success_single_out_nchw_int8)
// {
//     TestGraph testGraphBuilder("fusion_success_single_out_nchw_int8_test");

//     FixPipeConfig fixpipeConfig = FixPipeConfig::Basic();
//     fixpipeConfig.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddFixPipe(fixpipeConfig)
//         .Connect("Conv2D", 0, "FixPipe", 0)
//         .SetOutput("FixPipe")
//         .Build();

//     testGraphBuilder.UpdateNodeInputDesc("FixPipe", 0, DT_INT32, FORMAT_NCHW);
//     testGraphBuilder.UpdateNodeOutputDesc("FixPipe", 0, DT_INT8, FORMAT_NCHW);

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));

//     TestConvFixpipeFusion(testGraphBuilder, "fusion_success_single_out_nchw_int8_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, fusion_success_single_out_nchw_fp16)
// {
//     TestGraph testGraphBuilder("fusion_success_single_out_nchw_fp16_test");

//     FixPipeConfig fixpipeConfig = FixPipeConfig::Basic();
//     fixpipeConfig.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddFixPipe(fixpipeConfig)
//         .Connect("Conv2D", 0, "FixPipe", 0)
//         .SetOutput("FixPipe")
//         .Build();

//     testGraphBuilder.UpdateNodeInputDesc("FixPipe", 0, DT_INT32, FORMAT_NCHW);
//     testGraphBuilder.UpdateNodeOutputDesc("FixPipe", 0, DT_FLOAT16, FORMAT_NCHW);

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));

//     TestConvFixpipeFusion(testGraphBuilder, "fusion_success_single_out_nchw_fp16_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, fusion_success_single_out_nhwc_int8)
// {
//     TestGraph testGraphBuilder("fusion_success_single_out_nhwc_int8_test");

//     FixPipeConfig fixpipeConfig = FixPipeConfig::Basic();
//     fixpipeConfig.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddFixPipe(fixpipeConfig)
//         .Connect("Conv2D", 0, "FixPipe", 0)
//         .SetOutput("FixPipe")
//         .Build();

//     testGraphBuilder.UpdateNodeInputDesc("FixPipe", 0, DT_INT32, FORMAT_NHWC);
//     testGraphBuilder.UpdateNodeOutputDesc("FixPipe", 0, DT_INT8, FORMAT_NHWC);

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));

//     TestConvFixpipeFusion(testGraphBuilder, "fusion_success_single_out_nhwc_int8_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, fusion_success_single_out_nhwc_fp16)
// {
//     TestGraph testGraphBuilder("fusion_success_single_out_nhwc_fp16_test");

//     FixPipeConfig fixpipeConfig = FixPipeConfig::Basic();
//     fixpipeConfig.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddFixPipe(fixpipeConfig)
//         .Connect("Conv2D", 0, "FixPipe", 0)
//         .SetOutput("FixPipe")
//         .Build();

//     testGraphBuilder.UpdateNodeInputDesc("FixPipe", 0, DT_INT32, FORMAT_NHWC);
//     testGraphBuilder.UpdateNodeOutputDesc("FixPipe", 0, DT_FLOAT16, FORMAT_NHWC);

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));

//     TestConvFixpipeFusion(testGraphBuilder, "fusion_success_single_out_nhwc_fp16_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, fusion_success_fixp_other_out_int8)
// {
//     TestGraph testGraphBuilder("fusion_success_fixp_other_out_int8_test");

//     FixPipeConfig fixpipeConfig = FixPipeConfig::Basic();
//     fixpipeConfig.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddFixPipe(fixpipeConfig)
//         .AddAscendDequant(AscendDequantConfig::Basic())
//         .Connect("Conv2D", 0, "FixPipe", 0)
//         .Connect("Conv2D", 0, "AscendDequant", 0)
//         .SetOutput("FixPipe")
//         .SetOutput("AscendDequant")
//         .Build();

//     testGraphBuilder.UpdateNodeInputDesc("FixPipe", 0, DT_INT32, FORMAT_NCHW);
//     testGraphBuilder.UpdateNodeOutputDesc("FixPipe", 0, DT_INT8, FORMAT_NCHW);

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));

//     TestConvFixpipeFusion(testGraphBuilder, "fusion_success_fixp_other_out_int8_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, fusion_success_fixp_other_out_fp16)
// {
//     TestGraph testGraphBuilder("fusion_success_fixp_other_out_fp16_test");

//     FixPipeConfig fixpipeConfig = FixPipeConfig::Basic();
//     fixpipeConfig.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddFixPipe(fixpipeConfig)
//         .AddAscendDequant(AscendDequantConfig::Basic())
//         .Connect("Conv2D", 0, "FixPipe", 0)
//         .Connect("Conv2D", 0, "AscendDequant", 0)
//         .SetOutput("FixPipe")
//         .SetOutput("AscendDequant")
//         .Build();

//     testGraphBuilder.UpdateNodeInputDesc("FixPipe", 0, DT_INT32, FORMAT_NCHW);
//     testGraphBuilder.UpdateNodeOutputDesc("FixPipe", 0, DT_FLOAT16, FORMAT_NCHW);

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));

//     TestConvFixpipeFusion(testGraphBuilder, "fusion_success_fixp_other_out_fp16_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, fusion_success_other_fixp_out_int8)
// {
//     TestGraph testGraphBuilder("fusion_success_other_fixp_out_int8_test");

//     FixPipeConfig fixpipeConfig = FixPipeConfig::Basic();
//     fixpipeConfig.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddFixPipe(fixpipeConfig)
//         .AddAscendDequant(AscendDequantConfig::Basic())
//         .Connect("Conv2D", 0, "FixPipe", 0)
//         .Connect("Conv2D", 0, "AscendDequant", 0)
//         .SetOutput("AscendDequant")
//         .SetOutput("FixPipe")
//         .Build();

//     testGraphBuilder.UpdateNodeInputDesc("FixPipe", 0, DT_INT32, FORMAT_NCHW);
//     testGraphBuilder.UpdateNodeOutputDesc("FixPipe", 0, DT_INT8, FORMAT_NCHW);

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));

//     TestConvFixpipeFusion(testGraphBuilder, "fusion_success_other_fixp_out_int8_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, fusion_success_other_fixp_out_fp16)
// {
//     TestGraph testGraphBuilder("fusion_success_other_fixp_out_fp16_test");

//     FixPipeConfig fixpipeConfig = FixPipeConfig::Basic();
//     fixpipeConfig.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddFixPipe(fixpipeConfig)
//         .AddAscendDequant(AscendDequantConfig::Basic())
//         .Connect("Conv2D", 0, "FixPipe", 0)
//         .Connect("Conv2D", 0, "AscendDequant", 0)
//         .SetOutput("AscendDequant")
//         .SetOutput("FixPipe")
//         .Build();

//     testGraphBuilder.UpdateNodeInputDesc("FixPipe", 0, DT_INT32, FORMAT_NCHW);
//     testGraphBuilder.UpdateNodeOutputDesc("FixPipe", 0, DT_FLOAT16, FORMAT_NCHW);

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));

//     TestConvFixpipeFusion(testGraphBuilder, "fusion_success_other_fixp_out_fpfp16_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, fusion_success_fixp_fixp_out_int8_int8)
// {
//     TestGraph testGraphBuilder("fusion_success_fixp_fixp_out_int8_int8_test");

//     FixPipeConfig fixpipeConfig1 = FixPipeConfig::Basic();
//     fixpipeConfig1.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});

//     FixPipeConfig fixpipeConfig2 = FixPipeConfig::Basic();
//     fixpipeConfig2.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendRequant"});

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddFixPipe(fixpipeConfig1)
//         .AddFixPipe(fixpipeConfig2)
//         .Connect("Conv2D", 0, "FixPipe", 0)
//         .SetOutput("FixPipe")
//         .Build();

//     testGraphBuilder.UpdateNodeInputDesc("FixPipe", 0, DT_INT32, FORMAT_NCHW);
//     testGraphBuilder.UpdateNodeOutputDesc("FixPipe", 0, DT_INT8, FORMAT_NCHW);

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));

//     TestConvFixpipeFusion(testGraphBuilder, "fusion_success_fixp_fixp_out_int8_int8_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, fusion_success_fixp_fixp_out_int8_fp16)
// {
//     TestGraph testGraphBuilder("fusion_success_fixp_fixp_out_int8_fp16_test");

//     FixPipeConfig fixpipeConfig1 = FixPipeConfig::Basic();
//     fixpipeConfig1.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});

//     FixPipeConfig fixpipeConfig2 = FixPipeConfig::Basic();
//     fixpipeConfig2.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendRequant"});

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddFixPipe(fixpipeConfig1)
//         .AddFixPipe(fixpipeConfig2)
//         .Connect("Conv2D", 0, "FixPipe", 0)
//         .SetOutput("FixPipe")
//         .Build();

//     testGraphBuilder.UpdateNodeInputDesc("FixPipe", 0, DT_INT32, FORMAT_NCHW);
//     testGraphBuilder.UpdateNodeOutputDesc("FixPipe", 0, DT_INT8, FORMAT_NCHW);

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));

//     TestConvFixpipeFusion(testGraphBuilder, "fusion_success_fixp_fixp_out_int8_fp16_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, fusion_success_fixp_fixp_out_fp16_int8)
// {
//     TestGraph testGraphBuilder("fusion_success_fixp_fixp_out_fp16_int8_test");

//     FixPipeConfig fixpipeConfig1 = FixPipeConfig::Basic();
//     fixpipeConfig1.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});

//     FixPipeConfig fixpipeConfig2 = FixPipeConfig::Basic();
//     fixpipeConfig2.WithScale0(DT_UINT64, {1}).SetAttr("fusion_op_list", std::vector<std::string>{"AscendRequant"});

//     auto graph = testGraphBuilder.SetSocAscend950()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddFixPipe(fixpipeConfig1)
//         .AddFixPipe(fixpipeConfig2)
//         .Connect("Conv2D", 0, "FixPipe", 0)
//         .SetOutput("FixPipe")
//         .Build();

//     testGraphBuilder.UpdateNodeInputDesc("FixPipe", 0, DT_INT32, FORMAT_NCHW);
//     testGraphBuilder.UpdateNodeOutputDesc("FixPipe", 0, DT_FLOAT16, FORMAT_NCHW);

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "FixPipe"));

//     TestConvFixpipeFusion(testGraphBuilder, "fusion_success_fixp_fixp_out_fp16_int8_test", graph);
// }

// TEST_F(Conv2DFixPipeToExtendConv2DFusionPassTest, print_graph_structure_test)
// {
//     TestGraph testGraphBuilder("print_graph_structure_test");

//     auto graph = testGraphBuilder.SetSocMC62CM12A()
//         .AddConv2D(Conv2DConfig::Basic())
//         .AddRelu(ReluConfig::Basic())
//         .Connect("Conv2D", 0, "Relu", 0)
//         .SetOutput("Relu")
//         .Build();

//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));
//     EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));

//     TestTotalPass("print_graph_structure_test", graph);
// }