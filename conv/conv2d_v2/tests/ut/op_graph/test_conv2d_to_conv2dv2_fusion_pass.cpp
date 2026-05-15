/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../../common/op_graph/fusion_pass/conv_fusion_base_pass.h"
#include "../../../op_graph/fusion_pass/conv2d_to_conv2dv2_fusion_pass.h"

using namespace ge;
using namespace es;
using namespace fe;
using namespace Ops;
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace test_conv_fusion_framework;

#define CONV_DEBUG false

class Conv2dToConv2dV2FusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "Conv2dToConv2dV2FusionPassTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "Conv2dToConv2dV2FusionPassTest TearDown" << std::endl;
    }

    void TestTotalPass(std::string passName, GraphPtr &graph, Status expcetRes)
    {
        CustomPassContext passContext;
        passContext.SetPassName(passName.c_str());
        Conv2dToConv2dV2FusionPass pass({AscendString("Conv2D")});

        if (CONV_DEBUG) {
            std::string dumpName = passName + "_before";
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString(dumpName.c_str()));
        }
        auto res = pass.Run(graph, passContext);
        if (CONV_DEBUG) {
            std::string dumpName = passName + "_after";
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString(dumpName.c_str()));
        }
        EXPECT_EQ(res, expcetRes);
        if (expcetRes == SUCCESS) {
            EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2DV2"));
        }
    }
};

// DAV_3510 + FP16 no bias -> Conv2DV2
TEST_F(Conv2dToConv2dV2FusionPassTest, conv2d_to_conv2dv2_fusion_success_dav3510_fp16)
{
    TestGraph testGraphBuilder("conv2d_to_conv2dv2_fusion_success_dav3510_fp16");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
        .SetOutput("Conv2D")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));

    TestTotalPass("conv2d_to_conv2dv2_fusion_success_dav3510_fp16", graph, SUCCESS);
}

// DAV_3510 + FP16 with bias -> Conv2DV2
TEST_F(Conv2dToConv2dV2FusionPassTest, conv2d_to_conv2dv2_fusion_success_dav3510_fp16_bias)
{
    TestGraph testGraphBuilder("conv2d_to_conv2dv2_fusion_success_dav3510_fp16_bias");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16).WithBias(DT_FLOAT16))
        .SetOutput("Conv2D")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));

    TestTotalPass("conv2d_to_conv2dv2_fusion_success_dav3510_fp16_bias", graph, SUCCESS);
}

// DAV_3510 + FP32 no bias -> Conv2DV2
TEST_F(Conv2dToConv2dV2FusionPassTest, conv2d_to_conv2dv2_fusion_success_dav3510_fp32)
{
    TestGraph testGraphBuilder("conv2d_to_conv2dv2_fusion_success_dav3510_fp32");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT, DT_FLOAT))
        .SetOutput("Conv2D")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));

    TestTotalPass("conv2d_to_conv2dv2_fusion_success_dav3510_fp32", graph, SUCCESS);
}

// DAV_3510 + BF16 no bias -> Conv2DV2
TEST_F(Conv2dToConv2dV2FusionPassTest, conv2d_to_conv2dv2_fusion_success_dav3510_bf16)
{
    TestGraph testGraphBuilder("conv2d_to_conv2dv2_fusion_success_dav3510_bf16");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_BF16, DT_BF16))
        .SetOutput("Conv2D")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));

    TestTotalPass("conv2d_to_conv2dv2_fusion_success_dav3510_bf16", graph, SUCCESS);
}

// DAV_5102 + FP16 no bias -> Conv2DV2
TEST_F(Conv2dToConv2dV2FusionPassTest, conv2d_to_conv2dv2_fusion_success_dav5102_fp16)
{
    TestGraph testGraphBuilder("conv2d_to_conv2dv2_fusion_success_dav5102_fp16");

    auto graph = testGraphBuilder.SetSocMC62CM12A()
        .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
        .SetOutput("Conv2D")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));

    TestTotalPass("conv2d_to_conv2dv2_fusion_success_dav5102_fp16", graph, SUCCESS);
}

// DAV_5102 + FP16 with bias -> Conv2DV2
TEST_F(Conv2dToConv2dV2FusionPassTest, conv2d_to_conv2dv2_fusion_success_dav5102_fp16_bias)
{
    TestGraph testGraphBuilder("conv2d_to_conv2dv2_fusion_success_dav5102_fp16_bias");

    auto graph = testGraphBuilder.SetSocMC62CM12A()
        .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16).WithBias(DT_FLOAT16))
        .SetOutput("Conv2D")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));

    TestTotalPass("conv2d_to_conv2dv2_fusion_success_dav5102_fp16_bias", graph, SUCCESS);
}

// DAV_3510 + unsupported dtype (INT8) -> no fusion
TEST_F(Conv2dToConv2dV2FusionPassTest, conv2d_to_conv2dv2_no_fusion_unsupported_dtype)
{
    TestGraph testGraphBuilder("conv2d_to_conv2dv2_no_fusion_unsupported_dtype");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_INT8, DT_INT32))
        .SetOutput("Conv2D")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));

    TestTotalPass("conv2d_to_conv2dv2_no_fusion_unsupported_dtype", graph, GRAPH_NOT_CHANGED);
}

// DAV_3510 + FP16 with unsupported bias dtype -> no fusion
TEST_F(Conv2dToConv2dV2FusionPassTest, conv2d_to_conv2dv2_no_fusion_bad_bias_dtype)
{
    TestGraph testGraphBuilder("conv2d_to_conv2dv2_no_fusion_bad_bias_dtype");

    auto graph = testGraphBuilder.SetSocAscend950()
        .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16).WithBias(DT_INT32))
        .SetOutput("Conv2D")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2D"));

    TestTotalPass("conv2d_to_conv2dv2_no_fusion_bad_bias_dtype", graph, GRAPH_NOT_CHANGED);
}