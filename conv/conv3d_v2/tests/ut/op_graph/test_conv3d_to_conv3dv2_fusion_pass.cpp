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
#include "../../../op_graph/fusion_pass/conv3d_to_conv3dv2_fusion_pass.h"

using namespace ge;
using namespace es;
using namespace fe;
using namespace Ops;
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace test_conv_fusion_framework;

#define CONV_DEBUG false

class Conv3dToConv3dV2FusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "Conv3dToConv3dV2FusionPassTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "Conv3dToConv3dV2FusionPassTest TearDown" << std::endl;
    }

    void SetSocRaw(const std::string &socName, const std::map<std::string, std::vector<std::string>> &intrinsicDtypeMap)
    {
        PlatformInfo platformInfo;
        platformInfo.str_info.short_soc_version = socName;
        OptionalInfo optionalInfo;
        optionalInfo.soc_version = socName;
        for (const auto &[k, v] : intrinsicDtypeMap) {
            platformInfo.ai_core_intrinsic_dtype_map[k] = v;
        }
        PlatformInfoManager::Instance().platform_info_map_[socName] = platformInfo;
        PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    }

    void SetSocArch35()
    {
        SetSocRaw("Ascend950", {{"Intrinsic_data_move_out2l1_dn2nz", {"bfloat16"}}});
    }

    void SetSocNonArch35()
    {
        SetSocRaw("Ascend910B4", {{"Intrinsic_fix_pipe_l0c2out", {"bfloat16"}}});
    }

    void SetSocReject310B1()
    {
        SetSocRaw("Ascend310B1", {
            {"Intrinsic_fix_pipe_l0c2out", {"bfloat16"}},
            {"Intrinsic_fix_pipe_l0c2ub", {"bfloat16"}}
        });
    }

    // Conv3DConfig::Basic hardcodes output to DT_INT32; override to match input dtype.
    void FixOutputDtype(TestGraph &testGraphBuilder, const std::string &nodeName, DataType dtype)
    {
        testGraphBuilder.UpdateNodeOutputDesc(nodeName, OUTPUT_INDEX, dtype, Format::FORMAT_NCDHW);
    }

    void TestTotalPass(std::string passName, GraphPtr &graph, Status expcetRes)
    {
        CustomPassContext passContext;
        passContext.SetPassName(passName.c_str());
        Conv3dToConv3dV2FusionPass pass({AscendString("Conv3D")});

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
            EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3DV2"));
        }
    }
};

// ============================================================
// arch35 (DAV_3510 / Ascend950) tests
// ============================================================

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_success_dav3510_fp16)
{
    SetSocArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_success_dav3510_fp16");

    auto graph = testGraphBuilder
        .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_FLOAT16, FORMAT_NCDHW))
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_FLOAT16);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_success_dav3510_fp16", graph, SUCCESS);
}

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_success_dav3510_fp16_bias)
{
    SetSocArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_success_dav3510_fp16_bias");

    auto graph = testGraphBuilder
        .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_FLOAT16, FORMAT_NCDHW).WithBias(DT_FLOAT16))
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_FLOAT16);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_success_dav3510_fp16_bias", graph, SUCCESS);
}

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_success_dav3510_fp32)
{
    SetSocArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_success_dav3510_fp32");

    auto graph = testGraphBuilder
        .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_FLOAT, FORMAT_NCDHW))
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_FLOAT);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_success_dav3510_fp32", graph, SUCCESS);
}

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_success_dav3510_bf16)
{
    SetSocArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_success_dav3510_bf16");

    auto graph = testGraphBuilder
        .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_BF16, FORMAT_NCDHW))
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_BF16);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_success_dav3510_bf16", graph, SUCCESS);
}

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_success_dav3510_hf8)
{
    SetSocArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_success_dav3510_hf8");

    auto graph = testGraphBuilder
        .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_HIFLOAT8, FORMAT_NCDHW))
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_HIFLOAT8);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_success_dav3510_hf8", graph, SUCCESS);
}

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_success_dav3510_hf8_bias)
{
    SetSocArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_success_dav3510_hf8_bias");

    auto graph = testGraphBuilder
        .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_HIFLOAT8, FORMAT_NCDHW).WithBias(DT_FLOAT))
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_HIFLOAT8);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_success_dav3510_hf8_bias", graph, SUCCESS);
}

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_no_fusion_unsupported_dtype)
{
    SetSocArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_no_fusion_unsupported_dtype");

    auto graph = testGraphBuilder
        .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_INT8, FORMAT_NCDHW))
        .SetOutput("Conv3D")
        .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_no_fusion_unsupported_dtype", graph, GRAPH_NOT_CHANGED);
}

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_no_fusion_bad_bias_dtype)
{
    SetSocArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_no_fusion_bad_bias_dtype");

    auto graph = testGraphBuilder
        .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_FLOAT16, FORMAT_NCDHW).WithBias(DT_INT32))
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_FLOAT16);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_no_fusion_bad_bias_dtype", graph, GRAPH_NOT_CHANGED);
}

// ============================================================
// non-arch35 (capability-based, l0c2out && !l0c2ub) tests
// ============================================================

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_success_nonarch35_fp32)
{
    SetSocNonArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_success_nonarch35_fp32");

    auto graph = testGraphBuilder
        .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_FLOAT))
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_FLOAT);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_success_nonarch35_fp32", graph, SUCCESS);
}

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_success_nonarch35_fp16_bias)
{
    SetSocNonArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_success_nonarch35_fp16_bias");

    auto graph = testGraphBuilder
        .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_FLOAT16).WithBias(DT_FLOAT16))
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_FLOAT16);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_success_nonarch35_fp16_bias", graph, SUCCESS);
}

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_success_nonarch35_bf16_bias)
{
    SetSocNonArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_success_nonarch35_bf16_bias");

    auto graph = testGraphBuilder
        .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_BF16).WithBias(DT_FLOAT))
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_BF16);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_success_nonarch35_bf16_bias", graph, SUCCESS);
}

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_reject_soc_unsupported)
{
    SetSocReject310B1();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_reject_soc_unsupported");

    auto graph = testGraphBuilder
        .AddConv3D(Conv3DConfig::Basic("Conv3D", DT_FLOAT16))
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_FLOAT16);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_reject_soc_unsupported", graph, GRAPH_NOT_CHANGED);
}

// ============================================================
// Re-entrancy / InitMember coverage
// ============================================================

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_reentrant_two_graphs)
{
    SetSocArch35();

    TestGraph testGraphBuilder1("conv3d_to_conv3dv2_reentrant_1");
    auto graph1 = testGraphBuilder1
        .AddConv3D(Conv3DConfig::Basic("Conv3D_1", DT_FLOAT16, FORMAT_NCDHW))
        .SetOutput("Conv3D_1")
        .Build();
    FixOutputDtype(testGraphBuilder1, "Conv3D_1", DT_FLOAT16);
    EXPECT_TRUE(GraphChecker::HasNode(graph1, "Conv3D"));

    TestGraph testGraphBuilder2("conv3d_to_conv3dv2_reentrant_2");
    auto graph2 = testGraphBuilder2
        .AddConv3D(Conv3DConfig::Basic("Conv3D_2", DT_INT8, FORMAT_NCDHW))
        .SetOutput("Conv3D_2")
        .Build();
    EXPECT_TRUE(GraphChecker::HasNode(graph2, "Conv3D"));

    CustomPassContext passContext1;
    passContext1.SetPassName("conv3d_to_conv3dv2_reentrant_1");
    Conv3dToConv3dV2FusionPass pass1({AscendString("Conv3D")});
    auto res1 = pass1.Run(graph1, passContext1);
    EXPECT_EQ(res1, SUCCESS);
    EXPECT_TRUE(GraphChecker::HasNode(graph1, "Conv3DV2"));

    CustomPassContext passContext2;
    passContext2.SetPassName("conv3d_to_conv3dv2_reentrant_2");
    Conv3dToConv3dV2FusionPass pass2({AscendString("Conv3D")});
    auto res2 = pass2.Run(graph2, passContext2);
    EXPECT_EQ(res2, GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph2, "Conv3DV2"));
    EXPECT_TRUE(GraphChecker::HasNode(graph2, "Conv3D"));
}

// ============================================================
// arch35: additional coverage for groups and hf32 from canndev
// ============================================================

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_success_dav3510_groups2)
{
    SetSocArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_success_dav3510_groups2");

    auto config = Conv3DConfig::Basic("Conv3D", DT_FLOAT16, FORMAT_NCDHW);
    config.SetAttr("groups", int64_t(2));
    auto graph = testGraphBuilder
        .AddConv3D(config)
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_FLOAT16);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_success_dav3510_groups2", graph, SUCCESS);
}

TEST_F(Conv3dToConv3dV2FusionPassTest, conv3d_to_conv3dv2_success_dav3510_hf32)
{
    SetSocArch35();
    TestGraph testGraphBuilder("conv3d_to_conv3dv2_success_dav3510_hf32");

    auto config = Conv3DConfig::Basic("Conv3D", DT_FLOAT, FORMAT_NCDHW);
    config.SetAttr("_op_impl_mode_enum", int64_t(0x40)); // enable_hf32
    auto graph = testGraphBuilder
        .AddConv3D(config)
        .SetOutput("Conv3D")
        .Build();
    FixOutputDtype(testGraphBuilder, "Conv3D", DT_FLOAT);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv3D"));
    TestTotalPass("conv3d_to_conv3dv2_success_dav3510_hf32", graph, SUCCESS);
}