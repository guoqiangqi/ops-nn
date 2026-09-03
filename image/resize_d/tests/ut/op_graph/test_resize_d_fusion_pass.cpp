/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "../../../op_graph/fusion_pass/resize_d_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace ops;

namespace {
constexpr int kTargetInputNum = 2;
constexpr int kResizeDInputNum = 1;
const std::string kRegbaseSoc = "Ascend950";
const std::string kRegbaseMcpSoc = "MC62CM12A";
const std::string kNonRegbaseSoc = "Ascend910_93";

struct ResizeDCaseParam {
    std::string mode = "linear";
    std::string dataFormat = "NCHW";
    std::string ctm = "half_pixel";
    DataType xDtype = DT_FLOAT;
    DataType yDtype = DT_FLOAT;
    Format xFormat = FORMAT_NCHW;
    std::vector<int64_t> xDims = {1, 1, 1, 2};
    std::vector<int64_t> yDims = {1, 1, 1, 3};
    std::vector<int64_t> sizes = {3};
    std::vector<float> scales = {1.5f};
    std::string soc = kRegbaseSoc;
    bool setModeAttr = true;
    bool setDataFormatAttr = true;
};

void SetPlatform(const std::string& socVersion)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = socVersion;
    optiCompilationInfo.soc_version = socVersion;
    fe::PlatformInfoManager::Instance().platform_info_map_[socVersion] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
}

std::shared_ptr<Graph> BuildResizeDGraph(const std::string& graphName, const ResizeDCaseParam& param)
{
    SetPlatform(param.soc);
    auto graphBuilder = es::EsGraphBuilder(graphName.c_str());
    auto x = graphBuilder.CreateInput(0, "x", param.xDtype, param.xFormat, param.xDims);

    auto y = es::ResizeD(x, param.sizes, param.scales, std::vector<int64_t>{1}, param.ctm.c_str(), -0.75, 0, 0.0,
                         param.mode.c_str(), "round_prefer_floor", param.dataFormat.c_str());
    GNode resizeDNode = *y.GetProducer();

    // Set input desc of resize_d node.
    TensorDesc xInputDesc;
    resizeDNode.GetInputDesc(0, xInputDesc);
    xInputDesc.SetDataType(param.xDtype);
    xInputDesc.SetFormat(param.xFormat);
    xInputDesc.SetOriginFormat(param.xFormat);
    xInputDesc.SetShape(Shape(param.xDims));
    xInputDesc.SetOriginShape(Shape(param.xDims));
    resizeDNode.UpdateInputDesc(0, xInputDesc);

    // Set output desc of resize_d node.
    TensorDesc yOutputDesc;
    resizeDNode.GetOutputDesc(0, yOutputDesc);
    yOutputDesc.SetDataType(param.yDtype);
    yOutputDesc.SetFormat(param.xFormat);
    yOutputDesc.SetOriginFormat(param.xFormat);
    yOutputDesc.SetShape(Shape(param.yDims));
    yOutputDesc.SetOriginShape(Shape(param.yDims));
    resizeDNode.UpdateOutputDesc(0, yOutputDesc);

    // The es builder omits default value attrs, set them explicitly as the real graph does.
    std::vector<int64_t> sizesValue = param.sizes;
    resizeDNode.SetAttr(AscendString("sizes"), sizesValue);
    std::vector<float> scalesValue = param.scales;
    resizeDNode.SetAttr(AscendString("scales"), scalesValue);
    AscendString ctmValue(param.ctm.c_str());
    resizeDNode.SetAttr(AscendString("coordinate_transformation_mode"), ctmValue);
    if (param.setModeAttr) {
        AscendString modeValue(param.mode.c_str());
        resizeDNode.SetAttr(AscendString("mode"), modeValue);
    }
    if (param.setDataFormatAttr) {
        AscendString dataFormatValue(param.dataFormat.c_str());
        resizeDNode.SetAttr(AscendString("data_format"), dataFormatValue);
    }

    return graphBuilder.BuildAndReset({y});
}

bool FindNodeByType(const std::shared_ptr<Graph>& graph, const std::string& opType, GNode& foundNode)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == opType.c_str()) {
            foundNode = node;
            return true;
        }
    }
    return false;
}

size_t CountNodeByType(const std::shared_ptr<Graph>& graph, const std::string& opType)
{
    size_t count = 0;
    for (auto& node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == opType.c_str()) {
            ++count;
        }
    }
    return count;
}
} // namespace

class ResizeDFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() { SetPlatform(kRegbaseSoc); }
};

TEST_F(ResizeDFusionPassTest, patternTest)
{
    ops::ResizeDFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_EQ(patterns.size(), 1);
}

TEST_F(ResizeDFusionPassTest, fusionLinearSuccess)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.xDims = {1, 1, 1, 2};
    param.yDims = {1, 1, 1, 3};
    param.sizes = {3};
    param.scales = {1.5f};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_linear_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode resizeLinearNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeLinear", resizeLinearNode));
    EXPECT_EQ(resizeLinearNode.GetInputsSize(), kTargetInputNum);

    // Squeeze and Unsqueeze are inserted for 4D input.
    GNode squeezeNode;
    ASSERT_TRUE(FindNodeByType(graph, "Squeeze", squeezeNode));
    GNode unsqueezeNode;
    ASSERT_TRUE(FindNodeByType(graph, "Unsqueeze", unsqueezeNode));

    // ResizeLinear output is 3D [N, C, W'].
    TensorDesc linearYDesc;
    resizeLinearNode.GetOutputDesc(0, linearYDesc);
    EXPECT_EQ(linearYDesc.GetShape().GetDims(), std::vector<int64_t>({1, 1, 3}));
    EXPECT_EQ(linearYDesc.GetDataType(), DT_FLOAT);

    // Unsqueeze output keeps the original y shape [N, C, 1, W'].
    TensorDesc yDesc;
    unsqueezeNode.GetOutputDesc(0, yDesc);
    EXPECT_EQ(yDesc.GetShape().GetDims(), param.yDims);
    EXPECT_EQ(yDesc.GetDataType(), DT_FLOAT);

    // Scales attr is converted to scale attr.
    float scale = 0.0f;
    resizeLinearNode.GetAttr("scale", scale);
    EXPECT_EQ(scale, 1.5f);

    // Attr not set means default value false when es builder omits default attrs.
    bool alignCorners = true;
    if (resizeLinearNode.GetAttr("align_corners", alignCorners) != SUCCESS) {
        alignCorners = false;
    }
    EXPECT_EQ(alignCorners, false);

    EXPECT_EQ(CountNodeByType(graph, "ResizeD"), 0);
}

TEST_F(ResizeDFusionPassTest, fusionLinearAlignCornersSuccess)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.ctm = "align_corners";
    param.xDims = {2, 4, 1, 8};
    param.yDims = {2, 4, 1, 16};
    param.sizes = {16};
    param.scales = {2.0f};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_linear_align_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode resizeLinearNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeLinear", resizeLinearNode));

    bool alignCorners = false;
    resizeLinearNode.GetAttr("align_corners", alignCorners);
    EXPECT_EQ(alignCorners, true);

    GNode unsqueezeNode;
    ASSERT_TRUE(FindNodeByType(graph, "Unsqueeze", unsqueezeNode));
    TensorDesc yDesc;
    unsqueezeNode.GetOutputDesc(0, yDesc);
    EXPECT_EQ(yDesc.GetShape().GetDims(), param.yDims);
}

TEST_F(ResizeDFusionPassTest, fusionLinearFp16Success)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.xDtype = DT_FLOAT16;
    param.yDtype = DT_FLOAT16;
    param.xDims = {1, 3, 1, 6};
    param.yDims = {1, 3, 1, 12};
    param.sizes = {12};
    param.scales = {2.0f};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_linear_fp16_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode resizeLinearNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeLinear", resizeLinearNode));
    TensorDesc linearYDesc;
    resizeLinearNode.GetOutputDesc(0, linearYDesc);
    EXPECT_EQ(linearYDesc.GetDataType(), DT_FLOAT16);
    EXPECT_EQ(linearYDesc.GetShape().GetDims(), std::vector<int64_t>({1, 3, 12}));
}

TEST_F(ResizeDFusionPassTest, fusionLinearUnknownRankSuccess)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.xDims = {-2};
    param.yDims = {-2};
    param.sizes = {3};
    param.scales = {1.5f};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_linear_unknown_rank_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode resizeLinearNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeLinear", resizeLinearNode));
    GNode squeezeNode;
    ASSERT_TRUE(FindNodeByType(graph, "Squeeze", squeezeNode));
    GNode unsqueezeNode;
    ASSERT_TRUE(FindNodeByType(graph, "Unsqueeze", unsqueezeNode));

    EXPECT_EQ(CountNodeByType(graph, "ResizeD"), 0);
}

TEST_F(ResizeDFusionPassTest, fusionCubicNchwSuccess)
{
    ResizeDCaseParam param;
    param.mode = "cubic";
    param.xDims = {1, 1, 2, 2};
    param.yDims = {1, 1, 3, 3};
    param.sizes = {3, 3};
    param.scales = {1.5f, 1.5f};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_cubic_nchw_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode bicubicNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeBicubicV2", bicubicNode));
    EXPECT_EQ(bicubicNode.GetInputsSize(), kTargetInputNum);

    // No transpose is inserted when data_format is NCHW.
    GNode unusedNode;
    EXPECT_FALSE(FindNodeByType(graph, "Transpose", unusedNode));

    TensorDesc yDesc;
    bicubicNode.GetOutputDesc(0, yDesc);
    EXPECT_EQ(yDesc.GetShape().GetDims(), param.yDims);
    EXPECT_EQ(yDesc.GetDataType(), DT_FLOAT);

    std::vector<float> scalesAttr;
    bicubicNode.GetAttr("scales", scalesAttr);
    EXPECT_EQ(scalesAttr, std::vector<float>({1.5f, 1.5f}));

    EXPECT_EQ(CountNodeByType(graph, "ResizeD"), 0);
}

TEST_F(ResizeDFusionPassTest, fusionCubicHwncSuccess)
{
    ResizeDCaseParam param;
    param.mode = "cubic";
    param.dataFormat = "HWNC";
    // x is logically [H, W, N, C] with desc format NCHW.
    param.xDims = {1, 1, 2, 2};
    param.yDims = {2, 2, 3, 3};
    param.sizes = {3, 3};
    param.scales = {1.5f, 1.5f};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_cubic_hwnc_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    // Transpose(perm=[2, 3, 0, 1]) is inserted before ResizeBicubicV2.
    GNode transposeNode;
    ASSERT_TRUE(FindNodeByType(graph, "Transpose", transposeNode));
    EXPECT_EQ(transposeNode.GetInputsSize(), kTargetInputNum);

    // Transpose output shape is [x[2], x[3], x[0], x[1]].
    TensorDesc transposeYDesc;
    transposeNode.GetOutputDesc(0, transposeYDesc);
    EXPECT_EQ(transposeYDesc.GetShape().GetDims(), std::vector<int64_t>({2, 2, 1, 1}));
    EXPECT_EQ(transposeYDesc.GetDataType(), DT_FLOAT);

    GNode bicubicNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeBicubicV2", bicubicNode));
    EXPECT_EQ(bicubicNode.GetInputsSize(), kTargetInputNum);

    TensorDesc yDesc;
    bicubicNode.GetOutputDesc(0, yDesc);
    EXPECT_EQ(yDesc.GetShape().GetDims(), param.yDims);

    EXPECT_EQ(CountNodeByType(graph, "ResizeD"), 0);
}

TEST_F(ResizeDFusionPassTest, fusionCubicBf16Success)
{
    ResizeDCaseParam param;
    param.mode = "cubic";
    param.xDtype = DT_BF16;
    param.yDtype = DT_BF16;
    param.xDims = {1, 2, 4, 4};
    param.yDims = {1, 2, 8, 8};
    param.sizes = {8, 8};
    param.scales = {2.0f, 2.0f};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_cubic_bf16_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode bicubicNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeBicubicV2", bicubicNode));
    TensorDesc yDesc;
    bicubicNode.GetOutputDesc(0, yDesc);
    EXPECT_EQ(yDesc.GetDataType(), DT_BF16);
    EXPECT_EQ(yDesc.GetShape().GetDims(), param.yDims);
}

TEST_F(ResizeDFusionPassTest, fusionCubicMcpPlatformSuccess)
{
    ResizeDCaseParam param;
    param.mode = "cubic";
    param.soc = kRegbaseMcpSoc;
    param.xDims = {1, 1, 2, 2};
    param.yDims = {1, 1, 3, 3};
    param.sizes = {3, 3};
    param.scales = {1.5f, 1.5f};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_cubic_mcp_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode bicubicNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeBicubicV2", bicubicNode));
    EXPECT_EQ(CountNodeByType(graph, "ResizeD"), 0);
}

TEST_F(ResizeDFusionPassTest, unsupportedPlatformFail)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.soc = kNonRegbaseSoc;
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_platform_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
    GNode unusedNode;
    EXPECT_TRUE(FindNodeByType(graph, "ResizeD", unusedNode));
}

TEST_F(ResizeDFusionPassTest, unsupportedModeValueFail)
{
    ResizeDCaseParam param;
    param.mode = "nearest";
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_mode_value_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeDFusionPassTest, dataFormatMissingFail)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.setDataFormatAttr = false;
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_format_missing_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeDFusionPassTest, linearDataFormatFail)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.dataFormat = "HWNC";
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_linear_format_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeDFusionPassTest, cubicDataFormatFail)
{
    ResizeDCaseParam param;
    param.mode = "cubic";
    param.dataFormat = "NHWC";
    param.sizes = {3, 3};
    param.scales = {1.5f, 1.5f};
    param.yDims = {1, 1, 3, 3};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_cubic_format_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeDFusionPassTest, unsupportedDtypeFail)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.xDtype = DT_INT32;
    param.yDtype = DT_INT32;
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_int32_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeDFusionPassTest, linearSizesNumFail)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.sizes = {3, 3};
    param.scales = {1.5f};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_linear_sizes_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeDFusionPassTest, cubicSizesNumFail)
{
    ResizeDCaseParam param;
    param.mode = "cubic";
    param.sizes = {3};
    param.scales = {1.5f, 1.5f};
    param.yDims = {1, 1, 3, 3};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_cubic_sizes_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeDFusionPassTest, sizesNotPositiveFail)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.sizes = {0};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_sizes_zero_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeDFusionPassTest, yDtypeMismatchFail)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.yDtype = DT_FLOAT16;
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_dtype_mismatch_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeDFusionPassTest, scalesNumFail)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.scales = {1.5f, 1.5f};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_scales_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeDFusionPassTest, xNot4DFail)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.xDims = {1, 2, 3};
    param.yDims = {1, 2, 4};
    param.sizes = {4};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_3d_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeDFusionPassTest, linearDimZeroFail)
{
    ResizeDCaseParam param;
    param.mode = "linear";
    param.xDims = {1, 1, 0, 2};
    param.yDims = {1, 1, 0, 3};
    param.sizes = {3};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_dim_zero_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeDFusionPassTest, cubicXFormatFail)
{
    ResizeDCaseParam param;
    param.mode = "cubic";
    param.xFormat = FORMAT_NHWC;
    param.sizes = {3, 3};
    param.scales = {1.5f, 1.5f};
    param.yDims = {1, 1, 3, 3};
    std::shared_ptr<Graph> graph = BuildResizeDGraph("resize_d_nhwc_format_test", param);

    CustomPassContext passContext;
    ops::ResizeDFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}
