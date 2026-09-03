/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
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
#include "../../../op_graph/fusion_pass/resize_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace ops;

namespace {
constexpr int kResizeIrInputNum = 4;
constexpr int kTargetInputNum = 2;

struct ResizeCaseParam {
    std::string mode = "nearest";
    std::string ctm = "half_pixel";
    DataType xDtype = DT_FLOAT;
    Format xFormat = FORMAT_NCHW;
    std::vector<int64_t> xDims = {1, 3, 64, 64};
    std::vector<int64_t> yDims = {1, 3, 128, 128};
    bool hasRoi = true;
    bool hasScales = true;
    bool hasSizes = true;
    bool isOnnx = false;
    bool isDvpp = false;
};

std::shared_ptr<Graph> BuildResizeGraph(const std::string& graphName, const ResizeCaseParam& param)
{
    auto graphBuilder = es::EsGraphBuilder(graphName.c_str());
    auto x = graphBuilder.CreateInput(0, "x", param.xDtype, param.xFormat, param.xDims);

    // Graph input indexes must be continuous, assign them by input existing order.
    int inputIndex = 1;
    es::EsTensorHolder roi = es::EsTensorHolder();
    es::EsTensorHolder scales = es::EsTensorHolder();
    es::EsTensorHolder sizes = es::EsTensorHolder();
    if (param.hasRoi) {
        roi = graphBuilder.CreateInput(inputIndex++, "roi", DT_FLOAT, FORMAT_ND, {1});
    }
    if (param.hasScales) {
        scales = graphBuilder.CreateInput(inputIndex++, "scales", DT_FLOAT, FORMAT_ND,
                                          {static_cast<int64_t>(param.yDims.size())});
    }
    if (param.hasSizes) {
        sizes = graphBuilder.CreateInput(inputIndex++, "sizes", DT_INT64, FORMAT_ND,
                                         {static_cast<int64_t>(param.yDims.size())});
    }

    auto y = es::Resize(x, roi, scales, sizes, param.ctm.c_str(), -0.75, 0, 0.0, param.mode.c_str(),
                        "round_prefer_floor");
    GNode resizeNode = *y.GetProducer();

    // Set input desc of resize node.
    TensorDesc xInputDesc;
    resizeNode.GetInputDesc(0, xInputDesc);
    xInputDesc.SetDataType(param.xDtype);
    xInputDesc.SetFormat(param.xFormat);
    xInputDesc.SetOriginFormat(param.xFormat);
    xInputDesc.SetShape(Shape(param.xDims));
    xInputDesc.SetOriginShape(Shape(param.xDims));
    resizeNode.UpdateInputDesc(0, xInputDesc);
    TensorDesc roiInputDesc;
    roiInputDesc.SetDataType(DT_FLOAT);
    roiInputDesc.SetFormat(FORMAT_ND);
    roiInputDesc.SetShape(Shape({1}));
    if (param.hasRoi) {
        resizeNode.UpdateInputDesc(1, roiInputDesc);
    }
    TensorDesc scalesInputDesc;
    scalesInputDesc.SetDataType(DT_FLOAT);
    scalesInputDesc.SetFormat(FORMAT_ND);
    scalesInputDesc.SetShape(Shape({static_cast<int64_t>(param.yDims.size())}));
    if (param.hasScales) {
        resizeNode.UpdateInputDesc(2, scalesInputDesc);
    }
    TensorDesc sizesInputDesc;
    sizesInputDesc.SetDataType(DT_INT64);
    sizesInputDesc.SetFormat(FORMAT_ND);
    sizesInputDesc.SetOriginFormat(FORMAT_ND);
    sizesInputDesc.SetShape(Shape({static_cast<int64_t>(param.yDims.size())}));
    if (param.hasSizes) {
        resizeNode.UpdateInputDesc(3, sizesInputDesc);
    }

    // Set output desc of resize node.
    TensorDesc yOutputDesc;
    resizeNode.GetOutputDesc(0, yOutputDesc);
    yOutputDesc.SetDataType(param.xDtype);
    yOutputDesc.SetFormat(param.xFormat);
    yOutputDesc.SetOriginFormat(param.xFormat);
    yOutputDesc.SetShape(Shape(param.yDims));
    yOutputDesc.SetOriginShape(Shape(param.yDims));
    resizeNode.UpdateOutputDesc(0, yOutputDesc);

    if (param.isOnnx) {
        AscendString attrNameOriginalType("resize_original_type");
        AscendString attrValueOnnx("onnx_resize");
        resizeNode.SetAttr(attrNameOriginalType, attrValueOnnx);
    }
    if (param.isDvpp) {
        AscendString attrNameEngineName("_specified_engine_name");
        AscendString attrValueDvpp("DNN_VM_DVPP");
        resizeNode.SetAttr(attrNameEngineName, attrValueDvpp);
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

class ResizeFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend950";
        optiCompilationInfo.soc_version = "Ascend950";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }
};

TEST_F(ResizeFusionPassTest, patternTest)
{
    ops::ResizeFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_EQ(patterns.size(), 3);
}

TEST_F(ResizeFusionPassTest, fusionNearestStaticSuccessNchwFloat)
{
    ResizeCaseParam param;
    param.mode = "nearest";
    param.xFormat = FORMAT_NCHW;
    param.xDims = {1, 3, 64, 64};
    param.yDims = {1, 3, 128, 128};
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_nearest_static_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode targetNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeNearestNeighborV2", targetNode));
    EXPECT_EQ(targetNode.GetInputsSize(), kTargetInputNum);

    // Attr not set means default value false when es builder omits default attrs.
    bool halfPixelCenters = true;
    bool alignCorners = true;
    if (targetNode.GetAttr("half_pixel_centers", halfPixelCenters) != SUCCESS) {
        halfPixelCenters = false;
    }
    if (targetNode.GetAttr("align_corners", alignCorners) != SUCCESS) {
        alignCorners = false;
    }
    EXPECT_EQ(halfPixelCenters, false);
    EXPECT_EQ(alignCorners, false);

    TensorDesc yDesc;
    targetNode.GetOutputDesc(0, yDesc);
    EXPECT_EQ(yDesc.GetDataType(), DT_FLOAT);
    EXPECT_EQ(yDesc.GetShape().GetDims(), param.yDims);

    EXPECT_EQ(CountNodeByType(graph, "Resize"), 0);
}

TEST_F(ResizeFusionPassTest, fusionNearestStaticSuccessNhwcFloat16)
{
    ResizeCaseParam param;
    param.mode = "nearest";
    param.xDtype = DT_FLOAT16;
    param.xFormat = FORMAT_NHWC;
    param.xDims = {1, 64, 64, 3};
    param.yDims = {1, 128, 128, 3};
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_nearest_nhwc_fp16_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode targetNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeNearestNeighborV2", targetNode));
    TensorDesc yDesc;
    targetNode.GetOutputDesc(0, yDesc);
    EXPECT_EQ(yDesc.GetDataType(), DT_FLOAT16);
    EXPECT_EQ(yDesc.GetShape().GetDims(), param.yDims);
}

TEST_F(ResizeFusionPassTest, fusionLinearStaticSuccess)
{
    ResizeCaseParam param;
    param.mode = "linear";
    param.ctm = "align_corners";
    param.xFormat = FORMAT_NCHW;
    param.xDims = {2, 4, 32, 32};
    param.yDims = {2, 4, 64, 64};
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_linear_static_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode targetNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeBilinearV2", targetNode));
    EXPECT_EQ(targetNode.GetInputsSize(), kTargetInputNum);

    bool alignCorners = false;
    targetNode.GetAttr("align_corners", alignCorners);
    EXPECT_EQ(alignCorners, true);

    TensorDesc yDesc;
    targetNode.GetOutputDesc(0, yDesc);
    EXPECT_EQ(yDesc.GetShape().GetDims(), param.yDims);
}

TEST_F(ResizeFusionPassTest, fusionLinear5DSliceSuccess)
{
    ResizeCaseParam param;
    param.mode = "linear";
    param.ctm = "pytorch_half_pixel";
    param.xDtype = DT_FLOAT16;
    param.xFormat = FORMAT_NCDHW;
    param.xDims = {1, 2, 8, 16, 16};
    param.yDims = {1, 2, 16, 32, 32};
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_linear5d_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode targetNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeTrilinear", targetNode));
    EXPECT_EQ(targetNode.GetInputsSize(), kTargetInputNum);

    bool halfPixelCenters = false;
    targetNode.GetAttr("half_pixel_centers", halfPixelCenters);
    EXPECT_EQ(halfPixelCenters, true);

    GNode sliceNode;
    ASSERT_TRUE(FindNodeByType(graph, "Slice", sliceNode));
    TensorDesc sliceOutDesc;
    sliceNode.GetOutputDesc(0, sliceOutDesc);
    EXPECT_EQ(sliceOutDesc.GetShape().GetDims(), std::vector<int64_t>({3}));

    TensorDesc yDesc;
    targetNode.GetOutputDesc(0, yDesc);
    EXPECT_EQ(yDesc.GetShape().GetDims(), param.yDims);
}

TEST_F(ResizeFusionPassTest, fusionDynamicOnnxSliceSuccess)
{
    ResizeCaseParam param;
    param.mode = "nearest";
    param.xFormat = FORMAT_NCHW;
    param.xDims = {1, 3, 64, 64};
    param.yDims = {1, 3, -1, -1};
    param.isOnnx = true;
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_dynamic_onnx_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode targetNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeNearestNeighborV2", targetNode));

    GNode sliceNode;
    ASSERT_TRUE(FindNodeByType(graph, "Slice", sliceNode));
    TensorDesc sliceOutDesc;
    sliceNode.GetOutputDesc(0, sliceOutDesc);
    EXPECT_EQ(sliceOutDesc.GetShape().GetDims(), std::vector<int64_t>({2}));
}

TEST_F(ResizeFusionPassTest, fusionTwoInputSuccess)
{
    ResizeCaseParam param;
    param.mode = "linear";
    param.xFormat = FORMAT_NHWC;
    param.xDims = {1, 32, 32, 4};
    param.yDims = {1, 64, 64, 4};
    param.hasRoi = false;
    param.hasScales = false;
    param.hasSizes = true;
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_two_input_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode targetNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeBilinearV2", targetNode));
    EXPECT_EQ(targetNode.GetInputsSize(), kTargetInputNum);
}

TEST_F(ResizeFusionPassTest, fusionThreeInputSuccess)
{
    ResizeCaseParam param;
    param.mode = "nearest";
    param.xFormat = FORMAT_NCHW;
    param.xDims = {1, 3, 64, 64};
    param.yDims = {1, 3, 96, 96};
    param.hasRoi = true;
    param.hasScales = false;
    param.hasSizes = true;
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_three_input_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, SUCCESS);

    GNode targetNode;
    ASSERT_TRUE(FindNodeByType(graph, "ResizeNearestNeighborV2", targetNode));
}

TEST_F(ResizeFusionPassTest, unsupportedModeCubicFail)
{
    ResizeCaseParam param;
    param.mode = "cubic";
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_cubic_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
    GNode unusedNode;
    EXPECT_FALSE(FindNodeByType(graph, "ResizeNearestNeighborV2", unusedNode));
}

TEST_F(ResizeFusionPassTest, unsupportedModeInvalidFail)
{
    ResizeCaseParam param;
    param.mode = "area";
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_invalid_mode_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeFusionPassTest, unsupportedDimFail)
{
    ResizeCaseParam param;
    param.mode = "nearest";
    param.xDims = {3, 64, 64};
    param.yDims = {3, 128, 128};
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_dim3_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeFusionPassTest, unsupportedDtypeFail)
{
    ResizeCaseParam param;
    param.mode = "nearest";
    param.xDtype = DT_INT32;
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_int32_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeFusionPassTest, dynamicNotOnnxFail)
{
    ResizeCaseParam param;
    param.mode = "nearest";
    param.yDims = {1, 3, -1, -1};
    param.isOnnx = false;
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_dynamic_not_onnx_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeFusionPassTest, unsupportedFormatFail)
{
    ResizeCaseParam param;
    param.mode = "nearest";
    param.xFormat = FORMAT_ND;
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_nd_format_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
}

TEST_F(ResizeFusionPassTest, dvppAttrFail)
{
    ResizeCaseParam param;
    param.mode = "nearest";
    param.isDvpp = true;
    std::shared_ptr<Graph> graph = BuildResizeGraph("resize_dvpp_test", param);

    CustomPassContext passContext;
    ops::ResizeFusionPass pass;
    Status runStatus = pass.Run(graph, passContext);
    EXPECT_EQ(runStatus, GRAPH_NOT_CHANGED);
    GNode unusedNode;
    EXPECT_TRUE(FindNodeByType(graph, "Resize", unusedNode));
}
