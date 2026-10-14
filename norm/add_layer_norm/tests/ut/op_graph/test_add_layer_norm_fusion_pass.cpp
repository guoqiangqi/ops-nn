/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdlib>
#include <memory>
#include <string>
#include <iostream>
#include <fstream>
#include <map>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "../../../op_graph/fusion_pass/add_layer_norm_fusion_pass.h"
#include "register/register_custom_pass.h"

namespace ge {
namespace fusion {
bool IsTrainGraphRunMode(const std::string& value);
bool IsAllowMixPrecision(const std::string& value);
} // namespace fusion
} // namespace ge

// Test-only declarations: the compatibility helpers are implemented in the pass cpp.
namespace ge {
namespace fusion {
using GetOptionValueFn = graphStatus (*)(const CustomPassContext*, const AscendString&, AscendString&);
GetOptionValueFn ResolveGetOptionValue();
int32_t GetRuntimeGeCompilerVersion();
bool CanUsePassContextOptionsForVersion(int32_t runtimeVersion);
bool CanUsePassContextOptions();
} // namespace fusion
} // namespace ge

using ge::fusion::CanUsePassContextOptions;
using ge::fusion::CanUsePassContextOptionsForVersion;
using ge::fusion::GetRuntimeGeCompilerVersion;
using ge::fusion::ResolveGetOptionValue;

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;

namespace {
void SetNpuArchForTest(const std::string& npuArch)
{
    fe::PlatFormInfos platformInfos;
    fe::OptionalInfos optionalInfos;
    platformInfos.Init();
    optionalInfos.Init();
    std::map<std::string, std::string> version = {{"NpuArch", npuArch}};
    platformInfos.SetPlatformRes("version", version);
    optionalInfos.SetSocVersion(npuArch);
    fe::PlatformInfoManager::Instance().platform_infos_map_[npuArch] = platformInfos;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfos);
}
} // namespace

TEST(AddLayerNormFusionPassCompatTest, runtime_guard_requires_version_and_symbol)
{
    const int32_t runtimeVersion = GetRuntimeGeCompilerVersion();
    const bool expected = CanUsePassContextOptionsForVersion(runtimeVersion) && ResolveGetOptionValue() != nullptr;
    EXPECT_EQ(CanUsePassContextOptions(), expected);
}

class AddLayerNormFusionPassTest : public testing::Test {
protected:
    void SetUp() override { SetNpuArchForTest("3510"); }

    static void InferShapeForTest(DataType dtype, Shape& shape_x, Shape& shape_gamma, Shape& shape_bias,
                                  es::EsTensorHolder& x1, es::EsTensorHolder& x2, es::EsTensorHolder& bias,
                                  es::EsTensorHolder& gamma, es::EsTensorHolder& beta, es::EsTensorHolder& add1,
                                  es::EsTensorHolder& add2, es::EsTensorHolder& cast1, es::EsTensorHolder& layernorm,
                                  es::EsTensorHolder& cast2)
    {
        // x1
        TensorDesc x1_output_desc;
        x1.GetProducer()->GetOutputDesc(0, x1_output_desc);
        x1_output_desc.SetDataType(dtype);
        x1_output_desc.SetShape(shape_x);
        x1.GetProducer()->UpdateOutputDesc(0, x1_output_desc);
        // x2
        TensorDesc x2_output_desc;
        x2.GetProducer()->GetOutputDesc(0, x2_output_desc);
        x2_output_desc.SetDataType(dtype);
        x2_output_desc.SetShape(shape_x);
        x2.GetProducer()->UpdateOutputDesc(0, x2_output_desc);
        // bias
        TensorDesc bias_output_desc;
        bias.GetProducer()->GetOutputDesc(0, bias_output_desc);
        bias_output_desc.SetDataType(dtype);
        bias_output_desc.SetShape(shape_bias);
        bias.GetProducer()->UpdateOutputDesc(0, bias_output_desc);
        // gamma
        TensorDesc gamma_output_desc;
        gamma.GetProducer()->GetOutputDesc(0, gamma_output_desc);
        gamma_output_desc.SetDataType(DT_FLOAT);
        gamma_output_desc.SetShape(shape_gamma);
        gamma.GetProducer()->UpdateOutputDesc(0, gamma_output_desc);
        // beta
        TensorDesc beta_output_desc;
        beta.GetProducer()->GetOutputDesc(0, beta_output_desc);
        beta_output_desc.SetDataType(DT_FLOAT);
        beta_output_desc.SetShape(shape_gamma);
        beta.GetProducer()->UpdateOutputDesc(0, beta_output_desc);
        // add1
        TensorDesc add1_input_0_desc;
        add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
        add1_input_0_desc.SetDataType(dtype);
        add1_input_0_desc.SetShape(shape_x);
        add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
        TensorDesc add1_input_1_desc;
        add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
        add1_input_1_desc.SetDataType(dtype);
        add1_input_1_desc.SetShape(shape_bias);
        add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
        TensorDesc add1_output_desc;
        add1.GetProducer()->GetOutputDesc(0, add1_output_desc);
        add1_output_desc.SetDataType(dtype);
        add1_output_desc.SetShape(shape_x);
        add1.GetProducer()->UpdateOutputDesc(0, add1_output_desc);
        // add2
        TensorDesc add2_input_0_desc;
        add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
        add2_input_0_desc.SetDataType(dtype);
        add2_input_0_desc.SetShape(shape_x);
        add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
        TensorDesc add2_input_1_desc;
        add2.GetProducer()->GetInputDesc(1, add2_input_1_desc);
        add2_input_1_desc.SetDataType(dtype);
        add2_input_1_desc.SetShape(shape_x);
        add2.GetProducer()->UpdateInputDesc(1, add2_input_1_desc);
        TensorDesc add2_output_desc;
        add2.GetProducer()->GetOutputDesc(0, add2_output_desc);
        add2_output_desc.SetDataType(dtype);
        add2_output_desc.SetShape(shape_x);
        add2.GetProducer()->UpdateOutputDesc(0, add2_output_desc);
        // cast1
        TensorDesc cast1_input_0_desc;
        cast1.GetProducer()->GetInputDesc(0, cast1_input_0_desc);
        cast1_input_0_desc.SetDataType(dtype);
        cast1_input_0_desc.SetShape(shape_x);
        cast1.GetProducer()->UpdateInputDesc(0, cast1_input_0_desc);
        TensorDesc cast1_output_desc;
        cast1.GetProducer()->GetOutputDesc(0, cast1_output_desc);
        cast1_output_desc.SetDataType(DT_FLOAT);
        cast1_output_desc.SetShape(shape_x);
        cast1.GetProducer()->UpdateOutputDesc(0, cast1_output_desc);
        // layernorm
        TensorDesc layernorm_input_0_desc;
        layernorm.GetProducer()->GetInputDesc(0, layernorm_input_0_desc);
        layernorm_input_0_desc.SetDataType(DT_FLOAT);
        layernorm_input_0_desc.SetShape(shape_x);
        layernorm.GetProducer()->UpdateInputDesc(0, layernorm_input_0_desc);
        TensorDesc layernorm_input_1_desc;
        layernorm.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
        layernorm_input_1_desc.SetDataType(DT_FLOAT);
        layernorm_input_1_desc.SetShape(shape_gamma);
        layernorm.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
        TensorDesc layernorm_input_2_desc;
        layernorm.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
        layernorm_input_2_desc.SetDataType(DT_FLOAT);
        layernorm_input_2_desc.SetShape(shape_gamma);
        layernorm.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);
        TensorDesc layernorm_output_0_desc;
        layernorm.GetProducer()->GetOutputDesc(0, layernorm_output_0_desc);
        layernorm_output_0_desc.SetDataType(DT_FLOAT);
        layernorm_output_0_desc.SetShape(shape_x);
        layernorm.GetProducer()->UpdateOutputDesc(0, layernorm_output_0_desc);
        // cast2
        TensorDesc cast2_input_0_desc;
        cast2.GetProducer()->GetInputDesc(0, cast2_input_0_desc);
        cast2_input_0_desc.SetDataType(DT_FLOAT);
        cast2_input_0_desc.SetShape(shape_x);
        cast2.GetProducer()->UpdateInputDesc(0, cast2_input_0_desc);
        TensorDesc cast2_output_desc;
        cast1.GetProducer()->GetOutputDesc(0, cast2_output_desc);
        cast2_output_desc.SetDataType(dtype);
        cast2_output_desc.SetShape(shape_x);
        cast1.GetProducer()->UpdateOutputDesc(0, cast2_output_desc);
    }

    bool IsAddLayerNormInputRight(GNode& node, Shape& shape_x, Shape& shape_gamma, Shape& shape_bias, DataType dtype)
    {
        TensorDesc x1_desc;
        TensorDesc x2_desc;
        TensorDesc gamma_desc;
        TensorDesc beta_desc;
        TensorDesc bias_desc;

        node.GetInputDesc(0, x1_desc);
        node.GetInputDesc(1, x2_desc);
        node.GetInputDesc(2, gamma_desc);
        node.GetInputDesc(3, beta_desc);
        node.GetInputDesc(4, bias_desc);

        if (x1_desc.GetDataType() != x2_desc.GetDataType() || x1_desc.GetDataType() != bias_desc.GetDataType() ||
            x1_desc.GetDataType() != dtype) {
            return false;
        }

        if (gamma_desc.GetDataType() != beta_desc.GetDataType() || gamma_desc.GetDataType() != DT_FLOAT) {
            return false;
        }

        if (x1_desc.GetShape().GetShapeSize() != shape_x.GetShapeSize() ||
            gamma_desc.GetShape().GetShapeSize() != shape_gamma.GetShapeSize() ||
            bias_desc.GetShape().GetShapeSize() != shape_bias.GetShapeSize() ||
            x1_desc.GetShape().GetShapeSize() != x2_desc.GetShape().GetShapeSize() ||
            gamma_desc.GetShape().GetShapeSize() != beta_desc.GetShape().GetShapeSize()) {
            return false;
        }
        return true;
    }
};

TEST_F(AddLayerNormFusionPassTest, add_layer_norm_fusion_95_fp_OK)
{
    SetNpuArchForTest("3510");

    std::vector<int64_t> dims_x{1, 128, 1024};
    std::vector<int64_t> dims_gamma{1024};
    std::vector<int64_t> dims_bias{64, 1024};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_fusion_third_patten");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shape_x.GetDims());
    auto gamma = graph_builder.CreateInput(2, "gamma", DT_FLOAT, FORMAT_ND, shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(3, "beta", DT_FLOAT, FORMAT_ND, shape_gamma.GetDims());
    auto bias = graph_builder.CreateInput(4, "bias", DT_FLOAT16, FORMAT_ND, shape_bias.GetDims());
    auto add1 = es::Add(x2, bias);
    auto add2 = es::Add(x1, add1);
    auto cast1 = es::Cast(add2, DT_FLOAT);
    auto layernorm = es::LayerNorm(cast1, gamma, beta, -1, 0, 1e-5);
    auto cast2 = es::Cast(layernorm.y, DT_FLOAT16);

    InferShapeForTest(DT_FLOAT16, shape_x, shape_gamma, shape_bias, x1, x2, bias, gamma, beta, add1, add2, cast1,
                      layernorm.y, cast2);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({cast2, layernorm.mean, layernorm.variance});
    CustomPassContext pass_contex;
    ge::fusion::AddLayerNormFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    bool findAddLayerNorm = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "AddLayerNorm" && IsAddLayerNormInputRight(node, shape_x, shape_gamma, shape_bias, DT_FLOAT16)) {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
    EXPECT_EQ(node_count, 7);
}

// 场景2

// LayerNormV4 scenarios.
class AddLayerNormV4FusionPassTest : public testing::Test {
protected:
    void SetUp() override { SetNpuArchForTest("3510"); }

    static void InferShapeForTest(DataType dtype, Shape& shape_x, Shape& shape_gamma, Shape& shape_bias,
                                  Shape& shape_normalized_shape, es::EsTensorHolder& x1, es::EsTensorHolder& x2,
                                  es::EsTensorHolder& bias, es::EsTensorHolder& normalized_shape,
                                  es::EsTensorHolder& add1, es::EsTensorHolder& add2, es::EsTensorHolder& cast1,
                                  es::LayerNormV4Output& layernorm, es::EsTensorHolder& cast2)
    {
        // x1
        TensorDesc x1_output_desc;
        x1.GetProducer()->GetOutputDesc(0, x1_output_desc);
        x1_output_desc.SetDataType(dtype);
        x1_output_desc.SetShape(shape_x);
        x1.GetProducer()->UpdateOutputDesc(0, x1_output_desc);
        // x2
        TensorDesc x2_output_desc;
        x2.GetProducer()->GetOutputDesc(0, x2_output_desc);
        x2_output_desc.SetDataType(dtype);
        x2_output_desc.SetShape(shape_x);
        x2.GetProducer()->UpdateOutputDesc(0, x2_output_desc);
        // bias
        TensorDesc bias_output_desc;
        bias.GetProducer()->GetOutputDesc(0, bias_output_desc);
        bias_output_desc.SetDataType(dtype);
        bias_output_desc.SetShape(shape_bias);
        bias.GetProducer()->UpdateOutputDesc(0, bias_output_desc);
        // normalized_shape
        TensorDesc normalized_shape_output_desc;
        normalized_shape.GetProducer()->GetOutputDesc(0, normalized_shape_output_desc);
        normalized_shape_output_desc.SetDataType(DT_INT32);
        normalized_shape_output_desc.SetShape(shape_normalized_shape);
        normalized_shape.GetProducer()->UpdateOutputDesc(0, normalized_shape_output_desc);
        // add1
        TensorDesc add1_input_0_desc;
        add1.GetProducer()->GetInputDesc(0, add1_input_0_desc);
        add1_input_0_desc.SetDataType(dtype);
        add1_input_0_desc.SetShape(shape_x);
        add1.GetProducer()->UpdateInputDesc(0, add1_input_0_desc);
        TensorDesc add1_input_1_desc;
        add1.GetProducer()->GetInputDesc(1, add1_input_1_desc);
        add1_input_1_desc.SetDataType(dtype);
        add1_input_1_desc.SetShape(shape_bias);
        add1.GetProducer()->UpdateInputDesc(1, add1_input_1_desc);
        TensorDesc add1_output_desc;
        add1.GetProducer()->UpdateOutputDesc(0, add1_output_desc);
        add1_output_desc.SetDataType(dtype);
        add1_output_desc.SetShape(shape_x);
        add1.GetProducer()->UpdateOutputDesc(0, add1_output_desc);
        // add2
        TensorDesc add2_input_0_desc;
        add2.GetProducer()->GetInputDesc(0, add2_input_0_desc);
        add2_input_0_desc.SetDataType(dtype);
        add2_input_0_desc.SetShape(shape_x);
        add2.GetProducer()->UpdateInputDesc(0, add2_input_0_desc);
        TensorDesc add2_input_1_desc;
        add2.GetProducer()->GetInputDesc(1, add2_input_1_desc);
        add2_input_1_desc.SetDataType(dtype);
        add2_input_1_desc.SetShape(shape_x);
        add2.GetProducer()->UpdateInputDesc(1, add2_input_1_desc);
        TensorDesc add2_output_desc;
        add2.GetProducer()->UpdateOutputDesc(0, add2_output_desc);
        add2_output_desc.SetDataType(dtype);
        add2_output_desc.SetShape(shape_x);
        add2.GetProducer()->UpdateOutputDesc(0, add2_output_desc);
        // cast1
        TensorDesc cast1_input_0_desc;
        cast1.GetProducer()->GetInputDesc(0, cast1_input_0_desc);
        cast1_input_0_desc.SetDataType(dtype);
        cast1_input_0_desc.SetShape(shape_x);
        cast1.GetProducer()->UpdateInputDesc(0, cast1_input_0_desc);
        TensorDesc cast1_output_desc;
        cast1.GetProducer()->UpdateOutputDesc(0, cast1_output_desc);
        cast1_output_desc.SetDataType(DT_FLOAT);
        cast1_output_desc.SetShape(shape_x);
        cast1.GetProducer()->UpdateOutputDesc(0, cast1_output_desc);
        // layernorm
        TensorDesc layernorm_input_0_desc;
        layernorm.y.GetProducer()->GetInputDesc(0, layernorm_input_0_desc);
        layernorm_input_0_desc.SetDataType(dtype);
        layernorm_input_0_desc.SetShape(shape_x);
        layernorm.y.GetProducer()->UpdateInputDesc(0, layernorm_input_0_desc);
        TensorDesc layernorm_input_1_desc;
        layernorm.y.GetProducer()->GetInputDesc(1, layernorm_input_1_desc);
        layernorm_input_1_desc.SetDataType(DT_INT32);
        layernorm_input_1_desc.SetShape(shape_normalized_shape);
        layernorm_input_1_desc.SetFormat(FORMAT_NCHW);
        layernorm.y.GetProducer()->UpdateInputDesc(1, layernorm_input_1_desc);
        TensorDesc layernorm_output_0_desc;
        layernorm.y.GetProducer()->GetOutputDesc(0, layernorm_output_0_desc);
        layernorm_output_0_desc.SetDataType(DT_FLOAT);
        layernorm_output_0_desc.SetShape(shape_x);
        layernorm.y.GetProducer()->UpdateOutputDesc(0, layernorm_output_0_desc);
        // cast2
        TensorDesc cast2_input_0_desc;
        cast2.GetProducer()->GetInputDesc(0, cast2_input_0_desc);
        cast2_input_0_desc.SetDataType(DT_FLOAT);
        cast2_input_0_desc.SetShape(shape_x);
        cast2.GetProducer()->UpdateInputDesc(0, cast2_input_0_desc);
        TensorDesc cast2_output_desc;
        cast1.GetProducer()->UpdateOutputDesc(0, cast2_output_desc);
        cast2_output_desc.SetDataType(dtype);
        cast2_output_desc.SetShape(shape_x);
        cast1.GetProducer()->UpdateOutputDesc(0, cast2_output_desc);
    }

    bool IsAddLayerNormInputRight(GNode& node, Shape& shape_x, Shape& shape_gamma, Shape& shape_bias, DataType dtype,
                                  bool no_gamma, bool no_beta)
    {
        TensorDesc x1_desc;
        TensorDesc x2_desc;
        TensorDesc gamma_desc; // fill
        TensorDesc beta_desc;  // fill
        TensorDesc bias_desc;

        node.GetInputDesc(0, x1_desc);
        node.GetInputDesc(1, x2_desc);
        node.GetInputDesc(2, gamma_desc); // fill
        node.GetInputDesc(3, beta_desc);  // fill
        node.GetInputDesc(4, bias_desc);

        if (x1_desc.GetDataType() != x2_desc.GetDataType() || x1_desc.GetDataType() != bias_desc.GetDataType() ||
            x1_desc.GetDataType() != dtype) {
            return false;
        }
        if (gamma_desc.GetDataType() != beta_desc.GetDataType() || gamma_desc.GetDataType() != DT_FLOAT) {
            return false;
        }
        if (x1_desc.GetShape().GetShapeSize() != shape_x.GetShapeSize() ||
            bias_desc.GetShape().GetShapeSize() != shape_bias.GetShapeSize() ||
            x1_desc.GetShape().GetShapeSize() != x2_desc.GetShape().GetShapeSize()) {
            return false;
        }
        if (no_gamma) {
            if (no_beta) {
                return true; // nogamma & nobeta
            }
            if (beta_desc.GetShape().GetShapeSize() != shape_gamma.GetShapeSize() ||
                beta_desc.GetDataType() != DT_FLOAT) {
                return false; // nogamma
            }
        } else {
            if (gamma_desc.GetShape().GetShapeSize() != shape_gamma.GetShapeSize() ||
                gamma_desc.GetDataType() != DT_FLOAT) {
                return false;
            }
            if (!no_beta && gamma_desc.GetShape().GetShapeSize() != beta_desc.GetShape().GetShapeSize()) {
                return false;
            }
        }
        return true;
    }
};

// 场景一
TEST_F(AddLayerNormV4FusionPassTest, add_layer_normV4_fusion_95_FP16_OK)
{
    std::vector<int64_t> dims_x{1, 128, 128, 256};
    std::vector<int64_t> dims_gamma{256};
    std::vector<int64_t> dims_bias{2, 256};
    std::vector<int64_t> dims_normalized{1};
    Shape shape_x(dims_x);
    Shape shape_gamma(dims_gamma);
    Shape shape_bias(dims_bias);
    Shape shape_normalized_shape(dims_normalized);

    auto graph_builder = es::EsGraphBuilder("add_layer_norm_v4_fusion_test1_graph");
    auto x1 = graph_builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, shape_x.GetDims());
    auto x2 = graph_builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, shape_x.GetDims());
    auto bias = graph_builder.CreateInput(2, "bias", DT_FLOAT16, FORMAT_ND, shape_bias.GetDims());
    auto normalized_shape = graph_builder.CreateInput(3, "normalized_shape", DT_INT32, FORMAT_ND,
                                                      shape_normalized_shape.GetDims());
    auto gamma = graph_builder.CreateInput(4, "gamma", DT_FLOAT, FORMAT_ND, shape_gamma.GetDims());
    auto beta = graph_builder.CreateInput(5, "beta", DT_FLOAT, FORMAT_ND, shape_gamma.GetDims());

    // auto normalized_shape = graph_builder.CreateConst(std::vector<int64_t>{256}, dims_normalized);
    auto add1 = x2 + bias;
    auto add2 = x1 + add1;
    auto cast1 = es::Cast(add2, DT_FLOAT);
    auto layernorm = es::LayerNormV4(cast1, normalized_shape, gamma, beta);
    auto cast2 = es::Cast(layernorm.y, DT_FLOAT16);

    InferShapeForTest(DT_FLOAT16, shape_x, shape_gamma, shape_bias, shape_normalized_shape, x1, x2, bias,
                      normalized_shape, add1, add2, cast1, layernorm, cast2);
    // gamma
    TensorDesc gamma_output_desc;
    gamma.GetProducer()->GetOutputDesc(0, gamma_output_desc);
    gamma_output_desc.SetDataType(DT_FLOAT);
    gamma_output_desc.SetShape(shape_gamma);
    gamma.GetProducer()->UpdateOutputDesc(0, gamma_output_desc);
    // beta
    TensorDesc beta_output_desc;
    beta.GetProducer()->GetOutputDesc(0, beta_output_desc);
    beta_output_desc.SetDataType(DT_FLOAT);
    beta_output_desc.SetShape(shape_gamma);
    beta.GetProducer()->UpdateOutputDesc(0, beta_output_desc);
    // layernorm
    TensorDesc layernorm_input_2_desc;
    layernorm.y.GetProducer()->GetInputDesc(2, layernorm_input_2_desc);
    layernorm_input_2_desc.SetDataType(DT_FLOAT);
    layernorm_input_2_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(2, layernorm_input_2_desc);
    TensorDesc layernorm_input_3_desc;
    layernorm.y.GetProducer()->GetInputDesc(3, layernorm_input_3_desc);
    layernorm_input_3_desc.SetDataType(DT_FLOAT);
    layernorm_input_3_desc.SetShape(shape_gamma);
    layernorm.y.GetProducer()->UpdateInputDesc(3, layernorm_input_3_desc);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({cast2, layernorm.mean, layernorm.rstd});
    CustomPassContext pass_contex;
    ge::fusion::AddLayerNormFusionPass pass;
    Status status = pass.Run(graph, pass_contex);

    EXPECT_EQ(status, SUCCESS);
    bool findAddLayerNorm = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "AddLayerNorm" &&
            IsAddLayerNormInputRight(node, shape_x, shape_gamma, shape_bias, DT_FLOAT16, false, false)) {
            findAddLayerNorm = true;
        }
    }
    EXPECT_EQ(findAddLayerNorm, true);
    EXPECT_EQ(node_count, 8);
}

// 场景二

// General topology and compatibility scenarios.
namespace {
using namespace ge;

constexpr int32_t kY = 0;
TensorDesc MakeDesc(const DataType dtype, const std::vector<int64_t>& dims)
{
    return TensorDesc(Shape(dims), FORMAT_ND, dtype);
}

void SetOutput(const es::EsTensorHolder& holder, const TensorDesc& desc)
{
    ASSERT_NE(holder.GetProducer(), nullptr);
    ASSERT_EQ(holder.GetProducer()->UpdateOutputDesc(holder.GetProducerOutIndex(), desc), GRAPH_SUCCESS);
}

void SetInput(const es::EsTensorHolder& holder, const int32_t index, const TensorDesc& desc)
{
    ASSERT_NE(holder.GetProducer(), nullptr);
    ASSERT_EQ(holder.GetProducer()->UpdateInputDesc(index, desc), GRAPH_SUCCESS);
}

std::string TypeOf(const GNode& node)
{
    AscendString type;
    return node.GetType(type) == GRAPH_SUCCESS && type.GetString() != nullptr ? type.GetString() : "";
}

size_t CountType(const GraphPtr& graph, const std::string& type)
{
    size_t count = 0U;
    for (const auto& node : graph->GetAllNodes()) {
        count += TypeOf(node) == type ? 1U : 0U;
    }
    return count;
}

GNode FindType(const GraphPtr& graph, const std::string& type)
{
    for (const auto& node : graph->GetAllNodes()) {
        if (TypeOf(node) == type) {
            return node;
        }
    }
    return GNode();
}

std::string NameOf(const GNode& node)
{
    AscendString name;
    return node.GetName(name) == GRAPH_SUCCESS && name.GetString() != nullptr ? name.GetString() : "";
}

bool ContainsNodeName(const std::vector<GNodePtr>& nodes, const std::string& name)
{
    for (const auto& node : nodes) {
        if (node != nullptr && NameOf(*node) == name) {
            return true;
        }
    }
    return false;
}

bool HasExecutionPath(const GNode& source, const GNode& destination)
{
    std::vector<GNode> pending = {destination};
    std::vector<std::string> visited;
    while (!pending.empty()) {
        const GNode node = pending.back();
        pending.pop_back();
        if (NameOf(node) == NameOf(source))
            return true;
        bool seen = false;
        for (const auto& name : visited)
            seen = seen || name == NameOf(node);
        if (seen)
            continue;
        visited.push_back(NameOf(node));
        for (const auto& control : node.GetInControlNodes()) {
            if (control != nullptr)
                pending.push_back(*control);
        }
        for (int32_t i = 0; i < static_cast<int32_t>(node.GetInputsSize()); ++i) {
            const auto producer = node.GetInDataNodesAndPortIndexs(i);
            if (producer.first != nullptr)
                pending.push_back(*producer.first);
        }
    }
    return false;
}

struct GeneralGraph {
    GraphPtr graph;
    std::string sideName;
};

GeneralGraph BuildLayerNormGraph(const DataType addType, const bool withMiddleCast, const int64_t beginNormAxis,
                                 const bool addHasExternalConsumer = false,
                                 const bool middleCastHasExternalConsumer = false)
{
    const std::vector<int64_t> xDims = {2, 8, 256};
    const std::vector<int64_t> scaleDims = {256};
    const TensorDesc addDesc = MakeDesc(addType, xDims);
    const TensorDesc floatDesc = MakeDesc(DT_FLOAT, xDims);
    const TensorDesc scaleDesc = MakeDesc(DT_FLOAT, scaleDims);

    es::EsGraphBuilder builder("add_layer_norm_general_test");
    auto x1 = builder.CreateInput(0, "x1", addType, FORMAT_ND, xDims);
    auto x2 = builder.CreateInput(1, "x2", addType, FORMAT_ND, xDims);
    auto gamma = builder.CreateInput(2, "gamma", DT_FLOAT, FORMAT_ND, scaleDims);
    auto beta = builder.CreateInput(3, "beta", DT_FLOAT, FORMAT_ND, scaleDims);
    auto add = es::Add(x1, x2);
    SetOutput(x1, addDesc);
    SetOutput(x2, addDesc);
    SetOutput(gamma, scaleDesc);
    SetOutput(beta, scaleDesc);
    SetInput(add, 0, addDesc);
    SetInput(add, 1, addDesc);
    SetOutput(add, addDesc);

    es::EsTensorHolder layerNormX = add;
    es::EsTensorHolder middleCast;
    if (withMiddleCast) {
        middleCast = es::Cast(add, DT_FLOAT);
        SetInput(middleCast, 0, addDesc);
        SetOutput(middleCast, floatDesc);
        layerNormX = middleCast;
    }
    auto layerNorm = es::LayerNorm(layerNormX, gamma, beta, beginNormAxis, beginNormAxis, 1.0e-5F);
    const TensorDesc layerNormXDesc = withMiddleCast ? floatDesc : addDesc;
    SetInput(layerNorm.y, 0, layerNormXDesc);
    SetInput(layerNorm.y, 1, scaleDesc);
    SetInput(layerNorm.y, 2, scaleDesc);
    SetOutput(layerNorm.y, layerNormXDesc);
    SetOutput(layerNorm.mean, floatDesc);
    SetOutput(layerNorm.variance, floatDesc);

    std::vector<es::EsTensorHolder> outputs = {layerNorm.y, layerNorm.mean, layerNorm.variance};
    std::string sideName;
    if (addHasExternalConsumer || middleCastHasExternalConsumer) {
        auto sideInput = middleCastHasExternalConsumer ? middleCast : add;
        auto side = es::Add(sideInput, sideInput);
        const TensorDesc sideDesc = middleCastHasExternalConsumer ? floatDesc : addDesc;
        SetInput(side, 0, sideDesc);
        SetInput(side, 1, sideDesc);
        SetOutput(side, sideDesc);
        AscendString name;
        side.GetProducer()->GetName(name);
        sideName = name.GetString() == nullptr ? "" : name.GetString();
        outputs.push_back(side);
    }
    return {builder.BuildAndReset(outputs), sideName};
}

GraphPtr BuildLayerNormV3Graph()
{
    const std::vector<int64_t> xDims = {2, 8, 256};
    const std::vector<int64_t> scaleDims = {256};
    const TensorDesc xDesc = MakeDesc(DT_BF16, xDims);
    const TensorDesc scaleDesc = MakeDesc(DT_FLOAT, scaleDims);
    const TensorDesc floatDesc = MakeDesc(DT_FLOAT, xDims);

    es::EsGraphBuilder builder("add_layer_norm_v3_general_test");
    auto x1 = builder.CreateInput(0, "x1", DT_BF16, FORMAT_ND, xDims);
    auto x2 = builder.CreateInput(1, "x2", DT_BF16, FORMAT_ND, xDims);
    auto gamma = builder.CreateInput(2, "gamma", DT_FLOAT, FORMAT_ND, scaleDims);
    auto beta = builder.CreateInput(3, "beta", DT_FLOAT, FORMAT_ND, scaleDims);
    auto add = es::Add(x1, x2);
    auto layerNorm = es::LayerNormV3(add, gamma, beta, -1, -1, 1.0e-5F);
    SetOutput(x1, xDesc);
    SetOutput(x2, xDesc);
    SetOutput(gamma, scaleDesc);
    SetOutput(beta, scaleDesc);
    SetInput(add, 0, xDesc);
    SetInput(add, 1, xDesc);
    SetOutput(add, xDesc);
    SetInput(layerNorm.y, 0, xDesc);
    SetInput(layerNorm.y, 1, scaleDesc);
    SetInput(layerNorm.y, 2, scaleDesc);
    SetOutput(layerNorm.y, xDesc);
    SetOutput(layerNorm.mean, floatDesc);
    SetOutput(layerNorm.rstd, floatDesc);
    return builder.BuildAndReset({layerNorm.y, layerNorm.mean, layerNorm.rstd});
}

GraphPtr BuildLayerNormV4OptionalGraph(const bool withGamma)
{
    const std::vector<int64_t> xDims = {2, 8, 256};
    const std::vector<int64_t> scaleDims = {256};
    const TensorDesc xDesc = MakeDesc(DT_FLOAT16, xDims);
    const TensorDesc scaleDesc = MakeDesc(DT_FLOAT16, scaleDims);
    const TensorDesc normalizedDesc = MakeDesc(DT_INT64, {1});
    const TensorDesc floatDesc = MakeDesc(DT_FLOAT, xDims);

    es::EsGraphBuilder builder("add_layer_norm_v4_optional_general_test");
    auto x1 = builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, xDims);
    auto x2 = builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, xDims);
    auto gamma = builder.CreateInput(2, "gamma", DT_FLOAT16, FORMAT_ND, scaleDims);
    auto normalized = builder.CreateConst(std::vector<int64_t>{256}, std::vector<int64_t>{1});
    auto add = es::Add(x1, x2);
    auto layerNorm = withGamma ? es::LayerNormV4(add, normalized, gamma) : es::LayerNormV4(add, normalized);
    SetOutput(x1, xDesc);
    SetOutput(x2, xDesc);
    SetOutput(gamma, scaleDesc);
    SetOutput(normalized, normalizedDesc);
    SetInput(add, 0, xDesc);
    SetInput(add, 1, xDesc);
    SetOutput(add, xDesc);
    SetInput(layerNorm.y, 0, xDesc);
    SetInput(layerNorm.y, 1, normalizedDesc);
    if (withGamma) {
        SetInput(layerNorm.y, 2, scaleDesc);
    }
    SetOutput(layerNorm.y, xDesc);
    SetOutput(layerNorm.mean, floatDesc);
    SetOutput(layerNorm.rstd, floatDesc);
    return builder.BuildAndReset({layerNorm.y, layerNorm.mean, layerNorm.rstd});
}

GraphPtr BuildThirdGraph(const bool useV3)
{
    const std::vector<int64_t> xDims = {2, 8, 256};
    const std::vector<int64_t> scaleDims = {256};
    const TensorDesc xDesc = MakeDesc(DT_FLOAT16, xDims);
    const TensorDesc scaleDesc = MakeDesc(DT_FLOAT, scaleDims);
    const TensorDesc floatDesc = MakeDesc(DT_FLOAT, xDims);

    es::EsGraphBuilder builder("add_layer_norm_train_third_test");
    auto x1 = builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, xDims);
    auto x2 = builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, xDims);
    auto bias = builder.CreateInput(2, "bias", DT_FLOAT16, FORMAT_ND, scaleDims);
    auto gamma = builder.CreateInput(3, "gamma", DT_FLOAT, FORMAT_ND, scaleDims);
    auto beta = builder.CreateInput(4, "beta", DT_FLOAT, FORMAT_ND, scaleDims);
    auto biasAdd = es::Add(x2, bias);
    auto add = es::Add(x1, biasAdd);
    auto castIn = es::Cast(add, DT_FLOAT);
    es::EsTensorHolder layerNormY;
    es::EsTensorHolder layerNormMean;
    es::EsTensorHolder layerNormRstd;
    if (useV3) {
        auto layerNorm = es::LayerNormV3(castIn, gamma, beta, -1, -1, 1.0e-5F);
        layerNormY = layerNorm.y;
        layerNormMean = layerNorm.mean;
        layerNormRstd = layerNorm.rstd;
    } else {
        auto layerNorm = es::LayerNorm(castIn, gamma, beta, -1, -1, 1.0e-5F);
        layerNormY = layerNorm.y;
        layerNormMean = layerNorm.mean;
        layerNormRstd = layerNorm.variance;
    }
    auto castOut = es::Cast(layerNormY, DT_FLOAT16);
    SetOutput(x1, xDesc);
    SetOutput(x2, xDesc);
    SetOutput(bias, MakeDesc(DT_FLOAT16, scaleDims));
    SetOutput(gamma, scaleDesc);
    SetOutput(beta, scaleDesc);
    SetInput(biasAdd, 0, xDesc);
    SetInput(biasAdd, 1, MakeDesc(DT_FLOAT16, scaleDims));
    SetOutput(biasAdd, xDesc);
    SetInput(add, 0, xDesc);
    SetInput(add, 1, xDesc);
    SetOutput(add, xDesc);
    SetInput(castIn, 0, xDesc);
    SetOutput(castIn, floatDesc);
    SetInput(layerNormY, 0, floatDesc);
    SetInput(layerNormY, 1, scaleDesc);
    SetInput(layerNormY, 2, scaleDesc);
    SetOutput(layerNormY, floatDesc);
    SetOutput(layerNormMean, floatDesc);
    SetOutput(layerNormRstd, floatDesc);
    SetInput(castOut, 0, floatDesc);
    SetOutput(castOut, xDesc);
    return builder.BuildAndReset({castOut, layerNormMean, layerNormRstd});
}

GraphPtr BuildScaleCastGraph()
{
    const std::vector<int64_t> xDims = {2, 8, 256};
    const std::vector<int64_t> scaleDims = {256};
    const TensorDesc xDesc = MakeDesc(DT_FLOAT16, xDims);
    const TensorDesc rawScaleDesc = MakeDesc(DT_FLOAT, scaleDims);
    const TensorDesc castScaleDesc = MakeDesc(DT_FLOAT16, scaleDims);
    const TensorDesc floatDesc = MakeDesc(DT_FLOAT, xDims);

    es::EsGraphBuilder builder("add_layer_norm_precision_context_test");
    auto x1 = builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, xDims);
    auto x2 = builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, xDims);
    auto gamma = builder.CreateInput(2, "gamma", DT_FLOAT, FORMAT_ND, scaleDims);
    auto beta = builder.CreateInput(3, "beta", DT_FLOAT, FORMAT_ND, scaleDims);
    auto gammaCast = es::Cast(gamma, DT_FLOAT16);
    auto betaCast = es::Cast(beta, DT_FLOAT16);
    auto add = es::Add(x1, x2);
    auto layerNorm = es::LayerNorm(add, gammaCast, betaCast, -1, -1, 1.0e-5F);
    auto side = es::Add(add, add);
    SetOutput(x1, xDesc);
    SetOutput(x2, xDesc);
    SetOutput(gamma, rawScaleDesc);
    SetOutput(beta, rawScaleDesc);
    SetInput(gammaCast, 0, rawScaleDesc);
    SetOutput(gammaCast, castScaleDesc);
    SetInput(betaCast, 0, rawScaleDesc);
    SetOutput(betaCast, castScaleDesc);
    SetInput(add, 0, xDesc);
    SetInput(add, 1, xDesc);
    SetOutput(add, xDesc);
    SetInput(layerNorm.y, 0, xDesc);
    SetInput(layerNorm.y, 1, castScaleDesc);
    SetInput(layerNorm.y, 2, castScaleDesc);
    SetOutput(layerNorm.y, xDesc);
    SetOutput(layerNorm.mean, floatDesc);
    SetOutput(layerNorm.variance, floatDesc);
    SetInput(side, 0, xDesc);
    SetInput(side, 1, xDesc);
    SetOutput(side, xDesc);
    return builder.BuildAndReset({layerNorm.y, layerNorm.mean, layerNorm.variance, side});
}

GraphPtr BuildBiasGraph(const bool preserveReshape)
{
    const std::vector<int64_t> xDims = {2, 8, 256};
    const std::vector<int64_t> scaleDims = {256};
    const TensorDesc xDesc = MakeDesc(DT_FLOAT16, xDims);
    const TensorDesc scaleDesc = MakeDesc(DT_FLOAT16, scaleDims);
    const TensorDesc floatDesc = MakeDesc(DT_FLOAT, xDims);
    const TensorDesc shapeDesc = MakeDesc(DT_INT64, {3});

    es::EsGraphBuilder builder("add_layer_norm_bias_general_test");
    auto x1 = builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, xDims);
    auto x2 = builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, xDims);
    auto bias = builder.CreateInput(2, "bias", DT_FLOAT16, FORMAT_ND, scaleDims);
    auto gamma = builder.CreateInput(3, "gamma", DT_FLOAT16, FORMAT_ND, scaleDims);
    auto beta = builder.CreateInput(4, "beta", DT_FLOAT16, FORMAT_ND, scaleDims);
    auto biasAdd = es::Add(x2, bias);
    es::EsTensorHolder nested = biasAdd;
    es::EsTensorHolder shape;
    if (preserveReshape) {
        shape = builder.CreateConst(std::vector<int64_t>{2, 8, 256}, std::vector<int64_t>{3});
        nested = es::Reshape(biasAdd, shape);
    }
    auto add = es::Add(x1, nested);
    auto layerNorm = es::LayerNorm(add, gamma, beta, -1, -1, 1.0e-5F);
    SetOutput(x1, xDesc);
    SetOutput(x2, xDesc);
    SetOutput(bias, scaleDesc);
    SetOutput(gamma, scaleDesc);
    SetOutput(beta, scaleDesc);
    SetInput(biasAdd, 0, xDesc);
    SetInput(biasAdd, 1, scaleDesc);
    SetOutput(biasAdd, xDesc);
    if (preserveReshape) {
        SetOutput(shape, shapeDesc);
        SetInput(nested, 0, xDesc);
        SetInput(nested, 1, shapeDesc);
        SetOutput(nested, xDesc);
    }
    SetInput(add, 0, xDesc);
    SetInput(add, 1, xDesc);
    SetOutput(add, xDesc);
    SetInput(layerNorm.y, 0, xDesc);
    SetInput(layerNorm.y, 1, scaleDesc);
    SetInput(layerNorm.y, 2, scaleDesc);
    SetOutput(layerNorm.y, xDesc);
    SetOutput(layerNorm.mean, floatDesc);
    SetOutput(layerNorm.variance, floatDesc);
    return builder.BuildAndReset({layerNorm.y, layerNorm.mean, layerNorm.variance});
}

GraphPtr BuildMixedInputCastGraph()
{
    const std::vector<int64_t> xDims = {2, 8, 256};
    const std::vector<int64_t> scaleDims = {256};
    const TensorDesc bf16Desc = MakeDesc(DT_BF16, xDims);
    const TensorDesc floatDesc = MakeDesc(DT_FLOAT, xDims);
    const TensorDesc scaleDesc = MakeDesc(DT_FLOAT, scaleDims);

    es::EsGraphBuilder builder("add_layer_norm_mixed_x_general_test");
    auto x1 = builder.CreateInput(0, "x1", DT_BF16, FORMAT_ND, xDims);
    auto x2 = builder.CreateInput(1, "x2", DT_FLOAT, FORMAT_ND, xDims);
    auto gamma = builder.CreateInput(2, "gamma", DT_FLOAT, FORMAT_ND, scaleDims);
    auto beta = builder.CreateInput(3, "beta", DT_FLOAT, FORMAT_ND, scaleDims);
    auto x1Cast = es::Cast(x1, DT_FLOAT);
    auto add = es::Add(x1Cast, x2);
    auto layerNorm = es::LayerNorm(add, gamma, beta, -1, -1, 1.0e-5F);
    auto side = es::Add(add, add);
    SetOutput(x1, bf16Desc);
    SetOutput(x2, floatDesc);
    SetOutput(gamma, scaleDesc);
    SetOutput(beta, scaleDesc);
    SetInput(x1Cast, 0, bf16Desc);
    SetOutput(x1Cast, floatDesc);
    SetInput(add, 0, floatDesc);
    SetInput(add, 1, floatDesc);
    SetOutput(add, floatDesc);
    SetInput(layerNorm.y, 0, floatDesc);
    SetInput(layerNorm.y, 1, scaleDesc);
    SetInput(layerNorm.y, 2, scaleDesc);
    SetOutput(layerNorm.y, floatDesc);
    SetOutput(layerNorm.mean, floatDesc);
    SetOutput(layerNorm.variance, floatDesc);
    SetInput(side, 0, floatDesc);
    SetInput(side, 1, floatDesc);
    SetOutput(side, floatDesc);
    return builder.BuildAndReset({layerNorm.y, layerNorm.mean, layerNorm.variance, side});
}

void SetNpuArch(const std::string& npuArch)
{
    fe::PlatFormInfos platformInfos;
    fe::OptionalInfos optionalInfos;
    platformInfos.Init();
    optionalInfos.Init();
    std::map<std::string, std::string> version = {{"NpuArch", npuArch}};
    platformInfos.SetPlatformRes("version", version);
    optionalInfos.SetSocVersion(npuArch);
    fe::PlatformInfoManager::Instance().platform_infos_map_[npuArch] = platformInfos;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfos);
}

class AddLayerNormGeneralFusionPassTest : public testing::Test {
protected:
    void SetUp() override { SetNpuArch("3510"); }

    static Status Run(GraphPtr& graph)
    {
        CustomPassContext context;
        ge::fusion::AddLayerNormFusionPass pass;
        return pass.Run(graph, context);
    }
};

TEST_F(AddLayerNormGeneralFusionPassTest, p1_fp16_layer_norm_fuses_and_casts_scale_inputs)
{
    auto built = BuildLayerNormGraph(DT_FLOAT16, false, -1);
    ASSERT_EQ(Run(built.graph), SUCCESS);
    EXPECT_EQ(CountType(built.graph, "AddLayerNorm"), 1U);
    EXPECT_EQ(CountType(built.graph, "LayerNorm"), 0U);
    EXPECT_EQ(CountType(built.graph, "Add"), 0U);
    EXPECT_EQ(CountType(built.graph, "Cast"), 2U);
    GNode fused = FindType(built.graph, "AddLayerNorm");
    TensorDesc gammaDesc;
    TensorDesc betaDesc;
    ASSERT_EQ(fused.GetInputDesc(2, gammaDesc), GRAPH_SUCCESS);
    ASSERT_EQ(fused.GetInputDesc(3, betaDesc), GRAPH_SUCCESS);
    // Match legacy's cached pre-Cast descriptors; the Cast outputs remain fp16.
    EXPECT_EQ(gammaDesc.GetDataType(), DT_FLOAT);
    EXPECT_EQ(betaDesc.GetDataType(), DT_FLOAT);
}

TEST_F(AddLayerNormGeneralFusionPassTest, p2_bf16_middle_cast_fuses_and_restores_float_y)
{
    auto built = BuildLayerNormGraph(DT_BF16, true, -1);
    ASSERT_EQ(Run(built.graph), SUCCESS);
    EXPECT_EQ(CountType(built.graph, "AddLayerNorm"), 1U);
    EXPECT_EQ(CountType(built.graph, "LayerNorm"), 0U);
    EXPECT_EQ(CountType(built.graph, "Cast"), 3U);
    GNode fused = FindType(built.graph, "AddLayerNorm");
    TensorDesc yDesc;
    ASSERT_EQ(fused.GetOutputDesc(kY, yDesc), GRAPH_SUCCESS);
    EXPECT_EQ(yDesc.GetDataType(), DT_BF16);
}

TEST_F(AddLayerNormGeneralFusionPassTest, p1_non_last_axis_is_rejected)
{
    auto built = BuildLayerNormGraph(DT_FLOAT16, false, 1);
    EXPECT_EQ(Run(built.graph), GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountType(built.graph, "AddLayerNorm"), 0U);
}

TEST_F(AddLayerNormGeneralFusionPassTest, add_external_consumer_is_rerouted_to_fused_x)
{
    auto built = BuildLayerNormGraph(DT_FLOAT16, false, -1, true, false);
    ASSERT_EQ(Run(built.graph), SUCCESS);
    GNode fused = FindType(built.graph, "AddLayerNorm");
    bool additionalOutput = false;
    ASSERT_EQ(fused.GetAttr(AscendString("additional_output"), additionalOutput), GRAPH_SUCCESS);
    EXPECT_TRUE(additionalOutput);
    for (const auto& node : built.graph->GetAllNodes()) {
        AscendString name;
        node.GetName(name);
        if (name.GetString() != nullptr && built.sideName == name.GetString()) {
            auto producer = node.GetInDataNodesAndPortIndexs(0);
            ASSERT_NE(producer.first, nullptr);
            EXPECT_EQ(TypeOf(*producer.first), "AddLayerNorm");
            EXPECT_EQ(producer.second, 3);
        }
    }
}

TEST_F(AddLayerNormGeneralFusionPassTest, p1_layer_norm_v3_bf16_fuses)
{
    GraphPtr graph = BuildLayerNormV3Graph();
    ASSERT_EQ(Run(graph), SUCCESS);
    EXPECT_EQ(CountType(graph, "AddLayerNorm"), 1U);
    EXPECT_EQ(CountType(graph, "LayerNormV3"), 0U);
}

TEST_F(AddLayerNormGeneralFusionPassTest, p1_v4_missing_beta_inherits_gamma_dtype)
{
    SetNpuArch("3510");
    GraphPtr graph = BuildLayerNormV4OptionalGraph(true);
    const Status status = Run(graph);
    SetNpuArch("3510");
    ASSERT_EQ(status, SUCCESS);
    EXPECT_EQ(CountType(graph, "Fill"), 1U);
    EXPECT_EQ(CountType(graph, "Cast"), 0U);
    GNode fused = FindType(graph, "AddLayerNorm");
    TensorDesc gammaDesc;
    TensorDesc betaDesc;
    ASSERT_EQ(fused.GetInputDesc(2, gammaDesc), GRAPH_SUCCESS);
    ASSERT_EQ(fused.GetInputDesc(3, betaDesc), GRAPH_SUCCESS);
    EXPECT_EQ(gammaDesc.GetDataType(), DT_FLOAT16);
    EXPECT_EQ(betaDesc.GetDataType(), DT_FLOAT16);
}

TEST_F(AddLayerNormGeneralFusionPassTest, p1_preserves_external_control_edges)
{
    // Include a replacement with only AddLayerNorm and one containing both
    // input scale Casts and an output Cast. The framework must constrain all.
    for (const bool withMiddleCast : {false, true}) {
        const std::vector<int64_t> xDims = {2, 8, 256};
        const std::vector<int64_t> scaleDims = {256};
        const TensorDesc xDesc = MakeDesc(DT_FLOAT16, xDims);
        const TensorDesc scaleDesc = MakeDesc(withMiddleCast ? DT_FLOAT : DT_FLOAT16, scaleDims);
        const TensorDesc floatDesc = MakeDesc(DT_FLOAT, xDims);

        es::EsGraphBuilder builder("add_layer_norm_control_edge_test");
        auto x1 = builder.CreateInput(0, "x1", DT_FLOAT16, FORMAT_ND, xDims);
        auto x2 = builder.CreateInput(1, "x2", DT_FLOAT16, FORMAT_ND, xDims);
        auto gamma = builder.CreateInput(2, "gamma", withMiddleCast ? DT_FLOAT : DT_FLOAT16, FORMAT_ND, scaleDims);
        auto beta = builder.CreateInput(3, "beta", withMiddleCast ? DT_FLOAT : DT_FLOAT16, FORMAT_ND, scaleDims);
        auto add = es::Add(x1, x2);
        auto normInput = add;
        if (withMiddleCast) {
            normInput = es::Cast(add, DT_FLOAT);
            SetInput(normInput, 0, xDesc);
            SetOutput(normInput, floatDesc);
        }
        auto layerNorm = es::LayerNorm(normInput, gamma, beta, -1, -1, 1.0e-5F);
        auto controlSource = es::Add(x1, x1);
        auto controlTarget = es::Add(x2, x2);
        SetOutput(x1, xDesc);
        SetOutput(x2, xDesc);
        SetOutput(gamma, scaleDesc);
        SetOutput(beta, scaleDesc);
        SetInput(add, 0, xDesc);
        SetInput(add, 1, xDesc);
        SetOutput(add, xDesc);
        SetInput(layerNorm.y, 0, withMiddleCast ? floatDesc : xDesc);
        SetInput(layerNorm.y, 1, scaleDesc);
        SetInput(layerNorm.y, 2, scaleDesc);
        SetOutput(layerNorm.y, withMiddleCast ? floatDesc : xDesc);
        SetOutput(layerNorm.mean, floatDesc);
        SetOutput(layerNorm.variance, floatDesc);
        SetInput(controlSource, 0, xDesc);
        SetInput(controlSource, 1, xDesc);
        SetOutput(controlSource, xDesc);
        SetInput(controlTarget, 0, xDesc);
        SetInput(controlTarget, 1, xDesc);
        SetOutput(controlTarget, xDesc);

        GraphPtr graph = builder.BuildAndReset(
            {layerNorm.y, layerNorm.mean, layerNorm.variance, controlSource, controlTarget});
        ASSERT_NE(graph, nullptr);
        const std::string sourceName = NameOf(*controlSource.GetProducer());
        const std::string targetName = NameOf(*controlTarget.GetProducer());
        ASSERT_EQ(graph->AddControlEdge(*controlSource.GetProducer(), *add.GetProducer()), GRAPH_SUCCESS);
        ASSERT_EQ(graph->AddControlEdge(*layerNorm.y.GetProducer(), *controlTarget.GetProducer()), GRAPH_SUCCESS);

        ASSERT_EQ(Run(graph), SUCCESS);
        GNode fused = FindType(graph, "AddLayerNorm");
        // Replace inherits the complete boundary through control relays. Verify
        // the ordering rather than requiring legacy's direct-edge topology.
        bool sourceReachesFused = ContainsNodeName(fused.GetInControlNodes(), sourceName);
        for (const auto& input : fused.GetInControlNodes()) {
            if (input != nullptr && ContainsNodeName(input->GetInControlNodes(), sourceName)) {
                sourceReachesFused = true;
            }
        }
        bool fusedReachesTarget = ContainsNodeName(fused.GetOutControlNodes(), targetName);
        for (const auto& output : fused.GetOutControlNodes()) {
            if (output != nullptr && ContainsNodeName(output->GetOutControlNodes(), targetName)) {
                fusedReachesTarget = true;
            }
        }
        EXPECT_TRUE(sourceReachesFused);
        EXPECT_TRUE(fusedReachesTarget);
        const auto sourceNode = graph->FindNodeByName(AscendString(sourceName.c_str()));
        const auto targetNode = graph->FindNodeByName(AscendString(targetName.c_str()));
        ASSERT_NE(sourceNode, nullptr);
        ASSERT_NE(targetNode, nullptr);
        for (const auto& node : graph->GetDirectNode()) {
            if (TypeOf(node) == "AddLayerNorm" || TypeOf(node) == "Cast") {
                EXPECT_TRUE(HasExecutionPath(*sourceNode, node)) << NameOf(node);
                EXPECT_TRUE(HasExecutionPath(node, *targetNode)) << NameOf(node);
            }
        }
        EXPECT_EQ(Run(graph), GRAPH_NOT_CHANGED);
    }
}

} // namespace
