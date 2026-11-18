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
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"
#include "../../../op_graph/rms_norm_grad_quant_proto.h"

class RmsNormGradQuant : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RmsNormGradQuant Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RmsNormGradQuant Proto Test TearDown" << std::endl; }
};

TEST_F(RmsNormGradQuant, RmsNormGradQuant_infershape_case_0)
{
    ge::op::RmsNormGradQuant op;

    op.UpdateInputDesc("dy", create_desc({4, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({4, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({4}, ge::DT_FLOAT));
    op.UpdateInputDesc("gamma", create_desc({8}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_dx_desc = op.GetOutputDesc(0);
    auto output_dgamma_desc = op.GetOutputDesc(1);
    std::vector<int64_t> expected_dx_shape = {4, 1, 8};
    std::vector<int64_t> expected_dgamma_shape = {8};
    EXPECT_EQ(output_dx_desc.GetShape().GetDims(), expected_dx_shape);
    EXPECT_EQ(output_dgamma_desc.GetShape().GetDims(), expected_dgamma_shape);
}

TEST_F(RmsNormGradQuant, RmsNormGradQuant_infershape_case_1_with_optional)
{
    ge::op::RmsNormGradQuant op;

    op.UpdateInputDesc("dy", create_desc({16, 8192}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({16, 8192}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("gamma", create_desc({8192}, ge::DT_FLOAT));
    op.UpdateInputDesc("scales_x", create_desc({1}, ge::DT_FLOAT));
    op.UpdateInputDesc("offset_x", create_desc({1}, ge::DT_INT32));

    op.SetAttr("quant_mode", "static");
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int>(ge::DT_HIFLOAT8));
    Runtime2TestParam param{{"quant_mode", "div_mode", "dst_type"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_dx_desc = op.GetOutputDesc(0);
    auto output_dgamma_desc = op.GetOutputDesc(1);
    std::vector<int64_t> expected_dx_shape = {16, 8192};
    std::vector<int64_t> expected_dgamma_shape = {8192};
    EXPECT_EQ(output_dx_desc.GetShape().GetDims(), expected_dx_shape);
    EXPECT_EQ(output_dgamma_desc.GetShape().GetDims(), expected_dgamma_shape);
}

TEST_F(RmsNormGradQuant, RmsNormGradQuant_InferDtype_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGradQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGradQuant")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT16;
        ge::DataType output_ref = ge::DT_INT8;
        ge::DataType dgamma_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(4)
                                  .NodeIoNum(4, 2)
                                  .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .InputDataTypes({&input_ref, &input_ref, &input_ref, &input_ref})
                                  .OutputDataTypes({&output_ref, &dgamma_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), input_ref);
        EXPECT_EQ(context->GetOutputDataType(0), output_ref);
        EXPECT_EQ(context->GetOutputDataType(1), dgamma_ref);
    }
}

// Coverage: infershape.cpp InferDataType with dst_type attr (dstTypePtr != nullptr branch)
TEST_F(RmsNormGradQuant, RmsNormGradQuant_InferDtype_with_dst_type_attr)
{
    ge::op::RmsNormGradQuant op;

    op.UpdateInputDesc("dy", create_desc({16, 8192}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({16, 8192}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({16}, ge::DT_FLOAT));
    op.UpdateInputDesc("gamma", create_desc({8192}, ge::DT_FLOAT));
    op.UpdateInputDesc("scales_x", create_desc({1}, ge::DT_FLOAT));
    op.UpdateInputDesc("offset_x", create_desc({1}, ge::DT_INT32));

    op.SetAttr("quant_mode", "static");
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", static_cast<int>(ge::DT_HIFLOAT8));
    Runtime2TestParam param{{"quant_mode", "div_mode", "dst_type"}, {}, {}};
    EXPECT_EQ(InferDataTypeTest(op, param), ge::GRAPH_SUCCESS);
}

TEST_F(RmsNormGradQuant, RmsNormGradQuant_infershape_bf16_case)
{
    ge::op::RmsNormGradQuant op;

    op.UpdateInputDesc("dy", create_desc({8, 64}, ge::DT_BF16));
    op.UpdateInputDesc("x", create_desc({8, 64}, ge::DT_BF16));
    op.UpdateInputDesc("rstd", create_desc({8}, ge::DT_FLOAT));
    op.UpdateInputDesc("gamma", create_desc({64}, ge::DT_BF16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);

    auto output_dx_desc = op.GetOutputDesc(0);
    auto output_dgamma_desc = op.GetOutputDesc(1);
    std::vector<int64_t> expected_dx_shape = {8, 64};
    std::vector<int64_t> expected_dgamma_shape = {64};
    EXPECT_EQ(output_dx_desc.GetShape().GetDims(), expected_dx_shape);
    EXPECT_EQ(output_dgamma_desc.GetShape().GetDims(), expected_dgamma_shape);
}

namespace {
constexpr size_t INPUT_COUNT = 6;
const std::array<const char*, INPUT_COUNT> INPUT_NAMES = {"dy", "x", "rstd", "gamma", "scales_x", "offset_x"};

struct EmptyInferCase {
    std::string name;
    std::array<std::vector<int64_t>, INPUT_COUNT> shapes = {{{0, 64}, {0, 64}, {0}, {64}, {1}, {1}}};
    ge::graphStatus expected = ge::GRAPH_SUCCESS;
    std::array<ge::DataType, INPUT_COUNT> dtypes = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT,
                                                    ge::DT_FLOAT,   ge::DT_FLOAT,   ge::DT_INT32};
    const char* quantMode = "static";
    int64_t dstType = ge::DT_INT8;
    bool hasOffset = true;
    bool hasAttrs = true;
    std::string soc = "Ascend950";
    std::string arch = "3510";
    bool hasPlatform = true;
};

std::vector<EmptyInferCase> MakeEmptyInferCases()
{
    std::vector<EmptyInferCase> cases = {
        {"empty_batch"},
        {"empty_gamma", {{{2, 0}, {2, 0}, {2}, {0}, {1}, {1}}}},
        {"both_empty", {{{0, 0}, {0, 0}, {0}, {0}, {1}, {1}}}},
        {"multidimensional_empty_batch", {{{2, 0, 3, 5}, {2, 0, 3, 5}, {2, 0}, {3, 5}, {1}, {1}}}},
        {"multidimensional_empty_gamma", {{{2, 3, 0, 5}, {2, 3, 0, 5}, {2, 3}, {0, 5}, {1}, {1}}}},
        {"max_rstd_rank",
         {{{0, 1, 1, 1, 1, 1, 1, 64}, {0, 1, 1, 1, 1, 1, 1, 64}, {0, 1, 1, 1, 1, 1, 1}, {64}, {1}, {1}}}},
        {"max_gamma_rank",
         {{{0, 1, 1, 1, 1, 1, 1, 64}, {0, 1, 1, 1, 1, 1, 1, 64}, {0}, {1, 1, 1, 1, 1, 1, 64}, {1}, {1}}}},
        {"nonempty", {{{2, 64}, {2, 64}, {2}, {64}, {1}, {1}}}},
        {"nonempty_legacy_shape_inference", {{{4, 1, 8}, {4, 1, 8}, {4}, {8}, {1}, {1}}}},
        {"dynamic_dimensions", {{{-1, 64}, {-1, 64}, {-1}, {64}, {1}, {1}}}},
        {"dynamic_empty_prefix", {{{0, -1, 64}, {0, -1, 64}, {0, -1}, {64}, {1}, {1}}}},
        {"dynamic_empty_suffix", {{{2, 0, -1}, {2, 0, -1}, {2}, {0, -1}, {1}, {1}}}},
        {"dynamic_x_dimension", {{{0, 64}, {0, -1}, {0}, {64}, {1}, {1}}}},
        {"unknown_rank", {{{-2}, {-2}, {-2}, {-2}, {1}, {1}}}},
        {"unknown_rank_with_empty_rstd", {{{-2}, {-2}, {0}, {64}, {1}, {1}}}},
        {"empty_batch_unknown_rstd_rank", {{{0, 64}, {0, 64}, {-2}, {64}, {1}, {1}}}},
        {"empty_batch_unknown_gamma_rank", {{{0, 64}, {0, 64}, {0}, {-2}, {1}, {1}}}},
        {"dynamic_known_x_mismatch", {{{0, -1, 64}, {0, -1, 32}, {0, -1}, {64}, {1}, {1}}}, ge::GRAPH_FAILED},
        {"dynamic_known_rstd_mismatch", {{{0, 2, 64}, {0, 2, 64}, {1, -1}, {64}, {1}, {1}}}, ge::GRAPH_FAILED},
        {"dynamic_known_gamma_mismatch", {{{0, 2, 64}, {0, 2, 64}, {0}, {-1, 32}, {1}, {1}}}, ge::GRAPH_FAILED},
        {"dynamic_x_gamma_conflict", {{{0, -1, 0}, {0, 32, 0}, {0}, {64, 0}, {1}, {1}}}, ge::GRAPH_FAILED},
        {"dynamic_x_rstd_conflict", {{{-1, 0, 64}, {32, 0, 64}, {64, 0}, {64}, {1}, {1}}}, ge::GRAPH_FAILED},
        {"dynamic_x_gamma_compatible", {{{0, -1, 0}, {0, 32, 0}, {0}, {32, 0}, {1}, {1}}}},
        {"dynamic_x_rstd_compatible", {{{-1, 0, 64}, {32, 0, 64}, {32, 0}, {64}, {1}, {1}}}},
        {"dynamic_both_unknown_compatible", {{{0, -1, 0}, {0, -1, 0}, {0}, {64, 0}, {1}, {1}}}},
        {"dynamic_x_unknown_rank", {{{0, -1, 0}, {-2}, {0}, {64, 0}, {1}, {1}}}},
        {"unknown_dy_rank_gamma_conflict", {{{-2}, {0, 32, 0}, {0}, {64, 0}, {1}, {1}}}, ge::GRAPH_FAILED},
        {"unknown_dy_rank_compatible", {{{-2}, {0, 32, 0}, {0}, {32, 0}, {1}, {1}}}},
        {"unknown_dy_rank_sum_conflict", {{{-2}, {0, 32, 0}, {0}, {0}, {1}, {1}}}, ge::GRAPH_FAILED},
        {"unknown_dy_rank_nonempty_x_conflict", {{{-2}, {2, 32}, {2}, {0}, {1}, {1}}}, ge::GRAPH_FAILED},
        {"unknown_rstd_rank_gamma_conflict", {{{0, -1, 0}, {0, 32, 0}, {-2}, {64, 0}, {1}, {1}}}, ge::GRAPH_FAILED},
        {"unknown_gamma_rank_rstd_conflict", {{{-1, 0, 64}, {32, 0, 64}, {64, 0}, {-2}, {1}, {1}}}, ge::GRAPH_FAILED},
        {"raw_scalar_gamma", {{{0, 1}, {0, 1}, {0}, {}, {1}, {1}}}, ge::GRAPH_FAILED},
        {"empty_gamma_x_mismatch", {{{2, 0}, {3, 0}, {2}, {0}, {1}, {1}}}, ge::GRAPH_FAILED},
    };
    auto noOffset = cases.front();
    noOffset.name = "empty_batch_without_offset";
    noOffset.hasOffset = false;
    cases.push_back(noOffset);
    auto defaultAttrs = cases.front();
    defaultAttrs.name = "empty_batch_default_attrs";
    defaultAttrs.hasAttrs = false;
    cases.push_back(defaultAttrs);

    struct InvalidShape {
        const char* name;
        size_t index;
        std::vector<int64_t> shape;
    };
    const std::vector<InvalidShape> invalidShapes = {{"x_shape", 1, {1, 64}},
                                                     {"rstd_prefix", 2, {1}},
                                                     {"gamma_suffix", 3, {32}},
                                                     {"rank_sum", 2, {0, 1}},
                                                     {"dy_scalar", 0, {}},
                                                     {"dy_rank_one", 0, {0}},
                                                     {"dy_rank_nine", 0, {0, 1, 1, 1, 1, 1, 1, 1, 64}},
                                                     {"rstd_scalar", 2, {}},
                                                     {"rstd_rank_eight", 2, {0, 1, 1, 1, 1, 1, 1, 1}},
                                                     {"gamma_rank_eight", 3, {1, 1, 1, 1, 1, 1, 1, 64}}};
    for (const auto& shape : invalidShapes) {
        auto invalid = cases.front();
        invalid.name = shape.name;
        invalid.shapes[shape.index] = shape.shape;
        if (shape.index == 0) {
            invalid.shapes[1] = shape.shape;
        }
        invalid.expected = ge::GRAPH_FAILED;
        cases.push_back(invalid);
    }
    const std::vector<std::vector<int64_t>> quantShapes = {{0}, {2}, {}, {1, 1}};
    for (const auto index : {4U, 5U}) {
        auto dynamic = cases.front();
        dynamic.name = std::string(INPUT_NAMES[index]) + "_dynamic_dimension";
        dynamic.shapes[index] = {-1};
        cases.push_back(dynamic);
        for (size_t i = 0; i < quantShapes.size(); ++i) {
            auto invalid = cases.front();
            invalid.name = std::string(INPUT_NAMES[index]) + "_shape_" + std::to_string(i);
            invalid.shapes[index] = quantShapes[i];
            invalid.expected = ge::GRAPH_FAILED;
            cases.push_back(invalid);
        }
    }
    for (size_t i = 0; i < INPUT_COUNT; ++i) {
        auto invalid = cases.front();
        invalid.name = "only_" + std::string(INPUT_NAMES[i]) + "_is_empty";
        invalid.shapes[0] = invalid.shapes[1] = {2, 64};
        invalid.shapes[2] = {2};
        invalid.shapes[i][0] = 0;
        invalid.expected = ge::GRAPH_FAILED;
        cases.push_back(invalid);
        invalid = cases.front();
        invalid.name = "unsupported_" + std::string(INPUT_NAMES[i]) + "_dtype";
        invalid.dtypes[i] = ge::DT_UINT8;
        invalid.expected = ge::GRAPH_FAILED;
        cases.push_back(invalid);
    }
    for (const auto index : {1U, 3U, 4U}) {
        auto invalid = cases.front();
        invalid.name = "mismatched_" + std::string(INPUT_NAMES[index]) + "_dtype";
        invalid.dtypes[index] = ge::DT_BF16;
        invalid.expected = ge::GRAPH_FAILED;
        cases.push_back(invalid);
    }
    for (const auto index : {3U, 4U}) {
        auto invalid = cases.front();
        invalid.name = "fp32_mismatched_" + std::string(INPUT_NAMES[index]) + "_dtype";
        invalid.dtypes[0] = invalid.dtypes[1] = ge::DT_FLOAT;
        invalid.dtypes[index] = ge::DT_FLOAT16;
        invalid.expected = ge::GRAPH_FAILED;
        cases.push_back(invalid);
    }
    for (const auto dtype : {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT}) {
        auto valid = cases.front();
        valid.name = "same_input_dtype_" + std::to_string(dtype);
        for (const auto index : {0U, 1U, 3U, 4U}) {
            valid.dtypes[index] = dtype;
        }
        valid.dstType = ge::DT_HIFLOAT8;
        cases.push_back(valid);
    }
    auto invalidMode = cases.front();
    invalidMode.name = "invalid_quant_mode";
    invalidMode.quantMode = "dynamic";
    invalidMode.expected = ge::GRAPH_FAILED;
    cases.push_back(invalidMode);
    auto invalidDst = cases.front();
    invalidDst.name = "invalid_dst_type";
    invalidDst.dstType = ge::DT_FLOAT;
    invalidDst.expected = ge::GRAPH_FAILED;
    cases.push_back(invalidDst);

    for (const auto* arch : {"9201", "9202"}) {
        auto regbase = invalidMode;
        regbase.name = "regbase_" + std::string(arch) + "_rejects_invalid_mode";
        regbase.arch = arch;
        cases.push_back(regbase);
    }
    for (const auto* soc : {"Ascend910B", "Ascend910_93", "Unknown"}) {
        auto legacy = invalidMode;
        legacy.name = std::string(soc) + "_preserves_empty_inference";
        legacy.soc = soc;
        legacy.arch = legacy.soc == "Unknown" ? "65535" : "2201";
        legacy.shapes[1] = {1, 32};
        legacy.dtypes.fill(ge::DT_UINT8);
        legacy.expected = ge::GRAPH_SUCCESS;
        cases.push_back(legacy);
    }
    auto unavailable = invalidMode;
    unavailable.name = "missing_platform_preserves_inference";
    unavailable.hasPlatform = false;
    unavailable.expected = ge::GRAPH_SUCCESS;
    cases.push_back(unavailable);
    return cases;
}

class RmsNormGradQuantEmptyInferTest : public testing::TestWithParam<EmptyInferCase> {
protected:
    void SetUp() override
    {
        auto& manager = fe::PlatformInfoManager::GeInstance();
        savedOptions_ = manager.opti_compilation_infos_;
        target_ = "RmsNormGradQuantEmptyInferTest_" + GetParam().soc;
        const auto found = manager.platform_infos_map_.find(target_);
        hadPlatform_ = found != manager.platform_infos_map_.end();
        if (hadPlatform_) {
            savedPlatform_ = found->second;
        }
        if (GetParam().hasPlatform) {
            fe::PlatFormInfos platform;
            ASSERT_TRUE(platform.Init());
            std::map<std::string, std::string> version = {{"NpuArch", GetParam().arch}};
            platform.SetPlatformRes("version", version);
            manager.platform_infos_map_[target_] = platform;
        } else {
            manager.platform_infos_map_.erase(target_);
        }
        fe::OptionalInfos options;
        ASSERT_TRUE(options.Init());
        options.SetSocVersion(target_);
        manager.SetOptionalCompilationInfo(options);
    }

    void TearDown() override
    {
        auto& manager = fe::PlatformInfoManager::GeInstance();
        manager.opti_compilation_infos_ = savedOptions_;
        if (hadPlatform_) {
            manager.platform_infos_map_[target_] = savedPlatform_;
        } else {
            manager.platform_infos_map_.erase(target_);
        }
    }

private:
    fe::OptionalInfos savedOptions_;
    fe::PlatFormInfos savedPlatform_;
    std::string target_;
    bool hadPlatform_ = false;
};

TEST_P(RmsNormGradQuantEmptyInferTest, InferShape)
{
    const auto& param = GetParam();
    ge::op::RmsNormGradQuant op;
    const size_t inputCount = param.hasOffset ? INPUT_COUNT : INPUT_COUNT - 1;
    for (size_t i = 0; i < inputCount; ++i) {
        ge::TensorDesc desc(ge::Shape(param.shapes[i]), ge::FORMAT_ND, param.dtypes[i]);
        desc.SetOriginShape(ge::Shape(param.shapes[i]));
        ASSERT_EQ(op.UpdateInputDesc(INPUT_NAMES[i], desc), ge::GRAPH_SUCCESS);
    }
    op.SetAttr("quant_mode", param.quantMode);
    op.SetAttr("div_mode", true);
    op.SetAttr("dst_type", param.dstType);
    Runtime2TestParam runtimeParam{
        {"quant_mode", "div_mode", "dst_type"}, {}, {1, 1, 1, 1, 1, param.hasOffset ? 1U : 0U}};
    if (!param.hasAttrs) {
        runtimeParam.attrs.clear();
    }
    ASSERT_EQ(InferShapeTest(op, runtimeParam), param.expected);
    if (param.expected == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), param.shapes[0]);
        EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), param.shapes[3]);
    }
}

INSTANTIATE_TEST_SUITE_P(EmptyInputValidation, RmsNormGradQuantEmptyInferTest, testing::ValuesIn(MakeEmptyInferCases()),
                         [](const testing::TestParamInfo<EmptyInferCase>& info) { return info.param.name; });
} // namespace
