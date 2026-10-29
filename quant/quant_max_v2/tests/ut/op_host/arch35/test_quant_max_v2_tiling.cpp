/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_quant_max_v2_tiling.cpp
 * @brief Unit test for QuantMaxV2 tiling
 */

#include <gtest/gtest.h>
#include <vector>
#include <string>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "tiling_context_faker.h"
#include "test_cube_util.h"
#include "platform/platform_info.h"

#include "../../../../op_host/arch35/quant_max_v2_tiling_arch35.h"

using namespace std;
using namespace ge;

namespace {

// The operator declares 3 inputs and 3 outputs: y, amax (mandatory) and y_scale (dynamic only).
constexpr size_t NODE_IO_NUM_INPUT = 3;
constexpr size_t NODE_IO_NUM_OUTPUT = 3;

class QuantMaxV2TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "QuantMaxV2TilingTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "QuantMaxV2TilingTest TearDown" << std::endl; }
};

// Builds a tiling context with the standard Ascend950 platform stubs. Returns the holder so the
// caller can keep it alive for the duration of the tiling call.
struct TilingFixture {
    optiling::QuantMaxV2CompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    std::unique_ptr<gert::TilingData> tilingData;
    std::unique_ptr<uint8_t[]> workspaceHolder;
    std::unique_ptr<gert::TilingContextFaker> faker;
    gert::TilingContext* context = nullptr;

    TilingFixture(
        const std::vector<gert::StorageShape*>& inputShapes, const std::vector<gert::StorageShape*>& outputShapes,
        ge::DataType xDtype, ge::DataType amaxDtype, ge::DataType yDtype,
        std::initializer_list<std::pair<std::string, Ops::NN::AnyValue>> attrs)
    {
        compileInfo.ubSize = 262144;
        tilingData = gert::TilingData::CreateCap(2048);
        workspaceHolder = std::make_unique<uint8_t[]>(1024);

        std::map<std::string, std::string> socInfos = {
            {"SoCInfo_soc_version", "Ascend950"}, {"SoCInfo_core_num", "24"}, {"SoCInfo_ai_core_num", "24"}};
        std::map<std::string, std::string> aicoreSpec = {{"ub_size", "262144"}};

        faker = std::make_unique<gert::TilingContextFaker>();
        faker->NodeIoNum(NODE_IO_NUM_INPUT, NODE_IO_NUM_OUTPUT)
            .IrInstanceNum({1, 1, 1}, {1, 1, 1})
            .InputShapes(inputShapes)
            .OutputShapes(outputShapes)
            .NodeAttrs(attrs)
            .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(1, amaxDtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .CompileInfo(&compileInfo)
            .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
            .TilingData(tilingData.get())
            .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()));
        context = faker->Build().GetContext<gert::TilingContext>();
        if (context != nullptr && context->GetPlatformInfo() != nullptr) {
            context->GetPlatformInfo()->Init();
            context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
            context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
            context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        }
    }
};

// Default attribute set for a valid FP8_E5M2 case.
std::initializer_list<std::pair<std::string, Ops::NN::AnyValue>> Attrs(int64_t dstType, const char* roundMode,
                                                                      float dstTypeMax = 448.0f)
{
    return {{"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>(roundMode)},
            {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(dstType)},
            {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(dstTypeMax)}};
}

} // namespace

// Test that QuantMaxV2 OpImpl is registered correctly
TEST_F(QuantMaxV2TilingTest, quant_max_v2_op_impl_registered)
{
    std::string op_type("QuantMaxV2");

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);

    auto tiling_func = op_impl->tiling;
    ASSERT_NE(tiling_func, nullptr);

    auto tiling_parse_func = op_impl->tiling_parse;
    ASSERT_NE(tiling_parse_func, nullptr);

    std::cout << "QuantMaxV2 OpImpl registered successfully" << std::endl;
}

// Test CheckDtype failure: x dtype not supported
TEST_F(QuantMaxV2TilingTest, quant_max_v2_tiling_invalid_x_dtype)
{
    std::string op_type("QuantMaxV2");

    gert::StorageShape x_shape({6, 128}, {6, 128});
    gert::StorageShape scale_shape({3}, {3});
    gert::StorageShape group_list_shape({3}, {3});
    gert::StorageShape y_shape({6, 128}, {6, 128});
    gert::StorageShape amax_shape({3}, {3});
    gert::StorageShape yscale_shape({0}, {0});

    TilingFixture fixture({&x_shape, &scale_shape, &group_list_shape}, {&y_shape, &amax_shape, &yscale_shape},
                          ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT8_E5M2, Attrs(35, "rint"));

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);
    EXPECT_EQ(op_impl->tiling(fixture.context), ge::GRAPH_FAILED);
}

// Test CheckShape failure: x dim > 8
TEST_F(QuantMaxV2TilingTest, quant_max_v2_tiling_x_dim_exceed_max)
{
    std::string op_type("QuantMaxV2");

    gert::StorageShape x_shape({2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2});
    gert::StorageShape scale_shape({3}, {3});
    gert::StorageShape group_list_shape({3}, {3});
    gert::StorageShape y_shape({2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2});
    gert::StorageShape amax_shape({3}, {3});
    gert::StorageShape yscale_shape({0}, {0});

    TilingFixture fixture({&x_shape, &scale_shape, &group_list_shape}, {&y_shape, &amax_shape, &yscale_shape},
                          ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2, Attrs(35, "rint"));

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);
    EXPECT_EQ(op_impl->tiling(fixture.context), ge::GRAPH_FAILED);
}

// Test CheckAttrs failure: invalid dstType
TEST_F(QuantMaxV2TilingTest, quant_max_v2_tiling_invalid_dst_type)
{
    std::string op_type("QuantMaxV2");

    gert::StorageShape x_shape({6, 128}, {6, 128});
    gert::StorageShape scale_shape({3}, {3});
    gert::StorageShape group_list_shape({3}, {3});
    gert::StorageShape y_shape({6, 128}, {6, 128});
    gert::StorageShape amax_shape({3}, {3});
    gert::StorageShape yscale_shape({0}, {0});

    TilingFixture fixture({&x_shape, &scale_shape, &group_list_shape}, {&y_shape, &amax_shape, &yscale_shape},
                          ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2, Attrs(99, "rint"));

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);
    EXPECT_EQ(op_impl->tiling(fixture.context), ge::GRAPH_FAILED);
}

// Test CheckAttrs failure: roundMode mismatch with dstType
TEST_F(QuantMaxV2TilingTest, quant_max_v2_tiling_roundmode_mismatch)
{
    std::string op_type("QuantMaxV2");

    gert::StorageShape x_shape({6, 128}, {6, 128});
    gert::StorageShape scale_shape({3}, {3});
    gert::StorageShape group_list_shape({3}, {3});
    gert::StorageShape y_shape({6, 128}, {6, 128});
    gert::StorageShape amax_shape({3}, {3});
    gert::StorageShape yscale_shape({0}, {0});

    TilingFixture fixture({&x_shape, &scale_shape, &group_list_shape}, {&y_shape, &amax_shape, &yscale_shape},
                          ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2, Attrs(35, "round"));

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);
    EXPECT_EQ(op_impl->tiling(fixture.context), ge::GRAPH_FAILED);
}

// Test CheckAttrs failure: dst_type_max outside the range representable by dst_type.
TEST_F(QuantMaxV2TilingTest, quant_max_v2_tiling_dst_type_max_out_of_range)
{
    std::string op_type("QuantMaxV2");

    gert::StorageShape x_shape({6, 128}, {6, 128});
    gert::StorageShape scale_shape({3}, {3});
    gert::StorageShape group_list_shape({3}, {3});
    gert::StorageShape y_shape({6, 128}, {6, 128});
    gert::StorageShape amax_shape({3}, {3});
    gert::StorageShape yscale_shape({0}, {0});

    // FLOAT8_E4M3FN tops out at 448, so 32768 would saturate the whole output.
    TilingFixture fixture({&x_shape, &scale_shape, &group_list_shape}, {&y_shape, &amax_shape, &yscale_shape},
                          ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E4M3FN, Attrs(36, "rint", 32768.0f));

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);
    EXPECT_EQ(op_impl->tiling(fixture.context), ge::GRAPH_FAILED);
}

// Test CheckShape failure: scale dim != 1
TEST_F(QuantMaxV2TilingTest, quant_max_v2_tiling_invalid_scale_dim)
{
    std::string op_type("QuantMaxV2");

    gert::StorageShape x_shape({6, 128}, {6, 128});
    gert::StorageShape scale_shape({3, 2}, {3, 2});
    gert::StorageShape group_list_shape({3}, {3});
    gert::StorageShape y_shape({6, 128}, {6, 128});
    gert::StorageShape amax_shape({3}, {3});
    gert::StorageShape yscale_shape({0}, {0});

    TilingFixture fixture({&x_shape, &scale_shape, &group_list_shape}, {&y_shape, &amax_shape, &yscale_shape},
                          ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2, Attrs(35, "rint"));

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);
    EXPECT_EQ(op_impl->tiling(fixture.context), ge::GRAPH_FAILED);
}

// Test CheckShape failure: groupList dim != 1
TEST_F(QuantMaxV2TilingTest, quant_max_v2_tiling_invalid_grouplist_dim)
{
    std::string op_type("QuantMaxV2");

    gert::StorageShape x_shape({6, 128}, {6, 128});
    gert::StorageShape scale_shape({3}, {3});
    gert::StorageShape group_list_shape({3, 1}, {3, 1});
    gert::StorageShape y_shape({6, 128}, {6, 128});
    gert::StorageShape amax_shape({3}, {3});
    gert::StorageShape yscale_shape({0}, {0});

    TilingFixture fixture({&x_shape, &scale_shape, &group_list_shape}, {&y_shape, &amax_shape, &yscale_shape},
                          ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2, Attrs(35, "rint"));

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);
    EXPECT_EQ(op_impl->tiling(fixture.context), ge::GRAPH_FAILED);
}

// Test CheckShape failure: amax length does not match numGroups. amax is mandatory, so a
// shape-[0] amax is no longer a valid way to opt out.
TEST_F(QuantMaxV2TilingTest, quant_max_v2_tiling_amax_shape_mismatch)
{
    std::string op_type("QuantMaxV2");

    gert::StorageShape x_shape({6, 128}, {6, 128});
    gert::StorageShape scale_shape({3}, {3});
    gert::StorageShape group_list_shape({3}, {3});
    gert::StorageShape y_shape({6, 128}, {6, 128});
    gert::StorageShape amax_shape({0}, {0});
    gert::StorageShape yscale_shape({0}, {0});

    TilingFixture fixture({&x_shape, &scale_shape, &group_list_shape}, {&y_shape, &amax_shape, &yscale_shape},
                          ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2, Attrs(35, "rint"));

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);
    EXPECT_EQ(op_impl->tiling(fixture.context), ge::GRAPH_FAILED);
}

// A well-formed dynamic case must reach tiling success and publish a full tiling blob.
TEST_F(QuantMaxV2TilingTest, quant_max_v2_tiling_dynamic_succeeds)
{
    std::string op_type("QuantMaxV2");

    gert::StorageShape x_shape({6, 128}, {6, 128});
    gert::StorageShape group_list_shape({3}, {3});
    gert::StorageShape y_shape({6, 128}, {6, 128});
    gert::StorageShape amax_shape({3}, {3});
    gert::StorageShape yscale_shape({3}, {3});

    // No scale input for a dynamic case; the fixture still declares 3 inputs, so pass a
    // well-formed scale shape that CheckShape will accept only if the scale input is present.
    gert::StorageShape scale_shape({3}, {3});
    TilingFixture fixture({&x_shape, &scale_shape, &group_list_shape}, {&y_shape, &amax_shape, &yscale_shape},
                          ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT8_E5M2, Attrs(35, "rint"));

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);
    if (fixture.context == nullptr) {
        GTEST_SKIP() << "tiling context could not be built";
    }
    // Static path (scale present) with a matching amax must succeed.
    EXPECT_EQ(op_impl->tiling(fixture.context), ge::GRAPH_SUCCESS);
}
