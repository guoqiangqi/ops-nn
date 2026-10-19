/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_map_index_infershape.cpp
 * \brief
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"

// UT stub for rtGetSocSpec: IsDav3510Arch gates on this API; the weak definition in the
// executable feeds the arch from the ASCEND_NPU_ARCH env variable (opbase runtime_stub convention).
extern "C" {
typedef int32_t rtError_t;
static const int32_t RT_ERROR_NONE = 0;
rtError_t rtGetSocSpec(const char* label, const char* key, char* val, const uint32_t maxLen);
}

__attribute__((weak)) rtError_t rtGetSocSpec(const char* label, const char* key, char* val, const uint32_t maxLen)
{
    const char* arch = std::getenv("ASCEND_NPU_ARCH");
    if (arch == nullptr || std::strcmp(label, "version") != 0 || std::strcmp(key, "NpuArch") != 0) {
        return static_cast<rtError_t>(1);
    }
    (void)std::snprintf(val, maxLen, "%s", arch);
    return RT_ERROR_NONE;
}

static void SetNpuArch(const char* arch) { (void)setenv("ASCEND_NPU_ARCH", arch, 1); }

class MapIndexInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { SetNpuArch("3510"); }
    void SetUp() override { SetNpuArch("3510"); }

    static void TearDownTestCase() { std::cout << "MapIndexInfershapeTest TearDown" << std::endl; }
};

TEST_F(MapIndexInfershapeTest, map_index_infershape_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape input_shape_0 = {8};
    gert::Shape input_shape_1 = {24};
    gert::Shape input_shape_2 = {3};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&input_shape_0, &input_shape_1, &input_shape_2})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputShape(0)->GetDimNum(), 0);
}

TEST_F(MapIndexInfershapeTest, map_index_inferdatatype_test)
{
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType inputDtype = ge::DT_INT32;
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(3, 1)
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&inputDtype, &inputDtype, &inputDtype})
                      .OutputDataTypes({&outputDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT32);
}

TEST_F(MapIndexInfershapeTest, map_index_infershape_invalid_x_dim_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape input_shape_0 = {8, 4};
    gert::Shape input_shape_1 = {24};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&input_shape_0, &input_shape_1, nullptr})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MapIndexInfershapeTest, map_index_infershape_not_multiple_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape input_shape_0 = {8};
    gert::Shape input_shape_1 = {25};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&input_shape_0, &input_shape_1, nullptr})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MapIndexInfershapeTest, map_index_infershape_level_index_len_mismatch_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape input_shape_0 = {8};
    gert::Shape input_shape_1 = {24};
    gert::Shape input_shape_2 = {4}; // 24 / 8 = 3，长度不符

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&input_shape_0, &input_shape_1, &input_shape_2})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MapIndexInfershapeTest, map_index_infershape_unknown_level_index_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape input_shape_0 = {8};
    gert::Shape input_shape_1 = {24};
    gert::Shape input_shape_2 = {-1}; // 动态维：1.0 口径跳过 level_index 长度校验

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&input_shape_0, &input_shape_1, &input_shape_2})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputShape(0)->GetDimNum(), 0);
}

TEST_F(MapIndexInfershapeTest, map_index_infershape_unknown_data_seq_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape input_shape_0 = {8};
    gert::Shape input_shape_1 = {-1}; // 动态维：不支持动态场景，显式拒绝

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&input_shape_0, &input_shape_1, nullptr})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MapIndexInfershapeTest, map_index_infershape_unknown_x_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape input_shape_0 = {-1}; // x 为动态维：不支持动态场景，显式拒绝
    gert::Shape input_shape_1 = {24};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&input_shape_0, &input_shape_1, nullptr})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MapIndexInfershapeTest, map_index_infershape_unknown_rank_x_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape input_shape_0 = {-2}; // x 为未知秩：不支持动态场景，显式拒绝
    gert::Shape input_shape_1 = {24};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&input_shape_0, &input_shape_1, nullptr})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MapIndexInfershapeTest, map_index_infershape_unknown_rank_data_seq_test)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MapIndex")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape input_shape_0 = {8};
    gert::Shape input_shape_1 = {-2}; // data_seq 为未知秩：不支持动态场景，显式拒绝

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&input_shape_0, &input_shape_1, nullptr})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
