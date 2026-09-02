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
 * \file test_rnn_gen_mask_v2_infershape.cpp
 * \brief RnnGenMaskV2 infershape UT：验证输出shape推导为[T, B, hidden_size]、类型与x一致
 */

#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

using namespace ge;

class RnnGenMaskV2InfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RnnGenMaskV2InfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RnnGenMaskV2InfershapeTest TearDown" << std::endl; }
};

static void RunInfershapeCase(gert::StorageShape& seqLenShape, gert::StorageShape& xShape, gert::StorageShape& outShape,
                              ge::DataType xDtype, int64_t hiddenSize, ge::graphStatus expectRet,
                              const std::vector<int64_t>& expectShape)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 32;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RnnGenMaskV2")->infer_shape;
    auto inferDatatypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RnnGenMaskV2")->infer_datatype;
    ASSERT_NE(inferShapeFunc, nullptr);
    ASSERT_NE(inferDatatypeFunc, nullptr);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&seqLenShape, &xShape})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"hidden_size", Ops::NN::AnyValue::CreateFrom<int64_t>(hiddenSize)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), expectRet);
    if (expectRet != ge::GRAPH_SUCCESS) {
        return;
    }
    auto* outShapeRet = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(outShapeRet, nullptr);
    ASSERT_EQ(outShapeRet->GetDimNum(), expectShape.size());
    for (size_t i = 0; i < expectShape.size(); i++) {
        EXPECT_EQ(outShapeRet->GetDim(i), expectShape[i]);
    }

    auto dtypeHolder = gert::InferDataTypeContextFaker()
                           .NodeIoNum(2, 1)
                           .IrInstanceNum({1, 1})
                           .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(1, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeOutputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                           .Build();
    ASSERT_EQ(inferDatatypeFunc(dtypeHolder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtypeHolder.GetContext<gert::InferDataTypeContext>()->GetOutputDataType(0), xDtype);
}

TEST_F(RnnGenMaskV2InfershapeTest, infershape_fp32_basic)
{
    gert::StorageShape seqLenShape = {{4}, {4}};
    gert::StorageShape xShape = {{10, 4, 32}, {10, 4, 32}};
    gert::StorageShape outShape = {{}, {}};
    RunInfershapeCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 128, ge::GRAPH_SUCCESS, {10, 4, 128});
}

TEST_F(RnnGenMaskV2InfershapeTest, infershape_fp16_basic)
{
    gert::StorageShape seqLenShape = {{8}, {8}};
    gert::StorageShape xShape = {{6, 8, 16}, {6, 8, 16}};
    gert::StorageShape outShape = {{}, {}};
    RunInfershapeCase(seqLenShape, xShape, outShape, ge::DT_FLOAT16, 64, ge::GRAPH_SUCCESS, {6, 8, 64});
}

TEST_F(RnnGenMaskV2InfershapeTest, infershape_hidden_zero)
{
    gert::StorageShape seqLenShape = {{4}, {4}};
    gert::StorageShape xShape = {{10, 4, 32}, {10, 4, 32}};
    gert::StorageShape outShape = {{}, {}};
    RunInfershapeCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 0, ge::GRAPH_SUCCESS, {10, 4, 0});
}

TEST_F(RnnGenMaskV2InfershapeTest, infershape_x_dim_invalid)
{
    gert::StorageShape seqLenShape = {{4}, {4}};
    gert::StorageShape xShape = {{4}, {4}}; // 1维x不合法
    gert::StorageShape outShape = {{}, {}};
    RunInfershapeCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 128, ge::GRAPH_FAILED, {});
}

// x为2维：允许，取前两维作T/B（对齐canndev标杆）
TEST_F(RnnGenMaskV2InfershapeTest, infershape_x_2dim)
{
    gert::StorageShape seqLenShape = {{4}, {4}};
    gert::StorageShape xShape = {{10, 4}, {10, 4}};
    gert::StorageShape outShape = {{}, {}};
    RunInfershapeCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 128, ge::GRAPH_SUCCESS, {10, 4, 128});
}

// x为4维：允许，取前两维作T/B
TEST_F(RnnGenMaskV2InfershapeTest, infershape_x_4dim)
{
    gert::StorageShape seqLenShape = {{8}, {8}};
    gert::StorageShape xShape = {{6, 8, 16, 3}, {6, 8, 16, 3}};
    gert::StorageShape outShape = {{}, {}};
    RunInfershapeCase(seqLenShape, xShape, outShape, ge::DT_FLOAT16, 64, ge::GRAPH_SUCCESS, {6, 8, 64});
}

// seq_length为标量：允许（对齐canndev标杆的BlockLSTM兼容行为）
TEST_F(RnnGenMaskV2InfershapeTest, infershape_seq_len_scalar)
{
    gert::StorageShape seqLenShape = {{}, {}}; // 标量
    gert::StorageShape xShape = {{10, 1, 32}, {10, 1, 32}};
    gert::StorageShape outShape = {{}, {}};
    RunInfershapeCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 128, ge::GRAPH_SUCCESS, {10, 1, 128});
}

TEST_F(RnnGenMaskV2InfershapeTest, infershape_seq_len_dim_invalid)
{
    gert::StorageShape seqLenShape = {{2, 2}, {2, 2}};
    gert::StorageShape xShape = {{10, 4, 32}, {10, 4, 32}};
    gert::StorageShape outShape = {{}, {}};
    RunInfershapeCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, 128, ge::GRAPH_FAILED, {});
}

TEST_F(RnnGenMaskV2InfershapeTest, infershape_hidden_negative)
{
    gert::StorageShape seqLenShape = {{4}, {4}};
    gert::StorageShape xShape = {{10, 4, 32}, {10, 4, 32}};
    gert::StorageShape outShape = {{}, {}};
    RunInfershapeCase(seqLenShape, xShape, outShape, ge::DT_FLOAT, -1, ge::GRAPH_FAILED, {});
}
