/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_Bn3dTrainingUpdate_infershape.cpp
 * \brief InferShape UT for Bn3dTrainingUpdate operator.
 *
 * Schema (aligned to op_host/bn3d_training_update_infershape.cpp):
 *   Inputs  (7): x, sum, square_sum, scale, offset, mean, variance
 *   Outputs (5): y, mean_out, variance_out, batch_mean, batch_variance
 * InferShape contract:
 *   - y (output 0) follows x (input 0) shape
 *   - mean_out / variance_out / batch_mean / batch_variance (outputs 1..4)
 *     follow sum (input 1) shape
 */

#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/bn3d_training_update_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"

class Bn3dTrainingUpdateInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "Bn3dTrainingUpdate Infershape Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "Bn3dTrainingUpdate Infershape Test TearDown" << std::endl; }
};

// RANK=4 NCHW: x {2,3,4,5}, stats (C,) = {3}
TEST_F(Bn3dTrainingUpdateInfershapeTest, rank4_nchw_infershape_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("Bn3dTrainingUpdate"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Bn3dTrainingUpdate")->infer_shape;

    gert::Shape xShape = {2, 3, 4, 5};
    gert::Shape statShape = {3};
    gert::Shape yShape = {};
    gert::Shape meanOutShape = {};
    gert::Shape varianceOutShape = {};
    gert::Shape batchMeanShape = {};
    gert::Shape batchVarianceShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &statShape, &statShape, &statShape, &statShape, &statShape, &statShape})
                      .OutputShapes({&yShape, &meanOutShape, &varianceOutShape, &batchMeanShape, &batchVarianceShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto* inferCtx = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(inferCtx), ge::GRAPH_SUCCESS);
    // The faker copies the caller-provided shapes into internal Tensors, so the
    // inferred results must be read back from the context.
    EXPECT_EQ(*inferCtx->GetOutputShape(0), *inferCtx->GetInputShape(0));
    EXPECT_EQ(*inferCtx->GetOutputShape(1), *inferCtx->GetInputShape(1));
    EXPECT_EQ(*inferCtx->GetOutputShape(2), *inferCtx->GetInputShape(1));
    EXPECT_EQ(*inferCtx->GetOutputShape(3), *inferCtx->GetInputShape(1));
    EXPECT_EQ(*inferCtx->GetOutputShape(4), *inferCtx->GetInputShape(1));
}

// RANK=5 NCDHW: x {2,3,4,5,6}, stats (C,) = {3}
TEST_F(Bn3dTrainingUpdateInfershapeTest, rank5_ncdhw_infershape_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("Bn3dTrainingUpdate"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Bn3dTrainingUpdate")->infer_shape;

    gert::Shape xShape = {2, 3, 4, 5, 6};
    gert::Shape statShape = {3};
    gert::Shape yShape = {};
    gert::Shape meanOutShape = {};
    gert::Shape varianceOutShape = {};
    gert::Shape batchMeanShape = {};
    gert::Shape batchVarianceShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &statShape, &statShape, &statShape, &statShape, &statShape, &statShape})
                      .OutputShapes({&yShape, &meanOutShape, &varianceOutShape, &batchMeanShape, &batchVarianceShape})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto* inferCtx = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(inferCtx), ge::GRAPH_SUCCESS);
    // The faker copies the caller-provided shapes into internal Tensors, so the
    // inferred results must be read back from the context.
    EXPECT_EQ(*inferCtx->GetOutputShape(0), *inferCtx->GetInputShape(0));
    EXPECT_EQ(*inferCtx->GetOutputShape(1), *inferCtx->GetInputShape(1));
    EXPECT_EQ(*inferCtx->GetOutputShape(2), *inferCtx->GetInputShape(1));
    EXPECT_EQ(*inferCtx->GetOutputShape(3), *inferCtx->GetInputShape(1));
    EXPECT_EQ(*inferCtx->GetOutputShape(4), *inferCtx->GetInputShape(1));
}

// RANK=4 FLOAT32: x {1,4,8,8}, stats (C,) = {4}
TEST_F(Bn3dTrainingUpdateInfershapeTest, rank4_float32_infershape_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("Bn3dTrainingUpdate"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Bn3dTrainingUpdate")->infer_shape;

    gert::Shape xShape = {1, 4, 8, 8};
    gert::Shape statShape = {4};
    gert::Shape yShape = {};
    gert::Shape meanOutShape = {};
    gert::Shape varianceOutShape = {};
    gert::Shape batchMeanShape = {};
    gert::Shape batchVarianceShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &statShape, &statShape, &statShape, &statShape, &statShape, &statShape})
                      .OutputShapes({&yShape, &meanOutShape, &varianceOutShape, &batchMeanShape, &batchVarianceShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto* inferCtx = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(inferCtx), ge::GRAPH_SUCCESS);
    // The faker copies the caller-provided shapes into internal Tensors, so the
    // inferred results must be read back from the context.
    EXPECT_EQ(*inferCtx->GetOutputShape(0), *inferCtx->GetInputShape(0));
    EXPECT_EQ(*inferCtx->GetOutputShape(1), *inferCtx->GetInputShape(1));
    EXPECT_EQ(*inferCtx->GetOutputShape(2), *inferCtx->GetInputShape(1));
    EXPECT_EQ(*inferCtx->GetOutputShape(3), *inferCtx->GetInputShape(1));
    EXPECT_EQ(*inferCtx->GetOutputShape(4), *inferCtx->GetInputShape(1));
}
