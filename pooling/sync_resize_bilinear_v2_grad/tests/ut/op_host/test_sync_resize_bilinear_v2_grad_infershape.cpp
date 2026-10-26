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
 * \file test_sync_resize_bilinear_v2_grad_infershape.cpp
 * \brief SyncResizeBilinearV2Grad算子infershape的UT
 */

#include <iostream>
#include <gtest/gtest.h>
#include "infer_shape_context_faker.h"
#include "infershape_case_executor.h"

class SyncResizeBilinearV2GradInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SyncResizeBilinearV2GradInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SyncResizeBilinearV2GradInfershape TearDown" << std::endl; }
};

TEST_F(SyncResizeBilinearV2GradInfershape, sync_resize_bilinear_v2_grad_infer_test_1)
{
    // 动态shape：输出跟随original_image（含-1维度）
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{3, -1, -1, 5}, {3, -1, -1, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{3, 9, 9, 5}, {3, 9, 9, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"ori_image_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::NN::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 9, 9, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2GradInfershape, sync_resize_bilinear_v2_grad_infer_test_2)
{
    // 静态shape NCHW
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({8, 10})},
            {"ori_image_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({4, 5})},
            {"src_start_w", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::NN::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2GradInfershape, sync_resize_bilinear_v2_grad_infer_test_3)
{
    // NC维不一致：应失败
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2, 4, 4, 5}, {2, 4, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({8, 10})},
            {"ori_image_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({4, 5})},
            {"src_start_w", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::NN::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2GradInfershape, sync_resize_bilinear_v2_grad_infer_test_4)
{
    // 非法format：应失败
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({8, 10})},
            {"ori_image_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({4, 5})},
            {"src_start_w", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::NN::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}
