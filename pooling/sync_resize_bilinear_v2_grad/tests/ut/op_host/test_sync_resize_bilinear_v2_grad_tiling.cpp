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
 * \file test_sync_resize_bilinear_v2_grad_tiling.cpp
 * \brief SyncResizeBilinearV2Grad算子tiling的UT
 *
 * 期望tiling data为tiling结构体按int64序列化的token串（与tests/ut/common/tiling_case_executor
 * 的to_string<int64_t>一致）：lenN lenC lenSrcH lenSrcW lenDesH lenDesW
 * [scaleH|scaleW按位打包] [inverseScaleH|inverseScaleW按位打包] srcStartW dstStartW isNHWC halfPixel
 * numBaseH numStepH denH numBaseW numStepW denW（有理坐标字段：
 * default step=lenSrc den=lenDes；half_pixel base=lenSrc-lenDes step=2*lenSrc den=2*lenDes；
 * align_corners step=lenSrc-1 den=lenDes-1；H1退化为step=0 den=1）。
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class SyncResizeBilinearV2GradTiling : public testing::Test {
public:
    static void SetUpTestCase() { cout << "SyncResizeBilinearV2GradTiling SetUp" << endl; }
    static void TearDownTestCase() { cout << "SyncResizeBilinearV2GradTiling TearDown" << endl; }
};

struct SyncResizeBilinearV2GradCompileInfo {
    int32_t coreNum = 40;
};

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case01_basic_nchw)
{
    SyncResizeBilinearV2GradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2Grad",
                                              {
                                                  {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {
                                                  {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {}, &compileInfo);
    // scaleH = 4/8 = 0.5, scaleW = 5/10 = 0.5, invScaleH/W = 2.0
    uint64_t expectTilingKey = 0;
    string expectTilingData = "2 3 4 5 8 10 4539628425446424576 4611686019501129728 0 0 0 0 0 4 8 0 5 10 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case02_nhwc_half_pixel_sync)
{
    SyncResizeBilinearV2GradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 7, 10, 3}, {2, 7, 10, 3}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2, 5, 5, 3}, {2, 5, 5, 3}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{2, 5, 5, 3}, {2, 5, 5, 3}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            gert::TilingContextPara::OpAttr("size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({7, 10})),
            gert::TilingContextPara::OpAttr("ori_image_size",
                                            Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({5, 5})),
            gert::TilingContextPara::OpAttr("src_start_w", Ops::NN::AnyValue::CreateFrom<int64_t>(1)),
            gert::TilingContextPara::OpAttr("dst_start_w", Ops::NN::AnyValue::CreateFrom<int64_t>(2)),
            gert::TilingContextPara::OpAttr("align_corners", Ops::NN::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::NN::AnyValue::CreateFrom<bool>(true)),
        },
        &compileInfo);
    // scaleH = 5/7, scaleW = 5/10 = 0.5, invScaleH = 1.4, invScaleW = 2.0
    uint64_t expectTilingKey = 0;
    string expectTilingData = "2 3 5 5 7 10 4539628425450019694 4611686019496096563 1 2 1 1 -2 10 14 -5 10 20 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case03_align_corners)
{
    SyncResizeBilinearV2GradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{1, 4, 16, 16}, {1, 4, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{1, 4, 8, 8}, {1, 4, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{1, 4, 8, 8}, {1, 4, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            gert::TilingContextPara::OpAttr("size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({16, 16})),
            gert::TilingContextPara::OpAttr("ori_image_size",
                                            Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({8, 8})),
            gert::TilingContextPara::OpAttr("src_start_w", Ops::NN::AnyValue::CreateFrom<int64_t>(0)),
            gert::TilingContextPara::OpAttr("dst_start_w", Ops::NN::AnyValue::CreateFrom<int64_t>(0)),
            gert::TilingContextPara::OpAttr("align_corners", Ops::NN::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::NN::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo);
    // align_corners: scaleH = scaleW = 7/15, invScaleH = invScaleW = 15/7
    uint64_t expectTilingKey = 0;
    string expectTilingData = "1 4 8 8 16 16 4534824586129108719 4614259503775949970 0 0 0 0 0 7 15 0 7 15 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case04_degenerate_h1_equal_1)
{
    SyncResizeBilinearV2GradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2Grad",
                                              {
                                                  {{{1, 2, 1, 10}, {1, 2, 1, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{1, 2, 4, 5}, {1, 2, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {
                                                  {{{1, 2, 4, 5}, {1, 2, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {}, &compileInfo);
    // H1 = 1 < 2: 防除零特例 scaleH = 0, invScaleH = 0; scaleW = 5/10 = 0.5
    uint64_t expectTilingKey = 0;
    string expectTilingData = "1 2 4 5 1 10 4539628424389459968 4611686018427387904 0 0 0 0 0 0 1 0 5 10 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case05_dtype_mismatch)
{
    SyncResizeBilinearV2GradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2Grad",
                                              {
                                                  {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                  {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {
                                                  {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {}, &compileInfo);
    // grads为float16时不支持（仅实现float32，与canndev内置原型对齐），应失败
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case06_align_and_half_pixel_conflict)
{
    SyncResizeBilinearV2GradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            gert::TilingContextPara::OpAttr("align_corners", Ops::NN::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::NN::AnyValue::CreateFrom<bool>(true)),
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case07_size_attr_mismatch)
{
    SyncResizeBilinearV2GradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            gert::TilingContextPara::OpAttr("size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({8, 11})),
            gert::TilingContextPara::OpAttr("ori_image_size",
                                            Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({4, 5})),
        },
        &compileInfo);
    // size属性与grads空间维不一致，应失败
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case08_ori_image_size_attr_mismatch)
{
    SyncResizeBilinearV2GradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            gert::TilingContextPara::OpAttr("size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({8, 10})),
            gert::TilingContextPara::OpAttr("ori_image_size",
                                            Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({4, 6})),
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case09_nc_dim_mismatch)
{
    SyncResizeBilinearV2GradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2Grad",
                                              {
                                                  {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2, 4, 4, 5}, {2, 4, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {
                                                  {{{2, 4, 4, 5}, {2, 4, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {}, &compileInfo);
    // grads与y的C维不一致，应失败
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case10_small_output_identity)
{
    SyncResizeBilinearV2GradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2Grad",
                                              {
                                                  {{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {
                                                  {{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {}, &compileInfo);
    // 恒等缩放：scaleH = scaleW = 1.0，yTotal(4) < coreNum(40)时blockDim收缩（kernel内部自适应）
    uint64_t expectTilingKey = 0;
    string expectTilingData = "1 1 2 2 2 2 4575657222473777152 4575657222473777152 0 0 0 0 0 2 2 0 2 2 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}
