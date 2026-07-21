/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv3d_v2_tuning_tiling.cpp
 * \brief UT for conv3d_v2_tuning_tiling.cpp
 */

#include <gtest/gtest.h>
#include <memory>
#include <vector>
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "../../../op_host/op_tiling/arch35/conv3d_v2_tuning_tiling.h"

namespace {

static std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeTuningAttrs(const std::vector<int64_t>& strides,
                                                                              const std::vector<int64_t>& pads,
                                                                              const std::vector<int64_t>& dilations,
                                                                              int64_t groups)
{
    return {
        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
        {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
        {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilations)},
        {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(groups)},
    };
}

class Conv3DV2TuningTilingTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// ============================================================================
// GetAttrsInfo Tests
// ============================================================================

TEST_F(Conv3DV2TuningTilingTest, GetAttrsInfo_NCDHW)
{
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeAttrs(MakeTuningAttrs({1, 1, 2, 3, 4},     // strides
                                                 {5, 6, 7, 8, 9, 10}, // pads
                                                 {1, 1, 11, 12, 13},  // dilations
                                                 2))
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto args = std::make_shared<tuningtiling::Conv3DV2InputArgs>();
    tuningtiling::GetAttrsInfo(ctx, args);

    EXPECT_EQ(args->strideD, 2);
    EXPECT_EQ(args->strideH, 3);
    EXPECT_EQ(args->strideW, 4);
    EXPECT_EQ(args->dilationD, 11);
    EXPECT_EQ(args->dilationH, 12);
    EXPECT_EQ(args->dilationW, 13);
    EXPECT_EQ(args->padHead, 5);
    EXPECT_EQ(args->padTail, 6);
    EXPECT_EQ(args->padTop, 7);
    EXPECT_EQ(args->padBottom, 8);
    EXPECT_EQ(args->padLeft, 9);
    EXPECT_EQ(args->padRight, 10);
    EXPECT_EQ(args->groups, 2);
}

TEST_F(Conv3DV2TuningTilingTest, GetAttrsInfo_NDHWC)
{
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_DHWCN, ge::FORMAT_DHWCN)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeAttrs(MakeTuningAttrs({1, 2, 3, 4, 1},     // strides: NDHWC d/h/w at indices 1/2/3
                                                 {5, 6, 7, 8, 9, 10}, // pads
                                                 {1, 11, 12, 13, 1},  // dilations: NDHWC d/h/w at indices 1/2/3
                                                 3))
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto args = std::make_shared<tuningtiling::Conv3DV2InputArgs>();
    tuningtiling::GetAttrsInfo(ctx, args);

    EXPECT_EQ(args->strideD, 2);
    EXPECT_EQ(args->strideH, 3);
    EXPECT_EQ(args->strideW, 4);
    EXPECT_EQ(args->dilationD, 11);
    EXPECT_EQ(args->dilationH, 12);
    EXPECT_EQ(args->dilationW, 13);
    EXPECT_EQ(args->padHead, 5);
    EXPECT_EQ(args->padTail, 6);
    EXPECT_EQ(args->padTop, 7);
    EXPECT_EQ(args->padBottom, 8);
    EXPECT_EQ(args->padLeft, 9);
    EXPECT_EQ(args->padRight, 10);
    EXPECT_EQ(args->groups, 3);
}

// ============================================================================
// GetOutputInfo Tests
// ============================================================================

TEST_F(Conv3DV2TuningTilingTest, GetOutputInfo_NCDHW)
{
    gert::StorageShape out = {{1, 16, 8, 32, 64}, {1, 16, 8, 32, 64}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputShapes({&out})
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto args = std::make_shared<tuningtiling::Conv3DV2InputArgs>();
    tuningtiling::GetOutputInfo(ctx, args);

    EXPECT_EQ(args->cDtype, ge::DT_FLOAT16);
    EXPECT_EQ(args->cFormat, ge::FORMAT_NCDHW);
    EXPECT_EQ(args->cShapeD, 8);
    EXPECT_EQ(args->cShapeH, 32);
    EXPECT_EQ(args->cShapeW, 64);
}

TEST_F(Conv3DV2TuningTilingTest, GetOutputInfo_NDHWC)
{
    gert::StorageShape out = {{1, 8, 32, 64, 16}, {1, 8, 32, 64, 16}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_DHWCN, ge::FORMAT_DHWCN)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputShapes({&out})
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto args = std::make_shared<tuningtiling::Conv3DV2InputArgs>();
    tuningtiling::GetOutputInfo(ctx, args);

    EXPECT_EQ(args->cDtype, ge::DT_FLOAT);
    EXPECT_EQ(args->cFormat, ge::FORMAT_NDHWC);
    EXPECT_EQ(args->cShapeD, 8);
    EXPECT_EQ(args->cShapeH, 32);
    EXPECT_EQ(args->cShapeW, 64);
}

// ============================================================================
// GetFmapInfo Tests
// ============================================================================

TEST_F(Conv3DV2TuningTilingTest, GetFmapInfo_NCDHW)
{
    gert::StorageShape fmap = {{2, 3, 16, 32, 64}, {2, 3, 16, 32, 64}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&fmap, nullptr, nullptr, nullptr})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto args = std::make_shared<tuningtiling::Conv3DV2InputArgs>();
    tuningtiling::GetFmapInfo(ctx, args, 0);

    EXPECT_EQ(args->aDtype, ge::DT_FLOAT16);
    EXPECT_EQ(args->aFormat, ge::FORMAT_NCDHW);
    EXPECT_EQ(args->aShapeN, 2);
    EXPECT_EQ(args->aShapeD, 16);
    EXPECT_EQ(args->aShapeH, 32);
    EXPECT_EQ(args->aShapeW, 64);
}

TEST_F(Conv3DV2TuningTilingTest, GetFmapInfo_NDHWC)
{
    gert::StorageShape fmap = {{4, 16, 32, 64, 3}, {4, 16, 32, 64, 3}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&fmap, nullptr, nullptr, nullptr})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_DHWCN, ge::FORMAT_DHWCN)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto args = std::make_shared<tuningtiling::Conv3DV2InputArgs>();
    tuningtiling::GetFmapInfo(ctx, args, 0);

    EXPECT_EQ(args->aDtype, ge::DT_FLOAT);
    EXPECT_EQ(args->aFormat, ge::FORMAT_NDHWC);
    EXPECT_EQ(args->aShapeN, 4);
    EXPECT_EQ(args->aShapeD, 16);
    EXPECT_EQ(args->aShapeH, 32);
    EXPECT_EQ(args->aShapeW, 64);
}

// ============================================================================
// GetBiasInfo Tests
// ============================================================================

TEST_F(Conv3DV2TuningTilingTest, GetBiasInfo_WithBias)
{
    gert::StorageShape bias = {{32}, {32}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({nullptr, nullptr, &bias, nullptr})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto args = std::make_shared<tuningtiling::Conv3DV2InputArgs>();
    tuningtiling::GetBiasInfo(ctx, args, 2);

    EXPECT_TRUE(args->biasFlag);
    EXPECT_EQ(args->biasDtype, ge::DT_FLOAT);
}

TEST_F(Conv3DV2TuningTilingTest, GetBiasInfo_WithoutBias)
{
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({nullptr, nullptr, nullptr, nullptr})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto args = std::make_shared<tuningtiling::Conv3DV2InputArgs>();
    tuningtiling::GetBiasInfo(ctx, args, 2);

    EXPECT_FALSE(args->biasFlag);
    EXPECT_EQ(args->biasDtype, ge::DT_FLOAT16);
}

// ============================================================================
// GetFilterInfo Tests
// ============================================================================

TEST_F(Conv3DV2TuningTilingTest, GetFilterInfo_NCDHW)
{
    gert::StorageShape filter = {{32, 3, 3, 3, 3}, {32, 3, 3, 3, 3}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({nullptr, &filter, nullptr, nullptr})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto args = std::make_shared<tuningtiling::Conv3DV2InputArgs>();
    tuningtiling::GetFilterInfo(ctx, args, 1);

    EXPECT_EQ(args->bDtype, ge::DT_FLOAT16);
    EXPECT_EQ(args->bFormat, ge::FORMAT_NCDHW);
    EXPECT_EQ(args->bShapeN, 32);
    EXPECT_EQ(args->bShapeC, 3);
    EXPECT_EQ(args->bShapeD, 3);
    EXPECT_EQ(args->bShapeH, 3);
    EXPECT_EQ(args->bShapeW, 3);
}

TEST_F(Conv3DV2TuningTilingTest, GetFilterInfo_DHWCN)
{
    gert::StorageShape filter = {{3, 3, 3, 8, 64}, {3, 3, 3, 8, 64}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({nullptr, &filter, nullptr, nullptr})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_DHWCN, ge::FORMAT_DHWCN)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto args = std::make_shared<tuningtiling::Conv3DV2InputArgs>();
    tuningtiling::GetFilterInfo(ctx, args, 1);

    EXPECT_EQ(args->bDtype, ge::DT_FLOAT);
    EXPECT_EQ(args->bFormat, ge::FORMAT_DHWCN);
    // DHWCN: {D,H,W,C,N} -> bShapeN=index4, bShapeC=index3, bShapeD=index0, bShapeH=index1, bShapeW=index2
    EXPECT_EQ(args->bShapeN, 64);
    EXPECT_EQ(args->bShapeC, 8);
    EXPECT_EQ(args->bShapeD, 3);
    EXPECT_EQ(args->bShapeH, 3);
    EXPECT_EQ(args->bShapeW, 3);
}

TEST_F(Conv3DV2TuningTilingTest, GetFilterInfo_NDHWC)
{
    gert::StorageShape filter = {{16, 3, 3, 3, 64}, {16, 3, 3, 3, 64}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({nullptr, &filter, nullptr, nullptr})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto args = std::make_shared<tuningtiling::Conv3DV2InputArgs>();
    tuningtiling::GetFilterInfo(ctx, args, 1);

    EXPECT_EQ(args->bDtype, ge::DT_BF16);
    EXPECT_EQ(args->bFormat, ge::FORMAT_NDHWC);
    // NDHWC: {N,D,H,W,C} -> bShapeN=index0, bShapeC=index4, bShapeD=index1, bShapeH=index2, bShapeW=index3
    EXPECT_EQ(args->bShapeN, 16);
    EXPECT_EQ(args->bShapeC, 64);
    EXPECT_EQ(args->bShapeD, 3);
    EXPECT_EQ(args->bShapeH, 3);
    EXPECT_EQ(args->bShapeW, 3);
}

// ============================================================================
// TilingForConv3DV2Input Test
// ============================================================================

TEST_F(Conv3DV2TuningTilingTest, TilingForConv3DV2Input_WithBias_NCDHW)
{
    gert::StorageShape fmap = {{1, 3, 16, 32, 64}, {1, 3, 16, 32, 64}};
    gert::StorageShape filter = {{32, 3, 3, 3, 3}, {32, 3, 3, 3, 3}};
    gert::StorageShape bias = {{32}, {32}};
    gert::StorageShape out = {{1, 32, 14, 30, 62}, {1, 32, 14, 30, 62}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&fmap, &filter, &bias, nullptr})
                      .OutputShapes({&out})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeAttrs(MakeTuningAttrs({1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 1))
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    std::shared_ptr<void> inputArgs;
    size_t size = 0;
    bool ok = tuningtiling::TilingForConv3DV2Input(ctx, inputArgs, size);

    EXPECT_TRUE(ok);
    EXPECT_NE(inputArgs, nullptr);
    EXPECT_EQ(size, sizeof(tuningtiling::Conv3DV2InputArgs));

    auto args = std::static_pointer_cast<tuningtiling::Conv3DV2InputArgs>(inputArgs);
    EXPECT_EQ(args->aDtype, ge::DT_FLOAT16);
    EXPECT_EQ(args->aFormat, ge::FORMAT_NCDHW);
    EXPECT_EQ(args->aShapeN, 1);
    EXPECT_EQ(args->aShapeD, 16);
    EXPECT_EQ(args->aShapeH, 32);
    EXPECT_EQ(args->aShapeW, 64);
    EXPECT_EQ(args->bDtype, ge::DT_FLOAT16);
    EXPECT_EQ(args->bFormat, ge::FORMAT_NCDHW);
    EXPECT_EQ(args->bShapeN, 32);
    EXPECT_EQ(args->bShapeC, 3);
    EXPECT_EQ(args->bShapeD, 3);
    EXPECT_EQ(args->bShapeH, 3);
    EXPECT_EQ(args->bShapeW, 3);
    EXPECT_TRUE(args->biasFlag);
    EXPECT_EQ(args->biasDtype, ge::DT_FLOAT);
    EXPECT_EQ(args->cDtype, ge::DT_FLOAT16);
    EXPECT_EQ(args->cFormat, ge::FORMAT_NCDHW);
    EXPECT_EQ(args->cShapeD, 14);
    EXPECT_EQ(args->cShapeH, 30);
    EXPECT_EQ(args->cShapeW, 62);
    EXPECT_EQ(args->groups, 1);
    EXPECT_EQ(args->strideD, 1);
    EXPECT_EQ(args->strideH, 1);
    EXPECT_EQ(args->strideW, 1);
}

TEST_F(Conv3DV2TuningTilingTest, TilingForConv3DV2Input_WithoutBias_NDHWC)
{
    gert::StorageShape fmap = {{1, 16, 32, 64, 3}, {1, 16, 32, 64, 3}};
    gert::StorageShape filter = {{3, 3, 3, 3, 32}, {3, 3, 3, 3, 32}};
    gert::StorageShape out = {{1, 14, 30, 62, 32}, {1, 14, 30, 62, 32}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&fmap, &filter, nullptr, nullptr})
                      .OutputShapes({&out})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_DHWCN, ge::FORMAT_DHWCN)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeAttrs(MakeTuningAttrs({1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 4))
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    std::shared_ptr<void> inputArgs;
    size_t size = 0;
    bool ok = tuningtiling::TilingForConv3DV2Input(ctx, inputArgs, size);

    EXPECT_TRUE(ok);
    EXPECT_NE(inputArgs, nullptr);
    EXPECT_EQ(size, sizeof(tuningtiling::Conv3DV2InputArgs));

    auto args = std::static_pointer_cast<tuningtiling::Conv3DV2InputArgs>(inputArgs);
    EXPECT_EQ(args->aDtype, ge::DT_FLOAT);
    EXPECT_EQ(args->aFormat, ge::FORMAT_NDHWC);
    EXPECT_EQ(args->aShapeN, 1);
    EXPECT_EQ(args->aShapeD, 16);
    EXPECT_EQ(args->bDtype, ge::DT_FLOAT);
    EXPECT_EQ(args->bFormat, ge::FORMAT_DHWCN);
    EXPECT_EQ(args->bShapeN, 32);
    EXPECT_EQ(args->bShapeC, 3);
    EXPECT_FALSE(args->biasFlag);
    EXPECT_EQ(args->biasDtype, ge::DT_FLOAT16);
    EXPECT_EQ(args->cFormat, ge::FORMAT_NDHWC);
    EXPECT_EQ(args->cShapeD, 14);
    EXPECT_EQ(args->cShapeH, 30);
    EXPECT_EQ(args->cShapeW, 62);
    EXPECT_EQ(args->groups, 4);
}

TEST_F(Conv3DV2TuningTilingTest, TilingForConv3DV2Input_GroupConv)
{
    gert::StorageShape fmap = {{2, 6, 16, 32, 32}, {2, 6, 16, 32, 32}};
    gert::StorageShape filter = {{12, 2, 3, 3, 3}, {12, 2, 3, 3, 3}};
    gert::StorageShape bias = {{12}, {12}};
    gert::StorageShape out = {{2, 12, 14, 30, 30}, {2, 12, 14, 30, 30}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&fmap, &filter, &bias, nullptr})
                      .OutputShapes({&out})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeAttrs(MakeTuningAttrs({1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, 3))
                      .Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    std::shared_ptr<void> inputArgs;
    size_t size = 0;
    bool ok = tuningtiling::TilingForConv3DV2Input(ctx, inputArgs, size);

    EXPECT_TRUE(ok);
    auto args = std::static_pointer_cast<tuningtiling::Conv3DV2InputArgs>(inputArgs);
    EXPECT_EQ(args->groups, 3);
    // cin=6 => cin/groups=2
    EXPECT_EQ(args->bShapeC, 2);
    EXPECT_EQ(args->bShapeN, 12);
    EXPECT_EQ(args->aShapeD, 16);
    EXPECT_EQ(args->cShapeD, 14);
    EXPECT_EQ(args->cShapeH, 30);
    EXPECT_EQ(args->cShapeW, 30);
}

} // namespace
