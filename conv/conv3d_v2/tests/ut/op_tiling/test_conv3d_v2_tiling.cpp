/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv3d_v2_tiling_runtime2.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#define private public
#define protected public
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "register/op_impl_registry_base.h"
#include "../../../op_host/op_tiling/conv3d_base_tiling.h"

namespace {

const char *const DEFAULT_ATTR_VAL = "NONE";

struct Conv3DV2TilingTestParam {
    std::string caseName;
    std::string opType;
    std::string compileInfo;

    // input of op tiling
    std::initializer_list<int64_t> xOriginShape;
    ge::Format xOriginFormat;

    std::initializer_list<int64_t> xStorageShape;
    ge::Format xStorageFormat;

    std::initializer_list<int64_t> filterOriginShape;
    ge::Format filterOriginFormat;

    std::initializer_list<int64_t> filterStorageShape;
    ge::Format filterStorageFormat;

    std::initializer_list<int64_t> yOriginShape;
    ge::Format yOriginFormat;

    std::initializer_list<int64_t> yStorageShape;
    ge::Format yStorageFormat;

    std::vector<int64_t> stridesList;
    std::vector<int64_t> padsList;
    std::vector<int64_t> dilationsList;
    int64_t groups = 1;
    std::string dataFormat;

    // output of op tiling
    uint32_t blockDim = 0;
    uint64_t tilingKey = 0;
    int32_t aicoreNum = 0;
};

class Conv3DV2TilingRuntime : public testing::TestWithParam<Conv3DV2TilingTestParam> {};

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2AllDimEqualTo1)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.aicoreNum = aicoreNum;
    opInfo.l2Rate = 110;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 1;
    shapeInfo.cIn = 1;
    shapeInfo.di = 1;
    shapeInfo.hi = 1;
    shapeInfo.wi = 1;
    shapeInfo.cOut = 16;
    shapeInfo.kd = 1;
    shapeInfo.kh = 1;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 1;
    shapeInfo.ho = 1;
    shapeInfo.wo = 1;

    con3dBT.attrInfo_.groups = 1;
    con3dBT.attrInfo_.groupOpt = con3dBT.attrInfo_.groups;
    con3dBT.shapeInfo_.cinOpt = shapeInfo.cIn;
    con3dBT.shapeInfo_.coutOpt = shapeInfo.cOut;
    con3dBT.BlockDimDecision();
    optiling::Conv3dOpsTiling::BlockDimRes res = {1, 1, 1, 1, 1, 1};
    ASSERT_EQ(con3dBT.blockDimRes.batchDim, res.batchDim);
    ASSERT_EQ(con3dBT.blockDimRes.mDim, res.mDim);
    ASSERT_EQ(con3dBT.blockDimRes.nDim, res.nDim);
    ASSERT_EQ(con3dBT.blockDimRes.doDim, res.doDim);
    ASSERT_EQ(con3dBT.blockDimRes.groupDim, res.groupDim);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2BatchDimEqualToAicoreNum)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.aicoreNum = aicoreNum;
    opInfo.l2Rate = 110;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 4096;
    shapeInfo.cIn = 1;
    shapeInfo.di = 1;
    shapeInfo.hi = 1;
    shapeInfo.wi = 1;
    shapeInfo.cOut = 16;
    shapeInfo.kd = 1;
    shapeInfo.kh = 1;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 1;
    shapeInfo.ho = 1;
    shapeInfo.wo = 1;

    con3dBT.attrInfo_.groups = 1;
    con3dBT.attrInfo_.groupOpt = con3dBT.attrInfo_.groups;
    con3dBT.shapeInfo_.cinOpt = shapeInfo.cIn;
    con3dBT.shapeInfo_.coutOpt = shapeInfo.cOut;
    con3dBT.BlockDimDecision();
    optiling::Conv3dOpsTiling::BlockDimRes res = {aicoreNum, 1, 1, 1, 1, 1};
    ASSERT_EQ(con3dBT.blockDimRes.batchDim, res.batchDim);
    ASSERT_EQ(con3dBT.blockDimRes.mDim, res.mDim);
    ASSERT_EQ(con3dBT.blockDimRes.nDim, res.nDim);
    ASSERT_EQ(con3dBT.blockDimRes.doDim, res.doDim);
    ASSERT_EQ(con3dBT.blockDimRes.groupDim, res.groupDim);
}


TEST_F(Conv3DV2TilingRuntime, TestConv3DV2KB)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.aicoreNum = aicoreNum;
    opInfo.l2Rate = 110;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 16;
    shapeInfo.cIn = 3;
    shapeInfo.di = 26;
    shapeInfo.hi = 134;
    shapeInfo.wi = 134;
    shapeInfo.cOut = 64;
    shapeInfo.kd = 7;
    shapeInfo.kh = 7;
    shapeInfo.kw = 7;
    shapeInfo.dOut = 20;
    shapeInfo.ho = 128;
    shapeInfo.wo = 128;

    con3dBT.attrInfo_.groups = 1;
    con3dBT.attrInfo_.groupOpt = con3dBT.attrInfo_.groups;
    con3dBT.shapeInfo_.cinOpt = shapeInfo.cIn;
    con3dBT.shapeInfo_.coutOpt = shapeInfo.cOut;
    con3dBT.BlockDimDecision();

    con3dBT.tilingData_.conv3dApiTiling.set_groups(1);
    con3dBT.tilingData_.conv3dApiTiling.set_orgCi(3);
    con3dBT.tilingData_.conv3dApiTiling.set_orgDi(26);
    con3dBT.tilingData_.conv3dApiTiling.set_orgHi(134);
    con3dBT.tilingData_.conv3dApiTiling.set_orgWi(134);
    con3dBT.tilingData_.conv3dApiTiling.set_orgDo(20);
    con3dBT.tilingData_.conv3dApiTiling.set_orgCo(20);
    con3dBT.tilingData_.conv3dApiTiling.set_orgHo(128);
    con3dBT.tilingData_.conv3dApiTiling.set_orgWo(128);
    con3dBT.tilingData_.conv3dApiTiling.set_kernelD(7);
    con3dBT.tilingData_.conv3dApiTiling.set_kernelH(7);
    con3dBT.tilingData_.conv3dApiTiling.set_kernelW(7);
    con3dBT.tilingData_.conv3dApiTiling.set_singleCoreDo(10);
    con3dBT.tilingData_.conv3dApiTiling.set_singleCoreCo(64);
    con3dBT.tilingData_.conv3dApiTiling.set_singleCoreM(16384);
    con3dBT.tilingData_.conv3dApiTiling.set_mL0(512);
    con3dBT.tilingData_.conv3dApiTiling.set_kL0(32);
    con3dBT.tilingData_.conv3dApiTiling.set_nL0(64);
    con3dBT.tilingData_.conv3dApiTiling.set_kAL1(1568);
    con3dBT.tilingData_.conv3dApiTiling.set_kBL1(1568);
    con3dBT.tilingData_.conv3dApiTiling.set_nBL1(64);
    con3dBT.tilingData_.conv3dApiTiling.set_mAL1(512);
    con3dBT.tilingData_.conv3dApiTiling.set_strideD(1);
    con3dBT.tilingData_.conv3dApiTiling.set_strideH(1);
    con3dBT.tilingData_.conv3dApiTiling.set_strideW(1);
    con3dBT.tilingData_.conv3dApiTiling.set_dilationD(1);
    con3dBT.tilingData_.conv3dApiTiling.set_dilationH(1);
    con3dBT.tilingData_.conv3dApiTiling.set_dilationW(1);
    con3dBT.tilingData_.conv3dApiTiling.set_padHead(0);
    con3dBT.tilingData_.conv3dApiTiling.set_padTail(0);
    con3dBT.tilingData_.conv3dApiTiling.set_padTop(0);
    con3dBT.tilingData_.conv3dApiTiling.set_padBottom(0);
    con3dBT.tilingData_.conv3dApiTiling.set_padLeft(0);
    con3dBT.tilingData_.conv3dApiTiling.set_padRight(0);
    con3dBT.tilingData_.conv3dApiTiling.set_pBufferFlag(11);
    con3dBT.tilingData_.conv3dApiTiling.set_iterateMNOrder(0);
    con3dBT.tilingData_.conv3dApiTiling.set_bl1FullLoad(0);
    con3dBT.tilingData_.conv3dApiTiling.set_al1FullLoad(0);
    con3dBT.tilingData_.conv3dApiTiling.set_bl1BypassFlag(0);
    con3dBT.tilingData_.conv3dApiTiling.set_biasFullLoadFlag(0);
    con3dBT.tilingData_.conv3dApiTiling.set_fixpParamsFullLoadFlag(0);
    con3dBT.tilingData_.conv3dApiTiling.set_offsetx(0);
    con3dBT.SetAdditionalTilingInfo();
    ASSERT_EQ(con3dBT.tilingData_.conv3dApiTiling.get_groupOpt(), con3dBT.attrInfo_.groupOpt);
}


TEST_F(Conv3DV2TilingRuntime, TestConv3DV2NdimEqualToAicoreNum)
{
    uint32_t aicoreNum = 16;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.aicoreNum = aicoreNum;
    opInfo.l2Rate = 110;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 1;
    shapeInfo.cIn = 1;
    shapeInfo.di = 1;
    shapeInfo.hi = 1;
    shapeInfo.wi = 1;
    shapeInfo.cOut = 4096;
    shapeInfo.kd = 1;
    shapeInfo.kh = 1;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 1;
    shapeInfo.ho = 1;
    shapeInfo.wo = 1;

    con3dBT.attrInfo_.groups = 1;
    con3dBT.attrInfo_.groupOpt = con3dBT.attrInfo_.groups;
    con3dBT.shapeInfo_.cinOpt = shapeInfo.cIn;
    con3dBT.shapeInfo_.coutOpt = shapeInfo.cOut;
    con3dBT.BlockDimDecision();
    optiling::Conv3dOpsTiling::BlockDimRes res = {1, 1, aicoreNum, 1, 1, 1};
    ASSERT_EQ(con3dBT.blockDimRes.batchDim, res.batchDim);
    ASSERT_EQ(con3dBT.blockDimRes.mDim, res.mDim);
    ASSERT_EQ(con3dBT.blockDimRes.nDim, res.nDim);
    ASSERT_EQ(con3dBT.blockDimRes.doDim, res.doDim);
    ASSERT_EQ(con3dBT.blockDimRes.groupDim, res.groupDim);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2MdimEqualToAicoreNum)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.aicoreNum = aicoreNum;
    opInfo.l2Rate = 110;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 1;
    shapeInfo.cIn = 1;
    shapeInfo.di = 1;
    shapeInfo.hi = 1;
    shapeInfo.wi = 1;
    shapeInfo.cOut = 16;
    shapeInfo.kd = 1;
    shapeInfo.kh = 1;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 1;
    shapeInfo.ho = 16;
    shapeInfo.wo = 256;

    con3dBT.attrInfo_.groups = 1;
    con3dBT.attrInfo_.groupOpt = con3dBT.attrInfo_.groups;
    con3dBT.shapeInfo_.cinOpt = shapeInfo.cIn;
    con3dBT.shapeInfo_.coutOpt = shapeInfo.cOut;
    con3dBT.BlockDimDecision();
    optiling::Conv3dOpsTiling::BlockDimRes res = {1, aicoreNum, 1, 1, 1, 1};
    ASSERT_EQ(con3dBT.blockDimRes.batchDim, res.batchDim);
    ASSERT_EQ(con3dBT.blockDimRes.mDim, res.mDim);
    ASSERT_EQ(con3dBT.blockDimRes.nDim, res.nDim);
    ASSERT_EQ(con3dBT.blockDimRes.doDim, res.doDim);
    ASSERT_EQ(con3dBT.blockDimRes.groupDim, res.groupDim);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2DodimEqualToAicoreNum)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.aicoreNum = aicoreNum;
    opInfo.l2Rate = 110;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 1;
    shapeInfo.cIn = 1;
    shapeInfo.di = 1;
    shapeInfo.hi = 1;
    shapeInfo.wi = 1;
    shapeInfo.cOut = 16;
    shapeInfo.kd = 1;
    shapeInfo.kh = 1;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 4096;
    shapeInfo.ho = 1;
    shapeInfo.wo = 1;

    con3dBT.attrInfo_.groups = 1;
    con3dBT.attrInfo_.groupOpt = con3dBT.attrInfo_.groups;
    con3dBT.shapeInfo_.cinOpt = shapeInfo.cIn;
    con3dBT.shapeInfo_.coutOpt = shapeInfo.cOut;
    con3dBT.BlockDimDecision();
    optiling::Conv3dOpsTiling::BlockDimRes res = {1, 1, 1, aicoreNum, 1, 1};
    ASSERT_EQ(con3dBT.blockDimRes.batchDim, res.batchDim);
    ASSERT_EQ(con3dBT.blockDimRes.mDim, res.mDim);
    ASSERT_EQ(con3dBT.blockDimRes.nDim, res.nDim);
    ASSERT_EQ(con3dBT.blockDimRes.doDim, res.doDim);
    ASSERT_EQ(con3dBT.blockDimRes.groupDim, res.groupDim);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2GetGroupOptSuccess)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    con3dBT.attrInfo_.groups = 64;
    con3dBT.shapeInfo_.cIn = 64;
    con3dBT.shapeInfo_.cOut = 128;
    con3dBT.descInfo_.fMapDtype = ge::DT_BF16;

    ge::graphStatus res = con3dBT.GetGroupConvOpt();
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2GetGroupOptFail001)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    con3dBT.attrInfo_.groups = 64;
    con3dBT.shapeInfo_.cIn = 64;
    con3dBT.shapeInfo_.cOut = 32;
    con3dBT.descInfo_.fMapDtype = ge::DT_BF16;

    ge::graphStatus res = con3dBT.GetGroupConvOpt();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2GetGroupOptFail002)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    con3dBT.attrInfo_.groups = 0;
    con3dBT.shapeInfo_.cIn = 64;
    con3dBT.shapeInfo_.cOut = 128;
    con3dBT.descInfo_.fMapDtype = ge::DT_BF16;

    ge::graphStatus res = con3dBT.GetGroupConvOpt();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2GetGroupOptSuccess001)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    con3dBT.attrInfo_.groups = 16;
    con3dBT.shapeInfo_.cIn = 64;
    con3dBT.shapeInfo_.cOut = 128;
    con3dBT.descInfo_.fMapDtype = ge::DT_FLOAT16;

    ge::graphStatus res = con3dBT.GetGroupConvOpt();
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2GetGroupOptSuccess002)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    con3dBT.attrInfo_.groups = 32;
    con3dBT.shapeInfo_.cIn = 64;
    con3dBT.shapeInfo_.cOut = 128;
    con3dBT.descInfo_.fMapDtype = ge::DT_FLOAT;

    ge::graphStatus res = con3dBT.GetGroupConvOpt();
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2InitOutputOrderMMode)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.l1Size = 524288;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 1;
    shapeInfo.cIn = 1;
    shapeInfo.di = 1;
    shapeInfo.hi = 60;
    shapeInfo.wi = 770;
    shapeInfo.cOut = 1;
    shapeInfo.kd = 1;
    shapeInfo.kh = 20;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 1;
    shapeInfo.ho = 41;
    shapeInfo.wo = 770;

    con3dBT.attrInfo_.groups = 1;
    con3dBT.descInfo_.fMapDtype = ge::DT_FLOAT16;

    ge::graphStatus res = con3dBT.InitOutputOrder();
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_EQ(con3dBT.outputOrder_, optiling::Conv3dOpsTiling::M_Mode);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2InitOutputOrderHwMode)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.l1Size = 524288;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 1;
    shapeInfo.cIn = 1;
    shapeInfo.di = 1;
    shapeInfo.hi = 60;
    shapeInfo.wi = 790;
    shapeInfo.cOut = 1;
    shapeInfo.kd = 1;
    shapeInfo.kh = 20;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 1;
    shapeInfo.ho = 41;
    shapeInfo.wo = 790;

    con3dBT.attrInfo_.groups = 1;
    con3dBT.descInfo_.fMapDtype = ge::DT_FLOAT16;

    ge::graphStatus res = con3dBT.InitOutputOrder();
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_EQ(con3dBT.outputOrder_, optiling::Conv3dOpsTiling::HW_Mode);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2InitOutputOrderHwModeBF16)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.l1Size = 524288;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 1;
    shapeInfo.cIn = 1;
    shapeInfo.di = 1;
    shapeInfo.hi = 60;
    shapeInfo.wi = 790;
    shapeInfo.cOut = 1;
    shapeInfo.kd = 1;
    shapeInfo.kh = 20;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 1;
    shapeInfo.ho = 41;
    shapeInfo.wo = 790;

    con3dBT.attrInfo_.groups = 1;
    con3dBT.descInfo_.fMapDtype = ge::DT_BF16;

    ge::graphStatus res = con3dBT.InitOutputOrder();
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_EQ(con3dBT.outputOrder_, optiling::Conv3dOpsTiling::HW_Mode);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2InitOutputOrderHwModeFP32)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.l1Size = 524288;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 1;
    shapeInfo.cIn = 1;
    shapeInfo.di = 1;
    shapeInfo.hi = 60;
    shapeInfo.wi = 790;
    shapeInfo.cOut = 1;
    shapeInfo.kd = 1;
    shapeInfo.kh = 20;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 1;
    shapeInfo.ho = 41;
    shapeInfo.wo = 790;

    con3dBT.attrInfo_.groups = 1;
    con3dBT.descInfo_.fMapDtype = ge::DT_FLOAT;

    ge::graphStatus res = con3dBT.InitOutputOrder();
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_EQ(con3dBT.outputOrder_, optiling::Conv3dOpsTiling::HW_Mode);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2InputShapeWithPadFail001)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.l1Size = 524288;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 3;
    shapeInfo.cIn = 1;
    shapeInfo.di = 32;
    shapeInfo.hi = 30;
    shapeInfo.wi = 20;
    shapeInfo.cOut = 1;
    shapeInfo.kd = 20;
    shapeInfo.kh = 23;
    shapeInfo.kw = 23;
    shapeInfo.dOut = 3;
    shapeInfo.ho = 1;
    shapeInfo.wo = 1;

    con3dBT.attrInfo_.padh = 0;
    con3dBT.attrInfo_.padt = 0;
    con3dBT.attrInfo_.padu = 1;
    con3dBT.attrInfo_.padd = 1;
    con3dBT.attrInfo_.padl = 1;
    con3dBT.attrInfo_.padr = 1;
    con3dBT.attrInfo_.groups = 1;
    con3dBT.descInfo_.fMapDtype = ge::DT_BF16;

    ge::graphStatus res = con3dBT.CheckInputShapeWithPad();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckScaleShapeSuccess)
{
    gert::StorageShape xShape = {{16, 1, 1, 1, 2}, {16, 1, 1, 1, 2, 32}};
    gert::StorageShape filterShape = {{17, 1, 1, 1, 1}, {1, 2, 16, 32}};
    gert::StorageShape biasShape = {{17}, {17}};
    gert::StorageShape scaleShape = {{17}, {17}};
    gert::StorageShape yShape = {{16, 17, 7, 3, 6}, {16, 7, 2, 3, 6, 16}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&xShape, &filterShape, &biasShape, &scaleShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_INT8, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDC1HWC0)
                      .NodeInputTd(1, ge::DT_INT8, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_FRACTAL_Z_3D)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDC1HWC0)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckScaleShape();
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2InitOutputOrderSuccess)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.l1Size = 524288;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 1;
    shapeInfo.cIn = 1;
    shapeInfo.di = 2;
    shapeInfo.hi = 60;
    shapeInfo.wi = 790;
    shapeInfo.cOut = 1;
    shapeInfo.kd = 1;
    shapeInfo.kh = 20;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 2;
    shapeInfo.ho = 41;
    shapeInfo.wo = 790;

    con3dBT.attrInfo_.groups = 1;
    con3dBT.descInfo_.fMapDtype = ge::DT_FLOAT16;
    con3dBT.flagInfo_.hasScale = 1;

    ge::graphStatus res = con3dBT.InitOutputOrder();
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2InitOutputOrderFail002)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_INT32, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_INT32, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.l1Size = 524288;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 1;
    shapeInfo.cIn = 2;
    shapeInfo.di = 1;
    shapeInfo.hi = 60;
    shapeInfo.wi = 790;
    shapeInfo.cOut = 2;
    shapeInfo.kd = 1;
    shapeInfo.kh = 20;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 1;
    shapeInfo.ho = 41;
    shapeInfo.wo = 790;

    con3dBT.attrInfo_.groups = 2;
    con3dBT.descInfo_.fMapDtype = ge::DT_INT32;

    ge::graphStatus res = con3dBT.InitOutputOrder();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2InitOutputOrderFail003)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.l1Size = 524288;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 1;
    shapeInfo.cIn = 2;
    shapeInfo.di = 1;
    shapeInfo.hi = 60;
    shapeInfo.wi = 790;
    shapeInfo.cOut = 2;
    shapeInfo.kd = 1;
    shapeInfo.kh = 20;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 1;
    shapeInfo.ho = 41;
    shapeInfo.wo = 790;

    con3dBT.attrInfo_.groups = 2;
    con3dBT.descInfo_.fMapDtype = ge::DT_FLOAT16;

    ge::graphStatus res = con3dBT.InitOutputOrder();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2BlockDimEqualToHoDim)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    optiling::Conv3DTilingParseInfo &opInfo = con3dBT.opInfo_;
    opInfo.aicoreNum = aicoreNum;
    opInfo.l2Rate = 110;

    optiling::Conv3dOpsTiling::Conv3DAscendcShapesInfo &shapeInfo = con3dBT.shapeInfo_;
    shapeInfo.batch = 1;
    shapeInfo.cIn = 1;
    shapeInfo.di = 1;
    shapeInfo.hi = 29;
    shapeInfo.wi = 800;
    shapeInfo.cOut = 1;
    shapeInfo.kd = 1;
    shapeInfo.kh = 20;
    shapeInfo.kw = 1;
    shapeInfo.dOut = 1;
    shapeInfo.ho = 10;
    shapeInfo.wo = 800;

    con3dBT.attrInfo_.groups = 1;
    con3dBT.attrInfo_.groupOpt = con3dBT.attrInfo_.groups;
    con3dBT.shapeInfo_.cinOpt = shapeInfo.cIn;
    con3dBT.shapeInfo_.coutOpt = shapeInfo.cOut;
    con3dBT.outputOrder_ = optiling::Conv3dOpsTiling::HW_Mode;

    con3dBT.BlockDimDecision();
    optiling::Conv3dOpsTiling::BlockDimRes res = {1, static_cast<uint32_t>(shapeInfo.ho), 1, 1, 1, 1};
    ASSERT_EQ(con3dBT.blockDimRes.batchDim, res.batchDim);
    ASSERT_EQ(con3dBT.blockDimRes.mDim, res.mDim);
    ASSERT_EQ(con3dBT.blockDimRes.nDim, res.nDim);
    ASSERT_EQ(con3dBT.blockDimRes.doDim, res.doDim);
    ASSERT_EQ(con3dBT.blockDimRes.groupDim, res.groupDim);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckPointWiseSuccess)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    con3dBT.isPointWise = true;
    con3dBT.shapeInfo_.kh = 1;
    con3dBT.shapeInfo_.kw = 1;
    con3dBT.shapeInfo_.kd = 1;
    con3dBT.attrInfo_.groups = 1;
    con3dBT.attrInfo_.strideH = 1;
    con3dBT.attrInfo_.strideW = 1;
    con3dBT.attrInfo_.strideD = 1;
    con3dBT.attrInfo_.dilationH = 1;
    con3dBT.attrInfo_.dilationW = 1;
    con3dBT.attrInfo_.dilationD = 1;
    con3dBT.attrInfo_.padh = 0;
    con3dBT.attrInfo_.padt = 0;
    con3dBT.attrInfo_.padu = 0;
    con3dBT.attrInfo_.padd = 0;
    con3dBT.attrInfo_.padl = 0;
    con3dBT.attrInfo_.padr = 0;

    ge::graphStatus res = con3dBT.CheckPointWise();
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckPointWiseFail001)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    con3dBT.isPointWise = true;
    con3dBT.shapeInfo_.kh = 1;
    con3dBT.shapeInfo_.kw = 2;
    con3dBT.shapeInfo_.kd = 1;
    con3dBT.attrInfo_.groups = 1;
    con3dBT.attrInfo_.strideH = 1;
    con3dBT.attrInfo_.strideW = 1;
    con3dBT.attrInfo_.strideD = 1;
    con3dBT.attrInfo_.dilationH = 1;
    con3dBT.attrInfo_.dilationW = 1;
    con3dBT.attrInfo_.dilationD = 1;
    con3dBT.attrInfo_.padh = 0;
    con3dBT.attrInfo_.padt = 0;
    con3dBT.attrInfo_.padu = 0;
    con3dBT.attrInfo_.padd = 0;
    con3dBT.attrInfo_.padl = 0;
    con3dBT.attrInfo_.padr = 0;

    ge::graphStatus res = con3dBT.CheckPointWise();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckPointWiseFail002)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    con3dBT.isPointWise = true;
    con3dBT.shapeInfo_.kh = 1;
    con3dBT.shapeInfo_.kw = 1;
    con3dBT.shapeInfo_.kd = 1;
    con3dBT.attrInfo_.groups = 2;
    con3dBT.attrInfo_.strideH = 1;
    con3dBT.attrInfo_.strideW = 1;
    con3dBT.attrInfo_.strideD = 1;
    con3dBT.attrInfo_.dilationH = 1;
    con3dBT.attrInfo_.dilationW = 1;
    con3dBT.attrInfo_.dilationD = 1;
    con3dBT.attrInfo_.padh = 0;
    con3dBT.attrInfo_.padt = 0;
    con3dBT.attrInfo_.padu = 0;
    con3dBT.attrInfo_.padd = 0;
    con3dBT.attrInfo_.padl = 0;
    con3dBT.attrInfo_.padr = 0;

    ge::graphStatus res = con3dBT.CheckPointWise();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckPointWiseFail003)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    con3dBT.isPointWise = true;
    con3dBT.shapeInfo_.kh = 1;
    con3dBT.shapeInfo_.kw = 1;
    con3dBT.shapeInfo_.kd = 1;
    con3dBT.attrInfo_.groups = 1;
    con3dBT.attrInfo_.strideH = 1;
    con3dBT.attrInfo_.strideW = 1;
    con3dBT.attrInfo_.strideD = 2;
    con3dBT.attrInfo_.dilationH = 1;
    con3dBT.attrInfo_.dilationW = 1;
    con3dBT.attrInfo_.dilationD = 1;
    con3dBT.attrInfo_.padh = 0;
    con3dBT.attrInfo_.padt = 0;
    con3dBT.attrInfo_.padu = 0;
    con3dBT.attrInfo_.padd = 0;
    con3dBT.attrInfo_.padl = 0;
    con3dBT.attrInfo_.padr = 0;

    ge::graphStatus res = con3dBT.CheckPointWise();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckPointWiseFail004)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    con3dBT.isPointWise = true;
    con3dBT.shapeInfo_.kh = 1;
    con3dBT.shapeInfo_.kw = 1;
    con3dBT.shapeInfo_.kd = 1;
    con3dBT.attrInfo_.groups = 1;
    con3dBT.attrInfo_.strideH = 1;
    con3dBT.attrInfo_.strideW = 1;
    con3dBT.attrInfo_.strideD = 1;
    con3dBT.attrInfo_.dilationH = 2;
    con3dBT.attrInfo_.dilationW = 1;
    con3dBT.attrInfo_.dilationD = 1;
    con3dBT.attrInfo_.padh = 0;
    con3dBT.attrInfo_.padt = 0;
    con3dBT.attrInfo_.padu = 0;
    con3dBT.attrInfo_.padd = 0;
    con3dBT.attrInfo_.padl = 0;
    con3dBT.attrInfo_.padr = 0;

    ge::graphStatus res = con3dBT.CheckPointWise();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckPointWiseFail005)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);
    con3dBT.isPointWise = true;
    con3dBT.shapeInfo_.kh = 1;
    con3dBT.shapeInfo_.kw = 1;
    con3dBT.shapeInfo_.kd = 1;
    con3dBT.attrInfo_.groups = 1;
    con3dBT.attrInfo_.strideH = 1;
    con3dBT.attrInfo_.strideW = 1;
    con3dBT.attrInfo_.strideD = 1;
    con3dBT.attrInfo_.dilationH = 1;
    con3dBT.attrInfo_.dilationW = 1;
    con3dBT.attrInfo_.dilationD = 1;
    con3dBT.attrInfo_.padh = 0;
    con3dBT.attrInfo_.padt = 0;
    con3dBT.attrInfo_.padu = 1;
    con3dBT.attrInfo_.padd = 0;
    con3dBT.attrInfo_.padl = 0;
    con3dBT.attrInfo_.padr = 0;

    ge::graphStatus res = con3dBT.CheckPointWise();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckInputDescFail001)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckInputDesc();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckInputDescFail002)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDHWC)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckInputDesc();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckInputDescFail003)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDHWC)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckInputDesc();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckInputDescFail004)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDC1HWC0)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckInputDesc();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckInputDescFail005)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_FRACTAL_Z_3D)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckInputDesc();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckInputDescFail006)
{
    uint32_t aicoreNum = 20;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDC1HWC0)
                      .NodeInputTd(1, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_BF16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDC1HWC0)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckInputDesc();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckFmapNCDHWShapeFail001)
{
    uint32_t aicoreNum = 20;
    gert::StorageShape xShape = {{16, 1, 1, 1, 2, 1}, {16, 1, 1, 1, 2, 1}};
    gert::StorageShape filterShape = {{17, 1, 1, 1, 1}, {17, 1, 1, 1, 1}};
    gert::StorageShape yShape = {{16, 17, 7, 3, 6}, {16, 17, 7, 3, 6}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &filterShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckFmapNCDHWShape();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckFmapNCDHWShapeFail002)
{
    uint32_t aicoreNum = 20;
    gert::StorageShape xShape = {{16, 1, 1, 1, 0}, {16, 1, 1, 1, 0}};
    gert::StorageShape filterShape = {{17, 1, 1, 1, 1}, {17, 1, 1, 1, 1}};
    gert::StorageShape yShape = {{16, 17, 7, 3, 6}, {16, 17, 7, 3, 6}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &filterShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckFmapNCDHWShape();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckFmapShapeFail001)
{
    uint32_t aicoreNum = 20;
    gert::StorageShape xShape = {{16, 0, 1, 1, 2}, {16, 0, 1, 1, 2, 8}};
    gert::StorageShape filterShape = {{17, 1, 1, 1, 1}, {1, 2, 16, 8}};
    gert::StorageShape yShape = {{16, 17, 7, 3, 6}, {16, 7, 2, 3, 6, 8}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &filterShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDC1HWC0)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_FRACTAL_Z_3D)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDC1HWC0)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckFmapShape();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckWeightNCDHWShapeFail001)
{
    uint32_t aicoreNum = 20;
    gert::StorageShape xShape = {{16, 1, 1, 1, 2}, {16, 1, 1, 1, 2}};
    gert::StorageShape filterShape = {{17, 1, 1, 1, 1, 1}, {17, 1, 1, 1, 1, 1}};
    gert::StorageShape yShape = {{16, 17, 7, 3, 6}, {16, 17, 7, 3, 6}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &filterShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckWeightNCDHWShape();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckWeightNCDHWShapeFail002)
{
    uint32_t aicoreNum = 20;
    gert::StorageShape xShape = {{16, 1, 1, 1, 2}, {16, 1, 1, 1, 2}};
    gert::StorageShape filterShape = {{17, 0, 1, 1, 1}, {17, 0, 1, 1, 1}};
    gert::StorageShape yShape = {{16, 17, 7, 3, 6}, {16, 17, 7, 3, 6}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &filterShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckWeightNCDHWShape();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckWeightShapeFail001)
{
    uint32_t aicoreNum = 20;
    gert::StorageShape xShape = {{16, 1, 1, 1, 2}, {16, 1, 1, 1, 2, 8}};
    gert::StorageShape filterShape = {{17, 1, 1, 1, 0}, {0, 2, 16, 8}};
    gert::StorageShape yShape = {{16, 17, 7, 3, 6}, {16, 7, 2, 3, 6, 8}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &filterShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDC1HWC0)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_FRACTAL_Z_3D)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDC1HWC0)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckWeightShape();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckOutputNCDHWShapeFail001)
{
    uint32_t aicoreNum = 20;
    gert::StorageShape xShape = {{16, 1, 1, 1, 2}, {16, 1, 1, 1, 2}};
    gert::StorageShape filterShape = {{17, 1, 1, 1, 1}, {17, 1, 1, 1, 1}};
    gert::StorageShape yShape = {{16, 17, 7, 3, 6, 1}, {16, 17, 7, 3, 6, 1}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &filterShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckOutputNCDHWShape();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckOutputNCDHWShapeFail002)
{
    uint32_t aicoreNum = 20;
    gert::StorageShape xShape = {{16, 1, 1, 1, 2}, {16, 1, 1, 1, 2}};
    gert::StorageShape filterShape = {{17, 1, 1, 1, 1}, {17, 1, 1, 1, 1}};
    gert::StorageShape yShape = {{16, 17, 7, 3, 0}, {16, 17, 7, 3, 0}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &filterShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NCDHW)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckOutputNCDHWShape();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

TEST_F(Conv3DV2TilingRuntime, TestConv3DV2CheckOutputShapeFail001)
{
    uint32_t aicoreNum = 20;
    gert::StorageShape xShape = {{16, 1, 1, 1, 2}, {16, 1, 1, 1, 2, 8}};
    gert::StorageShape filterShape = {{17, 1, 1, 1, 1}, {1, 2, 16, 8}};
    gert::StorageShape yShape = {{0, 17, 7, 3, 6}, {0, 7, 2, 3, 6, 8}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &filterShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDC1HWC0)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_FRACTAL_Z_3D)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_NDC1HWC0)
                      .Build();
    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();

    optiling::Conv3dOpsTiling::Conv3dBaseTiling con3dBT(tilingContext);

    ge::graphStatus res = con3dBT.CheckOutputShape();
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

} // namespace