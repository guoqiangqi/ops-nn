/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <string>
#include <map>
#include <memory>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../op_kernel/relu_v3_tiling_data.h"
#include "../../../op_kernel/relu_v3_tiling_key.h"

using namespace ut_util;
using namespace std;

class ReluV3TilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ReluV3TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ReluV3TilingTest TearDown" << std::endl;
    }
};

namespace {
static std::string GetCompileInfoString()
{
    return R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 48}
                            })";
}

struct TilingRunResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    ReluV3TilingData tilingData {};
};

static TilingRunResult RunTilingAndGetData(const gert::StorageShape& xShape, ge::DataType dtype)
{
    TilingRunResult result;
    gert::StorageShape yShape = xShape;
    gert::StorageShape maskShape = xShape;

    std::string compileInfoString = GetCompileInfoString();
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    struct ReluV3CompileInfo {};
    ReluV3CompileInfo compileInfo;

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ReluV3")->tiling;
    if (tilingFunc == nullptr) {
        return result;
    }

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    if (param == nullptr || wsSize == nullptr) {
        return result;
    }

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ReluV3")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape, &maskShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dtype, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0)
                      .NodeOutputTd(0, dtype, ge::FORMAT_NC1HWC0, ge::FORMAT_NC1HWC0)
                      .NodeOutputTd(1, ge::DT_UINT1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    auto context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr) {
        return result;
    }

    result.status = tilingFunc(context);
    if (result.status == ge::GRAPH_SUCCESS && context->GetRawTilingData() != nullptr &&
        context->GetRawTilingData()->GetData() != nullptr) {
        result.tilingData = *reinterpret_cast<ReluV3TilingData*>(context->GetRawTilingData()->GetData());
    }
    return result;
}

static void AssertCommonTilingInvariant(const ReluV3TilingData& td)
{
    EXPECT_GE(td.totalLength, 0);
    EXPECT_GE(td.blockLen, 256);          // MASK_ALIGN_ELEM
    EXPECT_EQ(td.blockLen % 256, 0);      // must be 256-aligned
    EXPECT_GE(td.blockNum, 1);
    EXPECT_GE(td.totalBlocks, 0);

    if (td.totalLength == 0) {
        EXPECT_EQ(td.blockNum, 1);
        EXPECT_EQ(td.blockLen, 256);
    } else {
        EXPECT_GE(td.totalBlocks, 1);
        EXPECT_GE(td.tailElementCount, 1);
        EXPECT_LE(td.tailElementCount, td.blockLen);
    }
}
} // namespace

TEST_F(ReluV3TilingTest, test_case_fp32_tiling_success)
{
    gert::StorageShape xShape = {{2, 3, 4, 8}, {2, 3, 4, 8}};
    auto run = RunTilingAndGetData(xShape, ge::DT_FLOAT);
    ASSERT_EQ(run.status, ge::GRAPH_SUCCESS);

    AssertCommonTilingInvariant(run.tilingData);
    EXPECT_EQ(run.tilingData.totalLength, 192); // 2 * 3 * 4 * 8
    EXPECT_EQ(run.tilingData.tmpBufMode, 0);    // fp32 no temp buffer
    EXPECT_EQ(run.tilingData.totalBlocks, 1);
    EXPECT_EQ(run.tilingData.blockNum, 1);
    EXPECT_EQ(run.tilingData.tailElementCount, run.tilingData.blockLen);
}

TEST_F(ReluV3TilingTest, test_case_bf16_tmpbuf_float_only)
{
    gert::StorageShape xShape = {{2, 3, 4, 8}, {2, 3, 4, 8}};
    auto run = RunTilingAndGetData(xShape, ge::DT_BF16);
    ASSERT_EQ(run.status, ge::GRAPH_SUCCESS);

    AssertCommonTilingInvariant(run.tilingData);
    EXPECT_EQ(run.tilingData.totalLength, 192);
    EXPECT_EQ(run.tilingData.tmpBufMode, 1); // TMPBUF_FLOAT_ONLY
}

TEST_F(ReluV3TilingTest, test_case_int8_tmpbuf_float_and_half)
{
    gert::StorageShape xShape = {{2, 3, 4, 8}, {2, 3, 4, 8}};
    auto run = RunTilingAndGetData(xShape, ge::DT_INT8);
    ASSERT_EQ(run.status, ge::GRAPH_SUCCESS);

    AssertCommonTilingInvariant(run.tilingData);
    EXPECT_EQ(run.tilingData.totalLength, 192);
    EXPECT_EQ(run.tilingData.tmpBufMode, 2); // TMPBUF_FLOAT_AND_HALF

    // 192 elems with blockLen>=256 should still be packed into 1 block.
    EXPECT_EQ(run.tilingData.totalBlocks, 1);
    EXPECT_EQ(run.tilingData.blockNum, 1);
    EXPECT_EQ(run.tilingData.tailElementCount, 192);
}
