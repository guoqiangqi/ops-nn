/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <gtest/gtest.h>
#include "../../../../op_host/mse_loss_v2_tiling.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../../op_kernel/arch35/mse_loss_v2_tiling_data.h"

using namespace ut_util;
using namespace std;
using namespace ge;

static const std::string OP_TYPE = "MSELossV2";

static const std::string COMPILE_INFO_STR = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                      "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                      "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                      "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                      "CORE_NUM": 48}
    })";

struct MSELossV2CompileInfo2 {};

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    std::unique_ptr<uint8_t[]> tilingData;
    size_t tilingDataSize = 0;
};

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape s;
    for (auto d : dims) {
        s.MutableOriginShape().AppendDim(d);
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

static TilingResult RunTiling(const std::vector<int64_t>& selfShape,
                              const std::vector<int64_t>& targetShape,
                              ge::DataType dtype,
                              const std::string& reduction)
{
    TilingResult result;

    gert::StorageShape inputShape = MakeStorageShape(selfShape);
    gert::StorageShape targetShapeStorage = MakeStorageShape(targetShape);

    std::vector<int64_t> outDims;
    if (reduction == "none") {
        outDims = selfShape;
    } else {
        outDims = {1};
    }
    gert::StorageShape outputShape = MakeStorageShape(outDims);

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STR.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    MSELossV2CompileInfo2 compileInfo;

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE.c_str())->tiling_parse;

    auto kernelHolder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(COMPILE_INFO_STR.c_str()), reinterpret_cast<void*>(&platformInfo)})
            .Outputs({&compileInfo})
            .Build();

    if (!kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init()) {
        return result;
    }
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>());

    auto param = gert::TilingData::CreateCap(8192);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(8192);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(OP_TYPE)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&inputShape, &targetShapeStorage})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>(reduction)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    result.status = tilingFunc(tilingContext);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.tilingKey = tilingContext->GetTilingKey();
    }
    return result;
}

class MseLossV2TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "MseLossV2TilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "MseLossV2TilingTest TearDown." << std::endl;
    }
};

// 1. C1 none fp32: reduction=none → Elementwise 路径
TEST_F(MseLossV2TilingTest, c1_none_fp32_rank2)
{
    auto result = RunTiling({2, 3}, {2, 3}, ge::DT_FLOAT, "none");
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "c1_none_fp32_rank2: tilingKey=" << result.tilingKey << std::endl;
}

// 2. C2 normal mean fp32: reduction=mean → Reduction 路径
TEST_F(MseLossV2TilingTest, c2_normal_mean_fp32)
{
    auto result = RunTiling({2, 3, 4}, {2, 3, 4}, ge::DT_FLOAT, "mean");
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "c2_normal_mean_fp32: tilingKey=" << result.tilingKey << std::endl;
}

// 3. C2 normal sum fp16: reduction=sum → Reduction 路径
TEST_F(MseLossV2TilingTest, c2_normal_sum_fp16)
{
    auto result = RunTiling({8, 16}, {8, 16}, ge::DT_FLOAT16, "sum");
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "c2_normal_sum_fp16: tilingKey=" << result.tilingKey << std::endl;
}

// 4. C2 empty mean fp32: N=0 → Empty 路径
TEST_F(MseLossV2TilingTest, c2_empty_mean_fp32)
{
    auto result = RunTiling({0, 4}, {0, 4}, ge::DT_FLOAT, "mean");
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "c2_empty_mean_fp32: tilingKey=" << result.tilingKey << std::endl;
}

// 5. C2 group mean fp32 large: 大 shape → Group 路径
TEST_F(MseLossV2TilingTest, c2_group_mean_fp32_large)
{
    auto result = RunTiling({1024, 1024}, {1024, 1024}, ge::DT_FLOAT, "mean");
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "c2_group_mean_fp32_large: tilingKey=" << result.tilingKey << std::endl;
}

// 6. TilingKey routing: none/mean/empty 三条路径 key 互不相同
TEST_F(MseLossV2TilingTest, routing_three_keys_distinct)
{
    auto rNone  = RunTiling({2, 3}, {2, 3}, ge::DT_FLOAT, "none");
    auto rMean  = RunTiling({2, 3}, {2, 3}, ge::DT_FLOAT, "mean");
    auto rEmpty = RunTiling({0, 3}, {0, 3}, ge::DT_FLOAT, "mean");
    ASSERT_EQ(rNone.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(rMean.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(rEmpty.status, ge::GRAPH_SUCCESS);

    EXPECT_NE(rNone.tilingKey, rMean.tilingKey);
    EXPECT_NE(rNone.tilingKey, rEmpty.tilingKey);
}

// 7. mean/sum 均走 Reduction 路径，tiling 均成功
TEST_F(MseLossV2TilingTest, mean_sum_both_reduction_success)
{
    auto rMean = RunTiling({2, 3, 4}, {2, 3, 4}, ge::DT_FLOAT, "mean");
    auto rSum  = RunTiling({2, 3, 4}, {2, 3, 4}, ge::DT_FLOAT, "sum");
    ASSERT_EQ(rMean.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(rSum.status, ge::GRAPH_SUCCESS);
}

// 8. 全 dtype 覆盖: fp32/fp16/bf16 均成功
TEST_F(MseLossV2TilingTest, dtype_fp32_fp16_bf16_all_success)
{
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        auto result = RunTiling({2, 3, 4}, {2, 3, 4}, dtype, "mean");
        EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    }
}

// 9. 异常: 不支持的 dtype (DT_DOUBLE) 应失败
TEST_F(MseLossV2TilingTest, fail_unsupported_dtype)
{
    auto result = RunTiling({2, 3}, {2, 3}, ge::DT_DOUBLE, "mean");
    EXPECT_NE(result.status, ge::GRAPH_SUCCESS);
}

// 10. 异常: 非法 reduction 应失败
TEST_F(MseLossV2TilingTest, fail_invalid_reduction)
{
    auto result = RunTiling({2, 3}, {2, 3}, ge::DT_FLOAT, "median");
    EXPECT_NE(result.status, ge::GRAPH_SUCCESS);
}
