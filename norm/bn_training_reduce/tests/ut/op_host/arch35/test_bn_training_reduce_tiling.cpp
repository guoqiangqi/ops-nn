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
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../../op_kernel/arch35/bn_training_reduce_tiling_data.h"

using namespace ut_util;
using namespace std;
using namespace ge;

static const std::string OP_TYPE = "BNTrainingReduce";

static const std::string COMPILE_INFO_STR = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                      "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                      "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                      "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                      "CORE_NUM": 64}
    })";

struct BNTrainingReduceCompileInfoUT {};

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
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

static int64_t GetChannelDim(const std::vector<int64_t>& xShape, ge::Format format)
{
    if (format == ge::FORMAT_NHWC) {
        return xShape[3];
    }
    return xShape[1];
}

static TilingResult RunTiling(const std::vector<int64_t>& xShape,
                              ge::DataType dtype,
                              ge::Format format)
{
    TilingResult result;

    gert::StorageShape inputShape = MakeStorageShape(xShape);
    int64_t cDim = GetChannelDim(xShape, format);
    gert::StorageShape sumShape = MakeStorageShape({cDim});
    gert::StorageShape squareSumShape = MakeStorageShape({cDim});

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> versionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    GetPlatFormInfos(COMPILE_INFO_STR.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    BNTrainingReduceCompileInfoUT compileInfo;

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
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", versionInfos);

    tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>());

    auto param = gert::TilingData::CreateCap(8192);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(8192);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(OP_TYPE)
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&inputShape})
                      .OutputShapes({&sumShape, &squareSumShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dtype, format, format)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

class BNTrainingReduceTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "BNTrainingReduceTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "BNTrainingReduceTilingTest TearDown." << std::endl;
    }
};

// 1. NCHW fp32: 标准四维 NCHW 路径
TEST_F(BNTrainingReduceTilingTest, nchw_fp32_case_0)
{
    auto result = RunTiling({2, 3, 4, 5}, ge::DT_FLOAT, ge::FORMAT_NCHW);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "nchw_fp32_case_0: tilingKey=" << result.tilingKey << std::endl;
}

// 2. NHWC fp32: NHWC 路径，C 在 axis 3
TEST_F(BNTrainingReduceTilingTest, nhwc_fp32_case_0)
{
    auto result = RunTiling({2, 4, 5, 3}, ge::DT_FLOAT, ge::FORMAT_NHWC);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "nhwc_fp32_case_0: tilingKey=" << result.tilingKey << std::endl;
}

// 3. NCDHW fp32: 五维 NCDHW 路径
TEST_F(BNTrainingReduceTilingTest, ncdhw_fp32_case_0)
{
    auto result = RunTiling({2, 3, 4, 5, 6}, ge::DT_FLOAT, ge::FORMAT_NCDHW);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "ncdhw_fp32_case_0: tilingKey=" << result.tilingKey << std::endl;
}

// 4. fp16 NCHW: 半精度路径
TEST_F(BNTrainingReduceTilingTest, nchw_fp16_case_0)
{
    auto result = RunTiling({4, 8, 16, 16}, ge::DT_FLOAT16, ge::FORMAT_NCHW);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "nchw_fp16_case_0: tilingKey=" << result.tilingKey << std::endl;
}

// 5. bf16 NCHW: bf16 精度路径
TEST_F(BNTrainingReduceTilingTest, nchw_bf16_case_0)
{
    auto result = RunTiling({4, 8, 16, 16}, ge::DT_BF16, ge::FORMAT_NCHW);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "nchw_bf16_case_0: tilingKey=" << result.tilingKey << std::endl;
}

// 6. ND 4D fp32: ND 格式不支持，应失败
TEST_F(BNTrainingReduceTilingTest, nd_4d_fp32_case_0)
{
    auto result = RunTiling({2, 3, 4, 5}, ge::DT_FLOAT, ge::FORMAT_ND);
    EXPECT_NE(result.status, ge::GRAPH_SUCCESS);
    std::cout << "nd_4d_fp32_case_0: tilingKey=" << result.tilingKey << std::endl;
}

// 7. ND 5D fp32: ND 格式不支持，应失败
TEST_F(BNTrainingReduceTilingTest, nd_5d_fp32_case_0)
{
    auto result = RunTiling({2, 3, 4, 5, 6}, ge::DT_FLOAT, ge::FORMAT_ND);
    EXPECT_NE(result.status, ge::GRAPH_SUCCESS);
    std::cout << "nd_5d_fp32_case_0: tilingKey=" << result.tilingKey << std::endl;
}

// 8. EMPTY_R: R 轴含 0 (N=0) → 每 entry = sum(empty) = 0
TEST_F(BNTrainingReduceTilingTest, empty_r_nchw_fp32)
{
    auto result = RunTiling({0, 3, 4, 5}, ge::DT_FLOAT, ge::FORMAT_NCHW);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "empty_r_nchw_fp32: tilingKey=" << result.tilingKey << std::endl;
}

// 9. EMPTY_A: A 轴含 0 (C=0) → output 空 tensor、kernel 零操作
TEST_F(BNTrainingReduceTilingTest, empty_a_nchw_fp32)
{
    auto result = RunTiling({2, 0, 4, 5}, ge::DT_FLOAT, ge::FORMAT_NCHW);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "empty_a_nchw_fp32: tilingKey=" << result.tilingKey << std::endl;
}

// 10. 大 shape: R 维很大，触发 Group 2D 分核路径
TEST_F(BNTrainingReduceTilingTest, large_shape_group_path)
{
    auto result = RunTiling({1, 1, 256, 512}, ge::DT_FLOAT, ge::FORMAT_NCHW);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    std::cout << "large_shape_group_path: tilingKey=" << result.tilingKey << std::endl;
}

// 11. TilingKey 路由: NCHW(tailR) / NHWC(tailA) / EMPTY 三条路径 key 互不相同
TEST_F(BNTrainingReduceTilingTest, routing_three_keys_distinct)
{
    auto rNchw  = RunTiling({2, 3, 4, 5}, ge::DT_FLOAT, ge::FORMAT_NCHW);
    auto rNhwc  = RunTiling({2, 4, 5, 3}, ge::DT_FLOAT, ge::FORMAT_NHWC);
    auto rEmpty = RunTiling({0, 3, 4, 5}, ge::DT_FLOAT, ge::FORMAT_NCHW);
    ASSERT_EQ(rNchw.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(rNhwc.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(rEmpty.status, ge::GRAPH_SUCCESS);

    EXPECT_NE(rNchw.tilingKey, rNhwc.tilingKey);
    EXPECT_NE(rNchw.tilingKey, rEmpty.tilingKey);
    EXPECT_NE(rNhwc.tilingKey, rEmpty.tilingKey);
}

// 12. 全 dtype 覆盖: fp32/fp16/bf16 均成功
TEST_F(BNTrainingReduceTilingTest, dtype_fp32_fp16_bf16_all_success)
{
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        auto result = RunTiling({2, 3, 4, 5}, dtype, ge::FORMAT_NCHW);
        EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    }
}

// 13. 异常: 不支持的 dtype (DT_INT8) 应失败
TEST_F(BNTrainingReduceTilingTest, fail_unsupported_dtype)
{
    auto result = RunTiling({2, 3, 4, 5}, ge::DT_INT8, ge::FORMAT_NCHW);
    EXPECT_NE(result.status, ge::GRAPH_SUCCESS);
}

// 14. 异常: 不支持的 format (FORMAT_NDHWC) 应失败
TEST_F(BNTrainingReduceTilingTest, fail_unsupported_format)
{
    auto result = RunTiling({2, 3, 4, 5, 6}, ge::DT_FLOAT, ge::FORMAT_NDHWC);
    EXPECT_NE(result.status, ge::GRAPH_SUCCESS);
}
