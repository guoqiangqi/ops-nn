/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "../../../../foreach_utils/op_host/foreach_tiling_def.h"

class ForeachCommonTiling : public testing::Test
{
protected:
    static void SetUpTestCase() { std::cout << "ForeachCommonTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ForeachCommonTiling TearDown" << std::endl; }
};

static const char* COMPILE_INFO = R"({
    "hardware_info": {
        "BT_SIZE": 0,
        "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false,
        "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true,
        "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 196608,
        "L2_SIZE": 33554432,
        "L1_SIZE": 524288,
        "L0A_SIZE": 65536,
        "L0B_SIZE": 65536,
        "L0C_SIZE": 131072,
        "CORE_NUM": 48
    }
})";

static void RunTilingTest(ge::DataType dtype, uint64_t expectedKey)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("ForeachExpm1");
    ASSERT_NE(opImpl, nullptr);
    auto tilingFunc = opImpl->tiling;
    auto parseFunc = opImpl->tiling_parse;

    std::string compileInfo(COMPILE_INFO);
    map<string, string> socInfos, spec, intrinsics;
    GetPlatFormInfos(compileInfo.c_str(), socInfos, spec, intrinsics);

    fe::PlatFormInfos platInfo;
    platInfo.Init();
    struct CompileInfo {} compileInfo;

    auto kHolder = gert::KernelRunContextFaker()
        .KernelIONum(2, 1)
        .Inputs({const_cast<char*>(compileInfo.c_str()), &platInfo})
        .Outputs({&compileInfo})
        .Build();

    kHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init();
    kHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", spec);
    kHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(parseFunc(kHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto ws = gert::ContinuousVector::Create<size_t>(4096);
    gert::StorageShape inputs = {{3, 6, 5}};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(1, 1).IrInstanceNum({1})
                      .InputShapes({&inputs}).OutputShapes({&inputs})
                      .CompileInfo(&compileInfo).PlatformInfo((char*)&platInfo)
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get()).Workspace(reinterpret_cast<gert::ContinuousVector*>(ws.get()))
                      .Build();

    auto* ctx = holder.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetTilingKey(), expectedKey);
}

TEST_F(ForeachCommonTiling, tiling_fp16) { RunTilingTest(ge::DT_FLOAT16, 1); }
TEST_F(ForeachCommonTiling, tiling_fp32) { RunTilingTest(ge::DT_FLOAT, 2); }
TEST_F(ForeachCommonTiling, tiling_int16) { RunTilingTest(ge::DT_INT16, 5); }
TEST_F(ForeachCommonTiling, tiling_int8) { RunTilingTest(ge::DT_INT8, 7); }
TEST_F(ForeachCommonTiling, tiling_uint8) { RunTilingTest(ge::DT_UINT8, 8); }