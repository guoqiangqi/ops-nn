/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include <string>
#include <map>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"

using namespace ut_util;
using namespace std;
using namespace ge;

static const char* kCompileInfoStr = R"({
    "hardware_info": {
        "BT_SIZE": 0,
        "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false,
        "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true,
        "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 262144,
        "L2_SIZE": 33554432,
        "L1_SIZE": 524288,
        "L0A_SIZE": 65536,
        "L0B_SIZE": 65536,
        "L0C_SIZE": 131072,
        "CORE_NUM": 20
    }
})";

class SyncBatchNormGatherStatsWithCountsTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "SyncBatchNormGatherStatsWithCounts Tiling UT SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "SyncBatchNormGatherStatsWithCounts Tiling UT TearDown" << endl;
    }
};

// Test 1: simplest success case - fp32, RA normal
TEST_F(SyncBatchNormGatherStatsWithCountsTilingTest, tiling_fp32_ra_normal)
{
    gert::StorageShape preReduce = {{8, 64}, {8, 64}};
    gert::StorageShape postReduce = {{1, 64}, {1, 64}};

    string compileInfoStr(kCompileInfoStr);
    map<string, string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    struct SyncBNCompileInfo {};
    SyncBNCompileInfo compileInfo;

    string opType("SyncBatchNormGatherStatsWithCounts");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto kernelHolder = gert::KernelRunContextFaker()
        .KernelIONum(6, 2)
        .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
        .Outputs({&compileInfo})
        .Build();
    kernelHolder.GetContext<gert::TilingParseContext>()
        ->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()
        ->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()
        ->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()
        ->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
        .SetOpType(opType)
        .NodeIoNum(6, 2)
        .IrInstanceNum({1, 1})
        .InputShapes({&preReduce, &preReduce, &preReduce, &preReduce, &postReduce, &postReduce})
        .OutputShapes({&postReduce, &postReduce})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({
            {"momentum", Ops::NN::AnyValue::CreateFrom<float>(0.01f)},
            {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.00001f)}
        })
        .TilingData(param.get())
        .Workspace(wsSize)
        .Build();

    gert::TilingContext* tilingCtx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingCtx, nullptr);
    EXPECT_EQ(tilingFunc(tilingCtx), ge::GRAPH_SUCCESS);
}

// Test 2: fp16
TEST_F(SyncBatchNormGatherStatsWithCountsTilingTest, tiling_fp16_ra_normal)
{
    gert::StorageShape preReduce = {{4, 128}, {4, 128}};
    gert::StorageShape postReduce = {{1, 128}, {1, 128}};

    string compileInfoStr(kCompileInfoStr);
    map<string, string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo; platformInfo.Init();
    struct SyncBNCompileInfo {} compileInfo;

    string opType("SyncBatchNormGatherStatsWithCounts");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto kernelHolder = gert::KernelRunContextFaker()
        .KernelIONum(6, 2)
        .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
        .Outputs({&compileInfo})
        .Build();
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
        .SetOpType(opType).NodeIoNum(6, 2).IrInstanceNum({1, 1})
        .InputShapes({&preReduce, &preReduce, &preReduce, &preReduce, &postReduce, &postReduce})
        .OutputShapes({&postReduce, &postReduce})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({
            {"momentum", Ops::NN::AnyValue::CreateFrom<float>(0.01f)},
            {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.00001f)}
        })
        .TilingData(param.get()).Workspace(wsSize).Build();

    gert::TilingContext* tilingCtx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingCtx, nullptr);
    EXPECT_EQ(tilingFunc(tilingCtx), ge::GRAPH_SUCCESS);
}

// Test 3: R-only (A=1)
TEST_F(SyncBatchNormGatherStatsWithCountsTilingTest, tiling_fp32_r_only)
{
    gert::StorageShape preReduce = {{16, 1}, {16, 1}};
    gert::StorageShape postReduce = {{1, 1}, {1, 1}};

    string compileInfoStr(kCompileInfoStr);
    map<string, string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo; platformInfo.Init();
    struct SyncBNCompileInfo {} compileInfo;

    string opType("SyncBatchNormGatherStatsWithCounts");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto kernelHolder = gert::KernelRunContextFaker()
        .KernelIONum(6, 2)
        .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
        .Outputs({&compileInfo})
        .Build();
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
        .SetOpType(opType).NodeIoNum(6, 2).IrInstanceNum({1, 1})
        .InputShapes({&preReduce, &preReduce, &preReduce, &preReduce, &postReduce, &postReduce})
        .OutputShapes({&postReduce, &postReduce})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({
            {"momentum", Ops::NN::AnyValue::CreateFrom<float>(0.01f)},
            {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.00001f)}
        })
        .TilingData(param.get()).Workspace(wsSize).Build();

    gert::TilingContext* tilingCtx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingCtx, nullptr);
    EXPECT_EQ(tilingFunc(tilingCtx), ge::GRAPH_SUCCESS);
}

// Test 4: invalid dtype -> GRAPH_FAILED
TEST_F(SyncBatchNormGatherStatsWithCountsTilingTest, tiling_invalid_dtype)
{
    gert::StorageShape preReduce = {{8, 64}, {8, 64}};
    gert::StorageShape postReduce = {{1, 64}, {1, 64}};

    string compileInfoStr(kCompileInfoStr);
    map<string, string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo; platformInfo.Init();
    struct SyncBNCompileInfo {} compileInfo;

    string opType("SyncBatchNormGatherStatsWithCounts");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto kernelHolder = gert::KernelRunContextFaker()
        .KernelIONum(6, 2)
        .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
        .Outputs({&compileInfo})
        .Build();
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
        .SetOpType(opType).NodeIoNum(6, 2).IrInstanceNum({1, 1})
        .InputShapes({&preReduce, &preReduce, &preReduce, &preReduce, &postReduce, &postReduce})
        .OutputShapes({&postReduce, &postReduce})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({
            {"momentum", Ops::NN::AnyValue::CreateFrom<float>(0.01f)},
            {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.00001f)}
        })
        .TilingData(param.get()).Workspace(wsSize).Build();

    gert::TilingContext* tilingCtx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingCtx, nullptr);
    EXPECT_EQ(tilingFunc(tilingCtx), ge::GRAPH_FAILED);
}

// Test 6: K=1, C=1024, fp32 — Path A ARA, K=1 子情形（设计 §1.1 步骤 4 "补 ARA" 增广）
//   去 1 删 R(K=1) → [A=1024] → 补 ARA 前置 [A=1, R=1] → [A=1, R=1, A=1024]
//   预期：tiling SUCCESS，走 ARA 分支（isTailR=0, axisNum=3），扩 A 让 aUbFactor 大幅扩展
TEST_F(SyncBatchNormGatherStatsWithCountsTilingTest, tiling_fp32_k1_ara_normal)
{
    gert::StorageShape preReduce = {{1, 1024}, {1, 1024}};
    gert::StorageShape postReduce = {{1, 1024}, {1, 1024}};

    string compileInfoStr(kCompileInfoStr);
    map<string, string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo; platformInfo.Init();
    struct SyncBNCompileInfo {} compileInfo;

    string opType("SyncBatchNormGatherStatsWithCounts");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto kernelHolder = gert::KernelRunContextFaker()
        .KernelIONum(6, 2)
        .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
        .Outputs({&compileInfo})
        .Build();
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
        .SetOpType(opType).NodeIoNum(6, 2).IrInstanceNum({1, 1})
        .InputShapes({&preReduce, &preReduce, &preReduce, &preReduce, &postReduce, &postReduce})
        .OutputShapes({&postReduce, &postReduce})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({
            {"momentum", Ops::NN::AnyValue::CreateFrom<float>(0.01f)},
            {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.00001f)}
        })
        .TilingData(param.get()).Workspace(wsSize).Build();

    gert::TilingContext* tilingCtx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingCtx, nullptr);
    EXPECT_EQ(tilingFunc(tilingCtx), ge::GRAPH_SUCCESS);
}

// Test 7: K=1, C=32, fp16 — Path A ARA, K=1 子情形 + b16 小 C
//   验证 fp16 路径下 K=1 子情形也正常（cast b16↔fp32 路径走通）
TEST_F(SyncBatchNormGatherStatsWithCountsTilingTest, tiling_fp16_k1_small_c)
{
    gert::StorageShape preReduce = {{1, 32}, {1, 32}};
    gert::StorageShape postReduce = {{1, 32}, {1, 32}};

    string compileInfoStr(kCompileInfoStr);
    map<string, string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo; platformInfo.Init();
    struct SyncBNCompileInfo {} compileInfo;

    string opType("SyncBatchNormGatherStatsWithCounts");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto kernelHolder = gert::KernelRunContextFaker()
        .KernelIONum(6, 2)
        .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
        .Outputs({&compileInfo})
        .Build();
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
        .SetOpType(opType).NodeIoNum(6, 2).IrInstanceNum({1, 1})
        .InputShapes({&preReduce, &preReduce, &preReduce, &preReduce, &postReduce, &postReduce})
        .OutputShapes({&postReduce, &postReduce})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({
            {"momentum", Ops::NN::AnyValue::CreateFrom<float>(0.01f)},
            {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.00001f)}
        })
        .TilingData(param.get()).Workspace(wsSize).Build();

    gert::TilingContext* tilingCtx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingCtx, nullptr);
    EXPECT_EQ(tilingFunc(tilingCtx), ge::GRAPH_SUCCESS);
}

// Test 8: K=1, C=1, fp32 — Path A ARA, (K=1, C=1) 全 1 退化（§1.1 步骤 1 "非空保留" 不变量 + 步骤 4 "补 ARA"）
//   去 1 全删 → §1.1 非空保留 [A=1] → 补 ARA → [A=1, R=1, A=1]
//   预期：tiling SUCCESS，axisShape={1,1,1}，usedCoreNum=1，单 chunk 单元素
TEST_F(SyncBatchNormGatherStatsWithCountsTilingTest, tiling_fp32_k1_c1_all_ones)
{
    gert::StorageShape preReduce = {{1, 1}, {1, 1}};
    gert::StorageShape postReduce = {{1, 1}, {1, 1}};

    string compileInfoStr(kCompileInfoStr);
    map<string, string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo; platformInfo.Init();
    struct SyncBNCompileInfo {} compileInfo;

    string opType("SyncBatchNormGatherStatsWithCounts");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto kernelHolder = gert::KernelRunContextFaker()
        .KernelIONum(6, 2)
        .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
        .Outputs({&compileInfo})
        .Build();
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
        .SetOpType(opType).NodeIoNum(6, 2).IrInstanceNum({1, 1})
        .InputShapes({&preReduce, &preReduce, &preReduce, &preReduce, &postReduce, &postReduce})
        .OutputShapes({&postReduce, &postReduce})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({
            {"momentum", Ops::NN::AnyValue::CreateFrom<float>(0.01f)},
            {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.00001f)}
        })
        .TilingData(param.get()).Workspace(wsSize).Build();

    gert::TilingContext* tilingCtx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingCtx, nullptr);
    EXPECT_EQ(tilingFunc(tilingCtx), ge::GRAPH_SUCCESS);
}

// Test 5: A-axis mismatch -> GRAPH_FAILED
TEST_F(SyncBatchNormGatherStatsWithCountsTilingTest, tiling_a_axis_mismatch)
{
    gert::StorageShape preReduce = {{8, 64}, {8, 64}};
    gert::StorageShape postReduce = {{1, 32}, {1, 32}};

    string compileInfoStr(kCompileInfoStr);
    map<string, string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo; platformInfo.Init();
    struct SyncBNCompileInfo {} compileInfo;

    string opType("SyncBatchNormGatherStatsWithCounts");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto kernelHolder = gert::KernelRunContextFaker()
        .KernelIONum(6, 2)
        .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
        .Outputs({&compileInfo})
        .Build();
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
        .SetOpType(opType).NodeIoNum(6, 2).IrInstanceNum({1, 1})
        .InputShapes({&preReduce, &preReduce, &preReduce, &preReduce, &postReduce, &postReduce})
        .OutputShapes({&postReduce, &postReduce})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({
            {"momentum", Ops::NN::AnyValue::CreateFrom<float>(0.01f)},
            {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.00001f)}
        })
        .TilingData(param.get()).Workspace(wsSize).Build();

    gert::TilingContext* tilingCtx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingCtx, nullptr);
    EXPECT_EQ(tilingFunc(tilingCtx), ge::GRAPH_FAILED);
}
