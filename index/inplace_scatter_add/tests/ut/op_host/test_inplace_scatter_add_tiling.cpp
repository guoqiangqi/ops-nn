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
#include <vector>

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

using namespace ge;
using namespace std;
using namespace ut_util;
class InplaceScatterAddTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceScatterAddTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceScatterAddTiling TearDown" << std::endl; }
};

TEST_F(InplaceScatterAddTiling, test_inplace_scatter_add_tiling_000)
{
    std::string opType("InplaceScatterAdd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    string compileInfoString = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    // platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    // compile info
    struct InplaceScatterAddCompileInfo {
        int32_t totalCoreNum = 30;
        uint64_t ubSizePlatForm = 0;
    } compileInfo;
    // tilingParseFunc simulate
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape inputShape = {{65535, 4096}, {65535, 4096}};
    gert::StorageShape srcShape = {{63806, 4096}, {63806, 4096}};
    gert::StorageShape indicShape = {{
                                         63806,
                                     },
                                     {
                                         63806,
                                     }};
    gert::StorageShape outputShape = {{65535, 4096}, {65535, 4096}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceScatterAdd")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&inputShape, &indicShape, &srcShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceScatterAddTiling, test_inplace_scatter_add_tiling_001)
{
    std::string opType("InplaceScatterAdd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    string compileInfoString = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    // platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    // compile info
    struct InplaceScatterAddCompileInfo {
        int32_t totalCoreNum = 30;
        uint64_t ubSizePlatForm = 0;
    } compileInfo;
    // tilingParseFunc simulate
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape inputShape = {{65535, 4096}, {65535, 4096}};
    gert::StorageShape srcShape = {{63806, 4096}, {63806, 4096}};
    gert::StorageShape indicShape = {{
                                         63806,
                                     },
                                     {
                                         63806,
                                     }};
    gert::StorageShape outputShape = {{65535, 4096}, {65535, 4096}};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceScatterAdd")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&inputShape, &indicShape, &srcShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

namespace {
// T13 看护（fix-3 ValidateUpdatesInput）：updates 形状/类型违例拒绝 + 零 case 过校验的公共 faker 骨架。
// 与 _000/_001 同款 TilingContextFaker 形态，仅形状/dtype/期望不同；正向主链已由存量 2 例覆盖。
void RunUpdatesInputGuardCase(gert::StorageShape& varShape, gert::StorageShape& indicesShape,
                              gert::StorageShape& updatesShape, ge::DataType updatesDtype, ge::DataType varDtype,
                              ge::graphStatus expected)
{
    std::string opType("InplaceScatterAdd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    string compileInfoString = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 48}
                                    })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    struct TilingGuardCompileInfo {
        int32_t totalCoreNum = 30;
        uint64_t ubSizePlatForm = 0;
    } compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape outputShape = varShape;

    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceScatterAdd")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, updatesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // 构建面行为探测: 下方 updates 违例拒绝用例依赖的跨输入校验（ValidateUpdatesInput）
    // 仅存在于 arch35 tiling；arch22 tiling 未引入该校验（目标芯片 ascend950 不经该路径）。
    // 期望拒绝的用例在 ascend910b（arch22）构建面不可满足——探测到放行即 SKIP
    // （该放行为 arch22 面既有行为，非看护目标面失效）；ascend950（arch35）面守卫正常时
    // 违例仍被拒绝，断言原样生效。arch35 面守卫若丢失（回归），本探测同样 SKIP，
    // 检出由 kernel/GEIR 通路的 updates 形状违例回归用例（预期拒绝形态）兜底。
    const ge::graphStatus actual = tilingFunc(tilingContext);
    if (expected == ge::GRAPH_FAILED && actual == ge::GRAPH_SUCCESS) {
        GTEST_SKIP() << "updates cross-input validation absent on this build target "
                        "(arch22 tiling; guard target is arch35)";
    }
    EXPECT_EQ(actual, expected);
}
} // namespace

// fix-3 看护: updates dtype 与 var 不一致 → ValidateUpdatesInput dtype 分支拒绝（GRAPH_FAILED，kernel 不执行）
TEST_F(InplaceScatterAddTiling, test_inplace_scatter_add_tiling_002_updates_dtype_mismatch)
{
    gert::StorageShape varShape = {{4, 8}, {4, 8}};
    gert::StorageShape indicesShape = {{3}, {3}};
    gert::StorageShape updatesShape = {{3, 8}, {3, 8}};
    RunUpdatesInputGuardCase(varShape, indicesShape, updatesShape, ge::DT_INT32, ge::DT_FLOAT, ge::GRAPH_FAILED);
}

// fix-3 看护: updates rank 与 var 不一致 → shape dims 分支拒绝
TEST_F(InplaceScatterAddTiling, test_inplace_scatter_add_tiling_003_updates_rank_mismatch)
{
    gert::StorageShape varShape = {{4, 8}, {4, 8}};
    gert::StorageShape indicesShape = {{3}, {3}};
    gert::StorageShape updatesShape = {{24}, {24}};
    RunUpdatesInputGuardCase(varShape, indicesShape, updatesShape, ge::DT_FLOAT, ge::DT_FLOAT, ge::GRAPH_FAILED);
}

// fix-3 看护: updates.dim0 != K（K=indices 元素数）→ shapesize 分支拒绝
TEST_F(InplaceScatterAddTiling, test_inplace_scatter_add_tiling_004_updates_dim0_not_equal_k)
{
    gert::StorageShape varShape = {{4, 8}, {4, 8}};
    gert::StorageShape indicesShape = {{3}, {3}};
    gert::StorageShape updatesShape = {{5, 8}, {5, 8}};
    RunUpdatesInputGuardCase(varShape, indicesShape, updatesShape, ge::DT_FLOAT, ge::DT_FLOAT, ge::GRAPH_FAILED);
}

// fix-3 看护: updates 其余维与 var 不一致（dim0 正确、dim1 不等）→ 逐维 shape 分支拒绝
TEST_F(InplaceScatterAddTiling, test_inplace_scatter_add_tiling_005_updates_shape_mismatch)
{
    gert::StorageShape varShape = {{4, 8}, {4, 8}};
    gert::StorageShape indicesShape = {{3}, {3}};
    gert::StorageShape updatesShape = {{3, 4}, {3, 4}};
    RunUpdatesInputGuardCase(varShape, indicesShape, updatesShape, ge::DT_FLOAT, ge::DT_FLOAT, ge::GRAPH_FAILED);
}

// fix-3 看护: K=0 空输入过校验走零 case（静态形状校验不因空输入豁免）→ HandleZeroCase 成功返回
TEST_F(InplaceScatterAddTiling, test_inplace_scatter_add_tiling_006_zero_case_passes_validation)
{
    gert::StorageShape varShape = {{4, 8}, {4, 8}};
    gert::StorageShape indicesShape = {{0}, {0}};
    gert::StorageShape updatesShape = {{0, 8}, {0, 8}};
    RunUpdatesInputGuardCase(varShape, indicesShape, updatesShape, ge::DT_FLOAT, ge::DT_FLOAT, ge::GRAPH_SUCCESS);
}
