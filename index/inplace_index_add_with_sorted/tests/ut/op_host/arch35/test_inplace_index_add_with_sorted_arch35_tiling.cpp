/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_inplace_index_add_with_sorted_arch35_tiling.cpp
 * \brief A5 (ascend950) tiling UT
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

using namespace std;
using namespace ge;

namespace {
const uint32_t SORTED_TILING_KEY_ARCH35 = 10000;

struct InplaceIndexAddWithSortedCompileInfoArch35 {
    int32_t totalCoreNum = 64;
    uint64_t ubSizePlatForm = 0;
    uint64_t workspaceSize = 0;
};
} // namespace

class InplaceIndexAddWithSortedTilingArch35 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceIndexAddWithSortedTilingArch35 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceIndexAddWithSortedTilingArch35 TearDown" << std::endl; }
};

namespace {
struct TilingEnv {
    decltype(gert::OpImplRegistry::GetInstance().GetOpImpl("")->tiling) tilingFunc;
    decltype(gert::OpImplRegistry::GetInstance().GetOpImpl("")->tiling_parse) tilingParseFunc;
    fe::PlatFormInfos platformInfo;
    InplaceIndexAddWithSortedCompileInfoArch35 compileInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
};

TilingEnv BuildTilingEnv(uint64_t ubSize = 196608, int32_t coreNum = 64)
{
    TilingEnv env;
    std::string opType("InplaceIndexAddWithSorted");
    env.tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    env.tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    std::stringstream compileInfoStream;
    compileInfoStream << R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                "Intrinsic_fix_pipe_l0c2out": false,
                                                "Intrinsic_data_move_l12ub": true,
                                                "Intrinsic_data_move_l0c2ub": true,
                                                "Intrinsic_data_move_out2l1_nd2nz": false,
                                                "UB_SIZE": )"
                       << ubSize << R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                "CORE_NUM": )"
                       << coreNum << "}}";
    string compileInfoString = compileInfoStream.str();
    GetPlatFormInfos(compileInfoString.c_str(), env.socInfos, env.aicoreSpec, env.intrinsics);

    env.platformInfo.Init();

    auto kernelHolder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compileInfoString.c_str()),
                                      reinterpret_cast<void*>(&env.platformInfo)})
                             .Outputs({&env.compileInfo})
                             .Build();
    EXPECT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", env.socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreSpec", env.aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", env.intrinsics);
    EXPECT_EQ(env.tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    return env;
}
} // namespace

// ----------------------------------------------------------------------------------------------
// 正常场景1：FLOAT16，var[65535,4096] value/indices/pos[63806,...]，64核（Ascend950 32-core tier
// 的 vector_core_cnt=64），触发跨核多批 index 场景
// ----------------------------------------------------------------------------------------------
TEST_F(InplaceIndexAddWithSortedTilingArch35, test_arch35_float16_first_dim_multi_core)
{
    auto env = BuildTilingEnv();

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape inputShape = {{65535, 4096}, {65535, 4096}};
    gert::StorageShape srcShape = {{63806, 4096}, {63806, 4096}};
    gert::StorageShape indicShape = {{63806}, {63806}};
    gert::StorageShape posShape = {{63806}, {63806}};
    gert::StorageShape outputShape = {{65535, 4096}, {65535, 4096}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceIndexAddWithSorted")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&inputShape, &srcShape, &indicShape, &posShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&env.compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&env.platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", env.socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", env.aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", env.intrinsics);

    EXPECT_EQ(env.tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), SORTED_TILING_KEY_ARCH35);
    EXPECT_EQ(tilingContext->GetBlockDim(), 64u);
}

// ----------------------------------------------------------------------------------------------
// 正常场景2：BFLOAT16，小shape，单核也能正确计算（usedCoreNum < coreNum 场景）
// ----------------------------------------------------------------------------------------------
TEST_F(InplaceIndexAddWithSortedTilingArch35, test_arch35_bfloat16_first_dim_small_shape)
{
    auto env = BuildTilingEnv();

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape inputShape = {{23, 4096}, {23, 4096}};
    gert::StorageShape srcShape = {{10, 4096}, {10, 4096}};
    gert::StorageShape indicShape = {{10}, {10}};
    gert::StorageShape posShape = {{10}, {10}};
    gert::StorageShape outputShape = {{23, 4096}, {23, 4096}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceIndexAddWithSorted")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&inputShape, &srcShape, &indicShape, &posShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&env.compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&env.platformInfo))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", env.socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", env.aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", env.intrinsics);

    EXPECT_EQ(env.tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), SORTED_TILING_KEY_ARCH35);
    // usedCoreNum = min(indicesCount=10, coreNum=64) = 10
    EXPECT_EQ(tilingContext->GetBlockDim(), 10u);
}

// ----------------------------------------------------------------------------------------------
// 正常场景3：alpha 使能场景（enableAlpha=1）
// ----------------------------------------------------------------------------------------------
TEST_F(InplaceIndexAddWithSortedTilingArch35, test_arch35_float16_with_alpha)
{
    auto env = BuildTilingEnv();

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape inputShape = {{100, 256}, {100, 256}};
    gert::StorageShape srcShape = {{20, 256}, {20, 256}};
    gert::StorageShape indicShape = {{20}, {20}};
    gert::StorageShape posShape = {{20}, {20}};
    gert::StorageShape alphaShape = {{1}, {1}};
    gert::StorageShape outputShape = {{100, 256}, {100, 256}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceIndexAddWithSorted")
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&inputShape, &srcShape, &indicShape, &posShape, &alphaShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&env.compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&env.platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", env.socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", env.aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", env.intrinsics);

    EXPECT_EQ(env.tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), SORTED_TILING_KEY_ARCH35);
}

// ----------------------------------------------------------------------------------------------
// 正常场景4：indicesCount 单核超过 UB_INDEX_NUM(1536)，触发 UB 内 index 二级分片（eachUBIndexRound>1）
// coreNum=1，indicesCount=2000 => eachUBIndexRound=2, eachUBIndexCount=1536, eachUBIndexTail=464
// ----------------------------------------------------------------------------------------------
TEST_F(InplaceIndexAddWithSortedTilingArch35, test_arch35_ub_index_multi_round)
{
    auto env = BuildTilingEnv(196608, 1);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape inputShape = {{500, 128}, {500, 128}};
    gert::StorageShape srcShape = {{2000, 128}, {2000, 128}};
    gert::StorageShape indicShape = {{2000}, {2000}};
    gert::StorageShape posShape = {{2000}, {2000}};
    gert::StorageShape outputShape = {{500, 128}, {500, 128}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceIndexAddWithSorted")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&inputShape, &srcShape, &indicShape, &posShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&env.compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&env.platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", env.socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", env.aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", env.intrinsics);

    EXPECT_EQ(env.tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), SORTED_TILING_KEY_ARCH35);
    // usedCoreNum = min(2000, 1) = 1
    EXPECT_EQ(tilingContext->GetBlockDim(), 1u);
}

// ----------------------------------------------------------------------------------------------
// 正常场景5：updatesOneTime 超过 maxSize，触发 eachLoop 分块搬运
// UB_SIZE=196608 时 maxSize=9152，构造 updatesOneTime=20000 触发多次循环
// ----------------------------------------------------------------------------------------------
TEST_F(InplaceIndexAddWithSortedTilingArch35, test_arch35_each_loop_split)
{
    auto env = BuildTilingEnv();

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape inputShape = {{50, 20000}, {50, 20000}};
    gert::StorageShape srcShape = {{5, 20000}, {5, 20000}};
    gert::StorageShape indicShape = {{5}, {5}};
    gert::StorageShape posShape = {{5}, {5}};
    gert::StorageShape outputShape = {{50, 20000}, {50, 20000}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceIndexAddWithSorted")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&inputShape, &srcShape, &indicShape, &posShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&env.compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&env.platformInfo))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", env.socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", env.aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", env.intrinsics);

    EXPECT_EQ(env.tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), SORTED_TILING_KEY_ARCH35);
}

// ----------------------------------------------------------------------------------------------
// 异常场景1：axis 非法（非0轴），CheckParam 应返回失败
// ----------------------------------------------------------------------------------------------
TEST_F(InplaceIndexAddWithSortedTilingArch35, test_arch35_invalid_axis_dim)
{
    auto env = BuildTilingEnv();

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape inputShape = {{2, 4096}, {2, 4096}};
    gert::StorageShape srcShape = {{1, 4096}, {1, 4096}};
    gert::StorageShape indicShape = {{1}, {1}};
    gert::StorageShape posShape = {{1}, {1}};
    gert::StorageShape outputShape = {{2, 4096}, {2, 4096}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceIndexAddWithSorted")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&inputShape, &srcShape, &indicShape, &posShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&env.compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&env.platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-5)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(env.tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

// ----------------------------------------------------------------------------------------------
// 异常场景2：var 和 value dtype 不一致
// ----------------------------------------------------------------------------------------------
TEST_F(InplaceIndexAddWithSortedTilingArch35, test_arch35_dtype_mismatch)
{
    auto env = BuildTilingEnv();

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape inputShape = {{23, 4096}, {23, 4096}};
    gert::StorageShape srcShape = {{10, 4096}, {10, 4096}};
    gert::StorageShape indicShape = {{10}, {10}};
    gert::StorageShape posShape = {{10}, {10}};
    gert::StorageShape outputShape = {{23, 4096}, {23, 4096}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceIndexAddWithSorted")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&inputShape, &srcShape, &indicShape, &posShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&env.compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&env.platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(env.tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

// ----------------------------------------------------------------------------------------------
// 异常场景3：var 和 value 在非 axis 维度上 shape 不匹配
// ----------------------------------------------------------------------------------------------
TEST_F(InplaceIndexAddWithSortedTilingArch35, test_arch35_shape_mismatch_non_axis_dim)
{
    auto env = BuildTilingEnv();

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape inputShape = {{23, 4096}, {23, 4096}};
    gert::StorageShape srcShape = {{10, 2048}, {10, 2048}};
    gert::StorageShape indicShape = {{10}, {10}};
    gert::StorageShape posShape = {{10}, {10}};
    gert::StorageShape outputShape = {{23, 4096}, {23, 4096}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceIndexAddWithSorted")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&inputShape, &srcShape, &indicShape, &posShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&env.compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&env.platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(env.tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

// ----------------------------------------------------------------------------------------------
// 异常场景4：sorted_indices/pos dtype 非 int32
// ----------------------------------------------------------------------------------------------
TEST_F(InplaceIndexAddWithSortedTilingArch35, test_arch35_indices_dtype_invalid)
{
    auto env = BuildTilingEnv();

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape inputShape = {{23, 4096}, {23, 4096}};
    gert::StorageShape srcShape = {{10, 4096}, {10, 4096}};
    gert::StorageShape indicShape = {{10}, {10}};
    gert::StorageShape posShape = {{10}, {10}};
    gert::StorageShape outputShape = {{23, 4096}, {23, 4096}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceIndexAddWithSorted")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&inputShape, &srcShape, &indicShape, &posShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&env.compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&env.platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(env.tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

// ----------------------------------------------------------------------------------------------
// 异常场景5：输入维度超过 MAX_DIM_NUM(8)
// ----------------------------------------------------------------------------------------------
TEST_F(InplaceIndexAddWithSortedTilingArch35, test_arch35_dim_num_exceed_limit)
{
    auto env = BuildTilingEnv();

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    gert::StorageShape inputShape = {{2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2}};
    gert::StorageShape srcShape = {{1, 2, 2, 2, 2, 2, 2, 2, 2}, {1, 2, 2, 2, 2, 2, 2, 2, 2}};
    gert::StorageShape indicShape = {{1}, {1}};
    gert::StorageShape posShape = {{1}, {1}};
    gert::StorageShape outputShape = {{2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceIndexAddWithSorted")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&inputShape, &srcShape, &indicShape, &posShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&env.compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&env.platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(env.tilingFunc(tilingContext), ge::GRAPH_FAILED);
}
