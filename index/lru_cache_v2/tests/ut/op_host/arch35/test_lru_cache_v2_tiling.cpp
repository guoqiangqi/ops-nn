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
 * \file test_lru_cache_v2_tiling.cpp
 * \brief lru_cache_v2 tiling test
 */

#include <iostream>
#include <map>
#include <string>
#include <gtest/gtest.h>

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../../../tests/ut/common/any_value.h"
#include "../../../../op_host/arch35/lru_cache_v2_tiling_arch35.h"

using namespace ge;
using namespace ut_util;

namespace {
class LRUCacheV2TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LRUCacheV2 Tiling Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "LRUCacheV2 Tiling Test TearDown" << std::endl; }
};

TEST_F(LRUCacheV2TilingTest, tiling_succeed)
{
    std::string compileInfoString = R"({
       "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                         "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                         "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                         "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                         "CORE_NUM": 40}
                         })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::LRUCacheV2CompileInfo compileInfo;

    std::string opType("LRUCacheV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    auto* parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    ASSERT_TRUE(parseContext->GetPlatformInfo()->Init());
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape indexListShape = {{128}, {128}};
    gert::StorageShape dataShape = {{128, 8}, {128, 8}};
    gert::StorageShape cacheShape = {{4096}, {4096}};
    gert::StorageShape tagShape = {{512}, {512}};
    gert::StorageShape lastCallShape = {{1}, {1}};
    gert::StorageShape outDataShape;
    gert::StorageShape outCacheShape;
    gert::StorageShape outTagShape;
    gert::StorageShape outOffsetShape;
    gert::StorageShape outNotInCacheShape;
    gert::StorageShape outNumShape;

    auto holder = gert::TilingContextFaker()
                      .SetOpType("LRUCacheV2")
                      .NodeIoNum(5, 6)
                      .InputShapes({&indexListShape, &dataShape, &cacheShape, &tagShape, &lastCallShape})
                      .OutputShapes({&outDataShape, &outCacheShape, &outTagShape, &outOffsetShape,
                                     &outNotInCacheShape, &outNumShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"pre_route_count", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .TilingData(param.get())
                      .Workspace(workspaceSize)
                      .Build();

    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tilingContext->GetTilingKey(), 0);
    ASSERT_EQ(tilingContext->GetBlockDim(), 1);
    auto actualWorkspaceSizes = tilingContext->GetWorkspaceSizes(1);
    ASSERT_NE(actualWorkspaceSizes, nullptr);
    constexpr size_t ASCENDC_TOOLS_WORKSPACE = 16 * 1024 * 1024;
    ASSERT_GE(actualWorkspaceSizes[0], ASCENDC_TOOLS_WORKSPACE);
}
} // namespace
