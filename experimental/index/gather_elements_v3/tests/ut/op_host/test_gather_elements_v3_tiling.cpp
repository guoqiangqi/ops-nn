/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>

#include "gtest/gtest.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "../../../op_kernel/gather_elements_v3_tiling_data.h"

using namespace ge;
using namespace std;
using namespace ut_util;

namespace {
constexpr char kCompileInfo[] = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                    "CORE_NUM": 40}
                    })";

ge::graphStatus RunGatherElementsV3Tiling(gert::StorageShape& xShape, gert::StorageShape& indexShape,
                                          gert::StorageShape& yShape, int64_t dim,
                                          GatherElementsV3TilingData* result = nullptr)
{
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(kCompileInfo, socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    int32_t compileInfo = 0;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    if (tilingData == nullptr || workspaceSizeHolder == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType("GatherElementsV3")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &indexShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(dim)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspaceSize)
                      .Build();

    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherElementsV3");
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto status = opImpl->tiling(context);
    if (status == ge::GRAPH_SUCCESS && result != nullptr) {
        *result = *context->GetTilingData<GatherElementsV3TilingData>();
    }
    return status;
}
} // namespace

TEST(GatherElementsV3Tiling, flattened_shape_product_overflow_fails)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("GatherElementsV3"), nullptr);
    gert::StorageShape xShape = {{1, 2, 65536, 65536}, {1, 2, 65536, 65536}};
    gert::StorageShape indexShape = {{1, 2, 1, 1}, {1, 2, 1, 1}};
    gert::StorageShape yShape = {{1, 2, 1, 1}, {1, 2, 1, 1}};

    EXPECT_EQ(RunGatherElementsV3Tiling(xShape, indexShape, yShape, 1), ge::GRAPH_FAILED);
}

TEST(GatherElementsV3Tiling, flattened_shape_product_within_u32_succeeds)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("GatherElementsV3"), nullptr);
    gert::StorageShape xShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape indexShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape yShape = {{2, 3, 4}, {2, 3, 4}};

    GatherElementsV3TilingData tiling{};
    EXPECT_EQ(RunGatherElementsV3Tiling(xShape, indexShape, yShape, 1, &tiling), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.xPreDim, 2);
    EXPECT_EQ(tiling.xGatherDim, 3);
    EXPECT_EQ(tiling.xPostDim, 4);
    EXPECT_EQ(tiling.idxPreDim, 2);
    EXPECT_EQ(tiling.idxGatherDim, 3);
    EXPECT_EQ(tiling.idxPostDim, 4);
    EXPECT_EQ(tiling.tileSize, 4);
    EXPECT_EQ(tiling.usedCores, 6);
}

TEST(GatherElementsV3Tiling, rejects_rank_mismatch)
{
    gert::StorageShape xShape = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    gert::StorageShape indexShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape yShape = {{2, 3, 4}, {2, 3, 4}};

    EXPECT_EQ(RunGatherElementsV3Tiling(xShape, indexShape, yShape, 1), ge::GRAPH_FAILED);
}

TEST(GatherElementsV3Tiling, rejects_row_traversal_uint32_overflow)
{
    gert::StorageShape xShape = {{65535, 65537, 1}, {65535, 65537, 1}};
    gert::StorageShape indexShape = {{65535, 65537, 1}, {65535, 65537, 1}};
    gert::StorageShape yShape = {{65535, 65537, 1}, {65535, 65537, 1}};

    EXPECT_EQ(RunGatherElementsV3Tiling(xShape, indexShape, yShape, 1), ge::GRAPH_FAILED);
}

TEST(GatherElementsV3Tiling, allows_large_unused_post_product)
{
    gert::StorageShape xShape = {{1, 1, 65536, 65536}, {1, 1, 65536, 65536}};
    gert::StorageShape indexShape = {{1, 1, 1, 1}, {1, 1, 1, 1}};
    gert::StorageShape yShape = {{1, 1, 1, 1}, {1, 1, 1, 1}};
    EXPECT_EQ(RunGatherElementsV3Tiling(xShape, indexShape, yShape, 1), ge::GRAPH_SUCCESS);
}

TEST(GatherElementsV3Tiling, allows_large_unused_prefix_product)
{
    gert::StorageShape xShape = {{65536, 65536, 1, 1}, {65536, 65536, 1, 1}};
    gert::StorageShape indexShape = {{1, 1, 1, 1}, {1, 1, 1, 1}};
    gert::StorageShape yShape = {{1, 1, 1, 1}, {1, 1, 1, 1}};

    EXPECT_EQ(RunGatherElementsV3Tiling(xShape, indexShape, yShape, 2), ge::GRAPH_SUCCESS);
}

TEST(GatherElementsV3Tiling, allows_empty_output_with_large_post_product)
{
    gert::StorageShape xShape = {{0, 2, 65536, 65536}, {0, 2, 65536, 65536}};
    gert::StorageShape indexShape = {{0, 2, 1, 1}, {0, 2, 1, 1}};
    gert::StorageShape yShape = {{0, 2, 1, 1}, {0, 2, 1, 1}};
    EXPECT_EQ(RunGatherElementsV3Tiling(xShape, indexShape, yShape, 1), ge::GRAPH_SUCCESS);
}

TEST(GatherElementsV3Tiling, allows_empty_post_with_large_x_post_product)
{
    gert::StorageShape xShape = {{1, 2, 65536, 65536}, {1, 2, 65536, 65536}};
    gert::StorageShape indexShape = {{1, 2, 1, 0}, {1, 2, 1, 0}};
    gert::StorageShape yShape = {{1, 2, 1, 0}, {1, 2, 1, 0}};
    EXPECT_EQ(RunGatherElementsV3Tiling(xShape, indexShape, yShape, 1), ge::GRAPH_SUCCESS);
}
