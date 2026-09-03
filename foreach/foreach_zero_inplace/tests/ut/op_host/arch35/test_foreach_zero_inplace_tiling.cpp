/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>

#include <gtest/gtest.h>

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../../foreach_utils/op_host/foreach_tiling_common.h"

namespace {

const char* kCompileInfo = R"({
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
        "CORE_NUM": 64
    }
})";

ge::graphStatus RunForeachZeroInplaceTiling(const std::string& socVersion, const std::string& npuArch,
                                            ge::Format originFormat, ge::Format storageFormat)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("ForeachZeroInplace");
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    std::map<std::string, std::string> socVersionInfo = {
        {"Short_SoC_version", socVersion}, {"NpuArch", npuArch}};
    std::map<std::string, std::string> socInfo;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(kCompileInfo, socInfo, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::ForeachCompileInfo compileInfo;
    gert::StorageShape inputShape = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType("ForeachZeroInplace")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&inputShape})
                      .OutputShapes({&inputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, originFormat, storageFormat)
                      .NodeOutputTd(0, ge::DT_FLOAT, originFormat, storageFormat)
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    auto context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfo);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    context->GetPlatformInfo()->SetPlatformRes("version", socVersionInfo);
    return opImpl->tiling(context);
}

} // namespace

class ForeachZeroInplaceTilingArch35 : public testing::Test {};

TEST_F(ForeachZeroInplaceTilingArch35, ascend950_accepts_nd)
{
    EXPECT_EQ(RunForeachZeroInplaceTiling("Ascend950", "3510", ge::FORMAT_ND, ge::FORMAT_ND), ge::GRAPH_SUCCESS);
}

TEST_F(ForeachZeroInplaceTilingArch35, ascend950_rejects_nchw)
{
    EXPECT_EQ(RunForeachZeroInplaceTiling("Ascend950", "3510", ge::FORMAT_NCHW, ge::FORMAT_NCHW), ge::GRAPH_FAILED);
}

TEST_F(ForeachZeroInplaceTilingArch35, ascend950_rejects_nhwc)
{
    EXPECT_EQ(RunForeachZeroInplaceTiling("Ascend950", "3510", ge::FORMAT_NHWC, ge::FORMAT_NHWC), ge::GRAPH_FAILED);
}

TEST_F(ForeachZeroInplaceTilingArch35, ascend950_rejects_non_nd_origin_format)
{
    EXPECT_EQ(RunForeachZeroInplaceTiling("Ascend950", "3510", ge::FORMAT_NCHW, ge::FORMAT_ND), ge::GRAPH_FAILED);
}

TEST_F(ForeachZeroInplaceTilingArch35, ascend950_rejects_non_nd_storage_format)
{
    EXPECT_EQ(RunForeachZeroInplaceTiling("Ascend950", "3510", ge::FORMAT_ND, ge::FORMAT_NCHW), ge::GRAPH_FAILED);
}

TEST_F(ForeachZeroInplaceTilingArch35, ascend910b_keeps_legacy_format_behavior)
{
    EXPECT_EQ(RunForeachZeroInplaceTiling("Ascend910B", "2201", ge::FORMAT_NCHW, ge::FORMAT_NCHW),
              ge::GRAPH_SUCCESS);
}
