/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#include <map>
#include <string>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "loss/soft_margin_loss/op_host/arch35/soft_margin_loss_tiling.h"

namespace {
using namespace std;

ge::graphStatus RunTiling(const string& reduction, gert::ContinuousVector* workspace, uint64_t& workspaceSize)
{
    constexpr char hardwareInfo[] = R"({"hardware_info":{"UB_SIZE":253952,"CORE_NUM":64}})";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(hardwareInfo, socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::SoftMarginLossCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;

    gert::StorageShape inputShape = {{65}, {65}};
    gert::StorageShape outputShape = reduction == "none" ? gert::StorageShape{{65}, {65}}
                                                          : gert::StorageShape{{}, {}};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("SoftMarginLoss")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&inputShape, &inputShape})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<string>(reduction)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SoftMarginLoss");
    if (impl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto status = impl->tiling(context);
    if (status == ge::GRAPH_SUCCESS && workspace != nullptr) {
        workspaceSize = context->GetWorkspaceSizes(1)[0];
    }
    return status;
}
} // namespace

class SoftMarginLossTilingTest : public testing::Test {};

TEST_F(SoftMarginLossTilingTest, AcceptsAllSupportedReductions)
{
    for (const string& reduction : {"none", "mean", "sum"}) {
        auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
        auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
        uint64_t workspaceSize = 0;
        EXPECT_EQ(RunTiling(reduction, workspace, workspaceSize), ge::GRAPH_SUCCESS) << reduction;
        if (reduction == "none") {
            EXPECT_EQ(workspaceSize, 16U * 1024U * 1024U);
        }
    }
}

TEST_F(SoftMarginLossTilingTest, RejectsUnsupportedReduction)
{
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(RunTiling("invalid", workspace, workspaceSize), ge::GRAPH_FAILED);
}

TEST_F(SoftMarginLossTilingTest, RejectsNullWorkspaceForElementwisePath)
{
    uint64_t workspaceSize = 0;
    EXPECT_EQ(RunTiling("none", nullptr, workspaceSize), ge::GRAPH_FAILED);
}
