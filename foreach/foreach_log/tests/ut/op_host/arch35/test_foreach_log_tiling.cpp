/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/foreach_log_tiling_data.h"

using namespace ut_util;

class ForeachLogTilingArch35 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ForeachLogTilingArch35 SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ForeachLogTilingArch35 TearDown" << std::endl; }
};

static void DoCase(std::initializer_list<int64_t> xShape, ge::DataType dt, uint64_t expectKey)
{
    fe::PlatFormInfos pf;
    std::map<std::string, std::string> soc;
    std::map<std::string, std::string> ai;
    std::map<std::string, std::string> intr;
    GetPlatFormInfos(R"({"hardware_info":{"UB_SIZE":253952,"CORE_NUM":64}})", soc, ai, intr);
    pf.Init();

    struct ForeachLogCompileInfo {
    } ci;
    auto opType = std::string("ForeachLog");
    auto tilingFn = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFn = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    ASSERT_NE(tilingFn, nullptr);
    ASSERT_NE(tilingParseFn, nullptr);

    std::string ciStr = R"({"device_id":null})";
    auto kh = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char*>(ciStr.c_str()), reinterpret_cast<void*>(&pf)})
                  .Outputs({&ci})
                  .Build();
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init();
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc);
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", ai);
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intr);
    ASSERT_EQ(tilingParseFn(kh.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    gert::StorageShape xS = {xShape, xShape};
    gert::StorageShape yS = {xShape, xShape};
    auto param = gert::TilingData::CreateCap(8192);
    auto wsh = gert::ContinuousVector::Create<size_t>(4096);
    auto th = gert::TilingContextFaker()
                  .NodeIoNum(1, 1)
                  .IrInstanceNum({1})
                  .InputShapes({&xS})
                  .OutputShapes({&yS})
                  .CompileInfo(&ci)
                  .PlatformInfo(reinterpret_cast<char*>(&pf))
                  .NodeInputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeOutputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_ND)
                  .TilingData(param.get())
                  .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsh.get()))
                  .Build();
    auto* ctx = th.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", ai);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intr);
    EXPECT_EQ(tilingFn(ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetTilingKey(), expectKey);
    auto* tilingData = ctx->GetTilingData<ForeachLogTilingData>();
    EXPECT_GT(tilingData->tileElems, 0U);
    EXPECT_EQ(tilingData->tensorCount, 1);
    int64_t shapeSize = 1;
    for (const int64_t dim : xShape) {
        shapeSize *= dim;
    }
    EXPECT_EQ(tilingData->totalElements, shapeSize);
    EXPECT_EQ(tilingData->tensorDataCountList[0], shapeSize);
    EXPECT_EQ(tilingData->tensorStartList[0], 0);
    EXPECT_EQ(tilingData->tensorStartOffsetList[0], 0);
    EXPECT_EQ(tilingData->tensorEndList[0], 0);
}

// Small single tensor: average below TENSOR_BALANCED_AVG, tensor-balanced
// split (a single core covers the whole list).
TEST_F(ForeachLogTilingArch35, foreach_log_float32) { DoCase({4, 4}, ge::DT_FLOAT, 0); }

TEST_F(ForeachLogTilingArch35, foreach_log_float16) { DoCase({4, 4}, ge::DT_FLOAT16, 0); }

TEST_F(ForeachLogTilingArch35, foreach_log_bfloat16) { DoCase({4, 4}, ge::DT_BF16, 0); }

// One tensor larger than the tensor-balanced average: element-balanced split;
// core 0 covers only the first block range.
TEST_F(ForeachLogTilingArch35, foreach_log_float32_large_flow)
{
    DoCase({524288}, ge::DT_FLOAT, 0);
    // 64 cores, elementsPerBlock=1024: 512 blocks / 64 cores = 8 blocks/core.
}

// A single tensor whose element count exceeds the int32 offset limit must be
// rejected before any narrowing write into the tiling fields.
TEST_F(ForeachLogTilingArch35, foreach_log_float32_int32_overflow_rejected)
{
    fe::PlatFormInfos pf;
    std::map<std::string, std::string> soc;
    std::map<std::string, std::string> ai;
    std::map<std::string, std::string> intr;
    GetPlatFormInfos(R"({"hardware_info":{"UB_SIZE":253952,"CORE_NUM":64}})", soc, ai, intr);
    pf.Init();

    struct ForeachLogCompileInfo {
    } ci;
    auto tilingFn = gert::OpImplRegistry::GetInstance().GetOpImpl("ForeachLog")->tiling;

    gert::StorageShape xS = {{2147483648LL}, {2147483648LL}};
    gert::StorageShape yS = {{2147483648LL}, {2147483648LL}};
    auto param = gert::TilingData::CreateCap(8192);
    auto wsh = gert::ContinuousVector::Create<size_t>(4096);
    auto th = gert::TilingContextFaker()
                  .NodeIoNum(1, 1)
                  .IrInstanceNum({1})
                  .InputShapes({&xS})
                  .OutputShapes({&yS})
                  .CompileInfo(&ci)
                  .PlatformInfo(reinterpret_cast<char*>(&pf))
                  .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                  .TilingData(param.get())
                  .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsh.get()))
                  .Build();
    auto* ctx = th.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", ai);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intr);
    EXPECT_NE(tilingFn(ctx), ge::GRAPH_SUCCESS);
}
