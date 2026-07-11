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
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/foreach_mul_list_tiling_data.h"
#include "../../../../op_kernel/arch35/foreach_mul_list_tiling_key.h"

using namespace ut_util;

class ForeachMulListTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ForeachMulListTilingTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ForeachMulListTilingTest TearDown" << std::endl; }
};

static void DoCase(std::initializer_list<int64_t> xShape, ge::DataType dt, uint64_t expectKey)
{
    fe::PlatFormInfos pf;
    std::map<std::string, std::string> soc, ai, intr;
    GetPlatFormInfos(R"({"hardware_info":{"UB_SIZE":253952,"CORE_NUM":64}})", soc, ai, intr);
    pf.Init();

    struct ForeachMulListCompileInfo {
    } ci;
    auto opType = std::string("ForeachMulList");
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

    gert::StorageShape xS1 = {xShape, xShape};
    gert::StorageShape xS2 = {xShape, xShape};
    gert::StorageShape yS = {xShape, xShape};
    auto param = gert::TilingData::CreateCap(4096);
    auto wsh = gert::ContinuousVector::Create<size_t>(4096);
    auto th = gert::TilingContextFaker()
                  .NodeIoNum(2, 1)
                  .IrInstanceNum({1, 1}, {1})
                  .InputShapes({&xS1, &xS2})
                  .OutputShapes({&yS})
                  .CompileInfo(&ci)
                  .PlatformInfo(reinterpret_cast<char*>(&pf))
                  .NodeInputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeInputTd(1, dt, ge::FORMAT_ND, ge::FORMAT_ND)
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
}

static gert::StorageShape MakeMulStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape s;
    for (auto d : dims) {
        s.MutableStorageShape().AppendDim(d);
        s.MutableOriginShape().AppendDim(d);
    }
    return s;
}

// Runs ForeachMulList arch35 tiling on arbitrary (possibly illegal) x1/x2 lists and
// returns the graphStatus so negative cases can assert GRAPH_FAILED (no-alpha branch).
static ge::graphStatus RunMulListTilingNeg(const std::vector<std::vector<int64_t>>& x1Shapes,
                                           const std::vector<std::vector<int64_t>>& x2Shapes,
                                           ge::DataType dt)
{
    fe::PlatFormInfos pf;
    std::map<std::string, std::string> soc, ai, intr;
    GetPlatFormInfos(R"({"hardware_info":{"UB_SIZE":253952,"CORE_NUM":64}})", soc, ai, intr);
    pf.Init();

    struct ForeachMulListCompileInfo {} ci;
    auto opType = std::string("ForeachMulList");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tilingFn = opImpl->tiling;
    auto tilingParseFn = opImpl->tiling_parse;

    std::string ciStr = R"({"device_id":null})";
    auto kh = gert::KernelRunContextFaker().KernelIONum(2, 1)
        .Inputs({const_cast<char*>(ciStr.c_str()), reinterpret_cast<void*>(&pf)})
        .Outputs({&ci}).Build();
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init();
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc);
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", ai);
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intr);
    if (tilingParseFn(kh.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    size_t x1Num = x1Shapes.size();
    size_t x2Num = x2Shapes.size();
    std::vector<gert::StorageShape> inStore;
    inStore.reserve(x1Num + x2Num);
    for (const auto& s : x1Shapes) {
        inStore.push_back(MakeMulStorageShape(s));
    }
    for (const auto& s : x2Shapes) {
        inStore.push_back(MakeMulStorageShape(s));
    }
    std::vector<void*> inRefs;
    for (auto& ss : inStore) {
        inRefs.push_back(&ss);
    }
    std::vector<gert::StorageShape> outStore;
    outStore.reserve(x1Num);
    for (const auto& s : x1Shapes) {
        outStore.push_back(MakeMulStorageShape(s));
    }
    std::vector<void*> outRefs;
    for (auto& ss : outStore) {
        outRefs.push_back(&ss);
    }

    auto param = gert::TilingData::CreateCap(4096);
    auto wsh = gert::ContinuousVector::Create<size_t>(4096);
    gert::TilingContextFaker faker;
    faker.NodeIoNum(2, 1)
        .IrInstanceNum({static_cast<uint32_t>(x1Num), static_cast<uint32_t>(x2Num)},
                       {static_cast<uint32_t>(x1Num)})
        .InputShapes(inRefs).OutputShapes(outRefs)
        .CompileInfo(&ci).PlatformInfo(reinterpret_cast<char*>(&pf));
    // NodeInputTd is indexed by IR input (0=x1, 1=x2) and sets the dtype for all instances.
    faker.NodeInputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_ND);
    faker.NodeInputTd(1, dt, ge::FORMAT_ND, ge::FORMAT_ND);
    faker.NodeOutputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_ND);
    auto th = faker.TilingData(param.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsh.get()))
        .Build();
    auto* ctx = th.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", ai);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intr);
    return tilingFn(ctx);
}

// NOTE: the x2-tensor-count check requires a list with >=2 tensors (IrInstanceNum >= 2),
// but the tiling-context faker returns a nil PlatformInfo/CompileInfo for any IR input with
// instance num >= 2, so that context cannot be driven through the tiling function. That
// validation is therefore not covered here; the shape-equality check below is exercisable
// with single-tensor lists.

// x1/x2 per-tensor shape not strictly equal.
TEST_F(ForeachMulListTilingTest, foreach_mul_list_neg_shape_mismatch)
{
    EXPECT_EQ(RunMulListTilingNeg({{4, 4}}, {{4, 8}}, ge::DT_FLOAT), ge::GRAPH_FAILED);
}

TEST_F(ForeachMulListTilingTest, foreach_mul_list_float32)
{
    DoCase({4, 4}, ge::DT_FLOAT, GET_TPL_TILING_KEY(FOREACH_MUL_LIST_TPL_SCH_MODE_FLOAT));
}

TEST_F(ForeachMulListTilingTest, foreach_mul_list_float16)
{
    DoCase({4, 4}, ge::DT_FLOAT16, GET_TPL_TILING_KEY(FOREACH_MUL_LIST_TPL_SCH_MODE_FLOAT16));
}

TEST_F(ForeachMulListTilingTest, foreach_mul_list_bf16)
{
    DoCase({4, 4}, ge::DT_BF16, GET_TPL_TILING_KEY(FOREACH_MUL_LIST_TPL_SCH_MODE_BF16));
}

TEST_F(ForeachMulListTilingTest, foreach_mul_list_int32)
{
    DoCase({4, 4}, ge::DT_INT32, GET_TPL_TILING_KEY(FOREACH_MUL_LIST_TPL_SCH_MODE_INT32));
}
