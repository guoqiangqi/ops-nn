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
 * \file test_foreach_exp_tiling.cpp
 * \brief arch35 SIMT tiling UT for foreach_exp (Ascend950)
 */

#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/foreach_exp_tiling_data.h"
using namespace ut_util;

struct TilingRunResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0U;
};

// xTensors 非空时按实例注入输入 Tensor（用于构造列表内混合 dtype 的拒绝场景），此时 inDt 不生效
static TilingRunResult RunTiling(const std::vector<gert::StorageShape*>& xShapes, ge::DataType inDt,
                                 const std::vector<gert::StorageShape*>& yShapes, ge::DataType outDt,
                                 uint32_t inInstances, uint32_t outInstances,
                                 const std::vector<gert::Tensor*>& xTensors = {})
{
    fe::PlatFormInfos pf;
    std::map<std::string, std::string> soc, ai, intr;
    GetPlatFormInfos(R"({"hardware_info":{"UB_SIZE":253952,"CORE_NUM":64}})", soc, ai, intr);
    pf.Init();
    struct CompileInfo {
    } ci;
    auto opType = std::string("ForeachExp");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    EXPECT_NE(opImpl, nullptr);
    if (opImpl == nullptr || opImpl->tiling == nullptr || opImpl->tiling_parse == nullptr) {
        return {};
    }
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
    EXPECT_EQ(opImpl->tiling_parse(kh.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsh = gert::ContinuousVector::Create<size_t>(4096);
    gert::TilingContextFaker tilingFaker;
    tilingFaker.NodeIoNum(1, 1).IrInstanceNum({inInstances}, {outInstances}).InputShapes(xShapes).OutputShapes(yShapes);
    if (!xTensors.empty()) {
        tilingFaker.InputTensors(xTensors);
    } else if (inInstances > 0U) {
        tilingFaker.NodeInputTd(0, inDt, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (uint32_t i = 0; i < outInstances; i++) {
        tilingFaker.NodeOutputTd(static_cast<int32_t>(i), outDt, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto th = tilingFaker.CompileInfo(&ci)
                  .PlatformInfo(reinterpret_cast<char*>(&pf))
                  .TilingData(param.get())
                  .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsh.get()))
                  .Build();
    auto* ctx = th.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", ai);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intr);
    TilingRunResult result;
    result.status = opImpl->tiling(ctx);
    result.tilingKey = ctx->GetTilingKey();
    return result;
}

static void DoCase(std::initializer_list<int64_t> xShape, ge::DataType inDt, ge::DataType outDt, uint64_t expectKey)
{
    gert::StorageShape xS = {xShape, xShape};
    gert::StorageShape yS = {xShape, xShape};
    auto result = RunTiling({&xS}, inDt, {&yS}, outDt, 1U, 1U);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, expectKey);
}

static void DoRejectCase(std::initializer_list<int64_t> xShape, ge::DataType inDt,
                         std::initializer_list<int64_t> yShape, ge::DataType outDt)
{
    gert::StorageShape xS = {xShape, xShape};
    gert::StorageShape yS = {yShape, yShape};
    auto result = RunTiling({&xS}, inDt, {&yS}, outDt, 1U, 1U);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

class ForeachExpTiling35 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ForeachExpTiling35 SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ForeachExpTiling35 TearDown" << std::endl; }
};

// 正向：浮点输入输出同 dtype（回归）
TEST_F(ForeachExpTiling35, foreach_exp_float32) { DoCase({4, 4}, ge::DT_FLOAT, ge::DT_FLOAT, 0); }

TEST_F(ForeachExpTiling35, foreach_exp_float16) { DoCase({4, 4}, ge::DT_FLOAT16, ge::DT_FLOAT16, 1); }

TEST_F(ForeachExpTiling35, foreach_exp_bfloat16) { DoCase({4, 4}, ge::DT_BF16, ge::DT_BF16, 2); }

// 正向：整型输入按索引配对提升 float32 输出（tiling key 3/4/5）
TEST_F(ForeachExpTiling35, foreach_exp_int16_to_float) { DoCase({4, 4}, ge::DT_INT16, ge::DT_FLOAT, 3); }

TEST_F(ForeachExpTiling35, foreach_exp_int8_to_float) { DoCase({4, 4}, ge::DT_INT8, ge::DT_FLOAT, 4); }

TEST_F(ForeachExpTiling35, foreach_exp_uint8_to_float) { DoCase({4, 4}, ge::DT_UINT8, ge::DT_FLOAT, 5); }

// 正向：Tensor 列表长度上界 256
TEST_F(ForeachExpTiling35, foreach_exp_tensor_list_boundary_256)
{
    gert::StorageShape shape = {{4, 4}, {4, 4}};
    std::vector<gert::StorageShape> xShapes(256U, shape);
    std::vector<gert::StorageShape> yShapes(256U, shape);
    std::vector<gert::StorageShape*> xPtrs;
    std::vector<gert::StorageShape*> yPtrs;
    for (size_t i = 0; i < 256U; i++) {
        xPtrs.push_back(&xShapes[i]);
        yPtrs.push_back(&yShapes[i]);
    }
    auto result = RunTiling(xPtrs, ge::DT_FLOAT16, yPtrs, ge::DT_FLOAT16, 256U, 256U);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 1U);
}

// 正向：空列表与 arch22 行为对齐，直接成功不执行计算（tiling key 取 float 模式，kernel 按 0 张量空跑）
TEST_F(ForeachExpTiling35, foreach_exp_empty_list_noop)
{
    auto result = RunTiling({}, ge::DT_FLOAT, {}, ge::DT_FLOAT, 0U, 0U);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 0U);
}

// 拒绝：输入维度超过 8
TEST_F(ForeachExpTiling35, foreach_exp_reject_input_dim_over_8)
{
    DoRejectCase({1, 1, 1, 1, 1, 1, 1, 1, 1}, ge::DT_FLOAT16, {1, 1, 1, 1, 1, 1, 1, 1, 1}, ge::DT_FLOAT16);
}

// 拒绝：输出维度超过 8
TEST_F(ForeachExpTiling35, foreach_exp_reject_output_dim_over_8)
{
    DoRejectCase({4, 4}, ge::DT_FLOAT16, {1, 1, 1, 1, 1, 1, 1, 1, 1}, ge::DT_FLOAT16);
}

// 拒绝：整型输入配整型输出（必须提升为 float32）
TEST_F(ForeachExpTiling35, foreach_exp_reject_int16_output_not_float)
{
    DoRejectCase({4, 4}, ge::DT_INT16, {4, 4}, ge::DT_INT16);
}

// 拒绝：浮点输入输出 dtype 不一致
TEST_F(ForeachExpTiling35, foreach_exp_reject_float16_output_dtype_mismatch)
{
    DoRejectCase({4, 4}, ge::DT_FLOAT16, {4, 4}, ge::DT_FLOAT);
}

// 拒绝：输出元素数小于输入
TEST_F(ForeachExpTiling35, foreach_exp_reject_output_smaller_than_input)
{
    DoRejectCase({4, 4}, ge::DT_FLOAT, {4, 2}, ge::DT_FLOAT);
}

// 拒绝：输出数量与输入实例数不一致
TEST_F(ForeachExpTiling35, foreach_exp_reject_output_count_mismatch)
{
    gert::StorageShape xS = {{4, 4}, {4, 4}};
    gert::StorageShape yS = {{4, 4}, {4, 4}};
    auto result = RunTiling({&xS, &xS}, ge::DT_FLOAT16, {&yS}, ge::DT_FLOAT16, 2U, 1U);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

// 拒绝：列表内混合 dtype（NodeInputTd 按 IR 输入统一设置，需按实例注入 Tensor 构造）
TEST_F(ForeachExpTiling35, foreach_exp_reject_mixed_dtype_list)
{
    gert::StorageShape xS0 = {{4, 4}, {4, 4}};
    gert::StorageShape xS1 = {{4, 4}, {4, 4}};
    gert::StorageShape yS0 = {{4, 4}, {4, 4}};
    gert::StorageShape yS1 = {{4, 4}, {4, 4}};
    gert::Tensor x0(xS0, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::kFollowing, ge::DT_FLOAT16,
                    nullptr);
    gert::Tensor x1(xS1, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::kFollowing, ge::DT_FLOAT,
                    nullptr);
    auto result = RunTiling({&xS0, &xS1}, ge::DT_FLOAT16, {&yS0, &yS1}, ge::DT_FLOAT16, 2U, 2U, {&x0, &x1});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

// 拒绝：不支持的输入 dtype
TEST_F(ForeachExpTiling35, foreach_exp_reject_unsupported_dtype)
{
    DoRejectCase({4, 4}, ge::DT_INT32, {4, 4}, ge::DT_INT32);
}

// 拒绝：Tensor 列表长度超过 256
TEST_F(ForeachExpTiling35, foreach_exp_reject_tensor_num_over_256)
{
    gert::StorageShape shape = {{4, 4}, {4, 4}};
    std::vector<gert::StorageShape> xShapes(257U, shape);
    std::vector<gert::StorageShape*> xPtrs;
    for (auto& s : xShapes) {
        xPtrs.push_back(&s);
    }
    gert::StorageShape yS = {{4, 4}, {4, 4}};
    auto result = RunTiling(xPtrs, ge::DT_FLOAT16, {&yS}, ge::DT_FLOAT16, 257U, 1U);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}
