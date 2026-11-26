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
 * \file test_inplace_apply_momentum_tiling.cpp
 * \brief InplaceApplyMomentum Tiling UT (arch35)
 */

#include <gtest/gtest.h>

#include <fstream>
#include <iostream>
#include <vector>

#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class TestInplaceApplyMomentumTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "TestInplaceApplyMomentumTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "TestInplaceApplyMomentumTiling TearDown" << std::endl; }
};

static const char* kDefaultPlatformJson = R"({
     "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                       "Intrinsic_fix_pipe_l0c2out": false,
                       "Intrinsic_data_move_l12ub": true,
                       "Intrinsic_data_move_l0c2ub": true,
                       "Intrinsic_data_move_out2l1_nd2nz": false,
                       "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                       "CORE_NUM": 64, "socVersion": "Ascend950"}})";

static void InitPlatFormByJson(fe::PlatFormInfos& platFormInfo, map<string, string>& socInfos,
                               map<string, string>& aicoreSpec, map<string, string>& intrinsics,
                               map<string, string>& socVersion, const char* platformJson)
{
    GetPlatFormInfos(platformJson, socInfos, aicoreSpec, intrinsics, socVersion);

    platFormInfo.Init();
}

static void InitPlatForm(fe::PlatFormInfos& platFormInfo, map<string, string>& socInfos,
                         map<string, string>& aicoreSpec, map<string, string>& intrinsics,
                         map<string, string>& socVersion)
{
    InitPlatFormByJson(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion, kDefaultPlatformJson);
}

struct InplaceApplyMomentumUtCompileInfo {};

static void DoInplaceApplyMomentumTilingCase(std::initializer_list<int64_t>& inputShape, ge::DataType inputDtype,
                                             ge::Format inputFormat, bool use_nesterov)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    std::string opType("InplaceApplyMomentum");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);

    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape tensorShape = {inputShape, inputShape};
    gert::StorageShape oneShape = {{1}, {1}};

    InplaceApplyMomentumUtCompileInfo compileInfo;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&tensorShape, &tensorShape, &oneShape, &tensorShape, &oneShape})
                      .OutputShapes({&tensorShape, &tensorShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, inputDtype, inputFormat, inputFormat)
                      .NodeInputTd(1, inputDtype, inputFormat, inputFormat)
                      .NodeInputTd(2, inputDtype, inputFormat, inputFormat)
                      .NodeInputTd(3, inputDtype, inputFormat, inputFormat)
                      .NodeInputTd(4, inputDtype, inputFormat, inputFormat)
                      .NodeOutputTd(0, inputDtype, inputFormat, inputFormat)
                      .NodeOutputTd(1, inputDtype, inputFormat, inputFormat)
                      .NodeAttrs({{"use_nesterov", Ops::NN::AnyValue::CreateFrom<bool>(use_nesterov)},
                                  {"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

    auto blockDim = tiling_context->GetBlockDim();
    EXPECT_GT(blockDim, 0u);
}

TEST_F(TestInplaceApplyMomentumTiling, tiling_float32_standard)
{
    std::initializer_list<int64_t> inputShape = {16, 26, 16, 19};
    DoInplaceApplyMomentumTilingCase(inputShape, ge::DT_FLOAT, ge::FORMAT_ND, false);
}

TEST_F(TestInplaceApplyMomentumTiling, tiling_float32_nesterov)
{
    std::initializer_list<int64_t> inputShape = {16, 26, 16, 19};
    DoInplaceApplyMomentumTilingCase(inputShape, ge::DT_FLOAT, ge::FORMAT_ND, true);
}

TEST_F(TestInplaceApplyMomentumTiling, tiling_float16_standard)
{
    std::initializer_list<int64_t> inputShape = {3761, 4, 44, 4};
    DoInplaceApplyMomentumTilingCase(inputShape, ge::DT_FLOAT16, ge::FORMAT_ND, false);
}

TEST_F(TestInplaceApplyMomentumTiling, tiling_float16_nesterov)
{
    std::initializer_list<int64_t> inputShape = {3761, 4, 44, 4};
    DoInplaceApplyMomentumTilingCase(inputShape, ge::DT_FLOAT16, ge::FORMAT_ND, true);
}

TEST_F(TestInplaceApplyMomentumTiling, tiling_bfloat16_standard)
{
    std::initializer_list<int64_t> inputShape = {7, 2, 7, 8, 10};
    DoInplaceApplyMomentumTilingCase(inputShape, ge::DT_BF16, ge::FORMAT_ND, false);
}

TEST_F(TestInplaceApplyMomentumTiling, tiling_bfloat16_nesterov)
{
    std::initializer_list<int64_t> inputShape = {7, 2, 7, 8, 10};
    DoInplaceApplyMomentumTilingCase(inputShape, ge::DT_BF16, ge::FORMAT_ND, true);
}

TEST_F(TestInplaceApplyMomentumTiling, tiling_1d_scalar_like)
{
    std::initializer_list<int64_t> inputShape = {1};
    DoInplaceApplyMomentumTilingCase(inputShape, ge::DT_FLOAT, ge::FORMAT_ND, false);
}

TEST_F(TestInplaceApplyMomentumTiling, tiling_large_shape)
{
    std::initializer_list<int64_t> inputShape = {1024, 1024};
    DoInplaceApplyMomentumTilingCase(inputShape, ge::DT_FLOAT16, ge::FORMAT_ND, true);
}

// 定制化负向/边界 tiling 用例：独立输入 shape、独立 dtype、期望失败、独立平台信息、输出实例数
static void DoInplaceApplyMomentumTilingCaseCustom(gert::StorageShape* varShape, gert::StorageShape* accumShape,
                                                   gert::StorageShape* lrShape, gert::StorageShape* gradShape,
                                                   gert::StorageShape* momentumShape,
                                                   const std::vector<ge::DataType>& inputDtypes,
                                                   const std::vector<uint32_t>& outputInstanceNum,
                                                   const char* platformJson, ge::graphStatus expectedStatus)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatFormByJson(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion, platformJson);

    std::string opType("InplaceApplyMomentum");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    InplaceApplyMomentumUtCompileInfo compileInfo;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1}, outputInstanceNum)
                      .InputShapes({varShape, accumShape, lrShape, gradShape, momentumShape})
                      .OutputShapes({varShape, accumShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputDtypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, inputDtypes[2], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, inputDtypes[3], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, inputDtypes[4], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, inputDtypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_nesterov", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    EXPECT_EQ(tiling_func(tiling_context), expectedStatus);
}

// 必选输出存在性负向专用：2 个输出实例数全 0（不传任何输出 tensor/描述），
// GetOutputShape(0) 直接越界返回空指针
static void DoInplaceApplyMomentumTilingCaseCustomNoOutput(gert::StorageShape* varShape, gert::StorageShape* accumShape,
                                                           gert::StorageShape* lrShape, gert::StorageShape* gradShape,
                                                           gert::StorageShape* momentumShape,
                                                           const std::vector<ge::DataType>& inputDtypes,
                                                           const std::vector<uint32_t>& outputInstanceNum,
                                                           const char* platformJson, ge::graphStatus expectedStatus)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatFormByJson(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion, platformJson);

    std::string opType("InplaceApplyMomentum");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    InplaceApplyMomentumUtCompileInfo compileInfo;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1}, outputInstanceNum)
                      .InputShapes({varShape, accumShape, lrShape, gradShape, momentumShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputDtypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, inputDtypes[2], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, inputDtypes[3], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, inputDtypes[4], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_nesterov", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    ASSERT_EQ(tiling_context->GetOutputShape(0), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    EXPECT_EQ(tiling_func(tiling_context), expectedStatus);
}

// 必选输出存在性负向专用（accum 缺失形态）：仅输出 0 传 tensor/描述（输出实例 {1,0}），
// GetOutputShape(1) 越界返回空指针
static void DoInplaceApplyMomentumTilingCaseCustomOneOutput(gert::StorageShape* varShape,
                                                            gert::StorageShape* accumShape, gert::StorageShape* lrShape,
                                                            gert::StorageShape* gradShape,
                                                            gert::StorageShape* momentumShape,
                                                            const std::vector<ge::DataType>& inputDtypes,
                                                            const char* platformJson, ge::graphStatus expectedStatus)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatFormByJson(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion, platformJson);

    std::string opType("InplaceApplyMomentum");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    InplaceApplyMomentumUtCompileInfo compileInfo;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1}, {1, 0})
                      .InputShapes({varShape, accumShape, lrShape, gradShape, momentumShape})
                      .OutputShapes({varShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputDtypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, inputDtypes[2], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, inputDtypes[3], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, inputDtypes[4], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_nesterov", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    ASSERT_EQ(tiling_context->GetOutputShape(1), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    EXPECT_EQ(tiling_func(tiling_context), expectedStatus);
}

// lr 的 rank9 单元素形态满足标量语义，应放行
TEST_F(TestInplaceApplyMomentumTiling, tiling_lr_rank9_pass)
{
    gert::StorageShape varShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape rank9Shape = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    DoInplaceApplyMomentumTilingCaseCustom(&varShape, &varShape, &rank9Shape, &varShape, &oneShape, dtypes, {1, 1},
                                           kDefaultPlatformJson, ge::GRAPH_SUCCESS);
}

// momentum 的 rank9 单元素形态满足标量语义，应放行
TEST_F(TestInplaceApplyMomentumTiling, tiling_momentum_rank9_pass)
{
    gert::StorageShape varShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape rank9Shape = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    DoInplaceApplyMomentumTilingCaseCustom(&varShape, &varShape, &oneShape, &varShape, &rank9Shape, dtypes, {1, 1},
                                           kDefaultPlatformJson, ge::GRAPH_SUCCESS);
}

// lr 维度数恰为 8 且元素数为 1，标量维度上限边界正向，应放行
TEST_F(TestInplaceApplyMomentumTiling, tiling_lr_rank8_boundary_pass)
{
    gert::StorageShape varShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape rank8Shape = {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    DoInplaceApplyMomentumTilingCaseCustom(&varShape, &varShape, &rank8Shape, &varShape, &oneShape, dtypes, {1, 1},
                                           kDefaultPlatformJson, ge::GRAPH_SUCCESS);
}

// var 维度数 9 超过 MAX_RANK(8)，主输入维度上限负向，应拒绝
TEST_F(TestInplaceApplyMomentumTiling, tiling_var_rank9_rejected)
{
    gert::StorageShape rank9Shape = {{2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    DoInplaceApplyMomentumTilingCaseCustom(&rank9Shape, &rank9Shape, &oneShape, &rank9Shape, &oneShape, dtypes, {1, 1},
                                           kDefaultPlatformJson, ge::GRAPH_FAILED);
}

// var 输出实例数为 0，GetOutputShape(0) 返回空指针，必选输出存在性负向，应拒绝
TEST_F(TestInplaceApplyMomentumTiling, tiling_missing_output_var_rejected)
{
    gert::StorageShape varShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    DoInplaceApplyMomentumTilingCaseCustomNoOutput(&varShape, &varShape, &oneShape, &varShape, &oneShape, dtypes,
                                                   {0, 0}, kDefaultPlatformJson, ge::GRAPH_FAILED);
}

// accum 输出实例数为 0，GetOutputShape(1) 返回空指针，必选输出存在性负向，应拒绝
TEST_F(TestInplaceApplyMomentumTiling, tiling_missing_output_accum_rejected)
{
    gert::StorageShape varShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    DoInplaceApplyMomentumTilingCaseCustomOneOutput(&varShape, &varShape, &oneShape, &varShape, &oneShape, dtypes,
                                                    kDefaultPlatformJson, ge::GRAPH_FAILED);
}

// var/accum/grad 严格同形负向：元素总数相同但维度不同，应拒绝
TEST_F(TestInplaceApplyMomentumTiling, tiling_shape_mismatch_rejected)
{
    gert::StorageShape varShape = {{2, 3}, {2, 3}};
    gert::StorageShape accumShape = {{6, 1}, {6, 1}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    DoInplaceApplyMomentumTilingCaseCustom(&varShape, &accumShape, &oneShape, &varShape, &oneShape, dtypes, {1, 1},
                                           kDefaultPlatformJson, ge::GRAPH_FAILED);
}

// lr 非标量（元素数 2），应拒绝
TEST_F(TestInplaceApplyMomentumTiling, tiling_lr_not_scalar_rejected)
{
    gert::StorageShape varShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape lrShape = {{2}, {2}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    DoInplaceApplyMomentumTilingCaseCustom(&varShape, &varShape, &lrShape, &varShape, &oneShape, dtypes, {1, 1},
                                           kDefaultPlatformJson, ge::GRAPH_FAILED);
}

// 跨输入 dtype 不一致（var fp32、accum fp16），应拒绝
TEST_F(TestInplaceApplyMomentumTiling, tiling_dtype_mismatch_rejected)
{
    gert::StorageShape varShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    DoInplaceApplyMomentumTilingCaseCustom(&varShape, &varShape, &oneShape, &varShape, &oneShape, dtypes, {1, 1},
                                           kDefaultPlatformJson, ge::GRAPH_FAILED);
}

// var dtype 不在支持域（DT_INT32），应拒绝
TEST_F(TestInplaceApplyMomentumTiling, tiling_unsupported_dtype_rejected)
{
    gert::StorageShape varShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes = {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32};
    DoInplaceApplyMomentumTilingCaseCustom(&varShape, &varShape, &oneShape, &varShape, &oneShape, dtypes, {1, 1},
                                           kDefaultPlatformJson, ge::GRAPH_FAILED);
}

// 0 维 var 正向：EnsureNotScalar 将 0 维视作 {1}，totalElements 为 1 正常切分
TEST_F(TestInplaceApplyMomentumTiling, tiling_zero_dim_var_pass)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    std::string opType("InplaceApplyMomentum");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape zeroDimShape = {{}, {}};
    gert::StorageShape oneShape = {{1}, {1}};
    InplaceApplyMomentumUtCompileInfo compileInfo;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&zeroDimShape, &zeroDimShape, &oneShape, &zeroDimShape, &oneShape})
                      .OutputShapes({&zeroDimShape, &zeroDimShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_nesterov", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling_context->GetBlockDim(), 1u);
}

// 空 tensor 正向：totalElements 为 0 走早退路径，blockDim 固定 1
TEST_F(TestInplaceApplyMomentumTiling, tiling_empty_tensor_pass)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    std::string opType("InplaceApplyMomentum");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape emptyShape = {{0}, {0}};
    gert::StorageShape oneShape = {{1}, {1}};
    InplaceApplyMomentumUtCompileInfo compileInfo;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&emptyShape, &emptyShape, &oneShape, &emptyShape, &oneShape})
                      .OutputShapes({&emptyShape, &emptyShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_nesterov", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling_context->GetBlockDim(), 1u);
}

// 大 shape 钳制路径：totalElements 达 UINT32_MAX 上界，blockNum 超 65535 时反推 blockFormer 钳制
TEST_F(TestInplaceApplyMomentumTiling, tiling_blocknum_clamp_pass)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    std::string opType("InplaceApplyMomentum");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape hugeShape = {{4294967295}, {4294967295}};
    gert::StorageShape oneShape = {{1}, {1}};
    InplaceApplyMomentumUtCompileInfo compileInfo;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&hugeShape, &hugeShape, &oneShape, &hugeShape, &oneShape})
                      .OutputShapes({&hugeShape, &hugeShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_nesterov", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // blockNum 按 16 位调度上限钳制，blockDim(=blockNum) 不得超过 65535
    EXPECT_LE(tiling_context->GetBlockDim(), 65535u);
    EXPECT_GT(tiling_context->GetBlockDim(), 0u);
}

TEST_F(TestInplaceApplyMomentumTiling, tiling_negative_overflow_sentinel_rejected)
{
    gert::StorageShape overflowShape = {{INT64_MAX, 2}, {INT64_MAX, 2}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes(5, ge::DT_FLOAT);
    DoInplaceApplyMomentumTilingCaseCustom(&overflowShape, &overflowShape, &oneShape, &overflowShape, &oneShape, dtypes,
                                           {1, 1}, kDefaultPlatformJson, ge::GRAPH_FAILED);
}

TEST_F(TestInplaceApplyMomentumTiling, tiling_above_uint32_max_rejected)
{
    gert::StorageShape overflowShape = {{4294967295LL, 2}, {4294967295LL, 2}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes(5, ge::DT_FLOAT);
    DoInplaceApplyMomentumTilingCaseCustom(&overflowShape, &overflowShape, &oneShape, &overflowShape, &oneShape, dtypes,
                                           {1, 1}, kDefaultPlatformJson, ge::GRAPH_FAILED);
}

TEST_F(TestInplaceApplyMomentumTiling, tiling_overflow_prefix_followed_by_zero_pass)
{
    gert::StorageShape emptyShape = {{INT64_MAX, 2, 0}, {INT64_MAX, 2, 0}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes(5, ge::DT_FLOAT);
    DoInplaceApplyMomentumTilingCaseCustom(&emptyShape, &emptyShape, &oneShape, &emptyShape, &oneShape, dtypes, {1, 1},
                                           kDefaultPlatformJson, ge::GRAPH_SUCCESS);
}

TEST_F(TestInplaceApplyMomentumTiling, tiling_negative_dim_sentinel_rejected)
{
    gert::StorageShape negativeShape = {{-1, 2}, {-1, 2}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes(5, ge::DT_FLOAT);
    DoInplaceApplyMomentumTilingCaseCustom(&negativeShape, &negativeShape, &oneShape, &negativeShape, &oneShape, dtypes,
                                           {1, 1}, kDefaultPlatformJson, ge::GRAPH_FAILED);
}

// 平台信息回退路径：平台 JSON 无 CORE_NUM 且 UB_SIZE 为 0，coreNum 回退 1、ubSize 回退 192KB
TEST_F(TestInplaceApplyMomentumTiling, tiling_platform_fallback_pass)
{
    gert::StorageShape varShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    const char* platformJson = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 0, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "socVersion": "Ascend950"}})";
    DoInplaceApplyMomentumTilingCaseCustom(&varShape, &varShape, &oneShape, &varShape, &oneShape, dtypes, {1, 1},
                                           platformJson, ge::GRAPH_SUCCESS);
}

// 极小 UB 路径：UB_SIZE 仅 1024，maxElemNum 小于对齐因子触发 tileLength 回退 alignFactor
TEST_F(TestInplaceApplyMomentumTiling, tiling_tiny_ub_fallback_pass)
{
    gert::StorageShape varShape = {{16, 26, 16, 19}, {16, 26, 16, 19}};
    gert::StorageShape oneShape = {{1}, {1}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    const char* platformJson = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 1024, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    DoInplaceApplyMomentumTilingCaseCustom(&varShape, &varShape, &oneShape, &varShape, &oneShape, dtypes, {1, 1},
                                           platformJson, ge::GRAPH_SUCCESS);
}

// TilingParse 回调：注册回调对合法编译上下文应返回成功
TEST_F(TestInplaceApplyMomentumTiling, tiling_parse_pass)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string compile_info_string = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                           "Intrinsic_fix_pipe_l0c2out": false,
                           "Intrinsic_data_move_l12ub": true,
                           "Intrinsic_data_move_l0c2ub": true,
                           "Intrinsic_data_move_out2l1_nd2nz": false,
                           "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                           "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    GetPlatFormInfos(compile_info_string.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    InplaceApplyMomentumUtCompileInfo compileInfo;

    std::string opType("InplaceApplyMomentum");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    ASSERT_NE(tiling_parse_func, nullptr);

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compileInfo})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}
