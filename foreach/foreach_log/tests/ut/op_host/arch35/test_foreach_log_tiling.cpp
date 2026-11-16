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
#include "../../../../op_kernel/arch35/foreach_log_tiling_key.h"

using namespace ut_util;

class ForeachLogTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ForeachLogTilingTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ForeachLogTilingTest TearDown" << std::endl; }
};

static void DoCase(std::initializer_list<int64_t> xShape, ge::DataType dt, uint64_t expectKey)
{
    fe::PlatFormInfos pf;
    std::map<std::string, std::string> soc, ai, intr;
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
    auto param = gert::TilingData::CreateCap(4096);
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
}

TEST_F(ForeachLogTilingTest, foreach_log_float32)
{
    DoCase({4, 4}, ge::DT_FLOAT, GET_TPL_TILING_KEY(FOREACH_LOG_TPL_SCH_MODE_FLOAT));
}

TEST_F(ForeachLogTilingTest, foreach_log_float16)
{
    DoCase({4, 4}, ge::DT_FLOAT16, GET_TPL_TILING_KEY(FOREACH_LOG_TPL_SCH_MODE_FLOAT16));
}

TEST_F(ForeachLogTilingTest, foreach_log_bfloat16)
{
    DoCase({4, 4}, ge::DT_BF16, GET_TPL_TILING_KEY(FOREACH_LOG_TPL_SCH_MODE_BF16));
}

// ---------------------------------------------------------------------------
// Error-code remediation negative tests: formal first-error reporting for the
// user-parameter root causes in ForeachLogTilingFunc/FillTensorListInfo.
// ---------------------------------------------------------------------------
#include <map>
#include <string>
#include "base/err_mgr.h"
#include "graph/utils/type_utils.h"

namespace {

ge::graphStatus RunLogTiling(const std::vector<gert::StorageShape>& xShapes, const std::vector<ge::DataType>& xDtypes,
                             ge::DataType yDtype)
{
    fe::PlatFormInfos pf;
    std::map<std::string, std::string> soc;
    std::map<std::string, std::string> ai;
    std::map<std::string, std::string> intr;
    GetPlatFormInfos(R"({"hardware_info":{"UB_SIZE":253952,"CORE_NUM":64}})", soc, ai, intr);
    if (!pf.Init()) {
        return ge::GRAPH_FAILED;
    }
    struct ForeachLogCompileInfo {
    } ci;
    auto opType = std::string("ForeachLog");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto param = gert::TilingData::CreateCap(4096);
    auto wsh = gert::ContinuousVector::Create<size_t>(4096);
    std::vector<gert::StorageShape> yShapes(xShapes.size());
    std::vector<gert::StorageShape*> outPtr;
    for (size_t i = 0; i < xShapes.size(); i++) {
        yShapes[i] = xShapes[i];
        outPtr.push_back(&yShapes[i]);
    }
    // per-instance dtype inside one dynamic input requires TensorV2-level inputs
    gert::StorageFormat storageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    std::vector<gert::TensorV2> inputTensorsStorage;
    for (size_t i = 0; i < xShapes.size(); i++) {
        inputTensorsStorage.emplace_back(xShapes[i], storageFormat, gert::TensorPlacement::kOnHost, xDtypes[i],
                                         nullptr);
    }
    std::vector<gert::TensorV2*> inputTensors;
    for (auto& t : inputTensorsStorage) {
        inputTensors.push_back(&t);
    }
    gert::TilingContextFaker builder;
    builder.SetOpType("ForeachLog")
        .NodeIoNum(1, static_cast<uint32_t>(xShapes.size()))
        .IrInstanceNum({static_cast<uint32_t>(xShapes.size())}, {static_cast<uint32_t>(xShapes.size())})
        .InputTensors(inputTensors)
        .OutputShapes(outPtr)
        .CompileInfo(&ci)
        .PlatformInfo(reinterpret_cast<char*>(&pf));
    for (size_t i = 0; i < xShapes.size(); i++) {
        builder.NodeOutputTd(static_cast<int32_t>(i), yDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto th = std::move(builder)
                  .TilingData(param.get())
                  .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsh.get()))
                  .Build();
    auto* ctx = th.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", ai);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intr);
    return opImpl->tiling(ctx);
}

void ExpectSingleRawError(const char* expectedCode, const std::map<std::string, std::string>& expectedMap)
{
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(std::string(errors.front().error_id.get()), expectedCode);
    std::map<std::string, std::string> actual;
    for (size_t j = 0; j < errors.front().args_key.size(); ++j) {
        EXPECT_TRUE(actual.emplace(errors.front().args_key[j].get(), errors.front().args_value[j].get()).second);
    }
    EXPECT_EQ(actual, expectedMap);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

} // namespace

TEST_F(ForeachLogTilingTest, mixed_dtype_list_reports_single_formal_error)
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    gert::StorageShape x0 = {{4, 4}, {4, 4}};
    gert::StorageShape x1 = {{2, 2}, {2, 2}};
    EXPECT_EQ(RunLogTiling({x0, x1}, {ge::DT_FLOAT, ge::DT_FLOAT16}, ge::DT_FLOAT), ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0020",
                         {{"param_name", "x"},
                          {"op_name", "ForeachLog"},
                          {"incorrect_dtype", ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT16)},
                          {"reason", "The dtypes of all tensors in the tensor list must be the same. Currently, the "
                                     "dtype of the 1th tensor is inconsistent with that (" +
                                         ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT) + ") of other tensors"}});
}

TEST_F(ForeachLogTilingTest, rank_over_limit_reports_single_formal_error)
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    gert::StorageShape x = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    EXPECT_EQ(RunLogTiling({x}, {ge::DT_FLOAT}, ge::DT_FLOAT), ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0012",
                         {{"param_name", "x"},
                          {"op_name", "ForeachLog"},
                          {"incorrect_dim", "9"},
                          {"reason", "The shape dim of the 0th tensor in the tensor list should be less than or "
                                     "equal to 8"}});
}

TEST_F(ForeachLogTilingTest, negative_shape_size_reports_single_formal_error)
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    gert::StorageShape x = {{-1}, {-1}};
    EXPECT_EQ(RunLogTiling({x}, {ge::DT_FLOAT}, ge::DT_FLOAT), ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0015",
                         {{"param_name", "x"},
                          {"op_name", "ForeachLog"},
                          {"incorrect_size", "-1"},
                          {"reason", "The shape size of the 0th tensor in the tensor list must be 0 or a positive "
                                     "number"}});
}

TEST_F(ForeachLogTilingTest, unsupported_dtype_reports_single_formal_error)
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    gert::StorageShape x = {{4, 4}, {4, 4}};
    EXPECT_EQ(RunLogTiling({x}, {ge::DT_INT32}, ge::DT_INT32), ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0019", {{"param_name", "x"},
                                    {"op_name", "ForeachLog"},
                                    {"incorrect_dtype", ge::TypeUtils::DataTypeToSerialString(ge::DT_INT32)},
                                    {"correct_dtype", "float, float16 or bfloat16"}});
}
