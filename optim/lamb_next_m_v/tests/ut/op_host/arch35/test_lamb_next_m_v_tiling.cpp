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
#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "base/err_mgr.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "optim/lamb_next_m_v/op_host/arch35/lamb_next_m_v_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
// ErrorManager 上下文隔离方式与 rnn/gru_grad/tests/ut/op_host/test_gru_grad_tiling.cpp 一致：
// 用独立 work_stream_id 记录，避免共享 Host UT 进程内的用例串扰。
class ScopedErrorContext {
public:
    ScopedErrorContext() : savedContext_(error_message::GetErrMgrContext())
    {
        auto context = savedContext_;
        context.work_stream_id = reinterpret_cast<std::uintptr_t>(this);
        error_message::SetErrMgrContext(context);
        (void)error_message::GetErrMgrRawErrorMessages();
    }

    ~ScopedErrorContext()
    {
        (void)error_message::GetErrMgrRawErrorMessages();
        error_message::SetErrMgrContext(savedContext_);
    }

    ScopedErrorContext(const ScopedErrorContext&) = delete;
    ScopedErrorContext& operator=(const ScopedErrorContext&) = delete;

private:
    error_message::ErrorManagerContext savedContext_;
};

struct CapturedError {
    size_t count = 0;
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

// 共用广播工具 (infershape_broadcast_util) 内部会用 OP_LOGE 逐层上报框架内部码 EZ9999，
// 这些不是本算子的上报入口；统计「首错唯一」时排除内部码，只保留预定义错误码。
bool IsFrameworkInternalError(const std::string& code) { return code == (std::string("EZ") + "9999"); }

CapturedError CaptureError()
{
    CapturedError captured;
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    for (const auto& error : errors) {
        const std::string code = error.error_id == nullptr ? "" : error.error_id.get();
        if (IsFrameworkInternalError(code)) {
            continue;
        }
        ++captured.count;
        captured.code = code;
        captured.keys.clear();
        captured.values.clear();
        for (const auto& key : error.args_key) {
            captured.keys.emplace_back(key == nullptr ? "" : key.get());
        }
        for (const auto& value : error.args_value) {
            captured.values.emplace_back(value == nullptr ? "" : value.get());
        }
    }
    return captured;
}

// 按 Arglist 的 key 取实际错误值；缺失时返回可读标记，便于断言失败时定位。
std::string ErrorValue(const CapturedError& error, const std::string& key)
{
    for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
        if (error.keys[i] == key) {
            return error.values[i];
        }
    }
    return "<missing:" + key + ">";
}
} // namespace

class LambNextMVTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    shape.MutableOriginShape().SetDimNum(dims.size());
    shape.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.MutableOriginShape().SetDim(i, dims[i]);
        shape.MutableStorageShape().SetDim(i, dims[i]);
    }
    return shape;
}

// Drive CheckLambNextMVBrcBounds through the real tiling entry. Keeping the context
// construction here avoids duplicating the 13-input/4-output boilerplate per case.
static void RunLambNextMVBrcTilingCase(const std::vector<std::vector<int64_t>>& inputDims,
                                       const std::vector<int64_t>& outputDims, ge::DataType dtype,
                                       ge::graphStatus expectedStatus, uint64_t* totalNumOut = nullptr,
                                       uint32_t* collapsedRankOut = nullptr,
                                       const ::LambBrcTilingData<13, 4>** planOut = nullptr)
{
    constexpr size_t inputNum = 13;
    constexpr size_t outputNum = 4;
    ASSERT_EQ(inputDims.size(), inputNum);

    std::vector<gert::StorageShape> inputShapes;
    inputShapes.reserve(inputNum);
    for (const auto& dims : inputDims) {
        inputShapes.push_back(MakeStorageShape(dims));
    }
    std::vector<gert::StorageShape> outputShapes;
    outputShapes.reserve(outputNum);
    for (size_t i = 0; i < outputNum; ++i) {
        outputShapes.push_back(MakeStorageShape(outputDims));
    }
    std::vector<gert::StorageShape*> inputPtrs;
    inputPtrs.reserve(inputNum);
    for (auto& shape : inputShapes) {
        inputPtrs.push_back(&shape);
    }
    std::vector<gert::StorageShape*> outputPtrs;
    outputPtrs.reserve(outputNum);
    for (auto& shape : outputShapes) {
        outputPtrs.push_back(&shape);
    }

    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextMVCompileInfo compile_info;
    string op_type("LambNextMV");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto tiling_func = opImpl->tiling;
    auto tiling_parse_func = opImpl->tiling_parse;
    ASSERT_NE(tiling_func, nullptr);
    ASSERT_NE(tiling_parse_func, nullptr);

    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_NE(kernel_holder.GetContext<gert::TilingParseContext>(), nullptr);
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    ASSERT_NE(ws_size, nullptr);

    std::vector<uint32_t> instanceNum(inputNum, 1);
    gert::TilingContextFaker faker;
    faker.SetOpType(op_type)
        .NodeIoNum(inputNum, outputNum)
        .IrInstanceNum(instanceNum)
        .InputShapes(inputPtrs)
        .OutputShapes(outputPtrs)
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info));
    for (size_t i = 0; i < inputNum; ++i) {
        faker.NodeInputTd(static_cast<int32_t>(i), dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t i = 0; i < outputNum; ++i) {
        faker.NodeOutputTd(static_cast<int32_t>(i), dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.TilingData(param.get()).Workspace(ws_size).Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ge::graphStatus status = tiling_func(tiling_context);
    EXPECT_EQ(status, expectedStatus);
    if (status == ge::GRAPH_SUCCESS) {
        auto* rawTilingData = reinterpret_cast<gert::TilingData*>(param.get());
        const auto* plan = reinterpret_cast<const ::LambBrcTilingData<13, 4>*>(rawTilingData->GetData());
        if (totalNumOut != nullptr) {
            *totalNumOut = plan->totalNum;
        }
        if (collapsedRankOut != nullptr) {
            *collapsedRankOut = plan->collapsedRank;
        }
        if (planOut != nullptr) {
            *planOut = plan;
        }
    }
}

TEST_F(LambNextMVTilingTest, lamb_next_mv_tiling_test_fp32)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{1}, {1}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape in12_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out3_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextMVCompileInfo compile_info;
    string op_type("LambNextMV");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(13, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape, &in12_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape, &out3_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(12, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}
TEST_F(LambNextMVTilingTest, lamb_next_mv_tiling_test_fp16)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{1}, {1}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape in12_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out3_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextMVCompileInfo compile_info;
    string op_type("LambNextMV");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(13, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape, &in12_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape, &out3_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(12, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}
TEST_F(LambNextMVTilingTest, lamb_next_mv_tiling_test_dtype_mismatch)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{1}, {1}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape in12_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out3_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextMVCompileInfo compile_info;
    string op_type("LambNextMV");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(13, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape, &in12_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape, &out3_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(12, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}
TEST_F(LambNextMVTilingTest, lamb_next_mv_tiling_test_invalid_dtype)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{1}, {1}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape in12_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out3_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextMVCompileInfo compile_info;
    string op_type("LambNextMV");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(13, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape, &in12_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape, &out3_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(12, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// CheckLambNextMVBrcBounds coverage: normal collapse path must produce the expected plan.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_success_collapsed_shape)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    for (size_t idx : {0, 1, 3, 4, 6}) {
        inputDims[idx] = {16, 8, 375};
    }
    uint64_t totalNum = 0;
    uint32_t collapsedRank = 0;
    RunLambNextMVBrcTilingCase(inputDims, {16, 8, 375}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, &totalNum, &collapsedRank);
    EXPECT_EQ(totalNum, 16ULL * 8ULL * 375ULL);
    EXPECT_EQ(collapsedRank, 1U);
}

// CheckLambNextMVBrcBounds coverage: output rank above LAMB_BRC_MAX_DIM must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_rank_over_limit)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, std::vector<int64_t>(9, 2), ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0012");
    EXPECT_EQ(ErrorValue(error, "param_name"), "y1");
    EXPECT_EQ(ErrorValue(error, "incorrect_dim"), "9D");
}

// CheckLambNextMVBrcBounds coverage: a single dim above UINT32_MAX must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_dim_over_uint32)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {4294967296LL}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0009");
    EXPECT_EQ(ErrorValue(error, "param_name"), "y1");
}

// CheckLambNextMVBrcBounds coverage: collapse multiplication above INT64_MAX must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_collapse_overflow)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {4294967295LL, 4294967295LL}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0009");
    EXPECT_EQ(ErrorValue(error, "param_name"), "y1");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "collapsed dim product");
}

// CheckLambNextMVBrcBounds coverage: total element count above UINT64_MAX must be rejected
// without collapsing the axes (input 0 broadcasts on the middle axis to keep them separate).
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_total_overflow)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {4294967295LL, 1, 2};
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {4294967295LL, 4294967295LL, 2}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0009");
    EXPECT_EQ(ErrorValue(error, "param_name"), "y1");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "total element count");
}

// CheckLambNextMVBrcBounds coverage: input rank above the output rank must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_input_rank_over_output)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {2, 3};
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {3}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0012");
    EXPECT_EQ(ErrorValue(error, "param_name"), "input0");
    EXPECT_EQ(ErrorValue(error, "incorrect_dim"), "2D");
}

// CheckLambNextMVBrcBounds coverage: collapsed output dim above UINT32_MAX must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_collapsed_output_over_uint32)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {65536, 65536}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0009");
    EXPECT_EQ(ErrorValue(error, "param_name"), "y1");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "4294967296");
}

// CheckLambNextMVBrcBounds coverage: collapsed input dim above INT64_MAX must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_collapsed_input_int64_overflow)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {2, 4611686018427387904LL};
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {2, 2}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0009");
    EXPECT_EQ(ErrorValue(error, "param_name"), "input0");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "collapsed dim product");
}

// CheckLambNextMVBrcBounds coverage: collapsed input dim above UINT32_MAX must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_collapsed_input_over_uint32)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {2, 2147483648LL};
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {2, 2}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0009");
    EXPECT_EQ(ErrorValue(error, "param_name"), "input0");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "4294967296");
}

// LambBrcCoreSplit coverage (BLOCK mode): broadcast input over an output whose innermost
// collapsed axis carries a large prime factor must not degenerate rowsPerTile to 1; the
// row-batch step stays aligned to rowsPerGroup so every batch head lands on a 32B boundary.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_block_rows_per_tile_not_degenerate)
{
    const std::vector<int64_t> same{2, 2, 2, 2, 2, 157107};
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = same;
    inputDims[1] = same;
    inputDims[3] = same;
    inputDims[6] = same;
    inputDims[4] = {2, 2, 1, 2, 1, 1};
    const ::LambBrcTilingData<13, 4>* plan = nullptr;
    RunLambNextMVBrcTilingCase(inputDims, same, ge::DT_FLOAT, ge::GRAPH_SUCCESS, nullptr, nullptr, &plan);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->totalNum, 5027424ULL);
    EXPECT_EQ(plan->collapsedRank, 4U);
    EXPECT_EQ(plan->tilingKey, LAMB_BRC_KEY_BLOCK);
    EXPECT_EQ(plan->tileLen, 2752U);
    EXPECT_EQ(plan->splitAxis, 3U);
    EXPECT_EQ(plan->blockLen, 6U);
    EXPECT_EQ(plan->innerChunk, 6U);
    EXPECT_EQ(plan->innerChunkCnt, 52369U);
    EXPECT_EQ(plan->totalRows, 837904ULL);
    EXPECT_EQ(plan->inKind[0], LAMB_BRC_KIND_SAME);
    EXPECT_EQ(plan->inKind[2], LAMB_BRC_KIND_SCALAR);
    EXPECT_EQ(plan->inKind[4], LAMB_BRC_KIND_BRC);
    EXPECT_GT(plan->rowsPerTile, 1U);
    EXPECT_EQ(plan->rowsPerTile % 4U, 0U); // rowsPerGroup alignment (32B / gcd(6,8)=2 -> 4)
    EXPECT_EQ(plan->rowsPerTile, 456U);
    EXPECT_EQ(plan->rowsPerCore, 13096ULL);
    EXPECT_EQ(plan->usedCoreNum, 64U);
}

// LambBrcSrcAnalyze coverage: broadcast input whose row dims are all broadcast (effStride
// all zero below splitAxis) is a globally constant source, brcSegRows = 0.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_src_analyze_global_constant)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {8, 96};
    inputDims[1] = {8, 96};
    inputDims[3] = {8, 96};
    inputDims[6] = {8, 96};
    inputDims[4] = {1, 96};
    const ::LambBrcTilingData<13, 4>* plan = nullptr;
    RunLambNextMVBrcTilingCase(inputDims, {8, 96}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, nullptr, nullptr, &plan);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->tilingKey, LAMB_BRC_KEY_BLOCK);
    EXPECT_EQ(plan->blockLen, 96U);
    EXPECT_EQ(plan->rowsPerTile, 28U);
    EXPECT_EQ(plan->totalRows, 8ULL);
    EXPECT_EQ(plan->srcBlockLen[4], 96ULL);
    EXPECT_EQ(plan->brcSegRows[4], 0ULL);
    EXPECT_EQ(plan->brcLinRows[4], 0ULL);
    EXPECT_EQ(plan->brcPeriodic[4], 0U);
}

// LambBrcSrcAnalyze coverage: innermost row axis carries the source stride (j0 = 0, axes
// below all broadcast) => periodic residency, brcSegRows = 1 / brcLinRows = co[0] / periodic = 1.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_src_analyze_periodic)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {1024, 64};
    inputDims[1] = {1024, 64};
    inputDims[3] = {1024, 64};
    inputDims[6] = {1024, 64};
    inputDims[4] = {1024, 1};
    const ::LambBrcTilingData<13, 4>* plan = nullptr;
    RunLambNextMVBrcTilingCase(inputDims, {1024, 64}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, nullptr, nullptr, &plan);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->tilingKey, LAMB_BRC_KEY_BLOCK);
    EXPECT_EQ(plan->blockLen, 64U);
    EXPECT_EQ(plan->rowsPerTile, 43U);
    EXPECT_EQ(plan->totalRows, 1024ULL);
    EXPECT_EQ(plan->srcBlockLen[4], 1ULL);
    EXPECT_EQ(plan->brcSegRows[4], 1ULL);
    EXPECT_EQ(plan->brcLinRows[4], 1024ULL);
    EXPECT_EQ(plan->brcPeriodic[4], 1U);
}

// FLAT boundary: all-scalar params keep the flat plan and never touch the brc source
// structure fields (they stay zero-initialized).
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_flat_all_scalar_params)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    const ::LambBrcTilingData<13, 4>* plan = nullptr;
    RunLambNextMVBrcTilingCase(inputDims, {9, 5}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, nullptr, nullptr, &plan);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->tilingKey, LAMB_BRC_KEY_FLAT);
    EXPECT_EQ(plan->totalNum, 45ULL);
    EXPECT_EQ(plan->perCoreElems, 48ULL);
    EXPECT_EQ(plan->usedCoreNum, 1U);
    EXPECT_EQ(plan->brcSegRows[0], 0ULL);
    EXPECT_EQ(plan->brcLinRows[0], 0ULL);
    EXPECT_EQ(plan->brcPeriodic[0], 0U);
}

// BLOCK boundary: non-32B-aligned blockLen with capacity below rowsPerGroup legitimately
// degenerates rowsPerTile to 1 and keeps the per-row fallback contract (brcSegRows FALLBACK).
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_block_small_cap_degenerates_per_row)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {4, 417};
    inputDims[1] = {4, 417};
    inputDims[3] = {4, 417};
    inputDims[6] = {4, 417};
    inputDims[4] = {1, 417};
    const ::LambBrcTilingData<13, 4>* plan = nullptr;
    RunLambNextMVBrcTilingCase(inputDims, {4, 417}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, nullptr, nullptr, &plan);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->tilingKey, LAMB_BRC_KEY_BLOCK);
    EXPECT_EQ(plan->blockLen, 417U);
    EXPECT_EQ(plan->rowsPerTile, 1U);
    EXPECT_EQ(plan->totalRows, 4ULL);
    EXPECT_EQ(plan->brcSegRows[4], LAMB_BRC_SEG_FALLBACK);
    EXPECT_EQ(plan->brcLinRows[4], 0ULL);
    EXPECT_EQ(plan->brcPeriodic[4], 0U);
}

// BLOCK boundary: rowsPerTile may exceed totalRows (tiny output); the host plan stays
// consistent and the kernel-side loop bound guards the excess.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_block_rows_exceed_total_rows)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {2, 64};
    inputDims[1] = {2, 64};
    inputDims[3] = {2, 64};
    inputDims[6] = {2, 64};
    inputDims[4] = {1, 64};
    const ::LambBrcTilingData<13, 4>* plan = nullptr;
    RunLambNextMVBrcTilingCase(inputDims, {2, 64}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, nullptr, nullptr, &plan);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->tilingKey, LAMB_BRC_KEY_BLOCK);
    EXPECT_EQ(plan->blockLen, 64U);
    EXPECT_EQ(plan->rowsPerTile, 43U);
    EXPECT_EQ(plan->totalRows, 2ULL);
    EXPECT_EQ(plan->brcSegRows[4], 0ULL);
}

// LambBrcSrcAnalyze defensive branch: tail-amplified broadcast (d = blockLen/srcLen > vector
// register) forces the whole tile back to per-row rowsPerTile = 1 with all inputs FALLBACK.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_block_vreg_overflow_falls_back)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {512, 99};
    inputDims[1] = {512, 99};
    inputDims[3] = {512, 99};
    inputDims[6] = {512, 99};
    inputDims[4] = {512, 1};
    const ::LambBrcTilingData<13, 4>* plan = nullptr;
    RunLambNextMVBrcTilingCase(inputDims, {512, 99}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, nullptr, nullptr, &plan);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->tilingKey, LAMB_BRC_KEY_BLOCK);
    EXPECT_EQ(plan->blockLen, 99U);
    EXPECT_EQ(plan->rowsPerTile, 1U);
    EXPECT_EQ(plan->totalRows, 512ULL);
    EXPECT_EQ(plan->srcBlockLen[4], 1ULL);
    EXPECT_EQ(plan->brcSegRows[4], LAMB_BRC_SEG_FALLBACK);
    EXPECT_EQ(plan->brcSegRows[0], LAMB_BRC_SEG_FALLBACK);
    EXPECT_EQ(plan->brcLinRows[4], 0ULL);
    EXPECT_EQ(plan->brcPeriodic[4], 0U);
}

// F-1 review counterexample: dst width (blockLen = 1344) exceeds the vector register while
// per-axis sizes fit (d = 64 <= vfLen, srcLen = 21 <= vfLen). The row-width criterion must
// still force the per-row fallback for the aggregated broadcast machinery.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_block_dst_over_vreg_falls_back)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {21, 64};
    inputDims[1] = {21, 64};
    inputDims[3] = {21, 64};
    inputDims[6] = {21, 64};
    inputDims[4] = {21, 1};
    const ::LambBrcTilingData<13, 4>* plan = nullptr;
    RunLambNextMVBrcTilingCase(inputDims, {21, 64}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, nullptr, nullptr, &plan);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->tilingKey, LAMB_BRC_KEY_BLOCK);
    EXPECT_EQ(plan->blockLen, 1344U);
    EXPECT_EQ(plan->rowsPerTile, 1U);
    EXPECT_EQ(plan->totalRows, 1ULL);
    EXPECT_EQ(plan->srcBlockLen[4], 21ULL);
    EXPECT_EQ(plan->brcSegRows[4], LAMB_BRC_SEG_FALLBACK);
    EXPECT_EQ(plan->brcSegRows[0], LAMB_BRC_SEG_FALLBACK);
    EXPECT_EQ(plan->brcLinRows[4], 0ULL);
    EXPECT_EQ(plan->brcPeriodic[4], 0U);
}

// Boundary at the limit: blockLen == vfLen (64) exactly keeps the aggregated row batch
// (the expansion still fits a single vector register) and reaches the per-row-linear
// source structure (segRows = 1 / linRows = co[0] / periodic = 1).
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_block_dst_eq_vreg_boundary_keeps_batch)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {64, 64};
    inputDims[1] = {64, 64};
    inputDims[3] = {64, 64};
    inputDims[6] = {64, 64};
    inputDims[4] = {64, 1};
    const ::LambBrcTilingData<13, 4>* plan = nullptr;
    RunLambNextMVBrcTilingCase(inputDims, {64, 64}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, nullptr, nullptr, &plan);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->tilingKey, LAMB_BRC_KEY_BLOCK);
    EXPECT_EQ(plan->blockLen, 64U);
    EXPECT_EQ(plan->rowsPerTile, 43U);
    EXPECT_EQ(plan->totalRows, 64ULL);
    EXPECT_EQ(plan->srcBlockLen[4], 1ULL);
    EXPECT_EQ(plan->brcSegRows[4], 1ULL);
    EXPECT_EQ(plan->brcLinRows[4], 64ULL);
    EXPECT_EQ(plan->brcPeriodic[4], 1U);
}

// srcLen > vfLen family (srcBlockLen = 100 > 64, d = 8): the row-width criterion (blockLen =
// 800 > 64) fires the fallback exactly like the historical per-axis criterion did.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_block_src_len_over_vreg_falls_back)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {4, 25, 8};
    inputDims[1] = {4, 25, 8};
    inputDims[3] = {4, 25, 8};
    inputDims[6] = {4, 25, 8};
    inputDims[4] = {4, 25, 1};
    const ::LambBrcTilingData<13, 4>* plan = nullptr;
    RunLambNextMVBrcTilingCase(inputDims, {4, 25, 8}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, nullptr, nullptr, &plan);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->tilingKey, LAMB_BRC_KEY_BLOCK);
    EXPECT_EQ(plan->blockLen, 800U);
    EXPECT_EQ(plan->rowsPerTile, 1U);
    EXPECT_EQ(plan->totalRows, 1ULL);
    EXPECT_EQ(plan->srcBlockLen[4], 100ULL);
    EXPECT_EQ(plan->brcSegRows[4], LAMB_BRC_SEG_FALLBACK);
    EXPECT_EQ(plan->brcLinRows[4], 0ULL);
    EXPECT_EQ(plan->brcPeriodic[4], 0U);
}

// Chunked tail covered by the input (ci[last] != 1, d = 1): the row index lowest digit is the
// chunk id, so the source advances per row -- segRows = 1 with the conservative linear period
// innerChunkCnt (no wrap-around assumed), periodic stays 0.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_src_analyze_chunk_covered_linear)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {2, 3, 314214};
    inputDims[1] = {2, 3, 314214};
    inputDims[3] = {2, 3, 314214};
    inputDims[6] = {2, 3, 314214};
    inputDims[4] = {2, 1, 314214};
    const ::LambBrcTilingData<13, 4>* plan = nullptr;
    RunLambNextMVBrcTilingCase(inputDims, {2, 3, 314214}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, nullptr, nullptr, &plan);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->tilingKey, LAMB_BRC_KEY_BLOCK);
    EXPECT_EQ(plan->blockLen, 6U);
    EXPECT_EQ(plan->innerChunkCnt, 52369U);
    EXPECT_EQ(plan->rowsPerTile, 456U);
    EXPECT_EQ(plan->totalRows, 314214ULL);
    EXPECT_EQ(plan->srcBlockLen[4], 6ULL);
    EXPECT_EQ(plan->brcSegRows[4], 1ULL);
    EXPECT_EQ(plan->brcLinRows[4], 52369ULL);
    EXPECT_EQ(plan->brcPeriodic[4], 0U);
}

// segRows (3) < rowsPerTile (43): reachable when splitFloor (not tileLen) is the binding
// constraint of ChooseSplit. The host contract keeps the aggregated plan; the kernel tail rows
// then take the in-segment single-row residual path (BrcRowFallback).
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_block_segrows_lt_rows_per_tile)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {34, 3, 16, 4};
    inputDims[1] = {34, 3, 16, 4};
    inputDims[3] = {34, 3, 16, 4};
    inputDims[6] = {34, 3, 16, 4};
    inputDims[4] = {34, 1, 16, 1};
    const ::LambBrcTilingData<13, 4>* plan = nullptr;
    RunLambNextMVBrcTilingCase(inputDims, {34, 3, 16, 4}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, nullptr, nullptr, &plan);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->tilingKey, LAMB_BRC_KEY_BLOCK);
    EXPECT_EQ(plan->blockLen, 64U);
    EXPECT_EQ(plan->rowsPerTile, 43U);
    EXPECT_EQ(plan->totalRows, 102ULL);
    EXPECT_EQ(plan->srcBlockLen[4], 16ULL);
    EXPECT_EQ(plan->brcSegRows[4], 3ULL);
    EXPECT_EQ(plan->brcLinRows[4], 102ULL);
    EXPECT_EQ(plan->brcPeriodic[4], 1U);
}
