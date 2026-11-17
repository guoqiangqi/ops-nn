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
 * \file test_grouped_dynamic_mx_quant_tiling.cpp
 * \brief
 */
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "quant/grouped_dynamic_mx_quant/op_host/arch35/grouped_dynamic_mx_quant_tiling_arch35.h"
#include "any_value.h"
#include "register/op_impl_registry.h"

using namespace std;

// ErrorManager 捕获辅助（对齐 grouped_dynamic_block_quant tiling UT 口径）：
// ErrMgr 置为 INTERNAL_MODE 后，GetErrMgrRawErrorMessages 读取即消费；
// 逐用例先清残留、失败后断言唯一首错，可校验"一次故障只有一个 ErrorManager 首错"。
static void InitErrMgr()
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
    (void)error_message::GetErrMgrRawErrorMessages();
}

// 断言失败路径的唯一首错：size()==1；expectedCode 非空时进一步断言实际 error_id 等于内层正式码；
// 二次读取为空证明无重复上报。内部码路径（平台派生值检查、DoTiling 空指针聚合）只传 nullptr，
// 仅断言唯一性，不强加"无内部码"——这些路径的唯一上报点本身合法产生内部码。
static void ExpectSingleFirstError(const char* expectedCode)
{
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U) << "a single failure must produce exactly one ErrorManager first error";
    ASSERT_NE(errors[0].error_id, nullptr);
    if (expectedCode != nullptr) {
        EXPECT_EQ(std::string(errors[0].error_id.get()), expectedCode);
    }
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty()) << "duplicate report detected";
}

class GroupedDynamicMxQuantTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GroupedDynamicMxQuantTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GroupedDynamicMxQuantTiling TearDown" << std::endl; }
};

template <typename T>
static string to_string(void* buf, size_t size)
{
    std::string result;
    const T* data = reinterpret_cast<const T*>(buf);
    size_t len = size / sizeof(T);
    for (size_t i = 0; i < len; i++) {
        result += std::to_string(data[i]);
        result += " ";
    }
    return result;
}

static void ExecuteTestCase(ge::DataType inDtype, ge::DataType outDtype, ge::DataType in2Dtype, ge::DataType out2Dtype,
                            gert::StorageShape shape, gert::StorageShape groupIdxShape, gert::StorageShape outShape,
                            gert::StorageShape scaleShape, int64_t blockSize, int64_t scaleAlg, float dstTypeMax,
                            string expectTilingData, ge::graphStatus status = ge::GRAPH_SUCCESS,
                            const char* roundModeAttr = "rint", int64_t dstTypeAttr = -1,
                            const char* expectedFirstErrorCode = nullptr)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> socversions = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::GroupedDynamicMxQuantCompileInfo compile_info;

    std::string op_type("GroupedDynamicMxQuant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 2)
                             .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socversions);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&shape, &groupIdxShape})
                      .OutputShapes({&outShape, &scaleShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, inDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, in2Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, out2Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"round_mode", Ops::NN::AnyValue::CreateFrom<string>(roundModeAttr)},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom(
                                                   dstTypeAttr < 0 ? static_cast<int64_t>(outDtype) : dstTypeAttr)},
                                  {"blocksize", Ops::NN::AnyValue::CreateFrom(blockSize)},
                                  {"scale_alg", Ops::NN::AnyValue::CreateFrom(scaleAlg)},
                                  {"dst_type_max", Ops::NN::AnyValue::CreateFrom(dstTypeMax)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socversions);

    // 框架真实场景下 tiling fallible 输出槽位零初始化，UT faker 构建的 outputs[0]（tiling-key）为未清零内存；
    // 此处经公开接口预置 0，使失败路径 GetTilingKey()==0 断言可判定"失败路径未设置 tilingKey"。
    // 成功路径 SetTilingKey 会无条件覆写为真实 tilingKey，正向用例不受影响（对齐 grouped_dynamic_block_quant 口径）。
    ASSERT_EQ(tiling_context->SetTilingKey(0), ge::GRAPH_SUCCESS);

    // workspaces nullptr return failed
    InitErrMgr(); // 清除上一用例残留捕获，保证首错唯一性断言只统计本次故障
    EXPECT_EQ(tiling_func(tiling_context), status);
    if (status == ge::GRAPH_FAILED) {
        // 失败路径不得设置 tilingKey，对齐 grouped_dynamic_block_quant / grouped_dynamic_mx_quant 整改口径
        EXPECT_EQ(tiling_context->GetTilingKey(), 0);
        // 一次故障一个 ErrorManager 首错；expectedFirstErrorCode 非空时断言内层正式码
        ExpectSingleFirstError(expectedFirstErrorCode);
        return;
    }
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    auto block_dim = tiling_context->GetBlockDim();

    auto raw_tiling_data = tiling_context->GetRawTilingData();
    auto tiling_data_result = to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize());
    EXPECT_EQ(tiling_data_result, expectTilingData);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_bfloat16_fp8e4m3fn)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "64 64 128 32 128 64 128 1 1 256 991054117 ";

    ExecuteTestCase(ge::DT_BF16, ge::DT_FLOAT8_E4M3FN, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_float16_fp8e4m3fn)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "64 64 128 32 128 64 128 1 1 256 991054117 ";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_bfloat16_fp8e5m2)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "64 64 128 32 128 64 128 1 1 256 932333861 ";

    ExecuteTestCase(ge::DT_BF16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_float16_fp8e5m2)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "64 64 128 32 128 64 128 1 1 256 932333861 ";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_float16_fp8e5m2_scale_alg_1)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 1;
    float dstTypeMax = 0.0;
    string expectTilingData = "64 64 128 32 128 64 128 1 1 257 932333861 ";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_bfloat16_fp4_e2m1)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "64 64 128 32 128 64 128 1 1 292 1042983595 ";

    ExecuteTestCase(ge::DT_BF16, ge::DT_FLOAT4_E2M1, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_bfloat16_fp4_e1m2_scale_alg_2)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 2;
    float dstTypeMax = 1.875;
    string expectTilingData = "64 64 128 32 128 64 128 1 1 334 1057523849 ";

    ExecuteTestCase(ge::DT_BF16, ge::DT_FLOAT4_E1M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_inDtype)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_inDtype2)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT16, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_outDtype)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_outDtype2)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT16, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_blockSize)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 64;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_scale_shape)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 3}, {1, 128, 3}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_input0_dim)
{
    gert::StorageShape shape = {{1, 32, 128}, {1, 32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_input1_dim)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1, 1}, {1, 1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_output0_dim)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape outShape = {{1, 32, 128}, {1, 32, 128}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape,
                    outShape, scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_output1_dim)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 256}, {1, 256}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED);
}

TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_scale_alg)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 2;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED);
}

// ---------------------------------------------------------------------------
// 负向用例：断言"一次故障只产生一个正式首错"，并核对内层实际上报的正式码。
// 期望码逐条按 op_host/arch35/grouped_dynamic_mx_quant_tiling_arch35.cpp 内层
// OP_LOGE_FOR_INVALID_* 宏核对（宏定义见 opbase op_common/log/log.h）。
// ---------------------------------------------------------------------------

// 用例 → 宏 → 实际码：
// error_round_mode → GetAttr OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(round_mode) → EZ0026
TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_round_mode)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED, "ceil", -1,
                    "EZ0026");
}

// 用例 → 宏 → 实际码：
// error_dst_type → GetAttr OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(y, dst_type) → EZ0021
// y=FLOAT8_E4M3FN（dst_type 期望 36），属性 dst_type 传 35（FLOAT8_E5M2 对应值）。
TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_dst_type)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 64, 2}, {1, 64, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED, "rint", 35,
                    "EZ0021");
}

// 用例 → 宏 → 实际码：
// error_dst_type_max → GetAttr OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(dst_type_max) → EZ0026
// y=FLOAT4_E2M1 时 dst_type_max 合法范围为 [6, 12] 或 0，这里传 3.0。
TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_dst_type_max)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 64, 2}, {1, 64, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 3.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT4_E2M1, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED, "rint", -1,
                    "EZ0026");
}

// 用例 → 宏 → 实际码：
// error_group_index_empty → CheckShape OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(group_index) → EZ0015
// group_index 为空 tensor（shape={0}，dim 仍为 1，先通过维度校验）。
TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_group_index_empty)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{0}, {0}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED, "rint", -1,
                    "EZ0015");
}

// 用例 → 宏 → 实际码：
// error_x_y_shape → CheckShape OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(x, y) → EZ0010
// x={32,128}、y={32,64}，x/y shape 不等是 CheckShape 的第一道校验。
TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_x_y_shape)
{
    gert::StorageShape shape = {{32, 128}, {32, 128}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape outShape = {{32, 64}, {32, 64}};
    gert::StorageShape scaleShape = {{1, 128, 2}, {1, 128, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape,
                    outShape, scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED, "rint",
                    -1, "EZ0010");
}

// 用例 → 宏 → 实际码：
// error_fp4_odd_tail → CheckShape OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(x) → EZ0009
// y=FLOAT4_E2M1 时 x 尾轴必须为偶数，这里 x={32,127}。
TEST_F(GroupedDynamicMxQuantTiling, GroupedDynamicMxQuant_tiling_ascendc_error_fp4_odd_tail)
{
    gert::StorageShape shape = {{32, 127}, {32, 127}};
    gert::StorageShape groupIdxShape = {{1}, {1}};
    gert::StorageShape scaleShape = {{1, 127, 2}, {1, 127, 2}};
    int64_t blockSize = 32;
    int64_t scaleAlg = 0;
    float dstTypeMax = 0.0;
    string expectTilingData = "";

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT4_E2M1, ge::DT_INT32, ge::DT_FLOAT8_E8M0, shape, groupIdxShape, shape,
                    scaleShape, blockSize, scaleAlg, dstTypeMax, expectTilingData, ge::GRAPH_FAILED, "rint", -1,
                    "EZ0009");
}
