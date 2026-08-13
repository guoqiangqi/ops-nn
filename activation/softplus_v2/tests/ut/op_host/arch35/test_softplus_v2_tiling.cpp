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
 * \file test_softplus_v2_tiling.cpp
 * \brief SoftplusV2 op_host UT - Tiling logic unit tests
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <limits>
#include <cmath>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/softplus_v2_tiling_data.h"
#include "tiling_case_executor.h"
// #include "../../../../op_graph/softplus_v2_proto.h"

namespace SoftplusV2UT {

using namespace std;
using namespace ge;
using namespace gert;

struct SoftplusV2CompileInfo {
} compileInfo;

// ============================================================================
// Test Fixture
// ============================================================================
class SoftplusV2TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SoftplusV2TilingTest SetUp." << std::endl; }

    static void TearDownTestCase() { std::cout << "SoftplusV2TilingTest TearDown." << std::endl; }
};

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
        result += " ";
    }
    return result;
}

template <typename T>
void SetConstInput(size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
                   std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors)
{
    std::unique_ptr<uint8_t[]> input_tensor_holder = std::unique_ptr<uint8_t[]>(
        new uint8_t[sizeof(gert::Tensor) + sizeof(T) * data_size]);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor({{data_size}, {data_size}},         // shape
                        {ge::FORMAT_ND, ge::FORMAT_ND, {}}, // format
                        gert::kFollowing,                   // placement
                        dtype,                              // dt
                        nullptr);
    std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = const_data[i];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
    const_tensors.push_back(std::move(pair));
}

TEST_F(SoftplusV2TilingTest, fp32_basic_shape_1024_default_params)
{
    string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64
                                        }
                                    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    SoftplusV2CompileInfo compile_info;

    std::string op_type("SoftplusV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x = {{1024}, {1024}};
    gert::StorageShape y = {{1024}, {1024}};
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                  {"threshold", Ops::NN::AnyValue::CreateFrom<float>(20.0)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}

// ============================================================================
// Shared helpers for abnormal / special-case UTs
// ============================================================================

static void InitSoftplusV2Platform(string& compileInfoString, map<string, string>& socInfos,
                                   map<string, string>& aicoreSpec, map<string, string>& intrinsics,
                                   fe::PlatFormInfos& platFormInfo)
{
    compileInfoString = R"({
        "hardware_info": {
            "BT_SIZE": 0,
            "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false,
            "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true,
            "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 196608,
            "L2_SIZE": 33554432,
            "L1_SIZE": 524288,
            "L0A_SIZE": 65536,
            "L0B_SIZE": 65536,
            "L0C_SIZE": 131072,
            "CORE_NUM": 64
        }
    })";
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    platFormInfo.Init();
}

static void SetSoftplusV2PlatformRes(gert::TilingContext* tilingContext, map<string, string>& socInfos,
                                     map<string, string>& aicoreSpec, map<string, string>& intrinsics)
{
    map<string, string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
}

// ============================================================================
// T1: platform null — GetPlatformInfo returns nullptr -> GRAPH_FAILED
//     Interception: OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr)  (tiling.cpp L56)
// ============================================================================
TEST_F(SoftplusV2TilingTest, abnormal_platform_null)
{
    string op_type("SoftplusV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x = {{1024}, {1024}};
    gert::StorageShape y = {{1024}, {1024}};

    SoftplusV2CompileInfo compile_info;

    // PlatformInfo set to nullptr deliberately
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(nullptr)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                  {"threshold", Ops::NN::AnyValue::CreateFrom<float>(20.0)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    // PlatformInfo is null; do NOT call SetPlatformRes (would dereference null)

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// ============================================================================
// T2: inputShape null — GetInputShape(0) returns nullptr -> GRAPH_FAILED
//     Interception: OP_CHECK_NULL_WITH_CONTEXT(context, inputX)  (tiling.cpp L155)
//     Platform must be valid so that GetPlatformInfo passes first.
// ============================================================================
TEST_F(SoftplusV2TilingTest, abnormal_input_shape_null)
{
    string compileInfoString;
    map<string, string> socInfos, aicoreSpec, intrinsics;
    fe::PlatFormInfos platFormInfo;
    InitSoftplusV2Platform(compileInfoString, socInfos, aicoreSpec, intrinsics, platFormInfo);

    string op_type("SoftplusV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    SoftplusV2CompileInfo compile_info;

    // InputShapes deliberately omitted so GetInputShape(0) returns nullptr
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                  {"threshold", Ops::NN::AnyValue::CreateFrom<float>(20.0)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    SetSoftplusV2PlatformRes(tiling_context, socInfos, aicoreSpec, intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// ============================================================================
// T3: empty tensor — totalLength == 0 -> HandleEmptyTensor -> GRAPH_SUCCESS + BlockDim=1
//     Interception: if (totalLength == 0) { return HandleEmptyTensor(...); }  (tiling.cpp L258)
// ============================================================================
TEST_F(SoftplusV2TilingTest, normal_empty_tensor)
{
    string compileInfoString;
    map<string, string> socInfos, aicoreSpec, intrinsics;
    fe::PlatFormInfos platFormInfo;
    InitSoftplusV2Platform(compileInfoString, socInfos, aicoreSpec, intrinsics, platFormInfo);

    string op_type("SoftplusV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x = {{0}, {0}};
    gert::StorageShape y = {{0}, {0}};

    SoftplusV2CompileInfo compile_info;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                  {"threshold", Ops::NN::AnyValue::CreateFrom<float>(20.0)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    SetSoftplusV2PlatformRes(tiling_context, socInfos, aicoreSpec, intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // HandleEmptyTensor sets BlockDim = 1
    EXPECT_EQ(tiling_context->GetBlockDim(), 1);
}

// ============================================================================
// T4: workspace null — GetWorkspaceSizes(1) returns nullptr -> GRAPH_FAILED
//     Interception: OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace)  (tiling.cpp L68)
//     Requires valid platform + valid non-empty input so execution reaches step 4.
// ============================================================================
TEST_F(SoftplusV2TilingTest, abnormal_workspace_null)
{
    string compileInfoString;
    map<string, string> socInfos, aicoreSpec, intrinsics;
    fe::PlatFormInfos platFormInfo;
    InitSoftplusV2Platform(compileInfoString, socInfos, aicoreSpec, intrinsics, platFormInfo);

    string op_type("SoftplusV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    gert::StorageShape x = {{1024}, {1024}};
    gert::StorageShape y = {{1024}, {1024}};

    SoftplusV2CompileInfo compile_info;

    // Workspace deliberately omitted so GetWorkspaceSizes(1) returns nullptr
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                  {"threshold", Ops::NN::AnyValue::CreateFrom<float>(20.0)}})
                      .TilingData(param.get())
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    SetSoftplusV2PlatformRes(tiling_context, socInfos, aicoreSpec, intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// ============================================================================
// T5: tiling null — TilingData capacity < sizeof(SoftplusV2TilingData) -> GetTilingData returns nullptr
//     Interception: OP_CHECK_NULL_WITH_CONTEXT(context, tiling)  (tiling.cpp L216 in FillTilingData)
//     Requires valid platform + valid non-empty input + valid workspace so execution reaches step 6.
// ============================================================================
TEST_F(SoftplusV2TilingTest, abnormal_tiling_null)
{
    string compileInfoString;
    map<string, string> socInfos, aicoreSpec, intrinsics;
    fe::PlatFormInfos platFormInfo;
    InitSoftplusV2Platform(compileInfoString, socInfos, aicoreSpec, intrinsics, platFormInfo);

    string op_type("SoftplusV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    // Capacity 1 byte is far below sizeof(SoftplusV2TilingData) (36 bytes)
    auto param = gert::TilingData::CreateCap(1);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x = {{1024}, {1024}};
    gert::StorageShape y = {{1024}, {1024}};

    SoftplusV2CompileInfo compile_info;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                  {"threshold", Ops::NN::AnyValue::CreateFrom<float>(20.0)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    SetSoftplusV2PlatformRes(tiling_context, socInfos, aicoreSpec, intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// ============================================================================
// T6: scalar input — 0-dim shape -> EnsureNotScalar converts to {1} -> GRAPH_SUCCESS + totalLength=1
//     Interception: EnsureNotScalar(inShape) returns {1} when GetDimNum() == 0  (tiling.cpp L47)
// ============================================================================
TEST_F(SoftplusV2TilingTest, normal_scalar_input)
{
    string compileInfoString;
    map<string, string> socInfos, aicoreSpec, intrinsics;
    fe::PlatFormInfos platFormInfo;
    InitSoftplusV2Platform(compileInfoString, socInfos, aicoreSpec, intrinsics, platFormInfo);

    string op_type("SoftplusV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    // 0-dim (scalar) shape: GetDimNum() == 0
    gert::StorageShape x = {{}, {}};
    gert::StorageShape y = {{}, {}};

    SoftplusV2CompileInfo compile_info;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(1.0)},
                                  {"threshold", Ops::NN::AnyValue::CreateFrom<float>(20.0)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    SetSoftplusV2PlatformRes(tiling_context, socInfos, aicoreSpec, intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // EnsureNotScalar converts 0-dim to {1}, so totalLength == 1
    auto tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(tiling_data, nullptr);
    auto* data = reinterpret_cast<const SoftplusV2TilingData*>(tiling_data->GetData());
    EXPECT_EQ(data->totalLength, 1);
}

// ============================================================================
// T7: beta=0 — SafeInvBeta(0.0) returns +inf -> GRAPH_SUCCESS + invBeta == +inf
//     Interception: SafeInvBeta(beta) returns infinity when |beta| <= epsilon  (tiling.cpp L39)
// ============================================================================
TEST_F(SoftplusV2TilingTest, normal_beta_zero)
{
    string compileInfoString;
    map<string, string> socInfos, aicoreSpec, intrinsics;
    fe::PlatFormInfos platFormInfo;
    InitSoftplusV2Platform(compileInfoString, socInfos, aicoreSpec, intrinsics, platFormInfo);

    string op_type("SoftplusV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    gert::StorageShape x = {{1024}, {1024}};
    gert::StorageShape y = {{1024}, {1024}};

    SoftplusV2CompileInfo compile_info;

    // beta = 0.0 triggers SafeInvBeta -> +inf
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(0.0)},
                                  {"threshold", Ops::NN::AnyValue::CreateFrom<float>(20.0)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    SetSoftplusV2PlatformRes(tiling_context, socInfos, aicoreSpec, intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // SafeInvBeta(0.0) returns +inf
    auto tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(tiling_data, nullptr);
    auto* data = reinterpret_cast<const SoftplusV2TilingData*>(tiling_data->GetData());
    EXPECT_EQ(data->invBeta, std::numeric_limits<float>::infinity());
}

} // namespace SoftplusV2UT
