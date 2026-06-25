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
#include <fstream>
#include <vector>
#include "log/log.h"
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class ReluTilingTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "ReluTilingTest SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "ReluTilingTest TearDown" << std::endl;
  }
};

static gert::TilingContext* BuildTilingContext(ge::DataType inputDt, ge::DataType outputDt,
                                                gert::StorageShape &shape,
                                                fe::PlatFormInfos &platformInfo)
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

    platformInfo.Init();

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&shape})
                      .OutputShapes({&shape})
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, inputDt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outputDt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* ctx = holder.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    return ctx;
}

TEST_F(ReluTilingTest, test_tiling_fp16_001)
{
    std::string op_type("Relu");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_FLOAT16, ge::DT_FLOAT16, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
}

TEST_F(ReluTilingTest, test_tiling_bf16_002)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_BF16, ge::DT_BF16, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
}

TEST_F(ReluTilingTest, test_tiling_fp32_003)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_FLOAT, ge::DT_FLOAT, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
}

TEST_F(ReluTilingTest, test_tiling_int8_004)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_INT8, ge::DT_INT8, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
}

TEST_F(ReluTilingTest, test_tiling_int32_005)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_INT32, ge::DT_INT32, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
}

TEST_F(ReluTilingTest, test_tiling_int64_006)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_INT64, ge::DT_INT64, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
}

TEST_F(ReluTilingTest, test_tiling_int16_007)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_INT16, ge::DT_INT16, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
}

TEST_F(ReluTilingTest, test_tiling_failed_bf16_fp32_008)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_FLOAT, ge::DT_BF16, Shape, platform_info);

    // Mismatched input/output dtypes should fail
    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_FAILED);
}

TEST_F(ReluTilingTest, test_tiling_failed_empty_tensor_009)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 0, 2, 64}, {1, 0, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_FLOAT, ge::DT_FLOAT, Shape, platform_info);

    // Empty tensor: totalLength <= 0, should succeed with default tiling
    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
}

TEST_F(ReluTilingTest, test_tiling_failed_unsupport_type_010)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 1, 2, 64}, {1, 1, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_DOUBLE, ge::DT_DOUBLE, Shape, platform_info);

    // DT_DOUBLE is not in the supported dtype set, should fail
    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_FAILED);
}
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
#include <fstream>
#include <vector>
#include "log/log.h"
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "activation/relu/op_kernel/relu_tiling_data.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class ReluTilingTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "ReluTilingTest SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "ReluTilingTest TearDown" << std::endl;
  }
};

static string TilingData2Str(const gert::TilingData *tiling_data) {
  auto data = tiling_data->GetData();
  string result;

  for (size_t i = 0; i < tiling_data->GetDataSize() - 2 * sizeof(int32_t); i += sizeof(int64_t)) {
    result += std::to_string((reinterpret_cast<const int64_t *>(tiling_data->GetData())[i / sizeof(int64_t)]));
    result += " ";
  }
  for (size_t i = tiling_data->GetDataSize() - 2 * sizeof(int32_t); i < tiling_data->GetDataSize(); i += sizeof(int32_t)) {
    result += std::to_string((reinterpret_cast<const int32_t *>(tiling_data->GetData())[i / sizeof(int32_t)]));
    result += " ";
  }
  return result;
}

static gert::TilingContext* BuildTilingContext(ge::DataType inputDt, ge::DataType outputDt,
                                                gert::StorageShape &shape,
                                                fe::PlatFormInfos &platformInfo)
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

    platformInfo.Init();

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&shape})
                      .OutputShapes({&shape})
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, inputDt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outputDt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* ctx = holder.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    return ctx;
}

TEST_F(ReluTilingTest, test_tiling_fp16_001)
{
    std::string op_type("Relu");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_FLOAT16, ge::DT_FLOAT16, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
    auto *tiling = ctx->GetTilingData<ReluTilingData>();
    ASSERT_NE(tiling, nullptr);
    EXPECT_GT(tiling->tileLength, 0);
}

TEST_F(ReluTilingTest, test_tiling_bf16_002)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_BF16, ge::DT_BF16, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
    auto *tiling = ctx->GetTilingData<ReluTilingData>();
    ASSERT_NE(tiling, nullptr);
    EXPECT_GT(tiling->tileLength, 0);
}

TEST_F(ReluTilingTest, test_tiling_fp32_003)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_FLOAT, ge::DT_FLOAT, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
    auto *tiling = ctx->GetTilingData<ReluTilingData>();
    ASSERT_NE(tiling, nullptr);
    EXPECT_GT(tiling->tileLength, 0);
}

TEST_F(ReluTilingTest, test_tiling_int8_004)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_INT8, ge::DT_INT8, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
    auto *tiling = ctx->GetTilingData<ReluTilingData>();
    ASSERT_NE(tiling, nullptr);
    EXPECT_GT(tiling->tileLength, 0);
}

TEST_F(ReluTilingTest, test_tiling_int32_005)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_INT32, ge::DT_INT32, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
    auto *tiling = ctx->GetTilingData<ReluTilingData>();
    ASSERT_NE(tiling, nullptr);
    EXPECT_GT(tiling->tileLength, 0);
}

TEST_F(ReluTilingTest, test_tiling_int64_006)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_INT64, ge::DT_INT64, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
    auto *tiling = ctx->GetTilingData<ReluTilingData>();
    ASSERT_NE(tiling, nullptr);
    EXPECT_GT(tiling->tileLength, 0);
}

TEST_F(ReluTilingTest, test_tiling_int16_007)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_INT16, ge::DT_INT16, Shape, platform_info);

    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
    auto *tiling = ctx->GetTilingData<ReluTilingData>();
    ASSERT_NE(tiling, nullptr);
    EXPECT_GT(tiling->tileLength, 0);
}

TEST_F(ReluTilingTest, test_tiling_failed_bf16_fp32_008)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_FLOAT, ge::DT_BF16, Shape, platform_info);

    // Mismatched input/output dtypes should fail
    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_FAILED);
}

TEST_F(ReluTilingTest, test_tiling_failed_empty_tensor_009)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 0, 2, 64}, {1, 0, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_FLOAT, ge::DT_FLOAT, Shape, platform_info);

    // Empty tensor: totalLength <= 0, should succeed with default tiling
    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_SUCCESS);
}

TEST_F(ReluTilingTest, test_tiling_failed_unsupport_type_010)
{
    std::string op_type("Relu");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    fe::PlatFormInfos platform_info;
    gert::StorageShape Shape = {{1, 1, 2, 64}, {1, 1, 2, 64}};
    auto *ctx = BuildTilingContext(ge::DT_DOUBLE, ge::DT_DOUBLE, Shape, platform_info);

    // DT_DOUBLE is not in the supported dtype set, should fail
    EXPECT_EQ(tiling_func(ctx), ge::GRAPH_FAILED);
}
