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
#include <cstring>
#include <vector>
#include <array>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_host/op_tiling/unique_dim_tiling_arch35.h"
#include "../../../../op_kernel/arch35/unique_dim_empty_shape.h"

using namespace ut_util;
using namespace std;
using namespace ge;

constexpr size_t kInputDimNumWord = 23; // 23 int64_t schema fields precede inputDimNum.

static int64_t ReadRawTilingWord(const void* data, size_t index)
{
    int64_t value = 0;
    const auto* bytes = static_cast<const uint8_t*>(data);
    std::memcpy(&value, bytes + index * sizeof(value), sizeof(value));
    return value;
}

TEST(UniqueDimEmptyShapeMetadataTest, preserves_2d_shape_and_empty_auxiliary_shapes)
{
    const int64_t inputDims[] = {0, 5};
    std::array<uint64_t, SHAPE_LEN> metadata{};
    for (uint32_t i = 0; i < metadata.size(); ++i) {
        metadata[i] = UniqueDimMetadata::EmptyShapeMetadataValue(i, 2, inputDims);
    }

    EXPECT_EQ(metadata[SHAPE0_SIZE_IDX], 0x80000002);
    EXPECT_EQ(metadata[SHAPE0_DIM0_IDX], 0);
    EXPECT_EQ(metadata[SHAPE0_DIM1_IDX], 5);
    EXPECT_EQ(metadata[SHAPE1_SIZE_IDX], UINT64_SHAPE_DIM_ONE);
    EXPECT_EQ(metadata[SHAPE1_DIM0_IDX], 0);
    EXPECT_EQ(metadata[SHAPE2_SIZE_IDX], UINT64_SHAPE_DIM_ONE);
    EXPECT_EQ(metadata[SHAPE2_DIM0_IDX], 0);
}

TEST(UniqueDimEmptyShapeMetadataTest, preserves_3d_shape_and_empty_auxiliary_shapes)
{
    const int64_t inputDims[] = {0, 5, 6};
    std::array<uint64_t, SHAPE_LEN> metadata{};
    for (uint32_t i = 0; i < metadata.size(); ++i) {
        metadata[i] = UniqueDimMetadata::EmptyShapeMetadataValue(i, 3, inputDims);
    }

    EXPECT_EQ(metadata[SHAPE0_SIZE_IDX], 0x80000003);
    EXPECT_EQ(metadata[SHAPE0_DIM0_IDX], 0);
    EXPECT_EQ(metadata[SHAPE0_DIM0_IDX + 1], 5);
    EXPECT_EQ(metadata[SHAPE0_DIM0_IDX + 2], 6);
    EXPECT_EQ(metadata[SHAPE1_SIZE_IDX], UINT64_SHAPE_DIM_ONE);
    EXPECT_EQ(metadata[SHAPE1_DIM0_IDX], 0);
    EXPECT_EQ(metadata[SHAPE2_SIZE_IDX], UINT64_SHAPE_DIM_ONE);
    EXPECT_EQ(metadata[SHAPE2_DIM0_IDX], 0);
}

class UniqueDimTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "UniqueDimTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "UniqueDimTiling TearDown" << std::endl; }
};

// Basic tiling test: 2D float32 input, dim=0
TEST_F(UniqueDimTilingTest, unique_dim_tiling_basic_float32)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape x_shape = {{8, 4}, {8, 4}};
    gert::StorageShape y_shape = {{8, 4}, {8, 4}};
    gert::StorageShape idx_shape = {{8}, {8}};
    gert::StorageShape count_shape = {{8}, {8}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
        "hardware_info": {
            "BT_SIZE": 0, "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
        }
    })";

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::UniqueDimCompileInfo compile_info;

    std::string op_type("UniqueDim");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tiling parse step
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tiling step
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape, &idx_shape, &count_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"sorted", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"return_inverse", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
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

    // non-empty input -> tiling key = 1 (TILING_KEY_BASE)
    auto tiling_key = tiling_context->GetTilingKey();
    EXPECT_EQ(tiling_key, 1);

    // dlog_setlevel((0, 3, 0));
}

// Tiling test: float16 input
TEST_F(UniqueDimTilingTest, unique_dim_tiling_float16)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape x_shape = {{16, 8}, {16, 8}};
    gert::StorageShape y_shape = {{16, 8}, {16, 8}};
    gert::StorageShape idx_shape = {{16}, {16}};
    gert::StorageShape count_shape = {{16}, {16}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
        "hardware_info": {
            "BT_SIZE": 0, "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
        }
    })";

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::UniqueDimCompileInfo compile_info;

    std::string op_type("UniqueDim");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape, &idx_shape, &count_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"sorted", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"return_inverse", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling_context->GetTilingKey(), 1);

    // dlog_setlevel((0, 3, 0));
}

// Empty input tiling test
TEST_F(UniqueDimTilingTest, unique_dim_tiling_empty_input)
{
    // dlog_setlevel(0, 0, 0);
    // Runtime contexts may expose an all-zero origin shape for an empty input;
    // tiling metadata must then retain the non-selected storage dimension.
    gert::StorageShape x_shape = CreateStorageShape({0, 0}, {0, 5});
    gert::StorageShape y_shape = {{0, 5}, {0, 5}};
    gert::StorageShape idx_shape = {{0}, {0}};
    gert::StorageShape count_shape = {{0}, {0}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
        "hardware_info": {
            "BT_SIZE": 0, "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
        }
    })";

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::UniqueDimCompileInfo compile_info;

    std::string op_type("UniqueDim");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape, &idx_shape, &count_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"sorted", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"return_inverse", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto* input_shape = tiling_context->GetInputShape(0);
    ASSERT_NE(input_shape, nullptr);
    ASSERT_EQ(input_shape->GetOriginShape().GetDimNum(), 2);
    EXPECT_EQ(input_shape->GetOriginShape().GetDim(1), 0);
    ASSERT_EQ(input_shape->GetStorageShape().GetDimNum(), 2);
    EXPECT_EQ(input_shape->GetStorageShape().GetDim(1), 5);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

    // empty input -> tiling key = 0 (TILING_KEY_EMPTY)
    EXPECT_EQ(tiling_context->GetTilingKey(), 0);

    // Read the serialized field stream; the context buffer is not a host class instance.
    auto* raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling_data, nullptr);
    ASSERT_GE(raw_tiling_data->GetDataSize(), (kInputDimNumWord + 3) * sizeof(int64_t));
    EXPECT_EQ(ReadRawTilingWord(raw_tiling_data->GetData(), kInputDimNumWord), 2)
        << "raw data size=" << raw_tiling_data->GetDataSize();
    EXPECT_EQ(ReadRawTilingWord(raw_tiling_data->GetData(), kInputDimNumWord + 1), 0);
    EXPECT_EQ(ReadRawTilingWord(raw_tiling_data->GetData(), kInputDimNumWord + 2), 5);

    // dlog_setlevel((0, 3, 0));
}

// Empty 3D input must preserve rank and every non-selected dimension in kernel metadata.
TEST_F(UniqueDimTilingTest, unique_dim_tiling_empty_input_3d)
{
    gert::StorageShape x_shape = CreateStorageShape({0, 0, 0}, {0, 5, 6});
    gert::StorageShape y_shape = {{0, 5, 6}, {0, 5, 6}};
    gert::StorageShape idx_shape = {{0}, {0}};
    gert::StorageShape count_shape = {{0}, {0}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
        "hardware_info": {
            "BT_SIZE": 0, "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
        }
    })";

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::UniqueDimCompileInfo compile_info;
    const std::string op_type("UniqueDim");
    auto* op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(op_impl, nullptr);

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    auto* parse_context = kernel_holder.GetContext<gert::TilingParseContext>();
    ASSERT_TRUE(parse_context->GetPlatformInfo()->Init());
    parse_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    parse_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parse_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    ASSERT_EQ(op_impl->tiling_parse(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto* ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape, &idx_shape, &count_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"sorted", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"return_inverse", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    auto* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto* input_shape = tiling_context->GetInputShape(0);
    ASSERT_NE(input_shape, nullptr);
    ASSERT_EQ(input_shape->GetOriginShape().GetDimNum(), 3);
    EXPECT_EQ(input_shape->GetOriginShape().GetDim(1), 0);
    ASSERT_EQ(input_shape->GetStorageShape().GetDimNum(), 3);
    EXPECT_EQ(input_shape->GetStorageShape().GetDim(1), 5);
    EXPECT_EQ(input_shape->GetStorageShape().GetDim(2), 6);

    ASSERT_EQ(op_impl->tiling(tiling_context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling_context->GetTilingKey(), 0);

    auto* raw_tiling_data = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling_data, nullptr);
    ASSERT_GE(raw_tiling_data->GetDataSize(), (kInputDimNumWord + 4) * sizeof(int64_t));
    EXPECT_EQ(ReadRawTilingWord(raw_tiling_data->GetData(), kInputDimNumWord), 3)
        << "raw data size=" << raw_tiling_data->GetDataSize();
    EXPECT_EQ(ReadRawTilingWord(raw_tiling_data->GetData(), kInputDimNumWord + 1), 0);
    EXPECT_EQ(ReadRawTilingWord(raw_tiling_data->GetData(), kInputDimNumWord + 2), 5);
    EXPECT_EQ(ReadRawTilingWord(raw_tiling_data->GetData(), kInputDimNumWord + 3), 6);
}

// Large input tiling test
TEST_F(UniqueDimTilingTest, unique_dim_tiling_large_input)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape x_shape = {{1024, 64}, {1024, 64}};
    gert::StorageShape y_shape = {{1024, 64}, {1024, 64}};
    gert::StorageShape idx_shape = {{1024}, {1024}};
    gert::StorageShape count_shape = {{1024}, {1024}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
        "hardware_info": {
            "BT_SIZE": 0, "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
        }
    })";

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::UniqueDimCompileInfo compile_info;

    std::string op_type("UniqueDim");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape, &idx_shape, &count_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"sorted", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"return_inverse", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling_context->GetTilingKey(), 1);

    // dlog_setlevel((0, 3, 0));
}

// 1D input tiling test
TEST_F(UniqueDimTilingTest, unique_dim_tiling_1d)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape x_shape = {{100}, {100}};
    gert::StorageShape y_shape = {{100}, {100}};
    gert::StorageShape idx_shape = {{100}, {100}};
    gert::StorageShape count_shape = {{100}, {100}};

    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::string compile_info_string = R"({
        "hardware_info": {
            "BT_SIZE": 0, "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
        }
    })";

    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::UniqueDimCompileInfo compile_info;

    std::string op_type("UniqueDim");
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&y_shape, &idx_shape, &count_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"sorted", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"return_inverse", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"return_counts", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling_context->GetTilingKey(), 1);

    // dlog_setlevel((0, 3, 0));
}
