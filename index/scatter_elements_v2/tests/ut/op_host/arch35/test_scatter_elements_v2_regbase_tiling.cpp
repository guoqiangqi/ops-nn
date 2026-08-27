/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_scatter_elements_v2_tiling.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../../../op_host/arch35/scatter_elements_v2_asc_tiling.h"
#include "../../../../op_host/arch35/scatter_elements_v2_base_tiling.h"

using namespace std;
using namespace ge;

class ScatterElementsV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterElementsV2Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterElementsV2Tiling TearDown" << std::endl; }
};

struct ScatterElementsV2AscTilingRawData {
    uint64_t dataStride[optiling::TILING_ARRAY_LEN];
    uint64_t indicesStride[optiling::TILING_ARRAY_LEN];
    uint64_t updatesStride[optiling::TILING_ARRAY_LEN];
    int64_t loopLength;
    int64_t allAxis;
    int64_t dataAxis;
    int64_t updatesAxis;
    int64_t preAxis;
    int64_t midAxis;
    int64_t afterAxis;
    int64_t indicesUsedCoreNum;
    int64_t indicesNormBlockData;
    int64_t indicesTailBlockData;
    int64_t baseS;
    int64_t baseA;
    int64_t isDeterministic;
    int16_t rank;
    int16_t dim;
    uint32_t sortSharedBufSize;
};

static_assert(sizeof(ScatterElementsV2AscTilingRawData) == 280,
              "raw tiling view must match ScatterElementsV2AscTilingData serialization");

struct ScatterElementsV2TilingResult {
    int64_t baseS = 0;
    int64_t baseA = 0;
    uint32_t sortSharedBufSize = 0;
    uint32_t localMemorySize = 0;
};

constexpr int64_t ASCEND_950_UB_BLOCK_SIZE = 32;
constexpr int64_t DETERMINISTIC_SORT_UB_SIZE = 114048;
constexpr uint32_t DETERMINISTIC_LOCAL_MEMORY_SIZE = 114688;
constexpr uint32_t NON_DETERMINISTIC_LOCAL_MEMORY_SIZE = 65536 + 640;
constexpr int64_t SORT_ELEMENT_ALIGN = 32;
constexpr int64_t SORT_RADIX_FIXED_TMP_SIZE = 512;
constexpr int64_t SORT_RADIX_BASE_TMP_BYTES_PER_ELEMENT = 7;

static int64_t AlignUb(int64_t size)
{
    return (size + ASCEND_950_UB_BLOCK_SIZE - 1) / ASCEND_950_UB_BLOCK_SIZE * ASCEND_950_UB_BLOCK_SIZE;
}

static uint32_t GetSortTmpSize(int64_t sortDim, ge::DataType indicesDtype)
{
    int64_t indicesTypeSize = ge::GetSizeByDataType(indicesDtype);
    int64_t alignedSortDim = (sortDim + SORT_ELEMENT_ALIGN - 1) / SORT_ELEMENT_ALIGN * SORT_ELEMENT_ALIGN;
    return static_cast<uint32_t>(
        alignedSortDim * (SORT_RADIX_BASE_TMP_BYTES_PER_ELEMENT + indicesTypeSize + sizeof(uint32_t)) +
        SORT_RADIX_FIXED_TMP_SIZE);
}

static int64_t GetSortTileBufferSize(int64_t sortDim, int64_t indicesTypeSize, uint32_t sortTmpSize)
{
    return AlignUb(sortDim * indicesTypeSize) * 2 + AlignUb(sortDim * indicesTypeSize) +
           AlignUb(sortDim * static_cast<int64_t>(sizeof(uint32_t))) +
           AlignUb(static_cast<int64_t>(sortTmpSize));
}

static string to_string(const std::stringstream& tiling_data)
{
    auto data = tiling_data.str();
    string result;
    int32_t tmp = 0;
    for (size_t i = 0; i < data.length(); i += sizeof(int32_t)) {
        memcpy(&tmp, data.c_str() + i, sizeof(tmp));
        result += std::to_string(tmp);
        result += " ";
    }

    return result;
}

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

static void ExecuteTestCase(ge::DataType data_dtype, ge::DataType indices_dtype, ge::DataType updates_dtype,
                            gert::StorageShape data_shape, gert::StorageShape indices_shape,
                            gert::StorageShape updates_shape, int64_t axis, string reduction, uint64_t tilingKeyValue,
                            string expectTilingData, int32_t deterministic, ge::graphStatus status = ge::GRAPH_SUCCESS,
                            ScatterElementsV2TilingResult* result = nullptr)
{
    auto* ascendc_platform = platform_ascendc::PlatformAscendCManager::GetInstance("Ascend950PR_9589");
    ASSERT_NE(ascendc_platform, nullptr);
    ASSERT_EQ(ascendc_platform->GetCurNpuArch(), NpuArch::DAV_3510);

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::ScatterElementsV2CompileInfoArch35 compile_info;

    std::string op_type("ScatterElementsV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platform_info)})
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&data_shape, &indices_shape, &updates_shape})
                      .OutputShapes({&data_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, data_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, updates_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, data_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic))
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(axis)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<string>(reduction)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), status);
    if (status == ge::GRAPH_FAILED) {
        return;
    }
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    auto block_dim = tiling_context->GetBlockDim();
    auto raw_tiling_data = tiling_context->GetRawTilingData();
    auto tiling_data_result = to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize());
    ASSERT_EQ(tiling_key, tilingKeyValue);
    if (!expectTilingData.empty()) {
        EXPECT_EQ(tiling_data_result, expectTilingData);
    }
    if (result != nullptr) {
        auto tilingData = reinterpret_cast<const ScatterElementsV2AscTilingRawData*>(raw_tiling_data->GetData());
        result->baseS = tilingData->baseS;
        result->baseA = tilingData->baseA;
        result->sortSharedBufSize = tilingData->sortSharedBufSize;
        result->localMemorySize = tiling_context->GetLocalMemorySize();
    }
}

TEST_F(ScatterElementsV2Tiling, test_determ_none_prefers_full_s_and_uses_available_local_memory)
{
    gert::StorageShape shape = {{128}, {128}};
    ScatterElementsV2TilingResult result;

    ExecuteTestCase(ge::DT_BF16, ge::DT_INT32, ge::DT_BF16, shape, shape, shape, 0, "none", 1000002, "", 1,
                    ge::GRAPH_SUCCESS, &result);

    EXPECT_EQ(result.baseS, 128);
    EXPECT_EQ(result.baseA, 1);
    EXPECT_EQ(result.sortSharedBufSize, 2432U);
    EXPECT_EQ(result.localMemorySize, DETERMINISTIC_LOCAL_MEMORY_SIZE);
}


TEST_F(ScatterElementsV2Tiling, test_non_determ_keeps_64k_main_ub_budget)
{
    gert::StorageShape shape = {{128}, {128}};
    ScatterElementsV2TilingResult result;

    ExecuteTestCase(ge::DT_BF16, ge::DT_INT32, ge::DT_BF16, shape, shape, shape, 0, "none", 1000002, "", 0,
                    ge::GRAPH_SUCCESS, &result);

    EXPECT_EQ(result.baseS, 1);
    EXPECT_EQ(result.sortSharedBufSize, 0U);
    EXPECT_EQ(result.localMemorySize, NON_DETERMINISTIC_LOCAL_MEMORY_SIZE);
}

TEST_F(ScatterElementsV2Tiling, test_determ_add_bfloat16_prefers_full_s)
{
    gert::StorageShape shape = {{128}, {128}};
    ScatterElementsV2TilingResult result;

    ExecuteTestCase(ge::DT_BF16, ge::DT_INT32, ge::DT_BF16, shape, shape, shape, 0, "add", 1000127, "", 1,
                    ge::GRAPH_SUCCESS, &result);

    EXPECT_EQ(result.baseS, 128);
    EXPECT_EQ(result.baseA, 1);
    EXPECT_GT(result.sortSharedBufSize, 0U);
    EXPECT_EQ(result.localMemorySize, DETERMINISTIC_LOCAL_MEMORY_SIZE);
}

TEST_F(ScatterElementsV2Tiling, test_determ_none_int64_indices_prefers_full_s)
{
    gert::StorageShape shape = {{128}, {128}};
    ScatterElementsV2TilingResult result;

    ExecuteTestCase(ge::DT_BF16, ge::DT_INT64, ge::DT_BF16, shape, shape, shape, 0, "none", 1001002, "", 1,
                    ge::GRAPH_SUCCESS, &result);

    EXPECT_EQ(result.baseS, 128);
    EXPECT_EQ(result.baseA, 1);
    EXPECT_EQ(result.sortSharedBufSize, 2944U);
}

TEST_F(ScatterElementsV2Tiling, test_determ_add_prefers_full_s_for_as_sa_asa_patterns)
{
    {
        gert::StorageShape shape = {{128, 8}, {128, 8}};
        ScatterElementsV2TilingResult result;
        ExecuteTestCase(ge::DT_BF16, ge::DT_INT32, ge::DT_BF16, shape, shape, shape, 0, "add", 1000127, "", 1,
                        ge::GRAPH_SUCCESS, &result);
        EXPECT_EQ(result.baseS, 128);
        EXPECT_EQ(result.baseA, 4);
    }

    {
        gert::StorageShape shape = {{8, 128}, {8, 128}};
        ScatterElementsV2TilingResult result;
        ExecuteTestCase(ge::DT_BF16, ge::DT_INT32, ge::DT_BF16, shape, shape, shape, 1, "add", 1000127, "", 1,
                        ge::GRAPH_SUCCESS, &result);
        EXPECT_EQ(result.baseS, 128);
        EXPECT_EQ(result.baseA, 4);
    }

    {
        gert::StorageShape shape = {{4, 128, 8}, {4, 128, 8}};
        ScatterElementsV2TilingResult result;
        ExecuteTestCase(ge::DT_BF16, ge::DT_INT32, ge::DT_BF16, shape, shape, shape, 1, "add", 1000127, "", 1,
                        ge::GRAPH_SUCCESS, &result);
        EXPECT_EQ(result.baseS, 128);
        EXPECT_EQ(result.baseA, 4);
    }
}

TEST_F(ScatterElementsV2Tiling, test_determ_base_s_stops_at_sort_ub_capacity)
{
    gert::StorageShape shape = {{64, 20000}, {64, 20000}};
    ScatterElementsV2TilingResult result;

    ExecuteTestCase(ge::DT_BF16, ge::DT_INT32, ge::DT_BF16, shape, shape, shape, 1, "add", 1000127, "", 1,
                    ge::GRAPH_SUCCESS, &result);

    ASSERT_GT(result.baseS, 64);
    ASSERT_LT(result.baseS, 20000);
    ASSERT_EQ(result.baseA, 1);

    int64_t sortDim = result.baseS * result.baseA;
    EXPECT_LE(GetSortTileBufferSize(sortDim, sizeof(int32_t), result.sortSharedBufSize),
              DETERMINISTIC_SORT_UB_SIZE);

    int64_t nextSortDim = sortDim + 1;
    uint32_t nextSortTmpSize = GetSortTmpSize(nextSortDim, ge::DT_INT32);
    EXPECT_GT(GetSortTileBufferSize(nextSortDim, sizeof(int32_t), nextSortTmpSize),
              DETERMINISTIC_SORT_UB_SIZE);
}
TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_int8_int64_dim1)
{
    gert::StorageShape shape1 = {{10}, {10}};
    gert::StorageShape shape2 = {{10}, {10}};
    gert::StorageShape shape3 = {{10}, {10}};
    string expectTilingData = "1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 65536 10 10 10 1 1 1 0 0 0 1 1 0 1 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 ";
    uint64_t tilingKeyValue = 1001001;

    ExecuteTestCase(ge::DT_INT8, ge::DT_INT64, ge::DT_INT8, shape1, shape2, shape3, 0, "none", tilingKeyValue,
                    expectTilingData, 0);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_int8_int64_dim1_determ)
{
    gert::StorageShape shape1 = {{10}, {10}};
    gert::StorageShape shape2 = {{10}, {10}};
    gert::StorageShape shape3 = {{10}, {10}};
    ScatterElementsV2TilingResult result;
    uint64_t tilingKeyValue = 1001001;

    ExecuteTestCase(ge::DT_INT8, ge::DT_INT64, ge::DT_INT8, shape1, shape2, shape3, 0, "none", tilingKeyValue, "", 1,
                    ge::GRAPH_SUCCESS, &result);

    EXPECT_EQ(result.baseS, 10);
    EXPECT_EQ(result.baseA, 1);
    EXPECT_GT(result.sortSharedBufSize, 0U);
    EXPECT_EQ(result.localMemorySize, DETERMINISTIC_LOCAL_MEMORY_SIZE);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_int32_int64_dim2)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{2, 3}, {2, 3}};
    gert::StorageShape shape3 = {{2, 5}, {2, 5}};
    string expectTilingData = "5 1 1 1 1 1 1 3 1 1 1 1 1 1 5 1 1 1 1 1 1 16384 6 15 10 1 1 1 0 0 0 1 1 0 65538 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 ";
    uint64_t tilingKeyValue = 1001004;

    ExecuteTestCase(ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, shape1, shape2, shape3, 1, "none", tilingKeyValue,
                    expectTilingData, 0);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_bfloat16_int32_dim2)
{
    gert::StorageShape shape1 = {{10, 38, 26}, {10, 38, 26}};
    gert::StorageShape shape2 = {{10, 18, 26}, {10, 18, 26}};
    gert::StorageShape shape3 = {{10, 28, 96}, {10, 28, 96}};
    string expectTilingData = "988 26 1 1 1 1 1 468 26 1 1 1 1 1 2688 96 1 1 1 1 1 32768 4680 9880 26880 1 1 1 0 0 0 1 "
                              "1 0 131075 0 0 0 0 0 0 0 0 0 0 0 0 ";
    uint64_t tilingKeyValue = 1000002;

    ExecuteTestCase(ge::DT_BF16, ge::DT_INT32, ge::DT_BF16, shape1, shape2, shape3, 2, "none", tilingKeyValue,
                    expectTilingData, 0);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_bool_int32_dim4)
{
    gert::StorageShape shape1 = {{10, 2, 38, 26}, {10, 2, 38, 26}};
    gert::StorageShape shape2 = {{10, 2, 18, 26}, {10, 2, 18, 26}};
    gert::StorageShape shape3 = {{10, 2, 28, 96}, {10, 2, 28, 96}};
    string expectTilingData = "1976 988 26 1 1 1 1 936 468 26 1 1 1 1 5376 2688 96 1 1 1 1 65536 9360 19760 53760 1 1 "
                              "1 0 0 0 1 1 0 196612 0 0 0 0 0 0 0 0 0 0 0 0 ";
    uint64_t tilingKeyValue = 1000001;

    ExecuteTestCase(ge::DT_BOOL, ge::DT_INT32, ge::DT_BOOL, shape1, shape2, shape3, 3, "none", tilingKeyValue,
                    expectTilingData, 0);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_int64_int32_dim4)
{
    gert::StorageShape shape1 = {{10, 2, 18, 26}, {10, 2, 18, 26}};
    gert::StorageShape shape2 = {{10, 2, 18, 26}, {10, 2, 18, 26}};
    gert::StorageShape shape3 = {{10, 2, 18, 26}, {10, 2, 18, 26}};
    string expectTilingData = "936 468 26 1 1 1 1 936 468 26 1 1 1 1 936 468 26 1 1 1 1 8192 9360 9360 9360 1 1 1 0 0 "
                              "0 1 1 0 131076 0 0 0 0 0 0 0 0 0 0 0 0 ";
    uint64_t tilingKeyValue = 1000008;

    ExecuteTestCase(ge::DT_INT64, ge::DT_INT32, ge::DT_INT64, shape1, shape2, shape3, 2, "none", tilingKeyValue,
                    expectTilingData, 0);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_float_int64_dim5)
{
    gert::StorageShape shape1 = {{10, 2, 18, 26, 5}, {10, 2, 18, 26, 5}};
    gert::StorageShape shape2 = {{10, 2, 18, 26, 5}, {10, 2, 18, 26, 5}};
    gert::StorageShape shape3 = {{10, 2, 18, 26, 5}, {10, 2, 18, 26, 5}};
    string expectTilingData = "4680 1 1 1 1 1 1 4680 1 1 1 1 1 1 4680 1 1 1 1 1 1 16384 46800 46800 46800 1 1 1 0 0 0 "
                              "1 1 0 2 0 0 0 0 0 0 0 0 0 0 0 0 ";
    uint64_t tilingKeyValue = 1001100;

    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, shape1, shape2, shape3, 0, "add", tilingKeyValue,
                    expectTilingData, 0);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_float_int64_dim5_determ)
{
    gert::StorageShape shape1 = {{10, 2, 18, 26, 5}, {10, 2, 18, 26, 5}};
    gert::StorageShape shape2 = {{10, 2, 18, 26, 5}, {10, 2, 18, 26, 5}};
    gert::StorageShape shape3 = {{10, 2, 18, 26, 5}, {10, 2, 18, 26, 5}};
    ScatterElementsV2TilingResult result;
    uint64_t tilingKeyValue = 1001100;

    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, shape1, shape2, shape3, 0, "add", tilingKeyValue, "", 1,
                    ge::GRAPH_SUCCESS, &result);

    EXPECT_EQ(result.baseS, 10);
    EXPECT_EQ(result.baseA, 74);
    EXPECT_GT(result.sortSharedBufSize, 0U);
    EXPECT_EQ(result.localMemorySize, DETERMINISTIC_LOCAL_MEMORY_SIZE);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_int16_int32_dim6)
{
    gert::StorageShape shape1 = {{2, 2, 8, 16, 5, 3}, {2, 2, 8, 16, 5, 3}};
    gert::StorageShape shape2 = {{2, 2, 8, 9, 5, 3}, {2, 2, 8, 9, 5, 3}};
    gert::StorageShape shape3 = {{2, 2, 8, 19, 5, 3}, {2, 2, 8, 19, 5, 3}};
    string expectTilingData = "3840 1920 240 15 1 1 1 2160 1080 135 15 1 1 1 4560 2280 285 15 1 1 1 8192 4320 7680 "
                              "9120 1 1 1 0 0 0 1 1 0 131077 0 0 0 0 0 0 0 0 0 0 0 0 ";
    uint64_t tilingKeyValue = 1000106;

    ExecuteTestCase(ge::DT_INT16, ge::DT_INT32, ge::DT_INT16, shape1, shape2, shape3, 2, "add", tilingKeyValue,
                    expectTilingData, 0);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_int16_int32_dim6_determ)
{
    gert::StorageShape shape1 = {{2, 2, 8, 16, 5, 3}, {2, 2, 8, 16, 5, 3}};
    gert::StorageShape shape2 = {{2, 2, 8, 9, 5, 3}, {2, 2, 8, 9, 5, 3}};
    gert::StorageShape shape3 = {{2, 2, 8, 19, 5, 3}, {2, 2, 8, 19, 5, 3}};
    string expectTilingData = "3840 1920 240 15 1 1 1 2160 1080 135 15 1 1 1 4560 2280 285 15 1 1 1 8192 4320 7680 "
                              "9120 4 8 135 9 15 15 8 60 0 33122787917829 0 0 0 0 0 0 0 0 0 0 0 0 ";
    uint64_t tilingKeyValue = 1000106;

    ExecuteTestCase(ge::DT_INT16, ge::DT_INT32, ge::DT_INT16, shape1, shape2, shape3, 2, "add", tilingKeyValue,
                    expectTilingData, 1);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_bool_int64_dim2)
{
    gert::StorageShape shape1 = {{2, 2, 8, 16, 5, 3}, {2, 2, 8, 16, 5, 3}};
    gert::StorageShape shape2 = {{2, 2, 8, 9, 5, 3}, {2, 2, 8, 9, 5, 3}};
    gert::StorageShape shape3 = {{2, 2, 8, 19, 5, 3}, {2, 2, 8, 19, 5, 3}};
    string expectTilingData = "3840 1920 240 15 1 1 1 2160 1080 135 15 1 1 1 4560 2280 285 15 1 1 1 16384 4320 7680 "
                              "9120 1 1 1 0 0 0 1 1 0 131077 0 0 0 0 0 0 0 0 0 0 0 0 ";
    uint64_t tilingKeyValue = 1001112;

    ExecuteTestCase(ge::DT_BOOL, ge::DT_INT64, ge::DT_BOOL, shape1, shape2, shape3, 2, "add", tilingKeyValue,
                    expectTilingData, 0);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_uint8_int64_dim7)
{
    gert::StorageShape shape1 = {{1, 3, 8, 16, 5, 3, 4}, {1, 3, 8, 16, 5, 3, 4}};
    gert::StorageShape shape2 = {{1, 3, 8, 16, 5, 3, 4}, {1, 3, 8, 16, 5, 3, 4}};
    gert::StorageShape shape3 = {{1, 3, 8, 16, 5, 3, 4}, {1, 3, 8, 16, 5, 3, 4}};
    string expectTilingData = "23040 7680 960 60 1 1 1 23040 7680 960 60 1 1 1 23040 7680 960 60 1 1 1 65536 23040 "
                              "23040 23040 1 1 1 0 0 0 1 1 0 196613 0 0 0 0 0 0 0 0 0 0 0 0 ";
    uint64_t tilingKeyValue = 1001204;

    ExecuteTestCase(ge::DT_UINT8, ge::DT_INT64, ge::DT_UINT8, shape1, shape2, shape3, 3, "mul", tilingKeyValue,
                    expectTilingData, 0);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_uint8_int64_dim7_determ)
{
    gert::StorageShape shape1 = {{1, 3, 8, 16, 5, 3, 4}, {1, 3, 8, 16, 5, 3, 4}};
    gert::StorageShape shape2 = {{1, 3, 8, 16, 5, 3, 4}, {1, 3, 8, 16, 5, 3, 4}};
    gert::StorageShape shape3 = {{1, 3, 8, 16, 5, 3, 4}, {1, 3, 8, 16, 5, 3, 4}};
    string expectTilingData = "23040 7680 960 60 1 1 1 23040 7680 960 60 1 1 1 23040 7680 960 60 1 1 1 65536 23040 "
                              "23040 23040 1 1 1 0 0 0 1 1 0 196613 0 0 0 0 0 0 0 0 0 0 0 0 ";
    uint64_t tilingKeyValue = 1001204;

    ExecuteTestCase(ge::DT_UINT8, ge::DT_INT64, ge::DT_UINT8, shape1, shape2, shape3, 3, "mul", tilingKeyValue,
                    expectTilingData, 1);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_float16_int32_dim8)
{
    gert::StorageShape shape1 = {{4, 3, 6, 5, 1, 5, 3, 4}, {4, 3, 6, 5, 1, 5, 3, 4}};
    gert::StorageShape shape2 = {{4, 3, 6, 5, 1, 5, 3, 4}, {4, 3, 6, 5, 1, 5, 3, 4}};
    gert::StorageShape shape3 = {{4, 3, 6, 5, 1, 5, 3, 4}, {4, 3, 6, 5, 1, 5, 3, 4}};
    string expectTilingData = "5400 1800 300 60 60 12 4 5400 1800 300 60 60 12 4 5400 1800 300 60 60 12 4 32768 21600 "
                              "21600 21600 1 1 1 0 0 0 1 1 0 393224 0 0 0 0 0 0 0 0 0 0 0 0 ";
    uint64_t tilingKeyValue = 1000201;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, ge::DT_FLOAT16, shape1, shape2, shape3, 6, "mul", tilingKeyValue,
                    expectTilingData, 0);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_dim_invalid)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{2, 3}, {2, 3}};
    gert::StorageShape shape3 = {{2, 5}, {2, 5}};
    string expectTilingData = "5 1 1 1 1 1 1 3 1 1 1 1 1 1 5 1 1 1 1 1 1 114688 6 15 10 2 1 1 1 0 0 0 1 1 0 2";
    uint64_t tilingKeyValue = 1001004;

    ExecuteTestCase(ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, shape1, shape2, shape3, 2, "none", tilingKeyValue,
                    expectTilingData, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_indices_data_dim_not_same)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{2, 3, 1}, {2, 3, 1}};
    gert::StorageShape shape3 = {{2, 5}, {2, 5}};
    string expectTilingData = "5 1 1 1 1 1 1 3 1 1 1 1 1 1 5 1 1 1 1 1 1 114688 6 15 10 2 1 1 1 0 0 0 1 1 0 0";
    uint64_t tilingKeyValue = 1001004;

    ExecuteTestCase(ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, shape1, shape2, shape3, 0, "none", tilingKeyValue,
                    expectTilingData, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_indices_updates_dim_not_same)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{2, 3}, {2, 3}};
    gert::StorageShape shape3 = {{2, 5, 1}, {2, 5, 1}};
    string expectTilingData = "5 1 1 1 1 1 1 3 1 1 1 1 1 1 5 1 1 1 1 1 1 114688 6 15 10 2 1 1 1 0 0 0 1 1 0 0";
    uint64_t tilingKeyValue = 1001004;

    ExecuteTestCase(ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, shape1, shape2, shape3, 0, "none", tilingKeyValue,
                    expectTilingData, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_indices_updates_shape_invalid)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{2, 3}, {2, 3}};
    gert::StorageShape shape3 = {{2, 2}, {2, 2}};
    string expectTilingData = "5 1 1 1 1 1 1 3 1 1 1 1 1 1 5 1 1 1 1 1 1 114688 6 15 10 2 1 1 1 0 0 0 1 1 0 0";
    uint64_t tilingKeyValue = 1001004;

    ExecuteTestCase(ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, shape1, shape2, shape3, 0, "none", tilingKeyValue,
                    expectTilingData, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_indices_data_shape_invalid)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{4, 6}, {4, 6}};
    gert::StorageShape shape3 = {{2, 5}, {2, 5}};
    string expectTilingData = "5 1 1 1 1 1 1 3 1 1 1 1 1 1 5 1 1 1 1 1 1 114688 6 15 10 2 1 1 1 0 0 0 1 1 0 0";
    uint64_t tilingKeyValue = 1001004;

    ExecuteTestCase(ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, shape1, shape2, shape3, 0, "none", tilingKeyValue,
                    expectTilingData, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_reduction_invalid)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{2, 3}, {2, 3}};
    gert::StorageShape shape3 = {{2, 5}, {2, 5}};
    string expectTilingData = "5 1 1 1 1 1 1 3 1 1 1 1 1 1 5 1 1 1 1 1 1 114688 6 15 10 2 1 1 1 0 0 0 1 1 0 0";
    uint64_t tilingKeyValue = 1001004;

    ExecuteTestCase(ge::DT_INT32, ge::DT_INT64, ge::DT_INT32, shape1, shape2, shape3, 0, "sum", tilingKeyValue,
                    expectTilingData, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_reduction_none_dtype_invalid)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{2, 3}, {2, 3}};
    gert::StorageShape shape3 = {{2, 5}, {2, 5}};
    string expectTilingData = "5 1 1 1 1 1 1 3 1 1 1 1 1 1 5 1 1 1 1 1 1 114688 6 15 10 2 1 1 1 0 0 0 1 1 0 0";
    uint64_t tilingKeyValue = 1001004;

    ExecuteTestCase(ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT32, shape1, shape2, shape3, 0, "none", tilingKeyValue,
                    expectTilingData, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_reduction_add_dtype_invalid)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{2, 3}, {2, 3}};
    gert::StorageShape shape3 = {{2, 5}, {2, 5}};
    string expectTilingData = "5 1 1 1 1 1 1 3 1 1 1 1 1 1 5 1 1 1 1 1 1 114688 6 15 10 2 1 1 1 0 0 0 1 1 0 0";
    uint64_t tilingKeyValue = 1001004;

    ExecuteTestCase(ge::DT_DOUBLE, ge::DT_INT64, ge::DT_DOUBLE, shape1, shape2, shape3, 0, "add", tilingKeyValue,
                    expectTilingData, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_reduction_mul_dtype_invalid)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{2, 3}, {2, 3}};
    gert::StorageShape shape3 = {{2, 5}, {2, 5}};
    string expectTilingData = "5 1 1 1 1 1 1 3 1 1 1 1 1 1 5 1 1 1 1 1 1 114688 6 15 10 2 1 1 1 0 0 0 1 1 0 0";
    uint64_t tilingKeyValue = 1001004;

    ExecuteTestCase(ge::DT_BOOL, ge::DT_INT64, ge::DT_BOOL, shape1, shape2, shape3, 0, "mul", tilingKeyValue,
                    expectTilingData, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_indices_dtype_invalid)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{2, 3}, {2, 3}};
    gert::StorageShape shape3 = {{2, 5}, {2, 5}};
    string expectTilingData = "5 1 1 1 1 1 1 3 1 1 1 1 1 1 5 1 1 1 1 1 1 114688 6 15 10 2 1 1 1 0 0 0 1 1 0 1";
    uint64_t tilingKeyValue = 1001004;

    ExecuteTestCase(ge::DT_INT16, ge::DT_INT16, ge::DT_INT16, shape1, shape2, shape3, 0, "none", tilingKeyValue,
                    expectTilingData, 0, ge::GRAPH_FAILED);
}

TEST_F(ScatterElementsV2Tiling, test_tiling_ascendc_indices_data_dtype_not_same)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{2, 3}, {2, 3}};
    gert::StorageShape shape3 = {{2, 5}, {2, 5}};
    string expectTilingData = "5 1 1 1 1 1 1 3 1 1 1 1 1 1 5 1 1 1 1 1 1 114688 6 15 10 2 1 1 1 0 0 0 1 1 0 1";
    uint64_t tilingKeyValue = 1001004;

    ExecuteTestCase(ge::DT_INT64, ge::DT_INT32, ge::DT_INT32, shape1, shape2, shape3, 0, "none", tilingKeyValue,
                    expectTilingData, 0, ge::GRAPH_FAILED);
}
