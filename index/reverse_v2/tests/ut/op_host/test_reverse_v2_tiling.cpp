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
 * \file test_reverse_v2_tiling.cpp
 * \brief tiling UT for reverse_v2
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "graph/graph.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/reverse_v2_tiling_arch35.h"
#include "../../../../op_host/arch35/reverse_v2_tiling.h"

using namespace std;
using namespace ge;

class ReverseV2TilingTest : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "ReverseV2TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ReverseV2TilingTest TearDown" << std::endl;
    }
};

template <typename T>
static string TilingDataToStr(void *buf, size_t size)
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

template <typename T>
static void SetAxisConstInput(size_t const_index, ge::DataType dtype,
                              const vector<T>& axis_data,
                              std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> &const_tensors)
{
    int64_t data_size = static_cast<int64_t>(axis_data.size());
    std::unique_ptr<uint8_t[]> input_tensor_holder(
        new uint8_t[sizeof(gert::Tensor) + sizeof(T) * data_size]);
    auto input_tensor = reinterpret_cast<gert::Tensor *>(input_tensor_holder.get());
    gert::Tensor tensor({{data_size}, {data_size}},
                        {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                        gert::kFollowing,
                        dtype,
                        nullptr);
    std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T *>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = axis_data[i];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
    const_tensors.push_back(std::move(pair));
}

struct ReverseV2TilingParam {
    ge::DataType xDtype;
    ge::DataType axisDtype;
    gert::StorageShape xShape;
    gert::StorageShape axisShape;
    uint64_t expectTilingKey;
    ge::graphStatus expectStatus = ge::GRAPH_SUCCESS;
};

static void ExecuteTestCase(const ReverseV2TilingParam& param,
                            const vector<int64_t>& axisValues)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}};
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    optiling::ReverseV2CompileInfo compileInfo;

    std::string opType("ReverseV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // Prepare axis const input
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    if (param.axisDtype == ge::DT_INT32) {
        vector<int32_t> axisData32;
        for (auto v : axisValues) {
            axisData32.push_back(static_cast<int32_t>(v));
        }
        SetAxisConstInput<int32_t>(1, param.axisDtype, axisData32, constTensors);
    } else {
        SetAxisConstInput<int64_t>(1, param.axisDtype, axisValues, constTensors);
    }

    // tilingFunc simulate
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    ASSERT_NE(tilingData, nullptr);
    gert::StorageShape xShape = param.xShape;
    gert::StorageShape axisShape = param.axisShape;
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &axisShape})
                      .OutputShapes({&xShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, param.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, param.axisDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, param.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(constTensors)
                      .TilingData(tilingData.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), param.expectStatus);
    if (param.expectStatus == ge::GRAPH_FAILED) {
        return;
    }
    auto tilingKey = tilingContext->GetTilingKey();
    ASSERT_EQ(tilingKey, param.expectTilingKey);
}

// SIMT 2D, dim0 reversed, FLOAT, tiling key = 2101
TEST_F(ReverseV2TilingTest, test_simt_2d_reversed_dim0_float)
{
    ReverseV2TilingParam param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{3, 5}, {3, 5}};
    param.axisShape = {{1}, {1}};
    param.expectTilingKey = 2101;
    ExecuteTestCase(param, {0});
}

// SIMT 2D, dim0 not reversed, FLOAT16, tiling key = 2011
TEST_F(ReverseV2TilingTest, test_simt_2d_not_reversed_dim0_float16)
{
    ReverseV2TilingParam param;
    param.xDtype = ge::DT_FLOAT16;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{3, 5}, {3, 5}};
    param.axisShape = {{1}, {1}};
    param.expectTilingKey = 2011;
    ExecuteTestCase(param, {1});
}

// SIMT 3D, dim0 reversed, INT32, tiling key = 3101
TEST_F(ReverseV2TilingTest, test_simt_3d_reversed_dim0_int32)
{
    ReverseV2TilingParam param;
    param.xDtype = ge::DT_INT32;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{2, 3, 4}, {2, 3, 4}};
    param.axisShape = {{2}, {2}};
    param.expectTilingKey = 3101;
    ExecuteTestCase(param, {0, 1});
}

// SIMT 3D, dim0 not reversed, INT64, tiling key = 3011
TEST_F(ReverseV2TilingTest, test_simt_3d_not_reversed_dim0_int64)
{
    ReverseV2TilingParam param;
    param.xDtype = ge::DT_INT64;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{2, 3, 4}, {2, 3, 4}};
    param.axisShape = {{1}, {1}};
    param.expectTilingKey = 3011;
    ExecuteTestCase(param, {1});
}

// SIMT 4D, dim0 reversed, INT8, tiling key = 4101
TEST_F(ReverseV2TilingTest, test_simt_4d_reversed_dim0_int8)
{
    ReverseV2TilingParam param;
    param.xDtype = ge::DT_INT8;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    param.axisShape = {{2}, {2}};
    param.expectTilingKey = 4101;
    ExecuteTestCase(param, {0, 2});
}

// SIMT 4D, dim0 not reversed, BF16, tiling key = 4011
TEST_F(ReverseV2TilingTest, test_simt_4d_not_reversed_dim0_bf16)
{
    ReverseV2TilingParam param;
    param.xDtype = ge::DT_BF16;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    param.axisShape = {{1}, {1}};
    param.expectTilingKey = 4011;
    ExecuteTestCase(param, {2});
}

// SIMT 1D, dim0 reversed, INT16, tiling key = 1101
TEST_F(ReverseV2TilingTest, test_simt_1d_reversed_dim0_int16)
{
    ReverseV2TilingParam param;
    param.xDtype = ge::DT_INT16;
    param.axisDtype = ge::DT_INT32;
    param.xShape = {{10}, {10}};
    param.axisShape = {{1}, {1}};
    param.expectTilingKey = 1101;
    ExecuteTestCase(param, {0});
}

// SIMD: 3D, dim0 reversed, last dim not reversed, FLOAT16
// last_dim_size * dtypeSize = 128 * 2 = 256 >= 128, dim0 reversed -> SIMD, tiling key = 10001
TEST_F(ReverseV2TilingTest, test_simd_3d_reversed_dim0_float16)
{
    ReverseV2TilingParam param;
    param.xDtype = ge::DT_FLOAT16;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{2, 64, 128}, {2, 64, 128}};
    param.axisShape = {{1}, {1}};
    param.expectTilingKey = 10001;
    ExecuteTestCase(param, {0});
}

// TensorMove: reversed dim size = 1, INT8, tiling key = 1000
TEST_F(ReverseV2TilingTest, test_tensor_move_int8)
{
    ReverseV2TilingParam param;
    param.xDtype = ge::DT_INT8;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{1, 5}, {1, 5}};
    param.axisShape = {{1}, {1}};
    param.expectTilingKey = 1000;
    ExecuteTestCase(param, {0});
}

// TensorMove: reversed dim size = 1, INT16, tiling key = 2000
TEST_F(ReverseV2TilingTest, test_tensor_move_int16)
{
    ReverseV2TilingParam param;
    param.xDtype = ge::DT_INT16;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{1, 5}, {1, 5}};
    param.axisShape = {{1}, {1}};
    param.expectTilingKey = 2000;
    ExecuteTestCase(param, {0});
}

// TensorMove: reversed dim size = 1, FLOAT, tiling key = 4000
TEST_F(ReverseV2TilingTest, test_tensor_move_float)
{
    ReverseV2TilingParam param;
    param.xDtype = ge::DT_FLOAT;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{1, 5}, {1, 5}};
    param.axisShape = {{1}, {1}};
    param.expectTilingKey = 4000;
    ExecuteTestCase(param, {0});
}

// TensorMove: reversed dim size = 1, INT64, tiling key = 8000
TEST_F(ReverseV2TilingTest, test_tensor_move_int64)
{
    ReverseV2TilingParam param;
    param.xDtype = ge::DT_INT64;
    param.axisDtype = ge::DT_INT64;
    param.xShape = {{1, 5}, {1, 5}};
    param.axisShape = {{1}, {1}};
    param.expectTilingKey = 8000;
    ExecuteTestCase(param, {0});
}