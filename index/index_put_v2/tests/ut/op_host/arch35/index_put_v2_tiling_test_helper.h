#pragma once
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_index_put_v2_tiling.cpp
 * \brief
 */
#include <iostream>
#include <fstream>
#include <cstring>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../../index/op_host/arch35/index_tiling.h"
#include "../../../../op_host/arch35/index_put_v2_simd_tiling.h"
#include "any_value.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class IndexPutV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "IndexPutV2Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "IndexPutV2Tiling TearDown" << std::endl; }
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

namespace {
constexpr uint64_t SIMD_TILING_KEY = 131072;
constexpr uint64_t SIMD_ACCUMULATE_TILING_KEY = 655360;
constexpr size_t EXPECTED_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr int32_t DEFAULT_CORE_NUM = 64;
constexpr uint64_t DEFAULT_UB_SIZE = 196608;
constexpr const char* DEFAULT_COMPILE_INFO = R"({
    "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
    }
})";

struct SimdTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = std::numeric_limits<uint64_t>::max();
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    bool hasTilingData = false;
    IndexPutV2::IndexPutV2SimdTilingData tilingData{};
};

template <typename Tiling = optiling::IndexPutV2SimdTiling>
SimdTilingResult RunSimdTiling(std::initializer_list<int64_t> xDims, std::initializer_list<int64_t> valueDims,
                               const std::vector<int64_t>& indexedSizes, int64_t indexLength, ge::DataType valueDtype,
                               bool accumulate, bool provideTilingData = true, bool useRegisteredEntry = false,
                               bool provideCompileInfo = true, uint32_t npuArch = 0,
                               ge::DataType indicesDtype = ge::DT_INT64)
{
    SimdTilingResult result;
    optiling::IndexCompileInfo compileInfo{};
    compileInfo.core_num = DEFAULT_CORE_NUM;
    compileInfo.ubSize = DEFAULT_UB_SIZE;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(DEFAULT_COMPILE_INFO, socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    auto rawTilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    if (rawTilingData == nullptr || workspace == nullptr) {
        return result;
    }

    gert::StorageShape x(xDims, xDims);
    gert::StorageShape value(valueDims, valueDims);
    gert::StorageShape indexedSizesShape({static_cast<int64_t>(indexedSizes.size())},
                                         {static_cast<int64_t>(indexedSizes.size())});
    gert::StorageShape indexedStridesShape({static_cast<int64_t>(indexedSizes.size())},
                                           {static_cast<int64_t>(indexedSizes.size())});
    gert::StorageShape indices({indexLength}, {indexLength});
    gert::StorageShape y(xDims, xDims);

    std::vector<int64_t> mutableIndexedSizes = indexedSizes;
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    SetConstInput(2, ge::DT_INT64, mutableIndexedSizes.data(), static_cast<int64_t>(mutableIndexedSizes.size()),
                  constTensors);

    gert::TilingContextFaker faker;
    faker.SetOpType("IndexPutV2")
        .NodeIoNum(5, 1)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x, &value, &indexedSizesShape, &indexedStridesShape, &indices})
        .OutputShapes({&y})
        .NodeInputTd(0, valueDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, valueDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, valueDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"accumulate", Ops::NN::AnyValue::CreateFrom<bool>(accumulate)}})
        .ConstInput(constTensors)
        .TilingData(provideTilingData ? rawTilingData.get() : nullptr)
        .Workspace(workspace)
        .CompileInfo(provideCompileInfo ? &compileInfo : nullptr)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo));
    auto holder = faker.Build();
    auto context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return result;
    }
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    if (npuArch != 0) {
        std::map<std::string, std::string> version = {{"NpuArch", std::to_string(npuArch)}};
        context->GetPlatformInfo()->SetPlatformRes("version", version);
    }

    if (useRegisteredEntry) {
        auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexPutV2");
        if (opImpl == nullptr || opImpl->tiling == nullptr) {
            return result;
        }
        result.status = opImpl->tiling(context);
    } else {
        Tiling tiling(context);
        result.status = tiling.DoTiling();
    }
    if (result.status != ge::GRAPH_SUCCESS) {
        return result;
    }

    result.tilingKey = context->GetTilingKey();
    result.blockDim = context->GetBlockDim();
    auto workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes != nullptr) {
        result.workspaceSize = workspaceSizes[0];
    }
    auto raw = context->GetRawTilingData();
    if (raw != nullptr && raw->GetData() != nullptr &&
        raw->GetDataSize() >= sizeof(IndexPutV2::IndexPutV2SimdTilingData)) {
        result.tilingData = *reinterpret_cast<const IndexPutV2::IndexPutV2SimdTilingData*>(raw->GetData());
        result.hasTilingData = true;
    }
    return result;
}

struct PlatformResources {
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
};

ge::graphStatus RunTilingParse(const string& compileInfoString, optiling::IndexCompileInfo* compileInfo)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexPutV2");
    if (opImpl == nullptr || opImpl->tiling_parse == nullptr) {
        return ge::GRAPH_FAILED;
    }

    PlatformResources resources;
    GetPlatFormInfos(compileInfoString.c_str(), resources.socInfos, resources.aicoreSpec, resources.intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    auto holder = gert::KernelRunContextFaker()
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                      .Outputs({compileInfo})
                      .Build();
    auto parseContext = holder.GetContext<gert::TilingParseContext>();
    if (parseContext == nullptr || parseContext->GetPlatformInfo() == nullptr ||
        !parseContext->GetPlatformInfo()->Init()) {
        return ge::GRAPH_FAILED;
    }
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", resources.socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", resources.aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", resources.intrinsics);
    return opImpl->tiling_parse(holder.GetContext<gert::KernelContext>());
}

string MakeCompileInfoString(int32_t coreNum, uint64_t ubSize)
{
    return "{\"hardware_info\":{\"BT_SIZE\":0,\"load3d_constraints\":\"1\","
           "\"Intrinsic_fix_pipe_l0c2out\":false,\"Intrinsic_data_move_l12ub\":true,"
           "\"Intrinsic_data_move_l0c2ub\":true,\"Intrinsic_data_move_out2l1_nd2nz\":false,"
           "\"UB_SIZE\":" +
           std::to_string(ubSize) +
           ",\"L2_SIZE\":33554432,\"L1_SIZE\":524288,\"L0A_SIZE\":65536,\"L0B_SIZE\":65536,"
           "\"L0C_SIZE\":131072,\"CORE_NUM\":" +
           std::to_string(coreNum) + "}}";
}
} // namespace
