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
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#include "array_ops.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "conv/common/op_host/op_tiling/cube_tiling.h"

using namespace std;
using namespace ge;
using namespace gert;
using namespace optiling;

struct AvgPoolV2TilingParseInfo : CubeTilingCommonParseInfo {
    int64_t stridesH = 0;
    int64_t stridesW = 0;
};

struct AvgPoolV2TilingRuntime2TestParam {
    string caseName;
    string opType;
    string compileInfo;

    // input of op tiling
    initializer_list<int64_t> xOriginShape;
    Format xOriginFormat;
    initializer_list<int64_t> xStorageShape;
    Format xStorageFormat;
    initializer_list<int64_t> yOriginShape;
    Format yOriginFormat;
    initializer_list<int64_t> yStorageShape;
    Format yStorageFormat;

    vector<int64_t> ksize;
    vector<int64_t> strides;
    string paddingMode;
    vector<int64_t> pads;
    string dataFormat;

    bool globalPooling;
    bool ceilMode;
    bool exclusive;

    // output
    uint32_t blockDim = 0;
    uint64_t tilingKey = 0;
    string tilingData;

    bool result;
};

class AvgPoolV2TilingRunTime2 : public testing::TestWithParam<AvgPoolV2TilingRuntime2TestParam> {
protected:
    static void SetUpTestCase() { std::cout << "AvgPoolV2TilingRunTime2 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AvgPoolV2TilingRunTime2 TearDown" << std::endl; }
};

static string TilingData2Str(const gert::TilingData* tilingData)
{
    auto data = tilingData->GetData();
    string result;
    for (size_t i = 0; i < tilingData->GetDataSize(); i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tilingData->GetData())[i / sizeof(int32_t)]));
        result += " ";
    }

    return result;
}

TEST_P(AvgPoolV2TilingRunTime2, general_cases)
{
    AvgPoolV2TilingRuntime2TestParam param = GetParam();
    cout << "run case " << param.caseName << endl;

    // platform setup
    string platform_info_str = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false,
        "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true,
        "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 122880, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
        "CORE_NUM": 1}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(platform_info_str.c_str(), soc_infos, aicore_spec, intrinsics);
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // get function
    ASSERT_NE(OpImplRegistry::GetInstance().GetOpImpl(param.opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(param.opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(param.opType.c_str())->tiling_parse;

    AvgPoolV2TilingParseInfo opInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(1, 1)
                            .Inputs({const_cast<char*>(param.compileInfo.c_str())})
                            .Outputs({&opInfo})
                            .Build();
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), GRAPH_SUCCESS);

    StorageShape xShape = {param.xOriginShape, param.xStorageShape};
    StorageShape yShape = {param.yOriginShape, param.yStorageShape};
    vector<pair<string, Ops::NN::AnyValue>> attrsPairs = {
        make_pair("ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(param.ksize)),
        make_pair("strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(param.strides)),
        make_pair("padding_mode", Ops::NN::AnyValue::CreateFrom<string>(param.paddingMode)),
        make_pair("pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(param.pads)),
        make_pair("data_format", Ops::NN::AnyValue::CreateFrom<string>(param.dataFormat)),
        make_pair("global_pooling", Ops::NN::AnyValue::CreateFrom<bool>(param.globalPooling)),
        make_pair("ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(param.ceilMode)),
        make_pair("exclusive", Ops::NN::AnyValue::CreateFrom<bool>(param.exclusive)),
    };
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(16);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(param.opType)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs(attrsPairs)
                      .NodeInputTd(0, DT_FLOAT16, param.xOriginFormat, param.xStorageFormat)
                      .NodeOutputTd(0, DT_FLOAT16, param.yOriginFormat, param.yStorageFormat)
                      .CompileInfo(&opInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get()))
                      .Build();

    TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    if (param.result) {
        ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    } else {
        ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
        return;
    }

    auto tilingKey = tilingContext->GetTilingKey();
    auto blockDim = tilingContext->GetBlockDim();
    string outputTilingData = TilingData2Str(tilingContext->GetRawTilingData());
    cout << "tilingKey=" << tilingKey << " blockDim=" << blockDim << " tilingData=" << outputTilingData << endl;

    EXPECT_EQ(tilingKey, param.tilingKey);
    EXPECT_EQ(blockDim, param.blockDim);
    EXPECT_EQ(outputTilingData, param.tilingData.c_str());
}

static AvgPoolV2TilingRuntime2TestParam general_cases_params[] = {
    {// data_format="UNKNOWN" -> GetAttrsInfo fails -> GRAPH_FAILED
     "AvgPoolV2_tiling_dynamic_invalidFormat",
     "AvgPoolV2",
     R"({"_pattern": "Convolution", "push_status": 0, "tiling_type": "dynamic_tiling", "repo_seeds": {}, "repo_range": {}, "cost_range": {"10000": [1, 10, 10, 25, 10, 25]}, "block_dim": {"10000": 2}, "strides_h" : 60, "strides_w" : 60, "_vars": {"10000": ["batch_n", "fmap_h", "ho", "fmap_w", "wo"]}, "_custom_vars": {"10000": ["batch_n", "fmap_h", "ho", "fmap_w", "wo"]}})",
     {1, 32, 16, 16},
     Format::FORMAT_NCHW,
     {1, 32, 16, 16},
     Format::FORMAT_NCHW,
     {1, 32, 15, 15},
     Format::FORMAT_NCHW,
     {1, 32, 15, 15},
     Format::FORMAT_NCHW,
     {1, 1, 2, 2},
     {1, 1, 1, 1},
     "VALID",
     {0, 0, 0, 0},
     "UNKNOWN",
     false,
     false,
     true,
     0,
     0,
     "",
     false},
    {// NCHW: strides={1,1,-1,1} -> sH=strides[2]=-1 <= 0 -> GetStrideInfo fails -> GRAPH_FAILED
     "AvgPoolV2_tiling_dynamic_invalidStride",
     "AvgPoolV2",
     R"({"_pattern": "Convolution", "push_status": 0, "tiling_type": "dynamic_tiling", "repo_seeds": {}, "repo_range": {}, "cost_range": {"10000": [1, 10, 10, 25, 10, 25]}, "block_dim": {"10000": 2}, "strides_h" : 64, "strides_w" : 64, "_vars": {"10000": ["batch_n", "fmap_h", "ho", "fmap_w", "wo"]}, "_custom_vars": {"10000": ["batch_n", "fmap_h", "ho", "fmap_w", "wo"]}})",
     {1, 32, 16, 16},
     Format::FORMAT_NCHW,
     {1, 32, 16, 16},
     Format::FORMAT_NCHW,
     {1, 32, 15, 15},
     Format::FORMAT_NCHW,
     {1, 32, 15, 15},
     Format::FORMAT_NCHW,
     {1, 1, 2, 2},
     {1, 1, -1, 1},
     "VALID",
     {0, 0, 0, 0},
     "NCHW",
     false,
     false,
     true,
     0,
     0,
     "",
     false},
};

INSTANTIATE_TEST_CASE_P(AvgPoolV2, AvgPoolV2TilingRunTime2, testing::ValuesIn(general_cases_params));

// dav-516r2 (Ascend5162A)：kernel侧SIMT分支已按__NPU_ARCH__裁剪（9111xx无对应分支），
// tiling侧PoolSimtTiling::IsCapable需同步禁用SIMT模板，否则下发SIMT tiling key导致运行时报错。
// 本用例模拟5162平台（version res的NpuArch=5162），断言tiling成功且不落入SIMT key段(911100~911199)
TEST(AvgPoolV2TilingDav5162, avg_pool_v2_dav5162_reject_simt_tiling_key)
{
    string platform_info_str = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false,
        "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true,
        "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 122880, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
        "CORE_NUM": 1}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(platform_info_str.c_str(), soc_infos, aicore_spec, intrinsics);
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    ASSERT_NE(OpImplRegistry::GetInstance().GetOpImpl("AvgPoolV2"), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AvgPoolV2")->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("AvgPoolV2")->tiling_parse;

    AvgPoolV2TilingParseInfo opInfo;
    auto kernelHolder =
        gert::KernelRunContextFaker()
            .KernelIONum(1, 1)
            .Inputs({const_cast<char*>(
                R"({"_pattern": "Convolution", "push_status": 0, "tiling_type": "dynamic_tiling", "repo_seeds": {}, "repo_range": {}, "cost_range": {"10000": [1, 10, 10, 25, 10, 25]}, "block_dim": {"10000": 2}, "strides_h" : 60, "strides_w" : 60, "_vars": {"10000": ["batch_n", "fmap_h", "ho", "fmap_w", "wo"]}, "_custom_vars": {"10000": ["batch_n", "fmap_h", "ho", "fmap_w", "wo"]}})")})
            .Outputs({&opInfo})
            .Build();
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), GRAPH_SUCCESS);

    StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    StorageShape yShape = {{1, 3, 7, 7}, {1, 3, 7, 7}};
    vector<pair<string, Ops::NN::AnyValue>> attrsPairs = {
        make_pair("ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 1, 2, 2})),
        make_pair("strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 1, 1, 1})),
        make_pair("padding_mode", Ops::NN::AnyValue::CreateFrom<string>("VALID")),
        make_pair("pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 0, 0, 0})),
        make_pair("data_format", Ops::NN::AnyValue::CreateFrom<string>("NCHW")),
        make_pair("global_pooling", Ops::NN::AnyValue::CreateFrom<bool>(false)),
        make_pair("ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)),
        make_pair("exclusive", Ops::NN::AnyValue::CreateFrom<bool>(true)),
    };
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(16);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AvgPoolV2")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs(attrsPairs)
                      .NodeInputTd(0, DT_FLOAT16, Format::FORMAT_NCHW, Format::FORMAT_NCHW)
                      .NodeOutputTd(0, DT_FLOAT16, Format::FORMAT_NCHW, Format::FORMAT_NCHW)
                      .CompileInfo(&opInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get()))
                      .Build();

    TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    // 模拟 Ascend5162A 平台：version res 的 NpuArch=5162（Short_SoC_version 同步，供按名判断的逻辑使用）
    map<string, string> socVersionInfos = {{"NpuArch", "5162"}, {"Short_SoC_version", "Ascend5162A"}};
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    auto tilingKey = tilingContext->GetTilingKey();
    cout << "dav5162 tilingKey=" << tilingKey << endl;
    EXPECT_FALSE(tilingKey >= 911100 && tilingKey <= 911199)
        << "Ascend5162A should not select SIMT tiling key (9111xx), got " << tilingKey;
}
