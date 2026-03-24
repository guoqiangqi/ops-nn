/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_max_pool3d_grad_big_kernel_tiling.cpp
 * \brief
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace optiling {
struct Tiling4MaxPool3DGradCompileInfo {
    platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND950;
    uint64_t totalCoreNum = 0;
    uint64_t maxUbSize = 0;
};
} // namespace optiling

class MaxPool3dGradBigKernelTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MaxPool3dGradBigKernelTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MaxPool3dGradBigKernelTiling TearDown" << std::endl;
    }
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

void TestMaxPool3dGradBigKernelTiling(
    gert::StorageShape& xShape, gert::StorageShape& gradShape, gert::StorageShape& argmaxShape,
    gert::StorageShape& dxShape, std::vector<std::pair<std::string, Ops::NN::AnyValue>>& AttrList, ge::DataType dataType,
    uint64_t expectTilingKey, string expectTilingData)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4MaxPool3DGradCompileInfo compileInfo;

    std::string op_type("MaxPool3DGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernelHolder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platformInfo)})
            .Outputs({&compileInfo})
            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "version", soc_version_infos);

    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &gradShape, &argmaxShape})
                      .OutputShapes({&dxShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dataType, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, dataType, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, dataType, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, dataType, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeAttrs(AttrList)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);

    auto realTilingKey = tilingContext->GetTilingKey();
    ASSERT_EQ(realTilingKey, expectTilingKey);
    auto tilingData = tilingContext->GetRawTilingData();
    ASSERT_NE(tilingData, nullptr);
    auto tiling_data_result = to_string<int64_t>(tilingData->GetData(), tilingData->GetDataSize());
    EXPECT_EQ(tiling_data_result, expectTilingData);
}

TEST_F(MaxPool3dGradBigKernelTiling, big_kernel_tilingkey_1)
{
    std::cout << "run case: " << "big_kernel_tilingkey_1" << std::endl;
    gert::StorageShape xShape = {{1, 2, 1, 1, 1}, {1, 2, 1, 1, 1}};
    gert::StorageShape gradShape = {{1, 2, 1, 1, 1}, {1, 2, 1, 1, 1}};
    gert::StorageShape argmaxShape = {{1, 2, 1, 1, 1}, {1, 2, 1, 1, 1}};
    gert::StorageShape dxShape = {{1, 2, 1, 1, 1}, {1, 2, 1, 1, 1}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrList = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 16, 16, 8})},
        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
        {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
        {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}};
    string expectTilingData = "";
    TestMaxPool3dGradBigKernelTiling(xShape, gradShape, argmaxShape, dxShape, attrList, ge::DT_FLOAT, 1, expectTilingData);
}

TEST_F(MaxPool3dGradBigKernelTiling, big_kernel_tilingkey_1_case_1)
{
    std::cout << "run case: " << "big_kernel_tilingkey_1_case_1" << std::endl;
    gert::StorageShape xShape = {{1, 4, 1, 1, 1}, {1, 4, 1, 1, 1}};
    gert::StorageShape gradShape = {{1, 4, 1, 1, 1}, {1, 4, 1, 1, 1}};
    gert::StorageShape argmaxShape = {{1, 4, 1, 1, 1}, {1, 4, 1, 1, 1}};
    gert::StorageShape dxShape = {{1, 4, 1, 1, 1}, {1, 4, 1, 1, 1}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrList = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 12, 16, 12})},
        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
        {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
        {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}};
    string expectTilingData = "";
    TestMaxPool3dGradBigKernelTiling(xShape, gradShape, argmaxShape, dxShape, attrList, ge::DT_FLOAT, 1, expectTilingData);
}
