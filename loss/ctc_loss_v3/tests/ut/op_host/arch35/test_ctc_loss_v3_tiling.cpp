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
 * \file test_ctc_loss_v3_tiling.cpp
 * \brief CTCLossV3 arch35 tiling UT.
 */

#include <iostream>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "array_ops.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/ctc_loss_v3_tiling_key.h"
#include "../../../../op_host/arch35/ctc_loss_v3_tiling_arch35.h"

using namespace ge;
using namespace ut_util;

namespace {
template <typename T>
void SetConstInput(size_t constIndex, ge::DataType dtype, const T* constData, int64_t dataSize,
                   std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& constTensors)
{
    std::unique_ptr<uint8_t[]> inputTensorHolder = std::make_unique<uint8_t[]>(sizeof(gert::Tensor) +
                                                                               sizeof(T) * dataSize);
    auto inputTensor = reinterpret_cast<gert::Tensor*>(inputTensorHolder.get());
    gert::Tensor tensor({{dataSize}, {dataSize}},           // shape
                        {ge::FORMAT_ND, ge::FORMAT_ND, {}}, // format
                        gert::kFollowing,                   // placement
                        dtype, nullptr);
    std::memcpy(inputTensor, &tensor, sizeof(gert::Tensor));
    auto tensorData = reinterpret_cast<T*>(inputTensor + 1);
    for (int64_t i = 0; i < dataSize; ++i) {
        tensorData[i] = constData[i];
    }
    inputTensor->SetData(gert::TensorData{tensorData});
    constTensors.push_back(std::make_pair(constIndex, std::move(inputTensorHolder)));
}

void InitAscend950Platform(fe::PlatFormInfos& platformInfo, std::map<std::string, std::string>& socInfos,
                           std::map<std::string, std::string>& aicoreSpec,
                           std::map<std::string, std::string>& intrinsics,
                           std::map<std::string, std::string>& socVersion)
{
    std::string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64, "socVersion": "Ascend950"}
    })";
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    platformInfo.Init();
}

class CTCLossV3Arch35Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CTCLossV3Arch35Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "CTCLossV3Arch35Tiling TearDown" << std::endl; }
};

TEST_F(CTCLossV3Arch35Tiling, ctc_loss_v3_tilingkey_fp32_int64)
{
    fe::PlatFormInfos platformInfo;
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersion = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    InitAscend950Platform(platformInfo, socInfos, aicoreSpec, intrinsics, socVersion);

    optiling::CTCLossV3ForCompileInfo compileInfo;
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape logProbsShape = {{32, 1, 1024}, {32, 1, 1024}};
    gert::StorageShape targetsShape = {{1, 32}, {1, 32}};
    gert::StorageShape inputLengthsShape = {{1}, {1}};
    gert::StorageShape targetLengthsShape = {{1}, {1}};
    gert::StorageShape lossShape = {{1}, {1}};
    gert::StorageShape logAlphaShape = {{1, 32, 65}, {1, 32, 65}};

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    const int64_t inputLengthsData[1] = {32};
    const int64_t targetLengthsData[1] = {1};
    SetConstInput(2, DT_INT64, inputLengthsData, 1, constTensors);
    SetConstInput(3, DT_INT64, targetLengthsData, 1, constTensors);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("CTCLossV3")
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&logProbsShape, &targetsShape, &inputLengthsShape, &targetLengthsShape})
                      .OutputShapes({&lossShape, &logAlphaShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"blank", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("mean")},
                                  {"zero_infinity", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .ConstInput(constTensors)
                      .Workspace(workspaceSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    EXPECT_EQ(optiling::Tiling4CTCLossV3ForAscendC(tilingContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tilingContext->GetTilingKey(), GET_TPL_TILING_KEY(CTC_LOSS_V3_TPL_KEY_TRUE, CTC_LOSS_V3_TPL_KEY_TRUE));
}
} // namespace
