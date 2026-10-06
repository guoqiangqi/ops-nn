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
 * \file test_grouped_situ_mx_quant_tiling.cpp
 * \brief Tiling UT for GroupedSituMxQuant (ascend950 / arch35).
 *
 * Coverage: dtype double combination (fp16/bf16), success cases with
 * tiling-data field verification (EPR / chunk / scaleColNum / attr propagation),
 * sparse clamp, blockDim clamp for empty tensor, and rejection of the
 * whole-row domain guard EPR%256!=0 / EPR>3072 and beta<=0.
 */

#include <iostream>
#include <cstring>
#include <vector>
#include "log/log.h"
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/grouped_situ_mx_quant_tiling_arch35.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;

namespace {
class GroupedSituMxQuantTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GroupedSituMxQuantTilingTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "GroupedSituMxQuantTilingTest TearDown" << std::endl; }
};

struct TilingCase {
    ge::DataType xDtype = ge::DT_BF16;
    gert::StorageShape xShape = {{128, 6144}, {128, 6144}};
    gert::StorageShape tokenShape = {{1}, {1}};
    float beta = 1.0f;
    float alpha = 1.0f;
    bool highPrecision = false;
    ge::graphStatus status = ge::GRAPH_SUCCESS;
};

// Runs tiling for a case; on success copies the raw tiling data into outTiling and
// returns the blockDim via outBlockDim.
void ExecuteTestCase(TilingCase& tc, GroupedSituMxQuantTilingData* outTiling, uint32_t* outBlockDim)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false,
            "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true,
            "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
            "CORE_NUM": 64}
    })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> socversions = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::GroupedSituMxQuantCompileInfo compile_info;

    std::string op_type("GroupedSituMxQuant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socversions);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    gert::StorageShape outYShape = tc.xShape; // y = x with last dim halved (only rank matters to tiling)
    gert::StorageShape outScaleShape = tc.tokenShape;
    const std::vector<gert::StorageShape*> inShapes = {&tc.xShape, &tc.tokenShape};
    const std::vector<gert::StorageShape*> outShapes = {&outYShape, &outScaleShape};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes(inShapes)
                      .OutputShapes(outShapes)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, tc.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(tc.beta)},
                                  {"alpha", Ops::NN::AnyValue::CreateFrom<float>(tc.alpha)},
                                  {"high_precision", Ops::NN::AnyValue::CreateFrom<bool>(tc.highPrecision)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socversions);

    EXPECT_EQ(tiling_func(tiling_context), tc.status);
    if (tc.status == ge::GRAPH_SUCCESS && outTiling != nullptr) {
        const size_t dataSize = tiling_context->GetRawTilingData()->GetDataSize();
        ASSERT_EQ(dataSize, sizeof(GroupedSituMxQuantTilingData));
        std::memcpy(outTiling, tiling_context->GetRawTilingData()->GetData(), dataSize);
    }
    if (outBlockDim != nullptr) {
        *outBlockDim = tiling_context->GetBlockDim();
    }
}

TEST_F(GroupedSituMxQuantTilingTest, test_tiling_bf16_main_case)
{
    TilingCase tc; // x {128, 6144}, et {1}
    GroupedSituMxQuantTilingData tiling = {};
    uint32_t blockDim = 0;
    ExecuteTestCase(tc, &tiling, &blockDim);
    EXPECT_EQ(tiling.totalElements, 128 * 3072);
    EXPECT_EQ(tiling.outputElementsPerRow, 3072);
    EXPECT_EQ(tiling.expertTokenCount, 1);
    EXPECT_EQ(tiling.chunkElements, 3072);
    EXPECT_EQ(tiling.scaleColNum, 96); // ceil(3072/32)=96 groups, even
    EXPECT_EQ(tiling.blockSize, 32);
    EXPECT_EQ(tiling.highPrecision, 0);
    EXPECT_FLOAT_EQ(tiling.beta, 1.0f);
    EXPECT_FLOAT_EQ(tiling.alpha, 1.0f);
    // blockDim = min(64 cores, 128 rows)
    EXPECT_EQ(blockDim, 64u);
}

TEST_F(GroupedSituMxQuantTilingTest, test_tiling_fp16_success)
{
    TilingCase tc;
    tc.xDtype = ge::DT_FLOAT16;
    GroupedSituMxQuantTilingData tiling = {};
    ExecuteTestCase(tc, &tiling, nullptr);
    EXPECT_EQ(tiling.outputElementsPerRow, 3072);
    EXPECT_EQ(tiling.scaleColNum, 96);
}

TEST_F(GroupedSituMxQuantTilingTest, test_tiling_high_precision_propagated)
{
    TilingCase tc;
    tc.highPrecision = true;
    GroupedSituMxQuantTilingData tiling = {};
    ExecuteTestCase(tc, &tiling, nullptr);
    EXPECT_EQ(tiling.highPrecision, 1);
}

TEST_F(GroupedSituMxQuantTilingTest, test_tiling_sparse_experts)
{
    TilingCase tc;
    tc.xShape = {{128, 6144}, {128, 6144}};
    tc.tokenShape = {{3}, {3}}; // et = [30, 40, 20] semantics; tiling only uses the length
    GroupedSituMxQuantTilingData tiling = {};
    uint32_t blockDim = 0;
    ExecuteTestCase(tc, &tiling, &blockDim);
    EXPECT_EQ(tiling.expertTokenCount, 3);
    EXPECT_EQ(tiling.totalElements, 128 * 3072);
}

TEST_F(GroupedSituMxQuantTilingTest, test_tiling_empty_tensor_blockdim_clamp)
{
    // totalRows = 0: blockDim must be clamped to 1, tiling still succeeds.
    TilingCase tc;
    tc.xShape = {{0, 6144}, {0, 6144}};
    GroupedSituMxQuantTilingData tiling = {};
    uint32_t blockDim = 0;
    ExecuteTestCase(tc, &tiling, &blockDim);
    EXPECT_EQ(tiling.totalElements, 0);
    EXPECT_EQ(blockDim, 1u);
}

TEST_F(GroupedSituMxQuantTilingTest, test_tiling_epr_not_multiple_of_256_rejected)
{
    // x last dim 6142 -> EPR 3071, not a multiple of 256
    TilingCase tc;
    tc.status = ge::GRAPH_FAILED;
    tc.xShape = {{128, 6142}, {128, 6142}};
    ExecuteTestCase(tc, nullptr, nullptr);
}

TEST_F(GroupedSituMxQuantTilingTest, test_tiling_epr_over_3072_rejected)
{
    // x last dim 8192 -> EPR 4096 > 3072
    TilingCase tc;
    tc.status = ge::GRAPH_FAILED;
    tc.xShape = {{128, 8192}, {128, 8192}};
    ExecuteTestCase(tc, nullptr, nullptr);
}

TEST_F(GroupedSituMxQuantTilingTest, test_tiling_odd_last_dim_rejected)
{
    TilingCase tc;
    tc.xShape = {{128, 6143}, {128, 6143}};
    tc.status = ge::GRAPH_FAILED;
    ExecuteTestCase(tc, nullptr, nullptr);
}

TEST_F(GroupedSituMxQuantTilingTest, test_tiling_beta_not_positive_rejected)
{
    TilingCase tc;
    tc.beta = 0.0f;
    tc.status = ge::GRAPH_FAILED;
    ExecuteTestCase(tc, nullptr, nullptr);
}

TEST_F(GroupedSituMxQuantTilingTest, test_tiling_alpha_not_positive_rejected)
{
    TilingCase tc;
    tc.alpha = -1.0f;
    tc.status = ge::GRAPH_FAILED;
    ExecuteTestCase(tc, nullptr, nullptr);
}

TEST_F(GroupedSituMxQuantTilingTest, test_tiling_epr256_minimum)
{
    TilingCase tc;
    tc.xShape = {{4, 512}, {4, 512}};
    GroupedSituMxQuantTilingData tiling = {};
    uint32_t blockDim = 0;
    ExecuteTestCase(tc, &tiling, &blockDim);
    EXPECT_EQ(tiling.outputElementsPerRow, 256);
    EXPECT_EQ(tiling.chunkElements, 256);
    EXPECT_EQ(tiling.scaleColNum, 8); // ceil(256/32)=8 groups
    EXPECT_EQ(blockDim, 4u);          // min(64, 4 rows)
}
} // namespace
