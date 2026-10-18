/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../../../../../common/inc/op_host/op_const_def_nn.h"
#include <iostream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "ut_op_common.h"
#include "../../../../op_host/arch35/rotate_quant_tiling.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_parse_context.h"

using namespace std;

struct RotateQuantArch35Data {
    string case_name;
    string compile_info;

    gert::StorageShape x_shape;
    gert::StorageShape rot_shape;
    gert::StorageShape y_shape;
    gert::StorageShape scale_shape;

    ge::DataType xDataType{ge::DT_BF16};
    ge::DataType yDataType{ge::DT_FLOAT8_E4M3FN};
    ge::DataType scaleDataType{ge::DT_FLOAT8_E8M0};

    int64_t axis{-1};
    string roundMode{"rint"};
    int64_t scaleAlg{0};
    float dstTypeMax{0.0f};
    bool trans{false};

    ge::graphStatus expect_status{ge::GRAPH_SUCCESS};
};

class TilingRotateQuantArch35 : public ::testing::TestWithParam<RotateQuantArch35Data> {
protected:
    void SetUp() override { std::cout << "TilingRotateQuantArch35 SetUp" << std::endl; }
    void TearDown() override { std::cout << "TilingRotateQuantArch35 TearDown" << std::endl; }
};

TEST_P(TilingRotateQuantArch35, rotate_quant_arch35_tiling)
{
    auto test_params = GetParam();

    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(test_params.compile_info.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    Ops::NN::RotateQuant::RotateQuantAptCompileInfo compile_info;

    string op_type("RotateQuant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(test_params.compile_info.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("VectorCore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(8192);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(8192);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("RotateQuant")
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&test_params.x_shape, &test_params.rot_shape})
                      .OutputShapes({&test_params.y_shape, &test_params.scale_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, test_params.xDataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, test_params.xDataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, test_params.yDataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, test_params.scaleDataType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"y_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(test_params.yDataType)},
                                  {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(test_params.axis)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<string>(test_params.roundMode)},
                                  {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(test_params.scaleAlg)},
                                  {"dst_type_max", Ops::NN::AnyValue::CreateFrom<float>(test_params.dstTypeMax)},
                                  {"trans", Ops::NN::AnyValue::CreateFrom<bool>(test_params.trans)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("VectorCore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ge::graphStatus actual_status = tiling_func(tiling_context);
    EXPECT_EQ(actual_status, test_params.expect_status) << test_params.case_name;
}

// Ascend950 platform: 32 AIC + 64 AIV (aicNum:aivNum = 1:2)
static const string COMPILE_INFO_950 = R"({
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
    "CORE_NUM": 32, "socVersion": "Ascend950",
    "core_type_list": "CubeCore,VectorCore",
    "cube_core_cnt": 32, "vector_core_cnt": 64}
})";

// Ascend950 with non-1:2 aic:aiv ratio (cube=32, vector=48)
static const string COMPILE_INFO_950_BAD_RATIO = R"({
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
    "CORE_NUM": 32, "socVersion": "Ascend950",
    "core_type_list": "CubeCore,VectorCore",
    "cube_core_cnt": 32, "vector_core_cnt": 48}
})";

// v121 Ascend960DT platform: 32 AIC + 32 AIV (aicNum:aivNum = 1:1)
static const string COMPILE_INFO_960DT = R"({
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
    "CORE_NUM": 32, "socVersion": "Ascend960DT",
    "core_type_list": "CubeCore,VectorCore",
    "cube_core_cnt": 32, "vector_core_cnt": 32}
})";

static RotateQuantArch35Data rotate_quant_arch35_cases[] = {
    // 0: BF16 + FLOAT8_E4M3FN, 950 with 1:2 core ratio -> 控核通过, tiling成功
    // scale shape按契约推导: x=[128,128] -> [128, CeilDiv(128,64)=2, 2]
    {"bf16_fp8e4m3_950_ratio_1to2",
     COMPILE_INFO_950,
     {{128, 128}, {128, 128}},
     {{64, 64}, {64, 64}},
     {{128, 128}, {128, 128}},
     {{128, 2, 2}, {128, 2, 2}},
     ge::DT_BF16,
     ge::DT_FLOAT8_E4M3FN,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_SUCCESS},
    // 1: same shape/dtype but aic:aiv not 1:2 (cube=32, vector=48) -> 控核校验失败 (IsCapable false,
    // arch注册表最终返回GRAPH_FAILED)
    {"bf16_fp8e4m3_950_ratio_not_1to2_fail",
     COMPILE_INFO_950_BAD_RATIO,
     {{128, 128}, {128, 128}},
     {{64, 64}, {64, 64}},
     {{128, 128}, {128, 128}},
     {{128, 2, 2}, {128, 2, 2}},
     ge::DT_BF16,
     ge::DT_FLOAT8_E4M3FN,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_FAILED},
    // 2: 扁平一维scale（总元素数128*2*2=512与推导一致）-> 放行, tiling成功
    {"bf16_fp8e4m3_950_flat_scale_ok",
     COMPILE_INFO_950,
     {{128, 128}, {128, 128}},
     {{64, 64}, {64, 64}},
     {{128, 128}, {128, 128}},
     {{512}, {512}},
     ge::DT_BF16,
     ge::DT_FLOAT8_E4M3FN,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_SUCCESS},
    // 3: 扁平一维scale但总元素数(500)与推导(512)不符 -> 校验失败
    {"bf16_fp8e4m3_950_flat_scale_wrong_num_fail",
     COMPILE_INFO_950,
     {{128, 128}, {128, 128}},
     {{64, 64}, {64, 64}},
     {{128, 128}, {128, 128}},
     {{500}, {500}},
     ge::DT_BF16,
     ge::DT_FLOAT8_E4M3FN,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_FAILED},

    // ==================== ascend960dt (v121) hif4 success cases ====================
    // 4: hif4 bf16 x, K=64, scale shape (M, CeilDiv(N,64), 1)
    {"v121_hif4_bf16_k64",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 1}, {4, 1, 1}},
     ge::DT_BF16,
     Ops::NN::DT_HIFLOAT4,
     Ops::NN::DT_HIFLOAT4_SCALE,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_SUCCESS},
    // 5: hif4 fp16 x, K=128, scale shape (4, 2, 1)
    {"v121_hif4_fp16_k128",
     COMPILE_INFO_960DT,
     {{4, 128}, {4, 128}},
     {{128, 128}, {128, 128}},
     {{4, 128}, {4, 128}},
     {{4, 2, 1}, {4, 2, 1}},
     ge::DT_FLOAT16,
     Ops::NN::DT_HIFLOAT4,
     Ops::NN::DT_HIFLOAT4_SCALE,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_SUCCESS},
    // 6: hif4 bf16 x, K=64, N=256 (blocks4), scale shape (8, 4, 1)
    {"v121_hif4_bf16_k64_n256_blocks4",
     COMPILE_INFO_960DT,
     {{8, 256}, {8, 256}},
     {{64, 64}, {64, 64}},
     {{8, 256}, {8, 256}},
     {{8, 4, 1}, {8, 4, 1}},
     ge::DT_BF16,
     Ops::NN::DT_HIFLOAT4,
     Ops::NN::DT_HIFLOAT4_SCALE,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_SUCCESS},
    // 7: hif4 3D rot (nKRatio>1) -> tiling校验失败 (hif4 only supports 2D rotation)
    {"v121_hif4_bf16_k64_3d_rot_fail",
     COMPILE_INFO_960DT,
     {{4, 128}, {4, 128}},
     {{2, 64, 64}, {2, 64, 64}},
     {{4, 128}, {4, 128}},
     {{4, 2, 1}, {4, 2, 1}},
     ge::DT_BF16,
     Ops::NN::DT_HIFLOAT4,
     Ops::NN::DT_HIFLOAT4_SCALE,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_FAILED},

    // ==================== ascend960dt (v121) mxfp success cases ====================
    // 8: mxfp4 bf16 x, K=64, scaleAlg=0, scale shape (4, 1, 2)
    {"v121_mxfp4_bf16_k64_alg0",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 2}, {4, 1, 2}},
     ge::DT_BF16,
     ge::DT_FLOAT4_E2M1,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_SUCCESS},
    // 9: mxfp4 fp16 x, K=128, scaleAlg=2, dstTypeMax=8.0, scale shape (4, 2, 2)
    {"v121_mxfp4_fp16_k128_alg2",
     COMPILE_INFO_960DT,
     {{4, 128}, {4, 128}},
     {{128, 128}, {128, 128}},
     {{4, 128}, {4, 128}},
     {{4, 2, 2}, {4, 2, 2}},
     ge::DT_FLOAT16,
     ge::DT_FLOAT4_E2M1,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     2,
     8.0f,
     false,
     ge::GRAPH_SUCCESS},
    // 10: mxfp4 bf16 x, K=32, N=96 (blocks3), scale shape (8, 2, 2)
    {"v121_mxfp4_bf16_k32_n96_blocks3",
     COMPILE_INFO_960DT,
     {{8, 96}, {8, 96}},
     {{32, 32}, {32, 32}},
     {{8, 96}, {8, 96}},
     {{8, 2, 2}, {8, 2, 2}},
     ge::DT_BF16,
     ge::DT_FLOAT4_E2M1,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_SUCCESS},
    // 11: mxfp8 e4m3 bf16 x, K=64, scaleAlg=0
    {"v121_mxfp8_e4m3_bf16_k64_alg0",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 2}, {4, 1, 2}},
     ge::DT_BF16,
     ge::DT_FLOAT8_E4M3FN,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_SUCCESS},
    // 12: mxfp8 e5m2 fp16 x, K=128, scaleAlg=1
    {"v121_mxfp8_e5m2_fp16_k128_alg1",
     COMPILE_INFO_960DT,
     {{4, 128}, {4, 128}},
     {{128, 128}, {128, 128}},
     {{4, 128}, {4, 128}},
     {{4, 2, 2}, {4, 2, 2}},
     ge::DT_FLOAT16,
     ge::DT_FLOAT8_E5M2,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     1,
     0.0f,
     false,
     ge::GRAPH_SUCCESS},

    // ==================== ascend960dt (v121) hif4 fail cases ====================
    // 13: hif4 K=32 not allowed (must be 64 or 128)
    {"v121_hif4_k32_fail",
     COMPILE_INFO_960DT,
     {{4, 32}, {4, 32}},
     {{32, 32}, {32, 32}},
     {{4, 32}, {4, 32}},
     {{4, 1, 1}, {4, 1, 1}},
     ge::DT_BF16,
     Ops::NN::DT_HIFLOAT4,
     Ops::NN::DT_HIFLOAT4_SCALE,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_FAILED},
    // 14: hif4 scaleAlg=2 not allowed (must be 0)
    {"v121_hif4_scaleAlg2_fail",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 1}, {4, 1, 1}},
     ge::DT_BF16,
     Ops::NN::DT_HIFLOAT4,
     Ops::NN::DT_HIFLOAT4_SCALE,
     -1,
     "rint",
     2,
     0.0f,
     false,
     ge::GRAPH_FAILED},
    // 15: hif4 roundMode="floor" not allowed (must be "rint")
    {"v121_hif4_roundMode_floor_fail",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 1}, {4, 1, 1}},
     ge::DT_BF16,
     Ops::NN::DT_HIFLOAT4,
     Ops::NN::DT_HIFLOAT4_SCALE,
     -1,
     "floor",
     0,
     0.0f,
     false,
     ge::GRAPH_FAILED},
    // 16: hif4 scale dtype mismatch (FLOAT8_E8M0 instead of HIFLOAT4_SCALE)
    {"v121_hif4_scale_dtype_e8m0_fail",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 1}, {4, 1, 1}},
     ge::DT_BF16,
     Ops::NN::DT_HIFLOAT4,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_FAILED},
    // 17: hif4 dstTypeMax != 0.0
    {"v121_hif4_dstTypeMax_nonzero_fail",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 1}, {4, 1, 1}},
     ge::DT_BF16,
     Ops::NN::DT_HIFLOAT4,
     Ops::NN::DT_HIFLOAT4_SCALE,
     -1,
     "rint",
     0,
     8.0f,
     false,
     ge::GRAPH_FAILED},

    // ==================== ascend960dt (v121) mxfp fail cases ====================
    // 18: mxfp4 K=48 not in {32, 64, 128}
    {"v121_mxfp4_k48_fail",
     COMPILE_INFO_960DT,
     {{4, 48}, {4, 48}},
     {{48, 48}, {48, 48}},
     {{4, 48}, {4, 48}},
     {{4, 1, 2}, {4, 1, 2}},
     ge::DT_BF16,
     ge::DT_FLOAT4_E2M1,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_FAILED},
    // 19: mxfp4 scaleAlg=2 but dstTypeMax=3.0 out of [6.0, 12.0]
    {"v121_mxfp4_alg2_dstTypeMax_3_fail",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 2}, {4, 1, 2}},
     ge::DT_BF16,
     ge::DT_FLOAT4_E2M1,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     2,
     3.0f,
     false,
     ge::GRAPH_FAILED},
    // 20: mxfp4 scale dtype mismatch (HIFLOAT4_SCALE instead of FLOAT8_E8M0)
    {"v121_mxfp4_scale_hif4scale_fail",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 2}, {4, 1, 2}},
     ge::DT_BF16,
     ge::DT_FLOAT4_E2M1,
     Ops::NN::DT_HIFLOAT4_SCALE,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_FAILED},
    // 21: mxfp8 roundMode="round" not allowed (must be "rint")
    {"v121_mxfp8_roundMode_round_fail",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 2}, {4, 1, 2}},
     ge::DT_BF16,
     ge::DT_FLOAT8_E4M3FN,
     ge::DT_FLOAT8_E8M0,
     -1,
     "round",
     0,
     0.0f,
     false,
     ge::GRAPH_FAILED},
    // 22: mxfp8 scaleAlg=2 not allowed for fp8 (must be 0 or 1)
    {"v121_mxfp8_scaleAlg2_fail",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 2}, {4, 1, 2}},
     ge::DT_BF16,
     ge::DT_FLOAT8_E4M3FN,
     ge::DT_FLOAT8_E8M0,
     -1,
     "rint",
     2,
     0.0f,
     false,
     ge::GRAPH_FAILED},

    // ==================== ascend960dt (v121) common fail cases ====================
    // 23: x dtype unsupported (FP32)
    {"v121_x_fp32_fail",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 1}, {4, 1, 1}},
     ge::DT_FLOAT,
     Ops::NN::DT_HIFLOAT4,
     Ops::NN::DT_HIFLOAT4_SCALE,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_FAILED},
    // 24: trans=true not supported
    {"v121_trans_true_fail",
     COMPILE_INFO_960DT,
     {{4, 64}, {4, 64}},
     {{64, 64}, {64, 64}},
     {{4, 64}, {4, 64}},
     {{4, 1, 1}, {4, 1, 1}},
     ge::DT_BF16,
     Ops::NN::DT_HIFLOAT4,
     Ops::NN::DT_HIFLOAT4_SCALE,
     -1,
     "rint",
     0,
     0.0f,
     true,
     ge::GRAPH_FAILED},
    // 25: N not divisible by K
    {"v121_hif4_n100_k64_not_divisible_fail",
     COMPILE_INFO_960DT,
     {{4, 100}, {4, 100}},
     {{64, 64}, {64, 64}},
     {{4, 100}, {4, 100}},
     {{4, 2, 1}, {4, 2, 1}},
     ge::DT_BF16,
     Ops::NN::DT_HIFLOAT4,
     Ops::NN::DT_HIFLOAT4_SCALE,
     -1,
     "rint",
     0,
     0.0f,
     false,
     ge::GRAPH_FAILED},
};

INSTANTIATE_TEST_SUITE_P(RotateQuantArch35TilingCases, TilingRotateQuantArch35,
                         testing::ValuesIn(rotate_quant_arch35_cases));
