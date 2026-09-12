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
 * \file test_cla_gate_backward_tiling.cpp
 * \brief cla_gate_backward tiling UT for ascend950 (arch35)
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/cla_gate_backward_tiling_arch35.h"
#include "../../../../op_kernel/arch35/cla_gate_backward_tiling_data.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class ClaGateBackwardTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ClaGateBackwardTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ClaGateBackwardTiling TearDown" << std::endl; }
};

namespace {
void BuildPlatformInfo(fe::PlatFormInfos& platform_info, std::map<std::string, std::string>& soc_infos,
                       std::map<std::string, std::string>& aicore_spec,
                       std::map<std::string, std::string>& intrinsics)
{
    string compile_info_string = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    platform_info.Init();
}
} // namespace

// 驱动一次 arch35 tiling：5 路输入同 dtype，4 路输出。返回 tiling 结果。
static ge::graphStatus RunTiling(gert::StorageShape& gradShape, gert::StorageShape& globalAttnShape,
                                 gert::StorageShape& localAttnShape, gert::StorageShape& globalLogitsShape,
                                 gert::StorageShape& localLogitsShape, gert::StorageShape& gradGlobalAttnOutShape,
                                 gert::StorageShape& gradLocalAttnOutShape, gert::StorageShape& gradGlobalGateLogitsOutShape,
                                 gert::StorageShape& gradLocalGateLogitsOutShape, ge::DataType dtype,
                                 ClaGateBackwardTilingData& outTiling)
{
    std::string op_type("ClaGateBackward");
    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    fe::PlatFormInfos platform_info;
    BuildPlatformInfo(platform_info, soc_infos, aicore_spec, intrinsics);

    optiling::ClaGateBackwardCompileInfo compile_info;
    compile_info.coreNum = 64;
    compile_info.ubSize = 262144;

    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    if (opImpl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tiling_func = opImpl->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    if (param == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&gradShape, &globalAttnShape, &localAttnShape, &globalLogitsShape, &localLogitsShape})
                      .OutputShapes({&gradGlobalAttnOutShape, &gradLocalAttnOutShape, &gradGlobalGateLogitsOutShape, &gradLocalGateLogitsOutShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .NodeAttrs({{"input_attn_layout", Ops::NN::AnyValue::CreateFrom<std::string>("TND")}})
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto status = tiling_func(tiling_context);
    if (status == ge::GRAPH_SUCCESS) {
        auto data = reinterpret_cast<const ClaGateBackwardTilingData*>(tiling_context->GetRawTilingData()->GetData());
        outTiling = *data;
    }
    return status;
}

TEST_F(ClaGateBackwardTiling, cla_gate_backward_tiling_bf16_basic)
{
    // T=8, N=64, D=256：典型 Pangu V3 单卡 shape（非吸收）
    gert::StorageShape gradShape = {{8, 64, 256}, {8, 64, 256}};
    gert::StorageShape globalAttnShape = {{8, 64, 256}, {8, 64, 256}};
    gert::StorageShape localAttnShape = {{8, 64, 256}, {8, 64, 256}};
    gert::StorageShape globalLogitsShape = {{8, 64}, {8, 64}};
    gert::StorageShape localLogitsShape = {{8, 64}, {8, 64}};
    gert::StorageShape gradGlobalAttnOutShape = {{8, 64, 256}, {8, 64, 256}};
    gert::StorageShape gradLocalAttnOutShape = {{8, 64, 256}, {8, 64, 256}};
    gert::StorageShape gradGlobalGateLogitsOutShape = {{8, 64}, {8, 64}};
    gert::StorageShape gradLocalGateLogitsOutShape = {{8, 64}, {8, 64}};

    ClaGateBackwardTilingData tiling{};
    ASSERT_EQ(RunTiling(gradShape, globalAttnShape, localAttnShape, globalLogitsShape, localLogitsShape,
                        gradGlobalAttnOutShape, gradLocalAttnOutShape, gradGlobalGateLogitsOutShape, gradLocalGateLogitsOutShape, ge::DT_BF16, tiling),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.headNum, 64);
    EXPECT_EQ(tiling.headDim, 256);
    EXPECT_EQ(tiling.totalHeads, 8 * 64);
    EXPECT_GT(tiling.usedCoreNum, 0);
    EXPECT_GT(tiling.tile, 0);
    EXPECT_EQ(tiling.batch, tiling.copyRatio * tiling.tile);
}

TEST_F(ClaGateBackwardTiling, cla_gate_backward_tiling_fp16_head128)
{
    // T=4, N=128, D=128：吸收场景 shape
    gert::StorageShape gradShape = {{4, 128, 128}, {4, 128, 128}};
    gert::StorageShape globalAttnShape = {{4, 128, 128}, {4, 128, 128}};
    gert::StorageShape localAttnShape = {{4, 128, 128}, {4, 128, 128}};
    gert::StorageShape globalLogitsShape = {{4, 128}, {4, 128}};
    gert::StorageShape localLogitsShape = {{4, 128}, {4, 128}};
    gert::StorageShape gradGlobalAttnOutShape = {{4, 128, 128}, {4, 128, 128}};
    gert::StorageShape gradLocalAttnOutShape = {{4, 128, 128}, {4, 128, 128}};
    gert::StorageShape gradGlobalGateLogitsOutShape = {{4, 128}, {4, 128}};
    gert::StorageShape gradLocalGateLogitsOutShape = {{4, 128}, {4, 128}};

    ClaGateBackwardTilingData tiling{};
    ASSERT_EQ(RunTiling(gradShape, globalAttnShape, localAttnShape, globalLogitsShape, localLogitsShape,
                        gradGlobalAttnOutShape, gradLocalAttnOutShape, gradGlobalGateLogitsOutShape, gradLocalGateLogitsOutShape, ge::DT_FLOAT16, tiling),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.headNum, 128);
    EXPECT_EQ(tiling.headDim, 128);
    EXPECT_EQ(tiling.totalHeads, 4 * 128);
}

TEST_F(ClaGateBackwardTiling, cla_gate_backward_tiling_small_shape_shrink_cores)
{
    // 小 shape：T=1, N=8, D=128 —— 触发核间收缩（4KB 单次搬入下限）
    gert::StorageShape gradShape = {{1, 8, 128}, {1, 8, 128}};
    gert::StorageShape globalAttnShape = {{1, 8, 128}, {1, 8, 128}};
    gert::StorageShape localAttnShape = {{1, 8, 128}, {1, 8, 128}};
    gert::StorageShape globalLogitsShape = {{1, 8}, {1, 8}};
    gert::StorageShape localLogitsShape = {{1, 8}, {1, 8}};
    gert::StorageShape gradGlobalAttnOutShape = {{1, 8, 128}, {1, 8, 128}};
    gert::StorageShape gradLocalAttnOutShape = {{1, 8, 128}, {1, 8, 128}};
    gert::StorageShape gradGlobalGateLogitsOutShape = {{1, 8}, {1, 8}};
    gert::StorageShape gradLocalGateLogitsOutShape = {{1, 8}, {1, 8}};

    ClaGateBackwardTilingData tiling{};
    ASSERT_EQ(RunTiling(gradShape, globalAttnShape, localAttnShape, globalLogitsShape, localLogitsShape,
                        gradGlobalAttnOutShape, gradLocalAttnOutShape, gradGlobalGateLogitsOutShape, gradLocalGateLogitsOutShape, ge::DT_BF16, tiling),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.totalHeads, 8);
    EXPECT_LE(tiling.usedCoreNum, 8);
}

TEST_F(ClaGateBackwardTiling, cla_gate_backward_tiling_invalid_head_dim)
{
    // D=64 非法（仅支持 128/256）
    gert::StorageShape gradShape = {{8, 64, 64}, {8, 64, 64}};
    gert::StorageShape globalAttnShape = {{8, 64, 64}, {8, 64, 64}};
    gert::StorageShape localAttnShape = {{8, 64, 64}, {8, 64, 64}};
    gert::StorageShape globalLogitsShape = {{8, 64}, {8, 64}};
    gert::StorageShape localLogitsShape = {{8, 64}, {8, 64}};
    gert::StorageShape gradGlobalAttnOutShape = {{8, 64, 64}, {8, 64, 64}};
    gert::StorageShape gradLocalAttnOutShape = {{8, 64, 64}, {8, 64, 64}};
    gert::StorageShape gradGlobalGateLogitsOutShape = {{8, 64}, {8, 64}};
    gert::StorageShape gradLocalGateLogitsOutShape = {{8, 64}, {8, 64}};

    ClaGateBackwardTilingData tiling{};
    ASSERT_EQ(RunTiling(gradShape, globalAttnShape, localAttnShape, globalLogitsShape, localLogitsShape,
                        gradGlobalAttnOutShape, gradLocalAttnOutShape, gradGlobalGateLogitsOutShape, gradLocalGateLogitsOutShape, ge::DT_BF16, tiling),
              ge::GRAPH_FAILED);
}
