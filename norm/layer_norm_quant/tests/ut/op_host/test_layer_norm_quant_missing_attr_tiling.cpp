/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 复现用例：layer_norm_quant tiling 两腿对 OPTIONAL 属性 epsilon 裸解引用。
 * 用例构造 GE 图模式缺属性场景（NodeAttrs 不下发 epsilon），预期触发段错误。
 * bug 位置：
 *   norm/layer_norm_quant/op_host/layer_norm_quant_tiling.cpp:121-122      (arch22 腿)
 *   norm/layer_norm_quant/op_host/layer_norm_quant_tiling_arch35.cpp:115-116 (arch35 腿)
 */
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ut_util;
using namespace std;
using namespace ge;

// UT fixture（复现用例宿主类）
class LayerNormQuantTiling : public testing::Test {};

namespace {
struct LayerNormQuantCompileInfo {
    uint32_t coreNum = 0;
    uint32_t sysWorkspaceSize = 0;
    uint64_t ubSize = 0;
    bool isRegbase = false;
};

// 通用构建：attrs 为空 vector 即模拟 GE 图模式未设置任何 OPTIONAL 属性
static void RunTilingWithoutEpsilon(const char* tag, map<string, string> npuArchs)
{
    gert::StorageShape inputShape = {{24, 1, 11264}, {24, 1, 11264}};
    gert::StorageShape gammaShape = {{1, 11264}, {1, 11264}};
    gert::StorageShape scaleShape = {{1, 1}, {1, 1}};
    gert::StorageShape outShape = {{24, 1, 11264}, {24, 1, 11264}};
    gert::StorageShape reduceShape = {{24, 1}, {24, 1}};

    map<string, string> socInfos, aicoreSpec, intrinsics;
    const std::string compileInfoStr = R"({
      "hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64
      }
    })";

    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    LayerNormQuantCompileInfo compileInfo;

    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LayerNormQuant")->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LayerNormQuant")->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(5, 2)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuArchs);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ASSERT_NE(param, nullptr);

    // 关键：NodeAttrs 传空列表 —— epsilon/quant_mode 均未设置
    auto holder = gert::TilingContextFaker()
                      .SetOpType("LayerNormQuant")
                      .NodeIoNum(5, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&inputShape, &gammaShape, &gammaShape, &scaleShape, &scaleShape})
                      .OutputShapes({&outShape, &reduceShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx->GetPlatformInfo(), nullptr);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("version", npuArchs);

    std::cout << "[REPRO " << tag << "] calling tiling_func without epsilon attr..." << std::endl;
    std::cout.flush();

    // 缺属性场景：两腿都会在 set_epsStr(*eps) 处 nullptr 解引用。
    // 修复后期望返回 GRAPH_SUCCESS（默认值兜底）或 GRAPH_FAILED，但不能崩。
    EXPECT_NE(tilingFunc(ctx), ge::GRAPH_SUCCESS) << "[" << tag << "] expected crash/failed without epsilon";
}

} // namespace

// 用例 1：arch22 腿（NpuArch 2201 -> 非 regbase）-> layer_norm_quant_tiling.cpp:121
TEST_F(LayerNormQuantTiling, repro_arch22_missing_epsilon)
{
    map<string, string> npuArchs = {{"NpuArch", "2201"}};
    RunTilingWithoutEpsilon("arch22", npuArchs);
}

// 用例 2：arch35/regbase 腿（NpuArch 3510）-> layer_norm_quant_tiling_arch35.cpp:115
TEST_F(LayerNormQuantTiling, repro_arch35_missing_epsilon)
{
    map<string, string> npuArchs = {{"NpuArch", "3510"}};
    RunTilingWithoutEpsilon("arch35", npuArchs);
}
