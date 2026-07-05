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
#include <gtest/gtest.h>
#include "log/log.h"
#include "../../../op_host/arch35/softplus_v2_grad_tiling_arch35.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class SoftplusV2GradTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SoftplusV2GradTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SoftplusV2GradTiling TearDown" << std::endl;
    }
};

// ============================================================
// Group B: 注册驱动的 tiling 主路径（覆盖 GetShapeInfo/DoTilingAndSet<R>/RunTiling/
//          TilingFunc/TilingPrepare 及 Arr2String/PadRow/PadSlots）
// ============================================================

namespace {
const char* kCompileInfoStr = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                      "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                      "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
                      "CORE_NUM": 32}
                      })";

// 运行一次完整 tiling，返回 graphStatus，并输出 tiling_key。
// use_attrs=true 时显式设置 beta/threshold；否则不设置（走默认路径）。
ge::graphStatus RunTilingCase(gert::StorageShape g_shape,
                              gert::StorageShape f_shape,
                              gert::StorageShape out_shape,
                              ge::DataType dtype,
                              bool use_attrs,
                              uint64_t* tiling_key_out = nullptr)
{
    string compile_info_string(kCompileInfoStr);
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::SoftplusV2GradCompileInfo compile_info;

    std::string op_type("SoftplusV2Grad");
    auto* op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    if (op_impl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tiling_func = op_impl->tiling;
    auto tiling_parse_func = op_impl->tiling_parse;

    auto kernel_holder =
        gert::KernelRunContextFaker()
            .KernelIONum(2, 1)
            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
            .Outputs({&compile_info})
            .Build();

    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init();
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes(
        "AICoreintrinsicDtypeMap", intrinsics);

    if (tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    if (param == nullptr) {
        return ge::GRAPH_FAILED;
    }

    std::vector<gert::StorageShape*> input_shapes = {&g_shape, &f_shape};
    std::vector<gert::StorageShape*> output_shapes = {&out_shape};
    auto build_holder = [&]() {
        if (use_attrs) {
            return gert::TilingContextFaker()
                .NodeIoNum(2, 1)
                .IrInstanceNum({1, 1})
                .InputShapes(input_shapes)
                .OutputShapes(output_shapes)
                .CompileInfo(&compile_info)
                .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(2.0f)},
                            {"threshold", Ops::NN::AnyValue::CreateFrom<float>(5.0f)}})
                .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                .TilingData(param.get())
                .Workspace(ws_size)
                .Build();
        }
        return gert::TilingContextFaker()
            .NodeIoNum(2, 1)
            .IrInstanceNum({1, 1})
            .InputShapes(input_shapes)
            .OutputShapes(output_shapes)
            .CompileInfo(&compile_info)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info))
            .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
            .TilingData(param.get())
            .Workspace(ws_size)
            .Build();
    };
    auto holder = build_holder();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto ret = tiling_func(tiling_context);
    if (tiling_key_out != nullptr) {
        *tiling_key_out = tiling_context->GetTilingKey();
    }
    return ret;
}
}  // namespace

// fp32 rank<=4 成功 → RANK_4 模板
TEST_F(SoftplusV2GradTiling, tiling_fp32_rank4_success)
{
    gert::StorageShape g = {{4, 64}, {4, 64}};
    gert::StorageShape f = {{4, 64}, {4, 64}};
    gert::StorageShape o = {{4, 64}, {4, 64}};
    uint64_t key = 0;
    EXPECT_EQ(RunTilingCase(g, f, o, ge::DT_FLOAT, false, &key), ge::GRAPH_SUCCESS);
}

// fp16 成功
TEST_F(SoftplusV2GradTiling, tiling_fp16_success)
{
    gert::StorageShape g = {{8, 128}, {8, 128}};
    gert::StorageShape f = {{8, 128}, {8, 128}};
    gert::StorageShape o = {{8, 128}, {8, 128}};
    EXPECT_EQ(RunTilingCase(g, f, o, ge::DT_FLOAT16, false), ge::GRAPH_SUCCESS);
}

// bf16 成功
TEST_F(SoftplusV2GradTiling, tiling_bf16_success)
{
    gert::StorageShape g = {{8, 128}, {8, 128}};
    gert::StorageShape f = {{8, 128}, {8, 128}};
    gert::StorageShape o = {{8, 128}, {8, 128}};
    EXPECT_EQ(RunTilingCase(g, f, o, ge::DT_BF16, false), ge::GRAPH_SUCCESS);
}

// rank>4 → RANK_8 模板；key 应与 rank4 不同
TEST_F(SoftplusV2GradTiling, tiling_rank8_success)
{
    gert::StorageShape g = {{2, 3, 2, 3, 4}, {2, 3, 2, 3, 4}};
    gert::StorageShape f = {{2, 3, 2, 3, 4}, {2, 3, 2, 3, 4}};
    gert::StorageShape o = {{2, 3, 2, 3, 4}, {2, 3, 2, 3, 4}};
    uint64_t key8 = 0;
    EXPECT_EQ(RunTilingCase(g, f, o, ge::DT_FLOAT, false, &key8), ge::GRAPH_SUCCESS);

    gert::StorageShape g4 = {{4, 64}, {4, 64}};
    uint64_t key4 = 0;
    EXPECT_EQ(RunTilingCase(g4, g4, g4, ge::DT_FLOAT, false, &key4), ge::GRAPH_SUCCESS);
    EXPECT_NE(key8, key4);
}

// broadcast: g={4,1,8} f={1,3,8} out={4,3,8}
TEST_F(SoftplusV2GradTiling, tiling_broadcast_success)
{
    gert::StorageShape g = {{4, 1, 8}, {4, 1, 8}};
    gert::StorageShape f = {{1, 3, 8}, {1, 3, 8}};
    gert::StorageShape o = {{4, 3, 8}, {4, 3, 8}};
    EXPECT_EQ(RunTilingCase(g, f, o, ge::DT_FLOAT, false), ge::GRAPH_SUCCESS);
}

// 全 1 / 标量 shape → 空 broadcast fallback 全路径
TEST_F(SoftplusV2GradTiling, tiling_all_ones_success)
{
    gert::StorageShape g = {{1}, {1}};
    gert::StorageShape f = {{1}, {1}};
    gert::StorageShape o = {{1}, {1}};
    EXPECT_EQ(RunTilingCase(g, f, o, ge::DT_FLOAT, false), ge::GRAPH_SUCCESS);
}

// 显式设置 beta/threshold 属性
TEST_F(SoftplusV2GradTiling, tiling_with_explicit_attrs)
{
    gert::StorageShape g = {{4, 64}, {4, 64}};
    gert::StorageShape f = {{4, 64}, {4, 64}};
    gert::StorageShape o = {{4, 64}, {4, 64}};
    EXPECT_EQ(RunTilingCase(g, f, o, ge::DT_FLOAT, true), ge::GRAPH_SUCCESS);
}

// 非法 dtype → GetShapeInfo dtype 校验失败
TEST_F(SoftplusV2GradTiling, tiling_invalid_dtype_fail)
{
    gert::StorageShape g = {{4, 64}, {4, 64}};
    gert::StorageShape f = {{4, 64}, {4, 64}};
    gert::StorageShape o = {{4, 64}, {4, 64}};
    EXPECT_EQ(RunTilingCase(g, f, o, ge::DT_INT32, false), ge::GRAPH_FAILED);
}

// broadcast 不兼容 → CheckBroadcastShape 失败路径
TEST_F(SoftplusV2GradTiling, tiling_broadcast_incompatible_fail)
{
    gert::StorageShape g = {{2, 3}, {2, 3}};
    gert::StorageShape f = {{2, 5}, {2, 5}};
    gert::StorageShape o = {{2, 5}, {2, 5}};
    EXPECT_EQ(RunTilingCase(g, f, o, ge::DT_FLOAT, false), ge::GRAPH_FAILED);
}
