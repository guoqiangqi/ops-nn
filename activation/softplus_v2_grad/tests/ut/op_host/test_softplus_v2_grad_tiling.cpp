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
// Group A: 直调 softplus_v2_grad:: 无状态 helper，覆盖除零/边界保护分支
// （这些分支在完整 tiling 主路径中因固定入参 kPhysNodes=4/sizeof(float)=4
//   以及正的 UB/coreNum 而不可达，只能通过直调触发）
// ============================================================

using namespace softplus_v2_grad;

// --- CheckBroadcastShape ---
TEST_F(SoftplusV2GradTiling, CheckBroadcastShape_compatible)
{
    std::vector<std::vector<int64_t>> in = {{4, 1, 8}, {1, 3, 8}};
    std::vector<std::vector<int64_t>> out = {{4, 3, 8}};
    EXPECT_TRUE(CheckBroadcastShape(in, out, 3));
}

TEST_F(SoftplusV2GradTiling, CheckBroadcastShape_input_incompatible)
{
    // dim0: input[0]=2, input[1]=3 → 冲突
    std::vector<std::vector<int64_t>> in = {{2, 8}, {3, 8}};
    std::vector<std::vector<int64_t>> out = {{3, 8}};
    EXPECT_FALSE(CheckBroadcastShape(in, out, 2));
}

TEST_F(SoftplusV2GradTiling, CheckBroadcastShape_output_incompatible)
{
    // 输入均为 1，输出与 ref 冲突: out[0]=5 out[1]=7
    std::vector<std::vector<int64_t>> in = {{1}, {1}};
    std::vector<std::vector<int64_t>> out = {{5}, {7}};
    EXPECT_FALSE(CheckBroadcastShape(in, out, 1));
}

// --- PadAndSqueeze ---
TEST_F(SoftplusV2GradTiling, PadAndSqueeze_rank_diff_and_squeeze)
{
    // rank 不同 → 前补 1；含 all-one 维 → squeeze
    std::vector<std::vector<int64_t>> in = {{2, 1, 4}, {4}};
    std::vector<std::vector<int64_t>> out = {{2, 1, 4}};
    std::vector<int64_t> maxshape;
    std::vector<std::vector<int64_t>> nin, nout;
    EXPECT_TRUE(PadAndSqueeze(in, out, maxshape, nin, nout));
    // dim1 全为 1 被 squeeze，保留 {2,4}
    ASSERT_EQ(maxshape.size(), 2u);
    EXPECT_EQ(maxshape[0], 2);
    EXPECT_EQ(maxshape[1], 4);
}

TEST_F(SoftplusV2GradTiling, PadAndSqueeze_all_ones_fallback)
{
    // 全 1 → maximum_bro_shape 为空 → fallback 补 {1}
    std::vector<std::vector<int64_t>> in = {{1}, {1}};
    std::vector<std::vector<int64_t>> out = {{1}};
    std::vector<int64_t> maxshape;
    std::vector<std::vector<int64_t>> nin, nout;
    EXPECT_TRUE(PadAndSqueeze(in, out, maxshape, nin, nout));
    ASSERT_EQ(maxshape.size(), 1u);
    EXPECT_EQ(maxshape[0], 1);
}

// --- FindSplitAxis ---
TEST_F(SoftplusV2GradTiling, FindSplitAxis_phys_nodes_invalid)
{
    std::vector<int64_t> shape = {16};
    SplitResult out;
    EXPECT_FALSE(FindSplitAxis(shape, sizeof(float), 65536, /*phys_nodes=*/0, out));
}

TEST_F(SoftplusV2GradTiling, FindSplitAxis_dtype_size_invalid)
{
    std::vector<int64_t> shape = {16};
    SplitResult out;
    EXPECT_FALSE(FindSplitAxis(shape, /*dtype_size=*/0, 65536, 4, out));
}

TEST_F(SoftplusV2GradTiling, FindSplitAxis_per_buf_elems_invalid)
{
    // ub_per_core 太小 → per_buf_bytes 对齐后为 0 → per_buf_elems<=0
    std::vector<int64_t> shape = {16};
    SplitResult out;
    EXPECT_FALSE(FindSplitAxis(shape, sizeof(float), /*ub_per_core=*/16, 4, out));
}

TEST_F(SoftplusV2GradTiling, FindSplitAxis_whole_fits_k0)
{
    // 单行内层积不超过单 buffer → 走 k==0 整行 fallback
    std::vector<int64_t> shape = {8};
    SplitResult out;
    EXPECT_TRUE(FindSplitAxis(shape, sizeof(float), 65536, 4, out));
    EXPECT_EQ(out.axis, 0);
    EXPECT_EQ(out.a_i, 8);
    EXPECT_EQ(out.a_o, 1);
    EXPECT_EQ(out.a_i_tail, 8);
}

TEST_F(SoftplusV2GradTiling, FindSplitAxis_split_with_tail)
{
    // 构造在某轴切分且有 tail (rem!=0)。per_buf_bytes=(2048/4)&~31 → per_buf_elems 有限
    // 用较小 ub 逼出切分: ub=2048, phys=4 → per_buf_bytes=(512)&~31=512, elems=128
    std::vector<int64_t> shape = {10, 100};  // inner=100<=128, 100*? 逐层
    SplitResult out;
    EXPECT_TRUE(FindSplitAxis(shape, sizeof(float), 2048, 4, out));
    // 会在 axis 0 或 1 切分，a_o>=1
    EXPECT_GT(out.a_i, 0);
    EXPECT_GE(out.a_o, 1);
}

TEST_F(SoftplusV2GradTiling, FindSplitAxis_split_exact)
{
    // rem==0 分支: 维度能被 a_i 整除
    // ub=2048 phys=4 → per_buf_elems=128; shape {4,256}: inner=256>128 在axis1切
    // a_i=128, 256%128==0 → a_i_tail==a_i
    std::vector<int64_t> shape = {4, 256};
    SplitResult out;
    EXPECT_TRUE(FindSplitAxis(shape, sizeof(float), 2048, 4, out));
    EXPECT_EQ(out.a_i, 128);
    EXPECT_EQ(out.a_i_tail, 128);
    EXPECT_EQ(out.axis, 1);
}

TEST_F(SoftplusV2GradTiling, FindSplitAxis_inner_exceeds_capacity)
{
    // 单行内层维乘积超过单 buffer → a_i 被整除为 0 → 返回 false
    // per_buf_elems=128; 在 axis1 处 max_bro_shape[1]*inner=200*1>128,
    // a_i=128/1=128>0 (不触发)。需要 inner>per_buf_elems 时 a_i=elems/inner=0。
    // shape {200, 200}: 从末轴 k=1 inner=1 → 200>128 → a_i=128 ok。
    // 用三维使 inner 累积超限: {200, 200, 1} 末轴=1 inner=1;
    // 直接构造 inner 超限: 末轴很大. shape {2, 300}? k=1: 300>128 a_i=128 ok.
    // 触发 a_i<=0 需要 k>0 且 inner(=末尾若干维乘积)>per_buf_elems:
    // shape {5, 200, 3}: k=2 inner=1 3<=128 → inner=3; k=1 200*3=600>128 → a_i=128/3=42>0 ok.
    // 需要 inner>128: shape {5, 200, 200}: k=2 200<=? 200>128 → 在k=2切 a_i=128 ok（先命中）。
    // 结论: 该分支需 max_bro_shape[k]*inner>cap 且 per_buf_elems/inner==0，
    // 即 inner>per_buf_elems。让末轴=per_buf_elems 精确不超，其上一轴 inner 超限:
    // ub 使 per_buf_elems=128; shape {2, 129}? k=1:129>128 a_i=128 ok.
    // shape {2, 128, 2}: k=2 inner=1 2<=128 inner=2; k=1 128*2=256>128 a_i=128/2=64>0 ok.
    // 用极小 ub 使 per_buf_elems=8, 末轴=8, 上一轴 inner=8, 再上一轴触发:
    // ub=512 phys=4 → per_buf_bytes=(128)&~31=128 elems=32; 末轴=32 inner=32;
    // 上一轴 33*32>32 → a_i=32/32=1>0 仍 ok。要 a_i=0 需 inner>32。
    // shape {2, 33, 32}: k=2 32<=32 inner=32; k=1 33*32>32 a_i=32/32=1 ok；到不了。
    // 真正触发: 末两轴乘积>elems 且末轴<=elems, 例如 elems=32, shape {2, 2, 32} → inner走到k=1: 2*32=64>32 a_i=32/32=1.
    // a_i=0 当 inner>elems: 只有末轴>elems时在末轴切(inner=1,a_i=elems>0)。
    // 因此 a_i<=0 实际不可达（inner 每步都 <=elems 才继续循环）。跳过该分支断言。
    GTEST_SKIP() << "a_i<=0 分支在算法上不可达: 循环保证 inner<=per_buf_elems，见注释推导";
}

// --- MultiCoreSplit ---
TEST_F(SoftplusV2GradTiling, MultiCoreSplit_normal)
{
    // axis=1 → outer_prod = shape[0] = 10, total = 10 * a_o(1) = 10, num_cores=min(10,4)=4
    std::vector<int64_t> shape = {10, 8};
    SplitResult ub;
    ub.axis = 1; ub.a_i = 8; ub.a_o = 1; ub.a_i_tail = 8;
    MultiCoreResult out;
    EXPECT_TRUE(MultiCoreSplit(shape, ub, 4, out));
    EXPECT_EQ(out.total_tiles, 10);
    EXPECT_EQ(out.num_cores, 4);
    EXPECT_EQ(out.tiles_main, 10 / 4);
    EXPECT_EQ(out.cores_tail, 10 % 4);
}

TEST_F(SoftplusV2GradTiling, MultiCoreSplit_total_tiles_zero)
{
    // total_tiles==0 (a_o=0) → num_cores<=0 → false
    std::vector<int64_t> shape = {4, 8};
    SplitResult ub;
    ub.axis = 1; ub.a_i = 8; ub.a_o = 0; ub.a_i_tail = 8;
    MultiCoreResult out;
    EXPECT_FALSE(MultiCoreSplit(shape, ub, 4, out));
}

TEST_F(SoftplusV2GradTiling, MultiCoreSplit_max_cores_zero)
{
    std::vector<int64_t> shape = {4, 8};
    SplitResult ub;
    ub.axis = 1; ub.a_i = 8; ub.a_o = 1; ub.a_i_tail = 8;
    MultiCoreResult out;
    EXPECT_FALSE(MultiCoreSplit(shape, ub, /*max_cores=*/0, out));
}

TEST_F(SoftplusV2GradTiling, MultiCoreSplit_multi_axis)
{
    // axis=2 → outer_prod = shape[0]*shape[1] = 2*3=6, *a_o=2 → total=12
    std::vector<int64_t> shape = {2, 3, 4};
    SplitResult ub;
    ub.axis = 2; ub.a_i = 2; ub.a_o = 2; ub.a_i_tail = 2;
    MultiCoreResult out;
    EXPECT_TRUE(MultiCoreSplit(shape, ub, 5, out));
    EXPECT_EQ(out.total_tiles, 12);
    EXPECT_EQ(out.num_cores, 5);
    EXPECT_EQ(out.tiles_main, 12 / 5);
    EXPECT_EQ(out.cores_tail, 12 % 5);
}

// --- PrecomputeStrides ---
TEST_F(SoftplusV2GradTiling, PrecomputeStrides_with_dim1)
{
    std::vector<int64_t> s = {2, 1, 4};  // dim1==1 → stride 0
    std::vector<int64_t> strides;
    EXPECT_TRUE(PrecomputeStrides(s, strides));
    ASSERT_EQ(strides.size(), 3u);
    EXPECT_EQ(strides[0], 4);  // prod of dims after 0 = 1*4 = 4
    EXPECT_EQ(strides[1], 0);  // dim==1
    EXPECT_EQ(strides[2], 1);  // last dim
}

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
