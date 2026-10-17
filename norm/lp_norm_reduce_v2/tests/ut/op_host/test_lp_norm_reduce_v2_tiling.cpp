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
 * \file test_lp_norm_reduce_v2_tiling.cpp
 * \brief LpNormReduceV2 tiling 单元测试
 *
 * 覆盖：
 * - 正常归约（尾部轴 / 非尾部轴 / 全归约）下的 TilingData 轴融合（outer/inner/r_total）、
 *   TilingKey 路由（p 模式 × inner 通路）、BlockDim 与 workspace；
 * - p 模式路由：0/1/2/3.5/+inf 哨兵/-inf 哨兵 产生互异的 TilingKey（编码 mode | inner<<3）；
 * - 非法输入拒绝：dtype 白名单外、rank>8、负 p、非连续 axes、空归约维（R==0）、axes 越界；
 * - 空输出（非归约维为 0）：成功 + 空转。
 */
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <vector>

#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "test_cube_util.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;
using namespace ge;
using namespace ut_util;

class LpNormReduceV2Tiling : public testing::Test {
public:
    static void SetUpTestCase() { cout << "LpNormReduceV2Tiling SetUp" << endl; }
    static void TearDownTestCase() { cout << "LpNormReduceV2Tiling TearDown" << endl; }
};

struct LpNormReduceV2CompileInfo {};

namespace {
// TilingData 原始布局（与生成的 LpNormReduceV2Tiling_tiling.h 字段序一致）：
//   int64_t outer; int64_t inner; int64_t r_total; float p_val;
struct RawTiling {
    int64_t outer;
    int64_t inner;
    int64_t r_total;
    float p_val;
    int64_t mid_total;
    int64_t mid_d0;
    int64_t mid_d1;
    int64_t mid_d2;
    int64_t mid_d3;
    int64_t mid_d4;
    int64_t mid_d5;
    int64_t mid_s0;
    int64_t mid_s1;
    int64_t mid_s2;
    int64_t mid_s3;
    int64_t mid_s4;
    int64_t mid_s5;
    int64_t o_stride_b;
    int64_t o_stride_e;
    int64_t seg0_len;
    int64_t seg0_stride;
    int64_t seg1_len;
    int64_t seg1_stride;
    int64_t seg2_len;
    int64_t seg2_stride;
    int64_t seg3_len;
    int64_t seg3_stride;
    int64_t seg4_len;
    int64_t seg4_stride;
    int64_t seg5_len;
    int64_t seg5_stride;
};

struct RunResult {
    bool executed = false; // tilingFunc != nullptr 且被调用
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint64_t blockDim = 0;
    vector<size_t> workspaces;
    RawTiling raw{};
    fe::PlatFormInfos plat;
    RunResult() { plat.Init(); } // faker 平台需要 Init（add_rms_norm_dynamic_quant UT 同款）
};

gert::StorageShape MakeStorageShape(const vector<int64_t>& dims)
{
    gert::StorageShape s;
    for (auto d : dims) {
        s.MutableOriginShape().AppendDim(d);
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

// 与 lp_norm_v2 UT 相同的 fake 平台信息装配
void SetupFakePlatform(gert::TilingContext* context)
{
    string compileInfoString = R"({
        "hardware_info": {
            "UB_SIZE": 253952,
            "CORE_NUM": 64,
            "socVersion": "Ascend950"
        }
    })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    // 本算子 tiling 读取 AIV 核数（GetCoreNumAiv，对应 VectorCore 计数）
    context->GetPlatformInfo()->SetCoreNumByCoreType("VectorCore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
}

RunResult RunTiling(const vector<int64_t>& xShape, ge::DataType dtype, float p, const vector<int64_t>& axes,
                    bool keepdim)
{
    RunResult rr;
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("LpNormReduceV2");
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return rr;
    }
    rr.executed = true;

    LpNormReduceV2CompileInfo compileInfo;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto wsHoler = gert::ContinuousVector::Create<size_t>(16);
    auto* wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHoler.get());

    vector<int64_t> yShape;
    {
        const int64_t rank = static_cast<int64_t>(xShape.size());
        set<int64_t> red;
        if (axes.empty()) {
            for (int64_t i = 0; i < rank; i++)
                red.insert(i);
        } else {
            for (auto a : axes)
                red.insert(a < 0 ? a + rank : a);
        }
        for (int64_t i = 0; i < rank; i++) {
            if (red.count(i) == 0)
                yShape.push_back(xShape[i]);
        }
        if (yShape.empty())
            yShape.push_back(1);
    }
    gert::StorageShape x = MakeStorageShape(xShape);
    gert::StorageShape y = MakeStorageShape(yShape);

    vector<int64_t> axesNorm;
    for (auto a : axes)
        axesNorm.push_back(a < 0 ? a + static_cast<int64_t>(xShape.size()) : a);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&x})
                      .OutputShapes({&y})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&rr.plat))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"p", Ops::NN::AnyValue::CreateFrom<float>(p)},
                                  {"axes", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(axes)},
                                  {"keepdim", Ops::NN::AnyValue::CreateFrom<bool>(keepdim)},
                                  {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.0f)}})
                      .TilingData(tilingData.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    SetupFakePlatform(context);

    rr.status = opImpl->tiling(context);
    rr.tilingKey = context->GetTilingKey();
    rr.blockDim = context->GetBlockDim();
    size_t* ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        rr.workspaces.push_back(ws[0]);
    }
    // CreateCap 返回 [TilingData header][data]；结构体数据从 GetData() 开始
    auto* td = reinterpret_cast<gert::TilingData*>(tilingData.get());
    (void)memcpy(&rr.raw, td->GetData(), sizeof(rr.raw));
    return rr;
}
} // namespace

// ---------------------------------------------------------------------------
// 正常路径：轴融合 + tiling data + workspace
// ---------------------------------------------------------------------------
TEST_F(LpNormReduceV2Tiling, suffix_axis_fusion)
{
    // x=[2,3,4], axes=[-1] -> outer=6, R=4, inner=1（通路1），key = 2(P2)|0<<3
    auto rr = RunTiling({2, 3, 4}, ge::DT_FLOAT, 2.0f, {-1}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rr.raw.outer, 6);
    EXPECT_EQ(rr.raw.inner, 1);
    EXPECT_EQ(rr.raw.r_total, 4);
    EXPECT_FLOAT_EQ(rr.raw.p_val, 2.0f);
    EXPECT_EQ(rr.tilingKey, 2UL);
    ASSERT_EQ(rr.workspaces.size(), 1UL);
    EXPECT_EQ(rr.workspaces[0], 0UL);
}

TEST_F(LpNormReduceV2Tiling, middle_axis_fusion)
{
    // x=[5,40,7], axes=[1] -> outer=5, R=40, inner=7（通路2），key = 2|1<<3 = 10
    auto rr = RunTiling({5, 40, 7}, ge::DT_FLOAT, 2.0f, {1}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rr.raw.outer, 5);
    EXPECT_EQ(rr.raw.inner, 7);
    EXPECT_EQ(rr.raw.r_total, 40);
    EXPECT_EQ(rr.tilingKey, 10UL);
}

TEST_F(LpNormReduceV2Tiling, all_reduce_and_empty_axes)
{
    // axes 空 -> 全轴归约；x=[17,63] -> outer=1, R=1071
    auto rr = RunTiling({17, 63}, ge::DT_FLOAT, 2.0f, {}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rr.raw.outer, 1);
    EXPECT_EQ(rr.raw.inner, 1);
    EXPECT_EQ(rr.raw.r_total, 1071);
}

// ---------------------------------------------------------------------------
// p 模式路由：互异 TilingKey（编码：mode | inner<<3 | multiseg<<4）
// ---------------------------------------------------------------------------
TEST_F(LpNormReduceV2Tiling, mode_routing_keys)
{
    const vector<float> ps = {0.0f, 1.0f, 2.0f, 3.5f, 2147483647.0f, -2147483648.0f};
    const vector<uint64_t> expectKeys = {0, 1, 2, 5, 3, 4};
    set<uint64_t> keys;
    for (size_t i = 0; i < ps.size(); i++) {
        auto rr = RunTiling({8, 128}, ge::DT_FLOAT, ps[i], {-1}, false);
        ASSERT_TRUE(rr.executed) << "p=" << ps[i];
        ASSERT_EQ(rr.status, ge::GRAPH_SUCCESS) << "p=" << ps[i];
        EXPECT_EQ(rr.tilingKey, expectKeys[i]) << "p=" << ps[i];
        keys.insert(rr.tilingKey);
        if (ps[i] == 3.5f) {
            EXPECT_FLOAT_EQ(rr.raw.p_val, 3.5f); // PGen 运行时 p_val 透传
        }
    }
    EXPECT_EQ(keys.size(), ps.size());
}

TEST_F(LpNormReduceV2Tiling, block_dim_capped_by_cores)
{
    // outer=1024 -> row_tiles=64；BlockDim = min(核数, 64)
    auto rr = RunTiling({1024, 16}, ge::DT_FLOAT, 2.0f, {-1}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_LE(rr.blockDim, 64UL);
    EXPECT_GE(rr.blockDim, 1UL);
}

// ---------------------------------------------------------------------------
// 非法输入拒绝
// ---------------------------------------------------------------------------
TEST_F(LpNormReduceV2Tiling, reject_bad_dtype)
{
    auto rr = RunTiling({8, 128}, ge::DT_DOUBLE, 2.0f, {-1}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_FAILED);
}

TEST_F(LpNormReduceV2Tiling, reject_rank_gt8)
{
    auto rr = RunTiling({1, 1, 1, 1, 1, 1, 1, 1, 1}, ge::DT_FLOAT, 2.0f, {-1}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_FAILED);
}

TEST_F(LpNormReduceV2Tiling, negative_p_routes_to_pgen)
{
    // 负 p 不拒绝（与 canndev 对齐）：走 PGen log-exp（mode=5）
    auto rr = RunTiling({8, 128}, ge::DT_FLOAT, -1.5f, {-1}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rr.tilingKey, 5UL); // Mode=5(PGen), Inner=0, MultiSeg=0
}

TEST_F(LpNormReduceV2Tiling, noncontiguous_axes_multiseg)
{
    // axes={0,2} 非连续 -> 多段通路：单轴段 [0]+[2]、mid=轴1
    // x=[3,17,4] -> outer=1, mid=17, R=4(最内段=轴2), inner=1
    auto rr = RunTiling({3, 17, 4}, ge::DT_FLOAT, 2.0f, {0, 2}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rr.raw.outer, 1);
    EXPECT_EQ(rr.raw.mid_total, 17);
    EXPECT_EQ(rr.raw.r_total, 4);
    EXPECT_EQ(rr.raw.inner, 1);
    EXPECT_EQ(rr.raw.seg0_len, 3); // 外层段[0,0]
    EXPECT_EQ(rr.raw.seg1_len, 0); // 无第二外层段（轴2 是最内段）
    EXPECT_EQ(rr.raw.seg2_len, 0);
    // key = Mode(2) | Inner(path2=1)<<3 | MultiSeg(1)<<4 = 2|8|16 = 26
    EXPECT_EQ(rr.tilingKey, 26UL);
}

TEST_F(LpNormReduceV2Tiling, noncontiguous_three_segments)
{
    // axes={0,2,4} of rank5 -> 外层段 0/2 + 最内段 4；mid=轴1,3
    auto rr = RunTiling({2, 3, 4, 5, 6}, ge::DT_FLOAT, 1.0f, {0, 2, 4}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rr.raw.outer, 1);
    EXPECT_EQ(rr.raw.mid_total, 15); // 3*5
    EXPECT_EQ(rr.raw.r_total, 6);    // 轴4
    EXPECT_EQ(rr.raw.inner, 1);
    EXPECT_EQ(rr.raw.seg0_len, 2); // 轴0
    EXPECT_EQ(rr.raw.seg1_len, 4); // 轴2
    EXPECT_EQ(rr.raw.seg2_len, 0); // 外层段上限3：轴0/2 两层
    // key = Mode(1) | 8 | 16 = 25
    EXPECT_EQ(rr.tilingKey, 25UL);
}

TEST_F(LpNormReduceV2Tiling, reject_empty_reduce_dim)
{
    // 归约维长度 0（R==0）-> 拒绝
    auto rr = RunTiling({8, 0}, ge::DT_FLOAT, 2.0f, {-1}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_FAILED);
}

TEST_F(LpNormReduceV2Tiling, reject_axes_out_of_range)
{
    auto rr = RunTiling({2, 3}, ge::DT_FLOAT, 2.0f, {5}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_FAILED);
}

// ---------------------------------------------------------------------------
// 空输出（非归约维为 0）：成功 + 空转
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// P1（6 槽容量）：rank<=8 内 axes 无限制——原 >3 拒绝用例翻转为正向。
// 外层段/mid 轴上限 6 恰好覆盖 rank<=8 的全部合法轴集合（segs<=6、mid<=6），
// 超限分支仅在 MAX_RANK 提升后可达，作为防御性校验保留。
// ---------------------------------------------------------------------------
TEST_F(LpNormReduceV2Tiling, support_outer_segs_6)
{
    // rank=8, axes={0,1,2,3,5,6,7}: 最内=7, 外层段 6 个（容量边界）
    // 段长 = 轴0/1/2/3/5/6 的长度 2,2,2,2,3,2；mid=轴4(len 2)；R=shape[7]=2
    auto rr = RunTiling({2, 2, 2, 2, 2, 3, 2, 2}, ge::DT_FLOAT, 2.0f, {0, 1, 2, 3, 5, 6, 7}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rr.raw.outer, 1);
    EXPECT_EQ(rr.raw.mid_total, 2);
    EXPECT_EQ(rr.raw.r_total, 2);
    EXPECT_EQ(rr.raw.seg0_len, 2); // 轴0
    EXPECT_EQ(rr.raw.seg1_len, 2); // 轴1
    EXPECT_EQ(rr.raw.seg2_len, 2); // 轴2
    EXPECT_EQ(rr.raw.seg3_len, 2); // 轴3
    EXPECT_EQ(rr.raw.seg4_len, 3); // 轴5
    EXPECT_EQ(rr.raw.seg5_len, 2); // 轴6（第 6 槽）
    EXPECT_EQ(rr.tilingKey, 42UL); // P2 | path2<<3 | deep_ms(2)<<4
}

TEST_F(LpNormReduceV2Tiling, support_mid_axes_4)
{
    // axes={0,5} of rank 6: 夹层非归约轴 = 轴 1,2,3,4 = 4 个（超出旧 3 槽）
    // 混合进制（低位=最后 mid 轴）：d0=轴4(6), d1=轴3(5), d2=轴2(4), d3=轴1(3)
    auto rr = RunTiling({2, 3, 4, 5, 6, 2}, ge::DT_FLOAT, 2.0f, {0, 5}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rr.raw.mid_total, 360); // 3*4*5*6
    EXPECT_EQ(rr.raw.r_total, 2);
    EXPECT_EQ(rr.raw.seg0_len, 2); // 轴0
    EXPECT_EQ(rr.raw.mid_d0, 6);   // 轴4
    EXPECT_EQ(rr.raw.mid_d1, 5);   // 轴3
    EXPECT_EQ(rr.raw.mid_d2, 4);   // 轴2
    EXPECT_EQ(rr.raw.mid_d3, 3);   // 轴1（第 4 槽）
    EXPECT_EQ(rr.raw.mid_d4, 1);   // 无第 5 mid 轴
    EXPECT_EQ(rr.raw.mid_d5, 1);
    EXPECT_EQ(rr.tilingKey, 42UL); // P2 | path2<<3 | deep_ms(2)<<4
}

// ---------------------------------------------------------------------------
// P2：≥2 前缀轴时 y 布局正确（outer=全部前缀轴乘积）
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// 前缀轴合并进 mid 后用满 5 槽（原 >3 容量拒绝用例翻转）
// rank=8, axes=[4,6]: 夹层={5}，前缀={0,1,2,3} >=2 全部并入 mid -> mid 5 轴
// 混合进制（低位=最后 mid 轴，原轴序 prefix 在夹层前）：
// d0=轴5(7), d1=轴3(5), d2=轴2(4), d3=轴1(3), d4=轴0(2)
// ---------------------------------------------------------------------------
TEST_F(LpNormReduceV2Tiling, support_prefix_merge_5_mid_axes)
{
    auto rr = RunTiling({2, 3, 4, 5, 6, 7, 8, 9}, ge::DT_FLOAT, 2.0f, {4, 6}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rr.raw.outer, 1);       // >=2 前缀轴 -> 全并入 mid, 行=1
    EXPECT_EQ(rr.raw.mid_total, 840); // 2*3*4*5*7
    EXPECT_EQ(rr.raw.r_total, 8);     // 轴6
    EXPECT_EQ(rr.raw.inner, 9);       // 轴7
    EXPECT_EQ(rr.raw.seg0_len, 6);    // 轴4
    EXPECT_EQ(rr.raw.mid_d0, 7);      // 轴5
    EXPECT_EQ(rr.raw.mid_d1, 5);      // 轴3
    EXPECT_EQ(rr.raw.mid_d2, 4);      // 轴2
    EXPECT_EQ(rr.raw.mid_d3, 3);      // 轴1
    EXPECT_EQ(rr.raw.mid_d4, 2);      // 轴0（第 5 槽）
    EXPECT_EQ(rr.raw.mid_d5, 1);
    EXPECT_EQ(rr.tilingKey, 42UL); // P2 | path2<<3 | deep_ms(2)<<4
}

// rank=7, axes=[3,5]: 夹层={4}，前缀={0,1,2} 3 个 >=2 全并入 mid -> mid=4 轴
// （旧 3 槽容量拒绝用例翻转：现 4 槽合法）
// 混合进制（低位=最后 mid 轴）：d0=轴4(6), d1=轴2(4), d2=轴1(3), d3=轴0(2)
TEST_F(LpNormReduceV2Tiling, support_prefix3_interleaved1_4_mid)
{
    auto rr = RunTiling({2, 3, 4, 5, 6, 7, 8}, ge::DT_FLOAT, 2.0f, {3, 5}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rr.raw.outer, 1);
    EXPECT_EQ(rr.raw.mid_total, 144); // 2*3*4*6
    EXPECT_EQ(rr.raw.r_total, 7);     // 轴5
    EXPECT_EQ(rr.raw.inner, 8);       // 轴6
    EXPECT_EQ(rr.raw.seg0_len, 5);    // 轴3
    EXPECT_EQ(rr.raw.mid_d0, 6);      // 轴4
    EXPECT_EQ(rr.raw.mid_d1, 4);      // 轴2
    EXPECT_EQ(rr.raw.mid_d2, 3);      // 轴1
    EXPECT_EQ(rr.raw.mid_d3, 2);      // 轴0
    EXPECT_EQ(rr.raw.mid_d4, 1);
    EXPECT_EQ(rr.tilingKey, 42UL); // P2 | path2<<3 | deep_ms(2)<<4
}

TEST_F(LpNormReduceV2Tiling, prefix_2axes_y_layout)
{
    // x=[2,3,4,5,6] axes={2,4}: 非归约={0,1,3,5}, y=[2,3,5,6]
    // 前缀轴=[0,1]（2 个 >= 2）-> 全部并入 mid, outer=1
    // mid = 轴0(2) * 轴1(3) * 轴3(5) = 30, inner = 轴5(6)
    auto rr = RunTiling({2, 3, 4, 5, 6}, ge::DT_FLOAT, 2.0f, {2, 4}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rr.raw.outer, 1);      // >=2 前缀轴 -> 全并入 mid, 行=1
    EXPECT_EQ(rr.raw.mid_total, 30); // 2*3*5（前缀轴0,1 + 夹层轴3）
    EXPECT_EQ(rr.raw.inner, 1);      // innermostAxis=4 是最后一个轴，无后缀轴
    EXPECT_EQ(rr.raw.r_total, 6);    // 轴 4（最内归约轴）
    EXPECT_EQ(rr.raw.seg0_len, 4);   // 轴 2（外层段）
}

// ---------------------------------------------------------------------------
// P4：非最内归约轴长度 0 -> 拒绝（x.numel==0 统一拦截）
// ---------------------------------------------------------------------------
TEST_F(LpNormReduceV2Tiling, reject_noninnermost_axis_zero)
{
    // x=[0,4,5,6] axes={0,2}: x.numel=0, 轴 0 长度为 0
    auto rr = RunTiling({0, 4, 5, 6}, ge::DT_FLOAT, 2.0f, {0, 2}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_FAILED);
}

TEST_F(LpNormReduceV2Tiling, empty_output_noop)
{
    auto rr = RunTiling({0, 16}, ge::DT_FLOAT, 2.0f, {-1}, false);
    ASSERT_TRUE(rr.executed);
    EXPECT_EQ(rr.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(rr.blockDim, 1UL);
    // TilingData 须填充良性值（outer=0 -> row_tiles=0 主循环空转）：未填充时
    // kernel 读到未定义 outer/r_total，野值访问 GM 触发 VEC_ERROR（ST 实测）
    EXPECT_EQ(rr.raw.outer, 0);
    EXPECT_EQ(rr.raw.inner, 1);
    EXPECT_EQ(rr.raw.r_total, 1);
    EXPECT_FLOAT_EQ(rr.raw.p_val, 2.0f);
    EXPECT_EQ(rr.tilingKey, 2UL);
}
