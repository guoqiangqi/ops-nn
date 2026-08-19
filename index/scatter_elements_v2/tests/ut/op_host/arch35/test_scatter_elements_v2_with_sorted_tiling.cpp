/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file test_scatter_elements_v2_with_sorted_tiling.cpp
 * \brief
 *        WithSorted（确定性 add 方案A）tiling 的单测：验证 2xxxxxx tilingKey 前缀提升、
 *        方案A（索引总数切核）触发条件、shapeMode / keySize / countMode / workspace 布局。
 *        通过 gert::OpImplRegistry 驱动完整 TilingRegistry -> ScatterElementsV2AscTiling 链路，
 *        平台信息对齐 Ascend950（Short_SoC_version=Ascend950, NpuArch=3510）。
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/scatter_elements_v2_base_tiling.h"
#include "../../../../op_host/arch35/scatter_elements_v2_asc_tiling.h"

using namespace std;
using namespace ge;

class ScatterElementsV2WithSortedTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterElementsV2WithSortedTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ScatterElementsV2WithSortedTiling TearDown" << std::endl; }
};

struct WithSortedTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
    uint64_t indicesTotalNum = 0;
    uint64_t keySize = 0;
    int32_t shapeMode = -1;
    int32_t dimNormalized = -1;
    int64_t varAxisDim = 0;
    uint32_t numTileData = 0;
    uint32_t tileCount = 0;
    uint32_t activeCores = 0;
    uint32_t tmpUbSize = 0;
    uint32_t isSingleCore = 0;
    uint64_t wsLinearIdxOff = 0;
    uint64_t wsSortedOff = 0;
    uint64_t wsPermOff = 0;
    uint64_t wsSrcPosOff = 0;
};

static void RunWithSortedTilingCase(ge::DataType inputDtype, ge::DataType indicesDtype,
                                    ge::DataType updatesDtype, gert::StorageShape& inputShape,
                                    gert::StorageShape& indicesShape, gert::StorageShape& updatesShape, int64_t axis,
                                    const std::string& reduction, int32_t deterministic,
                                    WithSortedTilingResult& result)
{
    std::string op_type("ScatterElementsV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    map<string, string> npuarchs = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ScatterElementsV2CompileInfoArch35 compile_info;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", npuarchs);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto ws_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(ws_holder.get());
    ASSERT_NE(param, nullptr);
    gert::StorageShape output_shape = inputShape;
    // DeterministicInfo 用"值重载"直接传 0/1。若传指针 `&flag` 会命中指针重载，
    // 内部把地址 reinterpret_cast 成整型再交给 Deterministic()，栈地址不是 0/1，
    // 校验 "expect 0 or 1" 失败导致 isDeterministic_=0，方案A/前缀提升全被跳过。

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&inputShape, &indicesShape, &updatesShape})
                      .OutputShapes({&output_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, updatesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .DeterministicInfo(deterministic)
                      .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(axis)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<string>(reduction)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", npuarchs);

    result.status = tiling_func(tiling_context);
    if (result.status != ge::GRAPH_SUCCESS) {
        return;
    }
    result.tilingKey = tiling_context->GetTilingKey();
    result.blockDim = tiling_context->GetBlockDim();
    result.workspaceSize = *tiling_context->GetWorkspaceSizes(0);

    auto raw = tiling_context->GetRawTilingData();
    if (raw != nullptr && raw->GetData() != nullptr) {
        const char* base = reinterpret_cast<const char*>(raw->GetData());
        const int64_t* p64 = reinterpret_cast<const int64_t*>(base);
        // TilingData 布局见 ScatterElementsV2AscTilingData 定义顺序（TILING_DATA_FIELD_DEF 按类型大小对齐）：
        // [0-6] dataStride, [7-13] indicesStride, [14-20] updatesStride (各 7 x uint64 / 每字段 56B)
        // 168B 起 int64 段：[21] loopLength ... [33] isDeterministic (13 x int64)
        // [34] rank(int16)+dim(int16)+sortSharedBufSize(uint32) 共享一个 8 字节字 (272B)
        // [35] indicesTotalNum (280B), [36] keySize (288B)
        // [37] shapeMode(int32)+dimNormalized(int32) (296B)
        // [38] varAxisDim (304B)
        // 312B 起 uint32 段：[39] numTileData, [40] tileCount, [41] activeCores, [42] tmpUbSize, [43] isSingleCore
        // 336B 起 uint64 段：[42] wsLinearIdxOff, [43] wsSortedOff, [44] wsPermOff, [45] wsSrcPosOff
        result.indicesTotalNum = static_cast<uint64_t>(p64[35]);
        result.keySize = static_cast<uint64_t>(p64[36]);
        result.shapeMode = static_cast<int32_t>(*reinterpret_cast<const int32_t*>(base + 296));
        result.dimNormalized = static_cast<int32_t>(*reinterpret_cast<const int32_t*>(base + 300));
        result.varAxisDim = p64[38];
        result.numTileData = *reinterpret_cast<const uint32_t*>(base + 312);
        result.tileCount = *reinterpret_cast<const uint32_t*>(base + 316);
        result.activeCores = *reinterpret_cast<const uint32_t*>(base + 320);
        result.tmpUbSize = *reinterpret_cast<const uint32_t*>(base + 324);
        result.isSingleCore = *reinterpret_cast<const uint32_t*>(base + 328);
        result.wsLinearIdxOff = static_cast<uint64_t>(p64[42]);
        result.wsSortedOff = static_cast<uint64_t>(p64[43]);
        result.wsPermOff = static_cast<uint64_t>(p64[44]);
        result.wsSrcPosOff = static_cast<uint64_t>(p64[45]);
    }
}

// ============================================================
// 1D 大 N SUBSET（data 轴维 > indices 轴维）：方案A稳定触发 -> 2xxxxxx 前缀
// ============================================================
TEST_F(ScatterElementsV2WithSortedTiling, test_with_sorted_fp32_dim1_subset)
{
    gert::StorageShape data_shape = {{130000}, {130000}};
    gert::StorageShape indices_shape = {{100000}, {100000}};
    gert::StorageShape updates_shape = {{100000}, {100000}};
    WithSortedTilingResult r;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, data_shape, indices_shape,
                                     updates_shape, 0, "add", 1, r);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, 2000100UL);  // UINT32/IDX32/ADD/FP32 + WS 前缀
    EXPECT_GT(r.blockDim, 1U);
    EXPECT_GT(r.workspaceSize, 0UL);
    EXPECT_EQ(r.indicesTotalNum, 100000UL);
    EXPECT_EQ(r.keySize, 4UL);          // 100000 <= INT32_MAX -> keySize=4
    EXPECT_EQ(r.shapeMode, 1);          // 130000 != 100000 -> SUBSET
    EXPECT_EQ(r.dimNormalized, 0);
    EXPECT_EQ(r.varAxisDim, 130000);    // data 在 scatter 轴尺寸
    EXPECT_GT(r.wsSrcPosOff, 0UL);      // shapeMode=1(SUBSET) 时有 srcPos 段
}

TEST_F(ScatterElementsV2WithSortedTiling, test_with_sorted_fp16_dim1_subset)
{
    gert::StorageShape data_shape = {{130000}, {130000}};
    gert::StorageShape indices_shape = {{100000}, {100000}};
    gert::StorageShape updates_shape = {{100000}, {100000}};
    WithSortedTilingResult r;
    RunWithSortedTilingCase(ge::DT_FLOAT16, ge::DT_INT32, ge::DT_FLOAT16, data_shape, indices_shape,
                                     updates_shape, 0, "add", 1, r);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, 2000101UL);  // FP16
    EXPECT_EQ(r.shapeMode, 1);
}

TEST_F(ScatterElementsV2WithSortedTiling, test_with_sorted_bf16_dim1_subset)
{
    gert::StorageShape data_shape = {{130000}, {130000}};
    gert::StorageShape indices_shape = {{100000}, {100000}};
    gert::StorageShape updates_shape = {{100000}, {100000}};
    WithSortedTilingResult r;
    RunWithSortedTilingCase(ge::DT_BF16, ge::DT_INT32, ge::DT_BF16, data_shape, indices_shape,
                                     updates_shape, 0, "add", 1, r);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, 2000127UL);  // BF16
    EXPECT_EQ(r.shapeMode, 1);
}

TEST_F(ScatterElementsV2WithSortedTiling, test_with_sorted_fp32_dim1_same)
{
    gert::StorageShape data_shape = {{100000}, {100000}};
    gert::StorageShape indices_shape = {{100000}, {100000}};
    gert::StorageShape updates_shape = {{100000}, {100000}};
    WithSortedTilingResult r;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, data_shape, indices_shape,
                                     updates_shape, 0, "add", 1, r);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, 2000100UL);
    EXPECT_EQ(r.shapeMode, 0);          // 各维相等 -> SAME -> 无 srcPos 段
    EXPECT_EQ(r.wsSrcPosOff, 0UL);
}

TEST_F(ScatterElementsV2WithSortedTiling, test_with_sorted_fp32_dim1_index64)
{
    gert::StorageShape data_shape = {{130000}, {130000}};
    gert::StorageShape indices_shape = {{100000}, {100000}};
    gert::StorageShape updates_shape = {{100000}, {100000}};
    WithSortedTilingResult r;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT, data_shape, indices_shape,
                                     updates_shape, 0, "add", 1, r);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, 2001100UL);  // IDX64 -> 千位+1
    EXPECT_EQ(r.shapeMode, 1);
}

// ============================================================
// 回退用例：非确定性 / 非 add / 小数据（方案A不触发）-> 保持 1xxxxxx
// ============================================================
TEST_F(ScatterElementsV2WithSortedTiling, test_fallback_not_deterministic)
{
    gert::StorageShape data_shape = {{130000}, {130000}};
    gert::StorageShape indices_shape = {{100000}, {100000}};
    gert::StorageShape updates_shape = {{100000}, {100000}};
    WithSortedTilingResult r;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, data_shape, indices_shape,
                                     updates_shape, 0, "add", 0, r);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, 1000100UL);  // 未提升前缀
}

TEST_F(ScatterElementsV2WithSortedTiling, test_fallback_reduction_mul)
{
    gert::StorageShape data_shape = {{130000}, {130000}};
    gert::StorageShape indices_shape = {{100000}, {100000}};
    gert::StorageShape updates_shape = {{100000}, {100000}};
    WithSortedTilingResult r;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, data_shape, indices_shape,
                                     updates_shape, 0, "mul", 1, r);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    // REDUCTION_MUL=2 -> 百位=2，tilingKey=1000200。非 add，前缀不提升（保持 1xxxxxx）
    EXPECT_EQ(r.tilingKey, 1000200UL);
}

TEST_F(ScatterElementsV2WithSortedTiling, test_fallback_small_index_num)
{
    // N 小 => idxNumCoreNum=1，方案A不触发。
    // 注意：N=2048 时 idxNumCoreNum=CeilDiv(2048,1024)=2 而 1D SAME 的 aAxisCoreNum=1，
    // 2>1 触发方案A -> 前缀提升为 2000100（host 正确行为）。这里用 N=512 使
    // normBlockDataNew=max(CeilDiv(512,64)=8,1024)=1024, idxNumCoreNum=CeilDiv(512,1024)=1,
    // 1>1 不成立 -> 保持 1xxxxxx 前缀。
    gert::StorageShape data_shape = {{512}, {512}};
    gert::StorageShape indices_shape = {{512}, {512}};
    gert::StorageShape updates_shape = {{512}, {512}};
    WithSortedTilingResult r;
    RunWithSortedTilingCase(ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, data_shape, indices_shape,
                                     updates_shape, 0, "add", 1, r);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(r.tilingKey, 1000100UL);  // 小 N，方案A未启用 -> 前缀 1
}
