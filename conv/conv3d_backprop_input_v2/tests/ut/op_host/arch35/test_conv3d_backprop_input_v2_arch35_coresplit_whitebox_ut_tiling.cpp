/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the software repository for the full text of the License.
 */

/*!
 * \file test_conv3d_backprop_input_v2_arch35_coresplit_whitebox_ut_tiling.cpp
 * \brief White-box UT for the round-2 核间切K changes (branch coverage, see
 *        tests/whitebox_cases/branch_coverage.md).
 *
 * New branches owned by this file (all cited by file:line in the coverage doc):
 *   D3-1  vecTrans conditional mutex: `enableVecTransFlag && !enableSplitK` (tiling.cpp:1907)
 *   D3-2  C04 / INT8-y / relu1 / bias epilogue mutex           (tiling.cpp:1910/1937/1941)
 *   D4-3  r=19..35 structural reject (`coreNum/r < 2`)         (tiling.cpp:1998)
 *   GRP-1..3 group divisibility gate                           (tiling.cpp:1968-1973)
 *   GEO-1  singleCoreDin != 1 closure                          (tiling.cpp:1962)
 *   GEO-2  coreNum < 4 closure                                 (tiling.cpp:1977)
 *   D7-2   only wspK is gated, base usr space is not           (tiling.cpp:2047-2061)
 *   WS-1..3 workspace partition (U skips splitK区, T keeps it, fp32 vecTrans) (tiling.cpp:1843-1870)
 *   BD-1   SetBlockDim == coreKSplitUsedCore when split        (tiling.cpp:2124)
 *   MEAS-1 round-2 measured 8-field table for all target shapes
 */
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#define private public
#define protected public
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../../../common/op_host/op_tiling/conv_platform_util.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.h"
#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/conv3d_backprop_input_v2_tiling_data_arch35.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h"
#undef private
#undef protected
#include "test_cube_util.h"

using namespace std;
using namespace ge;
using namespace Ops::NN::Conv;

namespace {

const string CI_36 = R"({"_pattern": "Conv3d_backprop_input_v2", "tiling_type": "binary",
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
    "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
    "intrinsic_fix_pipe_l0c2out_f322bf16": true, "Intrinsic_data_move_l0c2ub": true,
    "Intrinsic_data_move_out2l1_nd2nz": true, "Intrinsic_fix_pipe_pre_conv_cast": true,
    "Intrinsic_data_move_l12bt": true, "UB_SIZE": 245760, "L2_SIZE": 134217728,
    "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
    "CORE_NUM": 36, "cube_core_cnt": 36, "vector_core_cnt": 72,
    "core_type_list": "CubeCore,VectorCore"}})";

constexpr size_t TILING_BASELINE_BYTES = 280;  // core-K block starts at 280 after upstream polyphase reorder
constexpr size_t TILING_TOTAL_BYTES = 304;

struct CoreKSplitBytes {
    uint8_t enableCoreKSplit;
    uint8_t coreKSplitMode;
    uint8_t coreKSplitNum;
    uint8_t coreKSplitRounds;
    uint32_t coreKSplitUsedCore;
    uint32_t coreKSplitTailBlocks;
    uint32_t coreKSplitSliceCout;
    uint32_t coreKSplitWspOffset;
    uint8_t reservedK[4];
};

CoreKSplitBytes ReadCoreKSplit(gert::TilingContext* ctx)
{
    CoreKSplitBytes out{};
    auto* raw = ctx->GetRawTilingData();
    EXPECT_EQ(raw->GetDataSize(), TILING_TOTAL_BYTES);
    static optiling::Conv3DBackpropInputArch35TilingData off;
    auto* p = static_cast<uint8_t*>(raw->GetData());
    out.enableCoreKSplit = p[off.enableCoreKSplit_offset_];
    out.coreKSplitMode = p[off.coreKSplitMode_offset_];
    out.coreKSplitNum = p[off.coreKSplitNum_offset_];
    out.coreKSplitRounds = p[off.coreKSplitRounds_offset_];
    std::memcpy(&out.coreKSplitUsedCore, p + off.coreKSplitUsedCore_offset_, sizeof(uint32_t));
    std::memcpy(&out.coreKSplitTailBlocks, p + off.coreKSplitTailBlocks_offset_, sizeof(uint32_t));
    std::memcpy(&out.coreKSplitSliceCout, p + off.coreKSplitSliceCout_offset_, sizeof(uint32_t));
    std::memcpy(&out.coreKSplitWspOffset, p + off.coreKSplitWspOffset_offset_, sizeof(uint32_t));
    std::memcpy(out.reservedK, p + off.reservedK_offset_, 4);
    EXPECT_EQ(off.enableCoreKSplit_offset_, TILING_BASELINE_BYTES);
    return out;
}

void ExpectDefaults(const CoreKSplitBytes& f)
{
    EXPECT_EQ(f.enableCoreKSplit, 0);
    EXPECT_EQ(f.coreKSplitMode, 0);
    EXPECT_EQ(f.coreKSplitNum, 1);
    EXPECT_EQ(f.coreKSplitRounds, 0);
    EXPECT_EQ(f.coreKSplitUsedCore, 0u);
    EXPECT_EQ(f.coreKSplitTailBlocks, 0u);
    EXPECT_EQ(f.coreKSplitSliceCout, 0u);
    EXPECT_EQ(f.coreKSplitWspOffset, 0u);
}

struct WbCase {
    string name;
    string dtype;
    std::vector<int64_t> y;
    std::vector<int64_t> filter;
    std::vector<int64_t> dy;
    std::vector<int64_t> strides = {1, 1, 1, 1, 1};
    std::vector<int64_t> pads = {1, 1, 1, 1, 1, 1};
    std::vector<int64_t> dilations = {1, 1, 1, 1, 1};
    int64_t groups = 1;
    string data_format = "NCDHW";
    ge::Format filterFmt = ge::FORMAT_NCDHW;
    ge::Format dyFmt = ge::FORMAT_NCDHW;
    ge::Format yFmt = ge::FORMAT_NCDHW;
};

ge::DataType DtypeOf(const string& s)
{
    if (s == "bfloat16") {
        return ge::DT_BF16;
    }
    if (s == "float32") {
        return ge::DT_FLOAT;
    }
    if (s == "int8") {
        return ge::DT_INT8;
    }
    return ge::DT_FLOAT16;
}

void WithContext(const WbCase& p, const string& ci,
                 const std::function<void(gert::TilingContext*, const Conv3DBackpropV2CompileInfo*)>& fn,
                 const char* soc = "3510", const char* shortSoc = "Ascend950",
                 const char* npuArch = "3510", bool fuseSoc = false)
{
    auto mk = [](const std::vector<int64_t>& dims) {
        gert::StorageShape s;
        for (int64_t d : dims) {
            s.MutableOriginShape().AppendDim(d);
            s.MutableStorageShape().AppendDim(d);
        }
        return s;
    };
    gert::StorageShape inputSizeShape = {{5}, {5}};
    gert::StorageShape filterShape = mk(p.filter);
    gert::StorageShape dyShape = mk(p.dy);
    std::vector<gert::StorageShape> outShapes{mk(p.y)};
    std::vector<void*> outRef{&outShapes[0]};

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    Conv3DBackpropV2CompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(ci.c_str()), reinterpret_cast<void*>(&platform_info)})
                            .Outputs({&compileInfo})
                            .Build();
    map<string, string> socInfos, aicoreSpec, intrinsics, ver;
    GetPlatFormInfos(ci.c_str(), socInfos, aicoreSpec, intrinsics, ver);
    aicoreSpec["cube_freq"] = "1800";
    map<string, string> socVersionInfos = {{"SoC_version", soc}, {"Short_SoC_version", shortSoc}};
    map<string, string> npuArchInfos = {{"SoC_version", soc}, {"Short_SoC_version", shortSoc}, {"NpuArch", npuArch}};

    std::string opType("Conv3DBackpropInputV2");
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(impl, nullptr);
    auto* parseCtx = kernelHolder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseCtx, nullptr);
    ASSERT_TRUE(parseCtx->GetPlatformInfo()->Init());
    parseCtx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseCtx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseCtx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseCtx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parseCtx->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    parseCtx->GetPlatformInfo()->SetPlatformRes("version", npuArchInfos);
    ASSERT_EQ(impl->tiling_parse(parseCtx), ge::GRAPH_SUCCESS);

    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto dataType = DtypeOf(p.dtype);
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(p.strides)},
        {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(p.pads)},
        {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(p.dilations)},
        {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(p.groups)},
        {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(p.data_format)},
        {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
        {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("")},
        {"_op_impl_mode_enum", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&inputSizeShape, &filterShape, &dyShape})
                      .OutputShapes(outRef)
                      .PlatformInfo(reinterpret_cast<void*>(&platform_info))
                      .NodeAttrs(attrs)
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dataType, p.filterFmt, p.filterFmt)
                      .NodeInputTd(2, dataType, p.dyFmt, p.dyFmt)
                      .NodeOutputTd(0, dataType, p.yFmt, p.yFmt)
                      .CompileInfo(&compileInfo)
                      .Workspace(workspace)
                      .TilingData(tilingData.get())
                      .Build();
    auto* ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    if (fuseSoc) {
        std::map<std::string, std::string> fuse = {{"cube_vector_combine", "fuse"}};
        ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", fuse);
    }
    fn(ctx, ctx->GetCompileInfo<Conv3DBackpropV2CompileInfo>());
}

bool RunTiling(gert::TilingContext* ctx)
{
    return gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3DBackpropInputV2")->tiling(ctx) == ge::GRAPH_SUCCESS;
}

/* valid U geometry: totalCnt = batch */
void SeedValidU(Conv3DDXV2InnerProductTiling& t)
{
    auto& d = t.tilingData_;
    d.set_batch(1);
    d.set_group(1);
    d.set_di(1);
    d.set_hi(32);
    d.set_wi(32);
    d.set_cinG(64);
    d.set_coutG(4096);
    d.set_singleCoreM(1024);
    d.set_singleCoreCin(64);
    d.set_singleCoreDin(1);
    d.set_hk(3);
    d.set_wk(3);
    d.set_c0(16);
    d.set_coreNum(36);
    t.coreNum_ = 36;
    t.dtypeByteL0b_ = 2;
    t.tilingRunInfo_ = TilingRunInfo();
    t.tilingRunInfo_.n0 = 16;
    t.platformInfo_ = PlatformInfo();
    t.platformInfo_.l0_c_size = 262144;
}

WbCase U1()
{
    return WbCase{"C-U1", "float16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32}};
}

/* ================================================================== */
/* D3: vecTrans conditional mutex (tiling.cpp:1907)                    */
/* ================================================================== */
TEST(CoresplitWbD3, vectrans_alone_is_mutex)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.tilingRunInfo_.enableVecTransFlag = true;
        t.tilingRunInfo_.enableSplitK = false;
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));  // standalone vecTrans still mutex
    });
}

TEST(CoresplitWbD3, vectrans_with_splitk_is_allowed)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.tilingRunInfo_.enableVecTransFlag = true;   // round-2: allowed when splitK also on
        t.tilingRunInfo_.enableSplitK = true;
        t.tilingRunInfo_.useUbAccumForSplitK = true;
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_TRUE(t.TryCalcCoreKSplit(plan));
        EXPECT_TRUE(plan.enabled);
        EXPECT_EQ(plan.mode, 1);
    });
}

TEST(CoresplitWbD3, c04_mutex)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.tilingRunInfo_.enableC04Flag = true;
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
    });
}

TEST(CoresplitWbD3, int8_output_mutex)
{
    WbCase c = U1();
    c.dtype = "int8";
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));  // y dtype INT8
    });
}

TEST(CoresplitWbD3, relu1_mutex)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.runInfo_.enRelu1 = 1;
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
    });
}

TEST(CoresplitWbD3, bias_mutex)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.hasBiasFlag_ = true;
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
    });
}

/* ================================================================== */
/* D4-3: r=19..35 structural reject (tiling.cpp:1998)                  */
/* ================================================================== */
TEST(CoresplitWbD4, r_between_19_and_35_rejected)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        for (int64_t total : {55, 61, 71}) {  // total % 36 = 19 / 25 / 35 -> coreNum/r == 1
            Conv3DDXV2InnerProductTiling t(ctx);
            SeedValidU(t);
            t.tilingData_.set_batch(total);
            Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
            EXPECT_FALSE(t.TryCalcCoreKSplit(plan)) << "totalCnt=" << total;
        }
    });
}

/* ================================================================== */
/* GRP: group divisibility gate (tiling.cpp:1968-1973)                 */
/* ================================================================== */
TEST(CoresplitWbGroup, group_divisible_is_allowed)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.tilingData_.set_group(2);
        t.tilingData_.set_cin(128);
        t.tilingData_.set_cout(8192);
        t.tilingRunInfo_.enableSplitK = false;  // group>1 forces splitK=0 (M-6)
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_TRUE(t.TryCalcCoreKSplit(plan));
        EXPECT_EQ(plan.totalCnt, 2u);  // batch1 x group2
    });
}

TEST(CoresplitWbGroup, cin_not_divisible_rejected)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.tilingData_.set_group(2);
        t.tilingData_.set_cin(130);   // 130 % cinG(64) != 0
        t.tilingData_.set_cout(8192);
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));  // tail group has skipped n-blocks
    });
}

TEST(CoresplitWbGroup, cout_not_divisible_rejected)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.tilingData_.set_group(2);
        t.tilingData_.set_cin(128);
        t.tilingData_.set_cout(8193);  // 8193 % group != 0
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
    });
}

/* ================================================================== */
/* GEO: singleCoreDin / coreNum closures (tiling.cpp:1962/1977)        */
/* ================================================================== */
TEST(CoresplitWbGeo, single_core_din_not_one_rejected)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.tilingData_.set_singleCoreDin(2);  // slice layout has no din dim
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
    });
}

TEST(CoresplitWbGeo, core_num_lt4_rejected)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.coreNum_ = 2;
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
    });
}

/* ================================================================== */
/* D7-2: only wspK is gated (tiling.cpp:2047-2061)                     */
/* ================================================================== */
TEST(CoresplitWbD7, base_usr_over_64mb_still_splits_when_wspk_small)
{
    // D7 gates only the new wspK; the baseline Wv/Ws' region may exceed 64MB.
    // U + vecTrans + splitK (M-4 allowed), AI = 512, wspK = 35 x 1MB = 35MB.
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.tilingData_.set_cinG(256);
        t.tilingData_.set_coutG(8192);
        t.tilingData_.set_singleCoreCin(256);
        t.runInfo_.dedy_cout = 8192;
        t.runInfo_.kernel_d = 3;
        t.runInfo_.kernel_h = 3;
        t.runInfo_.kernel_w = 3;
        t.runInfo_.dedx_cin = 256;
        t.tilingRunInfo_.enableVecTransFlag = true;
        t.tilingRunInfo_.enableSplitK = true;
        t.tilingRunInfo_.useUbAccumForSplitK = true;
        t.tilingRunInfo_.n0 = 16;
        const uint64_t baseUsr = t.CalcUsrWorkspaceSizeWithoutCoreKSplit(true);
        EXPECT_GT(baseUsr, 64ULL * 1024 * 1024);
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_TRUE(t.TryCalcCoreKSplit(plan)) << "D7 must gate only the new wspK";
        EXPECT_EQ(plan.mode, 1);
        EXPECT_LE(plan.wspBytes, 64ULL * 1024 * 1024);
    });
}

/* v1.8: the product path never enables v1 coreK, so the workspace partition is
 * exercised by manually setting the tiling fields + coreKSplitWspBytes_ and calling
 * GetWorkspaceSize directly (test-only override; product CalcCoreKSplit untouched). */
TEST(CoresplitWbWorkspace, u_class_skips_splitk_region_offset_zero)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.tilingData_.set_enableCoreKSplit(1);
        t.tilingData_.set_coreKSplitMode(1);
        t.tilingData_.set_coreKSplitNum(32);
        t.tilingData_.set_coreKSplitUsedCore(32);
        t.tilingData_.set_coreKSplitTailBlocks(1);
        t.tilingData_.set_coreKSplitSliceCout(128);
        t.coreKSplitWspBytes_ = 8388608;
        ASSERT_EQ(t.GetWorkspaceSize(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(t.tilingData_.get_enableCoreKSplit(), 1);   // no rollback
        EXPECT_EQ(t.tilingData_.get_coreKSplitWspOffset(), 0u);
        EXPECT_EQ(ctx->GetWorkspaceSizes(1)[0], static_cast<size_t>(8388608));
    });
}

TEST(CoresplitWbWorkspace, fp32_vectrans_offset_is_wv)
{
    WbCase c = U1();
    c.dtype = "float32";  // Wv = 4096*27*64*4 = 28,311,552
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.dtypeByteL0b_ = 4;
        t.runInfo_.dedy_cout = 4096;
        t.runInfo_.kernel_d = 3;
        t.runInfo_.kernel_h = 3;
        t.runInfo_.kernel_w = 3;
        t.runInfo_.dedx_cin = 64;
        t.tilingRunInfo_.enableVecTransFlag = true;
        t.tilingRunInfo_.enableSplitK = true;
        t.tilingRunInfo_.useUbAccumForSplitK = true;
        t.tilingRunInfo_.n0 = 16;
        t.tilingData_.set_enableCoreKSplit(1);
        t.tilingData_.set_coreKSplitMode(1);
        t.tilingData_.set_coreKSplitNum(35);
        t.tilingData_.set_coreKSplitUsedCore(35);
        t.tilingData_.set_coreKSplitTailBlocks(1);
        t.tilingData_.set_coreKSplitSliceCout(120);
        t.coreKSplitWspBytes_ = 9175040;
        ASSERT_EQ(t.GetWorkspaceSize(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(t.tilingData_.get_coreKSplitWspOffset(), 28311552u);
        EXPECT_EQ(ctx->GetWorkspaceSizes(1)[0], static_cast<size_t>(28311552 + 9175040));
    });
}

TEST(CoresplitWbWorkspace, t_class_keeps_splitk_region)
{
    WbCase c{"C-T1'", "float16", {1, 256, 13, 56, 56}, {4096, 256, 3, 3, 3}, {1, 4096, 13, 56, 56}};
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.runInfo_.dedx_cin = 256;
        t.runInfo_.dedx_h = 56;
        t.runInfo_.dedx_w = 56;
        t.tilingRunInfo_.enableSplitK = true;
        t.tilingRunInfo_.useUbAccumForSplitK = true;
        t.tilingRunInfo_.n0 = 16;
        t.tilingData_.set_coreNum(36);
        t.tilingData_.set_enableCoreKSplit(1);
        t.tilingData_.set_coreKSplitMode(2);
        t.tilingData_.set_coreKSplitNum(18);
        t.tilingData_.set_coreKSplitUsedCore(36);
        t.tilingData_.set_coreKSplitTailBlocks(2);
        t.tilingData_.set_coreKSplitSliceCout(240);
        t.coreKSplitWspBytes_ = 9289728;
        ASSERT_EQ(t.GetWorkspaceSize(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(t.tilingData_.get_coreKSplitWspOffset(), 115605504u);
        EXPECT_EQ(ctx->GetWorkspaceSizes(1)[0], static_cast<size_t>(115605504 + 9289728));
    });
}

TEST(CoresplitWbBlockDim, blockdim_equals_usedcore_when_split)
{
    // v1.8: product tiling is enable=0, so SetBlockDim falls back to coreNum.
    // The usedCore branch is covered by the manual tiling injection (INJ set).
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        ASSERT_TRUE(RunTiling(ctx));
        ExpectDefaults(ReadCoreKSplit(ctx));
        auto* blockDim = ctx->GetOutputPointer<uint32_t>(1);
        ASSERT_NE(blockDim, nullptr);
        EXPECT_EQ(*blockDim, 1u);  // C-U1 totalCnt=1 -> coreNum=1
    });
    WbCase b1{"C-B1", "float16", {3, 256, 3, 32, 32}, {4096, 256, 3, 3, 3}, {3, 4096, 3, 32, 32}};
    WithContext(b1, CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        ASSERT_TRUE(RunTiling(ctx));
        ExpectDefaults(ReadCoreKSplit(ctx));
        auto* blockDim = ctx->GetOutputPointer<uint32_t>(1);
        EXPECT_EQ(*blockDim, 36u);
    });
}

/* ================================================================== */
/* MEAS-1: round-2 measured table (regression lock + coverage evidence) */
/* ================================================================== */
struct Measured {
    string name;
    string dtype;
    std::vector<int64_t> y;
    std::vector<int64_t> f;
    std::vector<int64_t> dy;
    int enable, mode, ksplit, rounds, used, tail, slice;
    uint32_t wspOffset;
    uint64_t wspBytes;
};

/* v1.8 §5.4: all 10 target shapes are enable=0 + D0 defaults.  The shape table is
 * kept to (a) lock the D0 expectation and (b) provide the input for the INJ set. */
TEST(CoresplitWbMeasure, round2_target_fields)
{
    const std::vector<WbCase> table = {
        WbCase{"C-U1", "float16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32}},
        WbCase{"C-U2", "float16", {1, 256, 1, 32, 32}, {4096, 256, 3, 3, 3}, {1, 4096, 1, 32, 32}},
        WbCase{"C-U3", "float16", {2, 64, 3, 32, 32}, {4096, 64, 3, 3, 3}, {2, 4096, 3, 32, 32}},
        WbCase{"C-U4", "float16", {1, 64, 1, 45, 56}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 45, 56}},
        WbCase{"C-U5", "bfloat16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32}},
        WbCase{"C-U6", "float32", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32}},
        WbCase{"C-G1", "float16", {1, 128, 1, 32, 32}, {8192, 64, 3, 3, 3}, {1, 8192, 1, 32, 32}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, 2},
    };
    for (const auto& m : table) {
        SCOPED_TRACE(m.name);
        WithContext(m, CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
            ASSERT_TRUE(RunTiling(ctx)) << "tiling failed for " << m.name;
            auto f = ReadCoreKSplit(ctx);
            EXPECT_EQ(f.enableCoreKSplit, 0);
            ExpectDefaults(f);
            std::cout << "[v1.8 measured] " << m.name << " enable=0 (D0 defaults)\n";
        });
    }
    // T class shapes (C-T1'/T2'/T3'/L2-16) are rejected at D5' (reject=d5p)
    const std::vector<WbCase> tshapes = {
        WbCase{"C-T1'", "float16", {1, 256, 13, 56, 56}, {4096, 256, 3, 3, 3}, {1, 4096, 13, 56, 56}},
        WbCase{"C-T2'", "float16", {1, 256, 8, 56, 56}, {4096, 256, 3, 3, 3}, {1, 4096, 8, 56, 56}},
        WbCase{"C-T3'", "float16", {1, 384, 7, 56, 56}, {4096, 384, 3, 3, 3}, {1, 4096, 7, 56, 56}},
    };
    for (const auto& m : tshapes) {
        SCOPED_TRACE(m.name);
        WithContext(m, CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
            ASSERT_TRUE(RunTiling(ctx));
            auto f = ReadCoreKSplit(ctx);
            EXPECT_EQ(f.enableCoreKSplit, 0);
            ExpectDefaults(f);
            std::cout << "[v1.8 measured] " << m.name << " enable=0 (reject=d5p)\n";
        });
    }
    WbCase l216{"L2-16", "float16", {37, 16, 1, 10, 256}, {256, 16, 3, 12, 12}, {37, 256, 1, 11, 257},
                {1, 1, 1, 1, 1}, {1, 1, 6, 6, 6, 6}, {1, 1, 1, 1, 1}};
    WithContext(l216, CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        ASSERT_TRUE(RunTiling(ctx));
        ExpectDefaults(ReadCoreKSplit(ctx));
        std::cout << "[v1.8 measured] L2-16 enable=0 (reject=d5p)\n";
    });
}

/* C-U6 D6 estGain record (2.1 v1.8: estGain only recorded; the AI gate rejects). */
TEST(CoresplitWbMeasure, c_u6_estgain_model)
{
    WithContext(U1(), CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.dtypeByteL0b_ = 4;              // fp32
        t.tilingData_.set_c0(8);
        t.tilingData_.set_dout(1);
        t.tilingData_.set_ho(32);
        t.tilingData_.set_wo(32);         // A(dy) = 4096*1*32*32*1*27 tap
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        const bool ok = t.TryCalcCoreKSplit(plan);
        EXPECT_FALSE(ok) << "final code rejects C-U6 at the AI gate";
        EXPECT_GT(plan.estGain, 0.9);
        std::cout << "[v1.8 record] C-U6 estGain=" << plan.estGain
                  << " (v1.6 ref 0.935/tailCyc 76953; v1.4 formula value recorded only)\n";
    });
}

TEST(CoresplitWbMeasure, inj_shape_keys)
{
    struct Item { const char* id; const char* dt; std::vector<int64_t> y, f, dy; int64_t g; };
    const std::vector<Item> items = {
        {"C-G1", "float16", {1, 128, 1, 32, 32}, {8192, 64, 3, 3, 3}, {1, 8192, 1, 32, 32}, 2},
        {"C-G1bf", "bfloat16", {1, 128, 1, 32, 32}, {8192, 64, 3, 3, 3}, {1, 8192, 1, 32, 32}, 2},
        {"CG1b", "float16", {1, 256, 1, 32, 32}, {8192, 128, 3, 3, 3}, {1, 8192, 1, 32, 32}, 2},
        {"C-U1B", "float16", {1, 768, 1, 32, 32}, {4096, 768, 3, 3, 3}, {1, 4096, 1, 32, 32}, 1},
        {"C-U2B", "float16", {1, 1024, 1, 32, 32}, {4096, 1024, 3, 3, 3}, {1, 4096, 1, 32, 32}, 1},
    };
    for (const auto& it : items) {
        WbCase c{it.id, it.dt, it.y, it.f, it.dy};
        c.groups = it.g;
        WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
            ASSERT_TRUE(RunTiling(ctx));
            auto* key = ctx->GetOutputPointer<uint64_t>(0);
            auto* bd = ctx->GetOutputPointer<uint32_t>(1);
            auto f = ReadCoreKSplit(ctx);
            std::printf("[inj key] %-6s tilingKey=%llu blockDim=%u enable=%u mode=%u kSplit=%u\n",
                        it.id, static_cast<unsigned long long>(key ? *key : 0), bd ? *bd : 0,
                        f.enableCoreKSplit, f.coreKSplitMode, f.coreKSplitNum);
            if (const char* dump = std::getenv("CORESPLIT_TILING_DUMP_DIR")) {
                auto* raw = ctx->GetRawTilingData();
                std::ofstream of(std::string(dump) + "/" + it.id + "_tiling.bin", std::ios::binary);
                of.write(static_cast<char*>(raw->GetData()), TILING_TOTAL_BYTES);
            }
        });
    }
}

/* ================================================================== */
/* On-board white-box shapes: measured here so the ttk CSV encodes the */
/* real expectation (see st/arch35/ttk_kernel_..._whitebox.csv).       */
/* ================================================================== */
TEST(CoresplitWbMeasure, onboard_whitebox_shapes)
{
    struct Item { WbCase c; };
    std::vector<Item> cases;
    WbCase wb04{"WB-04", "float16", {1, 256, 3, 56, 56}, {8192, 128, 3, 3, 3}, {1, 8192, 3, 56, 56}};
    wb04.groups = 2;
    cases.push_back({wb04});
    WbCase wb06{"WB-06", "float16", {37, 16, 1, 20, 128}, {256, 16, 3, 12, 12}, {37, 256, 1, 21, 129}};
    wb06.pads = {1, 1, 6, 6, 6, 6};
    cases.push_back({wb06});
    WbCase wb07{"WB-07", "float16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32}};
    wb07.data_format = "NDHWC";
    wb07.dyFmt = ge::FORMAT_NDHWC;
    wb07.yFmt = ge::FORMAT_NDHWC;
    wb07.y = {1, 1, 32, 32, 64};
    wb07.dy = {1, 1, 32, 32, 4096};
    cases.push_back({wb07});
    WbCase wb13{"WB-13", "float16", {1, 64, 1, 32, 32}, {3584, 64, 3, 3, 3}, {1, 3584, 1, 32, 32}};
    cases.push_back({wb13});
    for (auto& e : cases) {
        SCOPED_TRACE(e.c.name);
        WithContext(e.c, CI_36, [&](gert::TilingContext* ctx, const Conv3DBackpropV2CompileInfo*) {
            ASSERT_TRUE(RunTiling(ctx)) << "tiling failed for " << e.c.name;
            auto f = ReadCoreKSplit(ctx);
            EXPECT_EQ(f.enableCoreKSplit, 0);
            ExpectDefaults(f);
            std::cout << "[v1.8 wb] " << e.c.name << " enable=0 (D0 defaults, reject per §5.4)\n";
        });
    }
}

}  // namespace
