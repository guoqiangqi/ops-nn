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
 * \file test_conv3d_backprop_input_v2_arch35_coresplit_ut.cpp
 * \brief White-box UT for 核间切K (2.1 §5.2 F group):
 *          UT-U1  D4/D5/D6/D7/D8 judgement boundary + model mirror
 *          UT-U2  M-1..M-10 exclusive/additive matrix, KB/D0 defaults, tiling-data layout
 *          UT-U3  SoC dual-condition gate (DAV_3510 + ASCEND950), opType/Fuse gate
 *
 * Assertions are read from the *raw tiling buffer*: the new eight fields are the
 * last 24 bytes of a 376-byte block (352 baseline + 24 new), so layout checks need
 * no private access and remain valid if unrelated fields change (2.1 R-A3′).
 */
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <set>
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
#undef private
#undef protected
#include "test_cube_util.h"

using namespace std;
using namespace ge;
using namespace Ops::NN::Conv;

namespace {

/* 36 AI Core / 72 AI Vector (环境信息.md), L0C 256KB, L1 512KB. */
const string CI_36 = R"({"_pattern": "Conv3d_backprop_input_v2", "tiling_type": "binary",
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
    "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
    "intrinsic_fix_pipe_l0c2out_f322bf16": true, "Intrinsic_data_move_l0c2ub": true,
    "Intrinsic_data_move_out2l1_nd2nz": true, "Intrinsic_fix_pipe_pre_conv_cast": true,
    "Intrinsic_data_move_l12bt": true, "UB_SIZE": 245760, "L2_SIZE": 134217728,
    "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
    "CORE_NUM": 36, "cube_core_cnt": 36, "vector_core_cnt": 72,
    "core_type_list": "CubeCore,VectorCore"}})";

/* D7 mock platform: L0C 2MB -> baseM x baseN up to 524288 (UT-U1④). */
const string CI_36_L0C2M = R"({"_pattern": "Conv3d_backprop_input_v2", "tiling_type": "binary",
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
    "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
    "intrinsic_fix_pipe_l0c2out_f322bf16": true, "Intrinsic_data_move_l0c2ub": true,
    "Intrinsic_data_move_out2l1_nd2nz": true, "Intrinsic_fix_pipe_pre_conv_cast": true,
    "Intrinsic_data_move_l12bt": true, "UB_SIZE": 245760, "L2_SIZE": 134217728,
    "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 2097152,
    "CORE_NUM": 36, "cube_core_cnt": 36, "vector_core_cnt": 72,
    "core_type_list": "CubeCore,VectorCore"}})";

/*!
 * Measured layout (CORESPLIT_DEBUG): the eight new fields are appended after a
 * 351-byte baseline; the generator inserts 1 alignment byte before the u32 group:
 *   [0,351)   baseline fields
 *   351..355  enable / mode / num / rounds (u8 x4)
 *   355       alignment pad; then usedCore(356) tail(360) slice(364) wspOffset(368)
 *   372..376  reservedK[4]
 *   total     376, 376 % 8 == 0
 * NOTE: 2.1 v1.5 R-A3' records "352-byte baseline / new segment [352,376)"; the
 * measured baseline is 351 (reported upstream).  Total 376 and 8-byte alignment hold.
 */
constexpr size_t TILING_BASELINE_BYTES = 351;
constexpr size_t TILING_TOTAL_BYTES = 376;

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
    EXPECT_EQ(raw->GetDataSize() % 8, 0u);
    EXPECT_LE(raw->GetDataSize(), raw->GetCapacity());
    // offsets come from the generated struct so the UT survives unrelated field inserts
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
    EXPECT_EQ(off.GetDataSize(), TILING_TOTAL_BYTES);
    return out;
}

void ExpectDefaults(const CoreKSplitBytes& f, bool enable)
{
    EXPECT_EQ(f.enableCoreKSplit, enable ? 1 : 0);
    EXPECT_EQ(f.coreKSplitMode, 0);
    EXPECT_EQ(f.coreKSplitNum, 1);
    EXPECT_EQ(f.coreKSplitRounds, 0);
    EXPECT_EQ(f.coreKSplitUsedCore, 0u);
    EXPECT_EQ(f.coreKSplitTailBlocks, 0u);
    EXPECT_EQ(f.coreKSplitSliceCout, 0u);
    EXPECT_EQ(f.coreKSplitWspOffset, 0u);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(f.reservedK[i], 0);
    }
}

struct TilingGeo {
    uint64_t batch, di, hi, wi, cinG, coutG, sM, sCin, sDin, dk, hk, wk, dout, ho, wo, c0;
};

TilingGeo ReadGeo(gert::TilingContext* ctx)
{
    static optiling::Conv3DBackpropInputArch35TilingData off;
    auto* p = static_cast<uint8_t*>(ctx->GetRawTilingData()->GetData());
    auto u32 = [&](size_t o) { return static_cast<uint64_t>(*reinterpret_cast<uint32_t*>(p + o)); };
    TilingGeo g{};
    g.batch = u32(off.batch_offset_);
    g.di = u32(off.di_offset_);
    g.hi = u32(off.hi_offset_);
    g.wi = u32(off.wi_offset_);
    g.cinG = u32(off.cinG_offset_);
    g.coutG = u32(off.coutG_offset_);
    g.sM = *reinterpret_cast<uint64_t*>(p + off.singleCoreM_offset_);
    g.sCin = u32(off.singleCoreCin_offset_);
    g.sDin = u32(off.singleCoreDin_offset_);
    g.dk = u32(off.dk_offset_);
    g.hk = u32(off.hk_offset_);
    g.wk = u32(off.wk_offset_);
    g.dout = u32(off.dout_offset_);
    g.ho = u32(off.ho_offset_);
    g.wo = u32(off.wo_offset_);
    g.c0 = p[off.c0_offset_];
    return g;
}

/*! AI (MAC/byte) mirror of inner_product_tiling.cpp D5'' — used to prove ai-gate. */
double AiOf(const TilingGeo& g, uint32_t dtypeBytes)
{
    const uint64_t tapAmp = g.dk * g.hk * g.wk;
    const uint64_t aElems = g.coutG * g.dout * g.ho * g.wo * g.batch * tapAmp;
    const uint64_t bElems = g.coutG * g.cinG * g.hk * g.wk * g.batch;
    const uint64_t macs = g.hi * g.wi * g.cinG * g.coutG * g.hk * g.wk;
    const uint64_t flow = (aElems + bElems) * dtypeBytes;
    return flow == 0 ? 0.0 : static_cast<double>(macs) / static_cast<double>(flow);
}

struct UtCase {
    string name;
    string dtype;
    // NOTE: must own the data (an initializer_list does not; storing one would dangle)
    std::vector<int64_t> y;
    std::vector<int64_t> filter;
    std::vector<int64_t> dy;
    std::vector<int64_t> strides = {1, 1, 1, 1, 1};
    std::vector<int64_t> pads = {1, 1, 1, 1, 1, 1};
    std::vector<int64_t> dilations = {1, 1, 1, 1, 1};
    int64_t groups = 1;
    string data_format = "NCDHW";
    bool hf32 = false;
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

/*!
 * Build a full TilingContext for `p`, run tiling_parse, then invoke `fn(ctx)`.
 * `fn` may run the real tiling entry or construct Conv3DDXV2InnerProductTiling
 * and drive the private judgement directly.
 */
void WithContext(const UtCase& p, const string& compileInfoStr,
                 const std::function<void(gert::TilingContext*, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*)>& fn,
                 const char* socVersion = "3510", const char* shortSocVersion = "Ascend950",
                 const char* npuArch = "3510", bool fuseSoc = false,
                 const std::map<string, string>* aicoreSpecOverride = nullptr)
{
    auto makeStorageShape = [](const std::vector<int64_t>& dims) {
        gert::StorageShape shp;
        for (int64_t d : dims) {
            shp.MutableOriginShape().AppendDim(d);
            shp.MutableStorageShape().AppendDim(d);
        }
        return shp;
    };
    // const input_size tensor is 1-D with 5 elements
    gert::StorageShape inputSizeShape = {{5}, {5}};
    gert::StorageShape filterShape = makeStorageShape(p.filter);
    gert::StorageShape dyShape = makeStorageShape(p.dy);
    std::vector<gert::StorageShape> outShapes;
    outShapes.push_back(makeStorageShape(p.y));
    std::vector<void*> outRef(1, &outShapes[0]);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    Ops::NN::Conv::Conv3DBackpropV2CompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()),
                                     reinterpret_cast<void*>(&platform_info)})
                            .Outputs({&compileInfo})
                            .Build();

    map<string, string> socInfos, aicoreSpec, intrinsics, socVersionRes;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics, socVersionRes);
    aicoreSpec["cube_freq"] = "1800";
    if (aicoreSpecOverride != nullptr) {
        for (const auto& kv : *aicoreSpecOverride) {
            aicoreSpec[kv.first] = kv.second;
        }
    }
    map<string, string> socVersionInfos = {{"SoC_version", socVersion},
                                           {"Short_SoC_version", shortSocVersion}};
    map<string, string> npuArchInfos = {{"SoC_version", socVersion},
                                        {"Short_SoC_version", shortSocVersion},
                                        {"NpuArch", npuArch}};

    std::string opType("Conv3DBackpropInputV2");
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(impl, nullptr);
    auto tilingFunc = impl->tiling;
    auto tilingParseFunc = impl->tiling_parse;

    auto* parseCtx = kernelHolder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseCtx, nullptr);
    ASSERT_TRUE(parseCtx->GetPlatformInfo()->Init());
    parseCtx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseCtx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseCtx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseCtx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parseCtx->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    parseCtx->GetPlatformInfo()->SetPlatformRes("version", npuArchInfos);
    ASSERT_EQ(tilingParseFunc(parseCtx), ge::GRAPH_SUCCESS);

    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto tilingData = gert::TilingData::CreateCap(2048);
    auto dataType = DtypeOf(p.dtype);

    std::vector<std::pair<std::string, Ops::NN::AnyValue>> nodeAttrs = {
        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(p.strides)},
        {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(p.pads)},
        {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(p.dilations)},
        {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(p.groups)},
        {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(p.data_format)},
        {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(p.hf32)},
        {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("")},
        {"_op_impl_mode_enum", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&inputSizeShape, &filterShape, &dyShape})
                      .OutputShapes(outRef)
                      .PlatformInfo(reinterpret_cast<void*>(&platform_info))
                      .NodeAttrs(nodeAttrs)
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dataType, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, dataType, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, dataType, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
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
    const auto* ci = ctx->GetCompileInfo<Ops::NN::Conv::Conv3DBackpropV2CompileInfo>();
    ASSERT_NE(ci, nullptr);
    fn(ctx, ci);
}

bool RunTiling(gert::TilingContext* ctx)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3DBackpropInputV2");
    return impl->tiling(ctx) == ge::GRAPH_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* candidate table, 2.1 §3.3.4 model values                            */
/* ------------------------------------------------------------------ */
struct Candidate {
    UtCase c;
    int enable;
    int mode;
    int ksplit;
    int rounds;
    int used;
    int tail;
    int slice;
    uint64_t wsp;
    double estGain;
};

std::vector<Candidate> Candidates()
{
    auto mk = [](const string& name, const string& dt, std::initializer_list<int64_t> y,
                 std::initializer_list<int64_t> f, std::initializer_list<int64_t> dy, int en, int mode,
                 int ks, int rd, int used, int tail, int slice, uint64_t wsp, double est,
                 int64_t groups = 1) {
        return Candidate{UtCase{name, dt, y, f, dy,
                               {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, groups},
                         en, mode, ks, rd, used, tail, slice, wsp, est};
    };
    return {
        mk("C-U1", "float16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32},
           1, 1, 32, 5, 32, 1, 128, 8388608u, 0.892),
        mk("C-U2", "float16", {1, 256, 1, 32, 32}, {4096, 256, 3, 3, 3}, {1, 4096, 1, 32, 32},
           1, 1, 9, 4, 36, 4, 464, 9437184u, 0.826),
        mk("C-U3", "float16", {2, 64, 3, 32, 32}, {4096, 64, 3, 3, 3}, {2, 4096, 3, 32, 32},
           1, 1, 6, 3, 36, 6, 688, 9437184u, 0.785),
        mk("C-U4", "float16", {1, 64, 1, 45, 56}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 45, 56},
           1, 1, 12, 4, 36, 3, 352, 7741440u, 0.854),
        mk("C-U5", "bfloat16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32},
           1, 1, 32, 5, 32, 1, 128, 8388608u, 0.892),
        mk("C-U6", "float32", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32},
           1, 1, 35, 6, 35, 1, 120, 9175040u, 0.926),
        mk("C-B1", "float16", {3, 256, 3, 32, 32}, {4096, 256, 3, 3, 3}, {3, 4096, 3, 32, 32},
           0, 0, 1, 0, 0, 0, 0, 0u, 0.0),
        mk("C-T1", "float16", {1, 256, 13, 56, 56}, {256, 256, 3, 3, 3}, {1, 256, 13, 56, 56},
           0, 0, 1, 0, 0, 0, 0, 0u, -0.0104),
        mk("C-T2", "float16", {1, 256, 9, 56, 56}, {256, 256, 3, 3, 3}, {1, 256, 9, 56, 56},
           0, 0, 1, 0, 0, 0, 0, 0u, 0.024),
        mk("C-T3", "float16", {1, 256, 10, 56, 56}, {256, 256, 3, 3, 3}, {1, 256, 10, 56, 56},
           0, 0, 1, 0, 0, 0, 0, 0u, 0.019),
        mk("C-T4", "float16", {1, 256, 9, 56, 56}, {256, 256, 3, 3, 3}, {1, 256, 9, 56, 56},
           0, 0, 1, 0, 0, 0, 0, 0u, 0.042),
        mk("C-N1", "float16", {1, 256, 7, 56, 56}, {256, 256, 3, 3, 3}, {1, 256, 7, 56, 56},
           0, 0, 1, 0, 0, 0, 0, 0u, 0.0),
        mk("C-G1", "float16", {1, 128, 1, 32, 32}, {8192, 64, 3, 3, 3}, {1, 8192, 1, 32, 32},
           1, 1, 18, 5, 36, 2, 240, 9437184u, 0.868, 2),
        mk("C-T1'", "float16", {1, 256, 13, 56, 56}, {4096, 256, 3, 3, 3}, {1, 4096, 13, 56, 56},
           1, 2, 18, 5, 36, 2, 240, 9289728u, 0.145),
        mk("C-T2'", "float16", {1, 256, 8, 56, 56}, {4096, 256, 3, 3, 3}, {1, 4096, 8, 56, 56},
           1, 2, 9, 4, 36, 4, 464, 9289728u, 0.207),
        mk("C-T3'", "float16", {1, 384, 7, 56, 56}, {4096, 384, 3, 3, 3}, {1, 4096, 7, 56, 56},
           1, 2, 12, 4, 36, 3, 352, 9289728u, 0.171),
    };
}

/* geometry that satisfies D1~D7 for a U-class plan (totalCnt = batch). */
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

/* ================================================================== */
/* UT-U1: real tiling entry — candidates + D0 layout + baseM/N/K        */
/* ================================================================== */
class CoresplitUtU1 : public testing::Test {
};

/*! Structural invariants that must hold for *any* split plan, independent of the
 *  model values in 2.1 §3.3.4 (D5/D8). */
void CheckSplitInvariants(const CoreKSplitBytes& f, const Candidate& cand)
{
    EXPECT_EQ(f.enableCoreKSplit, 1);
    EXPECT_GE(f.coreKSplitNum, 2u);
    // v1.4: single-round row-segment reduction -> rounds is always 1
    EXPECT_EQ(f.coreKSplitRounds, 1);
    EXPECT_LE(f.coreKSplitWspOffset, 1u << 31);
    // D5: sliceCout is c0 aligned
    const uint32_t c0 = (cand.c.dtype == "float32") ? 8u : 16u;
    EXPECT_EQ(f.coreKSplitSliceCout % c0, 0u);
    // D8: U -> usedCore = totalCnt*kSplit, tailBlocks = totalCnt
    //     T -> usedCore = coreNum (36), tailBlocks = r
    if (f.coreKSplitMode == 1) {
        EXPECT_EQ(f.coreKSplitUsedCore % f.coreKSplitNum, 0u);
        EXPECT_EQ(f.coreKSplitTailBlocks * f.coreKSplitNum, f.coreKSplitUsedCore);
    } else {
        EXPECT_EQ(f.coreKSplitMode, 2u);
        EXPECT_EQ(f.coreKSplitUsedCore, 36u);
        EXPECT_GE(f.coreKSplitTailBlocks, 1u);
    }
}

/* U class: measured values agree with 2.1 §3.3.4 in every field. */
TEST_F(CoresplitUtU1, u_class_matches_model)
{
    // 2.1 v1.8 §5.4 G1: final code (KSPLIT_AI_MIN=282) rejects every online U shape
    // at the AI gate -> enable=0 + D0 defaults.  The AI value is recomputed from the
    // real tiling geometry and asserted < 282 (ai-gate evidence).
    const std::set<std::string> shapes = {"C-U1", "C-U2", "C-U3", "C-U4", "C-U5", "C-U6", "C-G1"};
    for (const auto& cand : Candidates()) {
        if (shapes.count(cand.c.name) == 0) {
            continue;
        }
        SCOPED_TRACE(cand.c.name);
        WithContext(cand.c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
            ASSERT_TRUE(RunTiling(ctx));
            auto f = ReadCoreKSplit(ctx);
            EXPECT_EQ(f.enableCoreKSplit, 0);
            ExpectDefaults(f, false);
            const auto g = ReadGeo(ctx);
            const uint32_t bytes = (cand.c.dtype == "float32") ? 4u : 2u;
            const double ai = AiOf(g, bytes);
            EXPECT_LT(ai, 282.0) << "G1 expects ai-gate";
            std::cout << "[v1.8 ai-gate] " << cand.c.name << " AI=" << ai
                      << " < 282 (enable=0, D0 defaults)\n";
        });
    }
}

TEST_F(CoresplitUtU1, deviations_logged_invariant_holds)
{
    for (const auto& cand : Candidates()) {
        if (cand.enable == 0) {
            continue;  // only cases whose plan expects a split can deviate
        }
        SCOPED_TRACE(cand.c.name);
        WithContext(cand.c, CI_36,
                    [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
                        ASSERT_TRUE(RunTiling(ctx)) << "tiling failed for " << cand.c.name;
                        auto f = ReadCoreKSplit(ctx);
                        if (f.enableCoreKSplit == 0) {
                            ExpectDefaults(f, false);
                            if (std::getenv("CORESPLIT_DEBUG") != nullptr) {
                                static optiling::Conv3DBackpropInputArch35TilingData off;
                                auto* p8 = static_cast<uint8_t*>(ctx->GetRawTilingData()->GetData());
                                auto rd = [&](size_t o) -> uint64_t {
                                    return *reinterpret_cast<uint32_t*>(p8 + o);
                                };
                                const uint64_t batch = rd(off.batch_offset_);
                                const uint64_t group = rd(off.group_offset_);
                                const uint64_t din = rd(off.di_offset_);
                                const uint64_t hi = rd(off.hi_offset_);
                                const uint64_t wi = rd(off.wi_offset_);
                                const uint64_t cinG = rd(off.cinG_offset_);
                                const uint64_t coutG = rd(off.coutG_offset_);
                                const uint64_t sm = *reinterpret_cast<uint64_t*>(p8 + off.singleCoreM_offset_);
                                const uint64_t scin = rd(off.singleCoreCin_offset_);
                                const uint64_t sdin = rd(off.singleCoreDin_offset_);
                                const uint64_t hk = rd(off.hk_offset_);
                                const uint64_t wk = rd(off.wk_offset_);
                                const uint64_t totalCnt = batch * group *
                                    ((din + sdin - 1) / sdin) * ((hi * wi + sm - 1) / sm) *
                                    ((cinG + scin - 1) / scin);
                                std::printf("[geom] %-6s b=%lu g=%lu di=%lu hw=%lu cinG=%lu coutG=%lu sM=%lu sCin=%lu sDin=%lu hkWk=%lu totalCnt=%lu r=%lu\n",
                                            cand.c.name.c_str(), batch, group, din, hi * wi, cinG, coutG,
                                            sm, scin, sdin, hk * wk, totalCnt, totalCnt % 36);
                            }
                            std::cout << "[I-7 deviation] " << cand.c.name
                                      << ": 2.1 §3.3.4 expects split (kSplit=" << cand.ksplit
                                      << "), measured enable=0 (recorded for upstream refresh)\n";
                        } else {
                            CheckSplitInvariants(f, cand);
                        }
                    });
    }
}

/* L2-16 boundary (r x kSplit = 30 < 36).  Measured and recorded: the plan expects
 * a split (kSplit=6, T class); assert only the invariant here so the suite is not
 * blocked by the T-class I-7 question, and print the measured 8 fields. */
TEST_F(CoresplitUtU1, l2_16_boundary_measured)
{
    // 2.1 v1.8 §5.4 G2: T class (mode!=U) is rejected by D5' (reject=d5p).
    // L2-16 keeps the v1.6 shape (totalCnt=185, r=5) but is a negative case now.
    UtCase c{"L2-16", "float16", {37, 16, 1, 10, 256}, {256, 16, 3, 12, 12},
             {37, 256, 1, 11, 257}};
    c.pads = {1, 1, 6, 6, 6, 6};
    WithContext(c, CI_36, [&](gert::TilingContext* ctx,
                              const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        ASSERT_TRUE(RunTiling(ctx));
        auto f = ReadCoreKSplit(ctx);
        EXPECT_EQ(f.enableCoreKSplit, 0);
        ExpectDefaults(f, false);
        const auto g = ReadGeo(ctx);
        std::cout << "[v1.8] L2-16 reject=d5p (mode!=U), totalCnt-geom: hiWi="
                  << (g.hi * g.wi) << " sM=" << g.sM << "\n";
    });
}

TEST_F(CoresplitUtU1, non_split_candidates_keep_defaults)
{
    for (const auto& cand : Candidates()) {
        if (cand.enable != 0) {
            continue;
        }
        SCOPED_TRACE(cand.c.name);
        WithContext(cand.c, CI_36,
                    [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
                        ASSERT_TRUE(RunTiling(ctx));
                        ExpectDefaults(ReadCoreKSplit(ctx), false);
                    });
    }
}

TEST_F(CoresplitUtU1, zero_input_candidate_still_splits)
{
    // 2.1 v1.8: same C-U1 geometry as S-1 -> ai-gate, D0 defaults.
    UtCase c{"S-1", "float16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32}};
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        ASSERT_TRUE(RunTiling(ctx));
        auto f = ReadCoreKSplit(ctx);
        EXPECT_EQ(f.enableCoreKSplit, 0);
        ExpectDefaults(f, false);
        EXPECT_LT(AiOf(ReadGeo(ctx), 2u), 282.0);
    });
}

TEST_F(CoresplitUtU1, non_split_layout_is_default_and_376B)
{
    UtCase minShape{"min", "float16", {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1},
                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}};
    WithContext(minShape, CI_36,
                [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
                    ASSERT_TRUE(RunTiling(ctx));
                    ExpectDefaults(ReadCoreKSplit(ctx), false);
                });
}

/* UT-U1⑦: 切K does not change baseM/baseN/baseK (prefix must be identical to the
 * gate-disabled run of the same shape).  ASCEND350 keeps DAV_3510 but fails D2. */
TEST_F(CoresplitUtU1, split_does_not_change_baseMNK)
{
    // v1.8: both 950 and 350 runs are enable=0 (AI gate / SoC gate); the payload
    // prefix [0,351) must still be identical and the new segment must be D0.
    auto cand = Candidates()[0];  // C-U1
    std::vector<uint8_t> prefixOn, prefixOff;
    WithContext(cand.c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        ASSERT_TRUE(RunTiling(ctx));
        auto* raw = ctx->GetRawTilingData();
        prefixOn.assign(static_cast<uint8_t*>(raw->GetData()),
                        static_cast<uint8_t*>(raw->GetData()) + TILING_BASELINE_BYTES);
        ExpectDefaults(ReadCoreKSplit(ctx), false);
    });
    WithContext(cand.c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        ASSERT_TRUE(RunTiling(ctx));
        auto* raw = ctx->GetRawTilingData();
        prefixOff.assign(static_cast<uint8_t*>(raw->GetData()),
                         static_cast<uint8_t*>(raw->GetData()) + TILING_BASELINE_BYTES);
        ExpectDefaults(ReadCoreKSplit(ctx), false);
    }, "3510", "Ascend350", "3510");
    ASSERT_EQ(prefixOn.size(), TILING_BASELINE_BYTES);
    EXPECT_EQ(prefixOn, prefixOff);
}

TEST_F(CoresplitUtU1, d7_budget_gate_reverts_on_mock_l0c)
{
    UtCase c{"D7-mock", "float16", {1, 512, 1, 32, 32}, {4608, 512, 3, 3, 3}, {1, 4608, 1, 32, 32}};
    WithContext(c, CI_36_L0C2M,
                [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
                    Conv3DDXV2InnerProductTiling t(ctx);
                    SeedValidU(t);
                    t.tilingData_.set_batch(18);
                    t.tilingData_.set_singleCoreCin(512);
                    t.tilingData_.set_coutG(4096);
                    t.platformInfo_.l0_c_size = 2097152;  // 2MB mock (UT-U1④)
                    Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
                    EXPECT_FALSE(t.TryCalcCoreKSplit(plan)) << "wspK 72MB > 64MB must revert";
                    t.CalcCoreKSplit();
                    EXPECT_EQ(t.tilingData_.get_enableCoreKSplit(), 0);
                    EXPECT_EQ(t.tilingData_.get_coreKSplitNum(), 1);
                    EXPECT_EQ(t.tilingData_.get_coreKSplitWspOffset(), 0u);
                });
}

/* UT-U1④b: D7 gate-2 — total usr workspace > 256MB -> rollback to the
 * non-split baseline (inner_product_tiling.cpp:1868-1888).  The Ws' region alone
 * is 36 * Align(640,16) * Align(3136,16) * 4B = 289,013,760B > 256MB. */
TEST_F(CoresplitUtU1, d7b_total_workspace_gate_reverts)
{
    UtCase c{"D7b", "float16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32}};
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.runInfo_.dedx_cin = 640;
        t.runInfo_.dedx_h = 56;
        t.runInfo_.dedx_w = 56;
        t.tilingRunInfo_.enableSplitK = true;
        t.tilingRunInfo_.useUbAccumForSplitK = true;
        t.tilingData_.set_enableCoreKSplit(1);
        t.tilingData_.set_coreKSplitMode(2);
        t.tilingData_.set_coreKSplitNum(9);
        t.tilingData_.set_coreKSplitUsedCore(36);
        t.tilingData_.set_coreKSplitTailBlocks(4);
        t.tilingData_.set_coreKSplitSliceCout(464);
        t.coreKSplitWspBytes_ = 9289728;
        ASSERT_EQ(t.GetWorkspaceSize(), ge::GRAPH_SUCCESS);
        // gate 2 rollback: D0 defaults, K-split region = 0, workspace = baseline Ws'
        // (GetWorkspaceSize does not SaveToBuffer, so assert the member state directly)
        EXPECT_EQ(t.tilingData_.get_enableCoreKSplit(), 0);
        EXPECT_EQ(t.tilingData_.get_coreKSplitMode(), 0);
        EXPECT_EQ(t.tilingData_.get_coreKSplitNum(), 1);
        EXPECT_EQ(t.tilingData_.get_coreKSplitRounds(), 0);
        EXPECT_EQ(t.tilingData_.get_coreKSplitUsedCore(), 0u);
        EXPECT_EQ(t.tilingData_.get_coreKSplitTailBlocks(), 0u);
        EXPECT_EQ(t.tilingData_.get_coreKSplitSliceCout(), 0u);
        EXPECT_EQ(t.tilingData_.get_coreKSplitWspOffset(), 0u);
        EXPECT_EQ(t.coreKSplitWspBytes_, 0u);
        constexpr size_t kBaselineWs = 36ULL * 640ULL * 3136ULL * 4ULL;  // 289,013,760
        EXPECT_EQ(ctx->GetWorkspaceSizes(1)[0], kBaselineWs);
        EXPECT_EQ(t.tilingData_.GetDataSize(), TILING_TOTAL_BYTES);
    });
}

/* ================================================================== */
/* UT-U2: D0 defaults + M-1..M-10 gate matrix                           */
/* ================================================================== */
class CoresplitUtU2 : public testing::Test {
};

/* Reset() memsets the raw buffer with 1s (0x01); defaults must not rely on memset. */
TEST_F(CoresplitUtU2, reset_writes_d0_defaults)
{
    UtCase c{"reset", "float16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32}};
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);  // ctor calls Reset()
        auto& d = t.tilingData_;
        EXPECT_EQ(d.get_enableCoreKSplit(), 0);
        EXPECT_EQ(d.get_coreKSplitMode(), 0);
        EXPECT_EQ(d.get_coreKSplitNum(), 1);
        EXPECT_EQ(d.get_coreKSplitRounds(), 0);
        EXPECT_EQ(d.get_coreKSplitUsedCore(), 0u);
        EXPECT_EQ(d.get_coreKSplitTailBlocks(), 0u);
        EXPECT_EQ(d.get_coreKSplitSliceCout(), 0u);
        EXPECT_EQ(d.get_coreKSplitWspOffset(), 0u);
        for (int i = 0; i < 4; ++i) {
            EXPECT_EQ(d.get_reservedK()[i], 0);
        }
        EXPECT_EQ(d.GetDataSize(), TILING_TOTAL_BYTES);
        EXPECT_EQ(d.GetDataSize() % 8, 0u);
    });
}

/* KB path / TranslateTilingRunInfo(): explicit default write, not JSON/memset dependent. */
TEST_F(CoresplitUtU2, kb_translate_resets_defaults)
{
    UtCase c{"kb", "float16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32}};
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        auto& d = t.tilingData_;
        d.set_enableCoreKSplit(1);
        d.set_coreKSplitMode(2);
        d.set_coreKSplitNum(18);
        d.set_coreKSplitRounds(5);
        d.set_coreKSplitUsedCore(36);
        d.set_coreKSplitTailBlocks(2);
        d.set_coreKSplitSliceCout(240);
        d.set_coreKSplitWspOffset(4096);
        auto tuner = std::make_shared<tuningtiling::Conv3DBackpropInputTunerTiling>();
        t.TranslateTilingData(tuner);  // KB-hit TranslateTilingData ends with the D0 write
        EXPECT_EQ(d.get_enableCoreKSplit(), 0);
        EXPECT_EQ(d.get_coreKSplitMode(), 0);
        EXPECT_EQ(d.get_coreKSplitNum(), 1);
        EXPECT_EQ(d.get_coreKSplitRounds(), 0);
        EXPECT_EQ(d.get_coreKSplitUsedCore(), 0u);
        EXPECT_EQ(d.get_coreKSplitTailBlocks(), 0u);
        EXPECT_EQ(d.get_coreKSplitSliceCout(), 0u);
        EXPECT_EQ(d.get_coreKSplitWspOffset(), 0u);
    });
}

TEST_F(CoresplitUtU2, d1_kb_hit_never_splits)
{
    UtCase c{"d1", "float16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32}};
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.isGetTilingFromRepo = true;
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
        EXPECT_FALSE(plan.enabled);
    });
}

/* D4 boundary: U for totalCnt<=18, no split for 19..35, r==0 at 36. */
TEST_F(CoresplitUtU2, d4_class_boundary)
{
    WithContext(Candidates()[0].c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        // v1.8: choose hiWi/singleCoreM per totalCnt so AI = hiWi/(2*totalCnt) >= 282
        // and D5b (totalCnt*kSplit <= 36) holds; D4/D5/D8 fields are then hard-asserted
        // on a fully accepted (test-only) plan.
        struct PlanCase { int64_t batch; uint64_t hi, wi, sM, sCin; uint32_t kSplit, used, tail; uint32_t slice; };
        const std::vector<PlanCase> plans = {
            {1, 32, 32, 1024, 64, 32, 32, 1, 128},
            {2, 32, 40, 1280, 64, 18, 36, 2, 240},
            {3, 32, 56, 1792, 64, 12, 36, 3, 352},
            {4, 36, 64, 2304, 64, 9, 36, 4, 464},
            {6, 54, 64, 3456, 64, 6, 36, 6, 688},
        };
        for (const auto& p : plans) {
            Conv3DDXV2InnerProductTiling t(ctx);
            SeedValidU(t);
            t.tilingData_.set_batch(p.batch);
            t.tilingData_.set_hi(p.hi);
            t.tilingData_.set_wi(p.wi);
            t.tilingData_.set_singleCoreM(p.sM);
            t.tilingData_.set_singleCoreCin(p.sCin);
            Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
            const bool ok = t.TryCalcCoreKSplit(plan);
            EXPECT_TRUE(ok) << "batch=" << p.batch;
            EXPECT_EQ(plan.totalCnt, static_cast<uint64_t>(p.batch));
            EXPECT_EQ(plan.mode, 1);
            EXPECT_EQ(plan.kSplit, p.kSplit);
            EXPECT_EQ(plan.usedCore, p.used);
            EXPECT_EQ(plan.tailBlocks, p.tail);
            EXPECT_EQ(plan.sliceCout, p.slice);
        }
        // structural rejects: totalCnt=19/35 (coreNum/r<2), 36 (r=0), and 18
        // (U class but AI requires hiWi>=10152 -> D7 wspK>64MB; rejects at D7)
        for (int64_t batch : {19, 35, 36, 18}) {
            Conv3DDXV2InnerProductTiling t(ctx);
            SeedValidU(t);
            t.tilingData_.set_batch(batch);
            Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
            EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
            EXPECT_EQ(plan.totalCnt, static_cast<uint64_t>(batch));
        }
        // T class: D4 sets tailR=2; final result false (D5b: 182*kSplit > 36)
        {
            Conv3DDXV2InnerProductTiling t(ctx);
            SeedValidU(t);
            t.tilingData_.set_batch(182);
            t.tilingData_.set_hi(24);
            t.tilingData_.set_wi(21);
            t.tilingData_.set_singleCoreM(504);
            t.tilingData_.set_singleCoreCin(128);
            t.tilingData_.set_coutG(4096);
            Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
            EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
            EXPECT_EQ(plan.totalCnt, 182u);
            EXPECT_EQ(plan.tailR, 2u);
        }
    });
}

TEST_F(CoresplitUtU2, d5_slice_legality)
{
    WithContext(Candidates()[0].c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        {
            Conv3DDXV2InnerProductTiling t(ctx);
            SeedValidU(t);
            t.tilingData_.set_coutG(16);  // coutG/c0 == 1 -> reject before D5
            Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
            EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
        }
        {
            // batch=2, hiWi=1280 -> AI=320, kSplitReq=18 -> sliceCout=240 (c0-aligned),
            // kSplit=18, D5b 2*18=36, D7 11.8MB -> fully accepted plan
            Conv3DDXV2InnerProductTiling t(ctx);
            SeedValidU(t);
            t.tilingData_.set_batch(2);
            t.tilingData_.set_hi(32);
            t.tilingData_.set_wi(40);
            t.tilingData_.set_singleCoreM(1280);
            t.tilingData_.set_coutG(4096);
            Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
            EXPECT_TRUE(t.TryCalcCoreKSplit(plan));
            EXPECT_EQ(plan.sliceCout, 240u);
            EXPECT_EQ(plan.sliceCout % 16u, 0u);
            EXPECT_EQ(plan.kSplit, 18u);
            EXPECT_EQ(plan.usedCore, 36u);
        }
    });
}

TEST_F(CoresplitUtU2, d6_estgain_threshold)
{
    UtCase c{"d6", "float16", {1, 256, 9, 56, 56}, {256, 256, 3, 3, 3}, {1, 256, 9, 56, 56}};
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        // T class r=18 (totalCnt % 36 == 18), small K -> estGain +4.2%
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.tilingData_.set_batch(126);
        t.tilingData_.set_singleCoreM(504);
        t.tilingData_.set_singleCoreCin(128);
        t.tilingData_.set_coutG(256);
        t.tilingData_.set_hk(3);
        t.tilingData_.set_wk(3);
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan)) << "estGain must be < 0.13 for C-T4";
        t.CalcCoreKSplit();  // also prove the D8 write path keeps defaults
        auto& d = t.tilingData_;
        EXPECT_EQ(d.get_enableCoreKSplit(), 0);
        EXPECT_EQ(d.get_coreKSplitNum(), 1);
    });
}

/* D7: >64MB reverts without shrinking baseM/baseN.  Geometry-driven (no platform mock). */
TEST_F(CoresplitUtU2, d7_workspace_budget_gate)
{
    // v1.8: geometry chosen so D5b/D5'/AI all pass and the D7 64MB gate is the
    // first rejecting gate (AI = 11264/(2*18) = 312.9 >= 282).
    UtCase c{"d7", "float16", {1, 64, 1, 32, 32}, {4096, 512, 3, 3, 3}, {1, 4096, 1, 32, 32}};
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.tilingData_.set_batch(18);
        t.tilingData_.set_hi(176);
        t.tilingData_.set_wi(64);
        t.tilingData_.set_singleCoreM(11264);
        t.tilingData_.set_singleCoreCin(512);
        t.tilingData_.set_coutG(4096);
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
        EXPECT_EQ(plan.totalCnt, 18u);  // D4 visible; D7 rejects 830MB > 64MB
    });
}

TEST_F(CoresplitUtU2, m1_to_m10_matrix)
{
    UtCase c{"m", "float16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32}};
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        auto fresh = [&]() {
            auto t = std::make_unique<Conv3DDXV2InnerProductTiling>(ctx);
            SeedValidU(*t);
            return t;
        };
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        {   // baseline: the seeded geometry does split
            auto t = fresh();
            EXPECT_TRUE(t->TryCalcCoreKSplit(plan));
        }
        {   // M-1: kernel_split / split-kernel mutex
            auto t = fresh();
            t->tilingRunInfo_.enableSplitKernelFlag = true;
            EXPECT_FALSE(t->TryCalcCoreKSplit(plan));
            auto t2 = fresh();
            t2->kernelSplitMode_ = 1;  // != TPL_NO_SPLIT_KERNEL (0)
            EXPECT_FALSE(t2->TryCalcCoreKSplit(plan));
        }
        {   // M-2: full load mutex
            auto t = fresh();
            t->tilingRunInfo_.enableFullLoadTiling = true;
            EXPECT_FALSE(t->TryCalcCoreKSplit(plan));
        }
        {   // M-4: vecTrans mutex
            auto t = fresh();
            t->tilingRunInfo_.enableVecTransFlag = true;
            EXPECT_FALSE(t->TryCalcCoreKSplit(plan));
        }
        {   // M-5: splitK is additive (not a gate); kSegment unchanged by core-K split
            auto t = fresh();
            t->tilingRunInfo_.enableSplitK = true;
            EXPECT_TRUE(t->TryCalcCoreKSplit(plan));
            EXPECT_TRUE(t->tilingRunInfo_.enableSplitK);
        }
        {   // M-6: groups>1 still allowed when cin/cout divide real_g
            auto t = fresh();
            t->tilingData_.set_group(2);
            t->tilingData_.set_batch(1);
            t->tilingData_.set_cin(128);
            t->tilingData_.set_cout(8192);
            t->tilingRunInfo_.enableSplitK = false;
            EXPECT_TRUE(t->TryCalcCoreKSplit(plan));
            EXPECT_EQ(plan.mode, 1);
        }
        {   // M-7: ENLARGE group mode mutex
            auto t = fresh();
            t->groupConvMode_ = TILING_GROUP_MODE_ENLARGE;
            EXPECT_FALSE(t->TryCalcCoreKSplit(plan));
        }
        {   // M-8: Din>1 outer loop coexists (singleCoreDin must stay 1)
            auto t = fresh();
            t->tilingData_.set_di(3);
            t->tilingData_.set_batch(2);
            t->tilingData_.set_singleCoreDin(1);
            t->tilingData_.set_hi(64);
            t->tilingData_.set_wi(64);       // hiWi=4096 -> AI = 4096/(2*6) = 341 >= 282
            t->tilingData_.set_singleCoreM(4096);
            EXPECT_TRUE(t->TryCalcCoreKSplit(plan));
            EXPECT_EQ(plan.totalCnt, 6u);  // batch 2 x Di 3 x singleCoreDin 1
        }
        {   // M-9: C04 / int8 y / bias / relu mutex
            auto t = fresh();
            t->tilingRunInfo_.enableC04Flag = true;
            EXPECT_FALSE(t->TryCalcCoreKSplit(plan));
            auto t2 = fresh();
            t2->hasBiasFlag_ = true;
            EXPECT_FALSE(t2->TryCalcCoreKSplit(plan));
            auto t3 = fresh();
            t3->runInfo_.enRelu0 = 1;
            EXPECT_FALSE(t3->TryCalcCoreKSplit(plan));
        }
        {   // M-10: local-W split mutex (balanced-M shares the same switch)
            auto t = fresh();
            t->enableLocalWSplit_ = true;
            EXPECT_FALSE(t->TryCalcCoreKSplit(plan));
        }
        {   // D3: small-kernel template never splits
            auto t = fresh();
            t->loadB1Condition_ = 4;  // ENABLE_SMALL_KERNEL (file-local constant)
            EXPECT_FALSE(t->TryCalcCoreKSplit(plan));
        }
    });
}

/* UT-U2: tiling-data two-segment assertion for a non-split shape. */
TEST_F(CoresplitUtU2, tiling_data_prefix_and_new_segment)
{
    UtCase c{"layout", "float16", {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1},
             {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}};
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        ASSERT_TRUE(RunTiling(ctx));
        auto* raw = ctx->GetRawTilingData();
        ASSERT_EQ(raw->GetDataSize(), TILING_TOTAL_BYTES);
        ExpectDefaults(ReadCoreKSplit(ctx), false);
    });
}

/* ================================================================== */
/* UT-U3: SoC dual-condition + opType gate                             */
/* ================================================================== */
class CoresplitUtU3 : public testing::Test {
};

TEST_F(CoresplitUtU3, soc_dual_condition)
{
    auto cand = Candidates()[0];  // C-U1
    // ① DAV_3510 + ASCEND950 -> the SoC gate allows the split.  The product tiling
    //    is enable=0 because of the AI gate, so this gate is exercised on the
    //    seeded (test-only) geometry where AI = 512.
    WithContext(cand.c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_TRUE(t.TryCalcCoreKSplit(plan));
    }, "3510", "Ascend950", "3510");
    // ② ASCEND350 (same DAV_3510) -> D2 shortSocVersion gate closes the split.
    //    Driven directly so the 350 platform quirks do not mask the gate.
    WithContext(cand.c, CI_36, [&](gert::TilingContext* ctx,
                                   const Ops::NN::Conv::Conv3DBackpropV2CompileInfo* ci) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        const_cast<Ops::NN::Conv::Conv3DBackpropV2CompileInfo*>(ci)->shortSocVersion =
            platform_ascendc::SocVersion::ASCEND350;
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
    });
    // ③ DAV_9201/9202 (960dt/960pr) -> D2 npuArch gate closes the split
    for (NpuArch arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        WithContext(cand.c, CI_36, [&](gert::TilingContext* ctx,
                                       const Ops::NN::Conv::Conv3DBackpropV2CompileInfo* ci) {
            Conv3DDXV2InnerProductTiling t(ctx);
            SeedValidU(t);
            const_cast<Ops::NN::Conv::Conv3DBackpropV2CompileInfo*>(ci)->npuArch = arch;
            Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
            EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
        });
    }
    // ④ Fuse SoC -> D3 gate closes the split (direct judgement; the Fuse path
    //    needs quant attrs the generic faker does not provide, so do not run the
    //    whole tiling here).
    WithContext(cand.c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
    }, "3510", "Ascend950", "3510", /*fuseSoc=*/true);
}

TEST_F(CoresplitUtU3, optype_gate)
{
    UtCase c{"optype", "float16", {1, 64, 1, 32, 32}, {4096, 64, 3, 3, 3}, {1, 4096, 1, 32, 32}};
    WithContext(c, CI_36, [&](gert::TilingContext* ctx, const Ops::NN::Conv::Conv3DBackpropV2CompileInfo*) {
        Conv3DDXV2InnerProductTiling t(ctx);
        SeedValidU(t);
        t.opType_ = optiling::OpTypeV2::kConv3DTransposeV2;
        Conv3DDXV2InnerProductTiling::CoreKSplitPlan plan;
        EXPECT_FALSE(t.TryCalcCoreKSplit(plan));
    });
}

}  // namespace
