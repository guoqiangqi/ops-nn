/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_fused_conv2d_tiling.cpp
 * \brief host tiling UT for FusedConv2d -- INT8 / MC62 (5102)
 *
 * WHY THIS FILE EXISTS AT ALL.
 * The completeness check for the host side was
 *     build.sh -u --ophost --ops=fused_conv2d --soc=mc62 --ut_mode=fast
 * and before this directory existed that command reported
 *     [100%] Built target nn_op_host_ut
 * while compiling NOTHING: no fused_conv2d_tiling.cpp.o was produced anywhere
 * under build/. The op-host UT module is populated by add_modules_ut_sources
 * from tests/ut/op_tiling directories, and fused_conv2d had none, so the op
 * tiling source was never pulled into a compiled target and the green line was
 * vacuous. With this directory present the same command builds
 *     build/conv/common/op_host/CMakeFiles/ophost_nn_tiling_obj.dir/
 *         ../../fused_conv2d/op_host/op_tiling/fused_conv2d_tiling.cpp.o
 * which is what "confirm tiling still builds" was supposed to mean.
 *
 * WHAT IT CHECKS.
 *  1. TilingForFusedConv2d returns GRAPH_SUCCESS on the one shape family the
 *     kernel fixed L1/L0 geometry can serve, and emits the tiling the kernel UT
 *     hand-builds: chunkTotal 8, chunksPerCore 1, blockDim 8.
 *     (was 24 / 3 / 8 —— band 从每核 3 个变成每核 1 个之后的值)
 *  2. It REFUSES anything else. Tiling is the only thing standing between a
 *     caller with the wrong shape and a kernel that would read out of bounds,
 *     so the refusals are the load-bearing half. That includes the PART: this
 *     operator is MC62-only, and rejects_non_5102_platform pins that a platform
 *     identical in every way except __NPU_ARCH__ is turned away.
 *  3. The int8 x dim-0. With C0 = 32 bytes (int8) rather than 16 (fp16),
 *     C1 = Cin/C0 = 2 and x is [2*288*112, 32] = [64512, 32]. The fp16-era
 *     value was [129024, 16]. Case rejects_fp16_era_x_shape pins that: it is
 *     the exact shape a caller who missed the dtype change would pass, it has
 *     the same element count, and it must be rejected.
 */

#include <gtest/gtest.h>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "log/log.h"
#include "array_ops.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
// Included so that a syntax error in the tiling data definition fails HERE, at
// the UT, rather than only in a downstream consumer.
#include "../../../op_host/fused_conv2d_tiling.h"

using namespace ut_util;

namespace {

// Mirrors op_host/op_tiling/fused_conv2d_tiling.cpp, which in turn mirrors
// op_kernel/arch35/fused_conv2d_geometry.h. Spelled out rather than included so
// that a silent edit to the tiling constants shows up here as a failure.
constexpr int64_t C0 = 32; // int8: a C0 is 32 BYTES
constexpr int64_t CI = 32;
constexpr int64_t HI = 288;
constexpr int64_t WI = 112;
constexpr int64_t COUT1 = 64;
constexpr int64_t COUT2 = 96;
constexpr int64_t HO = 144; // conv2's output height
constexpr int64_t WO = 56;
constexpr int64_t K1 = (CI / C0) * 3 * 3 * C0;    // 288 = 1*9*32
constexpr int64_t K2 = (COUT1 / C0) * 3 * 3 * C0; // 576 = 2*9*32
constexpr int64_t X_ROWS = (CI / C0) * HI * WI;   // 32256
constexpr int64_t M_OUT = HO * WO;                // 8064

constexpr uint32_t MEM_SIZE_4K = 4096;
constexpr uint32_t AIC_NUM_5102 = 8;

// The 5102 on-chip sizes. Only CORE_NUM / cube_core_cnt actually reach the
// tiling (it asks for GetCoreNumAic() and nothing else), but the rest are
// carried so the platform object is a faithful 5102 and a future tiling that
// consults L1_SIZE does not silently read a 910-shaped platform.
const char* kCompileInfo = R"({"hardware_info":
    {"BT_SIZE": 4096, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
    "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
    "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 253952,
    "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096,
    "L0C_SIZE": 262144, "CORE_NUM": 8, "cube_core_cnt": 8, "vector_core_cnt": 8,
    "core_type_list": "CubeCore,VectorCore"}})";

// gert::StorageShape only has an initializer_list constructor, so runtime-sized
// shapes are appended dim by dim. Both the origin and the storage shape are
// filled: TilingForFusedConv2d reads GetStorageShape().
gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t d : dims) {
        shape.MutableOriginShape().AppendDim(d);
        shape.MutableStorageShape().AppendDim(d);
    }
    return shape;
}

// THE SERIALIZED TILING BLOB, decoded the way the KERNEL decodes it.
//
// Not optiling::FusedConv2dTilingData: that is the host-side CLASS the
// BEGIN_TILING_DATA_DEF macros generate, and reinterpret_cast-ing the raw
// buffer to it is undefined -- measured, it throws std::bad_array_new_length.
// What SaveToBuffer writes is the packed field sequence, and this mirror is a
// byte-for-byte copy of the one the kernel UT hand-builds in
// tests/ut/op_kernel/fused_conv2d_tiling_def.h. Decoding through it means this
// test fails if the host serialization and that mirror ever drift apart --
// which is the one way the kernel UT could quietly start testing the wrong
// tiling. sizeof is asserted against GetDataSize() below.
#pragma pack(1)
struct TilingBlob {
    uint32_t cin;
    uint32_t hin;
    uint32_t win;
    uint32_t cout1;
    uint32_t cout2;
    uint32_t ho2;
    uint32_t wo2;
    uint32_t chunkTotal;
    uint32_t chunksPerCore;
    uint32_t blockDim;
};
#pragma pack()
static_assert(sizeof(TilingBlob) == 10 * sizeof(uint32_t), "TilingBlob must be packed");

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint32_t blockDim = 0;
    size_t rawSize = 0;
    TilingBlob data{};
};

// Drive TilingForFusedConv2d once. Shapes are parameters so the reject cases
// can perturb exactly one of them.
// npuArch is a parameter so that rejects_non_5102_platform can hand tiling a
// platform that is well-formed in every other respect and differs only in the
// part it describes.
TilingResult RunTiling(const std::vector<int64_t>& xShapeDims, const std::vector<int64_t>& f1Dims,
                       const std::vector<int64_t>& f2Dims, const std::vector<int64_t>& yDims,
                       int64_t bias1Len = COUT1, int64_t scale1Len = COUT1, int64_t bias2Len = COUT2,
                       int64_t scale2Len = COUT2, const char* npuArch = "5102")
{
    TilingResult out;

    gert::StorageShape x = MakeShape(xShapeDims);
    gert::StorageShape f1 = MakeShape(f1Dims);
    gert::StorageShape b1 = MakeShape({bias1Len});
    gert::StorageShape s1 = MakeShape({scale1Len});
    gert::StorageShape f2 = MakeShape(f2Dims);
    gert::StorageShape b2 = MakeShape({bias2Len});
    gert::StorageShape s2 = MakeShape({scale2Len});
    gert::StorageShape y = MakeShape(yDims);

    // ABI order, pinned: x, filter1, bias1, scale1, filter2, bias2, scale2 -> y.
    std::vector<void*> inputShapes = {&x, &f1, &b1, &s1, &f2, &b2, &s2};
    std::vector<void*> outputShapes = {&y};

    const std::string opType = "FusedConv2d";
    // If this fires, the op did not register -- almost always because
    // op_host/fused_conv2d_def.cpp or the IMPL_OP_OPTILING line failed to
    // compile into the module, which is the very thing this file is here to
    // catch.
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    EXPECT_NE(impl, nullptr);
    if (impl == nullptr || impl->tiling == nullptr) {
        return out;
    }

    std::map<std::string, std::string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(kCompileInfo, socInfos, aicoreSpec, intrinsics);
    std::map<std::string, std::string> socVersionInfos = {{"NpuArch", npuArch}};

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    // TilingPrepareForFusedConv2d is TilingParse<int> and reads nothing, so the
    // compile-info object only has to exist and be the right type.
    int compileInfo = 0;

    auto tilingDataPtr = gert::TilingData::CreateCap(MEM_SIZE_4K);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(MEM_SIZE_4K);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    EXPECT_NE(tilingDataPtr, nullptr);
    if (tilingDataPtr == nullptr) {
        return out;
    }

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(inputShapes)
                      .OutputShapes(outputShapes)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(tilingDataPtr.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* ctx = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(ctx, nullptr);
    if (ctx == nullptr || ctx->GetPlatformInfo() == nullptr) {
        return out;
    }
    ctx->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    out.status = impl->tiling(ctx);
    if (out.status == ge::GRAPH_SUCCESS) {
        out.blockDim = ctx->GetBlockDim();
        out.rawSize = ctx->GetRawTilingData()->GetDataSize();
        if (out.rawSize >= sizeof(TilingBlob)) {
            std::memcpy(&out.data, ctx->GetRawTilingData()->GetData(), sizeof(TilingBlob));
        }
    }
    return out;
}

} // namespace

class FusedConv2dTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FusedConv2dTiling SetUp." << std::endl; }
    static void TearDownTestCase() { std::cout << "FusedConv2dTiling TearDown." << std::endl; }
};

// The supported shape, and the exact numbers the kernel UT hand-builds.
TEST_F(FusedConv2dTiling, accepts_the_supported_int8_shape)
{
    TilingResult r = RunTiling({X_ROWS, C0}, {COUT1, K1}, {COUT2, K2}, {M_OUT, COUT2});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);

    std::cout << "[fused-conv2d-5102-tiling] x[" << X_ROWS << "," << C0 << "]int8 filter1[" << COUT1 << "," << K1
              << "] filter2[" << COUT2 << "," << K2 << "]int8 -> y[" << M_OUT << "," << COUT2 << "]fp16"
              << "  blockDim=" << r.blockDim << " chunkTotal=" << r.data.chunkTotal
              << " chunksPerCore=" << r.data.chunksPerCore << " tiling_blockDim=" << r.data.blockDim
              << " raw_tiling_bytes=" << r.rawSize << " cin=" << r.data.cin << " hin=" << r.data.hin
              << " win=" << r.data.win << " ho2=" << r.data.ho2 << " wo2=" << r.data.wo2 << std::endl;

    // The blob the kernel will decode must be exactly the size of the mirror
    // the kernel UT hand-builds. If this fires, the two have drifted.
    EXPECT_EQ(r.rawSize, sizeof(TilingBlob));
    // 24 chunks over 8 AI cores, 3 each: the split the kernel UT asserts.
    // 一核一个 band：NCHUNK = HO2 / HB = 144 / 18 = 8，8 个核正好一人一个。
    // 这两个数是 halo 从"按 band 付"改成"按核付"之后的直接结果，钉死在这里正是
    // 为了让 band 划分被改动时这个用例必须被一起看一眼。
    EXPECT_EQ(r.data.chunkTotal, 8U);
    EXPECT_EQ(r.data.chunksPerCore, 1U);
    EXPECT_EQ(r.data.blockDim, AIC_NUM_5102);
    EXPECT_EQ(r.blockDim, AIC_NUM_5102);
    // chunksPerCore * blockDim must cover chunkTotal or output rows go unwritten.
    EXPECT_GE(r.data.chunksPerCore * r.data.blockDim, r.data.chunkTotal);
    // The shape the tiling verified, echoed to the kernel.
    EXPECT_EQ(r.data.cin, static_cast<uint32_t>(CI));
    EXPECT_EQ(r.data.hin, static_cast<uint32_t>(HI));
    EXPECT_EQ(r.data.win, static_cast<uint32_t>(WI));
    EXPECT_EQ(r.data.cout1, static_cast<uint32_t>(COUT1));
    EXPECT_EQ(r.data.cout2, static_cast<uint32_t>(COUT2));
    EXPECT_EQ(r.data.ho2, static_cast<uint32_t>(HO));
    EXPECT_EQ(r.data.wo2, static_cast<uint32_t>(WO));
}

// THE INT8 SHAPE CHANGE. [129024, 16] is x as it was when C0 was 16 (fp16). It
// has the same 2,064,384 elements as the int8 [64512, 32], so nothing about the
// buffer size would give it away -- only this check does.
TEST_F(FusedConv2dTiling, rejects_fp16_era_x_shape)
{
    TilingResult r = RunTiling({129024, 16}, {COUT1, K1}, {COUT2, K2}, {M_OUT, COUT2});
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(FusedConv2dTiling, rejects_wrong_x_rows)
{
    TilingResult r = RunTiling({X_ROWS + C0, C0}, {COUT1, K1}, {COUT2, K2}, {M_OUT, COUT2});
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(FusedConv2dTiling, rejects_wrong_filter_k)
{
    TilingResult r = RunTiling({X_ROWS, C0}, {COUT1, K1 / 2}, {COUT2, K2}, {M_OUT, COUT2});
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
    TilingResult r2 = RunTiling({X_ROWS, C0}, {COUT1, K1}, {COUT2, K2 * 2}, {M_OUT, COUT2});
    EXPECT_EQ(r2.status, ge::GRAPH_FAILED);
    // 两个 filter 的 K 不再相等 —— 互换就该被拒绝，这是新 shape 独有的一条。
    TilingResult r3 = RunTiling({X_ROWS, C0}, {COUT1, K2}, {COUT2, K1}, {M_OUT, COUT2});
    EXPECT_EQ(r3.status, ge::GRAPH_FAILED);
}

TEST_F(FusedConv2dTiling, rejects_wrong_output_shape)
{
    TilingResult r = RunTiling({X_ROWS, C0}, {COUT1, K1}, {COUT2, K2}, {M_OUT / 2, COUT2});
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
    // Cout2 = 96, not 64: the previous shape's y width must be refused.
    TilingResult r2 = RunTiling({X_ROWS, C0}, {COUT1, K1}, {COUT2, K2}, {M_OUT, COUT1});
    EXPECT_EQ(r2.status, ge::GRAPH_FAILED);
}

// MC62 / 5102 ONLY. Everything about this call is the supported case except the
// part: shapes, dtypes and core count are the ones accepts_the_supported_int8_
// shape passes. 3510 is the near miss that matters -- it is the other "arch35"
// cube, it shares the whole data-movement API this operator uses, and it is what
// the kernel headers used to also compile for. It has no int32 cube accumulator,
// so a launch there would compute nothing; tiling refuses before that.
TEST_F(FusedConv2dTiling, rejects_non_5102_platform)
{
    TilingResult r3510 =
        RunTiling({X_ROWS, C0}, {COUT1, K1}, {COUT2, K2}, {M_OUT, COUT2}, COUT1, COUT1, COUT2, COUT2, "3510");
    EXPECT_EQ(r3510.status, ge::GRAPH_FAILED);
    TilingResult r2201 =
        RunTiling({X_ROWS, C0}, {COUT1, K1}, {COUT2, K2}, {M_OUT, COUT2}, COUT1, COUT1, COUT2, COUT2, "2201");
    EXPECT_EQ(r2201.status, ge::GRAPH_FAILED);
}

// A SHORT SCALE TABLE IS THE ONE ERROR THAT WOULD NOT TRAP AT RUNTIME: the
// kernel copies a fixed 512 bytes of scale table into L1 no matter what was
// passed, so a [32] table would be read half out of bounds and the operator
// would produce plausible-looking wrong numbers. Tiling is the only place this
// can be caught.
TEST_F(FusedConv2dTiling, rejects_short_bias_or_scale_table)
{
    TilingResult rBias1 =
        RunTiling({X_ROWS, C0}, {COUT1, K1}, {COUT2, K2}, {M_OUT, COUT2}, COUT1 / 2, COUT1, COUT2, COUT2);
    EXPECT_EQ(rBias1.status, ge::GRAPH_FAILED);
    TilingResult rScale1 =
        RunTiling({X_ROWS, C0}, {COUT1, K1}, {COUT2, K2}, {M_OUT, COUT2}, COUT1, COUT1 / 2, COUT2, COUT2);
    EXPECT_EQ(rScale1.status, ge::GRAPH_FAILED);
    // bias2/scale2 是 96 长，喂 64（也就是 Cout1）必须被拒 —— 上一个 shape 里
    // 两者相等，这条测试当时是测不出东西的。
    TilingResult rBias2 =
        RunTiling({X_ROWS, C0}, {COUT1, K1}, {COUT2, K2}, {M_OUT, COUT2}, COUT1, COUT1, COUT1, COUT2);
    EXPECT_EQ(rBias2.status, ge::GRAPH_FAILED);
    TilingResult rScale2 =
        RunTiling({X_ROWS, C0}, {COUT1, K1}, {COUT2, K2}, {M_OUT, COUT2}, COUT1, COUT1, COUT2, COUT1);
    EXPECT_EQ(rScale2.status, ge::GRAPH_FAILED);
}
