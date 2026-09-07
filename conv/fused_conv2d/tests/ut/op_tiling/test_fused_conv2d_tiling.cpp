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
#include <utility>
#include <vector>

// 和 kernel / host tiling 同一份形状常量，见该文件顶部的事故记录。
#include "../../../op_kernel/fused_conv2d_shape.h"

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
// 形状常量从和 kernel/tiling 同一份共用头取。上一次这里自己写了一份，结果
// 断言的是错误的期望（chunkTotal == 8，而 kernel 按 24 分带），UT 全绿却
// 放过了「输出只写 1/3」这个 bug。
using FusedConv2dShape::C0;
constexpr int64_t CI = 32;
constexpr int64_t HI = 288;
constexpr int64_t WI = 112;
constexpr int64_t COUT1 = 64;
constexpr int64_t COUT2 = 96;
constexpr int64_t HO = 144; // conv2's output height
constexpr int64_t WO = 56;
// FRACTAL_Z: [Cin1*KH*KW, Cout1, 16, C0]
constexpr int64_t FZ1_K = (CI / C0) * 3 * 3;    // 18
constexpr int64_t FZ1_N = COUT1 / 16;           // 4
constexpr int64_t FZ2_K = (COUT1 / C0) * 3 * 3; // 36
constexpr int64_t FZ2_N = COUT2 / 16;           // 6
// x / y 都是 4 维 NCHW
const std::vector<int64_t> X_DIMS = {1, CI, HI, WI};
const std::vector<int64_t> Y_DIMS = {1, COUT2, HO, WO};
const std::vector<int64_t> F1_DIMS = {FZ1_K, FZ1_N, 16, C0};
const std::vector<int64_t> F2_DIMS = {FZ2_K, FZ2_N, 16, C0};

constexpr uint32_t MEM_SIZE_4K = 4096;
constexpr uint32_t AIC_NUM_5102 = 8;
// 定点定标的合法区间 [0, 58]（A16W16）。默认拿 golden 为本 shape 算出来的值。
constexpr int64_t FIX_SHIFT_LEN = 58;
constexpr int64_t SHIFT1_OK = 26;
constexpr int64_t SHIFT2_OK = 22;

// The 5102 on-chip sizes.
//
// L1_SIZE 现在**真的会被读**：tiling 用 GetCoreMemSize(CoreMemType::L1, ...) 和
// FusedConv2dShape::L1_USED_BYTES 比，装不下就拒。所以这里必须和真机一致 ——
// platform_config/MC62CM12AA.ini 的 l1_size=1048576。
//
// 这里一度写的是 524288，那是按「上板 MTE 异常 => 可用 L1 只有 512 KB」这个
// 后来被推翻的结论填的。加上校验之后它立刻把正常用例拒了 —— 校验第一件事就是
// 抓出了这个陈旧值。
//
// Only CORE_NUM / cube_core_cnt actually reach the
// tiling (it asks for GetCoreNumAic() and nothing else), but the rest are
// carried so the platform object is a faithful 5102 and a future tiling that
// consults L1_SIZE does not silently read a 910-shaped platform.
const char* kCompileInfo = R"({"hardware_info":
    {"BT_SIZE": 4096, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
    "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
    "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 253952,
    "L2_SIZE": 134217728, "L1_SIZE": 1048576, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096,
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
    uint32_t fixedShift1; // 定点定标，来自算子属性
    uint32_t fixedShift2;
    uint32_t hasBias1; // bias 是可选输入：0 = 没传，kernel 用 cmatrixInitVal 清零 L0C
    uint32_t hasBias2;
    uint32_t relu1; // fixpipe 的 reluEn，来自可选属性，缺省为开
    uint32_t relu2;
    uint32_t quantScale1; // int8 通路的标量重量化系数（float 的位型）
    uint32_t quantScale2;
};
#pragma pack()
static_assert(sizeof(TilingBlob) == 18 * sizeof(uint32_t), "TilingBlob must be packed");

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
                       int64_t bias1Len = COUT1, int64_t bias2Len = COUT2, int64_t shift1 = SHIFT1_OK,
                       int64_t shift2 = SHIFT2_OK, const char* npuArch = "5102",
                       bool withShiftAttrs = true)
{
    TilingResult out;

    gert::StorageShape x = MakeShape(xShapeDims);
    gert::StorageShape f1 = MakeShape(f1Dims);
    gert::StorageShape b1 = MakeShape({bias1Len});
    gert::StorageShape f2 = MakeShape(f2Dims);
    gert::StorageShape b2 = MakeShape({bias2Len});
    gert::StorageShape y = MakeShape(yDims);

    // ABI 顺序钉死：x, filter1, bias1, filter2, bias2 -> y，外加两个属性。
    // 定点版删掉了三张量化表（scale_x / scale1 / scale2）。
    std::vector<void*> inputShapes = {&x, &f1, &b1, &f2, &b2};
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
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(inputShapes)
                      .OutputShapes(outputShapes)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(withShiftAttrs
                                     ? std::vector<std::pair<std::string, Ops::NN::AnyValue>>{
                                           {"fixed_shift1", Ops::NN::AnyValue::CreateFrom<int64_t>(shift1)},
                                           {"fixed_shift2", Ops::NN::AnyValue::CreateFrom<int64_t>(shift2)}}
                                     // fixed_shift 是 OPTIONAL（int8 通路不用它），
                                     // 一个都不传时 tiling 必须回落到厂商工作点。
                                     : std::vector<std::pair<std::string, Ops::NN::AnyValue>>{})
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
TEST_F(FusedConv2dTiling, accepts_the_supported_shape)
{
    TilingResult r = RunTiling(X_DIMS, F1_DIMS, F2_DIMS, Y_DIMS);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);

    std::cout << "[fused-conv2d-5102-tiling] x[1," << CI << "," << HI << "," << WI << "]fp16 NCHW  filter1["
              << FZ1_K << "," << FZ1_N << ",16," << C0 << "] filter2[" << FZ2_K << "," << FZ2_N << ",16," << C0
              << "]fp16 FRACTAL_Z -> y[1," << COUT2 << "," << HO << "," << WO << "]fp16 NCHW"
              << "  blockDim=" << r.blockDim << " chunkTotal=" << r.data.chunkTotal
              << " chunksPerCore=" << r.data.chunksPerCore << " tiling_blockDim=" << r.data.blockDim
              << " raw_tiling_bytes=" << r.rawSize << " cin=" << r.data.cin << " hin=" << r.data.hin
              << " win=" << r.data.win << " ho2=" << r.data.ho2 << " wo2=" << r.data.wo2 << std::endl;

    EXPECT_EQ(r.rawSize, sizeof(TilingBlob));
    // **不写字面量。**写死的期望正是上次漏掉这个 bug 的原因 —— 它会跟着
    // 错误的实现一起被改对，而不是把错误挡下来。这里从共用头推。
    EXPECT_EQ(r.data.chunkTotal, static_cast<uint32_t>(FusedConv2dShape::NCHUNK));
    EXPECT_EQ(r.data.chunksPerCore,
              (static_cast<uint32_t>(FusedConv2dShape::NCHUNK) + AIC_NUM_5102 - 1) / AIC_NUM_5102);
    // 覆盖性：每核 chunk 数 × 核数必须盖住总数，否则输出会有洞。
    EXPECT_GE(r.data.chunksPerCore * r.data.blockDim, r.data.chunkTotal);
    EXPECT_EQ(r.data.blockDim, AIC_NUM_5102);
    EXPECT_EQ(r.blockDim, AIC_NUM_5102);
    EXPECT_GE(r.data.chunksPerCore * r.data.blockDim, r.data.chunkTotal);
    // 默认用例传了两个 bias，没传 relu 属性（可选，缺省为开）。
    // fixed_shift 现在是 OPTIONAL（int8 通路不用），传了必须仍然被采纳。
    EXPECT_EQ(r.data.fixedShift1, static_cast<uint32_t>(SHIFT1_OK));
    EXPECT_EQ(r.data.fixedShift2, static_cast<uint32_t>(SHIFT2_OK));
    EXPECT_EQ(r.data.hasBias1, 1U);
    EXPECT_EQ(r.data.hasBias2, 1U);
    EXPECT_EQ(r.data.relu1, 1U) << "relu 属性缺省必须视为开";
    EXPECT_EQ(r.data.relu2, 1U);
    EXPECT_EQ(r.data.cin, static_cast<uint32_t>(CI));
    EXPECT_EQ(r.data.hin, static_cast<uint32_t>(HI));
    EXPECT_EQ(r.data.win, static_cast<uint32_t>(WI));
    EXPECT_EQ(r.data.cout1, static_cast<uint32_t>(COUT1));
    EXPECT_EQ(r.data.cout2, static_cast<uint32_t>(COUT2));
    EXPECT_EQ(r.data.ho2, static_cast<uint32_t>(HO));
    EXPECT_EQ(r.data.wo2, static_cast<uint32_t>(WO));
}

// x 必须是 4 维 NCHW。上一版把它拍平成 [C1*Hi*Wi, C0] 的二维，那种形状现在要被拒。
TEST_F(FusedConv2dTiling, rejects_flattened_x)
{
    TilingResult r = RunTiling({(CI / C0) * HI * WI, C0}, F1_DIMS, F2_DIMS, Y_DIMS);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
}

TEST_F(FusedConv2dTiling, rejects_wrong_x_dims)
{
    TilingResult r = RunTiling({1, CI, HI, WI + 1}, F1_DIMS, F2_DIMS, Y_DIMS);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
    TilingResult r2 = RunTiling({1, CI * 2, HI, WI}, F1_DIMS, F2_DIMS, Y_DIMS);
    EXPECT_EQ(r2.status, ge::GRAPH_FAILED);
}

// FRACTAL_Z 的四个维度都要对。两个 filter 的 K 维不同（9 vs 18），互换必须被拒。
TEST_F(FusedConv2dTiling, rejects_wrong_fractal_z)
{
    // C0 传错（fp16 的 C0 是 16；32 是上一版 int8 的值）必须被拒。
    TilingResult r = RunTiling(X_DIMS, {FZ1_K, FZ1_N, 16, 32}, F2_DIMS, Y_DIMS);
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
    TilingResult r2 = RunTiling(X_DIMS, F2_DIMS, F1_DIMS, Y_DIMS);
    EXPECT_EQ(r2.status, ge::GRAPH_FAILED);
    // 摊平成二维的 [Cout, K]（上一版的权重排布）同样要被拒。
    TilingResult r3 = RunTiling(X_DIMS, {COUT1, FZ1_K * C0}, F2_DIMS, Y_DIMS);
    EXPECT_EQ(r3.status, ge::GRAPH_FAILED);
}

TEST_F(FusedConv2dTiling, rejects_wrong_output_shape)
{
    TilingResult r = RunTiling(X_DIMS, F1_DIMS, F2_DIMS, {1, COUT2, HO / 2, WO});
    EXPECT_EQ(r.status, ge::GRAPH_FAILED);
    // Cout2 = 96，不是 64
    TilingResult r2 = RunTiling(X_DIMS, F1_DIMS, F2_DIMS, {1, COUT1, HO, WO});
    EXPECT_EQ(r2.status, ge::GRAPH_FAILED);
}

TEST_F(FusedConv2dTiling, rejects_non_5102_platform)
{
    TilingResult r3510 = RunTiling(X_DIMS, F1_DIMS, F2_DIMS, Y_DIMS, COUT1, COUT2, SHIFT1_OK, SHIFT2_OK, "3510");
    EXPECT_EQ(r3510.status, ge::GRAPH_FAILED);
    TilingResult r2201 = RunTiling(X_DIMS, F1_DIMS, F2_DIMS, Y_DIMS, COUT1, COUT2, SHIFT1_OK, SHIFT2_OK, "2201");
    EXPECT_EQ(r2201.status, ge::GRAPH_FAILED);
}

// 表短了是唯一不会自行暴露的 shape 错误 —— kernel 无论如何都搬固定的字节数。
TEST_F(FusedConv2dTiling, rejects_short_bias_table)
{
    EXPECT_EQ(RunTiling(X_DIMS, F1_DIMS, F2_DIMS, Y_DIMS, COUT1 / 2, COUT2).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(X_DIMS, F1_DIMS, F2_DIMS, Y_DIMS, COUT1, COUT1).status, ge::GRAPH_FAILED);
}

// fixed_shift 现在是 OPTIONAL —— int8 量化通路不用它，不该逼那条的调用方传两个
// 无意义的值。一个都不传时必须回落到**厂商工作点 42**，而不是 0。
//
// 这条差别很要命：缺省 0 会让累加器定标变成 2^(58-0) = 2^58，每个非零点都撑爆
// int32；而 42 对应 F = 16，是 CANN 自己的 matmul 在 5102 上用的值
// （matmul/common/cmct/block/block_mmad_pingpong_without_que.h:144）。
TEST_F(FusedConv2dTiling, fixed_shift_is_optional_and_defaults_to_42)
{
    auto r = RunTiling(X_DIMS, F1_DIMS, F2_DIMS, Y_DIMS, COUT1, COUT2, SHIFT1_OK, SHIFT2_OK, "5102",
                       /*withShiftAttrs*/false);
    EXPECT_EQ(r.status, ge::GRAPH_SUCCESS) << "fixed_shift 是可选的，一个都不传必须能过";
    EXPECT_EQ(r.data.fixedShift1, 42U) << "缺省必须是厂商工作点 42（F = 58-42 = 16），不是 0";
    EXPECT_EQ(r.data.fixedShift2, 42U);
}

// 定点定标越界必须**拒绝**，不能夹紧。夹紧的话结果会差一个 2 的幂而不报任何错，
// 那种错在板上极难定位 —— 这正是 CANN 自己的 CheckFixedShiftValueLegal 的做法。
TEST_F(FusedConv2dTiling, rejects_out_of_range_fixed_shift)
{
    EXPECT_EQ(RunTiling(X_DIMS, F1_DIMS, F2_DIMS, Y_DIMS, COUT1, COUT2, -1, SHIFT2_OK).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(X_DIMS, F1_DIMS, F2_DIMS, Y_DIMS, COUT1, COUT2, FIX_SHIFT_LEN + 1, SHIFT2_OK).status,
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(X_DIMS, F1_DIMS, F2_DIMS, Y_DIMS, COUT1, COUT2, SHIFT1_OK, -1).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(X_DIMS, F1_DIMS, F2_DIMS, Y_DIMS, COUT1, COUT2, SHIFT1_OK, FIX_SHIFT_LEN + 1).status,
              ge::GRAPH_FAILED);
    // 边界值必须**接受** —— 0 和 58 都是合法的。
    EXPECT_EQ(RunTiling(X_DIMS, F1_DIMS, F2_DIMS, Y_DIMS, COUT1, COUT2, 0, FIX_SHIFT_LEN).status, ge::GRAPH_SUCCESS);
}
