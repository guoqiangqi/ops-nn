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
 * \file test_dec_enc_fused_kernel_tiling.cpp
 * \brief DecEncFusedKernel 的 host tiling UT
 *
 * ---------------------------------------------------------------------------
 * 这个文件覆盖两件事
 * ---------------------------------------------------------------------------
 * 1. **形状拦截。** 算子这一版只服务一个形状，别的必须在 tiling 期干净地拒掉。这是
 *    需求里明确要求的行为，所以每一类错法都有一条用例：x 的形状、dtype、某个参数
 *    张量的形状、输出形状、非 5102 的部件。
 *
 *    拒绝是这个算子的**正确行为**，不是失败。别的形状不是"慢一点"，是算错或越界
 *    —— 分块号 t 的算式写死了 540 和 960，参数表下标写死了 16 组，UB 预算写死了
 *    4 个输入通道。
 *
 * 2. **tiling 字段顺序。** 下发的 blob 用 kernel 那份 device 镜像结构体
 *    （op_kernel/arch35/dec_enc_fused_kernel_struct.h）解回来，逐字段核对。
 *
 *    为什么非得这么测：host 的 TILING_DATA_DEF 和 device 的镜像是两份独立的字段表,
 *    顺序飘了**不会报任何错** —— kernel 只是从相邻字段读到别的值然后算出一堆错数。
 *    镜像里的 static_assert 只能抓到少字段和换宽度，抓不到顺序。这条用例用真实的
 *    host 序列化结果喂给真实的 device 结构体，顺序一错就红。
 */

#include <gtest/gtest.h>

#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "log/log.h"
#include "array_ops.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"

// 几何判据的唯一出处，和 tiling 用的是同一个头。
#include "../../../op_kernel/dec_enc_fused_kernel_shape.h"
// device 侧的 tiling 镜像 —— 用它解 host 发出来的 blob，正是要钉的那件事。
#include "../../../op_kernel/arch35/dec_enc_fused_kernel_struct.h"
#include "../../../op_host/dec_enc_fused_kernel_tiling.h"

namespace {
namespace S = DecEncFusedKernelShape;

constexpr size_t MEM_SIZE_4K = 4096;

// MC62CM12AA（1952 / 5102）的硬件参数，取自 MC62CM12AA.ini：UB 248 KB、8 个 cube
// 核 + 8 个 vector 核。这个算子是 AIV only，所以 vector_core_cnt 才是它关心的那个。
const char* kCompileInfo = R"({"hardware_info":
    {"BT_SIZE": 4096, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
    "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
    "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 253952,
    "L2_SIZE": 134217728, "L1_SIZE": 1048576, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096,
    "L0C_SIZE": 262144, "CORE_NUM": 8, "cube_core_cnt": 8, "vector_core_cnt": 8,
    "core_type_list": "CubeCore,VectorCore"}})";

// gert::StorageShape 只有 initializer_list 构造，所以逐维追加。origin 和 storage
// 都要填：tiling 读的是 GetStorageShape()。
gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t d : dims) {
        shape.MutableOriginShape().AppendDim(d);
        shape.MutableStorageShape().AppendDim(d);
    }
    return shape;
}

/*!
 * \brief 一次 tiling 调用的全部可变量。缺省就是**唯一支持的那组**，每条拒绝用例
 *        只改其中一项 —— 这样"被拒是因为我改的那一项"是显然的。
 */
struct Invocation {
    std::vector<int64_t> x{S::BATCH, S::CIN, S::HIN, S::WIN};
    std::vector<int64_t> channelScale{1, S::CIN, 1, 1};
    std::vector<int64_t> globalExponent{1, 1, 1, 1};
    std::vector<int64_t> globalBias{1, 1, 1, 1};
    std::vector<int64_t> channelMix{1, S::CIN, S::CIN, 1, 1};
    std::vector<int64_t> tileScale{S::TILES, S::CIN, 1, 1};
    std::vector<int64_t> tileExponent{S::TILES, 1, 1, 1};
    std::vector<int64_t> tileBias{S::TILES, 1, 1, 1};
    std::vector<int64_t> tileMix{S::TILES, S::CIN, S::CIN, 1, 1};
    std::vector<int64_t> y{S::BATCH, S::COUT, S::HIN, S::WIN};
    ge::DataType dtype = ge::DT_FLOAT;
    ge::DataType yDtype = ge::DT_FLOAT;
    const char* npuArch = "5102";
};

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint32_t blockDim = 0;
    size_t rawSize = 0;
    DecEncFusedKernelTilingData blob{};
};

TilingResult RunTiling(const Invocation& iv)
{
    TilingResult out;

    gert::StorageShape xs = MakeShape(iv.x);
    gert::StorageShape cs = MakeShape(iv.channelScale);
    gert::StorageShape ge_ = MakeShape(iv.globalExponent);
    gert::StorageShape gb = MakeShape(iv.globalBias);
    gert::StorageShape cm = MakeShape(iv.channelMix);
    gert::StorageShape ts = MakeShape(iv.tileScale);
    gert::StorageShape te = MakeShape(iv.tileExponent);
    gert::StorageShape tb = MakeShape(iv.tileBias);
    gert::StorageShape tm = MakeShape(iv.tileMix);
    gert::StorageShape ys = MakeShape(iv.y);

    // 顺序就是 dec_enc_fused_kernel_def.cpp 钉死的 ABI。九个输入全是 REQUIRED，
    // 所以这里没有 fused_conv2d 那种"可选输入要不要占位"的分支。
    std::vector<void*> inputShapes = {&xs, &cs, &ge_, &gb, &cm, &ts, &te, &tb, &tm};
    std::vector<uint32_t> irNum(inputShapes.size(), 1);
    std::vector<void*> outputShapes = {&ys};

    const std::string opType = "DecEncFusedKernel";
    // 这条炸了说明算子根本没注册 —— 几乎总是因为 op_host/dec_enc_fused_kernel_def.cpp
    // 或 IMPL_OP_OPTILING 那一行没编进模块，而那正是这个文件要抓的东西之一。
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    EXPECT_NE(impl, nullptr);
    if (impl == nullptr || impl->tiling == nullptr) {
        return out;
    }

    std::map<std::string, std::string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(kCompileInfo, socInfos, aicoreSpec, intrinsics);
    std::map<std::string, std::string> socVersionInfos = {{"NpuArch", iv.npuArch}};

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    int compileInfo = 0;

    auto tilingDataPtr = gert::TilingData::CreateCap(MEM_SIZE_4K);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(MEM_SIZE_4K);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    EXPECT_NE(tilingDataPtr, nullptr);
    if (tilingDataPtr == nullptr) {
        return out;
    }

    // TilingContextFaker 不可拷贝（拷贝构造是 deleted），链式调用返回的又是引用，
    // 所以必须先建对象再链，不能 auto faker = TilingContextFaker()...。
    gert::TilingContextFaker faker;
    faker.SetOpType(opType)
        .NodeIoNum(inputShapes.size(), 1)
        .IrInstanceNum(irNum)
        .InputShapes(inputShapes)
        .OutputShapes(outputShapes)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeOutputTd(0, iv.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .TilingData(tilingDataPtr.get())
        .Workspace(wsSize);
    for (size_t i = 0; i < inputShapes.size(); ++i) {
        faker.NodeInputTd(static_cast<int32_t>(i), iv.dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.Build();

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
        if (out.rawSize >= sizeof(DecEncFusedKernelTilingData)) {
            std::memcpy(&out.blob, ctx->GetRawTilingData()->GetData(), sizeof(DecEncFusedKernelTilingData));
        }
    }
    return out;
}
} // namespace

class DecEncFusedKernelTiling : public testing::Test {};

/*!
 * 支持的那一组形状必须被接受，而且下发的几何要和共用头算出来的完全一致。
 */
TEST_F(DecEncFusedKernelTiling, AcceptsTheSupportedShape)
{
    const TilingResult r = RunTiling(Invocation{});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS) << "唯一支持的形状被拒了";

    const int32_t rows = S::PickRowsPerTile();
    ASSERT_GT(rows, 0);
    const S::Geometry geom = S::DeriveWithRows(rows);

    // 当前几何：6 行 x 960 列，一个空间块切 90 个分块，全图 1440 个。
    EXPECT_EQ(geom.rowsPerTile, 6);
    EXPECT_EQ(geom.tilesPerBlock, 90);
    EXPECT_EQ(geom.tileTotal, 1440);
    EXPECT_LE(geom.ubBytes, S::UB_BYTES);

    EXPECT_EQ(r.blob.rowsPerTile, static_cast<uint32_t>(geom.rowsPerTile));
    EXPECT_EQ(r.blob.colsPerTile, static_cast<uint32_t>(geom.colsPerTile));
    EXPECT_EQ(r.blob.tilesPerBlock, static_cast<uint32_t>(geom.tilesPerBlock));
    EXPECT_EQ(r.blob.tileTotal, static_cast<uint32_t>(geom.tileTotal));
    EXPECT_EQ(r.blob.chTileElems, static_cast<uint32_t>(geom.chTileElems));
}

/*!
 * 字段顺序：用 device 镜像解 host 真实发出来的 blob，逐字段核对。
 *
 * 这条用例是"顺序"的唯一防线 —— 见文件头的说明。它和上面那条的区别在于它检查的是
 * **字段之间的关系**而不只是数值：tilesPerCore * blockDim 必须覆盖 tileTotal，
 * tilesPerBlock * TILES 必须等于 tileTotal，chTileElems 必须等于两个边长之积。
 * 任何一对字段读串了，这些关系就不成立。
 */
TEST_F(DecEncFusedKernelTiling, TilingFieldOrderRoundTrips)
{
    const TilingResult r = RunTiling(Invocation{});
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    ASSERT_GE(r.rawSize, sizeof(DecEncFusedKernelTilingData)) << "下发的 blob 比 device 镜像还小";

    EXPECT_EQ(r.blob.chTileElems, r.blob.rowsPerTile * r.blob.colsPerTile)
        << "chTileElems 和两个边长对不上 —— 字段顺序飘了";
    EXPECT_EQ(r.blob.tileTotal, r.blob.tilesPerBlock * static_cast<uint32_t>(S::TILES))
        << "tileTotal 和 tilesPerBlock 对不上 —— 字段顺序飘了";
    EXPECT_EQ(r.blob.colsPerTile, static_cast<uint32_t>(S::BLK_W)) << "分块宽度必须是整个空间块的宽";
    EXPECT_EQ(static_cast<uint32_t>(S::BLK_H) % r.blob.rowsPerTile, 0u)
        << "分块高度必须整除空间块高，否则分块会跨 hBlk 边界、需要两组参数";

    // 分核：每核的份额乘核数必须盖住全部分块，且不多出一整个核的量。
    ASSERT_GT(r.blob.blockDim, 0u);
    ASSERT_GT(r.blob.tilesPerCore, 0u);
    EXPECT_EQ(r.blob.blockDim, r.blockDim) << "blob 里的 blockDim 和 SetBlockDim 不一致";
    EXPECT_GE(r.blob.tilesPerCore * r.blob.blockDim, r.blob.tileTotal) << "有分块没人算";
    EXPECT_LT(r.blob.tilesPerCore * (r.blob.blockDim - 1), r.blob.tileTotal) << "有核一个分块都分不到";
}

/*!
 * 以下都是**拒绝**用例。每条只改缺省 Invocation 里的一项。
 */
TEST_F(DecEncFusedKernelTiling, RejectsWrongSpatialSize)
{
    Invocation iv;
    iv.x = {S::BATCH, S::CIN, S::HIN, 1920}; // 1920 不是 3840
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

TEST_F(DecEncFusedKernelTiling, RejectsWrongChannelCount)
{
    Invocation iv;
    iv.x = {S::BATCH, 8, S::HIN, S::WIN}; // 8 个输入通道而不是 4
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

TEST_F(DecEncFusedKernelTiling, RejectsWrongRank)
{
    Invocation iv;
    iv.x = {S::CIN, S::HIN, S::WIN}; // 三维
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

TEST_F(DecEncFusedKernelTiling, RejectsNonFp32Input)
{
    Invocation iv;
    iv.dtype = ge::DT_FLOAT16;
    iv.yDtype = ge::DT_FLOAT16;
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

TEST_F(DecEncFusedKernelTiling, RejectsNonFp32Output)
{
    Invocation iv;
    iv.yDtype = ge::DT_FLOAT16; // 输入 fp32、输出 fp16
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

/*!
 * 参数张量的长度错了必须拒。这一条尤其要有：短了的参数表是**唯一不会自己暴露**的
 * 形状错误 —— kernel 按 16 组去取标量，表短了就读到表外的内存，拿到的是垃圾数而
 * 不是报错。
 */
TEST_F(DecEncFusedKernelTiling, RejectsShortTileParamTable)
{
    Invocation iv;
    iv.tileScale = {8, S::CIN, 1, 1}; // 8 组而不是 16 组
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

TEST_F(DecEncFusedKernelTiling, RejectsWrongMixMatrixShape)
{
    Invocation iv;
    iv.tileMix = {S::TILES, S::CIN, 1, 1, 1}; // 少了混合矩阵的输入通道那一维
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

TEST_F(DecEncFusedKernelTiling, RejectsWrongOutputChannelCount)
{
    Invocation iv;
    iv.y = {S::BATCH, 16, S::HIN, S::WIN}; // 16 而不是 8 路 x 4 = 32
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}

/*!
 * 非 5102 的部件必须拒。kernel 用的是 dav-510r2 的 regbase 向量通路，op def 也只
 * 注册了 mc62 一个配置；万一有图绕到别的部件上跑到这个 tiling，要在这里拒掉，而不是
 * 为一个不存在的二进制发起 launch。
 */
TEST_F(DecEncFusedKernelTiling, RejectsNon5102Arch)
{
    Invocation iv;
    iv.npuArch = "3510"; // ascend950
    EXPECT_EQ(RunTiling(iv).status, ge::GRAPH_FAILED);
}
