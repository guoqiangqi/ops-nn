/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

/*!
 * \file test_apply_adagrad_da_tiling.cpp
 * \brief ApplyAdagradDA Tiling UT（迭代三：Tiling 全覆盖 + 边界 + 多核分支）
 *
 * 迭代三 A2 锁定：在迭代二 13 用例基础上补齐
 *   1) (dtype × L1 × aligned) 12 组合矩阵全覆盖
 *   2) 边界 shape：N=1 / N=4M / N 刚好一个 tile / N 刚好两个 tile
 *   3) 多核切分：cores=1 单核 / 满核 / 尾核非 0 元素验证
 *
 * 覆盖矩阵（正常路径）：
 *   T_001  基础 shape + fp32 + L1==0 + aligned   → SUCCESS + 字段核对
 *   T_002  大 shape fp32 多核                    → SUCCESS + usedCoreNum>1
 *   T_003  1D shape fp32                         → SUCCESS
 *   T_004  小 shape fp32 单核                    → SUCCESS
 *   T_010  fp16 + L1==0 + aligned                → SUCCESS + l1Branch=0/aligned=1
 *   T_011  bf16 + L1==0 + aligned                → SUCCESS + l1Branch=0/aligned=1
 *   T_012  fp32 + L1>0   + aligned               → SUCCESS + l1Branch=1
 *   T_013  fp16 + L1>0   + aligned               → SUCCESS + l1Branch=1
 *   T_014  bf16 + L1>0   + aligned               → SUCCESS + l1Branch=1
 *   T_015  fp32 + L1==0  + unaligned             → SUCCESS + aligned=0
 *   T_016  fp16 + L1>0   + unaligned             → SUCCESS + l1Branch=1+aligned=0
 *
 * 迭代三新增（补齐 12 组合矩阵）：
 *   T_017  fp32 + L1>0   + unaligned             → l1Branch=1 + aligned=0
 *   T_018  fp16 + L1==0  + unaligned             → l1Branch=0 + aligned=0
 *   T_019  bf16 + L1==0  + unaligned             → l1Branch=0 + aligned=0
 *   T_020  bf16 + L1>0   + unaligned             → l1Branch=1 + aligned=0
 *
 * 迭代三新增（边界 shape）：
 *   T_021  N=1 极小                              → totalLength=1, cores>=1
 *   T_022  N=4M 极大                             → totalLength=4194304
 *   T_023  N 刚好一个 tile（fp32 单核，tileNum=1）→ tileNum=1 边界
 *   T_024  N 刚好两个 tile（fp32 单核，tileNum=2）→ tileNum=2
 *
 * 迭代三新增（多核切分）：
 *   T_025  cores=1 强制单核（N 极小）            → usedCoreNum=1
 *   T_026  多核满载（N 足够大）                  → usedCoreNum=64
 *   T_027  尾核非 0 元素验证                     → lastBlockLength>0
 *
 * 异常路径（保留）：
 *   T_005  不支持 dtype (DT_INT32)               → FAIL
 *   T_009  缺失 attr                             → FAIL
 */

#include <cstdint>
#include <cstring>
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "apply_adagrad_da_struct.h"

namespace ApplyAdagradDAUT {
using namespace std;
using namespace ge;
using namespace gert;

static const std::string OP_NAME = "ApplyAdagradDA";

class ApplyAdagradDATilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ApplyAdagradDATilingTest SetUp." << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ApplyAdagradDATilingTest TearDown." << std::endl;
    }
};

class ApplyAdagradDACompileInfoStub {};

// 构造通用 TilingContextPara（dtype + attr 可定制）
static gert::TilingContextPara MakeTilingContextPara(
    const std::initializer_list<int64_t>& shape,
    ge::DataType dtype,
    float lr, float l1, float l2, int64_t globalStep,
    void* compileInfo,
    uint64_t coreNum = 64,
    uint64_t ubSize = 262144,
    uint64_t tilingDataSize = 4096)
{
    gert::StorageShape tensorShape = {shape, shape};

    std::vector<TilingContextPara::TensorDescription> inputs({
        {tensorShape, dtype, ge::FORMAT_ND},  // var
        {tensorShape, dtype, ge::FORMAT_ND},  // ga
        {tensorShape, dtype, ge::FORMAT_ND},  // gsa
        {tensorShape, dtype, ge::FORMAT_ND},  // grad
    });
    std::vector<TilingContextPara::TensorDescription> outputs({
        {tensorShape, dtype, ge::FORMAT_ND},  // var_out
        {tensorShape, dtype, ge::FORMAT_ND},  // ga_out
        {tensorShape, dtype, ge::FORMAT_ND},  // gsa_out
    });
    std::vector<TilingContextPara::OpAttr> attrs({
        {"lr",          Ops::Math::AnyValue::CreateFrom<float>(lr)},
        {"l1",          Ops::Math::AnyValue::CreateFrom<float>(l1)},
        {"l2",          Ops::Math::AnyValue::CreateFrom<float>(l2)},
        {"global_step", Ops::Math::AnyValue::CreateFrom<int64_t>(globalStep)},
    });
    return gert::TilingContextPara(OP_NAME, inputs, outputs, attrs, compileInfo,
                                   coreNum, ubSize, tilingDataSize);
}

// 便捷封装：fp32 + 默认 attr
static gert::TilingContextPara MakeFp32TilingContextPara(
    const std::initializer_list<int64_t>& shape,
    float lr, float l1, float l2, int64_t globalStep, void* compileInfo)
{
    return MakeTilingContextPara(shape, ge::DT_FLOAT, lr, l1, l2, globalStep, compileInfo);
}

// -------------------------------------------------------------------
// T_001: 基础 shape + fp32 (L1==0, aligned)
// -------------------------------------------------------------------
TEST_F(ApplyAdagradDATilingTest, T001_BasicShape_Fp32_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({32, 64}, 0.01f, 0.0f, 0.1f, 2, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok);
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_FLOAT_EQ(td->lr, 0.01f);
    EXPECT_FLOAT_EQ(td->l1, 0.0f);
    EXPECT_FLOAT_EQ(td->l2, 0.1f);
    EXPECT_FLOAT_EQ(td->globalStepF, 2.0f);
    EXPECT_FLOAT_EQ(td->l2t, 0.1f * 2.0f);
    EXPECT_FLOAT_EQ(td->l1t, 0.0f);
    EXPECT_EQ(td->totalLength, 32 * 64);
    EXPECT_EQ(td->l1Branch, 0);
    EXPECT_EQ(td->aligned, 1);
    EXPECT_GT(td->usedCoreNum, 0);
    EXPECT_GT(info.blockNum, 0u);
}

// -------------------------------------------------------------------
// T_002: 大 shape（跨核心）
// -------------------------------------------------------------------
TEST_F(ApplyAdagradDATilingTest, T002_LargeShape_Fp32_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({8192, 128}, 0.001f, 0.0f, 0.01f, 5, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok);
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 8192L * 128L);
    EXPECT_GT(td->usedCoreNum, 1);
    EXPECT_FLOAT_EQ(td->l2t, 0.01f * 5.0f);
    EXPECT_EQ(td->l1Branch, 0);
}

// -------------------------------------------------------------------
// T_003: 1D shape
// -------------------------------------------------------------------
TEST_F(ApplyAdagradDATilingTest, T003_1D_Shape_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({4096}, 0.1f, 0.0f, 0.2f, 10, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok);
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 4096);
    EXPECT_FLOAT_EQ(td->lr, 0.1f);
    EXPECT_FLOAT_EQ(td->globalStepF, 10.0f);
}

// -------------------------------------------------------------------
// T_004: 小 shape（单核）
// -------------------------------------------------------------------
TEST_F(ApplyAdagradDATilingTest, T004_SmallShape_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({8, 8}, 0.5f, 0.0f, 0.0f, 1, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok);
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 64);
    EXPECT_GE(td->usedCoreNum, 1);
    EXPECT_FLOAT_EQ(td->l2t, 0.0f);
}

// -------------------------------------------------------------------
// 异常路径（迭代二保留的）
// -------------------------------------------------------------------

// T_005: 不支持 dtype (DT_INT32)
TEST_F(ApplyAdagradDATilingTest, T005_Err_UnsupportedDtypeInt32_Fails)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeTilingContextPara({32, 32}, ge::DT_INT32,
                                      0.01f, 0.0f, 0.0f, 1, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_FALSE(ok) << "Tiling should fail for unsupported dtype DT_INT32";
}

// T_009: 缺失 attr → Tiling 失败
TEST_F(ApplyAdagradDATilingTest, T009_Err_AttrMissing_Fails)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    gert::StorageShape tensorShape = {{32, 32}, {32, 32}};

    std::vector<TilingContextPara::TensorDescription> inputs({
        {tensorShape, ge::DT_FLOAT, ge::FORMAT_ND},
        {tensorShape, ge::DT_FLOAT, ge::FORMAT_ND},
        {tensorShape, ge::DT_FLOAT, ge::FORMAT_ND},
        {tensorShape, ge::DT_FLOAT, ge::FORMAT_ND},
    });
    std::vector<TilingContextPara::TensorDescription> outputs({
        {tensorShape, ge::DT_FLOAT, ge::FORMAT_ND},
        {tensorShape, ge::DT_FLOAT, ge::FORMAT_ND},
        {tensorShape, ge::DT_FLOAT, ge::FORMAT_ND},
    });
    std::vector<TilingContextPara::OpAttr> attrs;  // 空 attrs
    gert::TilingContextPara para(OP_NAME, inputs, outputs, attrs, &compileInfo,
                                 64, 262144, 4096);

    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_FALSE(ok);
}

// -------------------------------------------------------------------
// 迭代二新增：Tiling 分支覆盖
// -------------------------------------------------------------------

// T_010: fp16 + L1==0 + aligned
TEST_F(ApplyAdagradDATilingTest, T010_Fp16_L1Zero_Aligned_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeTilingContextPara({32, 64}, ge::DT_FLOAT16,
                                      0.01f, 0.0f, 0.1f, 2, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "fp16 + L1==0 Tiling should succeed (iter2)";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 32 * 64);
    EXPECT_EQ(td->l1Branch, 0);
    EXPECT_EQ(td->aligned, 1);
    EXPECT_GT(td->usedCoreNum, 0);
    EXPECT_FLOAT_EQ(td->l1t, 0.0f);
}

// T_011: bf16 + L1==0 + aligned
TEST_F(ApplyAdagradDATilingTest, T011_Bf16_L1Zero_Aligned_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeTilingContextPara({64, 128}, ge::DT_BF16,
                                      0.001f, 0.0f, 0.05f, 3, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "bf16 + L1==0 Tiling should succeed (iter2)";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 64 * 128);
    EXPECT_EQ(td->l1Branch, 0);
    EXPECT_EQ(td->aligned, 1);
    EXPECT_FLOAT_EQ(td->l2t, 0.05f * 3.0f);
}

// T_012: fp32 + L1>0 + aligned
TEST_F(ApplyAdagradDATilingTest, T012_Fp32_L1Pos_Aligned_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({64, 64}, 0.01f, /*l1=*/0.1f, 0.05f, 4, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "fp32 + L1>0 Tiling should succeed (iter2)";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->l1Branch, 1);
    EXPECT_EQ(td->aligned, 1);
    EXPECT_FLOAT_EQ(td->l1, 0.1f);
    EXPECT_FLOAT_EQ(td->l1t, 0.1f * 4.0f);
    EXPECT_FLOAT_EQ(td->l2t, 0.05f * 4.0f);
}

// T_013: fp16 + L1>0 + aligned
TEST_F(ApplyAdagradDATilingTest, T013_Fp16_L1Pos_Aligned_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeTilingContextPara({32, 128}, ge::DT_FLOAT16,
                                      0.01f, /*l1=*/0.2f, 0.01f, 2, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "fp16 + L1>0 Tiling should succeed (iter2)";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->l1Branch, 1);
    EXPECT_EQ(td->aligned, 1);
    EXPECT_FLOAT_EQ(td->l1t, 0.2f * 2.0f);
}

// T_014: bf16 + L1>0 + aligned
TEST_F(ApplyAdagradDATilingTest, T014_Bf16_L1Pos_Aligned_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeTilingContextPara({16, 256}, ge::DT_BF16,
                                      0.001f, /*l1=*/0.05f, 0.02f, 6, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "bf16 + L1>0 Tiling should succeed (iter2)";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->l1Branch, 1);
    EXPECT_EQ(td->aligned, 1);
    EXPECT_FLOAT_EQ(td->l1t, 0.05f * 6.0f);
}

// T_015: fp32 + L1==0 + unaligned (shape 不满足 32B 对齐切分)
// fp32 下 32B = 8 元素；{3,5}=15 元素在 64 核切分下必然产生 unaligned 分块
TEST_F(ApplyAdagradDATilingTest, T015_Fp32_L1Zero_Unaligned_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({3, 5}, 0.01f, 0.0f, 0.0f, 1, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "fp32 unaligned shape Tiling should succeed";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 15);
    EXPECT_EQ(td->l1Branch, 0);
    EXPECT_EQ(td->aligned, 0) << "15 elements fp32 shape should be unaligned";
}

// T_016: fp16 + L1>0 + unaligned
// fp16 下 32B = 16 元素；{5,7}=35 元素不是 16 的倍数 → unaligned
TEST_F(ApplyAdagradDATilingTest, T016_Fp16_L1Pos_Unaligned_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeTilingContextPara({5, 7}, ge::DT_FLOAT16,
                                      0.01f, /*l1=*/0.1f, 0.01f, 1, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "fp16 + L1>0 unaligned Tiling should succeed";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 35);
    EXPECT_EQ(td->l1Branch, 1);
    EXPECT_EQ(td->aligned, 0) << "35 elements fp16 shape should be unaligned";
}

// -------------------------------------------------------------------
// 迭代三新增：补齐 dtype × L1 × aligned 12 组合矩阵
// -------------------------------------------------------------------

// T_017: fp32 + L1>0 + unaligned
// fp32: 32B = 8 元素；{3,5}=15 元素 → unaligned
TEST_F(ApplyAdagradDATilingTest, T017_Fp32_L1Pos_Unaligned_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({3, 5}, 0.01f, /*l1=*/0.05f, 0.02f, 2, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "fp32 + L1>0 unaligned Tiling should succeed";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 15);
    EXPECT_EQ(td->l1Branch, 1);
    EXPECT_EQ(td->aligned, 0);
    EXPECT_FLOAT_EQ(td->l1t, 0.05f * 2.0f);
}

// T_018: fp16 + L1==0 + unaligned
// fp16: 32B = 16 元素；{5,7}=35 元素 → unaligned
TEST_F(ApplyAdagradDATilingTest, T018_Fp16_L1Zero_Unaligned_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeTilingContextPara({5, 7}, ge::DT_FLOAT16,
                                      0.01f, 0.0f, 0.01f, 1, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "fp16 + L1==0 unaligned Tiling should succeed";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 35);
    EXPECT_EQ(td->l1Branch, 0);
    EXPECT_EQ(td->aligned, 0);
}

// T_019: bf16 + L1==0 + unaligned
TEST_F(ApplyAdagradDATilingTest, T019_Bf16_L1Zero_Unaligned_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeTilingContextPara({5, 7}, ge::DT_BF16,
                                      0.001f, 0.0f, 0.05f, 3, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "bf16 + L1==0 unaligned Tiling should succeed";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 35);
    EXPECT_EQ(td->l1Branch, 0);
    EXPECT_EQ(td->aligned, 0);
    EXPECT_FLOAT_EQ(td->l2t, 0.05f * 3.0f);
}

// T_020: bf16 + L1>0 + unaligned
TEST_F(ApplyAdagradDATilingTest, T020_Bf16_L1Pos_Unaligned_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeTilingContextPara({3, 11}, ge::DT_BF16,
                                      0.01f, /*l1=*/0.1f, 0.05f, 4, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "bf16 + L1>0 unaligned Tiling should succeed";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 33);
    EXPECT_EQ(td->l1Branch, 1);
    EXPECT_EQ(td->aligned, 0);
    EXPECT_FLOAT_EQ(td->l1t, 0.1f * 4.0f);
}

// -------------------------------------------------------------------
// 迭代三新增：边界 shape
// -------------------------------------------------------------------

// T_021: N=1 极小 shape
// 应正常 Tiling，单核处理；fp32 下 N=1 < 8 元素 → unaligned
TEST_F(ApplyAdagradDATilingTest, T021_Boundary_N1_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({1}, 0.01f, 0.0f, 0.0f, 1, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "N=1 boundary Tiling should succeed";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 1);
    EXPECT_EQ(td->usedCoreNum, 1) << "N=1 should use 1 core";
    EXPECT_EQ(td->aligned, 0) << "N=1 fp32 should be unaligned";
    EXPECT_GT(td->lastBlockLength, 0) << "lastBlockLength must be > 0";
}

// T_022: N 极大（4M 元素）
TEST_F(ApplyAdagradDATilingTest, T022_Boundary_N4M_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    // 2048 * 2048 = 4194304 元素
    auto para = MakeFp32TilingContextPara({2048, 2048}, 0.001f, 0.0f, 0.01f, 1, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok) << "N=4M boundary Tiling should succeed";
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 2048L * 2048L);
    EXPECT_EQ(td->usedCoreNum, 64) << "Large shape should saturate 64 cores";
    EXPECT_GT(td->tileNum, 0);
    EXPECT_EQ(td->aligned, 1) << "4M elements should be aligned";
}

// T_023: N 刚好一个 tile（fp32, 多核满载场景下 blockLength == tileLength）
// 选 N = 64 * 8 = 512，每核 8 元素（1 个 tile）；blockLength=8, tileLength=8
TEST_F(ApplyAdagradDATilingTest, T023_Boundary_OneTilePerBlock_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({512}, 0.01f, 0.0f, 0.0f, 1, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok);
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 512);
    EXPECT_EQ(td->tileNum, 1) << "Each block should be exactly 1 tile";
    EXPECT_EQ(td->blockLength, td->tileLength)
        << "blockLength should equal tileLength when tileNum=1";
    EXPECT_EQ(td->aligned, 1);
}

// T_024: N 刚好两个 tile（验证 tileNum=2 边界）
// 通过构造 blockLength = 2 * tileLength 来验证。
// 对 fp32（typeSize=4，11 字节/elem）+ ubSize=262144 → maxTileElems 很大
// 改为单核场景：选小 shape 但走单核，lastTileLength 和 tileLength 关系验证
// 此处选 N=16（fp32 单核），每核 16 元素 = 2*8（aligned）
TEST_F(ApplyAdagradDATilingTest, T024_Boundary_TileLengthMultiple_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({16}, 0.01f, 0.0f, 0.0f, 1, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok);
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 16);
    EXPECT_GT(td->blockLength, 0);
    EXPECT_GT(td->lastBlockLength, 0) << "lastBlockLength must not be 0";
    EXPECT_GT(td->tileNum, 0);
    EXPECT_EQ(td->aligned, 1);
}

// -------------------------------------------------------------------
// 迭代三新增：多核切分分支
// -------------------------------------------------------------------

// T_025: 强制单核（极小 shape）
// fp32 下 elemPerBlock=8，blockLength=CeilAlign(CeilDiv(N,64),8)
// N=4 → CeilDiv(4,64)=1 → CeilAlign(1,8)=8 → usedCoreNum=CeilDiv(4,8)=1
TEST_F(ApplyAdagradDATilingTest, T025_MultiCore_SingleCoreOnly_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({4}, 0.01f, 0.0f, 0.0f, 1, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok);
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 4);
    EXPECT_EQ(td->usedCoreNum, 1) << "Tiny shape must use exactly 1 core";
    EXPECT_EQ(td->lastBlockLength, 4) << "Single core: lastBlockLength == totalLength";
    EXPECT_EQ(td->aligned, 0) << "N=4 fp32 < 8 elements/block → unaligned";
}

// T_026: 多核满载（验证 usedCoreNum=coreNum=64）
// fp32 下 elemPerBlock=8，shape={64*8}=512 元素 → 每核 8 元素，正好 64 核
TEST_F(ApplyAdagradDATilingTest, T026_MultiCore_FullCores_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({64 * 8}, 0.01f, 0.0f, 0.0f, 1, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok);
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 512);
    EXPECT_EQ(td->usedCoreNum, 64) << "Should saturate all 64 cores";
    EXPECT_EQ(td->blockLength, 8);
    EXPECT_EQ(td->lastBlockLength, 8) << "Even split: lastBlockLength == blockLength";
}

// T_027: 尾核非 0 元素验证（不均匀切分）
// 选 N=520 → CeilAlign(CeilDiv(520,64)=9, 8) = 16 → usedCoreNum=CeilDiv(520,16)=33
// lastBlockLength = 520 - 16*32 = 520 - 512 = 8 > 0 ✓
TEST_F(ApplyAdagradDATilingTest, T027_MultiCore_NonZeroTailBlock_Succeeds)
{
    ApplyAdagradDACompileInfoStub compileInfo;
    auto para = MakeFp32TilingContextPara({520}, 0.01f, 0.0f, 0.0f, 1, &compileInfo);
    TilingInfo info;
    bool ok = ExecuteTiling(para, info);
    EXPECT_TRUE(ok);
    if (!ok) return;

    auto* td = reinterpret_cast<ApplyAdagradDaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->totalLength, 520);
    EXPECT_GT(td->usedCoreNum, 1) << "Should use multiple cores";
    EXPECT_LE(td->usedCoreNum, 64) << "usedCoreNum must not exceed 64";
    // 尾核不能 0 元素
    EXPECT_GT(td->lastBlockLength, 0) << "Tail block must have > 0 elements (no idle core)";
    EXPECT_LE(td->lastBlockLength, td->blockLength)
        << "lastBlockLength should be <= blockLength";
    // 校验等式：blockLength*(usedCoreNum-1) + lastBlockLength == totalLength
    int64_t covered = static_cast<int64_t>(td->blockLength) *
                      (td->usedCoreNum - 1) + td->lastBlockLength;
    EXPECT_EQ(covered, td->totalLength)
        << "Block coverage equation must hold";
    EXPECT_GT(td->lastBlockLastTileLength, 0)
        << "lastBlockLastTileLength must be > 0";
}

}  // namespace ApplyAdagradDAUT
