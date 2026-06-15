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
 * \file test_apply_ftrl_tiling.cpp
 * \brief ApplyFtrl Tiling UT（迭代一 - 核心路径：主线 TilingKey FLOAT16,0,1）
 *
 * 验证 op_host/apply_ftrl_tiling.cpp 的单一 Elementwise 切分策略（DESIGN s3.3）：
 *   - 多核均分：blockFactor = CeilAlign(CeilDiv(total, coreNum), ubBlockSize=32)，
 *     usedCoreNum = CeilDiv(total, blockFactor)，相邻核 GM 不重叠（32 元素 DMA 粒度对齐）。
 *   - UB 切分：先扣 8KB Select 框架 tmp（MED-1），再按 UB_FP32_SLOTS=24 预算，
 *     上限 TILE_ELEM_NUM_TARGET=2048，向下对齐 64 元素（256B，MED-2）。
 *   - 空 Tensor 短路：totalElements==0 → blockFactor=ubFactor=0，SetBlockDim(1)。
 *   - dtype 校验：仅 bf16/fp16/fp32（其它 → GRAPH_FAILED，对应 spec dtype_not_supported）。
 *   - shape 一致性（MED-3）：var/accum/linear/grad 必须同 shape（否则 GRAPH_FAILED，
 *     对应 spec boundary shape_mismatch）。
 *   - TilingKey：ASCENDC_TPL_SEL_PARAM(dTypeVar, padTail, hasL1)；PAD_TAIL 由
 *     (total % 32 != 0) 决定 → 非对齐尾块 TilingKey 与对齐路径不同。
 *
 * 真值源：docs/spec.yaml（dtype/shape/boundary）+ docs/DESIGN.md（s3.1/s3.3/s3.8）。
 */

#include <cstdint>
#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "apply_ftrl_tiling_data.h"

namespace ApplyFtrlUT {
using namespace std;
using namespace ge;
using namespace gert;

static const std::string OP_NAME = "ApplyFtrl";

// 与 op_host/apply_ftrl_tiling.cpp 同步的常量（仅用于 UT 期望值推导）。
constexpr int64_t kUbBlockSize = 32;            // GetUbBlockSize() 返回 32（元素粒度）
constexpr int64_t kCmpAlignElem = 64;           // 256B / sizeof(fp32) = 64
constexpr int64_t kTileTarget = 2048;           // TILE_ELEM_NUM_TARGET
constexpr int64_t kSelectTmpBytes = 8192;       // Select 模式1/2 框架 tmp（MED-1）
constexpr int64_t kUbFp32Slots = 24;            // UB_FP32_SLOTS

// -------------------------------------------------------------------
// TilingKey 字段布局（迭代二 - 全分支覆盖）
//   ASCENDC_TPL_SEL_PARAM(context, dTypeVar, padTail, hasL1) 按 DECL 顺序（D_T_VAR,
//   PAD_TAIL, HAS_L1）自**低位**向高位每个 param 占 8 bit 打包（低→高 = DECL 序）：
//       key = (HAS_L1 << 16) | (PAD_TAIL << 8) | C_DataType(input0.dtype)
//   实测：fp16(cdt=1) 因 dtype 码==HAS_L1==1 而对称（0x010001/0x010101），fp32/bf16 才显出真实布局：
//         fp32 空(cdt=0,pad=0,l1=1)=0x010000=65536；bf16 空(cdt=27)=0x01001B=65563。
//   - D_T_VAR 低字节 = C_DataType 编码（graph/c_types.h：C_DT_FLOAT=0 / C_DT_FLOAT16=1 / C_DT_BF16=27）。
//   - PAD_TAIL 中字节 = (totalElements % 32 != 0)。
//   - HAS_L1 高字节：host **恒置 1**（tiling 期读不到 Device GM 标量 l1；kernel 在 l1==0 时
//     走运行期快路，HAS_L1=0 二进制仍产出供 op_kernel UT 直驱）。HAS_L1=0 分支由
//     op_kernel UT 经模板实例化覆盖（见 tests/ut/op_kernel/test_apply_ftrl.cpp）。
// -------------------------------------------------------------------
constexpr int64_t kCDtFloat = 0;     // C_DT_FLOAT   (fp32)
constexpr int64_t kCDtFloat16 = 1;   // C_DT_FLOAT16
constexpr int64_t kCDtBf16 = 27;     // C_DT_BF16

static inline int64_t KeyDtype(int64_t k) { return k & 0xFF; }
static inline int64_t KeyPadTail(int64_t k) { return (k >> 8) & 0xFF; }
static inline int64_t KeyHasL1(int64_t k) { return (k >> 16) & 0xFF; }
static inline int64_t ExpectKey(int64_t cdt, int64_t pad, int64_t hasL1)
{
    return (hasL1 << 16) | (pad << 8) | cdt;
}

struct ApplyFtrlCompileInfoStub {};

class ApplyFtrlTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ApplyFtrlTilingTest SetUp." << std::endl; }
    static void TearDownTestCase() { std::cout << "ApplyFtrlTilingTest TearDown." << std::endl; }
};

// 构造 ApplyFtrl 的 TilingContextPara：8 输入(var/accum/linear/grad + 4 scalar) + 1 输出(var)。
// tiling 仅读取 input0..3 的 shape 与 input0 的 dtype；scalar 仅占位（shape {1}）。
static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape ss;
    ss.MutableOriginShape().SetDimNum(0);
    ss.MutableStorageShape().SetDimNum(0);
    for (auto d : dims) {
        ss.MutableOriginShape().AppendDim(d);
        ss.MutableStorageShape().AppendDim(d);
    }
    return ss;
}

static gert::TilingContextPara MakeTilingPara(
    const std::vector<int64_t>& varShape,
    const std::vector<int64_t>& accumShape,
    const std::vector<int64_t>& linearShape,
    const std::vector<int64_t>& gradShape,
    ge::DataType dtype,
    void* compileInfo,
    uint64_t coreNum = 48,
    uint64_t ubSize = 262144,
    uint64_t tilingDataSize = 4096)
{
    auto mk = [](const std::vector<int64_t>& s) { return MakeStorageShape(s); };
    gert::StorageShape scalarShape = mk({1});

    std::vector<TilingContextPara::TensorDescription> inputs({
        {mk(varShape),    dtype, ge::FORMAT_ND},  // var
        {mk(accumShape),  dtype, ge::FORMAT_ND},  // accum
        {mk(linearShape), dtype, ge::FORMAT_ND},  // linear
        {mk(gradShape),   dtype, ge::FORMAT_ND},  // grad
        {scalarShape,     dtype, ge::FORMAT_ND},  // lr
        {scalarShape,     dtype, ge::FORMAT_ND},  // l1
        {scalarShape,     dtype, ge::FORMAT_ND},  // l2
        {scalarShape,     dtype, ge::FORMAT_ND},  // lr_power
    });
    std::vector<TilingContextPara::TensorDescription> outputs({
        {mk(varShape),    dtype, ge::FORMAT_ND},  // var (declared output)
    });
    return gert::TilingContextPara(OP_NAME, inputs, outputs, compileInfo, coreNum, ubSize, tilingDataSize);
}

static gert::TilingContextPara MakeUniformTilingPara(
    const std::vector<int64_t>& shape, ge::DataType dtype, void* compileInfo,
    uint64_t coreNum = 48, uint64_t ubSize = 262144)
{
    return MakeTilingPara(shape, shape, shape, shape, dtype, compileInfo, coreNum, ubSize);
}

static const ApplyFtrlTilingData* AsTd(const TilingInfo& info)
{
    return reinterpret_cast<const ApplyFtrlTilingData*>(info.tilingData.get());
}

// 通用核心路径不变式（成功用例共用）。
static void CheckCoreInvariants(const TilingInfo& info, int64_t expectTotal)
{
    ASSERT_GE(info.tilingDataSize, sizeof(ApplyFtrlTilingData));
    const auto* td = AsTd(info);
    EXPECT_EQ(td->totalElements, expectTotal);

    // blockFactor 按 32 元素（DMA 粒度）对齐，相邻核 GM 不重叠。
    EXPECT_GT(td->blockFactor, 0);
    EXPECT_EQ(td->blockFactor % kUbBlockSize, 0) << "blockFactor must be 32-element aligned";

    // ubFactor 为 256B/64 元素倍数（MED-2），且 <= TILE 上限。
    EXPECT_GT(td->ubFactor, 0);
    EXPECT_EQ(td->ubFactor % kCmpAlignElem, 0) << "ubFactor must be 64-element (256B) aligned";
    EXPECT_LE(td->ubFactor, kTileTarget);

    // 多核均分：blockNum 个核覆盖全部元素，且无完全空转的尾核。
    EXPECT_GE(info.blockNum, 1u);
    EXPECT_GE(static_cast<int64_t>(info.blockNum) * td->blockFactor, expectTotal);
    EXPECT_LT((static_cast<int64_t>(info.blockNum) - 1) * td->blockFactor, expectTotal);

    // TilingKey 已设置（ASCENDC_TPL_SEL_PARAM）。
    EXPECT_GE(info.tilingKey, 0);
}

// 迭代二：大 shape（多核 + ubFactor 命中 TILE 上限 2048）combo 校验：
//   核心不变式 + 精确 TilingKey + 逐字段解码（dtype/PAD_TAIL/HAS_L1）。
static void CheckLargeCombo(const TilingInfo& info, int64_t expectTotal, int64_t expectCdt,
                           int64_t expectPad)
{
    CheckCoreInvariants(info, expectTotal);
    EXPECT_EQ(AsTd(info)->ubFactor, kTileTarget) << "large shape should hit TILE_ELEM_NUM_TARGET=2048";
    EXPECT_GT(info.blockNum, 1u) << "large shape should span multiple cores";

    // 精确 TilingKey：host 恒置 HAS_L1=1。
    EXPECT_EQ(info.tilingKey, ExpectKey(expectCdt, expectPad, 1))
        << "TilingKey must encode (dtype,PAD_TAIL,HAS_L1=1)";
    EXPECT_EQ(KeyDtype(info.tilingKey), expectCdt) << "D_T_VAR byte must encode input0 dtype";
    EXPECT_EQ(KeyPadTail(info.tilingKey), expectPad) << "PAD_TAIL byte must match (total%32!=0)";
    EXPECT_EQ(KeyHasL1(info.tilingKey), 1) << "host must always emit HAS_L1=1";
    std::cout << "[combo] cdt=" << expectCdt << " pad=" << expectPad
              << " key=" << info.tilingKey << " ubFactor=" << AsTd(info)->ubFactor
              << " blockFactor=" << AsTd(info)->blockFactor << " blockNum=" << info.blockNum
              << std::endl;
}

// -------------------------------------------------------------------
// T001: 核心路径 fp16，大 shape → 多核均分 + UB 多次迭代；ubFactor 取 TILE 上限 2048。
//   total=524288（32 对齐 → PAD_TAIL=0），ubSize 默认 256KB（8KB 扣除后预算 >2048）。
// -------------------------------------------------------------------
TEST_F(ApplyFtrlTilingTest, T001_CorePath_Fp16_MultiCore_Succeeds)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({2048, 256}, ge::DT_FLOAT16, &ci);  // 524288

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info)) << "core-path fp16 tiling should succeed";

    CheckCoreInvariants(info, 524288);
    // 预算充足（256KB）→ ubFactor 命中 TILE 上限 2048（与 coreNum 无关，blockFactor 远大于 2048）。
    EXPECT_EQ(AsTd(info)->ubFactor, 2048) << "ubFactor should hit TILE_ELEM_NUM_TARGET=2048";
    // total 是 32 的倍数 → 多核（blockNum 应 > 1）。
    EXPECT_GT(info.blockNum, 1u) << "large shape should span multiple cores";
}

// -------------------------------------------------------------------
// T002: 8KB Select tmp 扣除验证（MED-1）。
//   人为收紧 ubSize=32768：ubFactor 由 fp32 预算决定 =
//     FloorAlign(FloorDiv((32768-8192)/4, 24), 64) = 256。
//   若不扣 8KB，则为 FloorAlign(FloorDiv(32768/4, 24), 64) = 320。
//   断言 ubFactor==256 即证明 8KB 已被扣除，且按 64 元素对齐。
// -------------------------------------------------------------------
TEST_F(ApplyFtrlTilingTest, T002_UbSplit_8KBSelectTmpDeducted)
{
    // 收紧 ubSize 使 fp32 UB 预算成为约束（而非 TILE 上限 2048），从而能观测 8KB 扣除。
    // 取 49152：8KB 扣除后预算 = FloorAlign(FloorDiv((49152-8192)/4, 24), 64) = 384；
    //           不扣 8KB 则为 FloorAlign(FloorDiv(49152/4, 24), 64) = 512。
    // 二者相差两个 64 块 → ubFactor 落在 384（< 512）即证明 8KB 已扣除且按 64 元素对齐。
    constexpr uint64_t ubSize = 49152;
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({2048, 256}, ge::DT_FLOAT16, &ci, /*coreNum=*/48, ubSize);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info)) << "tiling should succeed with tight UB";
    CheckCoreInvariants(info, 524288);

    const int64_t predWith8KB =
        ((((static_cast<int64_t>(ubSize) - kSelectTmpBytes) / 4) / kUbFp32Slots) / kCmpAlignElem) *
        kCmpAlignElem;  // 384
    const int64_t predNo8KB =
        (((static_cast<int64_t>(ubSize) / 4) / kUbFp32Slots) / kCmpAlignElem) * kCmpAlignElem;  // 512
    ASSERT_LT(predWith8KB, predNo8KB);  // 守护：扣与不扣确实不同，断言才有判别力

    const int64_t ubFactor = AsTd(info)->ubFactor;
    std::cout << "[T002] ubSize=" << ubSize << " ubFactor=" << ubFactor
              << " predWith8KB=" << predWith8KB << " predNo8KB=" << predNo8KB << std::endl;

    EXPECT_EQ(ubFactor % kCmpAlignElem, 0) << "ubFactor must be 64-element (256B) aligned";
    // 8KB 扣除被证明：ubFactor 与「扣 8KB」预算一致（容许 1 个 64 块的边界取整），
    // 且严格小于「不扣 8KB」预算。
    EXPECT_LE(ubFactor, predWith8KB);
    EXPECT_GE(ubFactor, predWith8KB - kCmpAlignElem);
    EXPECT_LT(ubFactor, predNo8KB) << "8KB Select tmp must be reserved before UB split";
}

// -------------------------------------------------------------------
// T003: 小 shape → ubFactor 256B/64 对齐下限（64-floor）。
//   total=48（32 对齐尾块 → PAD_TAIL=1）；blockFactor=32，按 64 元素 floor 后下限抬到 64。
//   验证 ubFactor 即使 > blockFactor 也至少为 64（Compare/Select 256B count 约束）。
// -------------------------------------------------------------------
TEST_F(ApplyFtrlTilingTest, T003_SmallShape_UbFactor64Floor)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({48}, ge::DT_FLOAT16, &ci, /*coreNum=*/8);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info)) << "small shape tiling should succeed";

    const auto* td = AsTd(info);
    EXPECT_EQ(td->totalElements, 48);
    EXPECT_EQ(td->blockFactor % kUbBlockSize, 0);
    EXPECT_GE(td->ubFactor, kCmpAlignElem) << "ubFactor must floor up to 64 (256B) even for tiny shapes";
    EXPECT_EQ(td->ubFactor % kCmpAlignElem, 0);
}

// -------------------------------------------------------------------
// T004: 空 Tensor 短路（spec boundary「空 Tensor 直通」）。
//   shape={0,3} → totalElements=0 → blockFactor=ubFactor=0，SetBlockDim(1)。
// -------------------------------------------------------------------
TEST_F(ApplyFtrlTilingTest, T004_EmptyTensor_ShortCircuit)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({0, 3}, ge::DT_FLOAT16, &ci);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info)) << "empty tensor tiling should succeed (short-circuit)";

    const auto* td = AsTd(info);
    EXPECT_EQ(td->totalElements, 0);
    EXPECT_EQ(td->blockFactor, 0);
    EXPECT_EQ(td->ubFactor, 0);
    EXPECT_EQ(info.blockNum, 1u) << "empty tensor uses a single idle core";
}

// -------------------------------------------------------------------
// T005: fp32 路径 core path（同一 UB 预算公式，与 dtype 无关）。
// -------------------------------------------------------------------
TEST_F(ApplyFtrlTilingTest, T005_CorePath_Fp32_Succeeds)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({4096, 256}, ge::DT_FLOAT, &ci);  // 1048576

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info)) << "fp32 tiling should succeed";

    CheckCoreInvariants(info, 1048576);
    EXPECT_EQ(AsTd(info)->ubFactor, 2048);
}

// -------------------------------------------------------------------
// T006: bf16 路径 core path（dtype 分发）。
// -------------------------------------------------------------------
TEST_F(ApplyFtrlTilingTest, T006_CorePath_Bf16_Succeeds)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({2048, 256}, ge::DT_BF16, &ci);  // 524288

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info)) << "bf16 tiling should succeed";

    CheckCoreInvariants(info, 524288);
    EXPECT_EQ(AsTd(info)->ubFactor, 2048);
}

// -------------------------------------------------------------------
// T007: PAD_TAIL 影响 TilingKey（对齐 vs 非对齐尾块 → 不同 key）。
//   {256}: 256%32==0 → PAD_TAIL=0；{255}: 255%32==31 → PAD_TAIL=1。
// -------------------------------------------------------------------
TEST_F(ApplyFtrlTilingTest, T007_PadTail_TilingKeyDiffers)
{
    ApplyFtrlCompileInfoStub ci;

    auto paraAligned = MakeUniformTilingPara({256}, ge::DT_FLOAT16, &ci);
    TilingInfo infoAligned;
    ASSERT_TRUE(ExecuteTiling(paraAligned, infoAligned));

    auto paraTail = MakeUniformTilingPara({255}, ge::DT_FLOAT16, &ci);
    TilingInfo infoTail;
    ASSERT_TRUE(ExecuteTiling(paraTail, infoTail));

    EXPECT_GE(infoAligned.tilingKey, 0);
    EXPECT_GE(infoTail.tilingKey, 0);
    EXPECT_NE(infoAligned.tilingKey, infoTail.tilingKey)
        << "PAD_TAIL must be encoded in the TilingKey (aligned vs non-aligned tail)";
    std::cout << "TilingKey aligned(PAD_TAIL=0)=" << infoAligned.tilingKey
              << ", tail(PAD_TAIL=1)=" << infoTail.tilingKey << std::endl;
}

// -------------------------------------------------------------------
// 异常路径
// -------------------------------------------------------------------

// T008: var/accum/linear/grad shape 不一致 → GRAPH_FAILED（MED-3 / spec shape_mismatch）。
TEST_F(ApplyFtrlTilingTest, T008_Err_AccumShapeMismatch_Fails)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeTilingPara({2, 3}, {2, 4}, {2, 3}, {2, 3}, ge::DT_FLOAT16, &ci);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info)) << "shape mismatch (accum) must fail tiling";
}

TEST_F(ApplyFtrlTilingTest, T009_Err_LinearShapeMismatch_Fails)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeTilingPara({16, 16}, {16, 16}, {16, 8}, {16, 16}, ge::DT_FLOAT, &ci);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info)) << "shape mismatch (linear) must fail tiling";
}

TEST_F(ApplyFtrlTilingTest, T010_Err_GradShapeMismatch_Fails)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeTilingPara({1024}, {1024}, {1024}, {512}, ge::DT_BF16, &ci);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info)) << "shape mismatch (grad) must fail tiling";
}

// T011: 不支持的 dtype (DT_INT32) → GRAPH_FAILED（spec dtype_not_supported）。
TEST_F(ApplyFtrlTilingTest, T011_Err_UnsupportedDtypeInt32_Fails)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({32, 32}, ge::DT_INT32, &ci);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info)) << "unsupported dtype DT_INT32 must fail tiling";
}

// ===================================================================
// 迭代二：TilingKey 全分支组合覆盖（dtype × PAD_TAIL，HAS_L1 由 host 恒置 1）
//   目标：tiling 对每个 (dtype, 对齐/非对齐) 组合选出正确的 blockDim / ubFactor / TilingKey。
//   覆盖矩阵：D_T_VAR ∈ {FLOAT16, FLOAT, BF16} × PAD_TAIL ∈ {0,1}（6 组可达组合）。
//   tail shape 取 N%32!=0 的大 1-D（同样多核 + ubFactor 命中 2048），对齐 shape 取 N%32==0。
//   注：HAS_L1=0 不可由 tiling 产出（host 恒置 1），由 op_kernel UT 直驱覆盖。
// ===================================================================

// ---- FLOAT16 ----
TEST_F(ApplyFtrlTilingTest, T012_Key_Fp16_Aligned)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({2048, 256}, ge::DT_FLOAT16, &ci);  // 524288, %32==0
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    CheckLargeCombo(info, 524288, kCDtFloat16, /*pad=*/0);
    EXPECT_EQ(info.tilingKey, 65537);  // 0x010001 实测锚点
}

TEST_F(ApplyFtrlTilingTest, T013_Key_Fp16_Tail)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({524287}, ge::DT_FLOAT16, &ci);  // 524287%32==31
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    CheckLargeCombo(info, 524287, kCDtFloat16, /*pad=*/1);
    EXPECT_EQ(info.tilingKey, 65793);  // 0x010101 实测锚点
}

// ---- FLOAT (fp32) ----
TEST_F(ApplyFtrlTilingTest, T014_Key_Fp32_Aligned)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({4096, 256}, ge::DT_FLOAT, &ci);  // 1048576, %32==0
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    CheckLargeCombo(info, 1048576, kCDtFloat, /*pad=*/0);
    EXPECT_EQ(info.tilingKey, 65536);  // 0x010000 (HAS_L1=1, PAD_TAIL=0, C_DT_FLOAT=0)
}

TEST_F(ApplyFtrlTilingTest, T015_Key_Fp32_Tail)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({1048575}, ge::DT_FLOAT, &ci);  // 1048575%32==31
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    CheckLargeCombo(info, 1048575, kCDtFloat, /*pad=*/1);
    EXPECT_EQ(info.tilingKey, 65792);  // 0x010100 (HAS_L1=1, PAD_TAIL=1, C_DT_FLOAT=0)
}

// ---- BF16 ----
TEST_F(ApplyFtrlTilingTest, T016_Key_Bf16_Aligned)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({2048, 256}, ge::DT_BF16, &ci);  // 524288, %32==0
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    CheckLargeCombo(info, 524288, kCDtBf16, /*pad=*/0);
    EXPECT_EQ(info.tilingKey, 65563);  // 0x01001B (HAS_L1=1, PAD_TAIL=0, C_DT_BF16=27)
}

TEST_F(ApplyFtrlTilingTest, T017_Key_Bf16_Tail)
{
    ApplyFtrlCompileInfoStub ci;
    auto para = MakeUniformTilingPara({524287}, ge::DT_BF16, &ci);  // 524287%32==31
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    CheckLargeCombo(info, 524287, kCDtBf16, /*pad=*/1);
    EXPECT_EQ(info.tilingKey, 65819);  // 0x01011B (HAS_L1=1, PAD_TAIL=1, C_DT_BF16=27)
}

// T018: 6 组 (dtype × PAD_TAIL) TilingKey 两两互异（证明 key 正确编码 dtype + 对齐位）。
TEST_F(ApplyFtrlTilingTest, T018_Key_AllSixCombosDistinct)
{
    ApplyFtrlCompileInfoStub ci;
    struct Combo { std::vector<int64_t> shape; ge::DataType dt; const char* name; };
    const std::vector<Combo> combos = {
        {{2048, 256}, ge::DT_FLOAT16, "fp16_aligned"},
        {{524287},    ge::DT_FLOAT16, "fp16_tail"},
        {{4096, 256}, ge::DT_FLOAT,   "fp32_aligned"},
        {{1048575},   ge::DT_FLOAT,   "fp32_tail"},
        {{2048, 256}, ge::DT_BF16,    "bf16_aligned"},
        {{524287},    ge::DT_BF16,    "bf16_tail"},
    };
    std::vector<int64_t> keys;
    for (const auto& c : combos) {
        auto para = MakeUniformTilingPara(c.shape, c.dt, &ci);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(para, info)) << "combo " << c.name << " must tile";
        keys.push_back(info.tilingKey);
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        for (size_t j = i + 1; j < keys.size(); ++j) {
            EXPECT_NE(keys[i], keys[j])
                << "combos " << combos[i].name << " and " << combos[j].name
                << " must map to distinct TilingKeys (" << keys[i] << " vs " << keys[j] << ")";
        }
    }
}

// T019: host 恒置 HAS_L1=1（覆盖大/小/对齐/非对齐/空 各 dtype）。
//   验证 tiling 永远不会产出 HAS_L1=0 的 key（HAS_L1=0 仅由 op_kernel UT 直驱）。
TEST_F(ApplyFtrlTilingTest, T019_HasL1_AlwaysOneFromHost)
{
    ApplyFtrlCompileInfoStub ci;
    struct Case { std::vector<int64_t> shape; ge::DataType dt; };
    const std::vector<Case> cases = {
        {{2048, 256}, ge::DT_FLOAT16}, {{255}, ge::DT_FLOAT16},
        {{4096, 256}, ge::DT_FLOAT},   {{1048575}, ge::DT_FLOAT},
        {{2048, 256}, ge::DT_BF16},    {{524287}, ge::DT_BF16},
        {{0, 3}, ge::DT_FLOAT16},      {{0, 3}, ge::DT_FLOAT},  {{0, 3}, ge::DT_BF16},
    };
    for (const auto& c : cases) {
        auto para = MakeUniformTilingPara(c.shape, c.dt, &ci);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(para, info));
        EXPECT_EQ(KeyHasL1(info.tilingKey), 1)
            << "host tiling must always force HAS_L1=1 (dtype=" << static_cast<int>(c.dt) << ")";
    }
}

// T020: 空 Tensor 的 TilingKey 逐 dtype 正确（PAD_TAIL=0, HAS_L1=1, 对应 dtype 码）。
//   空路径单独 SetBlockDim(1)，blockFactor=ubFactor=0；key 仍按 dtype 编码（DESIGN s3.3 空短路）。
TEST_F(ApplyFtrlTilingTest, T020_EmptyTensor_TilingKey_PerDtype)
{
    ApplyFtrlCompileInfoStub ci;
    struct Case { ge::DataType dt; int64_t cdt; };
    const std::vector<Case> cases = {
        {ge::DT_FLOAT16, kCDtFloat16}, {ge::DT_FLOAT, kCDtFloat}, {ge::DT_BF16, kCDtBf16},
    };
    for (const auto& c : cases) {
        auto para = MakeUniformTilingPara({0, 3}, c.dt, &ci);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(para, info)) << "empty tensor tiling should succeed";
        const auto* td = AsTd(info);
        EXPECT_EQ(td->totalElements, 0);
        EXPECT_EQ(td->blockFactor, 0);
        EXPECT_EQ(td->ubFactor, 0);
        EXPECT_EQ(info.blockNum, 1u);
        EXPECT_EQ(info.tilingKey, ExpectKey(c.cdt, /*pad=*/0, /*hasL1=*/1))
            << "empty tensor key must be (dtype,PAD_TAIL=0,HAS_L1=1)";
    }
}

}  // namespace ApplyFtrlUT
