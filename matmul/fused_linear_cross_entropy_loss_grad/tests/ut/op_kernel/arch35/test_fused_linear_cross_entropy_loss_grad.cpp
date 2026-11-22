/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_fused_linear_cross_entropy_loss_grad.cpp
 * \brief fused_linear_cross_entropy_loss_grad A5（arch35）kernel CPU 仿真 UT（迭代一核心路径）。
 *
 * 覆盖 PLAN.md iterations[1].wave2.a2 的 kernel 侧核心路径（CPU mock，无 NPU 依赖；
 * NPU 侧 MIX AIV 分区执行问题见 issues/issue_20261121，不影响本 mock 路径）：
 *   1. U 物化数据流（段2 Vector）：P 直通 softmaxOptional → one-hot LSB-first
 *      位图散射减（含越界掩码、np.clip；乘序修订 iter-fix-onemul-order：先减）→ 行广播乘
 *      grad（后乘，减项随行乘 grad）→ FP32→FP16 CAST_RINT 物化，逐元素 golden 比对；
 *   2. 行/列尾块与位图 padding（BT=13 行尾 + V=272 列尾 + bit=1 越界行不更新）；
 *   3. BT=0 空 tensor 短路：主线 kernel 入口 AIV 分支 weightGradOut [V,H] 全 0 直写；
 *   4. H=0 空 hidden 短路：kernel 提前 return，两输出均不触碰；
 *   5. 全链数据流（TilingKey=0 主线模板）：ASCENDC_TPL 编译期 if constexpr 分发 → REGIST KFC
 *      client-server 双反向 GEMM（dgrad = U·weight K=V、wgrad = U^T·input K=BT，isTransposeA
 *      直表转置），U workspace 内容 + 两输出 FP32 累加 golden 比对。
 *
 * 接入方式（仿 quant_batch_matmul_v3 / confusion_softmax_grad 950 UT 先例）：
 *   - 本测试 TU 直接 #include 主线 kernel 源（arch35/fused_linear_cross_entropy_loss_grad.cpp），
 *     经显式模板实参调用主线实例 fused_linear_cross_entropy_loss_grad<0,0,0>（KEY=0）；
 *   - GET_TILING_DATA 由 arch35/flceg_tiling_def.h 强制包含提供（-include，见该头说明）；
 *   - 编译宏 DTYPE_INPUT=half / DTYPE_MASKED_TARGET=int64_t 对应迭代一主线签名
 *     （asc_opc 按 binary.json 下发，UT 侧由 CMake 显式指定）；
 *   - CPU 仿真运行环境：tikicpulib::ascend950pr_9599（__NPU_ARCH__=3510 + ASCENDC_CPU_DEBUG）。
 */

#include "tikicpulib.h"
#include "gtest/gtest.h"
#include "flceg_tiling_def.h"       // GET_TILING_DATA + FusedLinearCrossEntropyLossGradTilingData（本 UT 目录）
#include "flceg_stage_vector.h"
// 主线 kernel 入口（模板 fused_linear_cross_entropy_loss_grad<T_IDX, T_IN, MODE>；
// 匿名命名空间内含 BT=0 清零路径 FlcegZeroWeightGradOut）
#include "fused_linear_cross_entropy_loss_grad.cpp"

#include <cstring>
#include <cstdio>
#include <cmath>
#include <vector>

namespace {

constexpr uint64_t MAINLINE_KEY = 0;  // highPerf × fp16 × int64（KEY = mode*4 + inDtype*2 + idxDtype）

uint16_t Fp32ToFp16Bits(float v)
{
    // host 侧参考转换：CANN half 构造为 IEEE 就近舍入（RNE），与 kernel CAST_RINT 一致
    half h(v);
    uint16_t bits;
    (void)memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float Fp16BitsToFp32(uint16_t bits)
{
    half h;
    uint16_t b = bits;
    (void)memcpy(&h, &b, sizeof(h));
    return static_cast<float>(h);
}

// 按 arch35 host tiling 的公式填充主线 FusedLinearCrossEntropyLossGradTilingData（highPerf；与
// FusedLinearCrossEntropyLossGradTilingArch35 的 vector 编排参数逐字段一致）
void FillVectorTiling(FusedLinearCrossEntropyLossGradTilingData &t, uint32_t bt, uint32_t v, uint32_t h)
{
    t = FusedLinearCrossEntropyLossGradTilingData{};
    t.bt = bt;
    t.v = v;
    t.h = h;
    t.maskIsBitmap = 1;  // TOPK-6：既有用例均为 uint8 位图语义
    t.blockDim = 1;
    t.vecBtTile = 16;
    uint32_t cb = v < 1024 ? ((v + 15) / 16 * 16) : 1024;  // 镜像 host VEC_V_TILE_MAX=1024（迭代三定稿）
    if (cb == 0) {
        cb = 16;
    }
    t.vecVTile = cb;
    t.vecRowCnt = (bt + 15) / 16;
    t.vecRowTail = bt - (t.vecRowCnt - 1) * 16;
    t.vecColCnt = (v + cb - 1) / cb;
    t.vecColTail = v - (t.vecColCnt - 1) * cb;
    t.vecTileCnt = t.vecRowCnt * t.vecColCnt;
    t.wsUSize = (bt == 0) ? 0 : (((int64_t)bt * v * 2 + 31) / 32 * 32);
}

// 单核 GEMM tiling（CPU 仿真全链用例；多核网格由 host 侧 MatmulApiTiling UT 覆盖，
// 此处仅需给 Matmul::Init 一个自洽的单核 tile 配置）
void FillSingleCoreCubeTiling(FlcegTCubeTiling &ct, int32_t m, int32_t n, int32_t k)
{
    ct.usedCoreNum = 1;
    ct.M = m;
    ct.N = n;
    ct.Ka = k;
    ct.Kb = k;
    ct.singleCoreM = m;
    ct.singleCoreN = n;
    ct.singleCoreK = k;
    ct.baseM = 16;
    ct.baseN = 16;
    ct.baseK = 64;
    ct.depthA1 = 1;
    ct.depthB1 = 1;
    ct.stepM = 1;
    ct.stepN = 1;
    ct.stepKa = 1;
    ct.stepKb = 1;
    ct.dbL0A = 1;
    ct.dbL0B = 1;
    ct.dbL0C = 1;
}

// UT 本地驱动 kernel：CPU 仿真要求经 ICPU_RUN_KF 的 kernel 启动上下文（StubInit/共享内存/
// 分块 fork），Vector 段单独驱动（不经过主线 kernel 入口的 KFC 注册段）。
__global__ __aicore__ void FlcegVecStageOnlyKernel(GM_ADDR soft, GM_ADDR grad, GM_ADDR mask, GM_ADDR idx,
    GM_ADDR uWs, GM_ADDR tilingGm)
{
    GET_TILING_DATA(t, tilingGm);
    TPipe pipe;
    if ASCEND_IS_AIV {
        NsFusedLinearCrossEntropyLossGrad::FlcegVectorStage<DTYPE_INPUT, DTYPE_MASKED_TARGET> stage;
        // lmax/lsum 仅 memSave 消费（高性能模式直通 softmax，nullptr 绑定不被解引用）
        stage.Init(&t, &pipe, soft, grad, mask, idx, nullptr, nullptr, uWs);
        stage.ProcessHighPerf();
    }
}

}  // namespace

class FlcegArch35KernelCpuSim : public testing::Test {
  protected:
    static void SetUpTestCase()
    {
        std::cout << "FlcegArch35KernelCpuSim SetUp (ascend950pr_9599 cpu sim)" << std::endl;
    }

    static void TearDownTestCase()
    {
        // 3510 CPU 仿真 ConstDefiner 析构路径约束（kernel_utils_mode_cpu.h Free()）：
        // Free() 按「退出时」的 g_kernelMode 选择释放路径——MIX_MODE 下对 UB/L1/SSbuf 走
        // GmFree（共享内存语义），而本套件首次 Allocate 发生在 AIV_MODE（new[] 语义）。
        // 套件收尾复位 AIV_MODE，保证退出释放路径与分配路径一致，父进程干净退出
        // （否则父进程静态析构对 new[] 指针误调 GmFree → abort → UT 退出码非零）。
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        std::cout << "FlcegArch35KernelCpuSim TearDown" << std::endl;
    }
};

// U 物化 golden 比对（逐元素 fp16 位级一致）：
//   U[i][j] = fp16((P[i][j] - (j==clip(idx[i]) && bit_i==0 ? 1 : 0)) * grad[i])
//   （乘序修订 iter-fix-onemul-order：先 one-hot 减、后行乘 grad——减项随行乘 grad）
// maskIsBitmap：1=uint8 LSB-first 位图（mask 为位图字节段）；0=bool per-element（mask 每元素 1 字节）
static void RunVectorStageCase(uint32_t bt, uint32_t v,
    const std::vector<float> &softmax,            // [bt][v]
    const std::vector<float> &grad,               // [bt]
    const std::vector<uint8_t> &mask,             // 位图字节段 / bool per-element 字节
    const std::vector<int64_t> &idx,              // [bt]
    uint32_t maskIsBitmap = 1U)                   // TOPK-6：掩码语义开关（镜像 tiling 数据字段）
{
    const uint32_t h = 4;
    FusedLinearCrossEntropyLossGradTilingData tiling;
    FillVectorTiling(tiling, bt, v, h);
    tiling.maskIsBitmap = maskIsBitmap;

    const size_t softBytes = (size_t)bt * v * sizeof(float);
    const size_t gradBytes = bt * sizeof(float);
    const size_t maskBytes = mask.size();
    const size_t idxBytes = bt * sizeof(int64_t);
    const size_t wsBytes = (size_t)(tiling.wsUSize > 0 ? tiling.wsUSize : 32);

    uint8_t *softGm = (uint8_t *)AscendC::GmAlloc(softBytes);
    uint8_t *gradGm = (uint8_t *)AscendC::GmAlloc(gradBytes);
    uint8_t *maskGm = (uint8_t *)AscendC::GmAlloc(std::max<size_t>(maskBytes, 1));
    uint8_t *idxGm = (uint8_t *)AscendC::GmAlloc(idxBytes);
    uint8_t *uWs = (uint8_t *)AscendC::GmAlloc(wsBytes);
    uint8_t *tilingGm = (uint8_t *)AscendC::GmAlloc(sizeof(FusedLinearCrossEntropyLossGradTilingData));
    ASSERT_NE(softGm, nullptr);
    ASSERT_NE(gradGm, nullptr);
    ASSERT_NE(maskGm, nullptr);
    ASSERT_NE(idxGm, nullptr);
    ASSERT_NE(uWs, nullptr);
    ASSERT_NE(tilingGm, nullptr);
    memcpy(softGm, softmax.data(), softBytes);
    memcpy(gradGm, grad.data(), gradBytes);
    memcpy(maskGm, mask.data(), maskBytes);
    memcpy(idxGm, idx.data(), idxBytes);
    memcpy(tilingGm, &tiling, sizeof(FusedLinearCrossEntropyLossGradTilingData));
    memset(uWs, 0xAB, wsBytes);  // poison：未写区域保持 0xABAB

    {
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(FlcegVecStageOnlyKernel, 1, (GM_ADDR)softGm, (GM_ADDR)gradGm, (GM_ADDR)maskGm,
            (GM_ADDR)idxGm, (GM_ADDR)uWs, (GM_ADDR)tilingGm);
    }

    const uint16_t *uBits = reinterpret_cast<const uint16_t *>(uWs);
    for (uint32_t i = 0; i < bt; i++) {
        const int64_t ci = idx[i] < 0 ? 0 : (idx[i] >= (int64_t)v ? (int64_t)v - 1 : idx[i]);  // np.clip
        // TOPK-6：位图语义按 LSB-first 解包取 bit i；per-element 语义按元素字节非零判真
        const bool outOfRange = (maskIsBitmap != 0) ? (((mask[i >> 3] >> (i & 7)) & 1) != 0)
                                                    : (mask[i] != 0);
        const float upd = 1.0f - (outOfRange ? 1.0f : 0.0f);  // bit=1（越界）→ 不更新
        for (uint32_t j = 0; j < v; j++) {
            float u = softmax[(size_t)i * v + j];
            if (j == (uint32_t)ci) {
                u -= upd;  // 先减（范围内减 1；bit=1 越界 upd=0 不减）
            }
            u *= grad[i];  // 后行乘 grad（乘序修订 iter-fix-onemul-order）
            const uint16_t expect = Fp32ToFp16Bits(u);
            const uint16_t got = uBits[(size_t)i * v + j];
            ASSERT_EQ(got, expect) << "U[" << i << "][" << j << "] expect " << Fp16BitsToFp32(expect)
                                    << " got " << Fp16BitsToFp32(got);
        }
    }

    AscendC::GmFree(softGm);
    AscendC::GmFree(gradGm);
    AscendC::GmFree(maskGm);
    AscendC::GmFree(idxGm);
    AscendC::GmFree(uWs);
    AscendC::GmFree(tilingGm);
}

// ── 1. U 物化数据流：P 直通行广播乘 + one-hot 散射减 + CAST_RINT 物化 ──
TEST_F(FlcegArch35KernelCpuSim, vector_stage_u_materialization_golden)
{
    const uint32_t bt = 8;
    const uint32_t v = 128;  // spec V 下界
    std::vector<float> softmax((size_t)bt * v);
    for (uint32_t i = 0; i < bt; i++) {
        for (uint32_t j = 0; j < v; j++) {
            softmax[(size_t)i * v + j] = 0.001f * (float)((i * 7 + j * 3) % 97) / 97.0f;
        }
    }
    std::vector<float> grad = {0.5f, -1.25f, 2.0f, 0.0f, 1.0f, -0.5f, 3.75f, 0.25f};
    std::vector<uint8_t> mask = {0x00};  // 全部在分片范围内：每行 one-hot 位置减 1
    std::vector<int64_t> idx = {3, 0, 127, 64, 1, 2, 126, 5};
    RunVectorStageCase(bt, v, softmax, grad, mask, idx);
}

// ── 2. 行/列尾块 + 位图 padding + 越界掩码：BT=13（行尾 13%16、位图 2 字节）+ V=1040（列尾 16）──
TEST_F(FlcegArch35KernelCpuSim, vector_stage_u_row_tail_col_tail_mask_golden)
{
    const uint32_t bt = 13;
    const uint32_t v = 1040;  // cb=1024（迭代三定稿）+ 尾列块 16：colCnt=2、colTail=16
    std::vector<float> softmax((size_t)bt * v);
    for (size_t k = 0; k < softmax.size(); k++) {
        softmax[k] = 0.0005f * (float)((k * 31) % 211) / 211.0f;
    }
    std::vector<float> grad = {1.5f, -0.5f, 2.25f, 0.0f, -3.0f, 1.0f, 0.125f, -2.5f,
                               4.0f, 0.75f, -1.0f, 2.5f, 3.25f};
    // LSB-first 位图：row3 与 row11 bit=1（越界 → 不做 one-hot 减）；bit13..15 padding 置 1
    // （上游契约：padding bit 不参与计算，kernel 仅读前 BT 个 bit）
    std::vector<uint8_t> mask = {0x00, 0x00};
    mask[0] = (uint8_t)(1u << 3);
    mask[1] = (uint8_t)((1u << 3) | 0xF8u);
    std::vector<int64_t> idx = {1039, 1024, 200, 5, 64, 100, 150, 250, 0, 1039, 9, 66, 33};
    RunVectorStageCase(bt, v, softmax, grad, mask, idx);
}

// ── 2b. TOPK-6：bool targetMask per-element 语义——maskIsBitmap=0 时逐元素读取（1 字节/元素，
//        非 0 即越界不减 1），与位图语义同数据不同解包的对照锚点（950 注册面含 bool bin）──
TEST_F(FlcegArch35KernelCpuSim, vector_stage_bool_mask_per_element_golden)
{
    const uint32_t bt = 13;   // 行尾 13%16：per-element 字节段跨 UB 行块（13 字节 > 1 行块内 8 字节）
    const uint32_t v = 128;
    std::vector<float> softmax((size_t)bt * v);
    for (size_t k = 0; k < softmax.size(); k++) {
        softmax[k] = 0.0007f * (float)((k * 41) % 193) / 193.0f;
    }
    std::vector<float> grad = {1.5f, -0.5f, 2.25f, 0.0f, -3.0f, 1.0f, 0.125f, -2.5f,
                               4.0f, 0.75f, -1.0f, 2.5f, 3.25f};
    // bool per-element：行 3/7/12 越界（非 0），其余范围内（0）——与位图用例 2 的 bit 分布不同
    //（行 12 为第二行块内偏移，验证 byteStart=r0 的逐元素寻址跨行块正确性）
    std::vector<uint8_t> mask(bt, 0);
    mask[3] = 1;
    mask[7] = 1;
    mask[12] = 1;
    std::vector<int64_t> idx = {1039, 100, 200, 5, 64, 0, 150, 250, 0, 127, 9, 66, 33};
    RunVectorStageCase(bt, v, softmax, grad, mask, idx, 0U /* maskIsBitmap=0：bool per-element */);
}

// ── 2c. V=129 非 16 对齐列尾（cols=129、pitch=144、cb=144）：逐行 Cast count=cols 的
//        pad 不读路径（RED-5 修复回归锚点——全宽 rows*pitch Cast 会读取 [cols,pitch) 未
//        初始化填充段；填充区清零方案则因 Duplicate 起始地址未 32B 对齐在 NPU 触发
//        向量地址违例 device error 507015，见 L0_002（V=129）复现）──
TEST_F(FlcegArch35KernelCpuSim, vector_stage_v129_col_tail_golden)
{
    const uint32_t bt = 8;
    const uint32_t v = 129;  // cb=alignUp(129,16)=144 → colCnt=1、colTail=129（非 16 对齐）
    std::vector<float> softmax((size_t)bt * v);
    for (size_t k = 0; k < softmax.size(); k++) {
        softmax[k] = 0.0009f * (float)((k * 43) % 173) / 173.0f;
    }
    std::vector<float> grad = {0.5f, -1.25f, 2.0f, 0.0f, 1.0f, -0.5f, 3.75f, 0.25f};
    std::vector<uint8_t> mask = {0x00};  // 全部范围内
    std::vector<int64_t> idx = {128, 0, 127, 64, 1, 2, 126, 128};  // 含尾列 128 的 one-hot 定位写
    RunVectorStageCase(bt, v, softmax, grad, mask, idx);
}

// ── 3. BT=0 空 tensor 短路：主线 kernel 入口（KEY=0 模板实例）AIV 分支清零 weightGradOut ──
TEST_F(FlcegArch35KernelCpuSim, kernel_entry_bt0_zero_path)
{
    const uint32_t v = 128;
    const uint32_t h = 4;
    FusedLinearCrossEntropyLossGradTilingData tiling;
    FillVectorTiling(tiling, 0, v, h);

    const size_t wgradBytes = (size_t)v * h * sizeof(half);
    uint8_t *grad = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *in = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *weight = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *mask = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *idx = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *lmax = nullptr;
    uint8_t *sumExp = nullptr;
    uint8_t *soft = nullptr;
    uint8_t *inputGradOut = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *weightGradOut = (uint8_t *)AscendC::GmAlloc(wgradBytes);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t *tilingGm = (uint8_t *)AscendC::GmAlloc(sizeof(FusedLinearCrossEntropyLossGradTilingData));
    ASSERT_NE(weightGradOut, nullptr);
    memset(weightGradOut, 0x5A, wgradBytes);  // poison：短路路径必须整面清零
    memcpy(tilingGm, &tiling, sizeof(FusedLinearCrossEntropyLossGradTilingData));

    auto kernFunc = &fused_linear_cross_entropy_loss_grad<MAINLINE_KEY, MAINLINE_KEY, MAINLINE_KEY>;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernFunc, 1, grad, in, weight, mask, idx, lmax, sumExp, soft,
                inputGradOut, weightGradOut, workspace, tilingGm);

    // spec boundary 首条：weightGradOut [V,H] 为对 0 行求和 → 全 0
    const uint16_t *wgBits = reinterpret_cast<const uint16_t *>(weightGradOut);
    for (size_t k = 0; k < v * h; k++) {
        ASSERT_EQ(wgBits[k], 0) << "weightGradOut element " << k << " not zeroed";
    }

    AscendC::GmFree(grad);
    AscendC::GmFree(in);
    AscendC::GmFree(weight);
    AscendC::GmFree(mask);
    AscendC::GmFree(idx);
    AscendC::GmFree(inputGradOut);
    AscendC::GmFree(weightGradOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingGm);
}

// ── 4. H=0 空 hidden 短路：kernel 提前 return，两输出均不触碰（哨兵字节不变）──
TEST_F(FlcegArch35KernelCpuSim, kernel_entry_h0_early_return)
{
    const uint32_t bt = 8;
    const uint32_t v = 128;
    const uint32_t h = 0;
    FusedLinearCrossEntropyLossGradTilingData tiling;
    FillVectorTiling(tiling, bt, v, h);

    uint8_t *grad = (uint8_t *)AscendC::GmAlloc(bt * sizeof(float));
    uint8_t *in = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *weight = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *mask = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *idx = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *lmax = nullptr;
    uint8_t *sumExp = nullptr;
    uint8_t *soft = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *inputGradOut = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *weightGradOut = (uint8_t *)AscendC::GmAlloc((size_t)v * sizeof(half));
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t *tilingGm = (uint8_t *)AscendC::GmAlloc(sizeof(FusedLinearCrossEntropyLossGradTilingData));
    ASSERT_NE(inputGradOut, nullptr);
    ASSERT_NE(weightGradOut, nullptr);
    memset(inputGradOut, 0xC3, 32);
    memset(weightGradOut, 0xC3, (size_t)v * sizeof(half));
    memcpy(tilingGm, &tiling, sizeof(FusedLinearCrossEntropyLossGradTilingData));

    auto kernFunc = &fused_linear_cross_entropy_loss_grad<MAINLINE_KEY, MAINLINE_KEY, MAINLINE_KEY>;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernFunc, 1, grad, in, weight, mask, idx, lmax, sumExp, soft,
                inputGradOut, weightGradOut, workspace, tilingGm);

    for (size_t b = 0; b < 32; b++) {
        ASSERT_EQ(inputGradOut[b], 0xC3) << "inputGradOut must be untouched when H=0";
    }
    for (size_t b = 0; b < (size_t)v * sizeof(half); b++) {
        ASSERT_EQ(weightGradOut[b], 0xC3) << "weightGradOut must be untouched when H=0";
    }

    AscendC::GmFree(grad);
    AscendC::GmFree(in);
    AscendC::GmFree(weight);
    AscendC::GmFree(mask);
    AscendC::GmFree(idx);
    AscendC::GmFree(soft);
    AscendC::GmFree(inputGradOut);
    AscendC::GmFree(weightGradOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingGm);
}

// ── 5. 全链数据流（主线模板 KEY=0）：Vector U 物化 → KFC 双反向 GEMM（dgrad + wgrad 转置）──
TEST_F(FlcegArch35KernelCpuSim, kernel_entry_full_highperf_dual_gemm_golden)
{
    const uint32_t bt = 8;
    const uint32_t v = 128;
    const uint32_t h = 4;
    FusedLinearCrossEntropyLossGradTilingData tiling;
    FillVectorTiling(tiling, bt, v, h);
    // 双 GEMM 单核网格（host tiling 的 M/N/K 映射：dgrad M=BT/N=H/K=V；wgrad M=V/N=H/K=BT）
    FillSingleCoreCubeTiling(tiling.dgradT, (int32_t)bt, (int32_t)h, (int32_t)v);
    FillSingleCoreCubeTiling(tiling.wgradT, (int32_t)v, (int32_t)h, (int32_t)bt);
    tiling.dgradMIdxCnt = 1;
    tiling.dgradNIdxCnt = 1;
    tiling.wgradMIdxCnt = 1;
    tiling.wgradNIdxCnt = 1;
    tiling.dgradBlockCnt = 1;
    tiling.wgradBlockCnt = 1;
    tiling.dgradTailM = (int32_t)bt;
    tiling.dgradTailN = (int32_t)h;
    tiling.wgradTailM = (int32_t)v;
    tiling.wgradTailN = (int32_t)h;

    // host 侧输入与 golden 参考（fp32 语义）
    std::vector<float> soft((size_t)bt * v);
    std::vector<float> gradF(bt);
    std::vector<uint16_t> inF((size_t)bt * h);
    std::vector<uint16_t> wF((size_t)v * h);
    std::vector<int64_t> idx(bt);
    std::vector<uint8_t> mask(2, 0);
    for (size_t k = 0; k < soft.size(); k++) {
        soft[k] = 0.01f * (float)((k * 37) % 89) / 89.0f;
    }
    for (uint32_t i = 0; i < bt; i++) {
        gradF[i] = 0.5f + 0.25f * (float)i;
    }
    for (size_t k = 0; k < inF.size(); k++) {
        inF[k] = Fp32ToFp16Bits(0.5f + 0.01f * (float)(k % 23));
    }
    for (size_t k = 0; k < wF.size(); k++) {
        wF[k] = Fp32ToFp16Bits(0.25f + 0.005f * (float)(k % 31));
    }
    for (uint32_t i = 0; i < bt; i++) {
        idx[i] = (int64_t)((i * 17) % v);
    }

    const size_t softBytes = soft.size() * 4;
    const size_t inBytes = inF.size() * 2;
    const size_t wBytes = wF.size() * 2;
    const size_t igradBytes = (size_t)bt * h * 2;
    const size_t wgradBytes = (size_t)v * h * 2;

    uint8_t *grad = (uint8_t *)AscendC::GmAlloc(bt * 4);
    uint8_t *in = (uint8_t *)AscendC::GmAlloc(inBytes);
    uint8_t *weight = (uint8_t *)AscendC::GmAlloc(wBytes);
    uint8_t *mk = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *idxGm = (uint8_t *)AscendC::GmAlloc(bt * 8);
    uint8_t *softGm = (uint8_t *)AscendC::GmAlloc(softBytes);
    uint8_t *inputGradOut = (uint8_t *)AscendC::GmAlloc(igradBytes);
    uint8_t *weightGradOut = (uint8_t *)AscendC::GmAlloc(wgradBytes);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(16 * 1024 * 1024 + (size_t)bt * v * 2 + 4096);
    uint8_t *tilingGm = (uint8_t *)AscendC::GmAlloc(sizeof(FusedLinearCrossEntropyLossGradTilingData));
    ASSERT_NE(inputGradOut, nullptr);
    ASSERT_NE(weightGradOut, nullptr);
    ASSERT_NE(workspace, nullptr);
    memcpy(grad, gradF.data(), bt * 4);
    memcpy(in, inF.data(), inBytes);
    memcpy(weight, wF.data(), wBytes);
    memcpy(mk, mask.data(), mask.size());
    memcpy(idxGm, idx.data(), bt * 8);
    memcpy(softGm, soft.data(), softBytes);
    memset(inputGradOut, 0x11, igradBytes);
    memset(weightGradOut, 0x22, wgradBytes);
    memcpy(tilingGm, &tiling, sizeof(FusedLinearCrossEntropyLossGradTilingData));

    auto kernFunc = &fused_linear_cross_entropy_loss_grad<MAINLINE_KEY, MAINLINE_KEY, MAINLINE_KEY>;
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ICPU_RUN_KF(kernFunc, 1, grad, in, weight, mk, idxGm, nullptr, nullptr, softGm,
                inputGradOut, weightGradOut, workspace, tilingGm);

    // golden：U（FP16 物化，先减后乘）→ dgrad = U·weight、wgrad = U^T·input（FP32 累加、单次舍入）
    std::vector<uint16_t> uExp((size_t)bt * v);
    for (uint32_t i = 0; i < bt; i++) {
        const uint32_t ci = (uint32_t)idx[i];
        for (uint32_t j = 0; j < v; j++) {
            float u = soft[(size_t)i * v + j];
            if (j == ci) {
                u -= 1.0f;  // mask 全 0：范围内 one-hot 先减 1
            }
            u *= gradF[i];  // 后行乘 grad（乘序修订 iter-fix-onemul-order）
            uExp[(size_t)i * v + j] = Fp32ToFp16Bits(u);
        }
    }

    // U workspace 内容（U 物化数据流锚点：GM workspace U 与 golden 逐元素一致）
    const uint16_t *uWsBits = reinterpret_cast<const uint16_t *>(workspace);
    for (size_t k = 0; k < (size_t)bt * v; k++) {
        ASSERT_EQ(uWsBits[k], uExp[k]) << "U[" << (k / v) << "][" << (k % v) << "] mismatch";
    }

    // dgrad：inputGrad[i][hh] = Σ_j U[i][j]·weight[j][hh]
    const uint16_t *igBits = reinterpret_cast<const uint16_t *>(inputGradOut);
    for (uint32_t i = 0; i < bt; i++) {
        for (uint32_t hh = 0; hh < h; hh++) {
            float acc = 0.0f;
            for (uint32_t j = 0; j < v; j++) {
                acc += Fp16BitsToFp32(uExp[(size_t)i * v + j]) * Fp16BitsToFp32(wF[(size_t)j * h + hh]);
            }
            const uint16_t expect = Fp32ToFp16Bits(acc);
            const uint16_t got = igBits[(size_t)i * h + hh];
            ASSERT_EQ(got, expect) << "inputGradOut[" << i << "][" << hh << "] expect "
                                    << Fp16BitsToFp32(expect) << " got " << Fp16BitsToFp32(got);
        }
    }

    // wgrad：weightGrad[j][hh] = Σ_i U^T[j][i]·input[i][hh]（isTransposeA 直表转置）
    const uint16_t *wgBits = reinterpret_cast<const uint16_t *>(weightGradOut);
    for (uint32_t j = 0; j < v; j++) {
        for (uint32_t hh = 0; hh < h; hh++) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < bt; i++) {
                acc += Fp16BitsToFp32(uExp[(size_t)i * v + j]) * Fp16BitsToFp32(inF[(size_t)i * h + hh]);
            }
            const uint16_t expect = Fp32ToFp16Bits(acc);
            const uint16_t got = wgBits[(size_t)j * h + hh];
            ASSERT_EQ(got, expect) << "weightGradOut[" << j << "][" << hh << "] expect "
                                    << Fp16BitsToFp32(expect) << " got " << Fp16BitsToFp32(got);
        }
    }

    AscendC::GmFree(grad);
    AscendC::GmFree(in);
    AscendC::GmFree(weight);
    AscendC::GmFree(mk);
    AscendC::GmFree(idxGm);
    AscendC::GmFree(softGm);
    AscendC::GmFree(inputGradOut);
    AscendC::GmFree(weightGradOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingGm);
}

// ──（迭代三 Wave2 退役记录）UT 侧"列尾 1 元素"与"同配置双跑确定性"用例不纳入本套件 ──
// 迭代三 Wave2 曾补齐两类 CPU 仿真用例（V=1025 → cb=1024 钳制 + vecColTail=1 的 vector
// stage/全链 golden；同配置双跑 A/B bitwise 对拍），断言本身在本地与容器多轮全部通过；
// 但双环境实测表明：新增用例改变套件 MIX/AIV 测试序列后，会放大既有 CANN CPU 仿真
// ConstDefiner/KFC 拆卸缺陷（issue_20261121_cpu_sim_teardown_buildsh_hang_1，迭代二已定界：
// build.sh -u cmake 驱动路径下 abort 孙进程的 jobserver FD 继承使 make 挂起；直跑
// make/二进制稳定）。为保证 UT 套件确定性（CI 门禁硬要求），两用例退役；其机制覆盖
// 由以下证据链承载：
//   1) 列尾 1 / 非 16 对齐 V（V=1025、V=129）内核路径：NPU 实证（arch 冒烟，4 用例双模式
//      ratio=1.0 全 PASS，见 tests/ut/logs/iter3_vna_smoke_npu.log）；host 侧 cb 自适应
//      （alignUp 进位/1024 钳制/列尾 1）与非对齐维 GetTiling 网格断言保留于 op_host UT
//      （high_perf_cb_adaptive_alignup_and_clamp）。
//   2) 同配置双跑确定性（spec determinism required，DESIGN §5.4-6 抽查）：ST 侧
//      SPC-ADD-004-HP/-MS 承载（NPU Real：BT=1024/V=1024/H=256 双跑 bitwise 一致，52/52）。

// ── 迭代二：省显存模式全链（wave 级双缓冲 + softmax 重建 + 双 GEMM）CPU 仿真 golden ──
// 入口模板实参 <T_IDX=0, T_IN=0, MODE=1>（memSave × fp16 × int64，KEY=4）：
// 覆盖 fwdGemm 产出 logits 槽 → 减给定 lmax → Exp → 除给定 lsum → one-hot 减 → 乘 grad →
// U 物化 → dgrad/wgrad 双 GEMM 全链数据流；bt=40、R=16 → 3 stripes（16+16+8，尾 stripe）→ 2 waves。
TEST_F(FlcegArch35KernelCpuSim, kernel_entry_full_memsave_wave_golden)
{
    const uint32_t bt = 40;   // 3 stripes（R=16）：两整 stripe + 尾 stripe 8 行 → waveCnt=2
    const uint32_t v = 128;
    const uint32_t h = 4;
    const uint32_t r = 16;    // CPU 仿真小 shape 用 R=16（16 对齐、rb 整数倍）
    FusedLinearCrossEntropyLossGradTilingData tiling;
    FillVectorTiling(tiling, bt, v, h);
    // 省显存编排字段（host tiling 公式：R/stripe/wave + fwd 单核网格）
    tiling.stripeRows = r;
    tiling.stripeCnt = (bt + r - 1) / r;
    tiling.stripeTailRows = bt - (tiling.stripeCnt - 1) * r;
    tiling.waveCnt = (tiling.stripeCnt + 1) / 2;
    FillSingleCoreCubeTiling(tiling.fwdT, (int32_t)r, (int32_t)v, (int32_t)h);
    tiling.fwdMIdxCnt = 1;
    tiling.fwdNIdxCnt = 1;
    FillSingleCoreCubeTiling(tiling.dgradT, (int32_t)bt, (int32_t)h, (int32_t)v);
    FillSingleCoreCubeTiling(tiling.wgradT, (int32_t)v, (int32_t)h, (int32_t)bt);
    tiling.dgradMIdxCnt = 1;
    tiling.dgradNIdxCnt = 1;
    tiling.wgradMIdxCnt = 1;
    tiling.wgradNIdxCnt = 1;
    tiling.dgradBlockCnt = 1;
    tiling.wgradBlockCnt = 1;
    tiling.dgradTailM = (int32_t)bt;
    tiling.dgradTailN = (int32_t)h;
    tiling.wgradTailM = (int32_t)v;
    tiling.wgradTailN = (int32_t)h;

    // host 侧输入（fp16 GEMM 面）与省显存给定值（lmax/lsum 按 AP-004 口径由 logits 派生）
    std::vector<float> gradF(bt);
    std::vector<uint16_t> inF((size_t)bt * h);
    std::vector<uint16_t> wF((size_t)v * h);
    std::vector<int64_t> idx(bt);
    std::vector<uint8_t> mask((bt + 7) / 8, 0);  // bit=0 范围内；行 3/7 置 bit=1（越界不减）
    mask[0] = 0x08;  // bit3 → 行 3
    mask[0] |= 0x80; // bit7 → 行 7
    for (uint32_t i = 0; i < bt; i++) {
        gradF[i] = 0.5f + 0.25f * (float)((i * 13) % 7);
    }
    for (size_t k = 0; k < inF.size(); k++) {
        inF[k] = Fp32ToFp16Bits(-0.5f + 0.01f * (float)(k % 29));
    }
    for (size_t k = 0; k < wF.size(); k++) {
        wF[k] = Fp32ToFp16Bits(-0.4f + 0.01f * (float)(k % 31));
    }
    for (uint32_t i = 0; i < bt; i++) {
        idx[i] = (int64_t)((i * 19) % v);
    }
    // logits（FP32 语义：fp16 输入积和）→ lmax/lsum（上游 all-reduce 给定值模拟）
    std::vector<float> logits((size_t)bt * v);
    std::vector<float> lmaxF(bt);
    std::vector<float> lsumF(bt);
    for (uint32_t i = 0; i < bt; i++) {
        float rowMax = -3.4e38f;
        for (uint32_t j = 0; j < v; j++) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < h; k++) {
                acc += Fp16BitsToFp32(inF[(size_t)i * h + k]) * Fp16BitsToFp32(wF[(size_t)j * h + k]);
            }
            logits[(size_t)i * v + j] = acc;
            if (acc > rowMax) {
                rowMax = acc;
            }
        }
        double se = 0.0;
        for (uint32_t j = 0; j < v; j++) {
            se += std::exp((double)logits[(size_t)i * v + j] - (double)rowMax);
        }
        lmaxF[i] = rowMax;
        lsumF[i] = (float)se;
    }

    const size_t inBytes = inF.size() * 2;
    const size_t wBytes = wF.size() * 2;
    const size_t igradBytes = (size_t)bt * h * 2;
    const size_t wgradBytes = (size_t)v * h * 2;
    // logits 双缓冲槽尺寸（镜像 host 公式：2×R×V×4B 对齐 32B；字段已随 GEN-1.3 清理）
    const size_t wsLogitsBytes = (size_t)(((int64_t)2 * r * v * 4 + 31) / 32 * 32);
    const size_t wsBytes = 16 * 1024 * 1024 + (size_t)tiling.wsUSize + wsLogitsBytes + 4096;

    uint8_t *grad = (uint8_t *)AscendC::GmAlloc(bt * 4);
    uint8_t *in = (uint8_t *)AscendC::GmAlloc(inBytes);
    uint8_t *weight = (uint8_t *)AscendC::GmAlloc(wBytes);
    uint8_t *mk = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *idxGm = (uint8_t *)AscendC::GmAlloc(bt * 8);
    uint8_t *lmaxGm = (uint8_t *)AscendC::GmAlloc(bt * 4);
    uint8_t *lsumGm = (uint8_t *)AscendC::GmAlloc(bt * 4);
    uint8_t *inputGradOut = (uint8_t *)AscendC::GmAlloc(igradBytes);
    uint8_t *weightGradOut = (uint8_t *)AscendC::GmAlloc(wgradBytes);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(wsBytes);
    uint8_t *tilingGm = (uint8_t *)AscendC::GmAlloc(sizeof(FusedLinearCrossEntropyLossGradTilingData));
    ASSERT_NE(workspace, nullptr);
    memcpy(grad, gradF.data(), bt * 4);
    memcpy(in, inF.data(), inBytes);
    memcpy(weight, wF.data(), wBytes);
    memcpy(mk, mask.data(), mask.size());
    memcpy(idxGm, idx.data(), bt * 8);
    memcpy(lmaxGm, lmaxF.data(), bt * 4);
    memcpy(lsumGm, lsumF.data(), bt * 4);
    memset(inputGradOut, 0x11, igradBytes);
    memset(weightGradOut, 0x22, wgradBytes);
    memcpy(tilingGm, &tiling, sizeof(FusedLinearCrossEntropyLossGradTilingData));

    // memSave 入口：softmax=nullptr、lmax/lsum 非空（op_api 组合契约）
    auto kernFunc = &fused_linear_cross_entropy_loss_grad<MAINLINE_KEY, MAINLINE_KEY, 1>;
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ICPU_RUN_KF(kernFunc, 1, grad, in, weight, mk, idxGm, lmaxGm, lsumGm, nullptr,
                inputGradOut, weightGradOut, workspace, tilingGm);

    // golden：P=exp(l−mx)/sm → U=(P−onehot)·g（先减后乘，FP16 物化）→ 双 GEMM（FP32 累加单次舍入）
    std::vector<uint16_t> uExp((size_t)bt * v);
    for (uint32_t i = 0; i < bt; i++) {
        const uint32_t ci = (uint32_t)idx[i];
        const bool outOfRange = ((mask[i >> 3] >> (i & 7)) & 1) != 0;
        for (uint32_t j = 0; j < v; j++) {
            float p = (float)(std::exp((double)logits[(size_t)i * v + j] - (double)lmaxF[i]) / (double)lsumF[i]);
            float u = p;
            if (j == ci && !outOfRange) {
                u -= 1.0f;  // one-hot 先减（乘序修订 iter-fix-onemul-order）
            }
            u *= gradF[i];  // 后行乘 grad
            uExp[(size_t)i * v + j] = Fp32ToFp16Bits(u);
        }
    }

    // U workspace 内容（省显存重建链数据流锚点）
    const uint16_t *uWsBits = reinterpret_cast<const uint16_t *>(workspace);
    for (size_t k = 0; k < (size_t)bt * v; k++) {
        ASSERT_EQ(uWsBits[k], uExp[k]) << "U[" << (k / v) << "][" << (k % v) << "] mismatch";
    }

    const uint16_t *igBits = reinterpret_cast<const uint16_t *>(inputGradOut);
    for (uint32_t i = 0; i < bt; i++) {
        for (uint32_t hh = 0; hh < h; hh++) {
            float acc = 0.0f;
            for (uint32_t j = 0; j < v; j++) {
                acc += Fp16BitsToFp32(uExp[(size_t)i * v + j]) * Fp16BitsToFp32(wF[(size_t)j * h + hh]);
            }
            const uint16_t expect = Fp32ToFp16Bits(acc);
            const uint16_t got = igBits[(size_t)i * h + hh];
            ASSERT_EQ(got, expect) << "memSave inputGradOut[" << i << "][" << hh << "]";
        }
    }
    const uint16_t *wgBits = reinterpret_cast<const uint16_t *>(weightGradOut);
    for (uint32_t j = 0; j < v; j++) {
        for (uint32_t hh = 0; hh < h; hh++) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < bt; i++) {
                acc += Fp16BitsToFp32(uExp[(size_t)i * v + j]) * Fp16BitsToFp32(inF[(size_t)i * h + hh]);
            }
            const uint16_t expect = Fp32ToFp16Bits(acc);
            const uint16_t got = wgBits[(size_t)j * h + hh];
            ASSERT_EQ(got, expect) << "memSave weightGradOut[" << j << "][" << hh << "]";
        }
    }

    AscendC::GmFree(grad);
    AscendC::GmFree(in);
    AscendC::GmFree(weight);
    AscendC::GmFree(mk);
    AscendC::GmFree(idxGm);
    AscendC::GmFree(lmaxGm);
    AscendC::GmFree(lsumGm);
    AscendC::GmFree(inputGradOut);
    AscendC::GmFree(weightGradOut);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingGm);
}
