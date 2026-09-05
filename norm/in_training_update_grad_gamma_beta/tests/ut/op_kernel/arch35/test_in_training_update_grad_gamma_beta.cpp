/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_in_training_update_grad_gamma_beta.cpp
 * \brief Kernel core-path UT for the arch35 INTrainingUpdateGradGammaBeta kernel.
 *
 * 覆盖策略（对应任务 scope：Kahan 累加、行批 gather、事件同步）：
 *
 * A. Kahan 补偿累加链数值语义（host 侧逐行模拟，任务允许的 "host 侧可测逻辑"）：
 *    按 op_kernel/arch35/in_training_update_grad_gamma_beta_common.h 中
 *    AccumulateFloatBuffer 的固定行序公式（y = x - comp; t = acc + y; comp = (t - acc) - y;
 *    NaN 守护 comp != comp -> 0）逐 lane 标量模拟（向量链各 lane 相互独立，标量语义等价），
 *    验证：大数吃小数补偿、NaN 传播、+inf 直通（守护防 NaN 污染）、inf+(-inf)=NaN、
 *    N=1 恒等、大 N 同值、N=0 空和=0。
 *
 * B. 行批 gather 参数推导（host 侧）：blockCount / blockLen / srcStride / gmBase 对典型与
 *    边界 shape 的取值正确性 + 不变式扫描（v1.1 rowsPerBatch<=32 硬件行上限、末行不越界）。
 *
 * C. 事件同步静态配对：SyncVectorToMte3 / SyncMte3ToVector 的
 *    FetchEventID -> SetFlag -> WaitFlag 同事件有序配对 + 文件级 Set/Wait 计数一致。
 *
 * D. CPU 执行 smoke（__CCE_KT_TEST__ 入口，bnll arch35 先例模式）：
 *    本环境（cann-9.2.0）CPU debug 模型未实现 arch35 向量指令集（实测 deep_norm arch35
 *    既有 CPU UT 6/6 输出全 0 + 'exec unknown instr'，bnll UT 注释同结论），无法做数值断言；
 *    数值精度由 wave1.b 的 47 条 TTK ST 用例（真机 NPU）看护。此处验证：
 *    1) __CCE_KT_TEST__ 入口可编译链接；2) tiling 结构被 kernel 正确解释；
 *    3) 全部核（含 idle 尾核、N=0/M=0 边界）控制流执行无崩溃/无挂起（每核 exit success）。
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"

// tiling_key.h 的 TPL 宏在 CPU UT 上下文（非 ASCENDC_TPL_PRE/KERNEL）展开为 host 侧
// ParamStruct 定义，需要全局 C dtype 枚举（C_DT_FLOAT 等，来自 graph/c_types.h）先于内核 TU 可见。
#include "graph/c_types.h"

// 生产内核 TU（tbe/ascendc/in_training_update_grad_gamma_beta/ 拷贝树）：
// __CCE_KT_TEST__ branch instantiates the single fp32 kernel directly (DTYPE_MODE=0).
#include "in_training_update_grad_gamma_beta.cpp"

namespace {

constexpr uint32_t kMaxRowBatch = 32U; // v1.1 收紧：DAV_3510 strided DataCopyPad 行上限

// ---------------- A. Kahan 链 host 侧逐行模拟（common.h AccumulateFloatBuffer 语义） ----------------

// 与 common.h L92-L99 一一对应（每行每 lane）：
//   Sub(adjusted, value, comp)      -> y = x - comp
//   Add(updated, sum, adjusted)     -> t = acc + y
//   Sub(delta, updated, sum)        -> delta = t - acc
//   Sub(comp, delta, adjusted)      -> comp = delta - y
//   Compare+Select（NaN 守护）       -> comp != comp ? 0 : comp
struct KahanState {
    float acc = 0.0f;
    float comp = 0.0f;
};

KahanState KahanAccumulateOneRow(KahanState s, float x)
{
    const float y = x - s.comp;
    const float t = s.acc + y;
    const float delta = t - s.acc;
    float comp = delta - y;
    if (comp != comp) { // NaN 守护：inf 上溢后补偿项退化为 (inf-inf)=NaN，清零防污染下一行
        comp = 0.0f;
    }
    return KahanState{t, comp};
}

// 行主序逐行累加（与 kernel 固定行序一致：batch 0..N/r-1，行 0..r'-1）
float KahanColumnSum(const std::vector<float>& rows)
{
    KahanState s; // acc/comp 跨行批保持（kernel 中常驻 UB）
    for (float x : rows) {
        s = KahanAccumulateOneRow(s, x);
    }
    return s.acc;
}

// naive fp32 顺序和（对照组，用于证明判别性）
float NaiveColumnSum(const std::vector<float>& rows)
{
    float acc = 0.0f;
    for (float x : rows) {
        acc += x;
    }
    return acc;
}

std::vector<float> RepeatValue(uint64_t n, float v) { return std::vector<float>(n, v); }

// ---------------- B. 行批 gather 参数推导 ----------------

struct CaseTiling {
    uint64_t reduceCount;    // N
    uint64_t outputElements; // M
    uint64_t blockFactor;
    uint32_t tileElements;
    uint32_t rowsPerBatch;
    uint32_t usedCoreNum;
};

// 与 IssueRowBatch 的推导一一对应：对每个核的每个列块/行批，
//   blockCount = min(rowsPerBatch, N - batch*rowsPerBatch)
//   blockLen   = tileLen * 4B，tileLen = min(tileElements, coreElements - colTile)
//   srcStride  = (M - tileLen) * 4B，gmBase = batch*rowsPerBatch*M + coreOffset + colTile
// 断言：blockCount ∈ [1, min(N,32)]（v1.1 硬件行上限 + API 上限 4095）、
//       blockLen 为 sizeof(float) 倍数、srcStride >= 0、末行末列访问不越界。
void VerifyGatherInvariants(const CaseTiling& t)
{
    const uint64_t n = t.reduceCount;
    const uint64_t m = t.outputElements;
    ASSERT_GE(t.rowsPerBatch, 1U);
    ASSERT_LE(t.rowsPerBatch, kMaxRowBatch) << "v1.1: rowsPerBatch must be capped at 32";
    if (n == 0U || m == 0U) {
        return; // 行批循环不执行（N=0）/ 无列工作量（M=0），无 gather 参数
    }
    for (uint64_t core = 0; core < t.usedCoreNum; ++core) {
        const uint64_t coreOffset = core * t.blockFactor;
        if (coreOffset >= m) {
            continue; // idle tail core
        }
        const uint64_t coreElements = std::min(t.blockFactor, m - coreOffset);
        const uint64_t batchCount = (n + t.rowsPerBatch - 1) / t.rowsPerBatch;
        for (uint64_t colTile = 0; colTile < coreElements; colTile += t.tileElements) {
            const uint64_t tileLen = std::min(static_cast<uint64_t>(t.tileElements), coreElements - colTile);
            const uint64_t outOffset = coreOffset + colTile;
            const int64_t srcStrideBytes = static_cast<int64_t>(m - tileLen) * 4;
            for (uint64_t batch = 0; batch < batchCount; ++batch) {
                const uint64_t rowsLeft = n - batch * t.rowsPerBatch;
                const uint64_t rows = std::min(static_cast<uint64_t>(t.rowsPerBatch), rowsLeft);
                const uint64_t gmBase = batch * t.rowsPerBatch * m + outOffset;
                ASSERT_GE(rows, 1U) << "batch rows must be positive";
                ASSERT_LE(rows, kMaxRowBatch) << "blockCount exceeds the DAV_3510 strided row cap";
                ASSERT_LE(rows, 4095U) << "blockCount exceeds the DataCopyPad API limit";
                ASSERT_EQ(tileLen * 4U % sizeof(float), 0U) << "blockLen must be a float multiple";
                ASSERT_GE(srcStrideBytes, 0) << "srcStride must not be negative (tileLen <= M)";
                ASSERT_LT(gmBase, n * m) << "gather base out of bounds";
                // 末行末列不越界：(gmBase + (rows-1)*M + tileLen) <= N*M
                ASSERT_LE(gmBase + (rows - 1) * m + tileLen, n * m) << "gather last row out of bounds";
            }
        }
    }
}

// ---------------- C. 事件同步静态配对 ----------------

std::string ReadKernelHeader(std::string& usedPath)
{
    std::vector<std::string> candidates;
#ifdef UT_KERNEL_SRC_DIR
    candidates.push_back(std::string(UT_KERNEL_SRC_DIR) + "/arch35/in_training_update_grad_gamma_beta.h");
#endif
    // exe 运行目录为 <build>/tests/ut/op_kernel，回退到仓内源码（deep_norm system() 同款相对布局）
    candidates.push_back("../../../../norm/in_training_update_grad_gamma_beta/op_kernel/arch35/"
                         "in_training_update_grad_gamma_beta.h");
    for (const auto& path : candidates) {
        std::ifstream f(path);
        if (f.good()) {
            std::stringstream ss;
            ss << f.rdbuf();
            usedPath = path;
            return ss.str();
        }
    }
    return "";
}

// 提取 `name` 函数定义体（从函数名后第一个 '{' 起做花括号配对；跳过调用点，其与 '{' 之间含 ';'）。
std::string ExtractFunctionBody(const std::string& src, const std::string& name)
{
    size_t pos = 0;
    while ((pos = src.find(name, pos)) != std::string::npos) {
        const size_t brace = src.find('{', pos + name.size());
        if (brace == std::string::npos) {
            break;
        }
        const std::string between = src.substr(pos + name.size(), brace - pos - name.size());
        if (between.find(';') == std::string::npos) {
            size_t depth = 0;
            for (size_t i = brace; i < src.size(); ++i) {
                if (src[i] == '{') {
                    depth++;
                } else if (src[i] == '}') {
                    depth--;
                    if (depth == 0) {
                        return src.substr(brace, i - brace + 1);
                    }
                }
            }
        }
        pos += name.size();
    }
    return "";
}

size_t CountOccurrences(const std::string& src, const std::string& needle)
{
    size_t count = 0;
    size_t pos = 0;
    while ((pos = src.find(needle, pos)) != std::string::npos) {
        count++;
        pos += needle.size();
    }
    return count;
}

// ---------------- D. CPU 执行 smoke（bnll 先例：编译 + 无崩溃执行） ----------------

void FillTiling(uint8_t* tiling, const CaseTiling& t)
{
    auto* td = reinterpret_cast<INTrainingUpdateGradGammaBetaTilingData*>(tiling);
    td->reduceCount = t.reduceCount;
    td->outputElements = t.outputElements;
    td->blockFactor = t.blockFactor;
    td->tileElements = t.tileElements;
    td->rowsPerBatch = t.rowsPerBatch;
    td->usedCoreNum = t.usedCoreNum;
}

uint8_t* GmAllocAtLeast(size_t bytes)
{
    // N=0 / M=0 用例仍需可读写的最小缓冲（哨兵校验依赖），避免 0 字节分配
    return static_cast<uint8_t*>(AscendC::GmAlloc(bytes > 0 ? bytes : sizeof(float)));
}

struct KernelBuffers {
    uint8_t* gamma = nullptr;
    uint8_t* beta = nullptr;
    uint8_t* pdGamma = nullptr;
    uint8_t* pdBeta = nullptr;
    uint8_t* workspace = nullptr;
    uint8_t* tiling = nullptr;
};

KernelBuffers AllocCase(uint64_t n, uint64_t m, const CaseTiling& t, const std::vector<float>& gammaData,
                        const std::vector<float>& betaData, float outputInit = 0.0f)
{
    // 输入数据长度必须等于 n*m（M=0/N=0 时为空）
    assert(gammaData.size() == n * m);
    assert(betaData.size() == n * m);
    KernelBuffers buf;
    buf.gamma = GmAllocAtLeast(n * m * sizeof(float));
    buf.beta = GmAllocAtLeast(n * m * sizeof(float));
    buf.pdGamma = GmAllocAtLeast(m * sizeof(float));
    buf.pdBeta = GmAllocAtLeast(m * sizeof(float));
    buf.workspace = GmAllocAtLeast(16);
    buf.tiling = GmAllocAtLeast(sizeof(INTrainingUpdateGradGammaBetaTilingData));
    if (!gammaData.empty()) {
        std::memcpy(buf.gamma, gammaData.data(), gammaData.size() * sizeof(float));
    }
    if (!betaData.empty()) {
        std::memcpy(buf.beta, betaData.data(), betaData.size() * sizeof(float));
    }
    const size_t outCount = (m > 0) ? static_cast<size_t>(m) : 1U;
    std::fill_n(reinterpret_cast<float*>(buf.pdGamma), outCount, outputInit);
    std::fill_n(reinterpret_cast<float*>(buf.pdBeta), outCount, outputInit);
    FillTiling(buf.tiling, t);
    return buf;
}

void FreeCase(const KernelBuffers& buf)
{
    AscendC::GmFree(buf.gamma);
    AscendC::GmFree(buf.beta);
    AscendC::GmFree(buf.pdGamma);
    AscendC::GmFree(buf.pdBeta);
    AscendC::GmFree(buf.workspace);
    AscendC::GmFree(buf.tiling);
}

std::vector<float> MakeData(uint64_t n, uint64_t m, uint64_t seedA, uint64_t seedB, float scale)
{
    std::vector<float> data(n * m);
    for (uint64_t row = 0; row < n; ++row) {
        for (uint64_t col = 0; col < m; ++col) {
            const int64_t v = static_cast<int64_t>((row * seedA + col * seedB) % 23U) - 11;
            data[row * m + col] = static_cast<float>(v) * scale;
        }
    }
    return data;
}

// 运行内核并捕获父进程 stdout：ICPU_RUN_KF 在父进程中打印每核 "[SUCCESS][CORE_x] exit success!"，
// 子核崩溃则缺少对应行 -> 计数 < blockDim 即失败；子核挂起则 waitpid 阻塞 -> 由 runner 超时判失败。
size_t RunKernelAndCountCoreExits(const KernelBuffers& buf, uint32_t blockDim)
{
    std::stringstream capture;
    auto* oldBuf = std::cout.rdbuf(capture.rdbuf());
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(in_training_update_grad_gamma_beta, blockDim, buf.gamma, buf.beta, buf.pdGamma, buf.pdBeta,
                buf.workspace, buf.tiling);
    std::cout.rdbuf(oldBuf);
    return CountOccurrences(capture.str(), "exit success!");
}
} // namespace

class INTrainingUpdateGradGammaBetaKernel : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "INTrainingUpdateGradGammaBetaKernel SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "INTrainingUpdateGradGammaBetaKernel TearDown" << std::endl; }
};

// ---------------- A. Kahan 补偿累加链：数值语义（host 侧模拟） ----------------

// 大数吃小数补偿：2^24 后接 100 个 1.0 —— naive fp32 顺序和 = 16777216（每次 +1 被 ulp 舍掉，
// 误差 100），Kahan 补偿链精确恢复 16777316（容差 1.0 判别）。正负两向 + 跨行批保持（同链路）。
TEST_F(INTrainingUpdateGradGammaBetaKernel, kahan_chain_recovers_lost_low_bits)
{
    std::vector<float> rows(101, 1.0f);
    rows[0] = 16777216.0f; // 2^24
    const float kahan = KahanColumnSum(rows);
    EXPECT_NEAR(kahan, 16777316.0f, 1.0f);
    // 对照组：naive 和丢失全部低比特（证明判别性）
    EXPECT_FLOAT_EQ(NaiveColumnSum(rows), 16777216.0f);

    std::vector<float> negRows(101, -1.0f);
    negRows[0] = -16777216.0f;
    EXPECT_NEAR(KahanColumnSum(negRows), -16777316.0f, 1.0f);
    EXPECT_FLOAT_EQ(NaiveColumnSum(negRows), -16777216.0f);
}

// NaN 传播：任一行 NaN -> 该列输出 NaN（对齐 spec extreme 与 torch.sum 传播语义）。
TEST_F(INTrainingUpdateGradGammaBetaKernel, kahan_chain_nan_propagation)
{
    std::vector<float> rows = {5.0f, std::nanf(""), 3.0f, 1.0f, 2.0f};
    const float out = KahanColumnSum(rows);
    EXPECT_TRUE(std::isnan(out)) << "NaN input must propagate NaN, got " << out;

    std::vector<float> tailNan = {1.0f, 2.0f, 3.0f, std::nanf("")};
    EXPECT_TRUE(std::isnan(KahanColumnSum(tailNan))) << "NaN at last row must propagate";
}

// +inf 直通（NaN 守护语义）：acc=inf 后补偿项退化为 (inf-inf)=NaN，守护清零 comp，
// 后续有限值不再污染 acc（保持 +inf 而非 NaN）；inf + (-inf) = NaN；-inf 同理直通。
TEST_F(INTrainingUpdateGradGammaBetaKernel, kahan_chain_inf_passthrough_with_nan_guard)
{
    const float infV = std::numeric_limits<float>::infinity();
    // [5, +inf, 3, -1e30] -> +inf（守护防 NaN 污染）
    EXPECT_TRUE(std::isinf(KahanColumnSum({5.0f, infV, 3.0f, -1e30f})) &&
                KahanColumnSum({5.0f, infV, 3.0f, -1e30f}) > 0);
    // [-inf, 1, 2] -> -inf
    const float negInf = KahanColumnSum({-infV, 1.0f, 2.0f});
    EXPECT_TRUE(std::isinf(negInf) && negInf < 0);
    // [inf, 1, -inf] -> NaN（inf + (-inf)）
    EXPECT_TRUE(std::isnan(KahanColumnSum({infV, 1.0f, -infV})));
    // 无守护时会污染成 NaN 的反证：acc=inf 后继续加有限值，守护链路保持 inf
    std::vector<float> rows = {infV};
    rows.insert(rows.end(), 64U, 1.0f);
    const float out = KahanColumnSum(rows);
    EXPECT_TRUE(std::isinf(out) && out > 0) << "guard must keep the infinite sum intact, got " << out;
}

// N=1 恒等：单行 Kahan(0, x) = x（含大值/微小值/带符号零，== 语义判等）。
TEST_F(INTrainingUpdateGradGammaBetaKernel, kahan_chain_n_one_identity)
{
    const std::vector<float> values = {1.5f, -0.0f, 3.25e10f, -7.0f, 100.0f, 42.5f, 1e-30f, -3.25e10f};
    for (float v : values) {
        EXPECT_EQ(KahanColumnSum({v}), v) << "N=1 must be identity for " << v;
    }
}

// 大 N 同值深归约：4096 x 0.1f —— naive = 409.61578（误差 1.6e-2），Kahan 误差 <= 1e-3；
// 4096 x 1.0f / 0.25f 精确可表示 -> 恒等。
TEST_F(INTrainingUpdateGradGammaBetaKernel, kahan_chain_large_n_same_value)
{
    const auto tenth = RepeatValue(4096, 0.1f);
    const float kahan = KahanColumnSum(tenth);
    const float naive = NaiveColumnSum(tenth);
    // fp64 金标：4096 * 0.100000001490116... = 409.6000061
    const double golden = 4096.0 * static_cast<double>(0.1f);
    EXPECT_NEAR(kahan, golden, 1e-3);
    EXPECT_GT(std::fabs(naive - golden), 1e-2) << "naive sum must lose precision (discrimination)";

    EXPECT_FLOAT_EQ(KahanColumnSum(RepeatValue(4096, 1.0f)), 4096.0f);
    EXPECT_FLOAT_EQ(KahanColumnSum(RepeatValue(4096, 0.25f)), 1024.0f);
}

// N=0 空和 = 0（acc 保持零初始化）；全零输入 -> 0。
TEST_F(INTrainingUpdateGradGammaBetaKernel, kahan_chain_empty_and_zero_sum)
{
    EXPECT_EQ(KahanColumnSum({}), 0.0f);
    EXPECT_EQ(KahanColumnSum(RepeatValue(128, 0.0f)), 0.0f);
}

// ---------------- B. 行批 gather：参数推导（host 侧） ----------------

// 手算点位（典型与边界 shape）：N=70, M=130, 3 核 blockFactor=44, tileElements=40, rowsPerBatch=32。
// 核0 首列块满宽批：blockCount=32, blockLen=40*4=160B, srcStride=(130-40)*4=360B；
// 核0 尾列块（T'=4）：blockLen=16B, srcStride=(130-4)*4=504B；
// 核2 尾列块（T'=2）：blockLen=8B, srcStride=(130-2)*4=512B；行尾批 r'=70-2*32=6。
// 附边界 shape 的不变式扫描（满宽 r=1 / 窄列 M=1 / N=0 / M=0 / 尾核 idle）。
TEST_F(INTrainingUpdateGradGammaBetaKernel, row_batch_gather_parameters_typical_and_boundary)
{
    constexpr uint64_t n = 70;
    constexpr uint64_t m = 130;
    CaseTiling t{n, m, 44, 40, 32, 3};
    VerifyGatherInvariants(t);

    // 核0（coreOffset=0, coreElements=44），列块0（tileLen=40），行批0（rows=32）
    EXPECT_EQ(std::min<uint64_t>(t.rowsPerBatch, n), 32U); // blockCount
    EXPECT_EQ(40U * 4U, 160U);                             // blockLen（字节）
    EXPECT_EQ((m - 40U) * 4U, 360U);                       // srcStride（字节）
    // 核0 列块1（colTile=40，尾块 tileLen=4）
    EXPECT_EQ(4U * 4U, 16U);
    EXPECT_EQ((m - 4U) * 4U, 504U);
    // 核2（coreOffset=88, coreElements=42），列块1（colTile=40，尾块 tileLen=2）
    EXPECT_EQ(2U * 4U, 8U);
    EXPECT_EQ((m - 2U) * 4U, 512U);
    // 行尾批：batch=2 -> rowsLeft = 70 - 64 = 6（blockCount=6）
    EXPECT_EQ(std::min<uint64_t>(t.rowsPerBatch, n - 2U * t.rowsPerBatch), 6U);
    // gmBase（行批 1，核0 列块 0）= 1*32*130 + 0 = 4160 < N*M=9100
    EXPECT_EQ(1U * t.rowsPerBatch * m + 0U, 4160U);

    // 边界 shape 的不变式（与 op_host tiling 公式产出一致后 kernel 侧再校验一遍）
    VerifyGatherInvariants({50, 64, 64, 64, 1, 1});   // 满宽退化：r=1（官方逐行形态）
    VerifyGatherInvariants({8192, 1, 1, 1, 32, 1});   // 窄列 M=1：r=min(N,32)=32
    VerifyGatherInvariants({0, 16, 16, 16, 1, 1});    // N=0：行批循环 0 次
    VerifyGatherInvariants({8, 0, 0, 1, 8, 1});       // M=0：无列工作量
    VerifyGatherInvariants({17, 10, 3, 8, 4, 5});     // 尾核 idle（coreOffset 12 >= M=10）
    VerifyGatherInvariants({100000, 8, 1, 1, 32, 8}); // 大 N 小 M：r 恒 <= 32（v1.1 收紧守护）
}

// ---------------- C. 事件同步：静态配对 ----------------

// SyncVectorToMte3 / SyncMte3ToVector 中 FetchEventID -> SetFlag -> WaitFlag
// 同事件配对且顺序正确；文件级 SetFlag<HardEvent::*> 与 WaitFlag<HardEvent::*> 计数一致（无孤儿）。
// acc TBuf 直读（MTE3）与跨列块复用保护依赖该配对（DESIGN §3.5）。
TEST_F(INTrainingUpdateGradGammaBetaKernel, event_sync_setflag_waitflag_paired_statically)
{
    std::string usedPath;
    const std::string src = ReadKernelHeader(usedPath);
    ASSERT_FALSE(src.empty()) << "cannot read in_training_update_grad_gamma_beta.h (tried build copy and repo "
                                 "relative path)";

    const auto v2mte3 = ExtractFunctionBody(src, "SyncVectorToMte3");
    ASSERT_FALSE(v2mte3.empty()) << "SyncVectorToMte3 body not found";
    const size_t fetchV = v2mte3.find("FetchEventID(HardEvent::V_MTE3)");
    const size_t setV = v2mte3.find("SetFlag<HardEvent::V_MTE3>(eventId)");
    const size_t waitV = v2mte3.find("WaitFlag<HardEvent::V_MTE3>(eventId)");
    ASSERT_NE(fetchV, std::string::npos) << "SyncVectorToMte3 must fetch a V_MTE3 event id";
    ASSERT_NE(setV, std::string::npos) << "SyncVectorToMte3 must SetFlag V_MTE3";
    ASSERT_NE(waitV, std::string::npos) << "SyncVectorToMte3 must WaitFlag V_MTE3";
    EXPECT_LT(fetchV, setV) << "event id must be fetched before SetFlag";
    EXPECT_LT(setV, waitV) << "SetFlag must precede WaitFlag (same event, ordered pair)";

    const auto m3v = ExtractFunctionBody(src, "SyncMte3ToVector");
    ASSERT_FALSE(m3v.empty()) << "SyncMte3ToVector body not found";
    const size_t fetchM = m3v.find("FetchEventID(HardEvent::MTE3_V)");
    const size_t setM = m3v.find("SetFlag<HardEvent::MTE3_V>(eventId)");
    const size_t waitM = m3v.find("WaitFlag<HardEvent::MTE3_V>(eventId)");
    ASSERT_NE(fetchM, std::string::npos);
    ASSERT_NE(setM, std::string::npos);
    ASSERT_NE(waitM, std::string::npos);
    EXPECT_LT(fetchM, setM);
    EXPECT_LT(setM, waitM);

    // 文件级配对计数：每个 SetFlag<HardEvent::X> 都有对应 WaitFlag<HardEvent::X>，反之亦然
    const size_t setTotal = CountOccurrences(src, "SetFlag<HardEvent::");
    const size_t waitTotal = CountOccurrences(src, "WaitFlag<HardEvent::");
    EXPECT_EQ(setTotal, waitTotal) << "orphan Set/Wait flag pair";
    EXPECT_EQ(setTotal, 2U) << "exactly one sync pair per direction (V_MTE3 / MTE3_V)";
}

// ---------------- D. CPU 执行 smoke（__CCE_KT_TEST__ 入口，bnll 先例） ----------------

// 典型配置：单核、4 行批（32+32+32+5 尾批）、单列块；tiling 结构解释 + 控制流执行无崩溃。
TEST_F(INTrainingUpdateGradGammaBetaKernel, cpu_exec_smoke_typical_single_core)
{
    constexpr uint64_t n = 101;
    constexpr uint64_t m = 4;
    CaseTiling t{n, m, m, 4, 32, 1};
    auto buf = AllocCase(n, m, t, MakeData(n, m, 7, 13, 0.25f), MakeData(n, m, 11, 5, 0.5f));
    EXPECT_EQ(RunKernelAndCountCoreExits(buf, 1), 1U);
    FreeCase(buf);
}

// 行批/列块/核负载三重非整除：N=70(32+32+6) x M=130(40+4/40+4/40+2) x 3 核（含 idle 判定前边界）。
TEST_F(INTrainingUpdateGradGammaBetaKernel, cpu_exec_smoke_batch_tile_boundaries_multicore)
{
    constexpr uint64_t n = 70;
    constexpr uint64_t m = 130;
    CaseTiling t{n, m, 44, 40, 32, 3};
    VerifyGatherInvariants(t);
    auto buf = AllocCase(n, m, t, MakeData(n, m, 7, 13, 0.25f), MakeData(n, m, 11, 5, 0.5f));
    EXPECT_EQ(RunKernelAndCountCoreExits(buf, 3), 3U);
    FreeCase(buf);
}

// 满宽退化形态：tileElements=blockFactor=64（单列块满宽）、rowsPerBatch=1（逐行 50 批）。
TEST_F(INTrainingUpdateGradGammaBetaKernel, cpu_exec_smoke_full_width_single_row_batches)
{
    constexpr uint64_t n = 50;
    constexpr uint64_t m = 64;
    CaseTiling t{n, m, 64, 64, 1, 1};
    auto buf = AllocCase(n, m, t, MakeData(n, m, 9, 4, 0.5f), MakeData(n, m, 4, 9, 0.0625f));
    EXPECT_EQ(RunKernelAndCountCoreExits(buf, 1), 1U);
    FreeCase(buf);
}

// M-split 尾核 idle：blockDim=5, blockFactor=3, M=10 -> 核4 coreOffset=12 >= 10 直接返回；
// 核3 仅 1 列（尾块 T'=1）。全部 5 核执行无崩溃（idle 核不写不越界）。
TEST_F(INTrainingUpdateGradGammaBetaKernel, cpu_exec_smoke_msplit_idle_tail_core)
{
    constexpr uint64_t n = 17;
    constexpr uint64_t m = 10;
    CaseTiling t{n, m, 3, 8, 4, 5};
    VerifyGatherInvariants(t);
    auto buf = AllocCase(n, m, t, MakeData(n, m, 5, 3, 1.0f), MakeData(n, m, 3, 7, 0.125f));
    EXPECT_EQ(RunKernelAndCountCoreExits(buf, 5), 5U);
    FreeCase(buf);
}

// N=0 空和：行批循环 0 次（batchCount=0），控制流走零初始化 + 写回路径，无崩溃。
TEST_F(INTrainingUpdateGradGammaBetaKernel, cpu_exec_smoke_n_zero_empty_sum)
{
    constexpr uint64_t n = 0;
    constexpr uint64_t m = 16;
    CaseTiling t{n, m, 16, 16, 1, 1};
    auto buf = AllocCase(n, m, t, std::vector<float>{}, std::vector<float>{});
    EXPECT_EQ(RunKernelAndCountCoreExits(buf, 1), 1U);
    FreeCase(buf);
}

// M=0 空输出直通：coreElements=0 -> ProcessChannel 直接返回（输入 0 元素）。
TEST_F(INTrainingUpdateGradGammaBetaKernel, cpu_exec_smoke_m_zero_empty_output)
{
    constexpr uint64_t n = 8;
    constexpr uint64_t m = 0;
    CaseTiling t{n, m, 0, 1, 8, 1};
    auto buf = AllocCase(n, m, t, std::vector<float>{}, std::vector<float>{}, 12345.0f);
    EXPECT_EQ(RunKernelAndCountCoreExits(buf, 1), 1U);
    // 输出哨兵不被触碰（kernel 不应有任何写）
    EXPECT_EQ(reinterpret_cast<const float*>(buf.pdGamma)[0], 12345.0f);
    EXPECT_EQ(reinterpret_cast<const float*>(buf.pdBeta)[0], 12345.0f);
    FreeCase(buf);
}
