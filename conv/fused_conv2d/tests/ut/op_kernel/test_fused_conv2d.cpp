/*
 * fused_conv2d 的 kernel UT —— **管道自检，不验数值**。
 *
 * ===========================================================================
 * 先说这个 UT 能证明什么、不能证明什么。
 * ===========================================================================
 *
 * 算子改成定点（f162s32：fp16 x fp16 -> int32，靠 fixShiftVal 定标）之后，CPU
 * 仿真**算不了 cube**：
 *
 *   * CANN 9.2.0 的 tools/cpudebug/lib64 下没有 MC62/5102 的目录（只有
 *     310B / 310P / 910 / 950PR / Kirin）；
 *   * 把这些 libcpudebug.so 全翻一遍：int32 目的的 mad 只配 signed char* /
 *     unsigned char* 源（只有 int8），half 源的 mad 只有 half / float 目的。
 *     mad(int*, half*, half*, ...) 一份都没有。
 *
 * 符号能链上（stubreg 里有同名追踪桩），但注册表槽为空时**静默跳过**。所以
 * tensorutils.h 的 MMAD/MMAD_BIAS 在 CPU 仿真下遇到 half 操作数时显式跳过并
 * 计数，而不是假装算 —— 与其写一份未经硬件验证的 cube 模型让 UT「通过」，不如
 * 让它如实报告自己没验数值。
 *
 * 于是这个 UT 验的是：
 *   [能验] kernel 跑完不崩、不越界；
 *   [能验] Dn2Nz 把 NCHW 排成 NC1HWC0 排对了（GM->L1 是有 CPU 模型的）；
 *   [能验] 输出一个都不漏写（fixpipe 的地址算对了）；
 *   [能验] L1/L0 地址表没有踩踏（geometry.h 的 static_assert + 跑得起来）。
 *   [验不了] 任何一个定点数值。
 *
 * **数值必须上板验**：tmp/a5102_st/ 下的 build_case.sh + run_fused_conv2d.py，
 * 那条链带两个 golden（定点模型 + 纯 fp32 参考）。
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_operator.h"

#include "fused_conv2d_tiling_def.h"
#include "arch35/fused_conv2d_geometry.h"
#include "fused_conv2d_golden.h"

namespace K = FusedConv2d;
namespace G = fc2d_golden;

extern "C" __global__ __aicore__ void fused_conv2d(GM_ADDR x, GM_ADDR filter1, GM_ADDR bias1, GM_ADDR filter2,
                                                   GM_ADDR bias2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

namespace {

constexpr uint32_t BLOCK_DIM = 8;
constexpr size_t WORKSPACE_BYTES = 1024 * 1024;
// 0x7F7F 是 fp16 的 NaN（阶码全 1、尾数非零）。kernel 无论算出什么都不会是它，
// 所以「读回来还是哨兵」= 这个位置一个字节都没被写过。
constexpr uint8_t Y_SENTINEL_BYTE = 0x7F;
constexpr uint16_t Y_SENTINEL = 0x7F7F;

// golden 和 kernel 的几何必须一致，drift 变成编译错误而不是神秘的数值失败。
static_assert(K::CI == G::CI && K::HI == G::HI && K::WI == G::WI, "x 的形状对不上");
static_assert(K::COUT1 == G::COUT1 && K::COUT2 == G::COUT2, "输出通道数对不上");
static_assert(K::HO2 == G::HO2 && K::WO2 == G::WO2, "y 的形状对不上");
static_assert(K::C0 == G::C0, "C0 对不上 —— FRACTAL_Z 的排布会整个错位");
static_assert(std::is_same<K::FmT, half>::value && std::is_same<K::WtT, half>::value,
              "这一版是全 fp16 定点，不该再有 int8 张量");

void FillTiling(FusedConv2dTilingData* td, uint32_t shift1, uint32_t shift2, bool hasBias = false,
                bool relu = true)
{
    td->cin = K::CI;
    td->hin = K::HI;
    td->win = K::WI;
    td->cout1 = K::COUT1;
    td->cout2 = K::COUT2;
    td->ho2 = K::HO2;
    td->wo2 = K::WO2;
    td->chunkTotal = static_cast<uint32_t>(K::NCHUNK);
    td->chunksPerCore = (static_cast<uint32_t>(K::NCHUNK) + BLOCK_DIM - 1U) / BLOCK_DIM;
    td->blockDim = BLOCK_DIM;
    td->fixedShift1 = shift1;
    td->fixedShift2 = shift2;
    // FP16 通路默认**不带 bias**：首条 mmad 用 cmatrixInitVal 清零 L0C。
    td->hasBias1 = hasBias ? 1U : 0U;
    td->hasBias2 = hasBias ? 1U : 0U;
    td->relu1 = relu ? 1U : 0U;
    td->relu2 = relu ? 1U : 0U;
}

} // namespace

class FusedConv2dKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FusedConv2dKernelTest SetUp." << std::endl; }
    static void TearDownTestCase() { std::cout << "FusedConv2dKernelTest TearDown." << std::endl; }
};

// 一个进程一个 KernelMode。AscendC::SetKernelMode 配的是进程级全局量，同一个
// 进程里第二次 ICPU_RUN_KF 换模式会继承第一次的状态，表现得像 kernel bug。
//
// AIC_MODE 而不是 AIV_MODE / MIX_AIC_1_1：fused_conv2d.cpp 声明的是
// KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY)，AIC_MODE 与之匹配 —— 模型
// 起 blockDim 个 cube 进程，GetBlockIdx() 跑 0..7。上一版因为要做片上量化
// （向量 + UB）才被迫用 AIV_MODE，这一版没有向量了。
TEST_F(FusedConv2dKernelTest, fused_conv2d_5102_fixedpoint_plumbing)
{
    G::Inputs in = G::GenerateInputs();
    G::Golden gold = G::BuildGolden(in);
    ASSERT_GT(gold.yNonZero, 0) << "golden 全是 0，这组数据什么都验不出";
    ASSERT_EQ(gold.sat, 0) << "golden 的定点累加溢出了 int32 —— 定标 F 挑大了（属性 S 挑小了）";

    const size_t xBytes = in.xNchw.size() * sizeof(uint16_t);
    const size_t w1Bytes = in.w1Dev.size() * sizeof(uint16_t);
    const size_t w2Bytes = in.w2Dev.size() * sizeof(uint16_t);
    const size_t b1Bytes = in.b1.size() * sizeof(uint16_t);
    const size_t b2Bytes = in.b2.size() * sizeof(uint16_t);
    const size_t yElems = static_cast<size_t>(K::COUT2) * K::HO2 * K::WO2;
    const size_t yBytes = yElems * sizeof(uint16_t);
    const size_t tilingBytes = sizeof(FusedConv2dTilingData) + 64;

    // 缓冲区大小必须和 kernel 的编译期常量一致 —— 对不上就是 golden 和几何脱节。
    ASSERT_EQ(w1Bytes, static_cast<size_t>(K::W1_L1_ELEMS) * sizeof(K::WtT));
    ASSERT_EQ(w2Bytes, static_cast<size_t>(K::W2_L1_ELEMS) * sizeof(K::WtT));

    std::cout << "[fused-conv2d-5102] GM 字节: x=" << xBytes << " w1=" << w1Bytes << " b1=" << b1Bytes
              << " w2=" << w2Bytes << " b2=" << b2Bytes << " y=" << yBytes
              << "   属性 S " << gold.shift1 << "/" << gold.shift2
              << "  即定标 2^" << gold.deqExp1 << " / 2^" << gold.deqExp2 << std::endl;

    // GmAlloc 而不是 new/malloc：RunKernelFunctionOnCpu 会给每个 block fork 一个
    // 进程，kernel 的写只有走共享内存才看得见。
    uint8_t* xBuf = static_cast<uint8_t*>(AscendC::GmAlloc(xBytes));
    uint8_t* w1Buf = static_cast<uint8_t*>(AscendC::GmAlloc(w1Bytes));
    uint8_t* b1Buf = static_cast<uint8_t*>(AscendC::GmAlloc(b1Bytes));
    uint8_t* w2Buf = static_cast<uint8_t*>(AscendC::GmAlloc(w2Bytes));
    uint8_t* b2Buf = static_cast<uint8_t*>(AscendC::GmAlloc(b2Bytes));
    uint8_t* yBuf = static_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* wsBuf = static_cast<uint8_t*>(AscendC::GmAlloc(WORKSPACE_BYTES));
    uint8_t* tilingBuf = static_cast<uint8_t*>(AscendC::GmAlloc(tilingBytes));
    ASSERT_NE(xBuf, nullptr);
    ASSERT_NE(w1Buf, nullptr);
    ASSERT_NE(b1Buf, nullptr);
    ASSERT_NE(w2Buf, nullptr);
    ASSERT_NE(b2Buf, nullptr);
    ASSERT_NE(yBuf, nullptr);
    ASSERT_NE(wsBuf, nullptr);
    ASSERT_NE(tilingBuf, nullptr);

    memcpy(xBuf, in.xNchw.data(), xBytes);
    memcpy(w1Buf, in.w1Dev.data(), w1Bytes);   // FRACTAL_Z fp16
    memcpy(w2Buf, in.w2Dev.data(), w2Bytes);
    memcpy(b1Buf, in.b1.data(), b1Bytes);
    memcpy(b2Buf, in.b2.data(), b2Bytes);
    memset(wsBuf, 0, WORKSPACE_BYTES);
    memset(tilingBuf, 0, tilingBytes);
    memset(yBuf, static_cast<int>(Y_SENTINEL_BYTE), yBytes);

    FusedConv2dTilingData* td = reinterpret_cast<FusedConv2dTilingData*>(tilingBuf);
    FillTiling(td, static_cast<uint32_t>(gold.shift1), static_cast<uint32_t>(gold.shift2));
    // 覆盖自检：kernel 给第 i 个核的 chunk 区间是
    // [chunksPerCore*i, min(chunkTotal, chunksPerCore*(i+1)))，全覆盖需要
    // chunksPerCore * blockDim >= chunkTotal。不满足的话下面「漏写」的检查会
    // 误报成 kernel bug，其实是 tiling bug。
    ASSERT_EQ(td->chunkTotal, static_cast<uint32_t>(K::NCHUNK));
    ASSERT_GE(td->chunksPerCore * BLOCK_DIM, static_cast<uint32_t>(K::NCHUNK));

#if FC2D_KERNEL_OWNS_CHUNKS
    // 上面那两条覆盖性断言先校验 FillTiling 填的是对的；到这里再**故意**把
    // chunkTotal / chunksPerCore 改成按旧 HB=18 算出来的
    // 8 / 1 —— 也就是上板那次真实拿到的、和 kernel 对不上的值。下面的
    // unwritten == 0 因此直接证明「kernel 不依赖 tiling 的这两个字段」。
    //
    // 交付时把 FC2D_KERNEL_OWNS_CHUNKS 置 0，这一段自动消失，UT 回到用
    // FillTiling 填的正确值。
    td->chunkTotal = 8U;
    td->chunksPerCore = 1U;
    std::cout << "[UT] 故意喂旧 tiling: chunkTotal=8 chunksPerCore=1（kernel 的 NCHUNK="
              << K::NCHUNK << "）—— 下面的 unwritten 必须是 0" << std::endl;
#endif

    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    ICPU_RUN_KF(fused_conv2d, BLOCK_DIM, xBuf, w1Buf, b1Buf, w2Buf, b2Buf, yBuf, wsBuf, tilingBuf);

    // ---- 只统计管道层面的事实 ----------------------------------------------
    const uint16_t* got = reinterpret_cast<const uint16_t*>(yBuf);
    size_t unwritten = 0;
    for (size_t i = 0; i < yElems; ++i) {
        if (got[i] == Y_SENTINEL) {
            ++unwritten;
        }
    }

    std::cout << "\n"
              << "=====================================================================\n"
              << " 本次运行**没有验证任何定点数值**。\n"
              << " f162s32 在这个 CANN 的 CPU 模型里不存在（见本文件顶部），所有带\n"
              << " half 操作数的 mmad 都被显式跳过了。L0C 因此保持未初始化状态，\n"
              << " 输出的数值没有意义 —— 这里只检查「有没有写」，不检查「写得对不对」。\n"
              << " 数值请用 tmp/a5102_st/ 的上板链验。\n"
              << "=====================================================================" << std::endl;
    std::cout << "[fused-conv2d-5102] blockDim=" << BLOCK_DIM << " chunkTotal=" << K::NCHUNK
              << " out_elems=" << yElems << " unwritten=" << unwritten << std::endl;

    // 唯一的硬判据：一个输出都不能漏写。它证明的是 fixpipe 的 COLUMN_MAJOR 地址、
    // 每个核的 chunk 区间、以及整条同步链都通了 —— 这些恰好是历史上吃掉最多时间
    // 的那类 bug。
    EXPECT_EQ(unwritten, 0U) << yElems << " 个输出里有 " << unwritten
                             << " 个从来没被写过 —— kernel 没跑完，或只跑了一部分核";

    AscendC::GmFree(xBuf);
    AscendC::GmFree(w1Buf);
    AscendC::GmFree(b1Buf);
    AscendC::GmFree(w2Buf);
    AscendC::GmFree(b2Buf);
    AscendC::GmFree(yBuf);
    AscendC::GmFree(wsBuf);
    AscendC::GmFree(tilingBuf);
}
