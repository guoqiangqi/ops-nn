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
 * \file test_fused_multi_conv2d_movement.cpp
 * \brief 搬运通路探针 —— 只验「数据有没有落到该落的地方」，不碰定点数值。
 *
 * ## 为什么要有这个 UT
 *
 * 主 UT（test_fused_multi_conv2d.cpp）一个数值都没验证：f162s32（half x half -> int32）
 * 在这个 CANN 的 CPU 模型里不存在，带 half 操作数的 mmad 全被跳过，L0B 里的权重
 * 从来没被消费过。于是 GM->L1、im2col、L0NZ2NZ 这一整条链在仿真里一次都没跑过。
 *
 * 但**这条链本身是可以仿真的** —— libcpudebug 里这些原语都在：
 *     copy_gm_to_cbuf_multi_dn2nz   stub_fun.h:790
 *     img2colv2_cbuf_to_ca          stub_fun.h:1533
 *     load_cbuf_to_ca / _cb         stub_fun.h:1667
 * 缺的只有 mad 的 int32 目的 + half 源那一个重载。当初因为 mmad 不能仿真就把整个
 * UT 降级成「只查有没有写」，把能验的搬运也一起放弃了 —— 这是判断失误，这个文件
 * 就是来补上的。
 *
 * ## 读出的手法
 *
 * 不能用「单位阵 mmad 把 L0A 读回来」：5102 上 mad(float*, half*, half*, ...)
 * 设备端被 ccec 拒绝，**而 CPU 仿真里不报错** —— MmadCal 总发 11 操作数形式，
 * stub 没有 float 目的的对应版本，重载解析落到 bias-地址形式，操作数左移一格，
 * n 变成 0，mmad 静默什么都不算（详见 tensorutils.h MMAD 的 static_assert）。
 *
 * 改用：仿真里 L1/L0A/GM 都是普通主机内存，LocalTensor::GetPhyAddr() 在
 * ASCENDC_CPU_DEBUG 下返回真实指针（kernel_tensor.h:157）。直接 memcpy 出来，
 * 不经 mmad 也不经 fixpipe。这是仿真专用探针，设备端不编译。
 *
 * ## 要回答的问题
 *
 * 头号嫌疑是 **K 维的枚举顺序**。权重 FRACTAL_Z 排的是 (c1, kh, kw, c0)（和厂商
 * conv3d_backprop_input_v2/tests/assets/golden.py:238 一致），而 load3d 硬件怎么把
 * k 拆成这四项，源码里看不出来。
 *
 * 关键：**C1 == 1 时两种拆法完全重合**。int8 版正是 C1 == 1（C0 = 32, CI = 32），
 * 改成 fp16 之后 C0 = 16、C1 = 2（conv2 是 4），两者才分家。所以这是一条改了 C0
 * 之后语义发生变化、却从未被执行过的路径。
 *
 * 下面把 4 种假设都算出来比一遍：K 序 (c1,kh,kw,c0) / (kh,kw,c1,c0) 各自配上
 * L0A fractal 内部的两种排法。哪一种对上是二选一的判定，不含糊。
 */

#define K_MAX_SHAPE_DIM 0

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_operator.h"

#include "arch35/fused_multi_conv2d_geometry.h"
#include "arch35/fused_multi_conv2d_tensorutils.h"

using namespace AscendC;
namespace K = FusedMultiConv2d;
namespace S = FusedMultiConv2dShape;

namespace {

// ---------------------------------------------------------------------------
// 探针用的固定形状。
//
// 形状改成运行期之后，这些探针仍然固定在一组形状上 —— 它们验的是**搬运语义**
// （Dn2Nz 的排布、img2col 的 K 序、fixpipe 的寻址、mmad 的参数装配），这些和具体
// 形状无关；固定下来是为了期望值能手算、失败时能一眼看出错在哪一格。
//
// 取的就是这个算子最早那一版写死的那组（32->64->96, 288x112, 3x3, s1/s2, pad1），
// band 高度取 6 —— CPU 仿真的 512 KB L1 装得下。泛化 shape 的覆盖不在这个文件里，
// 在 test_fused_multi_conv2d.cpp 的 33 个泛化 case（int8/s8f16 逐位 + fp16 不漏写）
// 和 A16W8 目标 shape 用例。
// ---------------------------------------------------------------------------
inline S::Params ProbeParams()
{
    S::Params p;
    p.n = 1; p.ci = 32; p.hi = 288; p.wi = 112;
    p.cout1 = 64; p.cout2 = 96;
    p.kh1 = 3; p.kw1 = 3;   // kh2/kw2 留 0 = 沿用，探针形状两层同核
    p.stride1 = 1; p.stride2 = 2;
    p.padH1 = 1; p.padW1 = 1; p.padH2 = 1; p.padW2 = 1;
    p.elemBytes = (int)sizeof(K::FmT);
    return p;
}
inline S::Geometry ProbeGeom()
{
    S::Geometry g;
    const int rc = S::DeriveWithHb(ProbeParams(), 6, 512 * 1024, g);
    (void)rc; // 这组形状是选定的，推不出来是编码错误，下面第一条断言就会炸
    return g;
}

// 探针形状的派生量。**写成编译期常量**，因为下面几个 namespace 作用域的
// constexpr 块（缓冲大小、strip 数）需要它们。
// ProbeGeom() 会算出同一批数 —— probe_constants_match_geometry 那个用例逐条对，
// 改了 ProbeParams 而忘了改这里会直接失败，不会静默跑偏。
constexpr int P_CI = 32, P_HI = 288, P_WI = 112, P_COUT1 = 64, P_COUT2 = 96;
constexpr int P_C0 = 16;      // fp16：32 字节 / 2
constexpr int P_WO1 = 112, P_WO2 = 56, P_HO2 = 144;
constexpr int P_K1 = 288;     // C1 * kh * kw * C0 = 2 * 9 * 16
constexpr int P_TILE_K1 = 16; // PickTileK 在这个形状上选的值
constexpr int P_TILE_K2 = 48;
constexpr int P_MID_ROWS = 13, P_XROWS = 15;
constexpr int P_M1 = P_MID_ROWS * P_WO1;        // 1,456
constexpr int P_FM_ELEMS = P_XROWS * P_WI * P_CI; // 53,760

constexpr int MPROBE = 256;                    // 探多少个输出位置（16 对齐）
constexpr int MALIGN = (MPROBE + 15) / 16 * 16;
constexpr int TILES1 = P_K1 / P_TILE_K1;       // conv1 的 K 拆成几个 C0 fractal
constexpr int L0A_FRAC_ELEMS = MALIGN * P_C0;  // 一个 K-fractal 在 L0A 里占多少元素
constexpr size_t L1_DUMP_ELEMS = (size_t)P_FM_ELEMS;
constexpr size_t L0A_DUMP_ELEMS = (size_t)TILES1 * L0A_FRAC_ELEMS;
constexpr size_t OUT_ELEMS = L1_DUMP_ELEMS + L0A_DUMP_ELEMS;

} // namespace

// ---------------------------------------------------------------------------
// 探针 kernel：GM(NCHW) --Dn2Nz--> L1 --img2col--> L0A，两处都原样倒出来。
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void fc2d_probe_im2col(GM_ADDR x, GM_ADDR out)
{
    const S::Geometry G_ = ProbeGeom();
    // 必须有：CheckFixpipeParams 会去解全局 TPipe（GetBaseAddr），没有它直接
    // SIGSEGV，而且是在 fork 出来的子进程里挂掉 —— 主进程只看到输出没被写过。
    // 真 kernel 的 FusedMultiConv2dKernel 开头也有这一句。
    TPipe pipe;
    GlobalTensor<K::XT> xg;
    xg.SetGlobalBuffer((__gm__ K::XT*)x);
    GlobalTensor<K::FmT> og;
    og.SetGlobalBuffer((__gm__ K::FmT*)out);

    LocalTensor<K::FmT> fm = TensorAt<TPosition::A1, K::FmT>(G_.fmAddr, G_.fmElems);
    LocalTensor<K::FmT> l0a = TensorAt<TPosition::A2, K::FmT>(K::L0A_S0_ADDR, K::L0A_SLOT_ELEMS);

    // 和真 kernel 的 A 相位同一条调用、同样的参数推导。
    GM2L1_DN2NZ(fm, xg, G_.p.ci, G_.xRows * G_.p.wi, (G_.p.hi * G_.p.wi));
    PipeBarrier<PIPE_ALL>();

#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)og.GetPhyAddr(0), (const void*)fm.GetPhyAddr(), L1_DUMP_ELEMS * sizeof(K::FmT));
#endif

    for (int g = 0; g < TILES1; ++g) {
        // padT = 1：L1 顶上有一行 pad，和真 kernel 的 chunk 0 同构。
        L12L0A_LOAD3D(l0a, fm, G_.xRows, G_.p.wi, G_.p.ci, G_.p.kh1, G_.p.kw1, G_.p.padH1, G_.p.padH1, 1, 0, G_.p.stride1, G_.p.stride1,
                          1, 1, g * G_.tileK1, 0, G_.tileK1, MPROBE);
        PipeBarrier<PIPE_ALL>();
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        std::memcpy((void*)og.GetPhyAddr(L1_DUMP_ELEMS + (size_t)g * L0A_FRAC_ELEMS),
                    (const void*)l0a.GetPhyAddr(), (size_t)L0A_FRAC_ELEMS * sizeof(K::FmT));
#endif
    }
}

// ---------------------------------------------------------------------------
// img2col 的 mStartPt / mExtension 到底要不要 16 对齐？
//
// 这条问题决定「M 能不能切到行内」那件事怎么做，而且答错是**静默**的。
// 已知的只有：kernel_operator_mm_base_impl.h 里那两条 ASSERT 在
// `#elif __NPU_ARCH__ == 3510` 下面，5102 不触发。但「CANN 没为 5102 加检查」
// 和「硬件允许」是两回事，所以这里直接问结果。
//
// 用最简单的形状把 img2col 退化成一次搬运：kh = kw = 1、stride 1、无 pad、
// channelSize = C0（C1 = 1）。那样期望值是死的：
//     L0A[m * C0 + c] == img[(mStartPt + m) * C0 + c]
// 图是 4 行 x 8 列，mStartPt = 4 / mExtension = 12 —— 起点不在 16 的边界上，
// 而且这一段**跨了行**（第 0 行的 4..7 列 + 第 1 行整行），正是行内切分要用的形态。
// ---------------------------------------------------------------------------
namespace align_probe {
constexpr int L1H = 4;
constexpr int L1W = 8;
constexpr int POS = L1H * L1W;              // 32 个位置
constexpr int C0P = 32 / (int)sizeof(K::FmT);
constexpr int IMG_ELEMS = POS * C0P;
// 四组 (mStartPt, mExtension)：对齐/对齐、不对齐/对齐、对齐/不对齐、都不对齐
constexpr int NCASE = 4;
constexpr int M0[NCASE] = {0, 4, 16, 4};
constexpr int MEXT[NCASE] = {16, 16, 12, 12};
constexpr int L0A_SLOT = 16 * 16 * C0P;     // 每组 dump 这么多元素，够放 align16(mExt)*C0
} // namespace align_probe

// ---------------------------------------------------------------------------
// 融合点：conv1 把 mid 写成 NZ 时，strip 跨距和 mSize 各自能不能不 16 对齐？
//
// 这是「M 切到行内」剩下的未知数。三组一起跑，**第一组是对照** —— 它全对齐，
// 必须通过；不通过就说明探针自己错了，另外两组的结论一个字都不能信。
//
//   [0] 对照   mSize=16 跨距=16
//   [1] 跨距不对齐  mSize=12 跨距=12   （l1H*l1W = 12 那种直接对上的排法）
//   [2] mSize 不对齐 mSize=12 跨距=16  （补齐 mid 之后每行只写 wo1 列的形态）
// ---------------------------------------------------------------------------
namespace nz_probe {
constexpr int C0P = 32;                 // int8 通路
constexpr int COUT = 2 * C0P;           // C1 = 2，跨距错了立刻现形
constexpr int NZ_M = 16;                // L0C 侧的 M（align16）
constexpr int NCASE = 3;
constexpr int MSIZE[NCASE] = {16, 12, 12};
constexpr int STRIDE[NCASE] = {16, 12, 16};
constexpr int SLOT = 16 * COUT;         // 每组在输出里占这么多字节
} // namespace nz_probe

extern "C" __global__ __aicore__ void fc2d_probe_nz_stride(GM_ADDR acc, GM_ADDR scaleIn, GM_ADDR out)
{
    using namespace nz_probe;
    TPipe pipe;
    (void)pipe;
    GlobalTensor<int32_t> ag;
    ag.SetGlobalBuffer((__gm__ int32_t*)acc);
    GlobalTensor<int8_t> og;
    og.SetGlobalBuffer((__gm__ int8_t*)out);
    GlobalTensor<uint64_t> sg;
    sg.SetGlobalBuffer((__gm__ uint64_t*)scaleIn);

    LocalTensor<int32_t> l0c = TensorAt<TPosition::CO1, int32_t>(K::L0C_ADDR, NZ_M * COUT);
    LocalTensor<int8_t> mid = TensorAt<TPosition::A1, int8_t>(0, SLOT + 1024);
    LocalTensor<uint64_t> scale = TensorAt<TPosition::A1, uint64_t>(4096, COUT);
    GM2L1PAD(scale, sg, 1, COUT * (int)sizeof(uint64_t), 0, 0);

#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    // 直接把 L0C 摆好 —— 探的是出口那一步，不是怎么算出来的。
    std::memcpy((void*)l0c.GetPhyAddr(), (const void*)ag.GetPhyAddr(0), (size_t)NZ_M * COUT * 4);
#endif
    PipeBarrier<PIPE_ALL>();

    for (int i = 0; i < NCASE; ++i) {
        L0C2L1_VREQ8(mid, l0c, scale, MSIZE[i], COUT, MSIZE[i], NZ_M, /*reluEn*/ false,
                     /*unitFlag*/ 0, /*nzStride*/ STRIDE[i]);
        PipeBarrier<PIPE_ALL>();
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        std::memcpy((void*)og.GetPhyAddr((size_t)i * SLOT), (const void*)mid.GetPhyAddr(), (size_t)SLOT);
#endif
    }
}

extern "C" __global__ __aicore__ void fc2d_probe_m_align(GM_ADDR img, GM_ADDR out)
{
    using namespace align_probe;
    TPipe pipe;
    (void)pipe;
    GlobalTensor<K::FmT> ig;
    ig.SetGlobalBuffer((__gm__ K::FmT*)img);
    GlobalTensor<K::FmT> og;
    og.SetGlobalBuffer((__gm__ K::FmT*)out);

    LocalTensor<K::FmT> fm = TensorAt<TPosition::A1, K::FmT>(0, IMG_ELEMS);
    LocalTensor<K::FmT> l0a = TensorAt<TPosition::A2, K::FmT>(K::L0A_S0_ADDR, K::L0A_SLOT_ELEMS);

    // 直筒拷贝，不做格式转换 —— L1 里的字节和 GM 里逐字节相同。
    GM2L1(fm, ig, 1, IMG_ELEMS * (int)sizeof(K::FmT) / 32, 0, 0);
    PipeBarrier<PIPE_ALL>();

    for (int i = 0; i < NCASE; ++i) {
        L12L0A_LOAD3D(l0a, fm, L1H, L1W, C0P, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1,
                       /*k0*/ 0, /*m0*/ M0[i], /*kExt*/ C0P, /*mExt*/ MEXT[i]);
        PipeBarrier<PIPE_ALL>();
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        std::memcpy((void*)og.GetPhyAddr((size_t)i * L0A_SLOT), (const void*)l0a.GetPhyAddr(),
                    (size_t)L0A_SLOT * sizeof(K::FmT));
#endif
    }
}

// ---------------------------------------------------------------------------
namespace {

// fp16 位型 <-> float。只用得到能精确表示的小整数，所以不必求全。
inline uint16_t F32ToF16(float f)
{
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t sign = (b >> 16) & 0x8000u;
    int exp = (int)((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = b & 0x7FFFFFu;
    if (exp <= 0) {
        return (uint16_t)sign;
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (man >> 13));
}

// 每个位置放一个**唯一可辨认**的整数：ci*4096 + r*16 + (c % 16) 太大，fp16 装不下
// （2048 以上整数不再连续）。改成把整数塞进 fp16 能精确表示的 [-1024, 1024]，
// 并且只要求「不同的 (ci, r, c) 在本次探测覆盖的范围内不重号」。
// 覆盖范围：ci in [0,32)、r in [0,XROWS)=[0,15)、c in [0,WI)=[0,112)。
// 用 ci + 32*(r % 2) + 64*(c % 8) -> [0, 576)，在 fp16 里逐一精确。
// 重号是允许的：只要 4 种假设各自算出的期望不同就够判定，而它们的差别正是在
// (ci, r, c) 上，重号只会降低区分度不会造成误判 —— 下面还会报「有多少位置无法
// 区分」，为 0 就说明这次判定是干净的。
inline float Encode(int ci, int r, int c)
{
    return (float)(ci + 32 * (r % 2) + 64 * (c % 8)) - 288.0f;
}

struct Hyp {
    const char* name;
    bool c1Outer;  // K 序：true = (c1,kh,kw,c0)，false = (kh,kw,c1,c0)
    bool mkInner;  // L0A fractal 内部：true = [m0][k0]，false = [k0][m0]
};

} // namespace

class FusedMultiConv2dMovement : public testing::Test {
protected:
    void SetUp() override { SetKernelMode(KernelMode::AIC_MODE); }
};

TEST_F(FusedMultiConv2dMovement, nz_stride_and_msize_alignment)
{
    using namespace nz_probe;
    AscendC::SetKernelMode(KernelMode::AIC_MODE);

    // L0C 是 NZ：off(m, n) = (n / 16) * NZ_M * 16 + m * 16 + (n % 16)
    std::vector<int32_t> acc((size_t)NZ_M * COUT, 0);
    for (int m = 0; m < NZ_M; ++m) {
        for (int n = 0; n < COUT; ++n) {
            acc[(size_t)(n / 16) * NZ_M * 16 + (size_t)m * 16 + (n % 16)] = (m * COUT + n) % 100 - 50;
        }
    }
    uint8_t* aBuf = (uint8_t*)AscendC::GmAlloc(acc.size() * 4);
    std::vector<uint64_t> scales((size_t)COUT, 0);
    const float one = 1.0f;
    uint32_t oneBits = 0;
    std::memcpy(&oneBits, &one, sizeof(oneBits));
    for (uint64_t& scale : scales) {
        scale = (uint64_t)oneBits | (1ULL << 46);
    }
    uint8_t* sBuf = (uint8_t*)AscendC::GmAlloc(scales.size() * sizeof(uint64_t));
    uint8_t* oBuf = (uint8_t*)AscendC::GmAlloc((size_t)NCASE * SLOT);
    ASSERT_NE(aBuf, nullptr);
    ASSERT_NE(sBuf, nullptr);
    ASSERT_NE(oBuf, nullptr);
    std::memcpy(aBuf, acc.data(), acc.size() * 4);
    std::memcpy(sBuf, scales.data(), scales.size() * sizeof(uint64_t));
    std::memset(oBuf, 0x7F, (size_t)NCASE * SLOT);

    ICPU_RUN_KF(fc2d_probe_nz_stride, 1, aBuf, sBuf, oBuf);

    const char* label[NCASE] = {"对照（全对齐）", "跨距不对齐", "mSize 不对齐"};
    bool ctrlOk = true;
    for (int i = 0; i < NCASE; ++i) {
        const int8_t* mid = (const int8_t*)oBuf + (size_t)i * SLOT;
        long bad = 0;
        long firstBad = -1;
        for (int c1 = 0; c1 < COUT / C0P; ++c1) {
            for (int pos = 0; pos < MSIZE[i]; ++pos) {
                for (int c0 = 0; c0 < C0P; ++c0) {
                    const int n = c1 * C0P + c0;
                    const int32_t a = acc[(size_t)(n / 16) * NZ_M * 16 + (size_t)pos * 16 + (n % 16)];
                    const int8_t want = (int8_t)a; // scale = 1，|a| <= 50，不会饱和
                    const size_t idx = ((size_t)c1 * STRIDE[i] + pos) * C0P + c0;
                    if (mid[idx] != want) {
                        if (firstBad < 0) {
                            firstBad = (long)idx;
                        }
                        ++bad;
                    }
                }
            }
        }
        std::cout << "  [" << i << "] " << label[i] << "  mSize=" << MSIZE[i]
                  << " 跨距=" << STRIDE[i] << "  不一致 " << bad << "/" << (MSIZE[i] * COUT);
        if (bad) {
            std::cout << "  第一个在 " << firstBad;
        }
        std::cout << std::endl;
        if (i == 0) {
            ctrlOk = (bad == 0);
            EXPECT_EQ(bad, 0) << "对照组就错了 —— 探针本身有问题，另外两组的结论不能信";
        }
    }
    if (ctrlOk) {
        std::cout << "  （对照组通过，另外两组的结论才作数）" << std::endl;
    }
    AscendC::GmFree(aBuf);
    AscendC::GmFree(sBuf);
    AscendC::GmFree(oBuf);
}

TEST_F(FusedMultiConv2dMovement, img2col_unaligned_m_start_and_extent)
{
    using namespace align_probe;
    AscendC::SetKernelMode(KernelMode::AIC_MODE);

    std::vector<uint16_t> img(IMG_ELEMS);
    for (int p = 0; p < POS; ++p) {
        for (int c = 0; c < C0P; ++c) {
            // 每个 (位置, 通道) 一个互不相同、fp16 能精确表示的整数。
            img[(size_t)p * C0P + c] = F32ToF16((float)(p * C0P + c + 1));
        }
    }
    uint8_t* iBuf = (uint8_t*)AscendC::GmAlloc(IMG_ELEMS * sizeof(uint16_t));
    uint8_t* oBuf = (uint8_t*)AscendC::GmAlloc((size_t)NCASE * L0A_SLOT * sizeof(uint16_t));
    ASSERT_NE(iBuf, nullptr);
    ASSERT_NE(oBuf, nullptr);
    std::memcpy(iBuf, img.data(), img.size() * sizeof(uint16_t));
    std::memset(oBuf, 0x7F, (size_t)NCASE * L0A_SLOT * sizeof(uint16_t));

    ICPU_RUN_KF(fc2d_probe_m_align, 1, iBuf, oBuf);

    const uint16_t* out = (const uint16_t*)oBuf;
    for (int i = 0; i < NCASE; ++i) {
        const uint16_t* l0a = out + (size_t)i * L0A_SLOT;
        long bad = 0;
        long firstBad = -1;
        for (int m = 0; m < MEXT[i]; ++m) {
            for (int c = 0; c < C0P; ++c) {
                const uint16_t want = img[(size_t)(M0[i] + m) * C0P + c];
                const uint16_t got = l0a[(size_t)m * C0P + c];
                if (got != want) {
                    if (firstBad < 0) {
                        firstBad = (long)m * C0P + c;
                    }
                    ++bad;
                }
            }
        }
        const bool aligned = (M0[i] % 16 == 0) && (MEXT[i] % 16 == 0);
        std::cout << "  mStartPt=" << M0[i] << " mExtension=" << MEXT[i]
                  << (aligned ? "  [都 16 对齐]" : "  [有不对齐的]") << "  不一致 " << bad << "/"
                  << MEXT[i] * C0P << std::endl;
        if (aligned) {
            EXPECT_EQ(bad, 0) << "对齐的这组都错了，说明探针本身有问题，不是对齐的事";
        } else if (bad != 0) {
            std::cout << "    => 第一个不一致在 " << firstBad << "：img2col 在这台机器的模型里"
                      << "**要求** mStartPt / mExtension 16 对齐" << std::endl;
        }
    }
    std::cout << "  注: 这是 CPU 仿真的结论。它和硬件不一定一致 —— 5102 的 CANN 头里"
                 "没有这两条断言（3510 有），\n"
                 "      所以仿真放行不等于真机放行，最终还是要上板确认。"
              << std::endl;
}

TEST_F(FusedMultiConv2dMovement, dn2nz_and_im2col_layout)
{
    const S::Geometry G_ = ProbeGeom();
    const int C1 = G_.p.ci / G_.c0;
    ASSERT_EQ(C1, 2) << "这个 UT 的意义就在 C1 > 1；C1 == 1 时两种 K 序重合，验不出东西";

    // ---- 输入 ----
    const size_t xElems = (size_t)G_.p.ci * G_.p.hi * G_.p.wi;
    std::vector<uint16_t> xh(xElems);
    for (int ci = 0; ci < G_.p.ci; ++ci) {
        for (int r = 0; r < G_.p.hi; ++r) {
            for (int c = 0; c < G_.p.wi; ++c) {
                xh[((size_t)ci * G_.p.hi + r) * G_.p.wi + c] = F32ToF16(Encode(ci, r, c));
            }
        }
    }

    uint8_t* xBuf = (uint8_t*)AscendC::GmAlloc(xElems * sizeof(uint16_t));
    uint8_t* oBuf = (uint8_t*)AscendC::GmAlloc(OUT_ELEMS * sizeof(uint16_t));
    ASSERT_NE(xBuf, nullptr);
    ASSERT_NE(oBuf, nullptr);
    std::memcpy(xBuf, xh.data(), xElems * sizeof(uint16_t));
    std::memset(oBuf, 0x7F, OUT_ELEMS * sizeof(uint16_t)); // 哨兵：没写过就看得出来

    ICPU_RUN_KF(fc2d_probe_im2col, 1, xBuf, oBuf);

    const uint16_t* out = (const uint16_t*)oBuf;
    const uint16_t* l1 = out;
    const uint16_t* l0a = out + L1_DUMP_ELEMS;

    // ---- 1) Dn2Nz：L1 应当是 NC1HWC0 ----
    // fm[c1][pos][c0] = x[(c1*C0+c0)][pos]，pos = r*WI + c，r 从 bRow = 0 起。
    long l1Bad = 0;
    long l1First = -1;
    for (int c1 = 0; c1 < C1; ++c1) {
        for (int pos = 0; pos < G_.xRows * G_.p.wi; ++pos) {
            for (int c0 = 0; c0 < G_.c0; ++c0) {
                const int ci = c1 * G_.c0 + c0;
                const uint16_t want = xh[(size_t)ci * G_.p.hi * G_.p.wi + pos];
                const size_t idx = ((size_t)c1 * G_.xRows * G_.p.wi + pos) * G_.c0 + c0;
                if (l1[idx] != want) {
                    if (l1First < 0) l1First = (long)idx;
                    ++l1Bad;
                }
            }
        }
    }
    std::cout << "[搬运] Dn2Nz -> L1(NC1HWC0): 不符 " << l1Bad << " / " << (size_t)C1 * G_.xRows * G_.p.wi * G_.c0
              << (l1First >= 0 ? ("   首个 @ " + std::to_string(l1First)) : std::string()) << std::endl;

    // ---- 2) im2col：4 种假设各比一遍 ----
    const Hyp hyps[4] = {
        {"K=(c1,kh,kw,c0)  L0A=[m0][k0]", true, true},
        {"K=(c1,kh,kw,c0)  L0A=[k0][m0]", true, false},
        {"K=(kh,kw,c1,c0)  L0A=[m0][k0]", false, true},
        {"K=(kh,kw,c1,c0)  L0A=[k0][m0]", false, false},
    };
    long hit[4] = {0, 0, 0, 0};
    long total = 0;
    long ambiguous = 0;

    for (int g = 0; g < TILES1; ++g) {
        for (int m = 0; m < MPROBE; ++m) {
            const int oh = m / G_.wo1;
            const int ow = m % G_.wo1;
            for (int c0i = 0; c0i < G_.c0; ++c0i) {
                const int k = g * G_.tileK1 + c0i;
                ++total;
                uint16_t seen[4];
                for (int hy = 0; hy < 4; ++hy) {
                    int c1, kh, kw, c0;
                    if (hyps[hy].c1Outer) {
                        c1 = k / (G_.p.kh1 * G_.p.kw1 * G_.c0);
                        const int rem = k % (G_.p.kh1 * G_.p.kw1 * G_.c0);
                        kh = rem / (G_.p.kw1 * G_.c0);
                        kw = (rem / G_.c0) % G_.p.kw1;
                        c0 = k % G_.c0;
                    } else {
                        kh = k / (G_.p.kw1 * C1 * G_.c0);
                        kw = (k / (C1 * G_.c0)) % G_.p.kw1;
                        c1 = (k / G_.c0) % C1;
                        c0 = k % G_.c0;
                    }
                    const int ci = c1 * G_.c0 + c0;
                    const int ih = oh * G_.p.stride1 + kh - 1; // padT = 1
                    const int iw = ow * G_.p.stride1 + kw - G_.p.padH1;
                    uint16_t want = 0;
                    if (ih >= 0 && ih < G_.xRows && iw >= 0 && iw < G_.p.wi) {
                        want = xh[(size_t)ci * G_.p.hi * G_.p.wi + (size_t)ih * G_.p.wi + iw];
                    }
                    seen[hy] = want;

                    const size_t base = (size_t)g * L0A_FRAC_ELEMS;
                    const size_t off = hyps[hy].mkInner
                                           ? ((size_t)(m / 16) * 256 + (size_t)(m % 16) * 16 + c0i)
                                           : ((size_t)(m / 16) * 256 + (size_t)c0i * 16 + (m % 16));
                    if (l0a[base + off] == want) {
                        ++hit[hy];
                    }
                }
                if (seen[0] == seen[1] && seen[1] == seen[2] && seen[2] == seen[3]) {
                    ++ambiguous;
                }
            }
        }
    }

    std::cout << "[搬运] im2col -> L0A: 共比对 " << total << " 个元素，其中 4 种假设无法区分的 " << ambiguous
              << std::endl;
    for (int hy = 0; hy < 4; ++hy) {
        std::printf("         %-34s 命中 %8ld  (%.4f%%)\n", hyps[hy].name, hit[hy], hit[hy] * 100.0 / total);
    }

    AscendC::GmFree(xBuf);
    AscendC::GmFree(oBuf);

    // 这个用例的产出是上面那张表，不设硬判据 —— 它是用来**定位**的，不是用来
    // 守护的。等确定了正确的那一种，再把它变成断言。
    ASSERT_EQ(l1Bad, 0) << "Dn2Nz 就已经不对了，后面的 im2col 结论没有意义";
}

// ===========================================================================
// 探针 2：权重通路 GM --GM2L1--> L1 --L0NZ2NZ--> L0B
//
// L1 是 GM 的平铺拷贝（GM2L1 的 nBurst = 1），L0NZ2NZ 的 srcStride == dstStride
// == mStep，源又是连续的 [k1][n1][16][16]，所以 L0B 应当和 GM 逐字节相同。
// 任何一步错位都会在这里暴露。
//
// 特别盯 w2：它是 55,296 个 half = 110,592 字节 = 3,456 个 32B block，超过
// GM2L1 里 MAX_BLOCKS = 2047 的阈值，走**分段**路径。w1 只有 1,152 个 block，
// 不分段。这条分段是全 fp16 之后才够得着的（int8 时 w2 只有 1,728 个 block），
// 而且是「顺手堵掉的隐患」，从来没有被执行过。
// ===========================================================================
extern "C" __global__ __aicore__ void fc2d_probe_weights(GM_ADDR w1, GM_ADDR w2, GM_ADDR out)
{
    const S::Geometry G_ = ProbeGeom();
    // 必须有：CheckFixpipeParams 会去解全局 TPipe（GetBaseAddr），没有它直接
    // SIGSEGV，而且是在 fork 出来的子进程里挂掉 —— 主进程只看到输出没被写过。
    // 真 kernel 的 FusedMultiConv2dKernel 开头也有这一句。
    TPipe pipe;
    GlobalTensor<K::WtT> w1g;
    w1g.SetGlobalBuffer((__gm__ K::WtT*)w1);
    GlobalTensor<K::WtT> w2g;
    w2g.SetGlobalBuffer((__gm__ K::WtT*)w2);
    GlobalTensor<K::WtT> og;
    og.SetGlobalBuffer((__gm__ K::WtT*)out);

    LocalTensor<K::WtT> w1l1 = TensorAt<TPosition::A1, K::WtT>(G_.w1Addr, G_.w1Elems);
    LocalTensor<K::WtT> w2l1 = TensorAt<TPosition::A1, K::WtT>(G_.w2Addr, G_.w2Elems);
    LocalTensor<K::WtT> l0b = TensorAt<TPosition::B2, K::WtT>(K::L0B_ADDR, G_.l0bElems);

    // 和真 kernel 完全相同的两条调用（w2 那条会走分段）。
    GM2L1(w1l1, w1g, 1, G_.w1Elems * (int)sizeof(K::WtT) / 32, 0, 0);
    GM2L1(w2l1, w2g, 1, G_.w2Elems * (int)sizeof(K::WtT) / 32, 0, 0);
    PipeBarrier<PIPE_ALL>();

#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    size_t off = 0;
    std::memcpy((void*)og.GetPhyAddr(off), (const void*)w1l1.GetPhyAddr(), G_.w1Elems * sizeof(K::WtT));
    off += G_.w1Elems;
    std::memcpy((void*)og.GetPhyAddr(off), (const void*)w2l1.GetPhyAddr(), G_.w2Elems * sizeof(K::WtT));
    off += G_.w2Elems;
#endif

    // conv1：整套权重一次进 L0B
    L0NZ2NZ(l0b, w1l1, G_.p.cout1, G_.k1, G_.p.cout1, G_.k1);
    PipeBarrier<PIPE_ALL>();
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)og.GetPhyAddr(off), (const void*)l0b.GetPhyAddr(), G_.w1Elems * sizeof(K::WtT));
    off += G_.w1Elems;
#endif

    // conv2：按 K 折半，两次进 L0B
    for (int l0bLoadChunkIdx = 0; l0bLoadChunkIdx < G_.l0bChunks2; ++l0bLoadChunkIdx) {
        L0NZ2NZ(l0b, w2l1[l0bLoadChunkIdx * G_.l0bChunkK2 * G_.p.cout2], G_.p.cout2, G_.l0bChunkK2, G_.p.cout2, G_.l0bChunkK2);
        PipeBarrier<PIPE_ALL>();
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        const size_t half2 = (size_t)G_.l0bChunkK2 * G_.p.cout2;
        std::memcpy((void*)og.GetPhyAddr(off), (const void*)l0b.GetPhyAddr(), half2 * sizeof(K::WtT));
        off += half2;
#endif
    }
}

TEST_F(FusedMultiConv2dMovement, weight_path_gm_to_l0b)
{
    const S::Geometry G_ = ProbeGeom();
    const size_t w1Elems = (size_t)G_.w1Elems;
    const size_t w2Elems = (size_t)G_.w2Elems;
    // 布局：w1@L1, w2@L1, w1@L0B, w2上半@L0B, w2下半@L0B
    const size_t outElems = w1Elems + w2Elems + w1Elems + w2Elems;

    std::vector<uint16_t> w1h(w1Elems), w2h(w2Elems);
    // 每个元素放一个唯一可辨的值。fp16 在 [-1024,1024] 内整数逐一精确，所以按
    // 下标取模 2048 再减 1024 —— 相邻元素必不相同，错位一格就能看出来。
    for (size_t i = 0; i < w1Elems; ++i) w1h[i] = F32ToF16((float)((long)(i % 2048) - 1024));
    for (size_t i = 0; i < w2Elems; ++i) w2h[i] = F32ToF16((float)((long)((i * 7 + 3) % 2048) - 1024));

    uint8_t* w1Buf = (uint8_t*)AscendC::GmAlloc(w1Elems * sizeof(uint16_t));
    uint8_t* w2Buf = (uint8_t*)AscendC::GmAlloc(w2Elems * sizeof(uint16_t));
    uint8_t* oBuf = (uint8_t*)AscendC::GmAlloc(outElems * sizeof(uint16_t));
    ASSERT_NE(w1Buf, nullptr);
    ASSERT_NE(w2Buf, nullptr);
    ASSERT_NE(oBuf, nullptr);
    std::memcpy(w1Buf, w1h.data(), w1Elems * sizeof(uint16_t));
    std::memcpy(w2Buf, w2h.data(), w2Elems * sizeof(uint16_t));
    std::memset(oBuf, 0x7F, outElems * sizeof(uint16_t));

    ICPU_RUN_KF(fc2d_probe_weights, 1, w1Buf, w2Buf, oBuf);

    const uint16_t* out = (const uint16_t*)oBuf;
    auto check = [&](const char* what, const uint16_t* got, const uint16_t* want, size_t n) {
        long bad = 0;
        long first = -1;
        for (size_t i = 0; i < n; ++i) {
            if (got[i] != want[i]) {
                if (first < 0) first = (long)i;
                ++bad;
            }
        }
        std::printf("[搬运] %-26s 不符 %8ld / %8zu", what, bad, n);
        if (first >= 0) {
            std::printf("   首个 @ %ld: got 0x%04x want 0x%04x", first, got[first], want[first]);
        }
        std::printf("\n");
        return bad;
    };

    size_t off = 0;
    long bad = 0;
    bad += check("w1 GM->L1 (不分段)", out + off, w1h.data(), w1Elems);
    off += w1Elems;
    bad += check("w2 GM->L1 (走分段)", out + off, w2h.data(), w2Elems);
    off += w2Elems;
    bad += check("w1 L1->L0B", out + off, w1h.data(), w1Elems);
    off += w1Elems;
    bad += check("w2 上半 L1->L0B", out + off, w2h.data(), (size_t)G_.l0bChunkK2 * G_.p.cout2);
    off += (size_t)G_.l0bChunkK2 * G_.p.cout2;
    bad += check("w2 下半 L1->L0B", out + off, w2h.data() + (size_t)G_.l0bChunkK2 * G_.p.cout2,
                 (size_t)G_.l0bChunkK2 * G_.p.cout2);

    std::printf("[搬运] w2 = %zu 个 32B block（阈值 2047，%s）\n", w2Elems * sizeof(uint16_t) / 32,
                (w2Elems * sizeof(uint16_t) / 32) > 2047 ? "走分段" : "不分段");

    AscendC::GmFree(w1Buf);
    AscendC::GmFree(w2Buf);
    AscendC::GmFree(oBuf);
    EXPECT_EQ(bad, 0) << "权重从 GM 到 L0B 的路上被搬错了";
}

// ===========================================================================
// 探针 3：融合点 L0C --fixpipe--> mid(L1) --im2col--> L0A
//
// 这是 A 侧和 B 侧都验干净之后剩下的两段。仿真里 L0C 也是主机内存，所以可以直接
// 把已知的 int32 填进去（不需要 mad），再跑**真实的** L0C2L1_DEQF16 和 conv2 的
// im2col。
//
// 两件事一起验：
//   * fixpipe 的寻址（NZ 的 dstStride = M1）、relu（负数出 -0）、以及反缩放
//     out = acc * 2^-fixShiftVal 到底是不是这么算的；
//   * conv2 的 im2col 在 channelSize = COUT1 = 64（C1 = 4 条 strip）下有没有把
//     strip 间距取对 —— conv1 那次 C1 只有 2，这里翻倍。
//
// L0C 填的值都取成 2^16 的整数倍，反缩放之后落在 [-512, 512) 的整数上，fp16 逐一
// 精确，所以可以逐位比对，不受舍入干扰。
// ===========================================================================
namespace {
constexpr int FX_M = 64;                       // 探测用的 M 子块（16 对齐）
constexpr int FX_SHIFT = 16;                   // = 58 - 42，厂商默认工作点
constexpr int MID_C1 = P_COUT1 / P_C0;         // 4 条 strip
constexpr int FX_L0C_ELEMS = (P_COUT1 / 16) * FX_M * 16;
constexpr int FX_MID_ELEMS = MID_C1 * P_M1 * P_C0;
constexpr int FX_L0A_ELEMS = ((FX_M + 15) / 16 * 16) * P_C0 * 3; // TILE_K2 = 3 个 fractal
constexpr size_t FX_OUT_ELEMS = (size_t)FX_MID_ELEMS + FX_L0A_ELEMS;
} // namespace

extern "C" __global__ __aicore__ void fc2d_probe_fixpipe(GM_ADDR accIn, GM_ADDR out)
{
    const S::Geometry G_ = ProbeGeom();
    // 必须有：CheckFixpipeParams 会去解全局 TPipe（GetBaseAddr），没有它直接
    // SIGSEGV，而且是在 fork 出来的子进程里挂掉 —— 主进程只看到输出没被写过。
    // 真 kernel 的 FusedMultiConv2dKernel 开头也有这一句。
    TPipe pipe;
    GlobalTensor<int32_t> ag;
    ag.SetGlobalBuffer((__gm__ int32_t*)accIn);
    GlobalTensor<K::MidT> og;
    og.SetGlobalBuffer((__gm__ K::MidT*)out);

    LocalTensor<K::MidT> mid = TensorAt<TPosition::A1, K::MidT>(G_.midAddr, G_.midElems);
    LocalTensor<K::AccT> l0c = TensorAt<TPosition::CO1, K::AccT>(K::L0C_ADDR, FX_L0C_ELEMS);
    LocalTensor<K::FmT> l0a = TensorAt<TPosition::A2, K::FmT>(K::L0A_S0_ADDR, K::L0A_SLOT_ELEMS);

#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    // mid 先清零：只写 FX_M 行，其余保持 0，im2col 读到的应当是 0 而不是垃圾。
    std::memset((void*)mid.GetPhyAddr(), 0, (size_t)G_.midElems * sizeof(K::MidT));
    // 直接把已知的累加值搬进 L0C —— 绕开无法仿真的 mad。
    std::memcpy((void*)l0c.GetPhyAddr(), (const void*)ag.GetPhyAddr(0), (size_t)FX_L0C_ELEMS * sizeof(K::AccT));
#endif
    PipeBarrier<PIPE_ALL>();

    // 和真 kernel 的融合点同一条调用（conv1MTileIdx = 0，所以基址偏移是 0）。
    L0C2L1_DEQF16(mid, l0c, FX_M, G_.p.cout1, G_.m1Max, FX_M, (uint8_t)FX_SHIFT, true);
    PipeBarrier<PIPE_ALL>();

#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)og.GetPhyAddr(0), (const void*)mid.GetPhyAddr(), (size_t)FX_MID_ELEMS * sizeof(K::MidT));
#endif

    // conv2 的 im2col：channelSize = COUT1 = 64，C1 = 4 条 strip。
    L12L0A_LOAD3D(l0a, mid, G_.midRows, G_.wo1, G_.p.cout1, S::Kh2(G_.p), S::Kw2(G_.p), G_.p.padH1, G_.p.padH1, 1, 0, G_.p.stride2, G_.p.stride2,
                   1, 1, 0, 0, G_.tileK2, FX_M);
    PipeBarrier<PIPE_ALL>();
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)og.GetPhyAddr(FX_MID_ELEMS), (const void*)l0a.GetPhyAddr(),
                (size_t)FX_L0A_ELEMS * sizeof(K::FmT));
#endif
}

TEST_F(FusedMultiConv2dMovement, fixpipe_to_mid_then_conv2_im2col)
{
    const S::Geometry G_ = ProbeGeom();
    // ---- L0C 内容：NZ [n1][m][16]，值都是 2^16 的整数倍 ----
    std::vector<int32_t> acc(FX_L0C_ELEMS);
    auto accVal = [](int n1, int m, int c0) -> int {
        // 落在 [-512, 512)：fp16 里逐一精确，且 (n1,m,c0) 基本不重号
        return ((n1 * 16 + c0) + (m % 32) * 16) % 1024 - 512;
    };
    for (int n1 = 0; n1 < G_.p.cout1 / 16; ++n1) {
        for (int m = 0; m < FX_M; ++m) {
            for (int c0 = 0; c0 < 16; ++c0) {
                acc[(size_t)(n1 * FX_M + m) * 16 + c0] = accVal(n1, m, c0) << FX_SHIFT;
            }
        }
    }

    uint8_t* aBuf = (uint8_t*)AscendC::GmAlloc((size_t)FX_L0C_ELEMS * sizeof(int32_t));
    uint8_t* oBuf = (uint8_t*)AscendC::GmAlloc(FX_OUT_ELEMS * sizeof(uint16_t));
    ASSERT_NE(aBuf, nullptr);
    ASSERT_NE(oBuf, nullptr);
    std::memcpy(aBuf, acc.data(), (size_t)FX_L0C_ELEMS * sizeof(int32_t));
    std::memset(oBuf, 0x7F, FX_OUT_ELEMS * sizeof(uint16_t));

    ICPU_RUN_KF(fc2d_probe_fixpipe, 1, aBuf, oBuf);

    const uint16_t* out = (const uint16_t*)oBuf;
    const uint16_t* midOut = out;
    const uint16_t* l0aOut = out + FX_MID_ELEMS;

    // ---- 1) fixpipe：mid[n1][pos][c0]，pos 步长 M1；relu 负数出 -0 ----
    // 期望 out = fp16(acc * 2^-16)，也就是上面那个整数本身。
    std::vector<uint16_t> midWant((size_t)FX_MID_ELEMS, 0);
    long fxBad = 0, fxFirst = -1;
    for (int n1 = 0; n1 < MID_C1; ++n1) {
        for (int pos = 0; pos < FX_M; ++pos) {
            for (int c0 = 0; c0 < G_.c0; ++c0) {
                const int v = accVal(n1, pos, c0);
                const uint16_t want = (v > 0) ? F32ToF16((float)v) : (uint16_t)((v < 0) ? 0x8000u : 0x0000u);
                const size_t idx = ((size_t)n1 * G_.m1Max + pos) * G_.c0 + c0;
                midWant[idx] = want;
                if (midOut[idx] != want) {
                    if (fxFirst < 0) fxFirst = (long)idx;
                    ++fxBad;
                }
            }
        }
    }
    std::printf("[搬运] L0C --fixpipe(DEQF16,shift=%d,relu)--> mid(L1): 不符 %ld / %d", FX_SHIFT, fxBad,
                MID_C1 * FX_M * G_.c0);
    if (fxFirst >= 0) {
        std::printf("   首个 @ %ld: got 0x%04x want 0x%04x", fxFirst, midOut[fxFirst], midWant[fxFirst]);
    }
    std::printf("\n");

    // ---- 2) conv2 的 im2col：K 序沿用已验证的 (c1,kh,kw,c0) ----
    // mid 的行内布局：pos = r*WO1 + c，只有 pos < FX_M 被写过，其余为 0。
    auto midAt = [&](int ci, int r, int c) -> uint16_t {
        if (r < 0 || r >= G_.midRows || c < 0 || c >= G_.wo1) return 0;
        const int pos = r * G_.wo1 + c;
        if (pos >= FX_M) return 0; // 只写了前 FX_M 个位置，其余是 memset 的 0
        const int n1 = ci / G_.c0, c0 = ci % G_.c0;
        return midWant[((size_t)n1 * G_.m1Max + pos) * G_.c0 + c0];
    };
    const int MALIGN2 = (FX_M + 15) / 16 * 16;
    long imBad = 0, imFirst = -1, imTotal = 0;
    for (int frac = 0; frac < 3; ++frac) { // TILE_K2 = 3*C0
        for (int m = 0; m < FX_M; ++m) {
            const int oh = m / G_.wo2;
            const int ow = m % G_.wo2;
            for (int c0i = 0; c0i < G_.c0; ++c0i) {
                const int k = frac * G_.c0 + c0i;
                const int c1 = k / (S::Kh2(G_.p) * S::Kw2(G_.p) * G_.c0);
                const int rem = k % (S::Kh2(G_.p) * S::Kw2(G_.p) * G_.c0);
                const int kh = rem / (S::Kw2(G_.p) * G_.c0);
                const int kw = (rem / G_.c0) % S::Kw2(G_.p);
                const int c0 = k % G_.c0;
                const int ci = c1 * G_.c0 + c0;
                const int ih = oh * G_.p.stride2 + kh - 1; // padT = 1
                const int iw = ow * G_.p.stride2 + kw - G_.p.padH1;
                const uint16_t want = midAt(ci, ih, iw);
                const size_t off = (size_t)frac * MALIGN2 * G_.c0 + (size_t)(m / 16) * 256 + (size_t)(m % 16) * 16 + c0i;
                ++imTotal;
                if (l0aOut[off] != want) {
                    if (imFirst < 0) imFirst = (long)off;
                    ++imBad;
                }
            }
        }
    }
    std::printf("[搬运] mid --im2col(C1=%d)--> L0A: 不符 %ld / %ld", MID_C1, imBad, imTotal);
    if (imFirst >= 0) {
        std::printf("   首个 @ %ld: got 0x%04x", imFirst, l0aOut[imFirst]);
    }
    std::printf("\n");

    AscendC::GmFree(aBuf);
    AscendC::GmFree(oBuf);
    EXPECT_EQ(fxBad, 0) << "fixpipe 写 mid 就错了";
    EXPECT_EQ(imBad, 0) << "conv2 的 im2col 读 mid 错了";
}

// ===========================================================================
// 探针 4：最终存回 L0C --fixpipe(COLUMN_MAJOR/NZ2DN)--> GM(NCHW)
//
// 这是整条链上最后一段没验的搬运。上板的表征里最刺眼的一条是：恒等权重下
// c >= 64 的输出通道权重全零、bias 也是 0，acc 只能是 0，设备却给出几千的数值。
// 如果这一段的通道寻址错了，数据就会串到别的通道上 —— 正好是那个样子。
//
// 和 conv2 收尾同一条调用：dstStride 传 HO2*WO2（通道平面），期望
// dst[c * HO2*WO2 + m] = fp16(acc[c][m] * 2^-shift)，relu 负数出 -0。
// ===========================================================================
namespace {
constexpr int GS_M = 64;                 // 探测用的 M 子块
constexpr int GS_N = P_COUT2;             // 96
constexpr int GS_L0C_ELEMS = ((GS_N + 15) / 16) * GS_M * 16;
constexpr size_t GS_OUT_ELEMS = (size_t)GS_N * P_HO2 * P_WO2;
} // namespace

extern "C" __global__ __aicore__ void fc2d_probe_gmstore(GM_ADDR accIn, GM_ADDR out)
{
    const S::Geometry G_ = ProbeGeom();
    TPipe pipe;
    GlobalTensor<int32_t> ag;
    ag.SetGlobalBuffer((__gm__ int32_t*)accIn);
    GlobalTensor<K::OutT> og;
    og.SetGlobalBuffer((__gm__ K::OutT*)out);

    LocalTensor<K::AccT> l0c = TensorAt<TPosition::CO1, K::AccT>(K::L0C_ADDR, GS_L0C_ELEMS);

#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)l0c.GetPhyAddr(), (const void*)ag.GetPhyAddr(0), (size_t)GS_L0C_ELEMS * sizeof(K::AccT));
#endif
    PipeBarrier<PIPE_ALL>();

    // 和 conv2 收尾同一条调用（chunk = 0, q = 0，所以基址偏移是 0）。
    L0C2GM_NZ2DN_DEQF16(og, l0c, GS_M, GS_N, G_.ho2 * G_.wo2, GS_M, (uint8_t)FX_SHIFT, true);
    PipeBarrier<PIPE_ALL>();
}

TEST_F(FusedMultiConv2dMovement, l0c_to_gm_column_major)
{
    const S::Geometry G_ = ProbeGeom();
    std::vector<int32_t> acc(GS_L0C_ELEMS);
    auto accVal = [](int n1, int m, int c0) -> int {
        return ((n1 * 16 + c0) * 7 + m * 3) % 1024 - 512;
    };
    for (int n1 = 0; n1 < (GS_N + 15) / 16; ++n1) {
        for (int m = 0; m < GS_M; ++m) {
            for (int c0 = 0; c0 < 16; ++c0) {
                acc[(size_t)(n1 * GS_M + m) * 16 + c0] = accVal(n1, m, c0) << FX_SHIFT;
            }
        }
    }

    uint8_t* aBuf = (uint8_t*)AscendC::GmAlloc((size_t)GS_L0C_ELEMS * sizeof(int32_t));
    uint8_t* oBuf = (uint8_t*)AscendC::GmAlloc(GS_OUT_ELEMS * sizeof(uint16_t));
    ASSERT_NE(aBuf, nullptr);
    ASSERT_NE(oBuf, nullptr);
    std::memcpy(aBuf, acc.data(), (size_t)GS_L0C_ELEMS * sizeof(int32_t));
    std::memset(oBuf, 0x7F, GS_OUT_ELEMS * sizeof(uint16_t));

    ICPU_RUN_KF(fc2d_probe_gmstore, 1, aBuf, oBuf);

    const uint16_t* out = (const uint16_t*)oBuf;
    long bad = 0, first = -1, sentinel = 0;
    for (int c = 0; c < GS_N; ++c) {
        for (int m = 0; m < GS_M; ++m) {
            const int v = accVal(c / 16, m, c % 16);
            const uint16_t want = (v > 0) ? F32ToF16((float)v) : (uint16_t)((v < 0) ? 0x8000u : 0x0000u);
            const size_t idx = (size_t)c * G_.ho2 * G_.wo2 + m;
            if (out[idx] == 0x7F7Fu) ++sentinel;
            if (out[idx] != want) {
                if (first < 0) first = (long)idx;
                ++bad;
            }
        }
    }
    std::printf("[搬运] L0C --fixpipe(COLUMN_MAJOR,shift=%d,relu)--> GM(NCHW): 不符 %ld / %d   哨兵残留 %ld\n",
                FX_SHIFT, bad, GS_N * GS_M, sentinel);
    if (first >= 0) {
        std::printf("         首个 @ %ld (c%ld m%ld): got 0x%04x\n", first, first / (G_.ho2 * G_.wo2),
                    first % (G_.ho2 * G_.wo2), out[first]);
    }

    AscendC::GmFree(aBuf);
    AscendC::GmFree(oBuf);
    EXPECT_EQ(bad, 0) << "L0C 存回 GM 的通道寻址错了";
}

// ===========================================================================
// 探针 5：mmad 的参数装配
//
// 这几个字段只在设备上生效 —— CPU 仿真里 f162s32 的 mmad 被整条跳过，漏设一个
// 不报任何错。cmatrixSource 就这么漏过一次：默认 false（"C 取自 L0C"），而
// MMAD_BIAS 需要 true（"C 取自 bias table"）。配上 cmatrixInitVal = false，实际
// 下发的是「取自 L0C 且不清零」，bias 从来没进 L0C，每个 M 子块都在上一个子块的
// 残留上累加。上板表现为输出与输入完全不相关，而且这个 UT **执行不到**它。
//
// 所以这里不执行 mmad，只断言参数装配的结果 —— 这是唯一能在本地守住它的办法。
// ===========================================================================
TEST_F(FusedMultiConv2dMovement, mmad_params_assembly)
{
    // MmadParams 的默认值一旦被 CANN 改掉，下面的推理就不成立了，先钉住。
    {
        MmadParams d;
        EXPECT_EQ(d.cmatrixSource, false) << "MmadParams 默认 cmatrixSource 变了，重新审视 MakeMmadParams";
        EXPECT_EQ(d.cmatrixInitVal, true) << "MmadParams 默认 cmatrixInitVal 变了";
        EXPECT_EQ(d.isBias, false);
    }

    // 带 bias 的首条：C 取自 bias table，不清零
    {
        MmadParams p = MakeMmadParams(784, 16, 64, /*cmatrixInitVal*/false, /*cmatrixSource*/true, 42, 0);
        EXPECT_EQ(p.cmatrixSource, true) << "MMAD_BIAS 必须让 C 来自 bias table，否则 bias 进不了 L0C";
        EXPECT_EQ(p.cmatrixInitVal, false) << "带 bias 时不能清零 C";
        EXPECT_EQ(p.m, 784);
        EXPECT_EQ(p.k, 16);
        EXPECT_EQ(p.n, 64);
        EXPECT_EQ(p.fixShiftVal, 42);
    }
    // 后续累加：C 取自 L0C，不清零
    {
        MmadParams p = MakeMmadParams(784, 16, 64, /*cmatrixInitVal*/false, /*cmatrixSource*/false, 42, 0);
        EXPECT_EQ(p.cmatrixSource, false);
        EXPECT_EQ(p.cmatrixInitVal, false);
    }
    // m 向上取到 16 的整数倍
    {
        MmadParams p = MakeMmadParams(17, 16, 64, false, true, 0, 0);
        EXPECT_EQ(p.m, 32);
    }
}

// ===========================================================================
// 探针 6：int8 通路的**数值**。
//
// 这是 fp16 通路做不到的事。CPU 仿真里 f162s32 根本不存在，所以 fp16 的 mmad 被
// 整条跳过；而 int8 的 mad(int32*, int8*, int8*, ...) 有实现，两条 backfill 对
// int8 还都是**数学上精确**的：
//   mad 的 backfill 丢掉 fixShiftVal —— int8 走通用分支，它本来就是 0；
//   copy_cbuf_to_bt 的 backfill 用 convControl = 0 —— bias 是 int32，dst/src
//   同型，本来选的就是 0（kernel_operator_data_copy_intf_impl.h:465）。
//
// 所以下面这些结论对真机同样成立，不是"仿真里凑巧对"。
//
// 这里不用 geometry 的 dtype 别名（那被 DTYPE_X 宏定死成 fp16 了），而是直接用
// 显式的 int8_t/int32_t 驱动那些**模板**包装 —— 同一个 UT 二进制里就能验 int8。
//
// 三件事，都是 fp16 通路至今没验证过的：
//   1. cmatrixInitVal 到底清不清零 L0C
//   2. cmatrixSource = 1 时 bias 有没有真的从 BT 进 L0C   <- a50e136a 那个 bug
//   3. per-channel VREQ8 的缩放语义，以及 NCHW 出口
// ===========================================================================
namespace {
constexpr int Q_M = 32;  // 探测用的 M（16 对齐）
constexpr int Q_K = 32;  // = int8 的 C0，一个 fractal
constexpr int Q_N = 32;  // 输出通道
constexpr int Q_L0C_ELEMS = ((Q_N + 15) / 16) * Q_M * 16;
} // namespace

extern "C" __global__ __aicore__ void fc2d_probe_int8(GM_ADDR aIn, GM_ADDR bIn, GM_ADDR biasIn, GM_ADDR out)
{
    const S::Geometry G_ = ProbeGeom();
    TPipe pipe;
    GlobalTensor<int8_t> ag;
    ag.SetGlobalBuffer((__gm__ int8_t*)aIn);
    GlobalTensor<int8_t> bg;
    bg.SetGlobalBuffer((__gm__ int8_t*)bIn);
    GlobalTensor<int32_t> biasg;
    biasg.SetGlobalBuffer((__gm__ int32_t*)biasIn);
    GlobalTensor<int32_t> og;
    og.SetGlobalBuffer((__gm__ int32_t*)out);

    LocalTensor<int8_t> l0a = TensorAt<TPosition::A2, int8_t>(K::L0A_S0_ADDR, Q_M * Q_K);
    LocalTensor<int8_t> l0b = TensorAt<TPosition::B2, int8_t>(K::L0B_ADDR, Q_K * Q_N);
    LocalTensor<int32_t> l0c = TensorAt<TPosition::CO1, int32_t>(K::L0C_ADDR, Q_L0C_ELEMS);
    LocalTensor<int32_t> biasL1 = TensorAt<TPosition::A1, int32_t>(G_.midAddr, Q_N);
    DBuff<int32_t, TPosition::C2> biasBT;
    biasBT.InitAt(K::BT_S0_ADDR, K::BT_SLOT_ELEMS);

#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)l0a.GetPhyAddr(), (const void*)ag.GetPhyAddr(0), (size_t)Q_M * Q_K);
    std::memcpy((void*)l0b.GetPhyAddr(), (const void*)bg.GetPhyAddr(0), (size_t)Q_K * Q_N);
    std::memcpy((void*)biasL1.GetPhyAddr(), (const void*)biasg.GetPhyAddr(0), (size_t)Q_N * sizeof(int32_t));
    std::memset((void*)l0c.GetPhyAddr(), 0x5A, (size_t)Q_L0C_ELEMS * sizeof(int32_t)); // 脏底：清零了才看得出来
#endif
    PipeBarrier<PIPE_ALL>();

    // (1) cmatrixInitVal = true 必须把 L0C 清零后再累加
    MMAD(l0c, l0a, l0b, (uint16_t)Q_M, (uint16_t)Q_K, (uint16_t)Q_N, /*cmatrixInitVal*/true);
    PipeBarrier<PIPE_ALL>();
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)og.GetPhyAddr(0), (const void*)l0c.GetPhyAddr(), (size_t)Q_L0C_ELEMS * sizeof(int32_t));
#endif

    // (2) cmatrixInitVal = false 必须在原值上继续累加 -> 应当变成 2 倍
    MMAD(l0c, l0a, l0b, (uint16_t)Q_M, (uint16_t)Q_K, (uint16_t)Q_N, /*cmatrixInitVal*/false);
    PipeBarrier<PIPE_ALL>();
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)og.GetPhyAddr(Q_L0C_ELEMS), (const void*)l0c.GetPhyAddr(),
                (size_t)Q_L0C_ELEMS * sizeof(int32_t));
#endif

    // (3) MMAD_BIAS：C 取自 BT，结果应当是 bias + A*B（一次，不是累加在上面）
    L1_TO_BT(biasBT.get(0), biasL1, Q_N, 0);
    PipeBarrier<PIPE_ALL>();
    MMAD_BIAS(l0c, l0a, l0b, biasBT.get(0), (uint16_t)Q_M, (uint16_t)Q_K, (uint16_t)Q_N);
    PipeBarrier<PIPE_ALL>();
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)og.GetPhyAddr(2 * Q_L0C_ELEMS), (const void*)l0c.GetPhyAddr(),
                (size_t)Q_L0C_ELEMS * sizeof(int32_t));
#endif
}

TEST_F(FusedMultiConv2dMovement, int8_mmad_and_bias_semantics)
{
    std::vector<int8_t> ah((size_t)Q_M * Q_K), bh((size_t)Q_K * Q_N);
    std::vector<int32_t> bias((size_t)Q_N);
    for (size_t i = 0; i < ah.size(); ++i) ah[i] = (int8_t)((int)(i * 7 % 61) - 30);
    for (size_t i = 0; i < bh.size(); ++i) bh[i] = (int8_t)((int)(i * 11 % 53) - 26);
    for (int i = 0; i < Q_N; ++i) bias[i] = (i + 1) * 1000 - 16000;

    // 逻辑矩阵取值（期望值从这里算）。
    auto aAt = [&](int m, int k) { return (int)ah[(size_t)m * Q_K + k]; };
    auto bAt = [&](int k, int n) { return (int)bh[(size_t)k * Q_N + n]; };

    // 送进 L0A / L0B 的必须是 **fractal 排布**，不是行主序。int8 下一个 fractal
    // 是 512 字节 = 16 x 32：
    //   L0A  [k1][conv1MPerBand][16 m0][32 k0]
    //   L0B  [k1][n1][16 n0][32 k0]
    // 上一版这里直接把行主序 memcpy 进去，于是期望值和设备算的对不上 —— 但那次
    // 的第 (3) 条和第 (1) 条**内部是自洽的**（got3 - got1 == bias），已经说明
    // bias 从 BT 进 L0C 这条路是通的，对不上的只是我这边的排布假设。
    const int MFRAC = (Q_M + 15) / 16;
    std::vector<int8_t> aFrac((size_t)Q_M * Q_K, 0), bFrac((size_t)Q_K * Q_N, 0);
    for (int m = 0; m < Q_M; ++m) {
        for (int k = 0; k < Q_K; ++k) {
            const size_t off = (size_t)(k / 32) * MFRAC * 512 + (size_t)(m / 16) * 512 + (size_t)(m % 16) * 32 + (k % 32);
            aFrac[off] = ah[(size_t)m * Q_K + k];
        }
    }
    for (int k = 0; k < Q_K; ++k) {
        for (int n = 0; n < Q_N; ++n) {
            const size_t off = (size_t)(k / 32) * ((Q_N + 15) / 16) * 512 + (size_t)(n / 16) * 512 +
                               (size_t)(n % 16) * 32 + (k % 32);
            bFrac[off] = bh[(size_t)k * Q_N + n];
        }
    }

    uint8_t* aBuf = (uint8_t*)AscendC::GmAlloc(ah.size());
    uint8_t* bBuf = (uint8_t*)AscendC::GmAlloc(bh.size());
    uint8_t* biasBuf = (uint8_t*)AscendC::GmAlloc(bias.size() * sizeof(int32_t));
    uint8_t* oBuf = (uint8_t*)AscendC::GmAlloc((size_t)3 * Q_L0C_ELEMS * sizeof(int32_t));
    ASSERT_NE(oBuf, nullptr);
    std::memcpy(aBuf, aFrac.data(), aFrac.size());
    std::memcpy(bBuf, bFrac.data(), bFrac.size());
    std::memcpy(biasBuf, bias.data(), bias.size() * sizeof(int32_t));
    std::memset(oBuf, 0x7F, (size_t)3 * Q_L0C_ELEMS * sizeof(int32_t));

    ICPU_RUN_KF(fc2d_probe_int8, 1, aBuf, bBuf, biasBuf, oBuf);

    const int32_t* out = (const int32_t*)oBuf;
    // L0C 的排布是 NZ [n1][m][16]
    auto l0cAt = [&](const int32_t* base, int m, int n) {
        return base[(size_t)(n / 16) * Q_M * 16 + (size_t)m * 16 + (n % 16)];
    };
    long bad1 = 0, bad2 = 0, bad3 = 0;
    long first1 = -1, first3 = -1;
    for (int m = 0; m < Q_M; ++m) {
        for (int n = 0; n < Q_N; ++n) {
            int64_t acc = 0;
            for (int k = 0; k < Q_K; ++k) acc += (int64_t)aAt(m, k) * bAt(k, n);
            const int32_t g1 = l0cAt(out, m, n);
            const int32_t g2 = l0cAt(out + Q_L0C_ELEMS, m, n);
            const int32_t g3 = l0cAt(out + 2 * Q_L0C_ELEMS, m, n);
            if (g1 != (int32_t)acc) { if (first1 < 0) first1 = m * Q_N + n; ++bad1; }
            if (g2 != (int32_t)(2 * acc)) ++bad2;
            if (g3 != (int32_t)(acc + bias[n])) { if (first3 < 0) first3 = m * Q_N + n; ++bad3; }
        }
    }
    std::printf("[int8] (1) cmatrixInitVal=1 清零后累加: 不符 %ld / %d", bad1, Q_M * Q_N);
    if (first1 >= 0) {
        const int m = (int)first1 / Q_N, n = (int)first1 % Q_N;
        int64_t acc = 0;
        for (int k = 0; k < Q_K; ++k) acc += (int64_t)aAt(m, k) * bAt(k, n);
        std::printf("   首个 m%d n%d: got %d want %lld", m, n, l0cAt(out, m, n), (long long)acc);
    }
    std::printf("\n[int8] (2) cmatrixInitVal=0 继续累加（应为 2 倍）: 不符 %ld / %d\n", bad2, Q_M * Q_N);
    std::printf("[int8] (3) MMAD_BIAS：C 取自 BT（应为 bias + A*B）: 不符 %ld / %d", bad3, Q_M * Q_N);
    if (first3 >= 0) {
        const int m = (int)first3 / Q_N, n = (int)first3 % Q_N;
        int64_t acc = 0;
        for (int k = 0; k < Q_K; ++k) acc += (int64_t)aAt(m, k) * bAt(k, n);
        std::printf("   首个 m%d n%d: got %d want %lld", m, n, l0cAt(out + 2 * Q_L0C_ELEMS, m, n),
                    (long long)(acc + bias[n]));
    }
    std::printf("\n");

    AscendC::GmFree(aBuf);
    AscendC::GmFree(bBuf);
    AscendC::GmFree(biasBuf);
    AscendC::GmFree(oBuf);
    EXPECT_EQ(bad1, 0) << "cmatrixInitVal = 1 没有把 L0C 清零";
    EXPECT_EQ(bad2, 0) << "cmatrixInitVal = 0 没有在原值上累加";
    EXPECT_EQ(bad3, 0) << "MMAD_BIAS 的 bias 没有从 BT 进 L0C —— 这正是 a50e136a 那个 bug 的形态";
}

// ===========================================================================
// 探针 7：int8 通路的出口 —— per-channel VREQ8 + NCHW 排布。
//
// 验两件事：
//   缩放语义   out = saturate_int8( round( acc * scale[channel] ) )
//   排布       COLUMN_MAJOR 写出来是 dst[c][pos]，也就是 NCHW —— 这是新写的
//              L0C2GM_NZ2DN_VREQ8，和 fp16 通路取齐，没有沿用旧版的 NHWC
//
// scale 在 1/32、1/64、1/128、1/256 间逐通道变化，acc 取对应分母的整数倍，
// 这样同时验证通道索引和数值，且不受舍入方向影响；
// 另有一组刻意不整除的，用来看饱和和舍入，但不作硬判据。
// ===========================================================================
namespace {
constexpr int R_M = 64;
constexpr int R_N = 32;
constexpr int R_PLANE = 256; // 每个通道的平面大小（> R_M，剩下的应保持哨兵不变）
constexpr int R_L0C_ELEMS = ((R_N + 15) / 16) * R_M * 16;
} // namespace

extern "C" __global__ __aicore__ void fc2d_probe_req8(GM_ADDR accIn, GM_ADDR out, GM_ADDR scaleBits)
{
    TPipe pipe;
    GlobalTensor<int32_t> ag;
    ag.SetGlobalBuffer((__gm__ int32_t*)accIn);
    GlobalTensor<int8_t> og;
    og.SetGlobalBuffer((__gm__ int8_t*)out);
    GlobalTensor<uint64_t> sg;
    sg.SetGlobalBuffer((__gm__ uint64_t*)scaleBits);

    LocalTensor<int32_t> l0c = TensorAt<TPosition::CO1, int32_t>(K::L0C_ADDR, R_L0C_ELEMS);
    LocalTensor<uint64_t> scale = TensorAt<TPosition::A1, uint64_t>(0, R_N);
    GM2L1PAD(scale, sg, 1, R_N * (int)sizeof(uint64_t), 0, 0);
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)l0c.GetPhyAddr(), (const void*)ag.GetPhyAddr(0), (size_t)R_L0C_ELEMS * sizeof(int32_t));
#endif
    PipeBarrier<PIPE_ALL>();
    L0C2GM_NZ2DN_VREQ8(og, l0c, scale, R_M, R_N, R_PLANE, R_M, /*reluEn*/false);
    PipeBarrier<PIPE_ALL>();
}

TEST_F(FusedMultiConv2dMovement, int8_vreq8_per_channel_and_nchw)
{
    std::vector<uint64_t> scales((size_t)R_N, 0);
    for (int n = 0; n < R_N; ++n) {
        const float scale = 1.0f / (float)(32 << (n % 4));
        uint32_t bits = 0;
        std::memcpy(&bits, &scale, sizeof(bits));
        scales[(size_t)n] = (uint64_t)bits | (1ULL << 46);
    }

    std::vector<int32_t> acc((size_t)R_L0C_ELEMS, 0);
    // L0C 是 NZ [n1][m][16]
    auto accSet = [&](int m, int n, int32_t v) {
        acc[(size_t)(n / 16) * R_M * 16 + (size_t)m * 16 + (n % 16)] = v;
    };
    auto want = [&](int m, int n) -> int {
        const int factor = 32 << (n % 4);
        // 前一半取对应分母的整数倍；后一半刻意不整除，只观察不判死。
        const int q = (m * R_N + n) % 251 - 125;
        return (m < R_M / 2) ? q * factor : q * factor + 17;
    };
    for (int m = 0; m < R_M; ++m) {
        for (int n = 0; n < R_N; ++n) accSet(m, n, want(m, n));
    }

    uint8_t* aBuf = (uint8_t*)AscendC::GmAlloc((size_t)R_L0C_ELEMS * sizeof(int32_t));
    uint8_t* oBuf = (uint8_t*)AscendC::GmAlloc((size_t)R_N * R_PLANE);
    uint8_t* sBuf = (uint8_t*)AscendC::GmAlloc(scales.size() * sizeof(uint64_t));
    ASSERT_NE(oBuf, nullptr);
    std::memcpy(aBuf, acc.data(), (size_t)R_L0C_ELEMS * sizeof(int32_t));
    std::memcpy(sBuf, scales.data(), scales.size() * sizeof(uint64_t));
    std::memset(oBuf, 0x7F, (size_t)R_N * R_PLANE);

    ICPU_RUN_KF(fc2d_probe_req8, 1, aBuf, oBuf, sBuf);

    const int8_t* out = (const int8_t*)oBuf;
    long badExact = 0, firstBad = -1, touchedBeyond = 0;
    long roundOff = 0;
    for (int c = 0; c < R_N; ++c) {
        for (int m = 0; m < R_M; ++m) {
            const int a = want(m, c);
            const int factor = 32 << (c % 4);
            int ref = a / factor; // 前一半精确
            if (ref > 127) ref = 127;
            if (ref < -128) ref = -128;
            const int got = (int)out[(size_t)c * R_PLANE + m];
            if (m < R_M / 2) {
                if (got != ref) { if (firstBad < 0) firstBad = c * R_PLANE + m; ++badExact; }
            } else if (got != ref) {
                ++roundOff; // 不整除的那一半，只统计
            }
        }
        // 平面里 m >= R_M 的部分不该被碰过
        for (int i = R_M; i < R_PLANE; ++i) {
            if ((uint8_t)out[(size_t)c * R_PLANE + i] != 0x7F) ++touchedBeyond;
        }
    }
    std::printf("[int8] VREQ8 per-channel，精确的那一半: 不符 %ld / %d", badExact, R_N * R_M / 2);
    if (firstBad >= 0) {
        const int c = (int)(firstBad / R_PLANE), m = (int)(firstBad % R_PLANE);
        std::printf("   首个 c%d m%d: got %d want %d", c, m, (int)out[firstBad],
                    want(m, c) / (32 << (c % 4)));
    }
    std::printf("\n[int8] VREQ8 排布 NCHW：平面内 m >= %d 的位置被写过 %ld 个（应为 0）\n", R_M,
                touchedBeyond);
    std::printf("[int8] 不整除的那一半与截断模型不同的有 %ld / %d 个（只观察，舍入方向未判定）\n",
                roundOff, R_N * R_M / 2);

    AscendC::GmFree(aBuf);
    AscendC::GmFree(oBuf);
    AscendC::GmFree(sBuf);
    EXPECT_EQ(badExact, 0) << "VREQ8 的逐通道缩放语义和 out = acc * scale[channel] 对不上";
    EXPECT_EQ(touchedBeyond, 0) << "COLUMN_MAJOR 的通道行距不对 —— 写出界了，排布不是 NCHW";
}

extern "C" __global__ __aicore__ void fc2d_probe_vreq8_l1(GM_ADDR accIn, GM_ADDR scaleIn, GM_ADDR out)
{
    TPipe pipe;
    GlobalTensor<int32_t> ag;
    ag.SetGlobalBuffer((__gm__ int32_t*)accIn);
    GlobalTensor<uint64_t> sg;
    sg.SetGlobalBuffer((__gm__ uint64_t*)scaleIn);
    GlobalTensor<int8_t> og;
    og.SetGlobalBuffer((__gm__ int8_t*)out);

    LocalTensor<uint64_t> scale = TensorAt<TPosition::A1, uint64_t>(0, R_N);
    LocalTensor<int8_t> mid = TensorAt<TPosition::A1, int8_t>(512, R_M * R_N);
    LocalTensor<int32_t> l0c = TensorAt<TPosition::CO1, int32_t>(K::L0C_ADDR, R_L0C_ELEMS);
    GM2L1PAD(scale, sg, 1, R_N * (int)sizeof(uint64_t), 0, 0);
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)l0c.GetPhyAddr(), (const void*)ag.GetPhyAddr(0),
                (size_t)R_L0C_ELEMS * sizeof(int32_t));
#endif
    PipeBarrier<PIPE_ALL>();
    L0C2L1_VREQ8(mid, l0c, scale, R_M, R_N, R_M, R_M,
                  /*reluEn*/false, /*unitFlag*/0, /*nzStride*/R_M);
    PipeBarrier<PIPE_ALL>();
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)og.GetPhyAddr(0), (const void*)mid.GetPhyAddr(), (size_t)R_M * R_N);
#endif
}

TEST_F(FusedMultiConv2dMovement, per_channel_vreq8_to_l1_nz)
{
    std::vector<int32_t> acc((size_t)R_L0C_ELEMS, 0);
    std::vector<uint64_t> scales((size_t)R_N, 0);
    std::vector<int8_t> want((size_t)R_M * R_N, 0);
    for (int n = 0; n < R_N; ++n) {
        const int factor = 32 << (n % 4);
        const float scale = 1.0f / (float)factor;
        uint32_t bits = 0;
        std::memcpy(&bits, &scale, sizeof(bits));
        scales[(size_t)n] = (uint64_t)bits | (1ULL << 46); // signed int8 saturation
        for (int m = 0; m < R_M; ++m) {
            const int q = (m * R_N + n) % 127 - 63;
            const size_t nz = (size_t)(n / 32) * R_M * 32 + (size_t)m * 32 + (n % 32);
            acc[(size_t)(n / 16) * R_M * 16 + (size_t)m * 16 + (n % 16)] = q * factor;
            want[nz] = (int8_t)q;
        }
    }

    uint8_t* aBuf = (uint8_t*)AscendC::GmAlloc(acc.size() * sizeof(int32_t));
    uint8_t* sBuf = (uint8_t*)AscendC::GmAlloc(scales.size() * sizeof(uint64_t));
    uint8_t* oBuf = (uint8_t*)AscendC::GmAlloc(want.size());
    ASSERT_NE(aBuf, nullptr);
    ASSERT_NE(sBuf, nullptr);
    ASSERT_NE(oBuf, nullptr);
    std::memcpy(aBuf, acc.data(), acc.size() * sizeof(int32_t));
    std::memcpy(sBuf, scales.data(), scales.size() * sizeof(uint64_t));
    std::memset(oBuf, 0x7F, want.size());

    ICPU_RUN_KF(fc2d_probe_vreq8_l1, 1, aBuf, sBuf, oBuf);
    size_t mismatches = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        if ((int8_t)oBuf[i] != want[i]) {
            ++mismatches;
        }
    }
    AscendC::GmFree(aBuf);
    AscendC::GmFree(sBuf);
    AscendC::GmFree(oBuf);
    EXPECT_EQ(mismatches, 0U) << "per-channel VREQ8 scale or NZ stride is incorrect";
}

// ===========================================================================
// 探针 9：VREQ8 的乘法做在 **fp32** 上，两次舍入都是 round-half-to-even。
//
// 这一条不验搬运，验的是**数值语义**，但它必须和搬运探针放在一起 —— 它钉住的是
// golden 的 Req8 该怎么写，而写错的表现是「某个形状的五十多万个 mid 元素里有
// 2 个差 1」。那种失败从主 UT 的输出里根本认不出来是舍入问题。
//
// 分家的条件很窄：精确积落在 .5 边界旁边约 2^-18 的地方，fp32 的乘法先把它舍到
// 正好 .5，整数舍入于是只看「哪边是偶数」—— 方向和精确积原来偏哪边无关。这就是
// **双重舍入**。两个方向都取到，所以这条探针同时排除另外两个假设：
//   * 「精确积 + round-half-to-even」（旧 golden 用 double 就是这个）
//   * 「fp32 积 + 远离零」（它在 66.5 上给 67、在 -231.5 上也给 -232）
//
// 判据是硬的：模型给的必须**逐个**等于 fp32 那一列，而且 fp32 与 double 两列
// 必须真的有分歧 —— 否则这条探针什么都没验，只是看着绿。
// ===========================================================================
namespace {
constexpr int RQ_M = 32;                              // 32 个位置
constexpr int RQ_N = 32;                              // 正好一个 int8 的 C0 strip
constexpr int RQ_L0C_ELEMS = ((RQ_N + 15) / 16) * RQ_M * 16;
// 0x3AB64000 = 729 * 2^-19。这不是随手挑的：它就是 "1x1 超宽 c1=64" 那条形状的
// golden 给 conv1 算出来的 scale1（127 / max|acc1|，再按硬件丢掉低 13 位尾数）。
constexpr uint32_t RQ_SCALE_BITS = 0x3AB64000u;

// 探针值。前四个是这个 scale 下 |acc| <= 320000 里**全部**的分歧点（穷举出来的），
// 正负各两个；其余是普通的非边界值，用来确认一般情形两列本来就一致。
constexpr int32_t RQ_ACC[] = {
    47826, -47826, 166492, -166492,
    0, 1, -1, 719, -719, 47825, 47827, -166491, 166493,
    12345, -54321, 91000, -91000, 250000, -250000, 319999, -319999,
    7, 100, -100, 3333, -3333, 65536, -65536, 262143, -262143, 131072, -131072,
};
constexpr int RQ_ACC_N = (int)(sizeof(RQ_ACC) / sizeof(RQ_ACC[0]));

float RqScale()
{
    float f = 0.0f;
    std::memcpy(&f, &RQ_SCALE_BITS, sizeof(f));
    return f;
}

// 硬件模型：int32 -> fp32 -> fp32 乘 -> round-half-to-even -> 饱和。
int RqWantFp32(int32_t acc)
{
    const float v = (float)acc * RqScale();
    float r = std::nearbyintf(v);
    if (r > 127.0f) r = 127.0f;
    if (r < -128.0f) r = -128.0f;
    return (int)r;
}

// 旧 golden 的模型：乘法在 double 上做，精确积不被先舍一次。
int RqWantDouble(int32_t acc)
{
    const double v = (double)acc * (double)RqScale();
    double r = std::nearbyint(v);
    if (r > 127.0) r = 127.0;
    if (r < -128.0) r = -128.0;
    return (int)r;
}
} // namespace

extern "C" __global__ __aicore__ void fc2d_probe_req8_rounding(GM_ADDR accIn, GM_ADDR scaleIn,
                                                               GM_ADDR out)
{
    TPipe pipe;
    GlobalTensor<int32_t> ag;
    ag.SetGlobalBuffer((__gm__ int32_t*)accIn);
    GlobalTensor<uint64_t> sg;
    sg.SetGlobalBuffer((__gm__ uint64_t*)scaleIn);
    GlobalTensor<int8_t> og;
    og.SetGlobalBuffer((__gm__ int8_t*)out);

    LocalTensor<uint64_t> scale = TensorAt<TPosition::A1, uint64_t>(0, RQ_N);
    LocalTensor<int8_t> mid = TensorAt<TPosition::A1, int8_t>(512, RQ_M * RQ_N);
    LocalTensor<int32_t> l0c = TensorAt<TPosition::CO1, int32_t>(K::L0C_ADDR, RQ_L0C_ELEMS);
    GM2L1PAD(scale, sg, 1, RQ_N * (int)sizeof(uint64_t), 0, 0);
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)l0c.GetPhyAddr(), (const void*)ag.GetPhyAddr(0),
                (size_t)RQ_L0C_ELEMS * sizeof(int32_t));
#endif
    PipeBarrier<PIPE_ALL>();
    // 和融合点用的是**同一条**出口：L0C -> L1 的 NZ VREQ8，reluEn 关掉，这样正负
    // 两个方向都能看见（relu 开着的话负数一律被压成 0，分歧就看不出来了）。
    L0C2L1_VREQ8(mid, l0c, scale, RQ_M, RQ_N, RQ_M, RQ_M,
                 /*reluEn*/false, /*unitFlag*/0, /*nzStride*/RQ_M);
    PipeBarrier<PIPE_ALL>();
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    std::memcpy((void*)og.GetPhyAddr(0), (const void*)mid.GetPhyAddr(), (size_t)RQ_M * RQ_N);
#endif
}

TEST_F(FusedMultiConv2dMovement, vreq8_rounds_in_fp32)
{
    const float scale = RqScale();
    std::vector<uint64_t> scales((size_t)RQ_N, (uint64_t)RQ_SCALE_BITS | (1ULL << 46));
    std::vector<int32_t> acc((size_t)RQ_L0C_ELEMS, 0);
    // 每个 (位置, 通道) 一个探针值，两维错开取模 —— 同一个 acc 于是落在不同的
    // 通道和不同的 m 上，「通道索引取错」这类错误不会和舍入混在一起。
    auto pick = [](int m, int n) { return RQ_ACC[(m * 7 + n) % RQ_ACC_N]; };
    for (int m = 0; m < RQ_M; ++m) {
        for (int n = 0; n < RQ_N; ++n) {
            acc[(size_t)(n / 16) * RQ_M * 16 + (size_t)m * 16 + (n % 16)] = pick(m, n);
        }
    }

    uint8_t* aBuf = (uint8_t*)AscendC::GmAlloc(acc.size() * sizeof(int32_t));
    uint8_t* sBuf = (uint8_t*)AscendC::GmAlloc(scales.size() * sizeof(uint64_t));
    uint8_t* oBuf = (uint8_t*)AscendC::GmAlloc((size_t)RQ_M * RQ_N);
    ASSERT_NE(aBuf, nullptr);
    ASSERT_NE(sBuf, nullptr);
    ASSERT_NE(oBuf, nullptr);
    std::memcpy(aBuf, acc.data(), acc.size() * sizeof(int32_t));
    std::memcpy(sBuf, scales.data(), scales.size() * sizeof(uint64_t));
    std::memset(oBuf, 0x7F, (size_t)RQ_M * RQ_N);

    ICPU_RUN_KF(fc2d_probe_req8_rounding, 1, aBuf, sBuf, oBuf);

    const int8_t* got = (const int8_t*)oBuf;
    long badFp32 = 0, badDouble = 0, split = 0;
    int32_t firstBadAcc = 0;
    int firstGot = 0, firstWant = 0;
    for (int m = 0; m < RQ_M; ++m) {
        for (int n = 0; n < RQ_N; ++n) {
            const int32_t a = pick(m, n);
            const int wf = RqWantFp32(a);
            const int wd = RqWantDouble(a);
            const size_t nz = (size_t)(n / 32) * RQ_M * 32 + (size_t)m * 32 + (n % 32);
            const int g = (int)got[nz];
            if (wf != wd) {
                ++split;
            }
            if (g != wf) {
                if (badFp32 == 0) {
                    firstBadAcc = a;
                    firstGot = g;
                    firstWant = wf;
                }
                ++badFp32;
            }
            if (g != wd) {
                ++badDouble;
            }
        }
    }
    std::printf("[req8] scale=0x%08X (=729*2^-19)  %d 个格子里 fp32/double 两列有 %ld 个分歧\n",
                RQ_SCALE_BITS, RQ_M * RQ_N, split);
    std::printf("[req8] 与 fp32 模型不符 %ld 个，与 double 模型不符 %ld 个\n", badFp32, badDouble);
    if (badFp32 != 0) {
        std::printf("[req8] 首个不符：acc=%d got %d want(fp32) %d\n", firstBadAcc, firstGot,
                    firstWant);
    }

    AscendC::GmFree(aBuf);
    AscendC::GmFree(sBuf);
    AscendC::GmFree(oBuf);

    ASSERT_GT(split, 0) << "探针值没有覆盖任何 fp32/double 分歧点 —— 这条用例什么都没验";
    EXPECT_EQ(badFp32, 0) << "VREQ8 的舍入不是「fp32 积 + round-half-to-even」";
    EXPECT_EQ(badDouble, split) << "VREQ8 在分歧点上和 double 模型一致 —— 那 golden 不该改，"
                                   "重新判定这个舍入模型";
}

// ===========================================================================
// 上面那些 P_ 前缀的编译期常量必须和 ProbeGeom() 算出来的一致。
//
// 形状改成运行期之后，探针里既有编译期常量（缓冲大小、strip 数，语言上必须是
// 编译期的）又有从共用头现算的量。这两套一旦分家，探针就会在错误的偏移上比对，
// 而那种失败长得像「搬运坏了」，最难判定。这个用例把它们逐条钉住。
// ===========================================================================
TEST_F(FusedMultiConv2dMovement, probe_constants_match_geometry)
{
    const S::Geometry G = ProbeGeom();
    ASSERT_EQ(S::DeriveWithHb(ProbeParams(), 6, 512 * 1024, const_cast<S::Geometry&>(G)), S::RJ_OK)
        << "探针挑的这组形状必须成立";
    EXPECT_EQ(G.p.ci, P_CI);
    EXPECT_EQ(G.p.hi, P_HI);
    EXPECT_EQ(G.p.wi, P_WI);
    EXPECT_EQ(G.p.cout1, P_COUT1);
    EXPECT_EQ(G.p.cout2, P_COUT2);
    EXPECT_EQ(G.c0, P_C0);
    EXPECT_EQ(G.wo1, P_WO1);
    EXPECT_EQ(G.wo2, P_WO2);
    EXPECT_EQ(G.ho2, P_HO2);
    EXPECT_EQ(G.k1, P_K1);
    EXPECT_EQ(G.tileK1, P_TILE_K1);
    EXPECT_EQ(G.tileK2, P_TILE_K2);
    EXPECT_EQ(G.midRows, P_MID_ROWS);
    EXPECT_EQ(G.xRows, P_XROWS);
    EXPECT_EQ(G.m1Max, P_M1);
    EXPECT_EQ(G.fmElems, P_FM_ELEMS);
    // 两层的权重都按 K 折段。geom13 起段的预算是**半个** L0B（腾出第二个槽让
    // L1->L0B 能和 mmad 重叠），所以段数比 geom12 翻了一倍、段长减半：
    //   conv1  1 段 -> 2 段     conv2  2 段(288) -> 4 段(144)
    // 总字节不变，探针 weight_path_gm_to_l0b 数的搬运量因此也不变。
    EXPECT_EQ(G.l0bChunks1, 2);
    EXPECT_EQ(G.l0bChunks2, 4);
    EXPECT_EQ(G.l0bChunkK2, 144);
    EXPECT_EQ(G.l0bPP1, 1);
    EXPECT_EQ(G.l0bPP2, 1);
    // 槽间距 = 一段的元素数。ping-pong 时必须 > 0，否则两个槽号会落到同一块，
    // 「灌下一段」直接踩掉「正在算的这一段」—— 数值会错但不一定错到测出来。
    EXPECT_EQ(G.l0bSlot1Elems, S::Align(G.p.cout1, 16) * G.l0bChunkK1);
    EXPECT_EQ(G.l0bSlot2Elems, S::Align(G.p.cout2, 16) * G.l0bChunkK2);
}
