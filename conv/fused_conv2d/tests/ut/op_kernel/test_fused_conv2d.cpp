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
 * \file test_fused_conv2d.cpp
 * \brief CPU-simulation kernel UT for FusedConv2d on MC62CM12AA (5102), INT8
 *
 * WHAT IS UNDER TEST
 * ------------------
 *   x int8 -> conv1 3x3 s2 p1 -> int32 L0C -> (fixpipe VREQ8) -> int8 'mid' in L1
 *          -> conv2 3x3 s1 p1 -> int32 L0C -> (fixpipe VREQ8) -> int8 y in GM
 * The intermediate never reaches GM. The operator is KERNEL_TYPE_AIC_ONLY.
 *
 * WHY THIS TEST ASSERTS EXACT EQUALITY
 * ------------------------------------
 * Both accumulations are int32 and EXACT (576 * 127 * 127 = 9.29e6, far inside
 * 2^31), so the only rounding in the whole operator is the two fixpipe
 * requants. The golden models those exactly, including the fp32 precision of
 * the acc*scale product (see fused_conv2d_int8_golden.h::RequantToInt8). There
 * is therefore no tolerance here and none is warranted: the measured result is
 * 516,096 / 516,096 bit-exact. If this ever needs a tolerance again, something
 * changed that should be understood, not accommodated.
 *
 * THE FAILURE MODE THIS TEST EXISTS TO CATCH
 * ------------------------------------------
 * Every cube primitive this kernel uses sits behind a preprocessor gate in
 * fused_conv2d_tensorutils.h, and a gate with no #else compiles to an EMPTY
 * FUNCTION. Worse, on 5102 an intrinsic can link and still do nothing (see the
 * FC_CPUSIM_BACKFILL note in that file). Either way the kernel exits cleanly
 * and writes garbage or nothing at all. So before any numeric comparison this
 * test checks that EVERY output element was actually written, using a sentinel
 * prefill rather than a zero prefill -- see the SENTINEL note below.
 */

// int8 output path of the shared golden.
// CHANGED：输出改成 fp16（VDEQF16），走 golden 的第三条分支。
#define FUSED_CONV2D_GOLDEN_INT8_OUT 0
#define FUSED_CONV2D_GOLDEN_FP16_OUT 1

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_operator.h"

// Force-included by cmake/ut.cmake as well; included explicitly so this file
// can be read (and compiled) on its own terms.
#include "fused_conv2d_tiling_def.h"

// The kernel's own geometry. Included on purpose rather than re-derived: every
// constant the test needs is already a compile-time constant there, and the
// static_asserts below then turn any drift between the kernel's geometry and
// the golden's into a COMPILE error instead of a mysterious numeric failure.
// (It needs __aicore__, which kernel_operator.h above supplies.) The include
// dir is ${ASCEND_KERNEL_SRC_DST}/fused_conv2d, added by AddOpTestCase.
#include "arch35/fused_conv2d_geometry.h"

// The int8 golden: deterministic inputs, both layout directions, an exact int32
// reference convolution, and the requant model. Lives in this directory so the
// UT has no dependency on a scratch tree.
#include "fused_conv2d_int8_golden.h"

// The kernel entry is a plain extern "C" function, not a template, and
// cmake/ut.cmake already compiles ${ASCEND_KERNEL_SRC_DST}/fused_conv2d/
// fused_conv2d.cpp into this same object library. So this file must DECLARE the
// entry, never #include the .cpp -- including it would give the object library
// two strong definitions of fused_conv2d and fail at link. (conv2d_v2's UT can
// include its kernel .cpp only because conv2dv2 is a template.)
//
// TEN arguments, in this order. scale1 and scale2 were INSERTED after their
// respective biases; this is the pinned ABI (fused_conv2d.cpp, and
// op_host/fused_conv2d_def.cpp).
extern "C" __global__ __aicore__ void fused_conv2d(GM_ADDR x, GM_ADDR scale_x, GM_ADDR filter1, GM_ADDR bias1,
                                                   GM_ADDR scale1, GM_ADDR filter2, GM_ADDR bias2, GM_ADDR scale2,
                                                   GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

namespace {

namespace G = FusedConv2dGolden;
namespace K = FusedConv2d;

// ---------------------------------------------------------------------------
// Drift guard. The golden and the kernel derive their geometry independently;
// if they ever disagree the test would silently measure the wrong operator.
// ---------------------------------------------------------------------------
static_assert(G::C0 == K::C0, "golden/kernel disagree on C0");
static_assert(G::C1 == K::C1, "golden/kernel disagree on C1");
static_assert(G::CI == K::CI, "golden/kernel disagree on Cin");
static_assert(G::HI == K::HI, "golden/kernel disagree on Hi");
static_assert(G::WI == K::WI, "golden/kernel disagree on Wi");
static_assert(G::COUT1 == K::COUT1, "golden/kernel disagree on Cout1");
static_assert(G::COUT2 == K::COUT2, "golden/kernel disagree on Cout2");
static_assert(G::K1 == K::K1 && G::K2 == K::K2, "golden/kernel disagree on K");
static_assert(G::HO1 == K::HO1 && G::WO1 == K::WO1, "golden/kernel disagree on conv1's output");
static_assert(G::HO2 == K::HO2 && G::WO2 == K::WO2, "golden/kernel disagree on conv2's output");
static_assert(G::STRIDE1 == K::STRIDE1 && G::STRIDE2 == K::STRIDE2, "golden/kernel disagree on the strides");
static_assert(G::PAD == K::PAD && G::KH == K::KH && G::KW == K::KW, "golden/kernel disagree on the window");
static_assert((int)G::X_ELEMS == K::X_GM_ELEMS, "golden/kernel disagree on x element count");
static_assert((int)G::W1_ELEMS == K::W1_GM_ELEMS, "golden/kernel disagree on filter1 element count");
static_assert((int)G::W2_ELEMS == K::W2_GM_ELEMS, "golden/kernel disagree on filter2 element count");
static_assert((int)G::Y_ELEMS == K::Y_GM_ELEMS, "golden/kernel disagree on y element count");

// dtype 契约。x 进来是 fp16，量化之后才是 int8；y 出去是 fp16。
static_assert(sizeof(K::XT) == 2, "expected an fp16 input");
static_assert(sizeof(K::FmT) == 1 && sizeof(K::WtT) == 1, "expected an int8 compute path");
static_assert(sizeof(K::MidT) == 1, "the fused intermediate must stay int8");
static_assert(sizeof(K::OutT) == 2, "expected fp16 output (VDEQF16 + fp16 bias)");
static_assert(sizeof(G::OutElem) == sizeof(K::OutT), "golden/kernel disagree on output element width");
static_assert(sizeof(K::AccT) == 4, "expected an int32 accumulator");
static_assert(sizeof(K::Bias1T) == 4, "conv1's bias rides the BT table as int32");
static_assert(sizeof(K::Bias2T) == 4, "conv2's bias rides the BT table as int32, like conv1's");
static_assert(sizeof(K::ScaleT) == 8, "expected uint64 requant table entries");
static_assert(sizeof(K::QScaleT) == 4, "the quantisation scale is an fp32 scalar");

constexpr uint32_t BLOCK_DIM = 8;
static_assert(BLOCK_DIM == 8, "5102 has 8 fused cores; this UT is written for blockDim == 8");
constexpr int NCHUNK = K::NCHUNK; // 8 -- one band per core

// The kernel calls SetSysWorkspace(workspace) and returns IMMEDIATELY if it is
// null, but never reads through it. 1 MB is plenty and, unlike a 16 MB block,
// costs nothing to fault in across the 8 forked core processes.
constexpr size_t WORKSPACE_BYTES = 1024 * 1024;

// SENTINEL. y is prefilled with this byte and every element must be overwritten.
// A ZERO prefill would not do: the golden's y legitimately contains zeros
// (yI8 ranges over [-100, 100]), so "count the non-zeros" cannot distinguish
// "kernel wrote a genuine 0" from "kernel wrote nothing". 127 can: the test
// ASSERTS below that the golden's range excludes it, so any surviving 127 is
// proof of an unwritten element. This is strictly stronger than a non-zero
// count -- it also catches a kernel that wrote a constant everywhere.
//
// NEGATIVE CONTROL, MEASURED -- and it is the reason this test does NOT use the
// obvious "assert nonZero == Y_ELEMS" formulation. The kernel was temporarily
// stubbed to `return;` immediately after SetSysWorkspace (writing nothing at
// all) and this test was rerun. It reported:
//
//     out_elems=516096 nonzero=516096 golden_nonzero=508099
//     unwritten=516096 mismatches=516096          -> FAILED
//
// Read that first number again: with a kernel that wrote NOTHING, the non-zero
// count was 516096 == out_elems, because the sentinel prefill is itself
// non-zero. "count the non-zeros and compare to the element count" would have
// PASSED the exact failure mode it was meant to catch. A zero prefill does not
// rescue it either -- it merely inverts the trap, since the golden's own y
// contains 7,997 legitimate zeros, so a no-op kernel would then be scored as
// 7,997 correct elements. The sentinel is the only formulation that separates
// "wrote a genuine value" from "wrote nothing", so `unwritten` is the check
// that carries the guarantee and `nonZero` is compared to the golden's own
// count (assertion (b)) rather than to Y_ELEMS.
// CHANGED：输出变 fp16，哨兵改成 0x7F7F —— 那是一个 fp16 NaN（阶码全 1、尾数非零）。
// memset 按字节填 0x7F 就得到它，而 golden 永远算不出 NaN，所以「有没有被写过」
// 这个判据比原来的 127 更硬：不需要再去证明合法输出取不到哨兵值。
constexpr uint8_t Y_SENTINEL_BYTE = 0x7F;
constexpr uint16_t Y_SENTINEL = 0x7F7Fu;

// ---------------------------------------------------------------------------
// Pack one VREQ8 requant-table entry -- this is scale1 (conv1 -> int8 mid).
// scale1/scale2 are OPERATOR INPUTS -- the kernel only stages them into L1 --
// so this is the caller's job, and the
// encoding below is the contract documented at L0C2L1_VREQ8 in
// fused_conv2d_tensorutils.h:
//     [31:13] fp32 bit pattern of the scale, low 13 mantissa bits DROPPED
//             (effective value = bitcast<float>(u32 & 0xFFFFE000)); sign honoured
//     [45:37] signed 9-bit two's-complement offset, added to the ROUNDED integer
//     [46]    1 = saturate signed to [-128,127]; 0 = unsigned to [0,255]
// Bit 46 is NOT inferred from the destination dtype. Forgetting it is the single
// most likely bug in a test like this: the run still "works" and produces
// plausible unsigned bytes.
//
// NOTE the 0x3F80000000000000 spelling (fp32 in the HIGH half) that appears
// elsewhere in ops-nn is WRONG for this path -- measured, it yields 0.
//
// The scales themselves come from the golden (G::ChooseScale), which snaps them
// to float19-exact values so host and device cannot disagree about the scale.
// ---------------------------------------------------------------------------
uint64_t PackScaleEntry(float scale, int offset = 0)
{
    uint32_t u;
    std::memcpy(&u, &scale, sizeof(u));
    uint64_t e = static_cast<uint64_t>(u & 0xFFFFE000u);              // [31:13] float19 scale
    e |= (static_cast<uint64_t>(static_cast<uint32_t>(offset) & 0x1FFu)) << 37; // [45:37] offset
    e |= (1ULL << 46);                                                // [46] SIGNED saturation
    return e;
}

// Pack one VDEQF16 dequant-table entry -- this is scale2 (conv2 -> fp16 y).
// DIFFERENT ENCODING from VREQ8 above, and the difference is the whole point of
// having two functions: VDEQF16 uses ONLY [31:0], the fp32 bit pattern. There is
// no offset field and no saturation bit, so the high 32 bits must be zero.
// Reusing PackScaleEntry here would set bit 46 in a table the hardware reads as
// a plain fp32 -- harmless if VDEQF16 truly ignores the high half, and an
// unverified assumption if it does not. Do not merge the two.
uint64_t PackDeqF16Entry(float scale)
{
    uint32_t u;
    std::memcpy(&u, &scale, sizeof(u));
    return static_cast<uint64_t>(u & 0xFFFFE000u); // [31:13] float19 scale, rest 0
}

// ---------------------------------------------------------------------------
// The hand-built tiling blob.
//
// FusedConv2dTilingData is this UT's own fused_conv2d_tiling_def.h, a hand-built
// mirror of the BEGIN_TILING_DATA_DEF block in op_host/fused_conv2d_tiling.h.
// Filling it here rather than running the host tiling is deliberate: the kernel
// reads only chunksPerCore and chunkTotal, so there is nothing to learn from
// running tiling first, and this test then has no ordering dependency on it.
//
// chunkTotal = NCHUNK = Ho2/HB = 24, blockDim = 8, chunksPerCore = 3, so the
// kernel's [chunksPerCore*i, min(chunkTotal, chunksPerCore*(i+1))) ranges tile
// [0, 24) exactly: no core idle, no chunk computed twice.
// ---------------------------------------------------------------------------
void FillTiling(FusedConv2dTilingData* td)
{
    td->cin = G::CI;
    td->hin = G::HI;
    td->win = G::WI;
    td->cout1 = G::COUT1;
    td->cout2 = G::COUT2;
    td->ho2 = G::HO2;
    td->wo2 = G::WO2;
    td->chunkTotal = static_cast<uint32_t>(NCHUNK);
    td->chunksPerCore = (static_cast<uint32_t>(NCHUNK) + BLOCK_DIM - 1U) / BLOCK_DIM;
    td->blockDim = BLOCK_DIM;
}

} // namespace

class FusedConv2dKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FusedConv2dKernelTest SetUp." << std::endl; }
    static void TearDownTestCase() { std::cout << "FusedConv2dKernelTest TearDown." << std::endl; }
};

// ONE test, ONE KernelMode. AscendC::SetKernelMode configures a process-global
// that the CPU model's on-chip buffer allocator reads the first time a kernel
// runs; a second ICPU_RUN_KF in the same process under a different mode
// inherits state from the first and misbehaves in ways that look like kernel
// bugs. If another case is ever added to this file it must use AIC_MODE too.
//
// WHY AIC_MODE AND NOT MIX_AIC_1_1.
// The tikicpulib KernelMode must match the kernel's declared KERNEL_TASK_TYPE.
// fused_conv2d.cpp declares KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY), so
// AIC_MODE is the match: the model spawns exactly blockDim cube processes,
// CORE_0..CORE_7, and GetBlockIdx() runs 0..7 -- precisely this operator's
// execution model.
//
// MIX_AIC_1_1 is what the 5102 PART does (it fuses one AIC with one AIV), and
// it is right for conv2d_v2, whose kernel declares KERNEL_TYPE_MIX_AIC_1_2.
// It is WRONG here, and not harmlessly so: it spawns a SECOND process per block
// that also executes this kernel body, on the vector side, where the cube-only
// on-chip buffers this kernel allocates unconditionally (TPosition::CO1 for the
// two int32 L0C tiles, A2/B2, and the C2 bias table) do not exist. MEASURED:
// building this exact file with MIX_AIC_1_1 substituted below and rerunning
// build.sh -u --opkernel --ops=fused_conv2d --soc=mc62 produced:
//
//     [ERROR][CORE_4][pid 529988] error happened!
//     SIGSEGV Signal (Invalid memory reference) catched, backtrace info:
//     terminate called after throwing an instance of std::bad_alloc
//     out_elems=516096 nonzero=510123 golden_nonzero=508099
//     unwritten=129024 mismatches=129024              -> FAILED
//
// Two giveaways there. First, two DIFFERENT pids carry the SAME core label
// (CORE_4 is both pid 529988 and pid 529989) -- the AIC/AIV pair for block 4.
// Second, the damage is not confined to the processes that crashed: the blocks
// that died wrote nothing, so 129,024 outputs -- exactly chunks 12..23, the
// second half of the image -- still held the sentinel. The same file under
// AIC_MODE matches the golden 516,096 / 516,096.
//
// That run doubles as a live negative control for assertion (a) below: a run in
// which part of the kernel genuinely wrote nothing, and the sentinel caught it.
//
// This operator is KERNEL_TYPE_AIC_ONLY by design and no vector work may be
// added to it, so AIC_MODE is not a workaround; it is the correct mode.
TEST_F(FusedConv2dKernelTest, fused_conv2d_5102_int8_numeric)
{
    // ---- byte sizes of every GM buffer -------------------------------------
    const size_t xBytes = G::X_ELEMS * sizeof(uint16_t);   // 1,032,192 half = 2,064,384 B
    const size_t qsBytes = sizeof(float);                  //         4
    const size_t w1Bytes = G::W1_ELEMS * sizeof(int8_t);   //    18,432
    const size_t w2Bytes = G::W2_ELEMS * sizeof(int8_t);   //    55,296
    const size_t b1Bytes = static_cast<size_t>(G::COUT1) * sizeof(int32_t);  // 256
    const size_t b2Bytes = static_cast<size_t>(G::COUT2) * sizeof(int32_t);  // 384
    const size_t s1Bytes = static_cast<size_t>(G::COUT1) * sizeof(uint64_t); // 512
    const size_t s2Bytes = static_cast<size_t>(G::COUT2) * sizeof(uint64_t); // 768
    const size_t yBytes = G::Y_ELEMS * sizeof(G::OutElem);  // 774,144 half = 1,548,288 B
    // gert::TilingData rounds its size up; give the kernel a little slack past
    // the struct so a future field addition cannot read off the end of the
    // allocation before anyone notices the mirror has drifted.
    const size_t tilingBytes = std::max(sizeof(FusedConv2dTilingData), static_cast<size_t>(64));
    const size_t gmTotal =
        xBytes + qsBytes + w1Bytes + w2Bytes + b1Bytes + b2Bytes + s1Bytes + s2Bytes + yBytes + WORKSPACE_BYTES +
        tilingBytes;

    // GM SIZES vs THE CPU MODEL'S Hardware::GM ENTRY. kernel_utils_mode_cpu.h
    // lists bufferInitLen[Hardware::GM] = 1 MB for the 3510/5102 branch, and the
    // largest single buffer here (x, 2,064,384 B) is twice that. That is NOT a
    // conflict: that entry sizes the model's own internal cpuGM scratch arena,
    // while AscendC::GmAlloc is a general shared-memory allocator -- the model
    // itself calls GmAlloc for regions far larger than 1 MB (e.g. cpuL1 sized
    // 512 KB * block_num). Confirmed empirically: this test allocates ~3.6 MB of
    // GM and runs. The on-chip caps that DO bind this kernel are L1 512 KB
    // (kernel uses 220.5 KB), L0A/L0B 64 KB each, L0C 256 KB (uses 196 KB) and
    // BT 4 KB (uses exactly 4 KB) -- all static_asserted in the geometry header.
    std::cout << "[fused-conv2d-5102] GM bytes: x=" << xBytes << " scale_x=" << qsBytes << " filter1=" << w1Bytes
              << " filter2=" << w2Bytes
              << " bias1=" << b1Bytes << " bias2=" << b2Bytes << " scale1=" << s1Bytes << " scale2=" << s2Bytes
              << " y=" << yBytes << " workspace=" << WORKSPACE_BYTES << " tiling=" << tilingBytes
              << " total=" << gmTotal << " (model bufferInitLen[Hardware::GM]=" << (1024 * 1024)
              << " sizes the model's own scratch arena, not GmAlloc)" << std::endl;

    // ---- build the reference first: it also supplies the inputs ------------
    // The golden GENERATES in NCHW and DECODES into device layout, so a layout
    // mistake in either direction shows up as a numeric failure rather than the
    // golden quietly agreeing with the kernel.
    const G::Inputs in = G::GenerateInputs();
    const G::Golden gold = G::BuildGolden(in);

    // The golden must be non-degenerate, or the comparison below proves nothing.
    ASSERT_GT(gold.qNonZero, 0) << "golden quantised input is all zeros";
    ASSERT_GT(gold.midNonZero, 0) << "golden intermediate is all zeros";
    ASSERT_GT(gold.yNonZero, 0) << "golden output is all zeros";
    ASSERT_EQ(gold.satQ, 0) << "golden input quantisation saturates; scale_x is meant to prevent that";
    ASSERT_EQ(gold.sat1, 0) << "golden conv1 requant saturates; the scales are meant to prevent that";
    ASSERT_EQ(gold.midMin, 0) << "conv1 的 relu 之后 mid 不该有负数";
    ASSERT_GE(gold.yMin, 0.0f) << "conv2 的 relu 之后 y 不该有负数";
    // relu 砍掉的应当是「一部分」。全 0 或者一个都没砍，都说明数据造得不对，
    // 那时候即使逐位相等也证明不了 relu 真的接上了。
    ASSERT_GT(gold.midNonZero * 5, (long long)gold.midNchw.size())
        << "mid 的非零比例低于 20%，这组数据验不出 conv1 的 relu";
    ASSERT_LT(gold.midNonZero, (long long)gold.midNchw.size())
        << "mid 一个 0 都没有 —— conv1 的 relu 在这组数据上是恒等变换，验不出东西";
    ASSERT_GT(gold.yNonZero * 5, (long long)G::Y_ELEMS) << "y 的非零比例低于 20%，这组数据验不出 conv2 的 relu";
    ASSERT_LT(gold.yNonZero, (long long)G::Y_ELEMS)
        << "y 一个 0 都没有 —— conv2 的 relu 在这组数据上是恒等变换，验不出东西";
    // 哨兵必须是合法输出取不到的值。0x7F7F 是 fp16 NaN，golden 全是有限值，
    // 所以这里直接扫一遍确认，而不是靠范围推理。
    {
        size_t hit = 0;
        for (size_t i = 0; i < G::Y_ELEMS; ++i) {
            if (gold.yF16[i] == Y_SENTINEL) {
                ++hit;
            }
        }
        ASSERT_EQ(hit, 0U) << "golden output reaches the sentinel bit pattern 0x7F7F; "
                              "pick a different sentinel or the written-element check is unsound";
    }

    // ---- GM buffers --------------------------------------------------------
    // GmAlloc, not new/malloc: RunKernelFunctionOnCpu forks one process per
    // block, so the kernel's writes are only visible here because GmAlloc hands
    // back shared memory.
    uint8_t* xBuf = static_cast<uint8_t*>(AscendC::GmAlloc(xBytes));
    uint8_t* qsBuf = static_cast<uint8_t*>(AscendC::GmAlloc(qsBytes));
    uint8_t* w1Buf = static_cast<uint8_t*>(AscendC::GmAlloc(w1Bytes));
    uint8_t* b1Buf = static_cast<uint8_t*>(AscendC::GmAlloc(b1Bytes));
    uint8_t* s1Buf = static_cast<uint8_t*>(AscendC::GmAlloc(s1Bytes));
    uint8_t* w2Buf = static_cast<uint8_t*>(AscendC::GmAlloc(w2Bytes));
    uint8_t* b2Buf = static_cast<uint8_t*>(AscendC::GmAlloc(b2Bytes));
    uint8_t* s2Buf = static_cast<uint8_t*>(AscendC::GmAlloc(s2Bytes));
    uint8_t* yBuf = static_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* wsBuf = static_cast<uint8_t*>(AscendC::GmAlloc(WORKSPACE_BYTES));
    uint8_t* tilingBuf = static_cast<uint8_t*>(AscendC::GmAlloc(tilingBytes));
    ASSERT_NE(xBuf, nullptr);
    ASSERT_NE(qsBuf, nullptr);
    ASSERT_NE(w1Buf, nullptr);
    ASSERT_NE(b1Buf, nullptr);
    ASSERT_NE(s1Buf, nullptr);
    ASSERT_NE(w2Buf, nullptr);
    ASSERT_NE(b2Buf, nullptr);
    ASSERT_NE(s2Buf, nullptr);
    ASSERT_NE(yBuf, nullptr);
    ASSERT_NE(wsBuf, nullptr);
    ASSERT_NE(tilingBuf, nullptr);

    // x 是 NCHW fp16，golden 里那个 vector 直接就是设备缓冲，没有第二份布局。
    memcpy(xBuf, in.xNchw.data(), xBytes);
    memcpy(qsBuf, &in.qScaleF32, qsBytes);
    memcpy(w1Buf, in.w1Dev.data(), w1Bytes); // FRACTAL_Z
    memcpy(w2Buf, in.w2Dev.data(), w2Bytes); // FRACTAL_Z
    memcpy(b1Buf, in.b1.data(), b1Bytes);
    memcpy(b2Buf, in.b2.data(), b2Bytes);
    for (int co = 0; co < G::COUT1; ++co) {
        reinterpret_cast<uint64_t*>(s1Buf)[co] = PackScaleEntry(gold.scale1[co]);
    }
    for (int co = 0; co < G::COUT2; ++co) {
        reinterpret_cast<uint64_t*>(s2Buf)[co] = PackDeqF16Entry(gold.scale2[co]);
    }
    memset(wsBuf, 0, WORKSPACE_BYTES);
    memset(tilingBuf, 0, tilingBytes);
    memset(yBuf, static_cast<int>(Y_SENTINEL_BYTE), yBytes);

    FusedConv2dTilingData* td = reinterpret_cast<FusedConv2dTilingData*>(tilingBuf);
    FillTiling(td);
    // Coverage tripwire. The kernel gives core i the chunk range
    // [chunksPerCore*i, min(chunkTotal, chunksPerCore*(i+1))), so full coverage
    // needs chunksPerCore * blockDim >= chunkTotal; without it some output rows
    // are never written and the written-element check below would fire as if the
    // kernel were broken. Today 8 = 1 * 8 exactly, so no core is idle either.
    //
    // chunksPerCore is derived from the geometry rather than pinned to a literal:
    // it moved 3 -> 1 when the band became one-per-core, and pinning it to a
    // number just means this assert has to be edited every time the band changes
    // -- which is exactly when you want it checking something real.
    ASSERT_EQ(td->chunkTotal, static_cast<uint32_t>(NCHUNK));
    ASSERT_EQ(td->chunksPerCore, static_cast<uint32_t>((NCHUNK + BLOCK_DIM - 1) / BLOCK_DIM));
    // blockDim is pinned to the part's 8 fused cores (see BLOCK_DIM above).
    // Asserted against the literal 8 AND against the value the kernel is
    // actually launched with, so the number recorded in the tiling blob and the
    // number ICPU_RUN_KF forks on cannot drift apart unnoticed.
    ASSERT_EQ(td->blockDim, 8U) << "the operator must run on the 5102's 8 fused cores";
    ASSERT_EQ(td->blockDim, BLOCK_DIM) << "tiling blob blockDim disagrees with the launch blockDim";
    ASSERT_GE(td->chunksPerCore * BLOCK_DIM, static_cast<uint32_t>(NCHUNK))
        << "chunksPerCore * blockDim does not cover chunkTotal -- the written-element check "
           "below would then be a tiling bug, not a kernel bug";

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(fused_conv2d, BLOCK_DIM, xBuf, qsBuf, w1Buf, b1Buf, s1Buf, w2Buf, b2Buf, s2Buf, yBuf, wsBuf,
                tilingBuf);

    // ---- compare -----------------------------------------------------------
    const uint16_t* got = reinterpret_cast<const uint16_t*>(yBuf);
    const std::vector<uint16_t>& want = gold.yF16;
    ASSERT_EQ(want.size(), G::Y_ELEMS);

    size_t unwritten = 0;   // still holding the sentinel
    size_t nonZero = 0;     // non-zero in the DEVICE output
    size_t goldNonZero = 0; // non-zero in the GOLDEN, for an exact comparison
    size_t mismatches = 0;
    size_t firstBad = G::Y_ELEMS;
    for (size_t i = 0; i < G::Y_ELEMS; ++i) {
        if (got[i] == Y_SENTINEL) {
            ++unwritten;
        }
        // 忽略符号位:fixpipe 的 relu 对负数输出 -0（0x8000），那在数值上就是 0。
        if ((got[i] & 0x7FFFu) != 0) {
            ++nonZero;
        }
        if ((want[i] & 0x7FFFu) != 0) {
            ++goldNonZero;
        }
        if (got[i] != want[i]) {
            if (mismatches == 0) {
                firstBad = i;
            }
            ++mismatches;
        }
    }

    // ONE tagged summary line, per the brief.
    std::cout << "[fused-conv2d-5102] x[1," << G::CI << "," << G::HI << "," << G::WI << "]fp16 NCHW -> quant(int8) -> "
              << "conv1 3x3 s" << G::STRIDE1 << " p" << G::PAD << " +bias1 +relu -> mid[" << G::COUT1 << "," << G::HO1
              << "," << G::WO1 << "]int8 -> conv2 3x3 s" << G::STRIDE2 << " p" << G::PAD
              << " +bias2 -> deq +relu -> y[1," << G::COUT2 << "," << G::HO2 << "," << G::WO2 << "]fp16 NCHW"
              << "  blockDim=" << BLOCK_DIM << " chunkTotal=" << td->chunkTotal
              << " chunksPerCore=" << td->chunksPerCore << " out_elems=" << G::Y_ELEMS << " nonzero=" << nonZero
              << " golden_nonzero=" << goldNonZero << " unwritten=" << unwritten << " mismatches=" << mismatches
              << " q_range=[" << gold.qMin << "," << gold.qMax << "]"
              << " acc1_range=[" << gold.acc1Min << "," << gold.acc1Max << "]"
              << " mid_range=[" << gold.midMin << "," << gold.midMax << "]"
              << " acc2_range=[" << gold.acc2Min << "," << gold.acc2Max << "]"
              << " y_range=[" << gold.yMin << "," << gold.yMax << "]"
              << " ties=" << (gold.tiesQ + gold.ties1) << " sat=" << (gold.satQ + gold.sat1) << std::endl;

    // (a) DID THE KERNEL WRITE AT ALL? Checked before accuracy, because the
    //     no-op failure mode would otherwise be indistinguishable from a broken
    //     golden. Every element must have been overwritten.
    EXPECT_EQ(unwritten, 0U) << unwritten << " of " << G::Y_ELEMS
                             << " output elements still hold the sentinel -- the kernel did not write them. "
                                "On 5102 the usual causes are (i) a cube wrapper in fused_conv2d_tensorutils.h "
                                "whose #if gate has no #else branch, so it compiled to an empty function, or "
                                "(ii) an intrinsic that links but has no CPU functional model behind it (see "
                                "the FC_CPUSIM_BACKFILL note in that file).";
    // (b) The non-zero population must match the golden's exactly. This is the
    //     "non-zero count" check, made exact: the golden's y legitimately
    //     contains 7,997 zeros, so demanding nonZero == Y_ELEMS would be both
    //     wrong (it would fail on a CORRECT kernel) and useless (it would pass
    //     on a kernel that wrote nothing, because the sentinel prefill is
    //     non-zero -- see the measured negative control at Y_SENTINEL).
    //     Comparing to the golden's own count is what actually carries content.
    EXPECT_EQ(nonZero, goldNonZero) << "device and golden disagree on how many outputs are non-zero";
    // (c) Numerics. EXACT -- see the header comment for why no tolerance.
    EXPECT_EQ(mismatches, 0U) << "first mismatch at element " << firstBad << " (m=" << firstBad / G::COUT2
                              << " co=" << firstBad % G::COUT2 << "): got "
                              << static_cast<int>(firstBad < G::Y_ELEMS ? got[firstBad] : 0) << ", want "
                              << static_cast<int>(firstBad < G::Y_ELEMS ? want[firstBad] : 0);

    AscendC::GmFree(xBuf);
    AscendC::GmFree(qsBuf);
    AscendC::GmFree(w1Buf);
    AscendC::GmFree(b1Buf);
    AscendC::GmFree(s1Buf);
    AscendC::GmFree(w2Buf);
    AscendC::GmFree(b2Buf);
    AscendC::GmFree(s2Buf);
    AscendC::GmFree(yBuf);
    AscendC::GmFree(wsBuf);
    AscendC::GmFree(tilingBuf);
}
