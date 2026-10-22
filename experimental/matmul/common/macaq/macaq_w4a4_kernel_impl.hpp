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
 * \file macaq_w4a4_kernel_impl.hpp
 * \brief The MACAQ W4A4 device kernel, shared by the dense and grouped ops.
 *
 * Templates and anonymous-namespace bodies only -- no __global__ at namespace
 * scope with external linkage, no extern "C". Both ops link into the same
 * ascend_ops_nn extension, so anything here with external linkage would be a
 * duplicate symbol, and a __global__ template whose body varied per op would
 * be an ODR violation the linker resolves silently rather than diagnosing.
 * Grouped-ness is therefore a template parameter (kGrouped), never a macro.
 *
 * The per-op entry points are in macaq_w4a4_entry.hpp.
 */
#ifndef MACAQ_COMMON_MACAQ_W4A4_KERNEL_IMPL_HPP
#define MACAQ_COMMON_MACAQ_W4A4_KERNEL_IMPL_HPP

// Fused MIX kernel: x*D + block-32 Hadamard + MXFP4 quantize on the vector
// cores, MXFP4 x MXFP4 matmul on the cube cores, one launch, one
// SYNCALL<Mix> per slab of rows.
//
// MXFP4 x MXFP4 matmul on the A5 cube's microscaled path, TMATMUL_MX.
//
//   A: (M, K) E2M1 nibbles, two per byte, + one E8M0 scale per 32 along K
//   B: (K, N) the same, stored DN
//   y: (M, N) bf16, accumulated in fp32
//
// Layouts are asymmetric and not implied by the type names. Feeding
// row-major B compiles and computes something else.
//   A data   Layout::ND       A scale  Layout::MX_A_ND
//   B data   Layout::DN       B scale  Layout::MX_B_DN
//
// Scale tiles bind by ADDRESS, not by argument: TMATMUL_MX takes them for the
// type check but never forwards them to the mad_mx builtin
// (a5/TMatmul.hpp:259-271). The hardware reads them at
// GetScaleAddr(operand.data()), a >> 4 of the operand's L0 address
// (a5/utils.hpp:82-87). TASSIGNing them anywhere else compiles and multiplies
// by whatever is there.
//
// CheckMadMxValid asserts K a multiple of 64 elements, N a multiple of 64,
// M a multiple of 16, and an fp32 accumulator.
//
// Measurements and the sweeps behind the defaults are in README.md.
//
// The activation half. Included rather than linked because everything it
// supplies is a template -- quant_tiles is instantiated below with this
// build's K and with ApplyD=true, so there is no symbol to link against.
// It also supplies RowsFor, DEF_BUFFERS and DEF_PREFETCH.
#include "experimental/matmul/common/macaq/macaq_hadamard_mxfp4.hpp"
#include "experimental/matmul/common/macaq/macaq_shapes.hpp"

#include <pto/common/constants.hpp>
#include <pto/common/pto_tile.hpp>
#include <pto/pto-inst.hpp>

namespace ascend_ops {
namespace MacaqCommon {
using namespace pto;

// The exposed head: the first slab, which nothing overlaps because the cube
// cannot start until it exists. Its cost is ABSOLUTE -- rows times the vector's
// rate -- so the right size is a row count, not a fraction of the slab. Below
// about 1024 rows the extra slabs the ramp then needs cost more than the
// shorter head saves, since each slab costs the cube ~5 us in B re-reads.
//
// Measured best first slab, K=N=4096: M=2048 1024, M=4096 1024, M=8192 1024,
// M=16384 1024. One number fits all four. The fraction-of-slab rule it
// replaces got three of them wrong and cost 0.83x at M=2048.
//
// 0 means no ramp at all, uniform slabs.
//
// Macros and not functions: the launcher needs this on the HOST pass and both
// kernel halves need it on the DEVICE pass, and a PTO_INTERNAL function is
// __aicore__, so the host cannot call one.
#ifndef FUSED_HEAD_ROWS
#define FUSED_HEAD_ROWS 1024
#endif
#define FUSED_HEAD_U ((uint32_t)(FUSED_HEAD_ROWS))
#define FUSED_HEAD_FITS(s_) (FUSED_HEAD_U != 0u && FUSED_HEAD_U <= (s_))
#define FUSED_HEAD(s_) (FUSED_HEAD_FITS(s_) ? FUSED_HEAD_U : (uint32_t)(s_))
// Grouped slabs must preserve BOTH tilings, including the startup head.
// Otherwise a 1024-row head restarts a six-row quantizer at row 1024, and a
// later quantizer tile straddles a correctly 384-row-aligned expert boundary.
template <unsigned A, unsigned B>
struct MacaqRowGcd {
    static constexpr unsigned value = MacaqRowGcd<B, A % B>::value;
};
template <unsigned A>
struct MacaqRowGcd<A, 0u> {
    static constexpr unsigned value = A;
};
template <unsigned K, unsigned M>
struct MacaqGroupedRows {
    static constexpr unsigned value = M / MacaqRowGcd<M, RowsFor<K>::value>::value * RowsFor<K>::value;
};
#define MACAQ_ROW_QUANTUM(k_, m_) (::ascend_ops::MacaqCommon::MacaqGroupedRows<k_, m_>::value)
#define FUSED_FIRST_SLAB(s_, k_, grouped_, m_)                                                   \
    ((grouped_) ? (FUSED_HEAD(s_) < MACAQ_ROW_QUANTUM(k_, m_) ?                                  \
                       MACAQ_ROW_QUANTUM(k_, m_) :                                               \
                       FUSED_HEAD(s_) / MACAQ_ROW_QUANTUM(k_, m_) * MACAQ_ROW_QUANTUM(k_, m_)) : \
                  FUSED_HEAD(s_))

// Growth factor of the ramp, as a fraction. 2/1 is doubling, which is what
// every measurement was taken with.
//
// The cube consumes a row in ~22.6 ns and the vector produces one in ~12.6 at
// 32 cores, so the cube never waits as long as the next slab is no larger than
// the first plus 0.79x of what has already been produced -- a growth factor of
// about 1.79. Doubling overshoots it slightly, which is where the cube idle in
// the model comes from. Smaller growth means more slabs, and every slab is at
// least one more pass over B, so this trades directly against B traffic and
// has to be measured rather than derived.
#ifndef FUSED_RAMP_NUM
#define FUSED_RAMP_NUM 2
#endif
// #if, not #ifdef, so -DFUSED_SERPENTINE=0 turns it OFF. With #ifdef a caller
// passing =0 to disable it got it enabled, and the arm it thought was the
// control was not one.
#ifndef FUSED_SERPENTINE
#define FUSED_SERPENTINE 0
#endif

// Fine handoff. The slab loop exists only because the handoff is slab-granular:
// the cube cannot touch a slab until all of it is produced. That costs it about
// 5 us a slab -- measured 364.6 us at one slab against 399.5 at eight -- and
// the cause is B, which comes back from HBM once per swizzle group per slab.
//
// With FUSED_FINE_HANDOFF the cube keeps its ORIGINAL unslabbed walk, so B is
// read the same 8 times it would be without any of this, and instead consumes
// the producer's signals lazily as its m-tile advances. The vector produces
// uniform chunks and signals each.
//
// The consume decision has to be identical on every cube core, because the
// rendezvous inside it is collective -- one core consuming a different number
// than another deadlocks. So it is a function of the ITERATION index, which all
// cores share, and of the highest m-tile any core can be touching at that
// iteration, which the swizzle bounds.
#ifndef FUSED_FINE_HANDOFF
#define FUSED_FINE_HANDOFF 0
#endif

// The handoff counters are NOT bottomless. Letting the producer run 16 chunks
// ahead of the consumer hung the device: aicore timeout, aivec exceptions on
// the vector cores, i.e. the producer blocked inside its own signal. The
// slabbed schedule never gets more than about two ahead and never sees it.
//
// So the fine handoff fences every FUSED_FINE_CREDIT signals. Both halves key
// the fence on the signal COUNT, which they agree on exactly even though they
// reach each point at different times, so the rendezvous is balanced; the
// producer waits there and the lead can never exceed the credit.
#ifndef FUSED_FINE_CREDIT
#define FUSED_FINE_CREDIT 4
#endif
PTO_INTERNAL void FUSED_FINE_FENCE(uint32_t signals)
{
#if FUSED_FINE_HANDOFF
    if (signals % (uint32_t)(FUSED_FINE_CREDIT) == 0u) {
        SYNCALL<SyncCoreType::Mix>();
    }
#else
    (void)signals;
#endif
}
#ifndef FUSED_RAMP_DEN
#define FUSED_RAMP_DEN 1
#endif

// Next slab size, identical arithmetic on both halves so the schedules cannot
// diverge. Sizes stay whole multiples of the first slab, which the launcher
// has already checked is a whole number of output tiles -- growing by a
// fraction and rounding anywhere else would put a partial tile in a slab.
PTO_INTERNAL uint32_t FUSED_NEXT_SLAB(uint32_t size, uint32_t first, uint32_t cap)
{
    uint32_t next = (uint32_t)(((uint64_t)size * (uint32_t)(FUSED_RAMP_NUM)) / (uint32_t)(FUSED_RAMP_DEN));
    next = (next / first) * first;
    if (next < size + first)
        next = size + first; // always make progress
    return next < cap ? next : cap;
}

// ---------------------------------------------------------------- slab sync
// SYNCALL<Mix> is a barrier: the vector pass signals, then waits for the cube.
// That back-pressure is not needed here. The nibble buffer is the full M rows,
// so every slab writes rows nobody is reading and the producer can never
// overtake the consumer into live data. What the barrier does instead is pin
// the two halves in lockstep, so the vector is still running -- and still
// competing for HBM -- for the whole length of the kernel.
//
// One-directional: the vector signals and runs on, the cube waits. The vector
// then finishes early and the cube has the machine to itself for the tail.
//
// The cube still needs the all-AIC rendezvous. An AIC block reads rows written
// by AIV blocks other than its own pair, so confirming its own pair is not
// enough; every AIC confirming its pair, plus a rendezvous between them, is.
// The two waits are the two AIV of this block -- set_intra_block routes the
// subblock into the flag id, which is why SyncAll waits on ID and ID+16.
//
// These are counting flags, so a producer that runs several slabs ahead simply
// leaves a count the consumer draws down. Both sides execute the same number
// of slabs, so the counts balance at exit.
// Optionally bound how far the producer may get ahead, by spending a real
// barrier every FUSED_RUNAHEAD slabs. Both halves count slabs the same way and
// call this at the same points, so the barrier counts match.
//
// DEFAULT 0, OFF, because that is the configuration every measurement here was
// taken in and every correctness gate passed in. The knob exists because the
// depth of the handoff counters is not documented anywhere we can find, and a
// schedule that let the vector run many slabs ahead would be relying on
// something unverified. The tuned schedule keeps the lead to about one slab.
// Nothing has been observed to go wrong; this is a hedge, not a fix, and it is
// itself UNTESTED -- no A5 was reachable after it was written.
#ifndef FUSED_RUNAHEAD
#define FUSED_RUNAHEAD 0
#endif
PTO_INTERNAL void FUSED_RUNAHEAD_FENCE(uint32_t slab_index)
{
#if FUSED_RUNAHEAD > 0
    if (slab_index % (uint32_t)(FUSED_RUNAHEAD) == 0u) {
        SYNCALL<SyncCoreType::Mix>();
    }
#else
    (void)slab_index;
#endif
}

PTO_INTERNAL void FUSED_SLAB_PRODUCED()
{
#ifdef FUSED_TWOWAY_SYNC
    SYNCALL<SyncCoreType::Mix>();
#elif defined(__DAV_VEC__)
    pipe_barrier(PIPE_ALL);
    set_intra_block(PIPE_MTE3, SYNC_AIV_FLAG);
#endif
}

PTO_INTERNAL void FUSED_SLAB_CONSUME()
{
#ifdef FUSED_TWOWAY_SYNC
    SYNCALL<SyncCoreType::Mix>();
#elif defined(__DAV_CUBE__)
#ifndef FUSED_NO_CONSUME_DRAIN
    pipe_barrier(PIPE_ALL);
#endif
    wait_intra_block(PIPE_S, SYNC_AIV_FLAG);
    wait_intra_block(PIPE_S, SYNC_AIV_FLAG + SYNC_FLAG_ID_MAX);
    ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0x0, SYNC_AIC_FLAG));
    wait_flag_dev(PIPE_S, SYNC_AIC_FLAG);
#endif
}

// Hardware limits. Each is named once and every static_assert below refers to
// the name, so a port states its constraints rather than repeating literals.
constexpr unsigned M_ALIGN = 16; // TMATMUL_MX's row alignment
constexpr unsigned N_ALIGN = 64; // fp4 column alignment
constexpr unsigned K_ALIGN = 64; // scales pair along K, so K/32 must be even
constexpr uint32_t L1_BYTES = 512u * 1024u;
constexpr uint32_t L0A_BYTES = 64u * 1024u;
constexpr uint32_t L0B_BYTES = 64u * 1024u;
constexpr unsigned MAT_FRACTAL_BYTES = 512;
constexpr unsigned SCALE_FRACTAL_BYTES = 32;

constexpr uint32_t SCALE_FACTOR = 32;
constexpr uint32_t SHIFT_SCALE_FACTOR = 5;
constexpr uint32_t SHIFT_FP4 = 1;
constexpr unsigned BASE_K = 256;

// Three output-tile row counts against one shared N. The launcher picks by M:
// a taller tile re-fetches less L1 but halves the block count, and M_ALIGN is
// the floor the hardware imposes.
#ifndef MXMM_BASE_M
#define MXMM_BASE_M 128
#endif
#ifndef MXMM_BASE_N
#define MXMM_BASE_N 256
#endif
constexpr unsigned TILE_N = MXMM_BASE_N;
constexpr unsigned TILE_M = MXMM_BASE_M;
constexpr unsigned TILE_M_BIG = 2u * TILE_M;
constexpr unsigned TILE_M_MIN = M_ALIGN;

// The L1 slab's K extent, independent of the cube's BASE_K: the cube consumes
// BASE_K at a time from a sub-tile loop inside the slab.
#ifndef MXMM_K_L1
#define MXMM_K_L1 512
#endif
constexpr unsigned K_L1 = MXMM_K_L1;

// One binary serves many K, so the L1 slab cannot be one global constant:
// K=1280 is not a whole 512-slab, and a wide K runs out of L1 for the resident
// scales. Pick per shape, as the reference implementation does per build.
constexpr unsigned K_L1_MIN = 256;
constexpr bool slabFitsL1(unsigned k, unsigned slab, unsigned tileM, unsigned tileN, unsigned l1Sets, unsigned l1Bytes,
                          unsigned scaleFactor, unsigned shiftFp4)
{
    return l1Sets * (((tileM * slab) >> shiftFp4) + ((slab * tileN) >> shiftFp4)) +
               (k / scaleFactor) * (tileM + tileN) <=
           l1Bytes;
}

// How far ahead the GM->L1 load runs. One set means no overlap and half the
// L1 free for a wider slab.
#ifndef MXMM_L1_SETS
#define MXMM_L1_SETS 2
#endif
constexpr uint32_t L1_SETS = (uint32_t)(MXMM_L1_SETS);
constexpr uint32_t LOOKAHEAD = L1_SETS - 1u;
static_assert(L1_SETS >= 1u && L1_SETS <= 2u, "One or two L1 sets.");

// Output tiles are walked kSwizzleGroup rows down before stepping across.
// 1 restores the plain row-major walk; -DMXMM_SWIZZLE overrides the default.
constexpr uint32_t SWIZZLE_WIDE_TILES = 48u;
constexpr uint32_t SWIZZLE_WIDE = 2u;
constexpr uint32_t SWIZZLE_NARROW = 8u;

// The shape this translation unit is built for.
#ifndef MXMM_TEST_K
#define MXMM_TEST_K 512
#endif
#ifndef MXMM_TEST_N
#define MXMM_TEST_N 512
#endif
constexpr unsigned TEST_M_MAX = 65536;
constexpr unsigned TEST_K = MXMM_TEST_K, TEST_N = MXMM_TEST_N;
// The block count the tile picker aims to fill. jit_util passes the device's
// cube_core_num; the default is what an A5 reports.
#ifndef MXMM_TARGET_BLOCKS
#define MXMM_TARGET_BLOCKS 32
#endif
constexpr uint32_t TARGET_BLOCKS = (uint32_t)(MXMM_TARGET_BLOCKS);
static_assert(TARGET_BLOCKS >= 1u, "At least one block.");

namespace {

// Every size the kernel derives from one output-tile choice, with the
// static_asserts that make an unsupported combination fail to instantiate
// rather than fault on device.
template <unsigned kMMax, unsigned kMatK, unsigned kMatN, unsigned kTileM, unsigned kTileN>
struct TileShape {
    static constexpr unsigned kRows = kTileM;
    static constexpr unsigned kCols = kTileN;
    static constexpr unsigned kMax = kMMax;
    static constexpr unsigned kK = kMatK;
    static constexpr unsigned kN = kMatN;

    static constexpr unsigned kScaleK = kMatK / SCALE_FACTOR;
    static constexpr unsigned kTileScaleK = BASE_K / SCALE_FACTOR;
    static constexpr uint32_t kNTiles = kMatN / kTileN;
    static constexpr uint32_t kCubeTiles = kMatK / BASE_K;
    static constexpr unsigned kSlab = (kMatK % K_L1 == 0u && slabFitsL1(kMatK, K_L1, kTileM, kTileN, L1_SETS, L1_BYTES,
                                                                        SCALE_FACTOR, SHIFT_FP4)) ?
                                          K_L1 :
                                          K_L1_MIN;
    static constexpr uint32_t kSlabs = kMatK / kSlab;
    static constexpr uint32_t kSubTiles = kSlab / BASE_K;

    static constexpr uint32_t kSlabABytes = (kTileM * kSlab) >> SHIFT_FP4;
    static constexpr uint32_t kSlabBBytes = (kSlab * kTileN) >> SHIFT_FP4;
    static constexpr uint32_t kSlabBytes = kSlabABytes + kSlabBBytes;
    static constexpr uint32_t kScaleBytes = kTileM * kScaleK + kScaleK * kTileN;
    static constexpr uint32_t kL0ABytes = (kTileM * BASE_K) >> SHIFT_FP4;
    static constexpr uint32_t kL0BBytes = (BASE_K * kTileN) >> SHIFT_FP4;

#ifdef MXMM_SWIZZLE
    static constexpr uint32_t kSwizzleGroup = (uint32_t)(MXMM_SWIZZLE);
#else
    static constexpr uint32_t kSwizzleGroup = kNTiles >= SWIZZLE_WIDE_TILES ? SWIZZLE_WIDE : SWIZZLE_NARROW;
#endif

    static_assert(kTileM % M_ALIGN == 0, "TMATMUL_MX needs M M_ALIGN-aligned.");
    static_assert(kTileN % N_ALIGN == 0, "fp4 needs N N_ALIGN-aligned.");
    static_assert(BASE_K % K_ALIGN == 0, "The cube K tile must be K_ALIGN.");
    static_assert(kSlab % BASE_K == 0, "The slab must be whole cube K tiles.");
    static_assert(kSubTiles >= 1u, "At least one sub-tile per slab.");
    static_assert(kMatK % kSlab == 0u, "K must be whole L1 slabs.");
    static_assert(kMatN % kTileN == 0u, "N must be whole output tiles.");
    static_assert(kSwizzleGroup >= 1u, "A group spans at least one tile row.");
    // Holding the scales for the whole K costs 16*K bytes, so past a width they
    // no longer fit beside the data sets.
    static_assert(L1_SETS * kSlabBytes + kScaleBytes <= L1_BYTES,
                  "The data sets plus the whole-K scale pair must fit L1; "
                  "reduce L1_SETS or K.");
    static_assert(2u * kL0ABytes <= L0A_BYTES, "Two A tiles must fit L0A.");
    static_assert(2u * kL0BBytes <= L0B_BYTES, "Two B tiles must fit L0B.");
};

#if defined(__DAV_CUBE__)
template <typename Shape, bool kGrouped>
AICORE void runMxfp4Matmul(__gm__ void* a_gm, __gm__ void* a_scale_gm, __gm__ void* b_gm, __gm__ void* b_scale_gm,
                           __gm__ void* out_gm, uint32_t m_total, uint32_t core_count, uint32_t slab_rows,
                           __gm__ void* expert_gm)
{
    const uint32_t first_rows = FUSED_FIRST_SLAB(slab_rows, Shape::kK, kGrouped, Shape::kRows);
    using Fp4 = float4_e2m1x2_t;
    using E8m0 = float8_e8m0_t;

    // A static tile shape against a full-matrix BaseShape2D reads A's first 8
    // rows as zero. Scale shapes must come from TileShape2D besides: TLoad
    // asserts staticShape[4] == 2 or -1 for MX_*_ND/DN (a5/TLoad.hpp:85),
    // because scales are paired along K -- which is also why K must be a
    // multiple of 64 rather than of 32.
    using DynShape = pto::Shape<1, 1, 1, -1, -1>;
    using AGlobal = GlobalTensor<Fp4, DynShape, BaseShape2D<Fp4, Shape::kMax, Shape::kK, Layout::ND>, Layout::ND>;
    using BGlobal = GlobalTensor<Fp4, DynShape, BaseShape2D<Fp4, Shape::kK, Shape::kN, Layout::DN>, Layout::DN>;
    using AScaleGlobal = GlobalTensor<E8m0, DynShape, BaseShape2D<E8m0, Shape::kMax, Shape::kScaleK, Layout::MX_A_ND>,
                                      Layout::MX_A_ND>;
    using BScaleGlobal = GlobalTensor<E8m0, DynShape, BaseShape2D<E8m0, Shape::kScaleK, Shape::kN, Layout::MX_B_DN>,
                                      Layout::MX_B_DN>;
    using OutGlobal = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, Shape::kRows, Shape::kCols>,
                                   BaseShape2D<bfloat16_t, Shape::kMax, Shape::kN, Layout::ND>, Layout::ND>;

    // The 512-byte fractal has to be explicit: omitting it reads A's first 8
    // rows as zero.
    using ATile = Tile<TileType::Mat, Fp4, Shape::kRows, Shape::kSlab, BLayout::ColMajor, Shape::kRows, Shape::kSlab,
                       SLayout::RowMajor, MAT_FRACTAL_BYTES>;
    using BTile = Tile<TileType::Mat, Fp4, Shape::kSlab, Shape::kCols, BLayout::RowMajor, Shape::kSlab, Shape::kCols,
                       SLayout::ColMajor, MAT_FRACTAL_BYTES>;
    using AScaleTile = Tile<TileType::Mat, E8m0, Shape::kRows, Shape::kScaleK, BLayout::RowMajor, Shape::kRows,
                            Shape::kScaleK, SLayout::RowMajor, SCALE_FRACTAL_BYTES>;
    using BScaleTile = Tile<TileType::Mat, E8m0, Shape::kScaleK, Shape::kCols, BLayout::ColMajor, Shape::kScaleK,
                            Shape::kCols, SLayout::ColMajor, SCALE_FRACTAL_BYTES>;

    using LeftTile = TileLeft<Fp4, Shape::kRows, BASE_K, Shape::kRows, BASE_K>;
    using RightTile = TileRight<Fp4, BASE_K, Shape::kCols, BASE_K, Shape::kCols>;
    using LeftScaleTile = TileLeftScale<E8m0, Shape::kRows, Shape::kTileScaleK, Shape::kRows, Shape::kTileScaleK>;
    using RightScaleTile = TileRightScale<E8m0, Shape::kTileScaleK, Shape::kCols, Shape::kTileScaleK, Shape::kCols>;
    using AccTile = TileAcc<float, Shape::kRows, Shape::kCols, Shape::kRows, Shape::kCols>;

    ATile aL1, aL1b;
    BTile bL1, bL1b;
    AScaleTile aScaleL1;
    BScaleTile bScaleL1;
    LeftTile aL0, aL0b;
    RightTile bL0, bL0b;
    LeftScaleTile aScaleL0, aScaleL0b;
    RightScaleTile bScaleL0, bScaleL0b;
    AccTile accL0;

    TASSIGN(aL1, 0x0);
    TASSIGN(bL1, Shape::kSlabABytes);
    TASSIGN(aL1b, Shape::kSlabBytes);
    TASSIGN(bL1b, Shape::kSlabBytes + Shape::kSlabABytes);
    TASSIGN(aScaleL1, L1_SETS * Shape::kSlabBytes);
    TASSIGN(bScaleL1, L1_SETS * Shape::kSlabBytes + Shape::kRows * Shape::kScaleK);
    TASSIGN(aL0, 0x0);
    TASSIGN(bL0, 0x0);
    TASSIGN(aL0b, Shape::kL0ABytes);
    TASSIGN(bL0b, Shape::kL0BBytes);
    TASSIGN(accL0, 0x0);
    TASSIGN(aScaleL0, GetScaleAddr(aL0.data()));
    TASSIGN(bScaleL0, GetScaleAddr(bL0.data()));
    TASSIGN(aScaleL0b, GetScaleAddr(aL0b.data()));
    TASSIGN(bScaleL0b, GetScaleAddr(bL0b.data()));

    const uint32_t m_tiles = m_total / Shape::kRows;
    const uint32_t out_tiles = m_tiles * Shape::kNTiles;
    (void)out_tiles; // the slab loop below recomputes this per slab
    const uint32_t per_group = Shape::kSwizzleGroup * Shape::kNTiles;

    // Every pipe is in order, so one counter per direction suffices.
    //
    //   MTE2 -> MTE1  ID0  a data slab has landed in L1
    //                 ID1  the whole-K scale pair has landed
    //   MTE1 -> MTE2  ID2  an L1 data set is free to refill
    //                 ID3  the scale buffer is free to refill
    //   MTE1 -> M     ID4  an L0 extract is done
    //   M    -> MTE1  ID5  the cube has released an L0 set
    //   M    -> FIX   ID0  the accumulator is complete
    //   FIX  -> M     ID6  the store has read the accumulator
    //
    // MTE2 runs ahead of MTE1, so without ID3 a tile's scale load lands on top
    // of scales the previous tile is still extracting.
    bool scales_held = false;
    // One slab of rows at a time, each gated on the vector pass having produced
    // it. The tile walk is re-derived per slab from slab_m_tiles, so it cannot
    // address a row the vector half has not written: clamping the swizzle group
    // against m_tiles instead would let mt escape the slab and read nibbles that
    // are still stale, which produces plausible output and passes a smoke test.
    // The first slab is the one nothing overlaps: the cube cannot start until
    // the vector has produced it. FUSED_HEAD_ROWS starts the schedule at
    // slab_rows >> shift and doubles up to slab_rows, so the cube starts after a
    // short slab instead of a full one. Both passes run this identical
    // recurrence over m_total and slab_rows, so the boundaries and the handoff
    // count cannot disagree.
#if FUSED_FINE_HANDOFF
    // one pass over every tile; readiness is consumed inside the loop
    uint32_t slab_size = m_total;
    const uint32_t fine_chunk = first_rows;
    const uint32_t fine_total = (m_total + fine_chunk - 1u) / fine_chunk;
    uint32_t consumed = 0;
#else
    uint32_t slab_size = first_rows;
#endif
    uint32_t slab_index = 0;
    for (uint32_t slab_r0 = 0; slab_r0 < m_total;) {
        const uint32_t slab_rows_now = (m_total - slab_r0) < slab_size ? (m_total - slab_r0) : slab_size;
        const uint32_t slab0 = slab_r0 / Shape::kRows;
        const uint32_t slab_m_tiles = slab_rows_now / Shape::kRows;
        const uint32_t slab_out_tiles = slab_m_tiles * Shape::kNTiles;
#if !FUSED_FINE_HANDOFF
        FUSED_SLAB_CONSUME();
#endif
        // Indexed rather than strided, so a core whose tile index runs past the end
        // still reaches every collective consume below. The flags inside the body
        // are per-core pipe flags, so skipping it unbalances nothing.
        const uint32_t iters = (slab_out_tiles + core_count - 1u) / core_count;
        for (uint32_t iter = 0; iter < iters; ++iter) {
#if FUSED_FINE_HANDOFF
            // Highest m-tile any core can touch this iteration: the swizzle keeps mt
            // inside the group that t_max falls in, and mt never decreases with t.
            {
                const uint32_t t_max = iter * core_count + core_count - 1u;
                const uint32_t grp_end = (t_max / per_group + 1u) * Shape::kSwizzleGroup;
                const uint32_t rows_needed = (grp_end < m_tiles ? grp_end : m_tiles) * Shape::kRows;
                const uint32_t sig_needed = (rows_needed + fine_chunk - 1u) / fine_chunk;
                while (consumed < sig_needed && consumed < fine_total) {
                    FUSED_SLAB_CONSUME();
                    ++consumed;
                    FUSED_FINE_FENCE(consumed);
                }
            }
#endif
            const uint32_t t = iter * core_count + get_block_idx();
            if (t >= slab_out_tiles)
                continue;
            const uint32_t in_group = t % per_group;
            const uint32_t first_mt = (t / per_group) * Shape::kSwizzleGroup;
            const uint32_t group_mts = slab_m_tiles - first_mt < Shape::kSwizzleGroup ? slab_m_tiles - first_mt :
                                                                                        Shape::kSwizzleGroup;
            const uint32_t mt = slab0 + first_mt + in_group % group_mts;
            const uint32_t nt_fwd = in_group / group_mts;
#if FUSED_SERPENTINE
            // Walk n backwards on odd slabs. Every slab re-reads the whole of B, and a
            // slab that starts where the last one finished finds those B tiles still
            // in L2 instead of at the far end of it. nt_fwd is always < kNTiles, both
            // when the swizzle group clamps to a short slab and when it does not, so
            // the reflection stays in range.
            const uint32_t nt = (slab_index & 1u) ? (Shape::kNTiles - 1u - nt_fwd) : nt_fwd;
#else
            const uint32_t nt = nt_fwd;
#endif

            // One expert id per ROW -- per row and not per tile because the cube and
            // the quantizer tile these rows differently, and a per-tile map would mean
            // two different things to the two halves. A tile's owner is the id at its
            // first row; the host pads every expert run so no tile straddles two.
            // B and its scales are (E, N, K) here, one dense weight per expert.
            uint64_t expert_fp4_off = 0u;
            uint64_t expert_scale_off = 0u;
            if constexpr (kGrouped) {
                const uint64_t expert_id = (uint64_t)((__gm__ uint32_t*)expert_gm)[(uint64_t)mt * Shape::kRows];
                const uint64_t expert_elems = expert_id * Shape::kN * Shape::kK;
                expert_fp4_off = expert_elems >> SHIFT_FP4;
                expert_scale_off = expert_elems >> SHIFT_SCALE_FACTOR;
            } else {
                (void)expert_gm;
            }
            __gm__ void* const b_tile_gm = (__gm__ void*)((__gm__ uint8_t*)b_gm + expert_fp4_off);
            __gm__ void* const b_tile_scale_gm = (__gm__ void*)((__gm__ uint8_t*)b_scale_gm + expert_scale_off);

#define MXMM_TILE_GM(kk)                                                                                           \
    AGlobal aGlobal((__gm__ Fp4*)a_gm + (((uint64_t)mt * Shape::kRows * Shape::kK + (uint64_t)(kk)) >> SHIFT_FP4), \
                    DynShape(Shape::kRows, Shape::kSlab));                                                         \
    BGlobal bGlobal(                                                                                               \
        (__gm__ Fp4*)b_tile_gm + (((uint64_t)nt * Shape::kCols * Shape::kK + (uint64_t)(kk)) >> SHIFT_FP4),        \
        DynShape(Shape::kSlab, Shape::kCols));                                                                     \
    (void)0

#define MXMM_FILL_SCALES()                                                                                     \
    do {                                                                                                       \
        AScaleGlobal aScaleGlobal(                                                                             \
            (__gm__ E8m0*)a_scale_gm + (((uint64_t)mt * Shape::kRows * Shape::kK) >> SHIFT_SCALE_FACTOR),      \
            DynShape(Shape::kRows, Shape::kScaleK));                                                           \
        BScaleGlobal bScaleGlobal(                                                                             \
            (__gm__ E8m0*)b_tile_scale_gm + (((uint64_t)nt * Shape::kCols * Shape::kK) >> SHIFT_SCALE_FACTOR), \
            DynShape(Shape::kScaleK, Shape::kCols));                                                           \
        TLOAD<AScaleTile, AScaleGlobal>(aScaleL1, aScaleGlobal);                                               \
        TLOAD<BScaleTile, BScaleGlobal>(bScaleL1, bScaleGlobal);                                               \
    } while (0)

#define MXMM_DRAIN_TO_L0(a1, b1, a0, b0, as0, bs0, sub, tile)           \
    do {                                                                \
        const uint16_t koff_ = (uint16_t)((sub) * BASE_K);              \
        const uint16_t soff_ = (uint16_t)((tile) * Shape::kTileScaleK); \
        TEXTRACT(a0, a1, 0, koff_);                                     \
        TEXTRACT(b0, b1, koff_, 0);                                     \
        TEXTRACT(as0, aScaleL1, 0, soff_);                              \
        TEXTRACT(bs0, bScaleL1, soff_, 0);                              \
    } while (0)

#define MXMM_LOAD(sl, sel)                           \
    do {                                             \
        MXMM_TILE_GM((uint64_t)(sl) * Shape::kSlab); \
        if ((sel) == 0u) {                           \
            TLOAD(aL1, aGlobal);                     \
            TLOAD(bL1, bGlobal);                     \
        } else {                                     \
            TLOAD(aL1b, aGlobal);                    \
            TLOAD(bL1b, bGlobal);                    \
        }                                            \
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);   \
    } while (0)

#define MXMM_EXTRACT(e, a0, b0, as0, bs0)                             \
    do {                                                              \
        const uint32_t e_ = (e);                                      \
        const uint32_t slab_ = e_ / Shape::kSubTiles;                 \
        const uint32_t sub_ = e_ % Shape::kSubTiles;                  \
        if (sub_ == 0u) {                                             \
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);               \
        }                                                             \
        if (slab_ % L1_SETS == 0u) {                                  \
            MXMM_DRAIN_TO_L0(aL1, bL1, a0, b0, as0, bs0, sub_, e_);   \
        } else {                                                      \
            MXMM_DRAIN_TO_L0(aL1b, bL1b, a0, b0, as0, bs0, sub_, e_); \
        }                                                             \
        if (sub_ + 1u == Shape::kSubTiles) {                          \
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);                \
        }                                                             \
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);                       \
    } while (0)

            if (scales_held) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            }
            MXMM_FILL_SCALES();
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            scales_held = true;

            for (uint32_t j = 0u; j < LOOKAHEAD && j < Shape::kSlabs; ++j) {
                MXMM_LOAD(j, j % L1_SETS);
            }
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            for (uint32_t kt = 0; kt < Shape::kCubeTiles; ++kt) {
                const bool odd = (kt & 1u) != 0u;
                if (kt % Shape::kSubTiles == 0u) {
                    const uint32_t slab_ahead = kt / Shape::kSubTiles + LOOKAHEAD;
                    if (slab_ahead < Shape::kSlabs) {
                        if (slab_ahead >= L1_SETS) {
                            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
                        }
                        MXMM_LOAD(slab_ahead, slab_ahead % L1_SETS);
                    }
                }
                if (kt == 0u) {
                    MXMM_EXTRACT(0u, aL0, bL0, aScaleL0, bScaleL0);
                }
                if (kt + 1u < Shape::kCubeTiles) {
                    if (kt >= 1u) {
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                    }
                    if (odd) {
                        MXMM_EXTRACT(kt + 1u, aL0, bL0, aScaleL0, bScaleL0);
                    } else {
                        MXMM_EXTRACT(kt + 1u, aL0b, bL0b, aScaleL0b, bScaleL0b);
                    }
                }
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
                if (odd) {
                    TMATMUL_MX(accL0, accL0, aL0b, aScaleL0b, bL0b, bScaleL0b);
                } else if (kt == 0u) {
                    TMATMUL_MX(accL0, aL0, aScaleL0, bL0, bScaleL0);
                } else {
                    TMATMUL_MX(accL0, accL0, aL0, aScaleL0, bL0, bScaleL0);
                }
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
            }
            for (uint32_t d = 0u; d < L1_SETS && d < Shape::kSlabs; ++d) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
            if constexpr (Shape::kCubeTiles > 1u) {
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
            }
#undef MXMM_TILE_GM
#undef MXMM_FILL_SCALES
#undef MXMM_DRAIN_TO_L0
#undef MXMM_LOAD
#undef MXMM_EXTRACT
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            OutGlobal outGlobal((__gm__ bfloat16_t*)out_gm +
                                ((uint64_t)mt * Shape::kRows * Shape::kN + (uint64_t)nt * Shape::kCols));
            TSTORE(outGlobal, accL0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
        }
        slab_r0 += slab_rows_now;
        slab_size = FUSED_NEXT_SLAB(slab_size, first_rows, slab_rows);
        ++slab_index;
        FUSED_RUNAHEAD_FENCE(slab_index);
    }
#if FUSED_FINE_HANDOFF
    // drain whatever the tile walk did not need, so both halves agree on the
    // count and nothing is left standing at exit
    while (consumed < fine_total) {
        FUSED_SLAB_CONSUME();
        ++consumed;
        FUSED_FINE_FENCE(consumed);
    }
#endif

    if (scales_held) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    }
}
#endif

// What the grouped build tiles M by. This is a real trade, not a free choice:
// the tile is the quantum an expert run is padded to, so a big tile wastes rows
// on lightly-routed experts -- but a 16-row cube tile also does 16x less work
// per tile than a 256-row one, and that costs far more than the padding saves.
// Measured at M=32768: tile 16 runs 2.7x slower than dense, which uses 256.
#ifndef MACAQ_GROUPED_TILE
#define MACAQ_GROUPED_TILE 128u
#endif
constexpr unsigned kGroupedTileDefault = (unsigned)(MACAQ_GROUPED_TILE);
static_assert(kGroupedTileDefault % M_ALIGN == 0u, "the grouped tile must be a whole number of TMATMUL_MX rows");

template <unsigned kN, bool kGrouped = false, unsigned kGroupTile = kGroupedTileDefault>
inline uint32_t pickMTile(uint32_t m)
{
    if constexpr (kGrouped) {
        // Grouped pads every expert run up to a whole tile, so the tile IS the
        // padding quantum: a 256-row tile against a 20-token expert would do twelve
        // times the work it has to. Take the smallest and let the tile count carry
        // the parallelism. NOTE this is what the kernel tiles M by -- it is NOT the
        // alignment a caller pads expert runs to; see fused_w4a4_group_align.
        (void)m;
        return kGroupTile;
    }
    if (m % TILE_M_BIG == 0u && (m / TILE_M_BIG) * (kN / TILE_N) >= TARGET_BLOCKS) {
        return TILE_M_BIG;
    }
    if (m % TILE_M == 0u) {
        return TILE_M;
    }
    return TILE_M_MIN;
}

inline uint32_t pickMRound(uint32_t m)
{
    if (m == 0u)
        return TILE_M_MIN;
    if (m <= TILE_M_MIN)
        return TILE_M_MIN;
    return ((m + TILE_M - 1u) / TILE_M) * TILE_M;
}

} // namespace

template <unsigned kMMax, unsigned kK, unsigned kN, unsigned kBaseM, unsigned kBaseN, bool kGrouped = false>
__global__ AICORE void fused_w4a4(__gm__ void* a_gm, __gm__ void* a_scale_gm, __gm__ void* b_gm,
                                  __gm__ void* b_scale_gm, __gm__ void* out_gm, uint32_t m_total, uint32_t core_count,
                                  uint32_t slab_rows, __gm__ void* x_in_gm, __gm__ void* d_gm, __gm__ void* expert_gm,
                                  __gm__ void* row_src_gm)
{
    const uint32_t first_rows = FUSED_FIRST_SLAB(slab_rows, kK, kGrouped, kBaseM);
    // Both passes walk the same slabs and hit the same number of barriers. A
    // barrier needs every block resident, so block_dim must not exceed the cube
    // core count -- which is 32 on some A5 parts and 36 on others. The launcher
    // enforces it against TARGET_BLOCKS, read off the device at build time.
#if defined(__DAV_CUBE__)
#ifdef FUSED_VEC_ONLY
    // barriers only, so the vector half can be timed with nothing to hide under
    {
        uint32_t bslab = first_rows;
        uint32_t bslab_index = 0;
        for (uint32_t r0 = 0; r0 < m_total;) {
            const uint32_t rows = (m_total - r0) < bslab ? (m_total - r0) : bslab;
            FUSED_SLAB_CONSUME();
            r0 += rows;
            bslab = FUSED_NEXT_SLAB(bslab, first_rows, slab_rows);
            ++bslab_index;
            FUSED_RUNAHEAD_FENCE(bslab_index);
        }
    }
    (void)a_gm;
    (void)a_scale_gm;
    (void)b_gm;
    (void)b_scale_gm;
    (void)out_gm;
    (void)core_count;
#else
    runMxfp4Matmul<TileShape<kMMax, kK, kN, kBaseM, kBaseN>, kGrouped>(a_gm, a_scale_gm, b_gm, b_scale_gm, out_gm,
                                                                       m_total, core_count, slab_rows, expert_gm);
#endif
    (void)x_in_gm;
    (void)d_gm;
#elif defined(__DAV_VEC__)
    // The vector pass WRITES what the cube pass reads: nibbles into a_gm and
    // scales into a_scale_gm. x_in_gm is the bf16 input, on its own pointer.
    // ApplyD=true is the whole online chain -- x*D, then the butterfly, then the
    // quantizer. d_gm holds D repeated across a tile and pre-deinterleaved on the
    // host, which is what FUSED_D_FOLD=2 expects.
    //
    // Rows per tile comes from RowsFor<kK>, the same source the standalone
    // launcher uses, so the two cannot disagree about the tiling.
    __gm__ uint8_t* xin = (__gm__ uint8_t*)x_in_gm;
    __gm__ uint8_t* nib = (__gm__ uint8_t*)a_gm;
    __gm__ uint8_t* scl = (__gm__ uint8_t*)a_scale_gm;
    // How many vector cores do the work, and which one this is.
    //
    // A MIX block carries get_subblockdim() vector cores -- 2 on dav-c310 -- so
    // block_dim N means N*subblockdim AIV. SyncAll.hpp:70 numbers them
    // block_idx*subblockdim + subblockid, which is the only identity that tells
    // the two apart: partitioning by get_block_idx() alone gives both AIVs of a
    // block the same tiles, and they write the same bytes to the same addresses.
    // That is bit-exact, so it passes every correctness gate silently.
    //
    // FUSED_VEC_CORES caps how many are active. The cube is the long pole at
    // ~93 us a slab against the activation's ~40, so there is slack to spend:
    // fewer vector cores means less DMA in flight against the cube's.
    // 0 means all of them.
// How many of the 64 vector cores are active. The right number is set by how
// much cube work there is to hide the activation under, and that scales with N:
// the cube is ~2x the vector per row at N=4096 and ~6x at N=14336. Measured, at
// M=16384 slab 8192: N=4096 wants 32 (416.2 against 450.9 at 48 and 435.7 at
// 24), N=14336 wants 16 (1338.6 against 1353.7 at 32). Past the point where the
// activation hides anyway, extra cores buy latency nobody needs and spend
// bandwidth the cube does. kN is a template parameter, so this costs nothing.
// How many vector cores do the work, as a FRACTION of the ones this part has
// rather than as a count. At small M there are few slabs, so little of the
// activation hides and the right move is to make it fast: all of them. Once it
// hides, the right move is to leave the cube its bandwidth.
//
// Measured on a 64-AIV part at K=N=4096: all 64 win at M=2048 and M=4096 (109.0
// against 113.9), half win at M=8192 (217.1 against 227.9) and at M=16384 (416
// against 472). At N=14336 the cube is ~6x the vector per row and a quarter
// wins (1340.4 against 1358.7).
//
// Written as fractions because the A5 parts differ -- an Ascend950PR_9589 has
// 32 cube cores and so 64 AIV, an Ascend950DT_9592 has 36 and so 72 -- and a
// count tuned on one silently means a different fraction on the other.
#ifndef FUSED_VEC_CORES
// once it hides: half the cores at N<=8192, a quarter beyond it
#define FUSED_VEC_HIDDEN (kN <= 8192u ? aiv_total / 2u : aiv_total / 4u)
#define FUSED_VEC_CORES (m_total <= 4096u ? aiv_total : FUSED_VEC_HIDDEN)
#endif
#ifdef FUSED_VEC_BLOCK_ID
    // the old split, kept to measure what the duplicated write costs
    const uint32_t aiv_total = get_block_num();
    const uint32_t aiv_self = get_block_idx();
#else
    const uint32_t aiv_total = get_block_num() * get_subblockdim();
    const uint32_t aiv_self = get_block_idx() * get_subblockdim() + get_subblockid();
#endif
    // declared after aiv_total, which the default below is a fraction of
    const uint32_t vec_cap = (uint32_t)(FUSED_VEC_CORES);
    const uint32_t vec_count = (vec_cap == 0u || vec_cap > aiv_total) ? aiv_total : vec_cap;
    // Which of them, when only some are active. Contiguous ids 0..vec_count-1
    // all sit in the low blocks, so half the active set lands on half the dies
    // and those dies carry all the traffic. FUSED_VEC_SPREAD takes every
    // stride-th AIV instead, so the active set is spread over every block.
#ifdef FUSED_VEC_SPREAD
    const uint32_t vec_stride = aiv_total / vec_count;
    const bool vec_active = (aiv_self % vec_stride) == 0u;
    const uint32_t vec_id = aiv_self / vec_stride;
#else
    const bool vec_active = aiv_self < vec_count;
    const uint32_t vec_id = aiv_self;
#endif
#if FUSED_FINE_HANDOFF
    uint32_t vslab = first_rows; // uniform, no ramp
#else
    uint32_t vslab = first_rows;
#endif
    uint32_t vslab_index = 0;
    uint32_t vsignals = 0;
    for (uint32_t r0 = 0; r0 < m_total;) {
        const uint32_t rows = (m_total - r0) < vslab ? (m_total - r0) : vslab;
#ifndef FUSED_CUBE_ONLY
        if (vec_active) {
            // x advances by the SOURCE row width, which is twice kK when SwiGLU is
            // folded in -- the nibbles and scales still advance by the output width.
            // Getting this wrong is invisible until m_total exceeds one vslab,
            // because the first slab starts at r0 = 0 where the two agree.
            //
            // Gathering, it does not advance at all: the map holds absolute row
            // indices into the whole activation, and r0 reaches it as row_base.
            quant_tiles<kK, RowsFor<kK>::value, DEF_BUFFERS, DEF_PREFETCH, true, kGrouped>(
                FUSED_GATHER_IN ? xin : xin + (uint64_t)r0 * kK * 2u * (FUSED_SWIGLU_IN ? 2u : 1u),
                nib + (uint64_t)r0 * (kK / 2u), scl + (uint64_t)r0 * (kK / SCALE_FACTOR), rows, d_gm, vec_count, vec_id,
                expert_gm, r0, row_src_gm);
        }
#else
        (void)xin;
        (void)nib;
        (void)scl;
        (void)rows;
        (void)d_gm;
        (void)vec_count;
        (void)vec_id;
#endif
        FUSED_SLAB_PRODUCED();
        ++vsignals;
        FUSED_FINE_FENCE(vsignals);
        r0 += rows;
#if !FUSED_FINE_HANDOFF
        vslab = FUSED_NEXT_SLAB(vslab, first_rows, slab_rows);
#endif
        ++vslab_index;
        FUSED_RUNAHEAD_FENCE(vslab_index);
    }
    (void)b_gm;
    (void)b_scale_gm;
    (void)out_gm;
    (void)core_count;
#else
    (void)a_gm;
    (void)a_scale_gm;
    (void)b_gm;
    (void)b_scale_gm;
    (void)out_gm;
    (void)m_total;
    (void)core_count;
    (void)slab_rows;
    (void)x_in_gm;
    (void)d_gm;
    (void)expert_gm;
#endif
}

namespace {

template <unsigned kK, unsigned kN, bool kGrouped = false, unsigned kGroupTile = kGroupedTileDefault>
inline void launchFused(uint32_t blockDim, void* stream, uint8_t* a_gm, uint8_t* a_scale_gm, uint8_t* b_gm,
                        uint8_t* b_scale_gm, uint8_t* out_gm, uint32_t m, uint32_t k, uint32_t n, uint32_t slab_rows,
                        uint8_t* x_gm, uint8_t* d_gm, uint8_t* expert_gm, uint8_t* row_src_gm)
{
    // The host must reject what has no instantiation: returning quietly hands
    // the caller an untouched output buffer back.
    if (blockDim == 0u)
        return;
    if (k != kK || n != kN)
        return; // the dispatcher already matched; belt and braces
    if (m == 0u || m % TILE_M_MIN != 0u || m > TEST_M_MAX)
        return;
    // A cross-core barrier needs every block resident: ask for more blocks than
    // there are cube cores and the surplus never starts, the barrier is never
    // reached, and the kernel traps rather than answering. TARGET_BLOCKS is that
    // count, resolved at build time rather than written in. The host reads
    // cube_core_num and caps it at the 32 an A5 carries, because an
    // Ascend950DT_9592 reports 36 -- four cores that are not there to launch on.
    if (blockDim > TARGET_BLOCKS)
        return;
    // The vector pass reads these; null would be a wrong answer, not a skip.
    if (x_gm == nullptr || d_gm == nullptr)
        return;
    if constexpr (kGrouped) {
        // Without the map every tile would read expert 0 -- a plausible wrong answer
        // rather than a missing one, which is the worse failure.
        if (expert_gm == nullptr)
            return;
    }
#if FUSED_GATHER_IN
    // Same reasoning: without the row map the quantizer would read row 0 for
    // every row, which computes something rather than nothing.
    if (row_src_gm == nullptr)
        return;
#endif
    // NEVER guard this launch with a device-pass macro.
    const uint32_t tile = pickMTile<kN, kGrouped, kGroupTile>(m);
    // A slab that is not whole output tiles would leave a silent tail, and one
    // that is not a whole number of slabs would put the two passes on different
    // barrier counts -- which hangs rather than answering wrongly.
    if (slab_rows == 0u || slab_rows % tile != 0u)
        return;
    if (m % slab_rows != 0u)
        return;
    if constexpr (kGrouped) {
        if (slab_rows % MACAQ_ROW_QUANTUM(kK, kGroupTile) != 0u)
            return;
    }
    // Every later slab is a whole multiple of the first, or a tail of m, so
    // checking the first covers the schedule.
    const uint32_t first_rows = FUSED_FIRST_SLAB(slab_rows, kK, kGrouped, kGroupTile);
    if (first_rows == 0u || first_rows % tile != 0u)
        return;
    if (tile == TILE_M_BIG) {
        fused_w4a4<TEST_M_MAX, kK, kN, TILE_M_BIG, TILE_N, kGrouped><<<blockDim, nullptr, stream>>>(
            a_gm, a_scale_gm, b_gm, b_scale_gm, out_gm, m, blockDim, slab_rows, x_gm, d_gm, expert_gm, row_src_gm);
    } else if (tile == TILE_M) {
        fused_w4a4<TEST_M_MAX, kK, kN, TILE_M, TILE_N, kGrouped><<<blockDim, nullptr, stream>>>(
            a_gm, a_scale_gm, b_gm, b_scale_gm, out_gm, m, blockDim, slab_rows, x_gm, d_gm, expert_gm, row_src_gm);
    } else {
        fused_w4a4<TEST_M_MAX, kK, kN, TILE_M_MIN, TILE_N, kGrouped><<<blockDim, nullptr, stream>>>(
            a_gm, a_scale_gm, b_gm, b_scale_gm, out_gm, m, blockDim, slab_rows, x_gm, d_gm, expert_gm, row_src_gm);
    }
}

// ------------------------------------------------------------------ combine
// The weighted sum that turns an expert-ordered (rows, N) into a (tokens, N).
//
// A core owns OUTPUT TOKENS, not input rows. For each of its tokens it gathers
// that token's top_k rows -- wherever the routing put them -- accumulates them
// in UB, and stores once. Huawei's own MoeFinalizeRouting is built the same
// way, and the reason is worth recording: the obvious shape, scattering each
// input row to its token, needs a per-row scattered store with accumulate, and
// a cube tile cannot be sliced a row at a time to do it. Owning the output
// side turns the scatter into a gather and the accumulate into plain adds, so
// there are no atomics, no pre-zeroed output, and the result does not depend
// on the order cores happen to finish in.
//
// Padding rows are never touched: the slot map is indexed token-major over the
// T*top_k real routed slots, so what the routing padded to fill a tile simply
// does not appear here.
//
// bf16 throughout. Accumulating in fp32 was measured to cost 2.1x and change
// nothing -- both land one bf16 ulp from an fp32 reference, and that ulp comes
// from the multiply and the output dtype rather than from the summation.
template <unsigned N>
__global__ AICORE void macaq_moe_combine(__gm__ void* y_gm, __gm__ void* out_gm, __gm__ void* slot_gm,
                                         __gm__ void* w_gm, uint32_t tokens, uint32_t top_k)
{
#ifdef __DAV_VEC__
    static_assert(N % B16_LANES == 0, "N must be whole registers");
    constexpr uint32_t CHUNKS = N / B16_LANES;
    // acc, then two staging slots so the next row's DMA overlaps this row's
    // accumulate. Serialized, the loads dominate: every one of the top_k rows
    // waits for the previous add, and the whole kernel runs at DMA latency
    // rather than DMA bandwidth.
    __ubuf__ uint16_t* acc = (__ubuf__ uint16_t*)(uintptr_t)0;
    __ubuf__ uint16_t* stage[2] = {acc + N, acc + 2u * N};
    constexpr uint32_t STAGE_B[2] = {N * 2u, N * 4u};
    // Two flags per slot, not one. `ready` says the DMA landed; `free` says the
    // accumulate is done with it, so the next DMA may overwrite. With only
    // `ready`, the prefetch for k+1 races the accumulate of k-1 -- which shares
    // that slot -- and the answer comes out plausible but wrong for exactly the
    // routings where top_k is large enough to wrap.
    const event_t ready[2] = {EVENT_ID0, EVENT_ID1};
    const event_t freed[2] = {EVENT_ID4, EVENT_ID5};
    const uint32_t core = get_block_idx(), ncore = get_block_num();
    set_flag(PIPE_V, PIPE_MTE2, freed[0]);
    set_flag(PIPE_V, PIPE_MTE2, freed[1]);

    // not a lambda: [aicore] code cannot call one
    __gm__ uint32_t* const slots = (__gm__ uint32_t*)slot_gm;
    __gm__ bfloat16_t* const weights = (__gm__ bfloat16_t*)w_gm;

    for (uint32_t tok = core; tok < tokens; tok += ncore) {
        __VEC_SCOPE__
        {
            uint32_t lanes = B16_LANES;
            MaskReg all = CreatePredicate<bfloat16_t>(lanes);
            vector_u16 z;
            vdup((vector_bf16&)z, (bfloat16_t)0.0f, all, MODE_ZEROING);
            for (uint16_t c = 0; c < (uint16_t)CHUNKS; ++c)
                vsts(z, acc + (uint32_t)c * B16_LANES, 0, NORM_B16, all);
            mem_bar(VST_VLD);
        }
        // first row in flight before the loop body runs at all
        wait_flag(PIPE_V, PIPE_MTE2, freed[0]);
        move_tile<bfloat16_t, N, true>(slots[tok * top_k], STAGE_B[0], y_gm);
        set_flag(PIPE_MTE2, PIPE_V, ready[0]);
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t cur = k & 1u, nxt = cur ^ 1u;
            if (k + 1u < top_k) {
                wait_flag(PIPE_V, PIPE_MTE2, freed[nxt]);
                move_tile<bfloat16_t, N, true>(slots[tok * top_k + k + 1u], STAGE_B[nxt], y_gm);
                set_flag(PIPE_MTE2, PIPE_V, ready[nxt]);
            }
            const bfloat16_t wk = weights[tok * top_k + k];
            wait_flag(PIPE_MTE2, PIPE_V, ready[cur]);
            __VEC_SCOPE__
            {
                uint32_t lanes = B16_LANES;
                MaskReg all = CreatePredicate<bfloat16_t>(lanes);
                vector_u16 a, s;
                for (uint16_t c = 0; c < (uint16_t)CHUNKS; ++c) {
                    const uint32_t off = (uint32_t)c * B16_LANES;
                    vlds(a, acc + off, 0, NORM);
                    vlds(s, stage[cur] + off, 0, NORM);
                    // acc += row * weight. vaxpy would be one instruction but takes
                    // neither this register form nor a bf16 scalar on A5.
                    vmuls((vector_bf16&)s, (vector_bf16&)s, wk, all);
                    vadd((vector_bf16&)a, (vector_bf16&)a, (vector_bf16&)s, all);
                    vsts(a, acc + off, 0, NORM_B16, all);
                }
                mem_bar(VST_VLD);
            }
            set_flag(PIPE_V, PIPE_MTE2, freed[cur]);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        move_tile<bfloat16_t, N, false>(tok, 0u, out_gm);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        // the slot the last k did not free: top_k==1 never touches slot 1
        if (top_k == 1u) {
            set_flag(PIPE_V, PIPE_MTE2, freed[1]);
            wait_flag(PIPE_V, PIPE_MTE2, freed[1]);
        }
    }
    wait_flag(PIPE_V, PIPE_MTE2, freed[0]);
    wait_flag(PIPE_V, PIPE_MTE2, freed[1]);
#else
    (void)y_gm;
    (void)out_gm;
    (void)slot_gm;
    (void)w_gm;
    (void)tokens;
    (void)top_k;
#endif
}

} // namespace

} // namespace MacaqCommon
} // namespace ascend_ops

#endif // MACAQ_COMMON_MACAQ_W4A4_KERNEL_IMPL_HPP
