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
 * \file fast_hadamard_twosided.cpp
 * \brief Radix-sqrt(N) fast Hadamard transform (fp16) on the cube unit, as two matrix products.
 *
 * Y = H_R * X * H_C, out-of-place, exposed as
 *     torch.ops.ascend_ops_nn.fast_hadamard_twosided(x, out)
 *
 * README.md has the factorization, the (R, C) splits, the supported sizes and the
 * measurements. Three of its consequences the code below rests on:
 *
 * - H_N = H_R (x) H_C for N = R * C in Sylvester (natural) ordering, so for a sample read as
 *   an R x C row-major matrix X, Y = H_R * X * H_C read back row-major is the length-N
 *   transform in natural order.
 * - A tile is S consecutive samples, in GM one contiguous (S*R x C) matrix. Neither multiply
 *   mixes the other's axis, so two TMATMULs transform the tile whatever S is. Between them the
 *   per-sample blocks move from a vertical stack to a horizontal one: free at C == 16 (one NZ
 *   block-column, the same bytes), else S TEXTRACTs into one (R x S*C) L1 tile plus S
 *   per-sample stores.
 * - Both GM legs may read through an NZ view (TileLayout::kNzGm), one contiguous burst instead
 *   of the ND2NZ gather. That is correct at C == 16, where the NZ image IS the row-major bytes,
 *   and at S == 1, where ND and NZ differ by a permutation of the BIT FIELDS of the byte index,
 *   under which H[i][j] = (-1)^popcount(i & j) is invariant, so an NZ load and an NZ store
 *   cancel. S > 1 at C > 16 keeps the gather.
 *
 * One translation unit holds the whole op: the pto-ISA device kernel, the host layer that
 * builds the two factor operand buffers and picks the launch grid, the <<<>>> launch on
 * torch_npu's current stream, and the TORCH_LIBRARY registration.
 */

#include "experimental/matmul/common/fast_hadamard/op_includes.hpp"
#include "experimental/matmul/common/fast_hadamard/cube_tile_common.hpp"
#include "experimental/matmul/common/fast_hadamard/hadamard_operands.hpp"

namespace ascend_ops {
namespace FastHadamardTwosided {
using namespace pto;
namespace Common = ascend_ops::FastHadamardCube;

// ---- Tunables. The case table is read by BOTH the device dispatch and the host operand/
// ---- launch-grid layer, so the two cannot drift apart. See the README for the measurements.

// The S each size carries below is its TALL tile. A tile is S samples, so the tile height caps
// usable cores at ceil(batch / S), and below that cap the tall tile is the wrong one. Every
// size therefore carries S, S/2 and S/4 and picks between them on the tile count the batch
// yields: S above TILES_TALL tall tiles, else S/2 above TILES_MID mid tiles, else S/4. Sizes
// where a level repeats a value compile the pick away with `if constexpr`.
constexpr uint32_t TILES_TALL = 16;
// Not the same count as the upper crossover, which is why one constant cannot serve both
// levels.
constexpr uint32_t TILES_MID = 6;

// Apply a stage's factor as H_f = H_acc (x) H_mat with H_mat of size M, so the matmul is
// M-sized and the sum over blocks runs in the L0C accumulator. Same MAC count, smaller
// per-matmul slot, and slower -- used only where there is no dense form at all: N = 32768,
// whose H_C alone fills L0B. M must divide its factor and be a multiple of 16, the cube's
// fractal size. The host operand buffers carry +-H_M for it, so the two MUST agree; one
// constant drives both sides here.
constexpr uint32_t BLOCK_M = 64;

// N, R, C, tall tile. S*N <= 16384 keeps both L0C accumulators inside 128 KB, which is what
// fixes the S column. The balanced split minimises MACs -- the cost is N * (R + C) per sample
// -- but C == 16 is what makes BOTH GM legs conversion-free at any S (TileLayout::kNzGm), so
// the two objectives compete at 512 and 1024 and which wins is a measurement.
#define FAST_HADAMARD_TWOSIDED_CASES(X) \
    X(256, 16, 16, 32)                  \
    X(512, 32, 16, 16)                  \
    X(1024, 64, 16, 8)                  \
    X(2048, 32, 64, 4)                  \
    X(4096, 64, 64, 2)                  \
    X(8192, 64, 128, 1)                 \
    X(16384, 128, 128, 1)               \
    X(32768, 128, 256, 1)

// Whole-table invariants. Every size-dependent static_assert elsewhere is inside
// TileLayout<R, C, S> and so only covers the (R, C, S) triples that get instantiated; these
// cover the table itself, which is what a new row is added to.
#define FAST_HADAMARD_TWOSIDED_TABLE_ASSERT(NVal, RVal, CVal, STall)                            \
    static_assert(((NVal) & ((NVal) - 1)) == 0, "case table N must be a power of two");         \
    static_assert((RVal) * (CVal) == (NVal), "the Kronecker factors must multiply to N");       \
    static_assert((RVal) % 16 == 0 && (CVal) % 16 == 0, "both factors must be whole fractals"); \
    static_assert((STall) >= 1 && ((STall) & ((STall) - 1)) == 0,                               \
                  "the tile tiers halve twice, so S must be a power of two");

FAST_HADAMARD_TWOSIDED_CASES(FAST_HADAMARD_TWOSIDED_TABLE_ASSERT)

#undef FAST_HADAMARD_TWOSIDED_TABLE_ASSERT

#if defined(__CHECK_FEATURE_AT_PRECOMPILE) || (__CCE_AICORE__ == 220 && defined(__DAV_C220_CUBE__))

namespace {

// A credit on (src pipe, dst pipe, id) says either that data has landed or that a resource is
// free again. One id must never carry two set_flag channels out of the same SOURCE pipe, or
// the wrong waiter takes a mid-loop credit. The shallow path, one id per channel:
//
//   EV_X0/X1   MTE2->MTE1  an L1 X slot is filled
//              MTE1->MTE2  that same slot is free again
//   EV_ACC     FIX->M      the output accumulator is free, the stores read it
//   EV_SWB     M->MTE1     the left multiply's L1 T slice is free
//   EV_SWA0/1  M->MTE1     the right multiply's L0A slot is free
//   EV_SRA0/1  MTE1->M     that same L0A slot is staged
//
#define EV_X0 EVENT_ID1
#define EV_X1 EVENT_ID2
#define EV_ACC EVENT_ID3
#define EV_SWB EVENT_ID3
#define EV_SWA0 EVENT_ID4
#define EV_SWA1 EVENT_ID5
#define EV_SRA0 EVENT_ID6
#define EV_SRA1 EVENT_ID7

// The deep ring, read the same way. Phase A's id carries three channels and phase B's two,
// each out of a different source pipe, so the rule holds. The suffix is the tile parity --
// two tiles are in flight.
//
//   EV_D0..3   MTE2->MTE1  a ring slot is filled
//              MTE1->MTE2  that same slot is free again
//   EV_PA0/1   MTE1->M     the X tile is staged in L0A
//              M->FIX      the accumulator holds X * H_C
//              FIX->MTE1   T is parked in L1
//   EV_PB0/1   MTE1->M     T is staged in L0B
//              M->FIX      the accumulator holds H_R * T
#define EV_D0 EVENT_ID0
#define EV_D1 EVENT_ID1
#define EV_D2 EVENT_ID2
#define EV_D3 EVENT_ID3
#define EV_PA0 EVENT_ID4
#define EV_PA1 EVENT_ID5
#define EV_PB0 EVENT_ID6
#define EV_PB1 EVENT_ID7

// Intra-tile sequencing. Id 0 is correct because every set_flag/wait_flag pair below sits in a
// shallow body or in
// LoadHadamardFactors, and those spend ids 1-7 only.
#define EV_SEQ EVENT_ID0

// Buffer map. The factor addresses must not depend on S: the factors are loaded once and
// reused by every tile size the dispatch picks.
template <uint32_t R, uint32_t C, uint32_t S>
struct TileLayout {
    static constexpr uint32_t kN = R * C;
    static constexpr uint32_t kStackRows = S * R;
    static constexpr uint32_t kTileElems = S * R * C;
    static constexpr unsigned kTileBytes = kTileElems * sizeof(half);
    static constexpr unsigned kAccBytes = kTileElems * sizeof(float);

    // Does the DENSE SHALLOW path fit? That is the fallback every size has, so it -- not the
    // deep path -- decides whether blocking is needed at all.
    static constexpr bool kDenseShallowFits = Common::TwosidedDenseShallowFits(R, C, S);
    static constexpr bool kBlockIt = !kDenseShallowFits;

    // Both GM legs use the NZ view or neither -- ONE predicate read by every load and store
    // site, because at C > 16 the two only cancel as a pair. Never on the blocked path, whose
    // stores are row SUB-BLOCKS: the accumulator-to-NZ store takes the block-column stride
    // from the shape, so it can only write a whole NZ tile.
    static constexpr bool kNzGm = (C == Common::FRACTAL_SIZE) || (S == 1 && !kBlockIt);

    static constexpr uint32_t kMa = Common::MatSubFactor(R, BLOCK_M, kBlockIt);
    static constexpr uint32_t kMb = Common::MatSubFactor(C, BLOCK_M, kBlockIt);
    // Blocks of each factor, and whether that makes a stage blocked: phase A is the right
    // multiply by H_C, phase B the left multiply by H_R.
    static constexpr uint32_t kR1 = R / kMa;
    static constexpr uint32_t kC1 = C / kMb;
    static_assert(kR1 * kMa == R && kC1 * kMb == C, "M must divide its factor");
    static_assert(kMa % Common::FRACTAL_SIZE == 0 && kMb % Common::FRACTAL_SIZE == 0, "M must be 16-aligned");
    static constexpr bool kBlkA = Common::FactorIsBlocked(C, BLOCK_M, kBlockIt);
    static constexpr bool kBlkB = Common::FactorIsBlocked(R, BLOCK_M, kBlockIt);
    static_assert(kBlkA == (kC1 > 1) && kBlkB == (kR1 > 1), "blocked predicate disagrees with the block count");

    // R == C makes H_R and H_C the SAME Sylvester matrix, so ONE L1 copy feeds both L0A and
    // L0B and the second GM read goes away. H is symmetric, so the left operand needs no
    // transpose. Unblocked only: a blocked side reads +-H_M from its own offset instead.
    static constexpr bool kShareHf = (R == C) && !kBlkA && !kBlkB;

    // At C == 16 each sample's (R x 16) block is ONE NZ block-column of R/16 fractals, so the
    // vertical stack of S samples IS their horizontal concatenation, for ANY R. That is what
    // lets phase B read the turnaround "wide" as (R x S*C) and store the tile whole.
    static_assert(C != Common::FRACTAL_SIZE || R % Common::FRACTAL_SIZE == 0, "C == 16 needs a 16-aligned R");

    // Only where blocking is active, so every unblocked size keeps its offsets.
    static constexpr bool kAlias = (kC1 > 1 || kR1 > 1);

    // Operands, resident for the whole kernel: +-H_M when blocked, else H itself.
    static constexpr unsigned kOpABytes = kBlkB ? 2 * kMa * kMa * sizeof(half) : R * R * sizeof(half);
    static constexpr unsigned kOpBBytes = kBlkA ? 2 * kMb * kMb * sizeof(half) : C * C * sizeof(half);
    // Per-matmul data slices: phase A's lives in L0A, phase B's in L0B.
    static constexpr unsigned kSliceA = S * R * kMb * sizeof(half);
    static constexpr unsigned kSliceB = kMa * S * C * sizeof(half);

    // Two L0A slices let MTE1 stage block i+1 under M's block i. Phase A only: two of phase
    // B's wider slices plus the operand overflow L0B.
    static constexpr uint32_t kSlotsA = (kBlkA && kOpABytes + 2 * kSliceA <= Common::L0AB_BYTES) ? 2U : 1U;

    // Two of every intermediate plus a 4-deep X ring. `!kBlockIt` is load-bearing: the deep
    // path is dense, so the sizes measured here are too.
    static constexpr bool kDbuf = !kBlockIt && R * R * sizeof(half) + 2 * kTileBytes <= Common::L0AB_BYTES &&
                                  C * C * sizeof(half) + 2 * kTileBytes <= Common::L0AB_BYTES &&
                                  4 * kAccBytes <= Common::L0C_BYTES &&
                                  (R * R + C * C) * sizeof(half) + 6 * kTileBytes <= Common::L1_BYTES;

    static constexpr unsigned kXSlots = kDbuf ? 4 : 2;
    static constexpr unsigned kBuf = kDbuf ? 2 : 1;

    // Cannot fire today -- M is clamped to the factor at C == 16 -- and is here to catch a
    // future case-table entry that breaks it.
    static_assert(!(kC1 > 1 || kR1 > 1) || C != Common::FRACTAL_SIZE,
                  "the C == 16 bodies are dense and would read +-H_M as H");

    // L1: the two factors, the X ring, then the T turnaround slots.
    static constexpr unsigned kL1Hl = 0;
    static constexpr unsigned kL1Hc = kL1Hl + kOpABytes;
    static constexpr unsigned kL1X = kL1Hc + kOpBBytes;
    static constexpr unsigned kL1XSlot = kTileBytes;
    static constexpr unsigned kL1T = kL1X + kXSlots * kL1XSlot;
    static_assert(kL1T + kBuf * kTileBytes <= Common::L1_BYTES, "L1 overflow");

    static constexpr unsigned XSlot(uint32_t slot) { return kL1X + slot * kL1XSlot; }

    static constexpr unsigned L1T(bool par) { return kL1T + (par ? kTileBytes : 0); }

    // L0A: H_R, then the stacked X tile.
    static constexpr unsigned kL0aHl = 0;
    static constexpr unsigned kL0aX = kL0aHl + kOpABytes;
    static constexpr unsigned kL0aSlot = (C == Common::FRACTAL_SIZE) ? kTileBytes : kSliceA;
    static_assert(kL0aX + kBuf * kL0aSlot <= Common::L0AB_BYTES, "L0A overflow");
    static constexpr unsigned L0aX(bool par) { return kL0aX + (par ? kL0aSlot : 0); }
    // Operand slot: 0 is +H_Ma, 1 is -H_Ma (and 0 is H_R when dense).
    static constexpr unsigned L0aOp(uint32_t neg) { return kL0aHl + (kBlkB ? neg * kMa * kMa * sizeof(half) : 0U); }

    // L0B: H_C, then the concatenated T tile.
    static constexpr unsigned kL0bHc = 0;
    static constexpr unsigned kL0bT = kL0bHc + kOpBBytes;
    static constexpr unsigned kL0bSlot = (C == Common::FRACTAL_SIZE) ? kTileBytes : kSliceB;
    static_assert(kL0bT + kBuf * kL0bSlot <= Common::L0AB_BYTES, "L0B overflow");
    static constexpr unsigned L0bT(bool par) { return kL0bT + (par ? kL0bSlot : 0); }
    static constexpr unsigned L0bOp(uint32_t neg) { return kL0bHc + (kBlkA ? neg * kMb * kMb * sizeof(half) : 0U); }

    // L0C: the stacked accumulator then the concatenated one, as a pair, so the deep path's
    // two tiles in flight get [stack|cat][stack|cat].
    static constexpr unsigned kL0cStack = 0;
    static constexpr unsigned kL0cCat = kL0cStack + kAccBytes;
    // With kAlias the cat accumulator shares the stack one's space, halving L0C.
    static constexpr unsigned kAccPair = (kAlias ? 1U : 2U) * kAccBytes;
    static_assert(kBuf * kAccPair <= Common::L0C_BYTES, "L0C overflow");
    static constexpr unsigned L0cStack(bool par) { return (par ? kAccPair : 0); }
    static constexpr unsigned L0cCat(bool par) { return (par ? kAccPair : 0) + (kAlias ? 0U : kAccBytes); }
    // Output block a of the blocked phase B: an L0C tile is block-COLUMN-major, so kR1
    // separate (Ma x S*C) accumulators are contiguous where a row slice of one tall tile would
    // be strided.
    static constexpr unsigned L0cCatBlock(bool par, uint32_t a)
    {
        return L0cCat(par) + a * kMa * S * C * sizeof(float);
    }
    // Column block j of phase A's accumulator: whole 16-column groups, which are contiguous in
    // an L0C tile.
    static constexpr unsigned L0cStackBlock(bool par, uint32_t j)
    {
        return L0cStack(par) + j * kMb * kStackRows * sizeof(float);
    }
};

// GM -> L1 -> L0A/L0B for the two Hadamard factors, once per core; both stay resident. Both
// legs read through the NZ view and the HOST stores the operands pre-fractalised to match (see
// FillHadamard); an ND read of a (W x W) factor is a 2W-byte-per-row gather that every core
// would pay before its first tile.
//
// S is a template parameter although no address here depends on it: the blocking decision
// does, and loading the factors under a different decision from the tile bodies' would stage
// dense H where they expect +-H_M.
template <uint32_t R, uint32_t C, uint32_t S>
AICORE void LoadHadamardFactors(__gm__ half* h_left, __gm__ half* h_right)
{
    using L = TileLayout<R, C, S>;

    // Each buffer holds exactly the form its stage reads -- H_f, or the +-H_M pair -- starting
    // at offset 0 either way (see HadamardOperandBuffer on the host).
    if constexpr (L::kBlkB) {
        for (uint32_t neg = 0; neg < 2; ++neg) {
            Common::MatTile<L::kMa, L::kMa> hl_l1;
            TASSIGN(hl_l1, L::kL1Hl + neg * L::kMa * L::kMa * sizeof(half));
            __gm__ half* src = h_left + neg * L::kMa * L::kMa;
            Common::GmNz<L::kMa, L::kMa> hl_gm(src);
            TASSIGN(hl_gm, src);
            TLOAD(hl_l1, hl_gm);
        }
    } else {
        Common::MatTile<R, R> hl_l1;
        TASSIGN(hl_l1, L::kL1Hl);
        Common::GmNz<R, R> hl_gm(h_left);
        TASSIGN(hl_gm, h_left);
        TLOAD(hl_l1, hl_gm);
    }
    if constexpr (L::kBlkA) {
        for (uint32_t neg = 0; neg < 2; ++neg) {
            Common::MatTile<L::kMb, L::kMb> hc_l1;
            TASSIGN(hc_l1, L::kL1Hc + neg * L::kMb * L::kMb * sizeof(half));
            __gm__ half* src = h_right + neg * L::kMb * L::kMb;
            Common::GmNz<L::kMb, L::kMb> hc_gm(src);
            TASSIGN(hc_gm, src);
            TLOAD(hc_l1, hc_gm);
        }
    } else if constexpr (!L::kShareHf) {
        Common::MatTile<C, C> hc_l1;
        TASSIGN(hc_l1, L::kL1Hc);
        Common::GmNz<C, C> hc_gm(h_right);
        TASSIGN(hc_gm, h_right);
        TLOAD(hc_l1, hc_gm);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EV_SEQ);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EV_SEQ);

    if constexpr (L::kBlkB) {
        for (uint32_t neg = 0; neg < 2; ++neg) {
            Common::MatTile<L::kMa, L::kMa> hl_l1;
            TileLeft<half, L::kMa, L::kMa> hl_l0;
            TASSIGN(hl_l1, L::kL1Hl + neg * L::kMa * L::kMa * sizeof(half));
            TASSIGN(hl_l0, L::L0aOp(neg));
            TMOV(hl_l0, hl_l1);
        }
    } else {
        Common::MatTile<R, R> hl_l1;
        TileLeft<half, R, R> hl_l0;
        TASSIGN(hl_l1, L::kL1Hl);
        TASSIGN(hl_l0, L::kL0aHl);
        TMOV(hl_l0, hl_l1);
    }
    if constexpr (L::kBlkA) {
        for (uint32_t neg = 0; neg < 2; ++neg) {
            Common::MatTile<L::kMb, L::kMb> hc_l1;
            TileRight<half, L::kMb, L::kMb> hc_l0;
            TASSIGN(hc_l1, L::kL1Hc + neg * L::kMb * L::kMb * sizeof(half));
            TASSIGN(hc_l0, L::L0bOp(neg));
            TMOV(hc_l0, hc_l1);
        }
    } else {
        Common::MatTile<C, C> hc_l1;
        TileRight<half, C, C> hc_l0;
        TASSIGN(hc_l1, L::kShareHf ? L::kL1Hl : L::kL1Hc);
        TASSIGN(hc_l0, L::kL0bHc);
        TMOV(hc_l0, hc_l1);
    }
    set_flag(PIPE_MTE1, PIPE_M, EV_SEQ);
    wait_flag(PIPE_MTE1, PIPE_M, EV_SEQ);
}

// One column block of the blocked shallow right multiply.
template <uint32_t R, uint32_t C, uint32_t S, uint32_t Slot, uint32_t P, event_t EvRdy, event_t EvWar>
AICORE void ShallowBlockA(uint32_t i);

// GM -> L1 for one tile, signalled MTE2->MTE1 on EvX; `wait_slot` takes the slot's free-again
// credit first.
template <uint32_t R, uint32_t C, uint32_t S, uint32_t Slot, event_t EvX>
AICORE void IssueTileLoad(__gm__ half* x, uint32_t sample, uint32_t rows, bool wait_slot)
{
    using L = TileLayout<R, C, S>;

    if (wait_slot) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EvX);
    }

    __gm__ half* x_tile = x + sample * L::kN;

    // At most ONE tile per core is ever short, so this runs once a launch.
    if constexpr (S > 1) {
        if (rows != S) {
            // Masked, but on the SAME layout the full tile uses.
            Common::MatTileV<L::kStackRows, C, DYNAMIC> x_l1;
            TASSIGN(x_l1, L::XSlot(Slot));
            x_l1.SetValidRow(rows * R);
            if constexpr (L::kNzGm) {
                Common::GmNzDyn<L::kStackRows, C> x_gm(x_tile);
                TASSIGN(x_gm, x_tile);
                x_gm.template SetShape<GlobalTensorDim::DIM_2>(rows * R / Common::FRACTAL_SIZE);
                TLOAD(x_l1, x_gm);
            } else {
                Common::GmTileDyn<L::kStackRows, C> x_gm(x_tile);
                TASSIGN(x_gm, x_tile);
                x_gm.template SetShape<GlobalTensorDim::DIM_3>(rows * R);
                TLOAD(x_l1, x_gm);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, EvX);
            return;
        }
    }

    Common::MatTile<L::kStackRows, C> x_l1;
    TASSIGN(x_l1, L::XSlot(Slot));

    if constexpr (L::kNzGm) {
        Common::GmNz<L::kStackRows, C> x_gm(x_tile);
        TASSIGN(x_gm, x_tile);
        TLOAD(x_l1, x_gm);
    } else {
        Common::GmTile<L::kStackRows, C> x_gm(x_tile);
        TASSIGN(x_gm, x_tile);
        TLOAD(x_l1, x_gm);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EvX);
}

// Y[sample .. sample+S) = H_R * X * H_C, for a tile already loaded into slot Pong.
template <uint32_t R, uint32_t C, uint32_t S, bool Pong, event_t EvX>
AICORE void HadamardTile(__gm__ half* y, uint32_t sample, bool free_slot, bool wait_acc, bool free_acc)
{
    using L = TileLayout<R, C, S>;
    constexpr uint32_t kStackRows = L::kStackRows;

    Common::MatTile<kStackRows, C> x_l1;
    TASSIGN(x_l1, L::XSlot(Pong ? 1U : 0U));
    wait_flag(PIPE_MTE2, PIPE_MTE1, EvX);

    // Every C == 16 row has kDbuf and takes the deep ring, so the cat body lives only in
    // TilePhaseA/TilePhaseB and adding such a size must not compile.
    static_assert(C != Common::FRACTAL_SIZE, "a shallow C == 16 size would need the cat body here");
    if constexpr (L::kBlkA || L::kBlkB) {
        // Blocked shallow body: the same two multiplies as below, applied as blocks against a
        // resident +-H_M so neither factor is ever in L0A or L0B whole.
        constexpr uint32_t kSlot = Pong ? 1U : 0U;

        if constexpr (L::kAlias) {
            // The two accumulators share one L0C range here, so the previous tile's stores
            // must drain before this tile's FIRST matmul.
            if (wait_acc) {
                wait_flag(PIPE_FIX, PIPE_M, EV_ACC);
            }
        }

        // --- right multiply: X * H_C, as kC1 column blocks summed in L0C ---
        for (uint32_t i = 0; i < L::kC1; ++i) {
            if constexpr (L::kSlotsA == 2) {
                if (i & 1U) {
                    ShallowBlockA<R, C, S, kSlot, 1, EV_SRA1, EV_SWA1>(i);
                } else {
                    ShallowBlockA<R, C, S, kSlot, 0, EV_SRA0, EV_SWA0>(i);
                }
            } else {
                ShallowBlockA<R, C, S, kSlot, 0, EV_SRA0, EV_SWA0>(i);
            }
        }
        if (free_slot) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EvX);
        }
        set_flag(PIPE_M, PIPE_FIX, EV_SEQ);
        wait_flag(PIPE_M, PIPE_FIX, EV_SEQ);

        // --- vertical stack -> horizontal concatenation, in L1 ---
        // Grouped by the left multiply's ROW blocks, so each of its kR1 slices is contiguous.
        TileAcc<float, kStackRows, C> acc_stack;
        TASSIGN(acc_stack, L::L0cStack(false));
        for (uint32_t a = 0; a < L::kR1; ++a) {
            for (uint32_t sm = 0; sm < S; ++sm) {
                Common::MatTile<L::kMa, C> t_block;
                TASSIGN(t_block, L::kL1T + (a * S + sm) * L::kMa * C * sizeof(half));
                TEXTRACT(t_block, acc_stack, sm * R + a * L::kMa, 0);
            }
        }
        set_flag(PIPE_FIX, PIPE_MTE1, EV_SEQ);
        wait_flag(PIPE_FIX, PIPE_MTE1, EV_SEQ);

        // --- left multiply: H_R * T, as kR1 row blocks summed in L0C ---
        // Under kAlias this writes over acc_stack, which the extracts have drained; M is
        // ordered behind them transitively, FIX -> MTE1 by the pair just made then MTE1 -> M
        // by the one inside the loop.
        TileRight<half, L::kMa, S * C> t_l0;
        TASSIGN(t_l0, L::kL0bT);
        for (uint32_t ap = 0; ap < L::kR1; ++ap) {
            Common::MatTile<L::kMa, S * C> t_l1_ap;
            TASSIGN(t_l1_ap, L::kL1T + ap * S * L::kMa * C * sizeof(half));
            if (ap > 0) {
                wait_flag(PIPE_M, PIPE_MTE1, EV_SWB);
            }
            TMOV(t_l0, t_l1_ap);
            set_flag(PIPE_MTE1, PIPE_M, EV_SEQ);
            wait_flag(PIPE_MTE1, PIPE_M, EV_SEQ);
            if constexpr (!L::kAlias) {
                if (ap == 0 && wait_acc) {
                    wait_flag(PIPE_FIX, PIPE_M, EV_ACC);
                }
            }
            for (uint32_t a = 0; a < L::kR1; ++a) {
                TileAcc<float, L::kMa, S * C> acc_a;
                TASSIGN(acc_a, L::L0cCatBlock(false, a));
                TileLeft<half, L::kMa, L::kMa> h_a;
                TASSIGN(h_a, L::L0aOp(Common::PopcountParity(ap, a)));
                if (ap == 0) {
                    TMATMUL(acc_a, h_a, t_l0);
                } else {
                    TMATMUL_ACC(acc_a, h_a, t_l0);
                }
            }
            if (ap + 1 < L::kR1) {
                set_flag(PIPE_M, PIPE_MTE1, EV_SWB);
            }
        }
        set_flag(PIPE_M, PIPE_FIX, EV_SEQ);
        wait_flag(PIPE_M, PIPE_FIX, EV_SEQ);

        // Row sub-blocks, so these must stay ND whatever C is -- see kNzGm.
        for (uint32_t a = 0; a < L::kR1; ++a) {
            for (uint32_t sm = 0; sm < S; ++sm) {
                TileAcc<float, L::kMa, C> acc_block;
                TASSIGN(acc_block, L::L0cCatBlock(false, a) + sm * L::kMa * C * sizeof(float));
                __gm__ half* y_row = y + (sample + sm) * L::kN + a * L::kMa * C;
                Common::GmTile<L::kMa, C> y_gm(y_row);
                TASSIGN(y_gm, y_row);
                TSTORE(y_gm, acc_block);
            }
        }
        if (free_acc) {
            set_flag(PIPE_FIX, PIPE_M, EV_ACC);
        }
    } else {
        // --- right multiply: X * H_C, S samples stacked vertically ---
        TileLeft<half, kStackRows, C> x_l0;
        TileRight<half, C, C> hc_l0;
        TileAcc<float, kStackRows, C> acc_stack;
        TASSIGN(x_l0, L::kL0aX);
        TASSIGN(hc_l0, L::kL0bHc);
        TASSIGN(acc_stack, L::kL0cStack);

        TMOV(x_l0, x_l1);
        if (free_slot) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EvX);
        }
        set_flag(PIPE_MTE1, PIPE_M, EV_SEQ);
        wait_flag(PIPE_MTE1, PIPE_M, EV_SEQ);
        TMATMUL(acc_stack, x_l0, hc_l0);
        set_flag(PIPE_M, PIPE_FIX, EV_SEQ);
        wait_flag(PIPE_M, PIPE_FIX, EV_SEQ);

        // --- vertical stack -> horizontal concatenation, in L1 ---
        // Block-columns are contiguous in NZ, so sample s's (R x C) result lands at s * R * C
        // and the S writes read back as one (R x S*C) tile.
        for (uint32_t s = 0; s < S; ++s) {
            Common::MatTile<R, C> t_block;
            TASSIGN(t_block, L::kL1T + s * R * C * sizeof(half));
            TEXTRACT(t_block, acc_stack, s * R, 0);
        }
        set_flag(PIPE_FIX, PIPE_MTE1, EV_SEQ);
        wait_flag(PIPE_FIX, PIPE_MTE1, EV_SEQ);

        // --- left multiply: H_R * T, S samples side by side ---
        Common::MatTile<R, S * C> t_l1;
        TileRight<half, R, S * C> t_l0;
        TASSIGN(t_l1, L::kL1T);
        TASSIGN(t_l0, L::kL0bT);

        TMOV(t_l0, t_l1);
        set_flag(PIPE_MTE1, PIPE_M, EV_SEQ);
        wait_flag(PIPE_MTE1, PIPE_M, EV_SEQ);

        TileLeft<half, R, R> hl_l0;
        TileAcc<float, R, S * C> acc_cat;
        TASSIGN(hl_l0, L::kL0aHl);
        TASSIGN(acc_cat, L::kL0cCat);

        if (wait_acc) {
            wait_flag(PIPE_FIX, PIPE_M, EV_ACC);
        }
        TMATMUL(acc_cat, hl_l0, t_l0);
        set_flag(PIPE_M, PIPE_FIX, EV_SEQ);
        wait_flag(PIPE_M, PIPE_FIX, EV_SEQ);

        // Each sample is a contiguous (R x C) block-column range of acc_cat, but the fixpipe
        // L0C->GM path is 2D-to-2D only, so they cannot be folded into one strided descriptor
        // -- a 5D scatter faults the aicore.
        for (uint32_t s = 0; s < S; ++s) {
            TileAcc<float, R, C> acc_block;
            TASSIGN(acc_block, L::kL0cCat + s * R * C * sizeof(float));

            __gm__ half* y_row = y + (sample + s) * L::kN;
            if constexpr (L::kNzGm) {
                Common::GmNz<R, C> y_gm(y_row);
                TASSIGN(y_gm, y_row);
                TSTORE(y_gm, acc_block);
            } else {
                Common::GmTile<R, C> y_gm(y_row);
                TASSIGN(y_gm, y_row);
                TSTORE(y_gm, acc_block);
            }
        }
        if (free_acc) {
            set_flag(PIPE_FIX, PIPE_M, EV_ACC);
        }
    }
}

template <uint32_t R, uint32_t C, uint32_t S, uint32_t Slot, uint32_t P, event_t EvRdy, event_t EvWar>
AICORE void ShallowBlockA(uint32_t i)
{
    using L = TileLayout<R, C, S>;
    constexpr uint32_t kStackRows = L::kStackRows;

    TileLeft<half, kStackRows, L::kMb> x_l0;
    TASSIGN(x_l0, L::kL0aX + P * L::kSliceA);
    Common::MatTile<kStackRows, L::kMb> x_l1_i;
    TASSIGN(x_l1_i, L::XSlot(Slot) + i * L::kMb * kStackRows * sizeof(half));

    // Only the block kSlotsA back shared this slot, so with two slots MTE1 stages block i+1
    // while M is still on block i.
    if (i >= L::kSlotsA) {
        wait_flag(PIPE_M, PIPE_MTE1, EvWar);
    }
    TMOV(x_l0, x_l1_i);
    set_flag(PIPE_MTE1, PIPE_M, EvRdy);
    wait_flag(PIPE_MTE1, PIPE_M, EvRdy);

    for (uint32_t j = 0; j < L::kC1; ++j) {
        TileAcc<float, kStackRows, L::kMb> acc_j;
        TASSIGN(acc_j, L::L0cStackBlock(false, j));
        TileRight<half, L::kMb, L::kMb> h_j;
        TASSIGN(h_j, L::L0bOp(Common::PopcountParity(i, j)));
        if (i == 0) {
            TMATMUL(acc_j, x_l0, h_j);
        } else {
            TMATMUL_ACC(acc_j, x_l0, h_j);
        }
    }
    if (i + L::kSlotsA < L::kC1) {
        set_flag(PIPE_M, PIPE_MTE1, EvWar);
    }
}

// --- deep pipeline --------------------------------------------------------
//
// The straight-line tile above, split at the L1 turnaround. Phase A takes the loaded X slot to
// L0A, right-multiplies by H_C and parks the result in L1; phase B takes it to L0B,
// left-multiplies by H_R and stores. The driver issues A(i+1) before B(i), so each pipe always
// has the next tile's work queued behind the current one's.
//
// With two slots per intermediate and that issue order, every cross-tile WAR edge is already
// covered transitively -- A(i+2)'s reuse of a slot sits behind B(i)'s MTE1, which waits on
// A(i)'s FIX -- so this path needs no WAR flags and no EV_ACC.

// X slot -> L0A, X * H_C -> L0C, L0C -> L1 T slot. Releases the X slot and leaves t_l1(Par)
// ready, signalled FIX->MTE1 on EvPA.
template <uint32_t R, uint32_t C, uint32_t S, uint32_t Slot, bool Par, event_t EvX, event_t EvPA>
AICORE void TilePhaseA(bool free_slot)
{
    using L = TileLayout<R, C, S>;

    Common::MatTile<L::kStackRows, C> x_l1;
    TileLeft<half, L::kStackRows, C> x_l0a;
    TileRight<half, C, C> hc_l0;
    TileAcc<float, L::kStackRows, C> acc_stack;
    TASSIGN(x_l1, L::XSlot(Slot));
    TASSIGN(x_l0a, L::L0aX(Par));
    TASSIGN(hc_l0, L::kL0bHc);
    TASSIGN(acc_stack, L::L0cStack(Par));

    wait_flag(PIPE_MTE2, PIPE_MTE1, EvX);
    TMOV(x_l0a, x_l1);
    if (free_slot) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EvX);
    }
    set_flag(PIPE_MTE1, PIPE_M, EvPA);
    wait_flag(PIPE_MTE1, PIPE_M, EvPA);
    TMATMUL(acc_stack, x_l0a, hc_l0);

    // Park T in L1 for phase B, which reads it WIDE as (R x S*C). At C == 16 that view is the
    // same fractals in the same order as this (S*R x C) accumulator, so one TMOV moves the
    // whole tile; above 16 it is one descriptor per sample.
    set_flag(PIPE_M, PIPE_FIX, EvPA);
    wait_flag(PIPE_M, PIPE_FIX, EvPA);
    if constexpr (C == Common::FRACTAL_SIZE) {
        Common::MatTile<L::kStackRows, C> t_l1;
        TASSIGN(t_l1, L::L1T(Par));
        TMOV(t_l1, acc_stack);
    } else {
        for (uint32_t s = 0; s < S; ++s) {
            Common::MatTile<R, C> t_block;
            TASSIGN(t_block, L::L1T(Par) + s * R * C * sizeof(half));
            TEXTRACT(t_block, acc_stack, s * R, 0);
        }
    }
    set_flag(PIPE_FIX, PIPE_MTE1, EvPA);
}

// L1 T slot -> L0B, H_R * T -> L0C, L0C -> GM.
template <uint32_t R, uint32_t C, uint32_t S, bool Par, event_t EvPA, event_t EvPB>
AICORE void TilePhaseB(__gm__ half* y, uint32_t sample, uint32_t rows)
{
    using L = TileLayout<R, C, S>;

    Common::MatTile<R, S * C> t_l1;
    TileRight<half, R, S * C> t_l0b;
    TileLeft<half, R, R> hl_l0;
    TileAcc<float, R, S * C> acc_cat;
    TASSIGN(t_l1, L::L1T(Par));
    TASSIGN(t_l0b, L::L0bT(Par));
    TASSIGN(hl_l0, L::kL0aHl);
    TASSIGN(acc_cat, L::L0cCat(Par));

    wait_flag(PIPE_FIX, PIPE_MTE1, EvPA);
    TMOV(t_l0b, t_l1);
    set_flag(PIPE_MTE1, PIPE_M, EvPB);
    wait_flag(PIPE_MTE1, PIPE_M, EvPB);
    TMATMUL(acc_cat, hl_l0, t_l0b);
    set_flag(PIPE_M, PIPE_FIX, EvPB);
    wait_flag(PIPE_M, PIPE_FIX, EvPB);

    __gm__ half* y_tile = y + sample * L::kN;

    // Phase A's turnaround again, on the output: at C == 16 this (R x S*C) accumulator IS the
    // (S*R x C) stack the GM tile wants, so one whole-tile store does every sample -- masked
    // when the last tile is short.
    if constexpr (C == Common::FRACTAL_SIZE) {
        if constexpr (S > 1) {
            if (rows != S) {
                TileAcc<float, L::kStackRows, C, DYNAMIC> acc_short;
                TASSIGN(acc_short, L::L0cCat(Par));
                acc_short.SetValidRow(rows * R);
                if constexpr (L::kNzGm) {
                    Common::GmNzDyn<L::kStackRows, C> y_gm(y_tile);
                    TASSIGN(y_gm, y_tile);
                    y_gm.template SetShape<GlobalTensorDim::DIM_2>(rows * R / Common::FRACTAL_SIZE);
                    TSTORE(y_gm, acc_short);
                } else {
                    Common::GmTileDyn<L::kStackRows, C> y_gm(y_tile);
                    TASSIGN(y_gm, y_tile);
                    y_gm.template SetShape<GlobalTensorDim::DIM_3>(rows * R);
                    TSTORE(y_gm, acc_short);
                }
                return;
            }
        }
        TileAcc<float, L::kStackRows, C> acc_out;
        TASSIGN(acc_out, L::L0cCat(Par));
        if constexpr (L::kNzGm) {
            Common::GmNz<L::kStackRows, C> y_gm(y_tile);
            TASSIGN(y_gm, y_tile);
            TSTORE(y_gm, acc_out);
        } else {
            Common::GmTile<L::kStackRows, C> y_gm(y_tile);
            TASSIGN(y_gm, y_tile);
            TSTORE(y_gm, acc_out);
        }
        return;
    }

    // Above 16 the samples sit side by side in L0C, so each stores separately. The cube ran all
    // S whatever `rows` says, but the transform is per-sample, so the surplus reaches only
    // output rows this loop skips.
    for (uint32_t s = 0; s < rows; ++s) {
        TileAcc<float, R, C> acc_block;
        TASSIGN(acc_block, L::L0cCat(Par) + s * R * C * sizeof(float));
        __gm__ half* y_row = y + (sample + s) * L::kN;
        if constexpr (L::kNzGm) {
            Common::GmNz<R, C> y_gm(y_row);
            TASSIGN(y_gm, y_row);
            TSTORE(y_gm, acc_block);
        } else {
            Common::GmTile<R, C> y_gm(y_row);
            TASSIGN(y_gm, y_row);
            TSTORE(y_gm, acc_block);
        }
    }
}

// One loop iteration: prefetch tile i+3 into the ring slot it is about to vacate, start phase A
// of tile i+1, finish phase B of tile i.
template <uint32_t R, uint32_t C, uint32_t S, uint32_t SlotLoad, uint32_t SlotA, bool ParA, bool ParB, event_t EvXLoad,
          event_t EvXA, event_t EvPaA, event_t EvPaB, event_t EvPbB>
AICORE void DeepStep(__gm__ half* x, __gm__ half* y, uint32_t base, uint32_t i, uint32_t n, uint32_t rest)
{
    // Tile j's load reuses tile j-4's slot, so it waits iff j >= 4; here j = i+3. Only the LAST
    // tile can be short, so a row count picks `rest` or S.
    if (i + 3 < n) {
        IssueTileLoad<R, C, S, SlotLoad, EvXLoad>(x, base + (i + 3) * S, (i + 3 == n - 1) ? rest : S, i >= 1);
    }
    // Tile j frees its slot iff tile j+4 exists to reuse it; here j = i+1.
    if (i + 1 < n) {
        TilePhaseA<R, C, S, SlotA, ParA, EvXA, EvPaA>(i + 5 < n);
    }
    TilePhaseB<R, C, S, ParB, EvPaB, EvPbB>(y, base + i * S, (i == n - 1) ? rest : S);
}

template <uint32_t R, uint32_t C, uint32_t S>
AICORE void RunTilesDeep(__gm__ half* x, __gm__ half* y, uint32_t base, uint32_t end)
{
    const uint32_t span = end - base;
    // ceil, not floor: a core's remainder is the last tile of this ring, masked to the rows it
    // really holds, not a separate smaller tile.
    const uint32_t n = Common::DivRoundUp(span, S);
    const uint32_t rest = span - (n - 1) * S;

    // No primed credits and none drained: tile j reuses tile j-4's slot, so its load waits iff
    // j >= 4 and tile j frees its slot iff tile j+4 exists. The pairing is exact, and tile j's
    // load is issued an iteration after tile j-4 was consumed, so the credit always precedes
    // the wait.
    //
    // So the ring does NOT drain itself, and nothing follows it today. Anything placed after it
    // that reuses an L1 slot, L0A or L0C must first take the buffers over on MTE1 -> MTE2,
    // M -> MTE1 and FIX -> M.

    // Fill the ring three deep and open phase A of tile 0, so the first loop iteration already
    // has MTE2 two tiles ahead of MTE1.
    IssueTileLoad<R, C, S, 0, EV_D0>(x, base, n == 1 ? rest : S, false);
    if (n > 1) {
        IssueTileLoad<R, C, S, 1, EV_D1>(x, base + S, n == 2 ? rest : S, false);
    }
    if (n > 2) {
        IssueTileLoad<R, C, S, 2, EV_D2>(x, base + 2 * S, n == 3 ? rest : S, false);
    }
    TilePhaseA<R, C, S, 0, false, EV_D0, EV_PA0>(4 < n);

    // Slot and parity follow from i mod 4:
    //
    //   i mod 4   load slot   A slot   A parity   B parity
    //   0         3           1        odd        even
    //   1         0           2        even       odd
    //   2         1           3        odd        even
    //   3         2           0        even       odd
    for (uint32_t i = 0; i < n; ++i) {
        switch (i & 3U) {
            case 0:
                DeepStep<R, C, S, 3, 1, true, false, EV_D3, EV_D1, EV_PA1, EV_PA0, EV_PB0>(x, y, base, i, n, rest);
                break;
            case 1:
                DeepStep<R, C, S, 0, 2, false, true, EV_D0, EV_D2, EV_PA0, EV_PA1, EV_PB1>(x, y, base, i, n, rest);
                break;
            case 2:
                DeepStep<R, C, S, 1, 3, true, false, EV_D1, EV_D3, EV_PA1, EV_PA0, EV_PB0>(x, y, base, i, n, rest);
                break;
            default:
                DeepStep<R, C, S, 2, 0, false, true, EV_D2, EV_D0, EV_PA0, EV_PA1, EV_PB1>(x, y, base, i, n, rest);
                break;
        }
    }
}

// One tile, standalone. It has no neighbour to wait for or signal to, so every credit is
// skipped. Not the ring: that would instantiate its loop and all four slot/parity combinations
// at every size RunShortSpan can reach.
template <uint32_t R, uint32_t C, uint32_t S>
AICORE void OneTile(__gm__ half* x, __gm__ half* y, uint32_t sample, uint32_t rows)
{
    if constexpr (TileLayout<R, C, S>::kDbuf) {
        IssueTileLoad<R, C, S, 0, EV_D0>(x, sample, rows, false);
        TilePhaseA<R, C, S, 0, false, EV_D0, EV_PA0>(false);
        TilePhaseB<R, C, S, false, EV_PA0, EV_PB0>(y, sample, rows);
    } else {
        static_assert(S == 1, "a shallow tile size > 1 would need a masked last tile here, "
                              "where rows < S and HadamardTile stores all S");
        IssueTileLoad<R, C, S, 0, EV_X0>(x, sample, rows, false);
        HadamardTile<R, C, S, false, EV_X0>(y, sample, false, false, false);
    }
}

// A span of 1..S-1 samples, as ONE tile of the smallest size that covers it. Masking is free on
// the TRANSFERS but not on the tile -- the cube runs all S samples regardless -- and a lone
// tile, unlike the ring's last tile, has no predecessor to hide the waste behind. Exactly one
// tile ever runs.
template <uint32_t R, uint32_t C, uint32_t S>
AICORE void RunShortSpan(__gm__ half* x, __gm__ half* y, uint32_t sample, uint32_t span)
{
    if constexpr (S > 1) {
        if (span <= S / 2) {
            RunShortSpan<R, C, S / 2>(x, y, sample, span);
            return;
        }
    }
    OneTile<R, C, S>(x, y, sample, span);
}

// Consume [sample, end) as ONE unit of work: a single ring of S-sample tiles whose last tile is
// masked to whatever is left, so there is no level boundary to hand buffers over at and the
// remainder overlaps like any other tile.
template <uint32_t R, uint32_t C, uint32_t S>
AICORE void RunTiles(__gm__ half* x, __gm__ half* y, uint32_t sample, uint32_t end)
{
    if (sample >= end) {
        return;
    }
    // A core with no whole tile at all: one masked tile at its own size.
    if constexpr (S > 1) {
        if (end - sample < S) {
            RunShortSpan<R, C, S>(x, y, sample, end - sample);
            return;
        }
    }
    if constexpr (TileLayout<R, C, S>::kDbuf) {
        RunTilesDeep<R, C, S>(x, y, sample, end);
    } else {
        // kDbuf is monotone in S and every shallow size in the case table has S == 1, so a
        // shallow tile is one sample and can never be short.
        static_assert(S == 1, "a shallow tile size > 1 would need a masked last tile");
        // Same lazy credits as the deep ring, at depth 2: tile i's load waits iff i >= 2, tile
        // i frees its slot iff tile i+2 exists, and the EV_ACC edge runs between neighbours
        // only, so tile 0 does not wait on it and the last tile does not set it.
        const uint32_t last = (end - sample) / S - 1;

        uint32_t cur = sample;
        IssueTileLoad<R, C, S, 0, EV_X0>(x, cur, S, false);

        for (uint32_t i = 0;; ++i) {
            const uint32_t next = cur + S;
            const bool has_next = (i < last);
            const bool free_slot = (i + 2 <= last);
            const bool wait_acc = (i >= 1);
            const bool free_acc = (i < last);
            if (i & 1U) {
                if (has_next) {
                    IssueTileLoad<R, C, S, 0, EV_X0>(x, next, S, i >= 1);
                }
                HadamardTile<R, C, S, true, EV_X1>(y, cur, free_slot, wait_acc, free_acc);
            } else {
                if (has_next) {
                    IssueTileLoad<R, C, S, 1, EV_X1>(x, next, S, i >= 1);
                }
                HadamardTile<R, C, S, false, EV_X0>(y, cur, free_slot, wait_acc, free_acc);
            }
            if (!has_next) {
                break;
            }
            cur = next;
        }
    }
}

template <uint32_t N, uint32_t R, uint32_t C, uint32_t S>
AICORE void RunTwosided(__gm__ half* x, __gm__ half* h_left, __gm__ half* h_right, __gm__ half* y, uint32_t batch)
{
    static_assert(R * C == N, "R * C must equal N");
    static_assert(R % Common::FRACTAL_SIZE == 0 && C % Common::FRACTAL_SIZE == 0, "cube tiles need 16-aligned dims");

    const uint32_t num_cores = block_num;
    const uint32_t core_id = get_block_idx();

    // Split by TILES, not samples: an even sample split leaves most cores on the short-span
    // path, paying a full tile's handshakes for a fraction of a tile's work.
    const uint32_t tiles_per_core = Common::DivRoundUp(Common::DivRoundUp(batch, S), num_cores);
    const uint32_t begin = tiles_per_core * S * core_id;
    if (begin >= batch) {
        return;
    }
    uint32_t end = begin + tiles_per_core * S;
    if (end > batch) {
        end = batch;
    }

    LoadHadamardFactors<R, C, S>(h_left, h_right);
    RunTiles<R, C, S>(x, y, begin, end);
}

#define FAST_HADAMARD_TWOSIDED_DISPATCH_CASE(NVal, RVal, CVal, STall)            \
    case NVal: {                                                                 \
        constexpr uint32_t kMid = ((STall) > 1) ? (STall) / 2 : 1;               \
        constexpr uint32_t kShort = (kMid > 1) ? kMid / 2 : 1;                   \
        if constexpr ((STall) == 1) {                                            \
            RunTwosided<NVal, RVal, CVal, STall>(x, h_left, h_right, y, batch);  \
        } else if (batch >= TILES_TALL * (STall)) {                              \
            RunTwosided<NVal, RVal, CVal, STall>(x, h_left, h_right, y, batch);  \
        } else if constexpr (kMid == kShort) {                                   \
            RunTwosided<NVal, RVal, CVal, kMid>(x, h_left, h_right, y, batch);   \
        } else if (batch >= TILES_MID * kMid) {                                  \
            RunTwosided<NVal, RVal, CVal, kMid>(x, h_left, h_right, y, batch);   \
        } else {                                                                 \
            RunTwosided<NVal, RVal, CVal, kShort>(x, h_left, h_right, y, batch); \
        }                                                                        \
        return;                                                                  \
    }

AICORE void DispatchTwosided(__gm__ half* x, __gm__ half* h_left, __gm__ half* h_right, __gm__ half* y, uint32_t batch,
                             uint32_t n)
{
    if (batch == 0) {
        return;
    }
    switch (n) {
        FAST_HADAMARD_TWOSIDED_CASES(FAST_HADAMARD_TWOSIDED_DISPATCH_CASE)

        // Unsupported n: the torch op validates, so reaching here is a bug upstream rather
        // than something to handle.
        default:
            return;
    }
}

#undef FAST_HADAMARD_TWOSIDED_DISPATCH_CASE
#undef EV_X0
#undef EV_X1
#undef EV_ACC
#undef EV_SWB
#undef EV_SWA0
#undef EV_SWA1
#undef EV_SRA0
#undef EV_SRA1
#undef EV_D0
#undef EV_D1
#undef EV_D2
#undef EV_D3
#undef EV_PA0
#undef EV_PA1
#undef EV_PB0
#undef EV_PB1
#undef EV_SEQ

} // namespace

#endif

// ---- Kernel launch entry ----
__global__ __aicore__ void FastHadamardTwosidedKernel(__gm__ uint8_t* x, __gm__ uint8_t* hLeft, __gm__ uint8_t* hRight,
                                                      __gm__ uint8_t* y, uint32_t batch, uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#if defined(__CHECK_FEATURE_AT_PRECOMPILE) || (__CCE_AICORE__ == 220 && defined(__DAV_C220_CUBE__))
    DispatchTwosided((__gm__ half*)x, (__gm__ half*)hLeft, (__gm__ half*)hRight, (__gm__ half*)y, batch, n);
#endif
}

void FastHadamardTwosidedKernelLaunch(uint32_t blockDim, void* stream, uint8_t* x, uint8_t* hLeft, uint8_t* hRight,
                                      uint8_t* y, uint32_t batch, uint32_t n)
{
    FastHadamardTwosidedKernel<<<blockDim, nullptr, stream>>>(x, hLeft, hRight, y, batch, n);
}

// ---- Host side: the Kronecker split, the operand buffers and the launch grid, all read off
// ---- FAST_HADAMARD_TWOSIDED_CASES so they cannot disagree with the dispatch. ----

// (R, C) of H_n = H_R (x) H_C, or (0, 0) for an unsupported n.
#define FAST_HADAMARD_TWOSIDED_SPLIT_CASE(NVal, RVal, CVal, STall) \
    case NVal:                                                     \
        rows = (RVal);                                             \
        cols = (CVal);                                             \
        return true;

bool TwosidedSplit(uint32_t n, uint32_t& rows, uint32_t& cols)
{
    switch (n) {
        FAST_HADAMARD_TWOSIDED_CASES(FAST_HADAMARD_TWOSIDED_SPLIT_CASE)
        default:
            return false;
    }
}

#undef FAST_HADAMARD_TWOSIDED_SPLIT_CASE

// S the kernel will run for this shape, mirroring DispatchTwosided exactly, including taking
// the mid tile untested when S/2 == S/4 (at S == 2 the two would otherwise disagree).
#define FAST_HADAMARD_TWOSIDED_SAMPLES_CASE(NVal, RVal, CVal, STall) \
    case NVal:                                                       \
        tall = (STall);                                              \
        break;

uint32_t TwosidedSamplesPerTile(uint32_t batch, uint32_t n)
{
    uint32_t tall = 1;
    switch (n) {
        FAST_HADAMARD_TWOSIDED_CASES(FAST_HADAMARD_TWOSIDED_SAMPLES_CASE)
        default:
            return 1;
    }
    if (tall == 1 || batch >= TILES_TALL * tall) {
        return tall;
    }
    const uint32_t mid = (tall / 2 > 1) ? tall / 2 : 1;
    if (mid == 1 || batch >= TILES_MID * mid) {
        return mid;
    }
    return (mid / 2 > 1) ? mid / 2 : 1;
}

#undef FAST_HADAMARD_TWOSIDED_SAMPLES_CASE

// TILES PER CORE, not the core count, is what says whether another core is worth adding: the
// kernel splits by tiles, so the reachable schedules are ceil(tiles / j), and this takes j = 1
// while there are at most SoloTiles(n) tiles and j = 2 after that. The sizes with no deep ring
// (N >= 16384) gain no overlap from pairing a core's tiles, so they want every core they can
// get. The default is only reached if the case table grows a size this has not been fitted for;
// sweep blockDim and add the entry.
uint32_t TwosidedSoloTiles(uint32_t n)
{
    constexpr uint32_t DEFAULT_SOLO_TILES = 1;
    switch (n) {
        case 8192:
            return 6;
        case 16384:
        case 32768:
            return 24;
        default:
            return DEFAULT_SOLO_TILES;
    }
}

// Pick blockDim for one launch: enough cores to use the part, but not so many that each core's
// tile run is too short to fill its pipes. The tile tier moves with the batch, so `tiles` has
// to be computed from the tile the kernel will actually run, not from the tall one. blockDim
// cannot change the result, only the time. Called with batch >= 1, so `tiles` below is >= 1.
uint32_t TwosidedBlockDim(uint32_t batch, uint32_t n, uint32_t maxBlockDim)
{
    const uint32_t samples = TwosidedSamplesPerTile(batch, n);
    const uint32_t tiles = (batch + samples - 1) / samples;
    const uint32_t solo = TwosidedSoloTiles(n);
    uint32_t cores = (tiles <= solo) ? tiles : (tiles + 1) / 2;
    if (cores > maxBlockDim) {
        cores = maxBlockDim;
    }
    if (cores == 0) {
        cores = 1; // a part that reports no cube cores
    }
    // Drop the cores that would be launched with nothing to do: the kernel splits the batch as
    // tiles_per_core = ceil(tiles / block_num), so every core from ceil(tiles / tiles_per_core)
    // on finds begin >= batch and returns. Re-deriving block_num from that count leaves
    // tiles_per_core -- and so every core's range -- bit-identical.
    const uint32_t tilesPerCore = (tiles + cores - 1) / cores;
    return (tiles + tilesPerCore - 1) / tilesPerCore;
}

// ---- Torch ops: the operand buffers, and the transform that is handed them back ----

// The case table's span. The bottom is hard: the cube needs N = R * C with both factors
// whole fractals, so nothing below it splits.
#define FAST_HADAMARD_TWOSIDED_N_CASE(NVal, ...) (NVal),
constexpr int64_t TWOSIDED_NS[] = {FAST_HADAMARD_TWOSIDED_CASES(FAST_HADAMARD_TWOSIDED_N_CASE)};
#undef FAST_HADAMARD_TWOSIDED_N_CASE

constexpr int64_t MIN_TWOSIDED_N = *std::min_element(std::begin(TWOSIDED_NS), std::end(TWOSIDED_NS));
constexpr int64_t MAX_TWOSIDED_N = *std::max_element(std::begin(TWOSIDED_NS), std::end(TWOSIDED_NS));

// The next tile tier down, as TwosidedSamplesPerTile steps it.
constexpr uint32_t TwosidedTierDown(uint32_t s) { return (s / 2 > 1) ? s / 2 : 1; }

// A caller holds one operand per n, so the form may not depend on the tile tier the batch
// picks. These assert that for every row, which is what makes the form a function of n.
#define FAST_HADAMARD_TWOSIDED_FORM_ASSERT(NVal, RVal, CVal, STall)                                                \
    static_assert(Common::TwosidedDenseShallowFits((RVal), (CVal), (STall)) ==                                     \
                      Common::TwosidedDenseShallowFits((RVal), (CVal), TwosidedTierDown(STall)),                   \
                  "the mid tile tier would need a different operand form than the tall one");                      \
    static_assert(Common::TwosidedDenseShallowFits((RVal), (CVal), TwosidedTierDown(STall)) ==                     \
                      Common::TwosidedDenseShallowFits((RVal), (CVal), TwosidedTierDown(TwosidedTierDown(STall))), \
                  "the short tile tier would need a different operand form than the mid one");
FAST_HADAMARD_TWOSIDED_CASES(FAST_HADAMARD_TWOSIDED_FORM_ASSERT)
#undef FAST_HADAMARD_TWOSIDED_FORM_ASSERT

#define FAST_HADAMARD_TWOSIDED_TALL_CASE(NVal, RVal, CVal, STall) \
    case NVal:                                                    \
        return (STall);

uint32_t TwosidedTallSamples(uint32_t n)
{
    switch (n) {
        FAST_HADAMARD_TWOSIDED_CASES(FAST_HADAMARD_TWOSIDED_TALL_CASE)
        default:
            return 1;
    }
}

#undef FAST_HADAMARD_TWOSIDED_TALL_CASE

// The form each stage reads, taken at the tall tile; the asserts above make every tier agree.
void TwosidedOperandForms(uint32_t n, uint32_t rows, uint32_t cols, bool& blkLeft, bool& blkRight)
{
    const bool blockIt = !Common::TwosidedDenseShallowFits(rows, cols, TwosidedTallSamples(n));
    blkLeft = Common::FactorIsBlocked(rows, BLOCK_M, blockIt);
    blkRight = Common::FactorIsBlocked(cols, BLOCK_M, blockIt);
}

// What both entry points need of x. Device-independent: the Meta kernels run these too.
void CheckTwosidedN(const torch::Tensor& x, uint32_t& rows, uint32_t& cols)
{
    TORCH_CHECK(x.scalar_type() == at::kHalf, "x dtype must be float16");
    TORCH_CHECK(x.dim() >= 1, "x rank must be >= 1");

    const int64_t n = x.size(x.dim() - 1);
    TORCH_CHECK(n >= MIN_TWOSIDED_N && n <= MAX_TWOSIDED_N, "last dim n=", n, " out of supported range [",
                MIN_TWOSIDED_N, ", ", MAX_TWOSIDED_N, "]; use fast_hadamard_onesided below it");
    TORCH_CHECK((n & (n - 1)) == 0, "last dim n=", n, " is not a power of two");
    TORCH_CHECK(TwosidedSplit(static_cast<uint32_t>(n), rows, cols), "no Kronecker split for last dim n=", n);
}

void CheckTwosided(const torch::Tensor& x, const torch::Tensor& hLeft, const torch::Tensor& hRight,
                   const torch::Tensor& y, uint32_t& rows, uint32_t& cols)
{
    CheckTwosidedN(x, rows, cols);
    TORCH_CHECK(y.scalar_type() == at::kHalf, "out dtype must be float16");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous(), "x and out must be contiguous");
    TORCH_CHECK(x.sizes() == y.sizes(), "out must have the same shape as x");

    const int64_t n = x.size(x.dim() - 1);
    TORCH_CHECK(x.numel() % n == 0, "total elements not divisible by n");

    bool blkLeft = false;
    bool blkRight = false;
    TwosidedOperandForms(static_cast<uint32_t>(n), rows, cols, blkLeft, blkRight);
    Common::CheckOperand(hLeft, "h_left", rows, BLOCK_M, blkLeft, x.device());
    Common::CheckOperand(hRight, "h_right", cols, BLOCK_M, blkRight, x.device());
}

// Shared by both entry points: `hLeft` and `hRight` are the operands for x's last dim, and `y`
// is the output, which may be `x` itself.
int64_t LaunchTwosided(torch::Tensor& x, const torch::Tensor& hLeft, const torch::Tensor& hRight, torch::Tensor& y)
{
    TORCH_CHECK(torch_npu::utils::is_npu(x), "x must be on the NPU device");
    TORCH_CHECK(torch_npu::utils::is_npu(y), "out must be on the NPU device");
    TORCH_CHECK(x.device() == y.device(), "x and out must be on the same device");

    uint32_t rows = 0;
    uint32_t cols = 0;
    CheckTwosided(x, hLeft, hRight, y, rows, cols);

    const int64_t n = x.size(x.dim() - 1);
    const uint32_t batch = static_cast<uint32_t>(x.numel() / n);
    if (batch == 0) {
        return 0;
    }
    const uint32_t blockDim = TwosidedBlockDim(batch, static_cast<uint32_t>(n), Common::CubeCoreNum(x.device()));

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("fast_hadamard_twosided", [=]() -> int {
        FastHadamardTwosidedKernelLaunch(blockDim, stream, (uint8_t*)x.data_ptr(), (uint8_t*)hLeft.data_ptr(),
                                         (uint8_t*)hRight.data_ptr(), (uint8_t*)y.data_ptr(), batch,
                                         static_cast<uint32_t>(n));
        return 0;
    });
    return 0;
}

// Built from `like`'s last dim and device; only its shape is read. Call this once per shape and
// keep the pair: they are the same buffers for every launch at that n. The two are one tensor
// when the forms coincide -- equal dense factors, or both blocked to BLOCK_M -- which is also
// when the kernel reads the left one only.
std::tuple<at::Tensor, at::Tensor> FastHadamardTwosidedOperandNpu(const torch::Tensor& like)
{
    TORCH_CHECK(torch_npu::utils::is_npu(like), "like must be on the NPU device");
    uint32_t rows = 0;
    uint32_t cols = 0;
    CheckTwosidedN(like, rows, cols);

    const int64_t n = like.size(like.dim() - 1);
    bool blkLeft = false;
    bool blkRight = false;
    TwosidedOperandForms(static_cast<uint32_t>(n), rows, cols, blkLeft, blkRight);

    at::Tensor hLeft = Common::HadamardOperandBuffer<ACL_FORMAT_FRACTAL_NZ>(rows, BLOCK_M, blkLeft, like.device());
    const bool same = blkLeft == blkRight && (blkLeft ? BLOCK_M : rows) == (blkRight ? BLOCK_M : cols);
    if (same) {
        return {hLeft, hLeft};
    }
    return {hLeft, Common::HadamardOperandBuffer<ACL_FORMAT_FRACTAL_NZ>(cols, BLOCK_M, blkRight, like.device())};
}

int64_t FastHadamardTwosidedNpu(torch::Tensor& x, const torch::Tensor& hLeft, const torch::Tensor& hRight,
                                torch::Tensor& y)
{
    TORCH_CHECK(at::get_overlap_status(x, y) == at::MemOverlapStatus::No,
                "out must not share memory with x; for the in-place transform call "
                "fast_hadamard_twosided_(x, h_left, h_right)");
    return LaunchTwosided(x, hLeft, hRight, y);
}

void FastHadamardTwosidedInplaceNpu(torch::Tensor& x, const torch::Tensor& hLeft, const torch::Tensor& hRight)
{
    LaunchTwosided(x, hLeft, hRight, x);
}

std::tuple<at::Tensor, at::Tensor> FastHadamardTwosidedOperandMeta(const torch::Tensor& like)
{
    uint32_t rows = 0;
    uint32_t cols = 0;
    CheckTwosidedN(like, rows, cols);

    const int64_t n = like.size(like.dim() - 1);
    bool blkLeft = false;
    bool blkRight = false;
    TwosidedOperandForms(static_cast<uint32_t>(n), rows, cols, blkLeft, blkRight);
    return {at::empty({Common::OperandElems(rows, BLOCK_M, blkLeft)}, like.options()),
            at::empty({Common::OperandElems(cols, BLOCK_M, blkRight)}, like.options())};
}

int64_t FastHadamardTwosidedMeta(torch::Tensor& x, const torch::Tensor& hLeft, const torch::Tensor& hRight,
                                 torch::Tensor& y)
{
    uint32_t rows = 0;
    uint32_t cols = 0;
    CheckTwosided(x, hLeft, hRight, y, rows, cols);
    return 0;
}

void FastHadamardTwosidedInplaceMeta(torch::Tensor& x, const torch::Tensor& hLeft, const torch::Tensor& hRight)
{
    uint32_t rows = 0;
    uint32_t cols = 0;
    CheckTwosided(x, hLeft, hRight, x, rows, cols);
}

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("fast_hadamard_twosided_operand(Tensor like) -> (Tensor, Tensor)");
    m.def("fast_hadamard_twosided(Tensor x, Tensor h_left, Tensor h_right, Tensor(a!) out) -> int");
    m.def("fast_hadamard_twosided_(Tensor(a!) x, Tensor h_left, Tensor h_right) -> ()");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("fast_hadamard_twosided_operand", FastHadamardTwosidedOperandNpu);
    m.impl("fast_hadamard_twosided", FastHadamardTwosidedNpu);
    m.impl("fast_hadamard_twosided_", FastHadamardTwosidedInplaceNpu);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("fast_hadamard_twosided_operand", FastHadamardTwosidedOperandMeta);
    m.impl("fast_hadamard_twosided", FastHadamardTwosidedMeta);
    m.impl("fast_hadamard_twosided_", FastHadamardTwosidedInplaceMeta);
}

#undef FAST_HADAMARD_TWOSIDED_CASES

} // namespace FastHadamardTwosided
} // namespace ascend_ops
