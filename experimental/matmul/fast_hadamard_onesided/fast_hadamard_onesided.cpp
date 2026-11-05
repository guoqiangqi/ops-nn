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
 * \file fast_hadamard_onesided.cpp
 * \brief Fast Hadamard transform (fp16) on the cube unit, as a single right multiplication.
 *
 * Y = X * H_N, out-of-place, exposed as
 *     torch.ops.ascend_ops_nn.fast_hadamard_onesided(x, out)
 *
 * README.md has the factorization, the supported sizes and the measurements. Two of its
 * consequences the code below rests on:
 *
 * - H_N = H_B (x) H_M with H_B[i][j] = (-1)^popcount(i & j) a SIGN rather than a matrix, so
 *   the only operands the cube ever sees are +H_M and -H_M and a tile's product is their sum
 *   in the L0C accumulator. Sizes whose H_N fits L0B whole multiply once (TileLayout::kResident).
 * - A tile is S consecutive samples, one contiguous (S x N) block of GM, and its body touches
 *   each pipe exactly once: GM -MTE2-> L1 -MTE1-> L0A -M-> L0C -FIX-> GM. That is what lets
 *   tiles overlap in a ring, and why the event credits below carry the whole dependency
 *   structure.
 *
 * One translation unit holds the whole op: the pto-ISA device kernel, the host layer that
 * builds the +-H_M operand buffer and picks the launch grid, the <<<>>> launch on torch_npu's
 * current stream, and the TORCH_LIBRARY registration.
 */

#include "experimental/matmul/common/fast_hadamard/cube_tile_common.hpp"
#include "experimental/matmul/common/fast_hadamard/hadamard_operands.hpp"

namespace ascend_ops {
namespace FastHadamardOnesided {
using namespace pto;
namespace Common = ascend_ops::FastHadamardCube;

// ---- Tunables. The tile table is read by BOTH the device dispatch and the host launch-grid
// ---- schedule, so the two cannot drift apart. See the README for the measurements. ----

// Samples per tile for N <= 128, where all of H is resident in L0B. Sized so two fp32
// accumulators and two L0A slots fit their buffers.
constexpr uint32_t TILE_ELEMS = 16384;
constexpr uint32_t S_64 = TILE_ELEMS / 64;
constexpr uint32_t S_128 = TILE_ELEMS / 128;

// N >= 256 runs the blocked form, whose L0A slice is only (S x M). It wants a shorter tile
// than TILE_ELEMS / N: deeper buffering beats a tall tile once per-tile H traffic is zero.
// Tuned per N -- resweep on any geometry change.
constexpr uint32_t S_256 = 32;
constexpr uint32_t S_512 = 16;

// A batch too small to give every core a deep run of tiles is not short of pipeline depth,
// it is short of TILES: the tile height caps usable cores at ceil(batch / S). So the resident
// sizes carry a second, shorter tile and pick it when the tall one would yield fewer than
// TILES_TO_PIPELINE tiles. The blocked sizes have no crossover, so they repeat one value and
// the pick compiles away.
constexpr uint32_t S_64_SHALLOW = 128;
constexpr uint32_t S_128_SHALLOW = 64;

// Enough tall tiles that 24 cores each get one and most get two.
constexpr uint32_t TILES_TO_PIPELINE = 32;

// M of the blocked form, H_N = H_B (x) H_M. The host operand buffer carries +-H_M for it, so
// the two MUST agree: a mismatch hands the kernel a wrong-sized operand and it silently
// computes garbage. One constant drives both sides here.
constexpr uint32_t BLOCK_M = 64;

// N, tall tile, short tile. Equal entries have no crossover.
#define FAST_HADAMARD_ONESIDED_CASES(X) \
    X(64, S_64, S_64_SHALLOW)           \
    X(128, S_128, S_128_SHALLOW)        \
    X(256, S_256, S_256)                \
    X(512, S_512, S_512)

// Whole-table invariants. Every size-dependent static_assert elsewhere is inside
// TileLayout<N, S> and so only covers the (N, S) pairs that get instantiated; these cover the
// table itself, which is what a new row is added to.
#define FAST_HADAMARD_ONESIDED_TABLE_ASSERT(NVal, STall, SShort)                        \
    static_assert(((NVal) & ((NVal) - 1)) == 0, "case table N must be a power of two"); \
    static_assert((SShort) >= 1 && (STall) >= (SShort), "the tall tile cannot be the shorter one");

FAST_HADAMARD_ONESIDED_CASES(FAST_HADAMARD_ONESIDED_TABLE_ASSERT)

#undef FAST_HADAMARD_ONESIDED_TABLE_ASSERT

#if defined(__CHECK_FEATURE_AT_PRECOMPILE) || (__CCE_AICORE__ == 220 && defined(__DAV_C220_CUBE__))

namespace {

// A credit on (src pipe, dst pipe, id) says either that data has landed or that a resource is
// free again. One id per channel:
//
//   EV_X0..3  MTE2->MTE1  an L1 input slot is filled
//             MTE1->MTE2  that same slot is free again
//   EV_A0/A1  M->MTE1     an L0A slot is free, the matmul has read it
//   EV_ACC    FIX->M      an L0C accumulator is free, the store has read it
//   EV_MOV    MTE1->M     the TMOV into L0A has landed
//   EV_OUT    M->FIX      the accumulator holds the finished product
//
// One id must not carry two channels out of the SAME pipe: credits are keyed on the source,
// so a waiter on one channel can take the other's and run ahead. Read the map by source and
// no id repeats -- MTE1 drives EV_X* and EV_MOV, M drives EV_A* and EV_OUT. The two reuses of
// EVENT_ID0 are both outside that rule: EV_OUT leaves a different pipe than EV_X0, and the
// operand loader, which shares EV_X0 outright, completes before the ring opens.
//
// Macros, not constexpr: bisheng accepts only a literal EVENT_ID* token or a template
// non-type argument as the third set_flag / wait_flag argument, which is also why the slot
// and the parity are template arguments throughout.
#define EV_X0 EVENT_ID0
#define EV_X1 EVENT_ID1
#define EV_X2 EVENT_ID2
#define EV_X3 EVENT_ID3
#define EV_A0 EVENT_ID4
#define EV_A1 EVENT_ID5
#define EV_ACC EVENT_ID6
#define EV_MOV EVENT_ID7
#define EV_OUT EVENT_ID0

// Buffer map for one (N, S) pair.
template <uint32_t N, uint32_t S>
struct TileLayout {
    static constexpr uint32_t kTileElems = S * N;
    static constexpr unsigned kTileBytes = kTileElems * sizeof(half);
    static constexpr unsigned kAccBytes = kTileElems * sizeof(float);
    static constexpr unsigned kHBytes = N * N * sizeof(half);

    // Two forms only, and every size reaches one: H resident in L0B whole, or the +-H_M pair
    // resident instead. Either way no tile ever loads H.
    static constexpr bool kResident = Common::OnesidedHResident(N);
    static constexpr uint32_t kM = (N < BLOCK_M) ? N : BLOCK_M;
    static constexpr uint32_t kBlk = N / kM;
    static constexpr bool kBlocked = !kResident && (kBlk > 1);
    static_assert(kResident || kBlocked, "every size must reach one of the bodies");
    static_assert(!kBlocked || (kBlk * kM == N && kM % Common::FRACTAL_SIZE == 0),
                  "M must divide N in whole fractal columns");

    static constexpr unsigned kHPair = kM * kM * sizeof(half);

    // Four, because RunRing prefetches three tiles ahead: tile i and tile i + 4 share a slot.
    static constexpr unsigned kXSlots = 4;

    static constexpr unsigned kL1H = 0;
    static constexpr unsigned kL1X = kL1H + (kResident ? kHBytes : 2 * kHPair);
    static_assert(kL1X + kXSlots * kTileBytes <= Common::L1_BYTES, "L1 overflow");

    static constexpr unsigned XSlot(uint32_t slot) { return kL1X + slot * kTileBytes; }

    static constexpr unsigned L1HSign(uint32_t sign) { return kL1H + (sign & 1U) * kHPair; }

    static constexpr unsigned kL0aX = 0;
    static constexpr unsigned kL0aSlot = kResident ? kTileBytes : S * kM * sizeof(half);
    static constexpr unsigned kAccSlots = (2 * kAccBytes <= Common::L0C_BYTES) ? 2U : 1U;
    static constexpr unsigned kL0aSlots = (2 * kL0aSlot <= Common::L0AB_BYTES) ? 2U : 1U;
    static_assert(kL0aSlot <= Common::L0AB_BYTES, "L0A overflow");
    // The ring's write-after-read edges alternate EV_A0/EV_A1 by tile parity, so the two
    // parities must land on two different slots. A single slot makes both ids guard one buffer
    // and the next tile's TMOV overruns the TMATMUL still reading it. Halve S rather than
    // relax this.
    static_assert(kL0aSlots == 2U, "S too tall to double-buffer L0A");
    static constexpr unsigned L0aX(uint32_t i) { return kL0aX + (kL0aSlots == 2U ? (i & 1U) : 0U) * kL0aSlot; }

    static constexpr unsigned XBlock(uint32_t slot, uint32_t i) { return XSlot(slot) + i * kM * S * sizeof(half); }

    static constexpr unsigned kL0bH = 0;
    static_assert(kResident ? (kHBytes <= Common::L0AB_BYTES) : (2 * kHPair <= Common::L0AB_BYTES), "L0B overflow");
    static constexpr unsigned L0bH(uint32_t sign) { return kL0bH + (kResident ? 0U : (sign & 1U) * kHPair); }

    static_assert(kAccBytes <= Common::L0C_BYTES, "L0C overflow");
    static constexpr unsigned L0cAcc(bool par) { return (kAccSlots == 2U && par) ? kAccBytes : 0; }

    static constexpr unsigned L0cBlock(unsigned base, uint32_t j) { return base + j * kM * S * sizeof(float); }
};

// GM -> L1 -> L0B once per core. The operand buffer holds exactly the form this reads --
// H_N, or the +-H_M pair -- starting at offset 0 either way.
template <uint32_t N, uint32_t S>
AICORE void LoadHadamard(__gm__ half* h)
{
    using L = TileLayout<N, S>;
    if constexpr (L::kBlocked) {
        for (uint32_t s = 0; s < 2; ++s) {
            Common::MatTile<L::kM, L::kM> h_l1;
            TASSIGN(h_l1, L::L1HSign(s));

            __gm__ half* src = h + s * L::kM * L::kM;
            Common::GmTile<L::kM, L::kM> h_gm(src);
            TASSIGN(h_gm, src);
            TLOAD(h_l1, h_gm);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_X0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EV_X0);
        for (uint32_t s = 0; s < 2; ++s) {
            Common::MatTile<L::kM, L::kM> h_l1;
            TileRight<half, L::kM, L::kM> h_l0b;
            TASSIGN(h_l1, L::L1HSign(s));
            TASSIGN(h_l0b, L::L0bH(s));
            TMOV(h_l0b, h_l1);
        }
        set_flag(PIPE_MTE1, PIPE_M, EV_MOV);
        wait_flag(PIPE_MTE1, PIPE_M, EV_MOV);
    } else if constexpr (L::kResident) {
        Common::MatTile<N, N> h_l1;
        TASSIGN(h_l1, L::kL1H);
        Common::GmTile<N, N> h_gm(h);
        TASSIGN(h_gm, h);
        TLOAD(h_l1, h_gm);
        set_flag(PIPE_MTE2, PIPE_MTE1, EV_X0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EV_X0);

        TileRight<half, N, N> h_l0b;
        TASSIGN(h_l0b, L::kL0bH);
        TMOV(h_l0b, h_l1);
        set_flag(PIPE_MTE1, PIPE_M, EV_MOV);
        wait_flag(PIPE_MTE1, PIPE_M, EV_MOV);
    }
}

template <uint32_t N, uint32_t S, uint32_t Slot, event_t EvX>
AICORE void IssueTileLoad(__gm__ half* x, uint32_t sample, uint32_t rows, bool wait_slot)
{
    using L = TileLayout<N, S>;

    if (wait_slot) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EvX);
    }

    Common::MatTileV<S, N, DYNAMIC> x_l1;
    TASSIGN(x_l1, L::XSlot(Slot));
    x_l1.SetValidRow(rows);
    __gm__ half* x_tile = x + sample * N;

    Common::GmTileDyn<S, N> x_gm(x_tile);
    TASSIGN(x_gm, x_tile);
    x_gm.template SetShape<GlobalTensorDim::DIM_3>(rows);
    TLOAD(x_l1, x_gm);
    set_flag(PIPE_MTE2, PIPE_MTE1, EvX);
}

template <uint32_t N, uint32_t S, uint32_t XSlot, bool APar, event_t EvA>
AICORE void BlockStep(unsigned acc_base, uint32_t i)
{
    using L = TileLayout<N, S>;

    Common::MatTile<S, L::kM> x_l1;
    TileLeft<half, S, L::kM> x_l0a;
    TASSIGN(x_l1, L::XBlock(XSlot, i));
    TASSIGN(x_l0a, L::L0aX(APar ? 1U : 0U));

    wait_flag(PIPE_M, PIPE_MTE1, EvA);
    TMOV(x_l0a, x_l1);
    set_flag(PIPE_MTE1, PIPE_M, EV_MOV);
    wait_flag(PIPE_MTE1, PIPE_M, EV_MOV);

    for (uint32_t j = 0; j < L::kBlk; ++j) {
        TileAcc<float, S, L::kM> acc_j;
        TASSIGN(acc_j, L::L0cBlock(acc_base, j));
        TileRight<half, L::kM, L::kM> h_j;
        TASSIGN(h_j, L::L0bH(Common::PopcountParity(i, j)));

        if (i == 0) {
            TMATMUL(acc_j, x_l0a, h_j);
        } else {
            TMATMUL_ACC(acc_j, x_l0a, h_j);
        }
    }
    set_flag(PIPE_M, PIPE_MTE1, EvA);
}

template <uint32_t N, uint32_t S, uint32_t Slot, bool Par, event_t EvX, event_t EvA>
AICORE void OnesidedTile(__gm__ half* y, uint32_t sample, uint32_t rows, bool free_slot, bool wait_acc, bool free_acc,
                         bool wait_a, bool free_a)
{
    using L = TileLayout<N, S>;

    wait_flag(PIPE_MTE2, PIPE_MTE1, EvX);

    TileAcc<float, S, N> acc;
    TASSIGN(acc, L::L0cAcc(Par));

    if constexpr (L::kResident) {
        Common::MatTile<S, N> x_l1;
        TileLeft<half, S, N> x_l0a;
        TASSIGN(x_l1, L::XSlot(Slot));
        TASSIGN(x_l0a, L::L0aX(Par ? 1U : 0U));

        if (wait_a) {
            wait_flag(PIPE_M, PIPE_MTE1, EvA);
        }
        TMOV(x_l0a, x_l1);
        if (free_slot) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EvX);
        }

        TileRight<half, N, N> h_l0b;
        TASSIGN(h_l0b, L::kL0bH);

        if (wait_acc) {
            wait_flag(PIPE_FIX, PIPE_M, EV_ACC);
        }
        set_flag(PIPE_MTE1, PIPE_M, EV_MOV);
        wait_flag(PIPE_MTE1, PIPE_M, EV_MOV);
        TMATMUL(acc, x_l0a, h_l0b);
        if (free_a) {
            set_flag(PIPE_M, PIPE_MTE1, EvA);
        }
    } else if constexpr (L::kBlocked) {
        if (wait_acc) {
            wait_flag(PIPE_FIX, PIPE_M, EV_ACC);
        }
        const unsigned acc_base = L::L0cAcc(Par);
        for (uint32_t i = 0; i < L::kBlk; ++i) {
            if (i & 1U) {
                BlockStep<N, S, Slot, true, EV_A1>(acc_base, i);
            } else {
                BlockStep<N, S, Slot, false, EV_A0>(acc_base, i);
            }
        }
        if (free_slot) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EvX);
        }
    }

    set_flag(PIPE_M, PIPE_FIX, EV_OUT);
    wait_flag(PIPE_M, PIPE_FIX, EV_OUT);

    // The cube ran all S rows whatever `rows` says. The transform is per-sample, so the
    // surplus rows reach only output rows this store never writes.
    TileAcc<float, S, N, DYNAMIC> acc_out;
    TASSIGN(acc_out, L::L0cAcc(Par));
    acc_out.SetValidRow(rows);
    __gm__ half* y_tile = y + sample * N;
    Common::GmTileDyn<S, N> y_gm(y_tile);
    TASSIGN(y_gm, y_tile);
    y_gm.template SetShape<GlobalTensorDim::DIM_3>(rows);
    TSTORE(y_gm, acc_out);
    if (free_acc) {
        set_flag(PIPE_FIX, PIPE_M, EV_ACC);
    }
}

// A core's span as one ring: every tile at its natural position, every tile masked to
// min(S, rows left). A full tile is just where that min picks S, so there is no special last
// tile.
//
// NOTE: the ring does NOT drain itself. Anything placed after it that reuses L1, L0A or the
// accumulator must first hand the buffers over on FIX -> M, M -> MTE1 and MTE1 -> MTE2, or
// the cube faults with FIXP reading L0C while M overwrites it.
template <uint32_t N, uint32_t S>
AICORE void RunRing(__gm__ half* x, __gm__ half* y, uint32_t base, uint32_t end)
{
    // Exactly one tile is ever short, so every row count below picks between `rest` and the
    // constant S.
    const uint32_t span = end - base;
    const uint32_t last = (span - 1) / S;
    const uint32_t rest = span - last * S;

    using L = TileLayout<N, S>;
    constexpr uint32_t kAcc = L::kAccSlots;

    if constexpr (!L::kResident) {
        set_flag(PIPE_M, PIPE_MTE1, EV_A0);
        set_flag(PIPE_M, PIPE_MTE1, EV_A1);
    }

    IssueTileLoad<N, S, 0, EV_X0>(x, base, last == 0 ? rest : S, false);
    if (last > 0) {
        IssueTileLoad<N, S, 1, EV_X1>(x, base + S, last == 1 ? rest : S, false);
    }
    if (last > 1) {
        IssueTileLoad<N, S, 2, EV_X2>(x, base + 2 * S, last == 2 ? rest : S, false);
    }

    for (uint32_t i = 0; i <= last; ++i) {
        const uint32_t cur = base + i * S;
        const uint32_t crow = (i == last) ? rest : S;
        const bool prefetch = (i + 3 <= last);
        const uint32_t next = cur + 3 * S;
        const uint32_t nrow = (i + 3 == last) ? rest : S;

        const bool pwait = (i >= 1);
        const bool fslot = (i + 4 <= last);
        const bool wacc = (i >= kAcc);
        const bool facc = (i + kAcc <= last);
        const bool wa = (i >= 2);
        const bool fa = (i + 2 <= last);

        switch (i & 3U) {
            case 0:
                if (prefetch) {
                    IssueTileLoad<N, S, 3, EV_X3>(x, next, nrow, pwait);
                }
                OnesidedTile<N, S, 0, false, EV_X0, EV_A0>(y, cur, crow, fslot, wacc, facc, wa, fa);
                break;
            case 1:
                if (prefetch) {
                    IssueTileLoad<N, S, 0, EV_X0>(x, next, nrow, pwait);
                }
                OnesidedTile<N, S, 1, true, EV_X1, EV_A1>(y, cur, crow, fslot, wacc, facc, wa, fa);
                break;
            case 2:
                if (prefetch) {
                    IssueTileLoad<N, S, 1, EV_X1>(x, next, nrow, pwait);
                }
                OnesidedTile<N, S, 2, false, EV_X2, EV_A0>(y, cur, crow, fslot, wacc, facc, wa, fa);
                break;
            default:
                if (prefetch) {
                    IssueTileLoad<N, S, 2, EV_X2>(x, next, nrow, pwait);
                }
                OnesidedTile<N, S, 3, true, EV_X3, EV_A1>(y, cur, crow, fslot, wacc, facc, wa, fa);
                break;
        }
    }

    if constexpr (!L::kResident) {
        wait_flag(PIPE_M, PIPE_MTE1, EV_A0);
        wait_flag(PIPE_M, PIPE_MTE1, EV_A1);
    }
}

// One tile, standalone. It has no neighbour to wait for or signal to, so every credit is
// skipped. Not RunRing: that would instantiate its loop and all four slot/parity combinations
// at every size RunShortSpan can reach.
template <uint32_t N, uint32_t S>
AICORE void OneTile(__gm__ half* x, __gm__ half* y, uint32_t sample, uint32_t rows)
{
    using L = TileLayout<N, S>;
    if constexpr (!L::kResident) {
        set_flag(PIPE_M, PIPE_MTE1, EV_A0);
        set_flag(PIPE_M, PIPE_MTE1, EV_A1);
    }
    IssueTileLoad<N, S, 0, EV_X0>(x, sample, rows, false);
    OnesidedTile<N, S, 0, false, EV_X0, EV_A0>(y, sample, rows, false, false, false, false, false);
    if constexpr (!L::kResident) {
        wait_flag(PIPE_M, PIPE_MTE1, EV_A0);
        wait_flag(PIPE_M, PIPE_MTE1, EV_A1);
    }
}

// A span of 1..S samples, as one tile of the smallest size that covers it. Masking is free on
// the transfers but not on the tile -- the cube runs all S rows regardless -- so a short span
// in a top-level tile wastes most of it. A compile-time choice, not a chain: exactly one tile
// runs. 16 is the floor, below which TMOV's TExtract rejects the tile.
template <uint32_t N, uint32_t S>
AICORE void RunShortSpan(__gm__ half* x, __gm__ half* y, uint32_t sample, uint32_t span)
{
    if constexpr (S > Common::FRACTAL_SIZE) {
        if (span <= S / 2) {
            RunShortSpan<N, S / 2>(x, y, sample, span);
            return;
        }
    }
    OneTile<N, S>(x, y, sample, span);
}

// Consume [sample, end) ascending, as one unit of work: a ring of S-sample tiles, or a single
// smaller tile when the span cannot fill half of one. The remainder stays INSIDE the ring,
// where it overlaps its predecessor; split off it would need the handoff above and overlap
// nothing.
template <uint32_t N, uint32_t S>
AICORE void RunTiles(__gm__ half* x, __gm__ half* y, uint32_t sample, uint32_t end)
{
    const uint32_t span = end - sample;
    if (span == 0) {
        return;
    }

    if constexpr (S > Common::FRACTAL_SIZE) {
        if (span <= S / 2) {
            RunShortSpan<N, S / 2>(x, y, sample, span);
            return;
        }
    }
    RunRing<N, S>(x, y, sample, end);
}

template <uint32_t N, uint32_t S>
AICORE void RunOnesided(__gm__ half* x, __gm__ half* h, __gm__ half* y, uint32_t batch)
{
    static_assert(N % Common::FRACTAL_SIZE == 0, "cube tiles need 16-aligned N");
    static_assert(S >= 1, "at least one sample per tile");

    const uint32_t num_cores = block_num;
    const uint32_t core_id = get_block_idx();

    // Split by TILES, so every core but the last gets a whole number of them and only the
    // truncated core ends on a short tile.
    const uint32_t tiles_per_core = Common::DivRoundUp(Common::DivRoundUp(batch, S), num_cores);
    const uint32_t begin = tiles_per_core * S * core_id;
    if (begin >= batch) {
        return;
    }
    uint32_t end = begin + tiles_per_core * S;
    if (end > batch) {
        end = batch;
    }

    LoadHadamard<N, S>(h);
    RunTiles<N, S>(x, y, begin, end);
}

#define FAST_HADAMARD_ONESIDED_DISPATCH_CASE(NVal, STall, SShort) \
    case NVal:                                                    \
        if constexpr ((STall) == (SShort)) {                      \
            RunOnesided<NVal, STall>(x, h, y, batch);             \
        } else if (batch >= TILES_TO_PIPELINE * (STall)) {        \
            RunOnesided<NVal, STall>(x, h, y, batch);             \
        } else {                                                  \
            RunOnesided<NVal, SShort>(x, h, y, batch);            \
        }                                                         \
        return;

AICORE void DispatchOnesided(__gm__ half* x, __gm__ half* h, __gm__ half* y, uint32_t batch, uint32_t n)
{
    if (batch == 0) {
        return;
    }
    switch (n) {
        FAST_HADAMARD_ONESIDED_CASES(FAST_HADAMARD_ONESIDED_DISPATCH_CASE)

        // Unsupported n: the torch op validates, so reaching here is a bug upstream rather
        // than something to handle.
        default:
            return;
    }
}

#undef FAST_HADAMARD_ONESIDED_DISPATCH_CASE
#undef EV_X0
#undef EV_X1
#undef EV_X2
#undef EV_X3
#undef EV_A0
#undef EV_A1
#undef EV_ACC
#undef EV_MOV
#undef EV_OUT

} // namespace

#endif

// ---- Kernel launch entry ----
__global__ __aicore__ void FastHadamardOnesidedKernel(__gm__ uint8_t* x, __gm__ uint8_t* h, __gm__ uint8_t* y,
                                                      uint32_t batch, uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#if defined(__CHECK_FEATURE_AT_PRECOMPILE) || (__CCE_AICORE__ == 220 && defined(__DAV_C220_CUBE__))
    DispatchOnesided((__gm__ half*)x, (__gm__ half*)h, (__gm__ half*)y, batch, n);
#endif
}

void FastHadamardOnesidedKernelLaunch(uint32_t blockDim, void* stream, uint8_t* x, uint8_t* h, uint8_t* y,
                                      uint32_t batch, uint32_t n)
{
    FastHadamardOnesidedKernel<<<blockDim, nullptr, stream>>>(x, h, y, batch, n);
}

// ---- Host launch-grid schedule ----

// S the kernel will run for this shape, mirroring DispatchOnesided off the same table.
#define FAST_HADAMARD_ONESIDED_SAMPLES_CASE(NVal, STall, SShort) \
    case NVal:                                                   \
        return (batch >= TILES_TO_PIPELINE * (STall)) ? (STall) : (SShort);

uint32_t OnesidedSamplesPerTile(uint32_t batch, uint32_t n)
{
    switch (n) {
        FAST_HADAMARD_ONESIDED_CASES(FAST_HADAMARD_ONESIDED_SAMPLES_CASE)
        default:
            return 1;
    }
}

#undef FAST_HADAMARD_ONESIDED_SAMPLES_CASE

// The tall tile of this N, so the schedule below can tell which tier S came from.
#define FAST_HADAMARD_ONESIDED_TALL_CASE(NVal, STall, SShort) \
    case NVal:                                                \
        return (STall);

uint32_t OnesidedTallSamplesPerTile(uint32_t n)
{
    switch (n) {
        FAST_HADAMARD_ONESIDED_CASES(FAST_HADAMARD_ONESIDED_TALL_CASE)
        default:
            return 1;
    }
}

#undef FAST_HADAMARD_ONESIDED_TALL_CASE

// blockDim = sqrt(k * tiles) trades core count against keeping each core's pipes full, with k
// fitted per (N, tile). Calibration, not a rule -- resweep it whenever the tile geometry, the
// crossover or BLOCK_M changes. The default is only reached if the case table grows a size
// this has not been fitted for; sweep blockDim and add the entry.
double OnesidedTileRunK(uint32_t n, bool tall)
{
    constexpr double DEFAULT_TILE_RUN_K = 8.0;
    switch (n) {
        case 64:
            return tall ? 7.51 : 5.52;
        case 128:
            return 7.51;
        case 256:
            return 15.02;
        case 512:
            return 23.02;
        default:
            return DEFAULT_TILE_RUN_K;
    }
}

// Pick blockDim for one launch: enough cores to use the part, but not so many that each core's
// tile run is too short to fill its pipes. blockDim cannot change the result, only the time.
// Called with batch >= 1, so `tiles` below is >= 1.
uint32_t OnesidedBlockDim(uint32_t batch, uint32_t n, uint32_t maxBlockDim)
{
    const uint32_t samples = OnesidedSamplesPerTile(batch, n);
    const uint32_t tiles = (batch + samples - 1) / samples;
    const double k = OnesidedTileRunK(n, samples == OnesidedTallSamplesPerTile(n));
    uint32_t cores = static_cast<uint32_t>(std::lround(std::sqrt(k * static_cast<double>(tiles))));
    if (cores > maxBlockDim) {
        cores = maxBlockDim;
    }
    if (cores == 0) {
        cores = 1; // a part that reports no cube cores, or a k so small the sqrt rounds to zero
    }
    // Drop the cores that would be launched with nothing to do: the kernel splits the batch as
    // tiles_per_core = ceil(tiles / block_num), so every core from ceil(tiles / tiles_per_core)
    // on finds begin >= batch and returns. Re-deriving block_num from that count leaves
    // tiles_per_core -- and so every core's range -- bit-identical.
    const uint32_t tilesPerCore = (tiles + cores - 1) / cores;
    return (tiles + tilesPerCore - 1) / tilesPerCore;
}

// ---- Torch ops: the operand buffer, and the transform that is handed one back ----

// The supported range is the case table's span, so it cannot be widened without adding a
// tile schedule. The top is a compute crossover, not a capacity limit -- see README.md.
#define FAST_HADAMARD_ONESIDED_N_CASE(NVal, ...) (NVal),
constexpr int64_t ONESIDED_NS[] = {FAST_HADAMARD_ONESIDED_CASES(FAST_HADAMARD_ONESIDED_N_CASE)};
#undef FAST_HADAMARD_ONESIDED_N_CASE

constexpr int64_t MIN_ONESIDED_N = *std::min_element(std::begin(ONESIDED_NS), std::end(ONESIDED_NS));
constexpr int64_t MAX_ONESIDED_N = *std::max_element(std::begin(ONESIDED_NS), std::end(ONESIDED_NS));

// The form LoadHadamard reads: the +-H_M pair once H_n stops fitting L0B beside a second slot.
// A pure function of n, so one operand serves every launch at that n, whatever the batch.
bool OnesidedBlocked(int64_t n) { return !Common::OnesidedHResident(static_cast<uint32_t>(n)); }

// What both entry points need of x. Device-independent: the Meta kernels run these too.
void CheckOnesidedN(const torch::Tensor& x)
{
    TORCH_CHECK(x.scalar_type() == at::kHalf, "x dtype must be float16");
    TORCH_CHECK(x.dim() >= 1, "x rank must be >= 1");

    const int64_t n = x.size(x.dim() - 1);
    TORCH_CHECK(n >= MIN_ONESIDED_N && n <= MAX_ONESIDED_N, "last dim n=", n, " out of supported range [",
                MIN_ONESIDED_N, ", ", MAX_ONESIDED_N, "]; use fast_hadamard_twosided above it");
    TORCH_CHECK((n & (n - 1)) == 0, "last dim n=", n, " is not a power of two");
}

void CheckOnesided(const torch::Tensor& x, const torch::Tensor& h, const torch::Tensor& y)
{
    CheckOnesidedN(x);
    TORCH_CHECK(y.scalar_type() == at::kHalf, "out dtype must be float16");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous(), "x and out must be contiguous");
    TORCH_CHECK(x.sizes() == y.sizes(), "out must have the same shape as x");

    const int64_t n = x.size(x.dim() - 1);
    TORCH_CHECK(x.numel() % n == 0, "total elements not divisible by n");
    Common::CheckOperand(h, "h", static_cast<uint32_t>(n), BLOCK_M, OnesidedBlocked(n), x.device());
}

// Shared by both entry points: `h` is the operand for x's last dim, and `y` is the output,
// which may be `x` itself.
int64_t LaunchOnesided(torch::Tensor& x, const torch::Tensor& h, torch::Tensor& y)
{
    TORCH_CHECK(torch_npu::utils::is_npu(x), "x must be on the NPU device");
    TORCH_CHECK(torch_npu::utils::is_npu(y), "out must be on the NPU device");
    TORCH_CHECK(x.device() == y.device(), "x and out must be on the same device");
    CheckOnesided(x, h, y);

    const int64_t n = x.size(x.dim() - 1);
    const uint32_t batch = static_cast<uint32_t>(x.numel() / n);
    if (batch == 0) {
        return 0;
    }
    const uint32_t blockDim = OnesidedBlockDim(batch, static_cast<uint32_t>(n), Common::CubeCoreNum(x.device()));

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("fast_hadamard_onesided", [=]() -> int {
        FastHadamardOnesidedKernelLaunch(blockDim, stream, (uint8_t*)x.data_ptr(), (uint8_t*)h.data_ptr(),
                                         (uint8_t*)y.data_ptr(), batch, static_cast<uint32_t>(n));
        return 0;
    });
    return 0;
}

// Built from `like`'s last dim and device; only its shape is read. Call this once per shape and
// keep the result: it is the same buffer for every launch at that n.
at::Tensor FastHadamardOnesidedOperandNpu(const torch::Tensor& like)
{
    TORCH_CHECK(torch_npu::utils::is_npu(like), "like must be on the NPU device");
    CheckOnesidedN(like);
    const int64_t n = like.size(like.dim() - 1);
    return Common::HadamardOperandBuffer<ACL_FORMAT_ND>(static_cast<uint32_t>(n), BLOCK_M, OnesidedBlocked(n),
                                                        like.device());
}

int64_t FastHadamardOnesidedNpu(torch::Tensor& x, const torch::Tensor& h, torch::Tensor& y)
{
    TORCH_CHECK(at::get_overlap_status(x, y) == at::MemOverlapStatus::No,
                "out must not share memory with x; for the in-place transform call "
                "fast_hadamard_onesided_(x, h)");
    return LaunchOnesided(x, h, y);
}

void FastHadamardOnesidedInplaceNpu(torch::Tensor& x, const torch::Tensor& h) { LaunchOnesided(x, h, x); }

at::Tensor FastHadamardOnesidedOperandMeta(const torch::Tensor& like)
{
    CheckOnesidedN(like);
    const int64_t n = like.size(like.dim() - 1);
    return at::empty({Common::OperandElems(static_cast<uint32_t>(n), BLOCK_M, OnesidedBlocked(n))}, like.options());
}

int64_t FastHadamardOnesidedMeta(torch::Tensor& x, const torch::Tensor& h, torch::Tensor& y)
{
    CheckOnesided(x, h, y);
    return 0;
}

void FastHadamardOnesidedInplaceMeta(torch::Tensor& x, const torch::Tensor& h) { CheckOnesided(x, h, x); }

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("fast_hadamard_onesided_operand(Tensor like) -> Tensor");
    m.def("fast_hadamard_onesided(Tensor x, Tensor h, Tensor(a!) out) -> int");
    m.def("fast_hadamard_onesided_(Tensor(a!) x, Tensor h) -> ()");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("fast_hadamard_onesided_operand", FastHadamardOnesidedOperandNpu);
    m.impl("fast_hadamard_onesided", FastHadamardOnesidedNpu);
    m.impl("fast_hadamard_onesided_", FastHadamardOnesidedInplaceNpu);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("fast_hadamard_onesided_operand", FastHadamardOnesidedOperandMeta);
    m.impl("fast_hadamard_onesided", FastHadamardOnesidedMeta);
    m.impl("fast_hadamard_onesided_", FastHadamardOnesidedInplaceMeta);
}

#undef FAST_HADAMARD_ONESIDED_CASES

} // namespace FastHadamardOnesided
} // namespace ascend_ops
