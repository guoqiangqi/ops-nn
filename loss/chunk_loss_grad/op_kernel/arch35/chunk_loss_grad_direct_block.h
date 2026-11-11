/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#pragma once
#include "blaze/gemm/block/block_mmad_matmul_basic.h"

namespace ChunkLossGradDirect {
// Source-backed custom Block: Basic's Copy/Mmad sequence, with explicit L1
// ownership and a split-M UB epilogue. No vendored header is modified.
template <class T>
class DirectBlock {
    using LA = asc::te::nd_ext_layout_ptn;
    using DN = asc::te::dn_ext_layout_ptn;
    using NZ = asc::te::nz_layout_ptn;
    using ZN = asc::te::zn_layout_ptn;

public:
    __aicore__ inline DirectBlock()
    {
        if ASCEND_IS_AIC {
            AscendC::SetMMLayoutTransform(true);
            ReleaseL0C(0);
            ReleaseL0C(1);
        }
    }
    __aicore__ inline ~DirectBlock()
    {
        if ASCEND_IS_AIC {
            WaitL0C(0);
            WaitL0C(1);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SetMMLayoutTransform(false);
        }
    }

    template <bool l1Input, bool ubOutput, class A, class B, class C>
    __aicore__ inline void Run(A& a, B& b, C& c, uint32_t m, uint32_t n, uint32_t k)
    {
        const uint32_t cs = tiles & 1;
        WaitL0C(cs);
        auto lc = asc::te::frame_layout_format<NZ, asc::te::_16>{}(m, n);
        auto cc = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, float>(cs * 128 * 1024), lc);
        auto gm2l1 = asc::te::make_copy(asc::te::copy_gm_to_l1{}, Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
        for (uint32_t kb = 0; kb < k; kb += 256) {
            const uint32_t kl = k - kb < 256 ? k - kb : 256;
            const uint32_t stage = l1Sequence & 1;
            const uint32_t base = stage * 128 * 1024;
            auto al = asc::te::frame_layout_format<NZ, asc::te::layout_trait_default<T>>{}(m, kl);
            auto at = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, T>(base), al);
            using BL = AscendC::Std::conditional_t<l1Input, NZ, ZN>;
            auto bl = asc::te::frame_layout_format<BL, asc::te::layout_trait_default<T>>{}(kl, n);
            // M1's A is already resident in the dedicated G slots. Its B
            // can use the entire128KiB staging slot (K256 x N256). M0
            // divides the same slot into64KiB A and64KiB B regions.
            constexpr uint32_t bOffset = l1Input ? 0 : 64 * 1024;
            auto bt = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, T>(base + bOffset), bl);
            Blaze::Gemm::LockMte2(stage);
            if constexpr (!l1Input) {
                auto src = a.slice(asc::te::make_coord(0, int64_t(kb)), asc::te::make_shape(int64_t(m), int64_t(kl)));
                asc::te::copy(gm2l1, at, src);
            }
            auto bs = b.slice(asc::te::make_coord(int64_t(kb), 0), asc::te::make_shape(int64_t(kl), int64_t(n)));
            asc::te::copy(gm2l1, bt, bs);
            Blaze::Gemm::UnLockMte2(stage);
            // N256/K64 keeps each double-buffered L0B tile within32KiB.
            constexpr uint32_t baseK = l1Input ? 64 : 128;
            for (uint32_t kk = 0; kk < kl; kk += baseK) {
                const uint32_t k0 = kl - kk < baseK ? kl - kk : baseK;
                const uint32_t slot = l0Sequence & 1;
                auto a0l = asc::te::make_frame_layout<NZ, asc::te::layout_trait_default<T>>(m, k0);
                auto b0l = asc::te::make_frame_layout<ZN, asc::te::layout_trait_default<T>>(k0, n);
                auto a0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0a, T>(slot * 32 * 1024), a0l);
                auto b0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0b, T>(slot * 32 * 1024), b0l);
                Blaze::Gemm::LockMte1(stage);
                Blaze::Gemm::LockMte1(slot + 4);
                auto ca = asc::te::make_copy(asc::te::copy_l1_to_l0a{});
                if constexpr (l1Input) {
                    auto sa = a.slice(asc::te::make_coord(0, int64_t(kb + kk)),
                                      asc::te::make_shape(int64_t(m), int64_t(k0)));
                    asc::te::copy(ca, a0, sa);
                } else {
                    auto sa = at.slice(asc::te::make_coord(0, int64_t(kk)),
                                       asc::te::make_shape(int64_t(m), int64_t(k0)));
                    asc::te::copy(ca, a0, sa);
                }
                auto sb = bt.slice(asc::te::make_coord(int64_t(kk), 0), asc::te::make_shape(int64_t(k0), int64_t(n)));
                auto cb = asc::te::make_copy(asc::te::copy_l1_to_l0b{});
                asc::te::copy(cb, b0, sb);
                Blaze::Gemm::UnLockMte1(stage);
                Blaze::Gemm::UnLockMte1(slot + 4);
                Blaze::Gemm::LockM(slot + 4);
                auto flag = kb + kk + k0 == k ? asc::te::unit_flag_mode::enable_update :
                                                asc::te::unit_flag_mode::enable_keep;
                asc::te::mmad_params params{uint16_t(m), uint16_t(n), uint16_t(k0), flag, kb == 0 && kk == 0};
                constexpr auto op = asc::te::make_mmad(asc::te::mmad_operation{}, asc::te::mmad_trait_default{});
                asc::te::mmad(op.with(params), cc, a0, b0);
                Blaze::Gemm::UnLockM(slot + 4);
                ++l0Sequence;
            }
            ++l1Sequence;
        }
        if constexpr (ubOutput) {
            auto cp = asc::te::make_copy(asc::te::copy_l0c_to_ub{}, Blaze::Gemm::Tile::CopyL0C2UBTraitSplitM{});
            asc::te::l0c_to_ub_params params{asc::te::unit_flag_mode::enable_update};
            asc::te::copy(cp.with(params), c, cc);
        } else {
            auto cp = asc::te::make_copy(asc::te::copy_l0c_to_gm{});
            asc::te::l0c_to_gm_params params{asc::te::unit_flag_mode::enable_update};
            asc::te::copy(cp.with(params), c, cc);
        }
        ReleaseL0C(cs);
        ++tiles;
    }
    // Reuse each A (weight) K256 slice across up to four N128 fragments.
    // Adapted from this Block's streaming copy/MMAD sequence and Blaze's
    // A-L1-full-load ownership model. Full W does not fit beside resident G,
    // so only the current K slice stays resident across the N loop.
    // L1: A0/B0/A1/B1, each 64 KiB; L0A/B: the existing two32KiB slots.
    // M0 has four64KiB accumulators, disjoint until the ordered epilogue.
    // The epilogue publishes the original UB tiles in original N order.
    template <bool keepA0, class A, class B, class Epilogue>
    __aicore__ inline void RunLogitsReuse(A& a, B& b, uint32_t m, uint32_t n, uint32_t k, Epilogue& epilogue)
    {
        // Suspend the old two128KiB C-slot protocol before changing layouts.
        WaitL0C(0);
        WaitL0C(1);
        // IDs0/1: A K-slice slots. IDs2/3: independently rotated B slots.
        // MTE1 releases only after its last read of each corresponding slot.
        for (uint32_t aSlot = 0; aSlot < 2; ++aSlot) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(aSlot);
        }
        for (uint32_t bEvent = 2; bEvent < 4; ++bEvent) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bEvent);
        }
        auto gm2l1 = asc::te::make_copy(asc::te::copy_gm_to_l1{}, Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
        for (uint32_t kb = 0; kb < k; kb += 256) {
            const uint32_t kl = k - kb < 256 ? k - kb : 256;
            const uint32_t aSlot = (kb / 256) & 1;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(aSlot);
            auto al = asc::te::frame_layout_format<NZ, asc::te::layout_trait_default<T>>{}(m, kl);
            auto at = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, T>(aSlot * 128 * 1024), al);
            auto as = a.slice(asc::te::make_coord(0, int64_t(kb)), asc::te::make_shape(int64_t(m), int64_t(kl)));
            asc::te::copy(gm2l1, at, as);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(aSlot);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(aSlot);
            for (uint32_t n0 = 0; n0 < n; n0 += 128) {
                const uint32_t nc = n - n0 < 128 ? n - n0 : 128;
                const uint32_t bSlot = l1Sequence & 1;
                const uint32_t bEvent = 2 + bSlot;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(bEvent);
                auto bl = asc::te::frame_layout_format<ZN, asc::te::layout_trait_default<T>>{}(kl, nc);
                auto bt = asc::te::make_tensor(
                    asc::te::make_mem_ptr<asc::te::location::l1, T>(bSlot * 128 * 1024 + 64 * 1024), bl);
                auto bs = b.slice(asc::te::make_coord(int64_t(kb), int64_t(n0)),
                                  asc::te::make_shape(int64_t(kl), int64_t(nc)));
                asc::te::copy(gm2l1, bt, bs);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(bEvent);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bEvent);
                auto cl = asc::te::frame_layout_format<NZ, asc::te::_16>{}(m, nc);
                auto cc = asc::te::make_tensor(
                    asc::te::make_mem_ptr<asc::te::location::l0c, float>((n0 / 128) * 64 * 1024), cl);
                for (uint32_t kk = 0; kk < kl; kk += 128) {
                    const uint32_t k0 = kl - kk < 128 ? kl - kk : 128;
                    const uint32_t slot = l0Sequence & 1;
                    auto a0l = asc::te::make_frame_layout<NZ, asc::te::layout_trait_default<T>>(m, k0);
                    auto b0l = asc::te::make_frame_layout<ZN, asc::te::layout_trait_default<T>>(k0, nc);
                    auto a0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0a, T>(slot * 32 * 1024),
                                                   a0l);
                    auto b0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0b, T>(slot * 32 * 1024),
                                                   b0l);
                    Blaze::Gemm::LockMte1(slot + 4);
                    auto sa = at.slice(asc::te::make_coord(0, int64_t(kk)),
                                       asc::te::make_shape(int64_t(m), int64_t(k0)));
                    auto sb = bt.slice(asc::te::make_coord(int64_t(kk), 0),
                                       asc::te::make_shape(int64_t(k0), int64_t(nc)));
                    auto ca = asc::te::make_copy(asc::te::copy_l1_to_l0a{});
                    auto cb = asc::te::make_copy(asc::te::copy_l1_to_l0b{});
                    // A's two K128 halves stay in their original L0A slots
                    // across N fragments. An odd single-half K tail rotates
                    // l0Sequence per N, so that case retains the original copy.
                    if constexpr (keepA0) {
                        if (n0 == 0 || kl <= 128) {
                            asc::te::copy(ca, a0, sa);
                        }
                    } else {
                        asc::te::copy(ca, a0, sa);
                    }
                    asc::te::copy(cb, b0, sb);
                    Blaze::Gemm::UnLockMte1(slot + 4);
                    Blaze::Gemm::LockM(slot + 4);
                    const bool lastK = kb + kk + k0 == k;
                    auto flag = lastK ? asc::te::unit_flag_mode::enable_update : asc::te::unit_flag_mode::enable_keep;
                    asc::te::mmad_params params{uint16_t(m), uint16_t(nc), uint16_t(k0), flag, kb == 0 && kk == 0};
                    constexpr auto op = asc::te::make_mmad(asc::te::mmad_operation{}, asc::te::mmad_trait_default{});
                    asc::te::mmad(op.with(params), cc, a0, b0);
                    Blaze::Gemm::UnLockM(slot + 4);
                    ++l0Sequence;
                }
                // Both K128 reads have been issued on MTE1 before releasing B.
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bEvent);
                ++l1Sequence;
                // Queue each matching Fixpipe after its final update, in N order.
                // No C slot is reused until the group-wide FIX drain below.
                if (kb + kl == k) {
                    epilogue(cc, nc);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(aSlot);
        }
        for (uint32_t aSlot = 0; aSlot < 2; ++aSlot) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(aSlot);
        }
        for (uint32_t bEvent = 2; bEvent < 4; ++bEvent) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(bEvent);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        // Resume the unchanged M1 two128KiB C-slot protocol.
        ReleaseL0C(0);
        ReleaseL0C(1);
    }

    __aicore__ inline void Drain()
    {
        for (uint32_t i = 0; i < 2; ++i) {
            WaitL0C(i);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < 2; ++i) {
            ReleaseL0C(i);
        }
    }

private:
    __aicore__ inline void WaitL0C(uint32_t slot) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(slot); }
    __aicore__ inline void ReleaseL0C(uint32_t slot) { AscendC::SetFlag<AscendC::HardEvent::FIX_M>(slot); }
    uint32_t tiles = 0, l1Sequence = 0, l0Sequence = 0;
};
} // namespace ChunkLossGradDirect
