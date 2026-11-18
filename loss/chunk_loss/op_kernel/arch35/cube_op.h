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
 * \file cube_op.h
 * \brief Cube pipelines for ChunkLoss on arch35.
 *
 * Pass1 rotates K tiles. Pass2 can keep dZ in L1A while double-buffering W and the dH output.
 */
#ifndef CHUNKLOSS_ARCH35_CUBE_OP_H_
#define CHUNKLOSS_ARCH35_CUBE_OP_H_

#include "chunk_loss_common_arch35.h"
#include "chunk_loss_cube_helper.h"

namespace NsChunkLoss {

template <typename Element, uint32_t TileM, bool kL0cToUb = false, bool kPairedPass2 = false>
class CubeOp {
public:
    static constexpr uint32_t STAGES = 2;
    static constexpr uint32_t DH_A_SLOTS = 3;
    static constexpr uint32_t TILE_H_PASS2 = kTileH;
    static constexpr uint32_t L0K_PASS2_USE = kL0KPass2;
    static constexpr uint32_t L1A_ELEMS = TileM * kL1K;
    // L1B 按 Pass1（N×L1K）与 Pass2（L1K×H）取较大值。
    static constexpr uint32_t L1B_ELEMS = (kTileN * kL1K) > (kL1K * kTileH) ? (kTileN* kL1K) : (kL1K* kTileH);
    static constexpr uint32_t L0A_ELEMS = 32 * 1024 / sizeof(Element);
    static constexpr uint32_t L0B_ELEMS = 32 * 1024 / sizeof(Element);
    static constexpr uint32_t L0C_ELEMS = 256 * 1024 / sizeof(float);

    CHUNKLOSS_DEVICE CubeOp() {}

    CHUNKLOSS_DEVICE void Init(AscendC::TPipe* tPipe, bool fullL1 = false)
    {
        tPipe_ = tPipe;
        constexpr uint32_t l1Bytes = (DH_A_SLOTS * L1A_ELEMS + STAGES * L1B_ELEMS) *
                                     static_cast<uint32_t>(sizeof(Element));
        static_assert(l1Bytes <= static_cast<uint32_t>(kL1Size), "CubeOp L1 OOB");

        tPipe_->InitBuffer(l1Buf_, kPairedPass2 && fullL1 ? kL1Size : l1Bytes);
        tPipe_->InitBuffer(l0aBuf_, kL0AbSize);
        tPipe_->InitBuffer(l0bBuf_, kL0AbSize);
        tPipe_->InitBuffer(l0cBuf_, kL0CSize);

        uint32_t off = 0;
        for (uint32_t i = 0; i < DH_A_SLOTS; ++i) {
            l1A_[i] = l1Buf_.GetWithOffset<Element>(L1A_ELEMS, off);
            off += L1A_ELEMS * sizeof(Element);
        }
        for (uint32_t i = 0; i < STAGES; ++i) {
            l1B_[i] = l1Buf_.GetWithOffset<Element>(L1B_ELEMS, off);
            off += L1B_ELEMS * sizeof(Element);
        }

        l0A_[0] = l0aBuf_.GetWithOffset<Element>(L0A_ELEMS, 0);
        l0A_[1] = l0aBuf_.GetWithOffset<Element>(L0A_ELEMS, L0A_ELEMS * sizeof(Element));
        l0B_[0] = l0bBuf_.GetWithOffset<Element>(L0B_ELEMS, 0);
        l0B_[1] = l0bBuf_.GetWithOffset<Element>(L0B_ELEMS, L0B_ELEMS * sizeof(Element));
        // Pass1/Pass2 共用双 L0C bank（TileM×N / TileM×H，H=256 时各占半片）。
        static_assert(TileM * kTileN <= L0C_ELEMS / STAGES, "Pass1 L0C bank OOB");
        static_assert(TileM * TILE_H_PASS2 <= L0C_ELEMS / STAGES, "Pass2 L0C bank OOB");
        constexpr uint32_t kL0cBank = L0C_ELEMS / STAGES;
        l0C_[0] = l0cBuf_.GetWithOffset<float>(kL0cBank, 0);
        l0C_[1] = l0cBuf_.GetWithOffset<float>(kL0cBank, kL0cBank * sizeof(float));
        // Full L0C view for fat-H H-pair (M×512) AtomicAdd merge.
        l0CFull_ = l0cBuf_.GetWithOffset<float>(L0C_ELEMS, 0);

        l1Id_ = 0;
        l0AId_ = 0;
        l0BId_ = 0;
        zCId_ = 0;
        dhCId_ = 0;
        eventPingPong_ = 0;
        writeToUb_ = false;
        dhAResident_ = false;
        for (uint32_t s = 0; s < DH_A_SLOTS; ++s) {
            dhAResidentSlot_[s] = false;
            dhAPreloadedSlot_[s] = false;
        }
        dhBPreloaded_ = false;
        fenceFix_ = false;
        SetEventFlag();
    }

    CHUNKLOSS_DEVICE void SetEventFlag()
    {
        // Base reuse events use IDs 0/1 for L1A, 2/3 for L1B, 4/5 for L0A and 6/7 for L0B.
        // The two L0C banks use FIX-to-M events 0/1.
        CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID0);
        CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID1);
        CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID2);
        CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID3);
        CHUNKLOSS_SET_FLAG(M, MTE1, EVENT_ID4);
        CHUNKLOSS_SET_FLAG(M, MTE1, EVENT_ID5);
        CHUNKLOSS_SET_FLAG(M, MTE1, EVENT_ID6);
        CHUNKLOSS_SET_FLAG(M, MTE1, EVENT_ID7);
        CHUNKLOSS_SET_FLAG(FIX, M, EVENT_ID0);
        CHUNKLOSS_SET_FLAG(FIX, M, EVENT_ID1);
    }

    CHUNKLOSS_DEVICE void WaitEventFlag()
    {
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID0);
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID1);
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID2);
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID3);
        CHUNKLOSS_WAIT_FLAG(M, MTE1, EVENT_ID4);
        CHUNKLOSS_WAIT_FLAG(M, MTE1, EVENT_ID5);
        CHUNKLOSS_WAIT_FLAG(M, MTE1, EVENT_ID6);
        CHUNKLOSS_WAIT_FLAG(M, MTE1, EVENT_ID7);
        CHUNKLOSS_WAIT_FLAG(FIX, M, EVENT_ID0);
        CHUNKLOSS_WAIT_FLAG(FIX, M, EVENT_ID1);
    }

    CHUNKLOSS_DEVICE void Fini() { WaitEventFlag(); }

    // Drain the current local events and reset the buffer state before restarting the pipeline.
    CHUNKLOSS_DEVICE void ResetForPass2()
    {
        WaitEventFlag();
        l1Id_ = 0;
        l0AId_ = 0;
        l0BId_ = 0;
        zCId_ = 0;
        dhCId_ = 0;
        eventPingPong_ = 0;
        writeToUb_ = false;
        dhAResident_ = false;
        for (uint32_t s = 0; s < DH_A_SLOTS; ++s) {
            dhAResidentSlot_[s] = false;
            dhAPreloadedSlot_[s] = false;
        }
        dhBPreloaded_ = false;
        SetEventFlag();
    }

    // Bind three M256 × V256 dZ slots and two V256 × H128 W slots in L1.
    CHUNKLOSS_DEVICE void BindPairedDhL1()
    {
        constexpr uint32_t pairedA = 2u * TileM * kTileN;
        constexpr uint32_t halfW = kTileN * (kTileH / 2u);
        constexpr uint32_t aBytes = pairedA * sizeof(Element);
        constexpr uint32_t wBytes = halfW * sizeof(Element);
        static_assert(3u * aBytes + 2u * wBytes <= kL1Size, "Three paired dZ tiles exceed L1");
        static_assert(2u * TileM * kL0KPass2 <= L0A_ELEMS, "Paired dZ exceeds L0A");
        static_assert(2u * TileM * (kTileH / 2u) <= L0C_ELEMS / STAGES, "Paired dH exceeds one L0C bank");
        // Keep each W slot beside a dZ slot in a separate L1 bank. The third dZ slot spans both banks.
        l1A_[0] = l1Buf_.GetWithOffset<Element>(pairedA, 0u);
        l1B_[0] = l1Buf_.GetWithOffset<Element>(halfW, aBytes);
        l1A_[2] = l1Buf_.GetWithOffset<Element>(pairedA, aBytes + wBytes);
        l1A_[1] = l1Buf_.GetWithOffset<Element>(pairedA, 2u * aBytes + wBytes);
        l1B_[1] = l1Buf_.GetWithOffset<Element>(halfW, 3u * aBytes + wBytes);
        // The third dZ slot needs its own MTE1-to-MTE2 reuse event while all three slots are resident.
        pairedThirdSlot_ = true;
        CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID4);
    }

    // Drain the dedicated slot-2 event before restoring the base event mapping.
    CHUNKLOSS_DEVICE void EndPairedDhL1()
    {
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID4);
        pairedThirdSlot_ = false;
    }

    // When enabled, wait for FIX before starting a new accumulation in the same L0C bank.
    CHUNKLOSS_DEVICE void SetPass2Fence(bool enable) { fenceFix_ = enable; }
    CHUNKLOSS_DEVICE void SelectPass2Accumulator(uint32_t bank) { dhCId_ = bank; }

    CHUNKLOSS_DEVICE void SetUbDst(const AscendC::LocalTensor<float>& ub, uint32_t dstStride)
    {
        writeToUb_ = true;
        ubC_ = ub;
        ubDstStride_ = dstStride;
    }

    // gmOut: fp32 GM ping-pong for Pass1 LSE (L0C→UB ignores gmOut and writes UB).
    CHUNKLOSS_DEVICE void MatmulZW(AscendC::GlobalTensor<Element> gmX, AscendC::GlobalTensor<Element> gmW,
                                   AscendC::GlobalTensor<float> gmOut, uint32_t actualM, uint32_t actualN, uint32_t h,
                                   uint32_t n0, uint32_t n0Next, uint32_t actualNNext, bool isFirst, bool hasNext)
    {
        MatmulZWOnce(gmX, gmW, gmOut, actualM, actualN, h, n0, n0Next, actualNNext, isFirst, hasNext);
    }

    /**
     * Fat-H dual-N: shared X per K → L0C[0]/L0C[1].
     * Streams Fixpipe+CrossCore Done for N0 after lastK N0 (cuts AIV bubble); N1 left in L0C[1].
     */
    CHUNKLOSS_DEVICE void MatmulZWDualCompute(AscendC::GlobalTensor<Element> gmX, AscendC::GlobalTensor<Element> gmW,
                                              AscendC::GlobalTensor<float> gmOut0, uint32_t actualM, uint32_t actualN0,
                                              uint32_t actualN1, uint32_t h, uint32_t n0_0, uint32_t n0_1)
    {
        MatmulZWDualComputeImpl(gmX, gmW, gmOut0, actualM, actualN0, actualN1, h, n0_0, n0_1);
    }

    /**
     * Fat-H dual-M: shared W per K for two X (same N) → L0C[0]/L0C[1].
     * Streams Fixpipe+CrossCore Done for M0 after lastK; M1 left in L0C[1].
     */
    CHUNKLOSS_DEVICE void MatmulZWDualMCompute(AscendC::GlobalTensor<Element> gmX0, AscendC::GlobalTensor<Element> gmX1,
                                               AscendC::GlobalTensor<Element> gmW, AscendC::GlobalTensor<float> gmOut0,
                                               uint32_t actualM0, uint32_t actualM1, uint32_t actualN, uint32_t h,
                                               uint32_t n0)
    {
        MatmulZWDualMComputeImpl(gmX0, gmX1, gmW, gmOut0, actualM0, actualM1, actualN, h, n0);
    }

    CHUNKLOSS_DEVICE void FixpipeZW(AscendC::GlobalTensor<float> gmOut, uint32_t l0cId, uint32_t actualM,
                                    uint32_t actualN)
    {
        const uint32_t id = (l0cId < STAGES) ? l0cId : 0u;
        AscendC::TEventID evFixZ = (id == 0u) ? EVENT_ID0 : EVENT_ID1;
        FixpipeGmRowMajor<float, float>(gmOut, l0C_[id], actualM, actualN, kTileN, 0b11);
        CHUNKLOSS_SET_FLAG(FIX, M, evFixZ);
    }

    CHUNKLOSS_DEVICE void MatmulZWOnce(AscendC::GlobalTensor<Element> gmX, AscendC::GlobalTensor<Element> gmW,
                                       AscendC::GlobalTensor<float> gmOut, uint32_t actualM, uint32_t actualN,
                                       uint32_t h, uint32_t n0, uint32_t n0Next, uint32_t actualNNext, bool isFirst,
                                       bool hasNext)
    {
        const int32_t mAlign = static_cast<int32_t>(CeilAlignU(actualM, kCubeBlock));
        const int32_t nAlign = static_cast<int32_t>(CeilAlignU(actualN, kCubeBlock));
        const uint32_t mmadM = MmadMFloor(actualM);
        const uint32_t kTileCount = CeilDivU(h, kL1K);
        if (kTileCount == 0u) {
            return;
        }

        // Rotate the starting K tile by core to stagger the initial loads from GM.
        const bool shuffleK = (h >= 1024u) && (kTileCount >= 4u);
        const bool splitLoad = (h >= 2048u) && (kTileCount >= 4u);
        const uint32_t startK = shuffleK ? (AscendC::GetBlockIdx() % kTileCount) : 0u;
        uint32_t k0Cur = startK * kL1K;
        uint32_t kAct = (k0Cur + kL1K <= h) ? kL1K : (h - k0Cur);
        if (isFirst) {
            if (splitLoad) {
                LoadZwL1Split(l1Id_, gmX, gmW, actualM, actualN, h, n0, k0Cur, kAct, mAlign, nAlign);
            } else {
                LoadZwL1(l1Id_, gmX, gmW, actualM, actualN, h, n0, k0Cur, kAct, mAlign, nAlign);
            }
        }

        for (uint32_t kLoop = 0; kLoop < kTileCount; ++kLoop) {
            const uint32_t l1Next = (l1Id_ + 1u < STAGES) ? (l1Id_ + 1u) : 0u;
            uint32_t kActNext = 0u;
            const bool lastK = (kLoop + 1u >= kTileCount);

            if (!lastK) {
                const uint32_t kIdxNext = shuffleK ? ((startK + kLoop + 1u) % kTileCount) : (kLoop + 1u);
                const uint32_t k0Next = kIdxNext * kL1K;
                kActNext = (k0Next + kL1K <= h) ? kL1K : (h - k0Next);
                if (splitLoad) {
                    LoadZwL1Split(l1Next, gmX, gmW, actualM, actualN, h, n0, k0Next, kActNext, mAlign, nAlign);
                } else {
                    LoadZwL1(l1Next, gmX, gmW, actualM, actualN, h, n0, k0Next, kActNext, mAlign, nAlign);
                }
            } else if (hasNext) {
                const uint32_t k0Next = startK * kL1K;
                kActNext = (k0Next + kL1K <= h) ? kL1K : (h - k0Next);
                const int32_t nAlignNext = static_cast<int32_t>(CeilAlignU(actualNNext, kCubeBlock));
                if (splitLoad) {
                    LoadZwL1Split(l1Next, gmX, gmW, actualM, actualNNext, h, n0Next, k0Next, kActNext, mAlign,
                                  nAlignNext);
                } else {
                    LoadZwL1(l1Next, gmX, gmW, actualM, actualNNext, h, n0Next, k0Next, kActNext, mAlign, nAlignNext);
                }
            }

            AscendC::TEventID evA = (l1Id_ == 0u) ? EVENT_ID0 : EVENT_ID1;
            AscendC::TEventID evB = (l1Id_ == 0u) ? EVENT_ID2 : EVENT_ID3;

            const uint32_t kPartLoop = CeilDivU(kAct, kL0K);
            for (uint32_t kp = 0; kp < kPartLoop; ++kp) {
                const uint32_t kPart = (kp + 1u < kPartLoop) ? kL0K : (kAct - kp * kL0K);
                const uint32_t kPartAlign = CeilAlignU(kPart, kC0Fp16);
                const uint32_t l1AOff = kp * kL0K * static_cast<uint32_t>(mAlign);
                const uint32_t l1BOff = kp * kL0K * static_cast<uint32_t>(nAlign);

                if (splitLoad) {
                    AscendC::TEventID evL0A = (l0AId_ == 0u) ? EVENT_ID4 : EVENT_ID5;
                    AscendC::TEventID evL0B = (l0BId_ == 0u) ? EVENT_ID6 : EVENT_ID7;

                    CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0A);
                    if (kp == 0u) {
                        CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evA);
                    }
                    LoadL1ToL0Nz(l0A_[l0AId_], l1A_[l1Id_][l1AOff], mAlign, static_cast<int32_t>(kPartAlign));
                    if (kp + 1u >= kPartLoop) {
                        CHUNKLOSS_SET_FLAG(MTE1, MTE2, evA);
                    }

                    CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0B);
                    if (kp == 0u) {
                        CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evB);
                    }
                    LoadL1ToL0Nz(l0B_[l0BId_], l1B_[l1Id_][l1BOff], nAlign, static_cast<int32_t>(kPartAlign));
                    if (kp + 1u >= kPartLoop) {
                        CHUNKLOSS_SET_FLAG(MTE1, MTE2, evB);
                    }

                    CHUNKLOSS_SET_FLAG(MTE1, M, EVENT_ID0);
                    CHUNKLOSS_WAIT_FLAG(MTE1, M, EVENT_ID0);

                    AscendC::TEventID evFixZ = (zCId_ == 0u) ? EVENT_ID0 : EVENT_ID1;
                    if (kLoop == 0u && kp == 0u) {
                        CHUNKLOSS_WAIT_FLAG(FIX, M, evFixZ);
                    }
                    const bool initC = (kLoop == 0u && kp == 0u);
                    uint8_t unitFlag = (lastK && kp + 1u >= kPartLoop) ? static_cast<uint8_t>(0b11) :
                                                                         static_cast<uint8_t>(0b10);
                    MmadUnit(l0C_[zCId_], l0A_[l0AId_], l0B_[l0BId_], mmadM, actualN, kPart, initC, unitFlag);
                    CHUNKLOSS_SET_FLAG(M, MTE1, evL0B);
                    l0BId_ = (l0BId_ + 1u < STAGES) ? (l0BId_ + 1u) : 0u;
                    CHUNKLOSS_SET_FLAG(M, MTE1, evL0A);
                    l0AId_ = (l0AId_ + 1u < STAGES) ? (l0AId_ + 1u) : 0u;
                } else {
                    const uint32_t l0Id = static_cast<uint32_t>(eventPingPong_);
                    AscendC::TEventID ev = eventPingPong_ ? EVENT_ID5 : EVENT_ID4;

                    CHUNKLOSS_WAIT_FLAG(M, MTE1, ev);
                    if (kp == 0u) {
                        CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evA);
                    }
                    LoadL1ToL0Nz(l0A_[l0Id], l1A_[l1Id_][l1AOff], mAlign, static_cast<int32_t>(kPartAlign));
                    LoadL1ToL0Nz(l0B_[l0Id], l1B_[l1Id_][l1BOff], nAlign, static_cast<int32_t>(kPartAlign));
                    if (kp + 1u >= kPartLoop) {
                        CHUNKLOSS_SET_FLAG(MTE1, MTE2, evA);
                    }
                    CHUNKLOSS_SET_FLAG(MTE1, M, EVENT_ID0);
                    CHUNKLOSS_WAIT_FLAG(MTE1, M, EVENT_ID0);

                    AscendC::TEventID evFixZ = (zCId_ == 0u) ? EVENT_ID0 : EVENT_ID1;
                    if (kLoop == 0u && kp == 0u) {
                        CHUNKLOSS_WAIT_FLAG(FIX, M, evFixZ);
                    }
                    const bool initC = (kLoop == 0u && kp == 0u);
                    uint8_t unitFlag = (lastK && kp + 1u >= kPartLoop) ? static_cast<uint8_t>(0b11) :
                                                                         static_cast<uint8_t>(0b10);
                    MmadUnit(l0C_[zCId_], l0A_[l0Id], l0B_[l0Id], mmadM, actualN, kPart, initC, unitFlag);
                    CHUNKLOSS_SET_FLAG(M, MTE1, ev);
                    eventPingPong_ = 1 - eventPingPong_;
                }
            }

            l1Id_ = l1Next;
            kAct = kActNext;
        }

        const uint8_t unitFlag = 0b11;
        AscendC::TEventID evFixZ = (zCId_ == 0u) ? EVENT_ID0 : EVENT_ID1;
        if constexpr (kL0cToUb) {
            if (writeToUb_) {
                // Must pass actualM (not mAlign): dualDstCtl splits mSize/2 per AIV.
                // Rem e.g. M=28 → half=14; mAlign=32 would split 16+16 and misalign AIV1.
                FixpipeUbSplitM(ubC_, l0C_[zCId_], actualM, actualN, ubDstStride_, unitFlag);
                writeToUb_ = false;
            }
            CHUNKLOSS_SET_FLAG(FIX, M, evFixZ);
        } else {
            // Pass1 写出 fp32，供 AIV online LSE。
            FixpipeGmRowMajor<float, float>(gmOut, l0C_[zCId_], actualM, actualN, kTileN, unitFlag);
            CHUNKLOSS_SET_FLAG(FIX, M, evFixZ);
        }
        zCId_ = (zCId_ + 1u < STAGES) ? (zCId_ + 1u) : 0u;
    }

    /**
     * Fat-H dual-N: shared X per K → L0C[0]/L0C[1]; X L1 ping-pong + ShuffleK.
     * After lastK N0: Fixpipe gmOut0 + CrossCore Done (stream); N1 stays in L0C[1].
     * Events: A0/A1=ID0/1, B0/B1=ID2/3, L0=ID4..7, FIX=ID0/1.
     */
    CHUNKLOSS_DEVICE void MatmulZWDualComputeImpl(AscendC::GlobalTensor<Element> gmX,
                                                  AscendC::GlobalTensor<Element> gmW,
                                                  AscendC::GlobalTensor<float> gmOut0, uint32_t actualM,
                                                  uint32_t actualN0, uint32_t actualN1, uint32_t h, uint32_t n0_0,
                                                  uint32_t n0_1)
    {
        const int32_t mAlign = static_cast<int32_t>(CeilAlignU(actualM, kCubeBlock));
        const int32_t nAlign0 = static_cast<int32_t>(CeilAlignU(actualN0, kCubeBlock));
        const int32_t nAlign1 = static_cast<int32_t>(CeilAlignU(actualN1, kCubeBlock));
        const uint32_t mmadM = MmadMFloor(actualM);
        const uint32_t kTileCount = CeilDivU(h, kL1K);
        if (kTileCount == 0u) {
            return;
        }
        const bool shuffleK = (h >= 1024u) && (kTileCount >= 4u);
        const uint32_t startK = shuffleK ? (AscendC::GetBlockIdx() % kTileCount) : 0u;
        constexpr AscendC::TEventID kEvB0 = EVENT_ID2;
        constexpr AscendC::TEventID kEvB1 = EVENT_ID3;

        {
            const uint32_t kIdx0 = shuffleK ? startK : 0u;
            const uint32_t k0 = kIdx0 * kL1K;
            const uint32_t kAct = (k0 + kL1K <= h) ? kL1K : (h - k0);
            const uint32_t kAl = CeilAlignU(kAct, kC0Fp16);
            CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID0);
            LoadGm2L1(l1A_[0], gmX[k0], static_cast<int32_t>(actualM), static_cast<int32_t>(kAct), mAlign,
                      static_cast<int32_t>(kAl), static_cast<int32_t>(h));
            CHUNKLOSS_SET_FLAG(MTE2, MTE1, EVENT_ID0);
            CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, kEvB0);
            LoadGm2L1(l1B_[0], gmW[static_cast<uint64_t>(n0_0) * h + k0], static_cast<int32_t>(actualN0),
                      static_cast<int32_t>(kAct), nAlign0, static_cast<int32_t>(kAl), static_cast<int32_t>(h));
            CHUNKLOSS_SET_FLAG(MTE2, MTE1, kEvB0);
        }

        for (uint32_t kLoop = 0; kLoop < kTileCount; ++kLoop) {
            const uint32_t aSlot = kLoop & 1u;
            const uint32_t kIdx = shuffleK ? ((startK + kLoop) % kTileCount) : kLoop;
            const uint32_t k0 = kIdx * kL1K;
            const uint32_t kAct = (k0 + kL1K <= h) ? kL1K : (h - k0);
            const bool lastK = (kLoop + 1u >= kTileCount);
            const uint32_t kPartLoop = CeilDivU(kAct, kL0K);
            AscendC::TEventID evA = (aSlot == 0u) ? EVENT_ID0 : EVENT_ID1;

            // Issue next-K X and current W1 before N0 so MTE2 overlaps N0 MAC.
            if (!lastK) {
                const uint32_t kIdxN = shuffleK ? ((startK + kLoop + 1u) % kTileCount) : (kLoop + 1u);
                const uint32_t k0n = kIdxN * kL1K;
                const uint32_t kActN = (k0n + kL1K <= h) ? kL1K : (h - k0n);
                const uint32_t kAlN = CeilAlignU(kActN, kC0Fp16);
                const uint32_t aNext = 1u - aSlot;
                AscendC::TEventID evAn = (aNext == 0u) ? EVENT_ID0 : EVENT_ID1;
                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evAn);
                LoadGm2L1(l1A_[aNext], gmX[k0n], static_cast<int32_t>(actualM), static_cast<int32_t>(kActN), mAlign,
                          static_cast<int32_t>(kAlN), static_cast<int32_t>(h));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, evAn);
            }
            {
                const uint32_t kAl = CeilAlignU(kAct, kC0Fp16);
                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, kEvB1);
                LoadGm2L1(l1B_[1], gmW[static_cast<uint64_t>(n0_1) * h + k0], static_cast<int32_t>(actualN1),
                          static_cast<int32_t>(kAct), nAlign1, static_cast<int32_t>(kAl), static_cast<int32_t>(h));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, kEvB1);
            }

            for (uint32_t kp = 0; kp < kPartLoop; ++kp) {
                const uint32_t kPart = (kp + 1u < kPartLoop) ? kL0K : (kAct - kp * kL0K);
                const uint32_t kPartAlign = CeilAlignU(kPart, kC0Fp16);
                AscendC::TEventID evL0A = (l0AId_ == 0u) ? EVENT_ID4 : EVENT_ID5;
                AscendC::TEventID evL0B = (l0BId_ == 0u) ? EVENT_ID6 : EVENT_ID7;

                CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0A);
                if (kp == 0u) {
                    CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evA);
                }
                LoadL1ToL0Nz(l0A_[l0AId_], l1A_[aSlot][kp * kL0K * static_cast<uint32_t>(mAlign)], mAlign,
                             static_cast<int32_t>(kPartAlign));

                CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0B);
                if (kp == 0u) {
                    CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, kEvB0);
                }
                LoadL1ToL0Nz(l0B_[l0BId_], l1B_[0][kp * kL0K * static_cast<uint32_t>(nAlign0)], nAlign0,
                             static_cast<int32_t>(kPartAlign));
                if (kp + 1u >= kPartLoop) {
                    CHUNKLOSS_SET_FLAG(MTE1, MTE2, kEvB0); // free B0 for next-K W0
                }

                CHUNKLOSS_SET_FLAG(MTE1, M, EVENT_ID0);
                CHUNKLOSS_WAIT_FLAG(MTE1, M, EVENT_ID0);
                if (kLoop == 0u && kp == 0u) {
                    CHUNKLOSS_WAIT_FLAG(FIX, M, EVENT_ID0);
                }
                uint8_t unitFlag = (lastK && kp + 1u >= kPartLoop) ? static_cast<uint8_t>(0b11) :
                                                                     static_cast<uint8_t>(0b10);
                MmadUnit(l0C_[0], l0A_[l0AId_], l0B_[l0BId_], mmadM, actualN0, kPart, (kLoop == 0u && kp == 0u),
                         unitFlag);
                CHUNKLOSS_SET_FLAG(M, MTE1, evL0B);
                l0BId_ = (l0BId_ + 1u < STAGES) ? (l0BId_ + 1u) : 0u;
                CHUNKLOSS_SET_FLAG(M, MTE1, evL0A);
                l0AId_ = (l0AId_ + 1u < STAGES) ? (l0AId_ + 1u) : 0u;
            }

            // Stream N0 → AIV as soon as lastK N0 is ready (before lastK N1).
            if (lastK) {
                FixpipeGmRowMajor<float, float>(gmOut0, l0C_[0], actualM, actualN0, kTileN, 0b11);
                CHUNKLOSS_SET_FLAG(FIX, M, EVENT_ID0);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagAicDone);
            }

            // Prefetch next-K W0 under N1.
            if (!lastK) {
                const uint32_t kIdxN = shuffleK ? ((startK + kLoop + 1u) % kTileCount) : (kLoop + 1u);
                const uint32_t k0n = kIdxN * kL1K;
                const uint32_t kActN = (k0n + kL1K <= h) ? kL1K : (h - k0n);
                const uint32_t kAlN = CeilAlignU(kActN, kC0Fp16);
                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, kEvB0);
                LoadGm2L1(l1B_[0], gmW[static_cast<uint64_t>(n0_0) * h + k0n], static_cast<int32_t>(actualN0),
                          static_cast<int32_t>(kActN), nAlign0, static_cast<int32_t>(kAlN), static_cast<int32_t>(h));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, kEvB0);
            }

            for (uint32_t kp = 0; kp < kPartLoop; ++kp) {
                const uint32_t kPart = (kp + 1u < kPartLoop) ? kL0K : (kAct - kp * kL0K);
                const uint32_t kPartAlign = CeilAlignU(kPart, kC0Fp16);
                AscendC::TEventID evL0A = (l0AId_ == 0u) ? EVENT_ID4 : EVENT_ID5;
                AscendC::TEventID evL0B = (l0BId_ == 0u) ? EVENT_ID6 : EVENT_ID7;

                CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0A);
                // A still resident (MTE2→MTE1 consumed at N0 kp0); do not re-wait evA.
                LoadL1ToL0Nz(l0A_[l0AId_], l1A_[aSlot][kp * kL0K * static_cast<uint32_t>(mAlign)], mAlign,
                             static_cast<int32_t>(kPartAlign));

                CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0B);
                if (kp == 0u) {
                    CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, kEvB1);
                }
                LoadL1ToL0Nz(l0B_[l0BId_], l1B_[1][kp * kL0K * static_cast<uint32_t>(nAlign1)], nAlign1,
                             static_cast<int32_t>(kPartAlign));
                if (kp + 1u >= kPartLoop) {
                    CHUNKLOSS_SET_FLAG(MTE1, MTE2, kEvB1);
                    CHUNKLOSS_SET_FLAG(MTE1, MTE2, evA); // free current X slot
                }

                CHUNKLOSS_SET_FLAG(MTE1, M, EVENT_ID0);
                CHUNKLOSS_WAIT_FLAG(MTE1, M, EVENT_ID0);
                if (kLoop == 0u && kp == 0u) {
                    CHUNKLOSS_WAIT_FLAG(FIX, M, EVENT_ID1);
                }
                uint8_t unitFlag = (lastK && kp + 1u >= kPartLoop) ? static_cast<uint8_t>(0b11) :
                                                                     static_cast<uint8_t>(0b10);
                MmadUnit(l0C_[1], l0A_[l0AId_], l0B_[l0BId_], mmadM, actualN1, kPart, (kLoop == 0u && kp == 0u),
                         unitFlag);
                CHUNKLOSS_SET_FLAG(M, MTE1, evL0B);
                l0BId_ = (l0BId_ + 1u < STAGES) ? (l0BId_ + 1u) : 0u;
                CHUNKLOSS_SET_FLAG(M, MTE1, evL0A);
                l0AId_ = (l0AId_ + 1u < STAGES) ? (l0AId_ + 1u) : 0u;
            }
        }
        zCId_ = 0u;
        l1Id_ = 0u;
    }

    /**
     * Fat-H dual-M: shared W per K → L0C[0]/L0C[1]; B ping-pong + ShuffleK (Dual-N roles A/B swapped).
     * Prefetch X1 + next-K W under M0; prefetch next-K X0 under M1; keep current B for M0+M1.
     * After lastK M0: Fixpipe gmOut0 + CrossCore Done; M1 stays in L0C[1].
     * Events: A0/A1=ID0/1, B0/B1=ID2/3, L0=4..7, FIX=0/1.
     */
    CHUNKLOSS_DEVICE void MatmulZWDualMComputeImpl(AscendC::GlobalTensor<Element> gmX0,
                                                   AscendC::GlobalTensor<Element> gmX1,
                                                   AscendC::GlobalTensor<Element> gmW,
                                                   AscendC::GlobalTensor<float> gmOut0, uint32_t actualM0,
                                                   uint32_t actualM1, uint32_t actualN, uint32_t h, uint32_t n0)
    {
        const int32_t mAlign0 = static_cast<int32_t>(CeilAlignU(actualM0, kCubeBlock));
        const int32_t mAlign1 = static_cast<int32_t>(CeilAlignU(actualM1, kCubeBlock));
        const int32_t nAlign = static_cast<int32_t>(CeilAlignU(actualN, kCubeBlock));
        const uint32_t mmadM0 = MmadMFloor(actualM0);
        const uint32_t mmadM1 = MmadMFloor(actualM1);
        const uint32_t kTileCount = CeilDivU(h, kL1K);
        if (kTileCount == 0u) {
            return;
        }
        const bool shuffleK = (h >= 1024u) && (kTileCount >= 4u);
        const uint32_t startK = shuffleK ? (AscendC::GetBlockIdx() % kTileCount) : 0u;

        {
            const uint32_t kIdx0 = shuffleK ? startK : 0u;
            const uint32_t k0 = kIdx0 * kL1K;
            const uint32_t kAct = (k0 + kL1K <= h) ? kL1K : (h - k0);
            const uint32_t kAl = CeilAlignU(kAct, kC0Fp16);
            CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID2);
            LoadGm2L1(l1B_[0], gmW[static_cast<uint64_t>(n0) * h + k0], static_cast<int32_t>(actualN),
                      static_cast<int32_t>(kAct), nAlign, static_cast<int32_t>(kAl), static_cast<int32_t>(h));
            CHUNKLOSS_SET_FLAG(MTE2, MTE1, EVENT_ID2);
            CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID0);
            LoadGm2L1(l1A_[0], gmX0[k0], static_cast<int32_t>(actualM0), static_cast<int32_t>(kAct), mAlign0,
                      static_cast<int32_t>(kAl), static_cast<int32_t>(h));
            CHUNKLOSS_SET_FLAG(MTE2, MTE1, EVENT_ID0);
        }

        for (uint32_t kLoop = 0; kLoop < kTileCount; ++kLoop) {
            const uint32_t bSlot = kLoop & 1u;
            const uint32_t kIdx = shuffleK ? ((startK + kLoop) % kTileCount) : kLoop;
            const uint32_t k0 = kIdx * kL1K;
            const uint32_t kAct = (k0 + kL1K <= h) ? kL1K : (h - k0);
            const bool lastK = (kLoop + 1u >= kTileCount);
            const uint32_t kPartLoop = CeilDivU(kAct, kL0K);
            AscendC::TEventID evB = (bSlot == 0u) ? EVENT_ID2 : EVENT_ID3;

            // Prefetch X1 + next-K W before M0 so MTE2 overlaps M0 MAC.
            {
                const uint32_t kAl = CeilAlignU(kAct, kC0Fp16);
                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID1);
                LoadGm2L1(l1A_[1], gmX1[k0], static_cast<int32_t>(actualM1), static_cast<int32_t>(kAct), mAlign1,
                          static_cast<int32_t>(kAl), static_cast<int32_t>(h));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, EVENT_ID1);
            }
            if (!lastK) {
                const uint32_t kIdxN = shuffleK ? ((startK + kLoop + 1u) % kTileCount) : (kLoop + 1u);
                const uint32_t k0n = kIdxN * kL1K;
                const uint32_t kActN = (k0n + kL1K <= h) ? kL1K : (h - k0n);
                const uint32_t kAlN = CeilAlignU(kActN, kC0Fp16);
                const uint32_t bNext = 1u - bSlot;
                AscendC::TEventID evBn = (bNext == 0u) ? EVENT_ID2 : EVENT_ID3;
                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evBn);
                LoadGm2L1(l1B_[bNext], gmW[static_cast<uint64_t>(n0) * h + k0n], static_cast<int32_t>(actualN),
                          static_cast<int32_t>(kActN), nAlign, static_cast<int32_t>(kAlN), static_cast<int32_t>(h));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, evBn);
            }

            for (uint32_t kp = 0; kp < kPartLoop; ++kp) {
                const uint32_t kPart = (kp + 1u < kPartLoop) ? kL0K : (kAct - kp * kL0K);
                const uint32_t kPartAlign = CeilAlignU(kPart, kC0Fp16);
                AscendC::TEventID evL0A = (l0AId_ == 0u) ? EVENT_ID4 : EVENT_ID5;
                AscendC::TEventID evL0B = (l0BId_ == 0u) ? EVENT_ID6 : EVENT_ID7;

                CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0A);
                if (kp == 0u) {
                    CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, EVENT_ID0);
                }
                LoadL1ToL0Nz(l0A_[l0AId_], l1A_[0][kp * kL0K * static_cast<uint32_t>(mAlign0)], mAlign0,
                             static_cast<int32_t>(kPartAlign));

                CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0B);
                if (kp == 0u) {
                    CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evB);
                }
                LoadL1ToL0Nz(l0B_[l0BId_], l1B_[bSlot][kp * kL0K * static_cast<uint32_t>(nAlign)], nAlign,
                             static_cast<int32_t>(kPartAlign));
                if (kp + 1u >= kPartLoop) {
                    CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID0); // free X0; keep B for M1
                }

                CHUNKLOSS_SET_FLAG(MTE1, M, EVENT_ID0);
                CHUNKLOSS_WAIT_FLAG(MTE1, M, EVENT_ID0);
                if (kLoop == 0u && kp == 0u) {
                    CHUNKLOSS_WAIT_FLAG(FIX, M, EVENT_ID0);
                }
                uint8_t unitFlag = (lastK && kp + 1u >= kPartLoop) ? static_cast<uint8_t>(0b11) :
                                                                     static_cast<uint8_t>(0b10);
                MmadUnit(l0C_[0], l0A_[l0AId_], l0B_[l0BId_], mmadM0, actualN, kPart, (kLoop == 0u && kp == 0u),
                         unitFlag);
                CHUNKLOSS_SET_FLAG(M, MTE1, evL0B);
                l0BId_ = (l0BId_ + 1u < STAGES) ? (l0BId_ + 1u) : 0u;
                CHUNKLOSS_SET_FLAG(M, MTE1, evL0A);
                l0AId_ = (l0AId_ + 1u < STAGES) ? (l0AId_ + 1u) : 0u;
            }

            // Stream M0 → AIV as soon as lastK M0 is ready (before lastK M1).
            if (lastK) {
                FixpipeGmRowMajor<float, float>(gmOut0, l0C_[0], actualM0, actualN, kTileN, 0b11);
                CHUNKLOSS_SET_FLAG(FIX, M, EVENT_ID0);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagAicDone);
            }

            // Prefetch next-K X0 under M1.
            if (!lastK) {
                const uint32_t kIdxN = shuffleK ? ((startK + kLoop + 1u) % kTileCount) : (kLoop + 1u);
                const uint32_t k0n = kIdxN * kL1K;
                const uint32_t kActN = (k0n + kL1K <= h) ? kL1K : (h - k0n);
                const uint32_t kAlN = CeilAlignU(kActN, kC0Fp16);
                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID0);
                LoadGm2L1(l1A_[0], gmX0[k0n], static_cast<int32_t>(actualM0), static_cast<int32_t>(kActN), mAlign0,
                          static_cast<int32_t>(kAlN), static_cast<int32_t>(h));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, EVENT_ID0);
            }

            for (uint32_t kp = 0; kp < kPartLoop; ++kp) {
                const uint32_t kPart = (kp + 1u < kPartLoop) ? kL0K : (kAct - kp * kL0K);
                const uint32_t kPartAlign = CeilAlignU(kPart, kC0Fp16);
                AscendC::TEventID evL0A = (l0AId_ == 0u) ? EVENT_ID4 : EVENT_ID5;
                AscendC::TEventID evL0B = (l0BId_ == 0u) ? EVENT_ID6 : EVENT_ID7;

                CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0A);
                if (kp == 0u) {
                    CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, EVENT_ID1);
                }
                LoadL1ToL0Nz(l0A_[l0AId_], l1A_[1][kp * kL0K * static_cast<uint32_t>(mAlign1)], mAlign1,
                             static_cast<int32_t>(kPartAlign));

                CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0B);
                // B still resident from M0; do not re-wait evB.
                LoadL1ToL0Nz(l0B_[l0BId_], l1B_[bSlot][kp * kL0K * static_cast<uint32_t>(nAlign)], nAlign,
                             static_cast<int32_t>(kPartAlign));
                if (kp + 1u >= kPartLoop) {
                    CHUNKLOSS_SET_FLAG(MTE1, MTE2, evB);
                    CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID1);
                }

                CHUNKLOSS_SET_FLAG(MTE1, M, EVENT_ID0);
                CHUNKLOSS_WAIT_FLAG(MTE1, M, EVENT_ID0);
                if (kLoop == 0u && kp == 0u) {
                    CHUNKLOSS_WAIT_FLAG(FIX, M, EVENT_ID1);
                }
                uint8_t unitFlag = (lastK && kp + 1u >= kPartLoop) ? static_cast<uint8_t>(0b11) :
                                                                     static_cast<uint8_t>(0b10);
                MmadUnit(l0C_[1], l0A_[l0AId_], l0B_[l0BId_], mmadM1, actualN, kPart, (kLoop == 0u && kp == 0u),
                         unitFlag);
                CHUNKLOSS_SET_FLAG(M, MTE1, evL0B);
                l0BId_ = (l0BId_ + 1u < STAGES) ? (l0BId_ + 1u) : 0u;
                CHUNKLOSS_SET_FLAG(M, MTE1, evL0A);
                l0AId_ = (l0AId_ + 1u < STAGES) ? (l0AId_ + 1u) : 0u;
            }
        }
        zCId_ = 0u;
        l1Id_ = 0u;
    }

    CHUNKLOSS_DEVICE void SetPairedDzNz() { pairedDzNz_ = true; }

    CHUNKLOSS_DEVICE void LoadDhA(const AscendC::LocalTensor<Element>& dst, AscendC::GlobalTensor<Element> src,
                                  uint32_t m, uint32_t n)
    {
        if constexpr (kPairedPass2) {
            if (pairedDzNz_) {
                AscendC::DataCopy(dst, src, m * n);
                return;
            }
        }
        LoadGm2L1(dst, src, m, n, CeilAlignU(m, kCubeBlock), CeilAlignU(n, kC0Fp16), kTileN);
    }

    CHUNKLOSS_DEVICE void PrefetchDhA(AscendC::GlobalTensor<Element> gmDz, uint32_t m, uint32_t n, uint32_t slot)
    {
        const AscendC::TEventID ev = PairedDhEvent(slot);
        if (dhAResidentSlot_[slot]) {
            CHUNKLOSS_SET_FLAG(MTE1, MTE2, ev);
            dhAResidentSlot_[slot] = false;
        }
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, ev);
        LoadDhA(l1A_[slot], gmDz, m, n);
        CHUNKLOSS_SET_FLAG(MTE2, MTE1, ev);
        dhAPreloadedSlot_[slot] = true;
    }

    // Queue the W tile in L1B for the next MatmulDHOnce call.
    CHUNKLOSS_DEVICE void PrefetchDhB(AscendC::GlobalTensor<Element> gmW, uint32_t actualN, uint32_t actualH,
                                      uint32_t n0, uint32_t h0, uint32_t fullH)
    {
        const uint32_t kAct = actualN;
        const int32_t kRowAlign = static_cast<int32_t>(CeilAlignU(kAct, kCubeBlock));
        const int32_t hAlign = static_cast<int32_t>(CeilAlignU(actualH, kCubeBlock));
        AscendC::TEventID evB = (l1Id_ == 0u) ? EVENT_ID2 : EVENT_ID3;
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evB);
        const uint64_t wOff = static_cast<uint64_t>(n0) * fullH + h0;
        LoadGm2L1(l1B_[l1Id_], gmW[wOff], static_cast<int32_t>(kAct), static_cast<int32_t>(actualH), kRowAlign, hAlign,
                  static_cast<int32_t>(fullH));
        CHUNKLOSS_SET_FLAG(MTE2, MTE1, evB);
        dhBPreloaded_ = true;
        dhBPrefetchN_ = actualN;
        dhBPrefetchH_ = actualH;
    }

    CHUNKLOSS_DEVICE void MatmulDH(AscendC::GlobalTensor<Element> gmDz, AscendC::GlobalTensor<Element> gmW,
                                   AscendC::GlobalTensor<float> gmOut, uint32_t actualM, uint32_t actualN,
                                   uint32_t actualH, uint32_t h0, uint32_t n0, uint32_t fullH, bool loadA = true,
                                   bool hasNextH = false, uint32_t actualHNext = 0, uint32_t h0Next = 0,
                                   uint32_t n0Next = 0)
    {
        MatmulDHOnce(gmDz, gmW, gmOut, actualM, actualN, actualH, h0, n0, fullH, true, true, loadA, hasNextH,
                     actualHNext, h0Next, n0Next);
    }

    // l1ASlot selects a resident dZ tile. A nonzero fixN selects the full L0C view at column l0cNOff.
    CHUNKLOSS_DEVICE void MatmulDHOnce(AscendC::GlobalTensor<Element> gmDz, AscendC::GlobalTensor<Element> gmW,
                                       AscendC::GlobalTensor<float> gmOut, uint32_t actualM, uint32_t actualN,
                                       uint32_t actualH, uint32_t h0, uint32_t n0, uint32_t fullH, bool initCTile,
                                       bool doFixpipe, bool loadA = true, bool hasNextH = false,
                                       uint32_t actualHNext = 0, uint32_t h0Next = 0, uint32_t n0Next = 0,
                                       uint32_t l1ASlot = 0u, uint32_t l0cNOff = 0u, uint32_t fixN = 0u,
                                       uint32_t outStride = 0u)
    {
        const int32_t mAlign = static_cast<int32_t>(CeilAlignU(actualM, kCubeBlock));
        const int32_t hAlign = static_cast<int32_t>(CeilAlignU(actualH, kCubeBlock));
        const uint32_t mmadM = MmadMFloor(actualM);
        const uint32_t kTileCount = CeilDivU(actualN, kL1K);
        // FullLoadA only when A fits one L1K tile (typical N-tile=256).
        const bool fullLoadA = (kTileCount == 1u);
        const uint32_t aSlot = (l1ASlot < DH_A_SLOTS) ? l1ASlot : 0u;
        const AscendC::TEventID evA = PairedDhEvent(aSlot);
        // fixN>0: H-pair mode — mmad into full L0C (possibly at l0cNOff); Fixpipe width=fixN.
        const bool useFullC = (fixN > 0u);
        const uint32_t fixWidth = useFullC ? fixN : actualH;

        if (!fullLoadA) {
            // Multi-K: reload A+B each K tile.
            l1Id_ = 0u;
            for (uint32_t kLoop = 0; kLoop < kTileCount; ++kLoop) {
                const uint32_t k0 = kLoop * kL1K;
                const uint32_t kAct = (k0 + kL1K <= actualN) ? kL1K : (actualN - k0);
                const uint32_t kAlign = CeilAlignU(kAct, kC0Fp16);
                const int32_t kRowAlign = static_cast<int32_t>(CeilAlignU(kAct, kCubeBlock));
                const bool lastK = (kLoop + 1u >= kTileCount);

                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evA);
                LoadGm2L1(l1A_[aSlot], gmDz[k0], static_cast<int32_t>(actualM), static_cast<int32_t>(kAct), mAlign,
                          static_cast<int32_t>(kAlign), static_cast<int32_t>(kTileN));
                const uint64_t wOff = static_cast<uint64_t>(n0 + k0) * fullH + h0;
                LoadGm2L1(l1B_[0], gmW[wOff], static_cast<int32_t>(kAct), static_cast<int32_t>(actualH), kRowAlign,
                          hAlign, static_cast<int32_t>(fullH));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, EVENT_ID2);
                CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, EVENT_ID2);

                RunDhKParts(actualM, actualH, kAct, kRowAlign, hAlign, mAlign, mmadM, initCTile && kLoop == 0u,
                            doFixpipe && lastK, aSlot, l0cNOff, useFullC);
                CHUNKLOSS_SET_FLAG(MTE1, MTE2, evA);
            }
        } else {
            const uint32_t kAct = actualN;
            const int32_t kRowAlign = static_cast<int32_t>(CeilAlignU(kAct, kCubeBlock));

            if (dhAPreloadedSlot_[aSlot]) {
                CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evA);
                dhAPreloadedSlot_[aSlot] = false;
                dhAResidentSlot_[aSlot] = true;
                dhAResident_ = true;
            } else if (loadA || !dhAResidentSlot_[aSlot]) {
                // Reload A into slot; free prior resident in this slot before MTE2 overwrite.
                if (dhAResidentSlot_[aSlot]) {
                    CHUNKLOSS_SET_FLAG(MTE1, MTE2, evA);
                    dhAResidentSlot_[aSlot] = false;
                }
                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evA);
                LoadDhA(l1A_[aSlot], gmDz, actualM, kAct);
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, evA);
                CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evA);
                dhAResidentSlot_[aSlot] = true;
                dhAResident_ = true;
            }

            AscendC::TEventID evB = (l1Id_ == 0u) ? EVENT_ID2 : EVENT_ID3;
            // The caller guarantees the prefetched coordinates. Check the tile extents here.
            const bool bHit = dhBPreloaded_ && (dhBPrefetchN_ == actualN) && (dhBPrefetchH_ == actualH);
            if (!bHit) {
                if (dhBPreloaded_) {
                    dhBPreloaded_ = false;
                }
                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evB);
                const uint64_t wOff = static_cast<uint64_t>(n0) * fullH + h0;
                LoadGm2L1(l1B_[l1Id_], gmW[wOff], static_cast<int32_t>(kAct), static_cast<int32_t>(actualH), kRowAlign,
                          hAlign, static_cast<int32_t>(fullH));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, evB);
            }
            dhBPreloaded_ = false;

            const uint32_t l1Next = (l1Id_ + 1u < STAGES) ? (l1Id_ + 1u) : 0u;
            if (hasNextH && actualHNext > 0u) {
                const int32_t hAlignNext = static_cast<int32_t>(CeilAlignU(actualHNext, kCubeBlock));
                AscendC::TEventID evBNext = (l1Next == 0u) ? EVENT_ID2 : EVENT_ID3;
                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evBNext);
                const uint32_t nextN = n0Next == 0u ? n0 : n0Next;
                const uint64_t wOffNext = static_cast<uint64_t>(nextN) * fullH + h0Next;
                LoadGm2L1(l1B_[l1Next], gmW[wOffNext], static_cast<int32_t>(kAct), static_cast<int32_t>(actualHNext),
                          kRowAlign, hAlignNext, static_cast<int32_t>(fullH));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, evBNext);
                dhBPreloaded_ = true;
                dhBPrefetchN_ = actualN;
                dhBPrefetchH_ = actualHNext;
            }
            CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evB);
            RunDhKParts(actualM, actualH, kAct, kRowAlign, hAlign, mAlign, mmadM, initCTile, doFixpipe, aSlot, l0cNOff,
                        useFullC);
            CHUNKLOSS_SET_FLAG(MTE1, MTE2, evB);
            l1Id_ = l1Next;
        }

        if (doFixpipe) {
            auto l0cBase = useFullC ? l0CFull_ : l0C_[dhCId_];
            FixpipeGmRowMajor<float, float>(gmOut, l0cBase, actualM, fixWidth, outStride == 0u ? fullH : outStride,
                                            0b11);
            if (fenceFix_) {
                AscendC::TEventID evFix = (dhCId_ == 0u) ? EVENT_ID0 : EVENT_ID1;
                CHUNKLOSS_SET_FLAG(FIX, M, evFix);
            }
            if (!useFullC) {
                dhCId_ = (dhCId_ + 1u < STAGES) ? (dhCId_ + 1u) : 0u;
            }
        }
    }

    CHUNKLOSS_DEVICE void ReleaseDhA()
    {
        for (uint32_t s = 0; s < DH_A_SLOTS; ++s) {
            if (dhAResidentSlot_[s]) {
                const AscendC::TEventID evA = PairedDhEvent(s);
                CHUNKLOSS_SET_FLAG(MTE1, MTE2, evA);
                dhAResidentSlot_[s] = false;
            }
        }
        dhAResident_ = false;
        dhBPreloaded_ = false;
        dhBPrefetchN_ = 0u;
        dhBPrefetchH_ = 0u;
    }

private:
    bool pairedThirdSlot_ = false;
    bool pairedDzNz_ = false;

    CHUNKLOSS_DEVICE AscendC::TEventID PairedDhEvent(uint32_t slot) const
    {
        return kPairedPass2 && pairedThirdSlot_ && slot == 2u ? EVENT_ID4 : ((slot & 1u) == 0u ? EVENT_ID0 : EVENT_ID1);
    }

    CHUNKLOSS_DEVICE void RunDhKParts(uint32_t actualM, uint32_t actualH, uint32_t kAct, int32_t kRowAlign,
                                      int32_t hAlign, int32_t mAlign, uint32_t mmadM, bool initCTile, bool lastTile,
                                      uint32_t aSlot = 0u, uint32_t l0cNOff = 0u, bool useFullC = false)
    {
        const uint32_t kPartLoop = CeilDivU(kAct, L0K_PASS2_USE);
        const uint32_t slot = (aSlot < DH_A_SLOTS) ? aSlot : 0u;
        const uint32_t cOff = l0cNOff * static_cast<uint32_t>(mAlign);
        auto l0c = useFullC ? l0CFull_[cOff] : l0C_[dhCId_][cOff];
        for (uint32_t kp = 0; kp < kPartLoop; ++kp) {
            const uint32_t kPart = (kp + 1u < kPartLoop) ? L0K_PASS2_USE : (kAct - kp * L0K_PASS2_USE);
            const uint32_t kPartAlign = CeilAlignU(kPart, kC0Fp16);
            const uint32_t l1AOff = kp * L0K_PASS2_USE * static_cast<uint32_t>(mAlign);
            const int32_t mFracStart = static_cast<int32_t>((kp * L0K_PASS2_USE) / kCubeBlock);
            const int32_t mFracCount = static_cast<int32_t>(kPartAlign / kCubeBlock);
            AscendC::TEventID evL0A = (l0AId_ == 0u) ? EVENT_ID4 : EVENT_ID5;
            AscendC::TEventID evL0B = (l0BId_ == 0u) ? EVENT_ID6 : EVENT_ID7;

            CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0A);
            LoadL1ToL0Nz(l0A_[l0AId_], l1A_[slot][l1AOff], mAlign, static_cast<int32_t>(kPartAlign));

            CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0B);
            // A full K64 × H128 W block can be transposed into L0B with one 2D load.
            if (kPairedPass2 && pairedThirdSlot_ && actualH == kTileH / 2u && kPart == kL0KPass2) {
                AscendC::LoadData2DParamsV2 load{};
                load.mStartPosition = mFracStart;
                load.mStep = mFracCount;
                load.kStep = hAlign / kC0Fp16;
                load.srcStride = kRowAlign / kCubeBlock;
                load.dstStride = hAlign / kCubeBlock;
                load.ifTranspose = true;
                AscendC::LoadData(l0B_[l0BId_], l1B_[l1Id_], load);
            } else {
                LoadL1ToL0Zn(l0B_[l0BId_], l1B_[l1Id_], kRowAlign, hAlign, mFracStart, mFracCount);
            }
            CHUNKLOSS_SET_FLAG(MTE1, M, EVENT_ID0);
            CHUNKLOSS_WAIT_FLAG(MTE1, M, EVENT_ID0);

            AscendC::TEventID evFix = (dhCId_ == 0u) ? EVENT_ID0 : EVENT_ID1;
            if (fenceFix_ && initCTile && kp == 0u) {
                CHUNKLOSS_WAIT_FLAG(FIX, M, evFix);
            }
            const bool initC = initCTile && (kp == 0u);
            const bool lastPart = lastTile && (kp + 1u >= kPartLoop);
            uint8_t unitFlag = lastPart ? static_cast<uint8_t>(0b11) : static_cast<uint8_t>(0b10);
            MmadUnit(l0c, l0A_[l0AId_], l0B_[l0BId_], mmadM, actualH, kPart, initC, unitFlag);
            CHUNKLOSS_SET_FLAG(M, MTE1, evL0B);
            l0BId_ = (l0BId_ + 1u < STAGES) ? (l0BId_ + 1u) : 0u;
            CHUNKLOSS_SET_FLAG(M, MTE1, evL0A);
            l0AId_ = (l0AId_ + 1u < STAGES) ? (l0AId_ + 1u) : 0u;
        }
        (void)actualM;
    }

    CHUNKLOSS_DEVICE void LoadZwL1(uint32_t l1Id, AscendC::GlobalTensor<Element> gmX,
                                   AscendC::GlobalTensor<Element> gmW, uint32_t actualM, uint32_t actualN, uint32_t h,
                                   uint32_t nBase, uint32_t k0, uint32_t kAct, int32_t mAlign, int32_t nAlign)
    {
        const uint32_t kAl = CeilAlignU(kAct, kC0Fp16);
        AscendC::TEventID evL1 = (l1Id == 0u) ? EVENT_ID0 : EVENT_ID1;
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evL1);
        LoadGm2L1(l1A_[l1Id], gmX[k0], static_cast<int32_t>(actualM), static_cast<int32_t>(kAct), mAlign,
                  static_cast<int32_t>(kAl), static_cast<int32_t>(h));
        LoadGm2L1(l1B_[l1Id], gmW[static_cast<uint64_t>(nBase) * h + k0], static_cast<int32_t>(actualN),
                  static_cast<int32_t>(kAct), nAlign, static_cast<int32_t>(kAl), static_cast<int32_t>(h));
        CHUNKLOSS_SET_FLAG(MTE2, MTE1, evL1);
    }

    /** Issue A then B MTE2 so both can be in flight. */
    CHUNKLOSS_DEVICE void LoadZwL1Split(uint32_t l1Id, AscendC::GlobalTensor<Element> gmX,
                                        AscendC::GlobalTensor<Element> gmW, uint32_t actualM, uint32_t actualN,
                                        uint32_t h, uint32_t nBase, uint32_t k0, uint32_t kAct, int32_t mAlign,
                                        int32_t nAlign)
    {
        const uint32_t kAl = CeilAlignU(kAct, kC0Fp16);
        AscendC::TEventID evA = (l1Id == 0u) ? EVENT_ID0 : EVENT_ID1;
        AscendC::TEventID evB = (l1Id == 0u) ? EVENT_ID2 : EVENT_ID3;
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evA);
        LoadGm2L1(l1A_[l1Id], gmX[k0], static_cast<int32_t>(actualM), static_cast<int32_t>(kAct), mAlign,
                  static_cast<int32_t>(kAl), static_cast<int32_t>(h));
        CHUNKLOSS_SET_FLAG(MTE2, MTE1, evA);
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evB);
        LoadGm2L1(l1B_[l1Id], gmW[static_cast<uint64_t>(nBase) * h + k0], static_cast<int32_t>(actualN),
                  static_cast<int32_t>(kAct), nAlign, static_cast<int32_t>(kAl), static_cast<int32_t>(h));
        CHUNKLOSS_SET_FLAG(MTE2, MTE1, evB);
    }

    AscendC::TPipe* tPipe_{nullptr};
    AscendC::TBuf<AscendC::TPosition::A1> l1Buf_;
    AscendC::TBuf<AscendC::TPosition::A2> l0aBuf_;
    AscendC::TBuf<AscendC::TPosition::B2> l0bBuf_;
    AscendC::TBuf<AscendC::TPosition::CO1> l0cBuf_;
    AscendC::LocalTensor<Element> l1A_[DH_A_SLOTS];
    AscendC::LocalTensor<Element> l1B_[STAGES];
    AscendC::LocalTensor<Element> l0A_[STAGES];
    AscendC::LocalTensor<Element> l0B_[STAGES];
    AscendC::LocalTensor<float> l0C_[STAGES];
    AscendC::LocalTensor<float> l0CFull_;
    uint32_t zCId_{0};
    uint32_t dhCId_{0};
    bool fenceFix_{false};
    uint32_t l1Id_{0};
    uint32_t l0AId_{0};
    uint32_t l0BId_{0};
    int32_t eventPingPong_{0};
    bool writeToUb_{false};
    bool dhAResident_{false};
    bool dhAResidentSlot_[DH_A_SLOTS]{};
    bool dhAPreloadedSlot_[DH_A_SLOTS]{};
    bool dhBPreloaded_{false};
    uint32_t dhBPrefetchN_{0};
    uint32_t dhBPrefetchH_{0};
    AscendC::LocalTensor<float> ubC_;
    uint32_t ubDstStride_{0};
};

} // namespace NsChunkLoss

#endif
