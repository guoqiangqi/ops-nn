/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#ifndef PP_MATMUL_W8A8_CUBE_H
#define PP_MATMUL_W8A8_CUBE_H

#include "kernel_operator.h"
#include "../transpose_batch_mat_mul/utils/iterator.h"
#include "../transpose_batch_mat_mul/utils/mem.h"
#include "../transpose_batch_mat_mul/utils/utils.h"

#ifndef PP_W8A8_CONSTANTS_H
#define PP_W8A8_CONSTANTS_H
namespace PpW8A8 {
constexpr unsigned L1_K = 512;
constexpr unsigned L1_K_ND = 256;
constexpr unsigned L1_SLOTS_MIN = 2;
constexpr unsigned L1_SLOTS_MAX = 8;
constexpr unsigned L0_K = 128;
constexpr unsigned L0C_SLOT_BYTES = 65536;
}
#endif

namespace PpMatMulNS {

// L1 ring length of the non-resident path. Event 7 stays free when this is <= 7,
// which is the flag LoadResidentA / ComputeResident use for the cached A tensor.
__aicore__ inline uint32_t W8A8RingSlots(uint32_t tileM, uint32_t tileN, uint32_t l0cBuffers, bool weightNz,
                                        uint32_t fullN)
{
    uint32_t l1k = weightNz ? PpW8A8::L1_K : PpW8A8::L1_K_ND;
    uint32_t nPad = (tileN + 31U) / 32U * 32U;
    if (!weightNz) {
        nPad *= (l0cBuffers == 0U ? 1U : l0cBuffers);
        const uint32_t nAlign = (fullN + 31U) / 32U * 32U;
        if (nPad > nAlign) {
            nPad = nAlign;
        }
        if (l0cBuffers >= 4U) {
            l1k = 128U;
        } else if (l0cBuffers == 1U) {
            l1k = PpW8A8::L1_K;
        }
    }
    uint32_t slotBytes = (tileM + nPad) * l1k;
    uint32_t slots = slotBytes == 0U ? 0U : HardwareInfo<ArchType::ASCEND_V220>::l1Size / slotBytes;
    while (slots < PpW8A8::L1_SLOTS_MIN && l1k > PpW8A8::L0_K) {
        l1k /= 2U;
        slotBytes = (tileM + nPad) * l1k;
        slots = slotBytes == 0U ? 0U : HardwareInfo<ArchType::ASCEND_V220>::l1Size / slotBytes;
    }
    if (slots < PpW8A8::L1_SLOTS_MIN) {
        return 0U;
    }
    return slots > PpW8A8::L1_SLOTS_MAX ? PpW8A8::L1_SLOTS_MAX : slots;
}

__aicore__ inline bool W8A8AResident(uint32_t tileM, uint32_t tileN, uint32_t k, uint32_t l0cBuffers, bool weightNz,
                                    uint32_t fullN)
{
    (void)fullN;
    // Grouped ND keeps the wide-B ComputeAllN path. K=256 B panels double ND Nd2Nz
    // launches and were slower than reloading A, so resident B stays at K=512.
    if (k == 0U || (!weightNz && l0cBuffers != 1U)) {
        return false;
    }
    const uint64_t mAlign = (static_cast<uint64_t>(tileM) + 15U) / 16U * 16U;
    const uint64_t nPad = (static_cast<uint64_t>(tileN) + 31U) / 32U * 32U;
    const uint64_t l1 = HardwareInfo<ArchType::ASCEND_V220>::l1Size;
    const uint64_t ring = (static_cast<uint64_t>(tileM) + nPad) * PpW8A8::L1_K;
    const uint64_t slots = ring == 0U ? 0U : l1 / ring;
    // Event 7 is the A-load flag. The ring must already fit at K=512 so Init does not
    // shrink l1K and steal that flag.
    if (slots < 2U || slots > 7U) {
        return false;
    }
    return mAlign * k + 2ULL * nPad * PpW8A8::L1_K <= l1;
}

// Prefix-A caching at N=256 was measured: MTE2 dropped about 2 us and the serialized
// K tail added more than that to the task. Keep the wide K=512 double-buffered path.
__aicore__ inline uint32_t W8A8PartialTiles(uint32_t tileM, uint32_t tileN, uint32_t k, uint32_t l0cBuffers,
                                           bool weightNz)
{
    (void)tileM;
    (void)tileN;
    (void)k;
    (void)l0cBuffers;
    (void)weightNz;
    return 0U;
}

// Grouped ND already double-buffers B at K=256 and width 2*baseN. Whole-K A fits beside that
// for the 64x256x2 tile, so the second N-group of a row reloads B only.
__aicore__ inline bool W8A8GroupReuse(uint32_t tileM, uint32_t tileN, uint32_t k, uint32_t l0cBuffers,
                                     bool weightNz, uint32_t fullN)
{
    if (weightNz || l0cBuffers < 2U || k == 0U || tileM == 0U || tileN == 0U) {
        return false;
    }
    uint32_t l1k = PpW8A8::L1_K_ND;
    uint32_t nPad = (tileN + 31U) / 32U * 32U;
    nPad *= l0cBuffers;
    const uint32_t nAlign = (fullN + 31U) / 32U * 32U;
    if (nPad > nAlign) {
        nPad = nAlign;
    }
    if (l0cBuffers >= 4U) {
        l1k = 128U;
    }
    const uint64_t l1 = HardwareInfo<ArchType::ASCEND_V220>::l1Size;
    uint32_t slotBytes = (tileM + nPad) * l1k;
    uint32_t slots = slotBytes == 0U ? 0U : static_cast<uint32_t>(l1 / slotBytes);
    while (slots < PpW8A8::L1_SLOTS_MIN && l1k > PpW8A8::L0_K) {
        l1k /= 2U;
        slotBytes = (tileM + nPad) * l1k;
        slots = slotBytes == 0U ? 0U : static_cast<uint32_t>(l1 / slotBytes);
    }
    if (slots < 2U || slots > 7U) {
        return false;
    }
    const uint64_t mAlign = (static_cast<uint64_t>(tileM) + 15U) / 16U * 16U;
    return mAlign * k + 2ULL * nPad * l1k <= l1;
}

// INT8 producer. CV ownership stays in the W8A8 epilogue wrapper.
template <bool B_NZ>
class PpMatmulW8A8Cube {
public:
    __aicore__ inline void Init(uint32_t batch, uint32_t k, uint32_t n, uint32_t tileM, uint32_t tileN, uint32_t l0cBuffers,
                                bool weightNz)
    {
        l0cBuffers_ = l0cBuffers;
        batch_ = batch;
        k_ = k;
        n_ = n;
        weightNz_ = weightNz;
        l1K_ = weightNz ? PpW8A8::L1_K : PpW8A8::L1_K_ND;
        uint32_t nPad = (tileN + 31U) / 32U * 32U;
        const uint32_t mAlign = (tileM + 15U) / 16U * 16U;
        const uint32_t nAlign16 = (tileN + 15U) / 16U * 16U;
        if (weightNz) {
            l0cSlotElems_ = PpW8A8::L0C_SLOT_BYTES / sizeof(int32_t);
        } else {
            l0cSlotElems_ = mAlign * nAlign16;
            const uint32_t nAlign = (n_ + 31U) / 32U * 32U;
            nPad = nPad * (l0cBuffers_ == 0 ? 1U : l0cBuffers_);
            if (nPad > nAlign) {
                nPad = nAlign;
            }
            if (l0cBuffers_ >= 4U) {
                l1K_ = 128U;
            } else if (l0cBuffers_ == 1U) {
                // 96x256: match NZ panel K so B is one 512-wide K pass per N tile.
                l1K_ = PpW8A8::L1_K;
            }
        }
        bL1Offset_ = tileM * l1K_;
        l1SlotBytes_ = (tileM + nPad) * l1K_;
        // Same rule as PpW8A8::L1Slots. Written out because cce leaves that call unresolved.
        uint32_t slots = l1SlotBytes_ == 0 ? 0 : HardwareInfo<ArchType::ASCEND_V220>::l1Size / l1SlotBytes_;
        while (slots < PpW8A8::L1_SLOTS_MIN && l1K_ > PpW8A8::L0_K) {
            l1K_ /= 2U;
            bL1Offset_ = tileM * l1K_;
            l1SlotBytes_ = (tileM + nPad) * l1K_;
            slots = l1SlotBytes_ == 0 ? 0 : HardwareInfo<ArchType::ASCEND_V220>::l1Size / l1SlotBytes_;
        }
        if (slots < PpW8A8::L1_SLOTS_MIN) {
            slots = 0;
        } else if (slots > PpW8A8::L1_SLOTS_MAX) {
            slots = PpW8A8::L1_SLOTS_MAX;
        }
        l1Slots_ = slots;
        OnChipBuffer<ArchType::ASCEND_V220> buf;
        l1_ = buf.template GetBuffer<BufferType::ASCEND_CB, int8_t>(0);
        l0a_ = buf.template GetBuffer<BufferType::ASCEND_L0A, int8_t>(0);
        l0b_ = buf.template GetBuffer<BufferType::ASCEND_L0B, int8_t>(0);
        l0c_ = buf.template GetBuffer<BufferType::ASCEND_L0C, int32_t>(0);
        SetPadding<uint64_t>(0);
        SetNdpara(1, 0, 0);
        SetAtomicnone();
        for (uint32_t slot = 0; slot < l1Slots_; ++slot) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        }
        // Whole-K A stays in L1 when two K=512 B panels still fit beside it.
        // Later N tiles of the same row reload B only.
        const uint32_t nPadTile = (tileN + 31U) / 32U * 32U;
        aReserve_ = mAlign * k_;
        bPanelK_ = l1K_;
        bPanelBytes_ = nPadTile * bPanelK_;
        aResident_ = W8A8AResident(tileM, tileN, k_, l0cBuffers_, weightNz_, n_);
        partialTiles_ = W8A8PartialTiles(tileM, tileN, k_, l0cBuffers_, weightNz_);
        groupReuse_ = W8A8GroupReuse(tileM, tileN, k_, l0cBuffers_, weightNz_, n_);
        if (partialTiles_ != 0U) {
            // Prefix of A stays put. B ping-pong keeps K=512 so ND Nd2Nz width does not change.
            aReserve_ = partialTiles_ * mAlign * l1K_;
        } else if (groupReuse_) {
            uint32_t nGroup = nPadTile * (l0cBuffers_ == 0U ? 1U : l0cBuffers_);
            const uint32_t nAlign = (n_ + 31U) / 32U * 32U;
            if (nGroup > nAlign) {
                nGroup = nAlign;
            }
            bPanelBytes_ = nGroup * bPanelK_;
        }
        if (aResident_ || partialTiles_ != 0U || groupReuse_) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
        }
        // TPipe reserves and seeds M_MTE1 IDs 0/1/2 on A2.
        // Own 4/5 so both direct and mix launch have exactly one seed.
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
    }

    __aicore__ inline void Compute(const AscendC::GlobalTensor<int8_t>& a,
                                   const AscendC::GlobalTensor<int8_t>& b,
                                   uint32_t curM, uint32_t curN, uint32_t resultSlot)
    {
        mRound_ = (curM + 15U) / 16U * 16U;
        nRound_ = (curN + 15U) / 16U * 16U;
        c_ = l0c_[resultSlot * l0cSlotElems_];
        // MMAD CHECK/SET protects each L0C unit against the previous Fixpipe
        // reader; do not wait for the entire previous result to be released.
        if (!prefetched_) CopyL1(a, b, 0, 0, curM, curN);
        prefetched_ = false;
        const uint32_t kTiles = (k_ - 1) / l1K_ + 1;
        // Fill the ring once. Slot 0 may already contain the cross-task
        // prefetch; every other ready event is produced exactly once here.
        for (uint32_t kt = 1; kt < kTiles && kt < l1Slots_; ++kt) {
            CopyL1(a, b, kt, kt * l1K_, curM, curN);
        }
        uint32_t l0Sequence = 0;
        uint8_t padding[4] = {0, 0, 0, 0};
        AscendC::Load3DSetFMatrixCal(1, mRound_, padding);
        for (uint32_t kt = 0; kt < kTiles; ++kt) {
            const uint32_t slot = kt % l1Slots_;
            const uint32_t remainingK = k_ - kt * l1K_;
            const uint32_t panelK = remainingK < l1K_ ? remainingK : l1K_;
            const auto a1 = l1_[slot * l1SlotBytes_];
            const auto b1 = l1_[slot * l1SlotBytes_ + bL1Offset_];
            // Refill the slot consumed on the previous iteration. Waiting
            // for its last MTE1 read never overwrites a live L1 tile.
            const uint32_t ahead = kt + l1Slots_ - 1;
            if (kt > 0 && ahead < kTiles) {
                CopyL1(a, b, ahead % l1Slots_,
                       ahead * l1K_, curM, curN);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
            for (uint32_t ki = 0; ki < panelK; ki += PpW8A8::L0_K) {
                const uint32_t remainingPart = panelK - ki;
                const uint32_t partK = remainingPart < PpW8A8::L0_K ? remainingPart : PpW8A8::L0_K;
                const uint32_t l0Slot = l0Sequence++ % 2;
                auto a2 = l0a_[l0Slot * 32768U];
                auto b2 = l0b_[l0Slot * 32768U];
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Slot + 4);
                // Same non-transposed INT8 A Load3DV2 shape as the SDK path:
                // feature matrix width=M, channels=actual L1 K, K offset in bits 32+.
                AscendC::LoadData3DParamsV2Pro params;
                params.channelSize = panelK;
                params.extConfig = (static_cast<unsigned long long>(ki) << 32) |
                                   (static_cast<unsigned long long>(mRound_) << 16) | partK;
                AscendC::LoadData<int8_t>(a2, a1, params);
                // [K, N] NZ in L1 is (N/32, K/16, 16, 32). Transpose into L0B.
                const uint32_t l1KRound = (panelK + 15U) / 16U * 16U;
                l1_to_l0_b<ArchType::ASCEND_V220, int8_t, false, DataFormat::ZN, DataFormat::NZ>(
                    b2, b1[ki * 32U], nRound_, partK, l1KRound / 16U, 1,
                    1, nRound_ / 16U);
                if (ki + partK == panelK) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                // Match CANN's unit-flag protocol: CHECK=2 for intermediate
                // accumulations, SET=3 only for the final K contribution.
                const bool lastK = kt + 1 == kTiles && ki + partK == panelK;
                AscendC::Mmad(c_, a2, b2,
                    AscendC::MmadParams(mRound_, nRound_, partK, lastK ? 3 : 2,
                                       false, kt == 0 && ki == 0));
                AfterMmad();
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Slot + 4);
            }
        }
        // Fixpipe waits for MMAD per unit; a whole-block M_FIX wait here
        // would serialize the pair and hide the fine-grained overlap.
    }

    // One GM->L1 Nd2Nz of [K, nA+nB]. Each N tile uses the same MTE1/M
    // handshake as Compute, so L0 ping-pong is never shared across MMADs.
    __aicore__ inline void ComputePair(const AscendC::GlobalTensor<int8_t>& a,
                                       const AscendC::GlobalTensor<int8_t>& b,
                                       uint32_t curM, uint32_t nA, uint32_t nB,
                                       uint32_t slotA, uint32_t slotB)
    {
        mRound_ = (curM + 15U) / 16U * 16U;
        const uint32_t nRoundA = (nA + 15U) / 16U * 16U;
        const uint32_t nRoundB = nB ? (nB + 15U) / 16U * 16U : 0;
        const uint32_t nPadA = (nA + 31U) / 32U * 32U;
        const uint32_t copyN = nA + nB;
        auto c0 = l0c_[slotA * l0cSlotElems_];
        auto c1 = l0c_[slotB * l0cSlotElems_];
        prefetched_ = false;
        CopyL1(a, b, 0, 0, curM, copyN);
        const uint32_t kTiles = (k_ - 1) / l1K_ + 1;
        for (uint32_t kt = 1; kt < kTiles && kt < l1Slots_; ++kt) {
            CopyL1(a, b, kt, kt * l1K_, curM, copyN);
        }
        uint32_t l0Sequence = 0;
        uint8_t padding[4] = {0, 0, 0, 0};
        AscendC::Load3DSetFMatrixCal(1, mRound_, padding);
        for (uint32_t kt = 0; kt < kTiles; ++kt) {
            const uint32_t slot = kt % l1Slots_;
            const uint32_t remainingK = k_ - kt * l1K_;
            const uint32_t panelK = remainingK < l1K_ ? remainingK : l1K_;
            const auto a1 = l1_[slot * l1SlotBytes_];
            const auto b1 = l1_[slot * l1SlotBytes_ + bL1Offset_];
            const uint32_t ahead = kt + l1Slots_ - 1;
            if (kt > 0 && ahead < kTiles) {
                CopyL1(a, b, ahead % l1Slots_, ahead * l1K_, curM, copyN);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
            const uint32_t l1KRound = (panelK + 15U) / 16U * 16U;
            for (uint32_t pass = 0; pass < (nB ? 2U : 1U); ++pass) {
                const uint32_t nRound = pass == 0 ? nRoundA : nRoundB;
                auto c = pass == 0 ? c0 : c1;
                for (uint32_t ki = 0; ki < panelK; ki += PpW8A8::L0_K) {
                    const uint32_t remainingPart = panelK - ki;
                    const uint32_t partK = remainingPart < PpW8A8::L0_K ? remainingPart : PpW8A8::L0_K;
                    const uint32_t l0Slot = l0Sequence++ % 2;
                    auto a2 = l0a_[l0Slot * 32768U];
                    auto b2 = l0b_[l0Slot * 32768U];
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Slot + 4);
                    AscendC::LoadData3DParamsV2Pro params;
                    params.channelSize = panelK;
                    params.extConfig = (static_cast<unsigned long long>(ki) << 32) |
                                       (static_cast<unsigned long long>(mRound_) << 16) | partK;
                    AscendC::LoadData<int8_t>(a2, a1, params);
                    const uint32_t bOff = pass == 0 ? ki * 32U : nPadA * l1KRound + ki * 32U;
                    l1_to_l0_b<ArchType::ASCEND_V220, int8_t, false, DataFormat::ZN, DataFormat::NZ>(
                        b2, b1[bOff], nRound, partK, l1KRound / 16U, 1, 1, nRound / 16U);
                    if (pass == (nB ? 1U : 0U) && ki + partK == panelK) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                    const bool lastK = kt + 1 == kTiles && ki + partK == panelK;
                    AscendC::Mmad(c, a2, b2,
                        AscendC::MmadParams(mRound_, nRound, partK, lastK ? 3 : 2,
                                           false, kt == 0 && ki == 0));
                    AfterMmad(true);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Slot + 4);
                }
            }
        }
    }

    // One GM->L1 of [K, full group N]. Each N tile gets its own L0C slot.
    __aicore__ inline void ComputeAllN(const AscendC::GlobalTensor<int8_t>& a,
                                       const AscendC::GlobalTensor<int8_t>& b,
                                       uint32_t curM, uint32_t tileN, uint32_t nTiles, uint32_t availN)
    {
        mRound_ = (curM + 15U) / 16U * 16U;
        uint32_t nCur[8];
        uint32_t nRound[8];
        uint32_t nOff[8];
        uint32_t copyN = 0;
        for (uint32_t i = 0; i < nTiles && i < 8U; ++i) {
            const uint32_t remain = availN - copyN;
            nCur[i] = remain < tileN ? remain : tileN;
            nRound[i] = (nCur[i] + 15U) / 16U * 16U;
            nOff[i] = (copyN + 31U) / 32U * 32U;
            copyN += nCur[i];
        }
        prefetched_ = false;
        CopyL1(a, b, 0, 0, curM, copyN);
        const uint32_t kTiles = (k_ - 1) / l1K_ + 1;
        for (uint32_t kt = 1; kt < kTiles && kt < l1Slots_; ++kt) {
            CopyL1(a, b, kt, kt * l1K_, curM, copyN);
        }
        uint8_t padding[4] = {0, 0, 0, 0};
        AscendC::Load3DSetFMatrixCal(1, mRound_, padding);
        for (uint32_t kt = 0; kt < kTiles; ++kt) {
            const uint32_t slot = kt % l1Slots_;
            const uint32_t remainingK = k_ - kt * l1K_;
            const uint32_t panelK = remainingK < l1K_ ? remainingK : l1K_;
            const auto a1 = l1_[slot * l1SlotBytes_];
            const auto b1 = l1_[slot * l1SlotBytes_ + bL1Offset_];
            const uint32_t ahead = kt + l1Slots_ - 1;
            if (kt > 0 && ahead < kTiles) {
                CopyL1(a, b, ahead % l1Slots_, ahead * l1K_, curM, copyN);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
            const uint32_t l1KRound = (panelK + 15U) / 16U * 16U;
            uint32_t l0Sequence = 0;
            for (uint32_t i = 0; i < nTiles; ++i) {
                auto c = l0c_[i * l0cSlotElems_];
                for (uint32_t ki = 0; ki < panelK; ki += PpW8A8::L0_K) {
                    const uint32_t remainingPart = panelK - ki;
                    const uint32_t partK = remainingPart < PpW8A8::L0_K ? remainingPart : PpW8A8::L0_K;
                    const uint32_t l0Slot = l0Sequence++ % 2;
                    auto a2 = l0a_[l0Slot * 32768U];
                    auto b2 = l0b_[l0Slot * 32768U];
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Slot + 4);
                    AscendC::LoadData3DParamsV2Pro params;
                    params.channelSize = panelK;
                    params.extConfig = (static_cast<unsigned long long>(ki) << 32) |
                                       (static_cast<unsigned long long>(mRound_) << 16) | partK;
                    AscendC::LoadData<int8_t>(a2, a1, params);
                    l1_to_l0_b<ArchType::ASCEND_V220, int8_t, false, DataFormat::ZN, DataFormat::NZ>(
                        b2, b1[nOff[i] * l1KRound + ki * 32U], nRound[i], partK, l1KRound / 16U, 1,
                        1, nRound[i] / 16U);
                    if (i + 1 == nTiles && ki + partK == panelK) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                    const bool lastK = kt + 1 == kTiles && ki + partK == panelK;
                    AscendC::Mmad(c, a2, b2,
                        AscendC::MmadParams(mRound_, nRound[i], partK, lastK ? 3 : 2,
                                           false, kt == 0 && ki == 0));
                    AfterMmad(true);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Slot + 4);
                }
            }
        }
    }

    // Same N-group as ComputeAllN, but A lives in its own L1 prefix and is reused by the next group.
    __aicore__ inline void ComputeGroup(const AscendC::GlobalTensor<int8_t>& a,
                                        const AscendC::GlobalTensor<int8_t>& b, uint32_t curM, uint32_t tileN,
                                        uint32_t nTiles, uint32_t availN, bool loadA)
    {
        mRound_ = (curM + 15U) / 16U * 16U;
        aStride_ = mRound_;
        uint32_t nCur[8];
        uint32_t nRound[8];
        uint32_t nOff[8];
        uint32_t copyN = 0;
        for (uint32_t i = 0; i < nTiles && i < 8U; ++i) {
            const uint32_t remain = availN - copyN;
            nCur[i] = remain < tileN ? remain : tileN;
            nRound[i] = (nCur[i] + 15U) / 16U * 16U;
            nOff[i] = (copyN + 31U) / 32U * 32U;
            copyN += nCur[i];
        }
        const uint32_t kTiles = (k_ - 1U) / l1K_ + 1U;
        if (loadA) {
            CopyAPanel(a, curM, 0, l1K_);
        }
        CopyB(b, 0, 0, copyN);
        if (kTiles > 1U) {
            CopyB(b, 1, l1K_, copyN);
        }
        uint8_t padding[4] = {0, 0, 0, 0};
        AscendC::Load3DSetFMatrixCal(1, mRound_, padding);
        uint32_t l0Sequence = 0;
        for (uint32_t kt = 0; kt < kTiles; ++kt) {
            const uint32_t slot = kt % 2U;
            const uint32_t kStart = kt * l1K_;
            const uint32_t remainingK = k_ - kStart;
            const uint32_t panelK = remainingK < l1K_ ? remainingK : l1K_;
            const auto b1 = l1_[aReserve_ + slot * bPanelBytes_];
            const uint32_t ahead = kt + 1U;
            if (kt > 0U && ahead < kTiles) {
                CopyB(b, ahead % 2U, ahead * l1K_, copyN);
            }
            if (loadA) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
                const uint32_t nextA = kStart + l1K_;
                if (nextA < k_) {
                    CopyAPanel(a, curM, nextA, l1K_);
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
            const uint32_t l1KRound = (panelK + 15U) / 16U * 16U;
            auto a1 = l1_[kStart * aStride_];
            for (uint32_t i = 0; i < nTiles; ++i) {
                auto c = l0c_[i * l0cSlotElems_];
                for (uint32_t ki = 0; ki < panelK; ki += PpW8A8::L0_K) {
                    const uint32_t remainingPart = panelK - ki;
                    const uint32_t partK = remainingPart < PpW8A8::L0_K ? remainingPart : PpW8A8::L0_K;
                    const uint32_t l0Slot = l0Sequence++ % 2U;
                    auto a2 = l0a_[l0Slot * 32768U];
                    auto b2 = l0b_[l0Slot * 32768U];
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Slot + 4);
                    AscendC::LoadData3DParamsV2Pro params;
                    params.channelSize = panelK;
                    params.extConfig = (static_cast<unsigned long long>(ki) << 32) |
                                       (static_cast<unsigned long long>(mRound_) << 16) | partK;
                    AscendC::LoadData<int8_t>(a2, a1, params);
                    l1_to_l0_b<ArchType::ASCEND_V220, int8_t, false, DataFormat::ZN, DataFormat::NZ>(
                        b2, b1[nOff[i] * l1KRound + ki * 32U], nRound[i], partK, l1KRound / 16U, 1, 1,
                        nRound[i] / 16U);
                    if (i + 1U == nTiles && ki + partK == panelK) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                    const bool lastK = kt + 1U == kTiles && ki + partK == panelK;
                    AscendC::Mmad(c, a2, b2,
                        AscendC::MmadParams(mRound_, nRound[i], partK, lastK ? 3 : 2, false, kt == 0U && ki == 0U));
                    AfterMmad(true);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Slot + 4);
                }
            }
        }
    }

    // First N tile of a row loads A in K=512 panels and keeps them. Later N tiles
    // only stream B, still in K=512 panels so ND Nd2Nz width does not change.
    // A panels never share L1 addresses, so the event-7 credit returns when MTE2 ends.
    __aicore__ inline void ComputeResident(const AscendC::GlobalTensor<int8_t>& a,
                                           const AscendC::GlobalTensor<int8_t>& b, uint32_t curM, uint32_t curN,
                                           uint32_t resultSlot, bool loadA)
    {
        mRound_ = (curM + 15U) / 16U * 16U;
        aStride_ = mRound_;
        nRound_ = (curN + 15U) / 16U * 16U;
        c_ = l0c_[resultSlot * l0cSlotElems_];
        const uint32_t kTiles = (k_ - 1U) / l1K_ + 1U;
        if (loadA) {
            CopyAPanel(a, curM, 0, l1K_);
        }
        if (!prefetched_) {
            CopyB(b, 0, 0, curN);
        }
        prefetched_ = false;
        if (kTiles > 1U) {
            CopyB(b, 1, l1K_, curN);
        }
        uint32_t l0Sequence = 0;
        uint8_t padding[4] = {0, 0, 0, 0};
        AscendC::Load3DSetFMatrixCal(1, mRound_, padding);
        for (uint32_t kt = 0; kt < kTiles; ++kt) {
            const uint32_t slot = kt % 2U;
            const uint32_t kStart = kt * l1K_;
            const uint32_t remainingK = k_ - kStart;
            const uint32_t panelK = remainingK < l1K_ ? remainingK : l1K_;
            const auto b1 = l1_[aReserve_ + slot * bPanelBytes_];
            const uint32_t ahead = kt + 1U;
            if (kt > 0U && ahead < kTiles) {
                CopyB(b, ahead % 2U, ahead * l1K_, curN);
            }
            if (loadA) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
                const uint32_t nextA = kStart + l1K_;
                if (nextA < k_) {
                    CopyAPanel(a, curM, nextA, l1K_);
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
            const uint32_t l1KRound = (panelK + 15U) / 16U * 16U;
            auto a1 = l1_[kStart * aStride_];
            for (uint32_t ki = 0; ki < panelK; ki += PpW8A8::L0_K) {
                const uint32_t remainingPart = panelK - ki;
                const uint32_t partK = remainingPart < PpW8A8::L0_K ? remainingPart : PpW8A8::L0_K;
                const uint32_t l0Slot = l0Sequence++ % 2U;
                auto a2 = l0a_[l0Slot * 32768U];
                auto b2 = l0b_[l0Slot * 32768U];
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Slot + 4);
                AscendC::LoadData3DParamsV2Pro params;
                params.channelSize = panelK;
                params.extConfig = (static_cast<unsigned long long>(ki) << 32) |
                                   (static_cast<unsigned long long>(mRound_) << 16) | partK;
                AscendC::LoadData<int8_t>(a2, a1, params);
                l1_to_l0_b<ArchType::ASCEND_V220, int8_t, false, DataFormat::ZN, DataFormat::NZ>(
                    b2, b1[ki * 32U], nRound_, partK, l1KRound / 16U, 1, 1, nRound_ / 16U);
                if (ki + partK == panelK) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                const bool lastK = kt + 1U == kTiles && ki + partK == panelK;
                AscendC::Mmad(c_, a2, b2,
                    AscendC::MmadParams(mRound_, nRound_, partK, lastK ? 3 : 2, false, kt == 0U && ki == 0U));
                AfterMmad();
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Slot + 4);
            }
        }
    }

    // Issue the next task's first GM->L1 tile while the last MMAD of the
    // current task and its Fixpipe/Vector consumer are still in flight.
    __aicore__ inline void Prefetch(const AscendC::GlobalTensor<int8_t>& a,
                                    const AscendC::GlobalTensor<int8_t>& b,
                                    uint32_t curM, uint32_t curN)
    {
        CopyL1(a, b, 0, 0, curM, curN);
        prefetched_ = true;
    }

    // Next N tile keeps the resident A. Overlap only its first B panel with Fixpipe.
    __aicore__ inline void PrefetchB(const AscendC::GlobalTensor<int8_t>& b, uint32_t curN)
    {
        CopyB(b, 0, 0, curN);
        prefetched_ = true;
    }

    __aicore__ inline void Store(const AscendC::GlobalTensor<int32_t>& dst,
                                 uint32_t curM, uint32_t curN, uint32_t resultSlot)
    {
        const uint32_t mRound = (curM + 15U) / 16U * 16U;
        l0c_to_gm<ArchType::ASCEND_V220, DataFormat::ND, int32_t, int32_t>(
            dst, l0c_[resultSlot * l0cSlotElems_],
            curM, curN, mRound, curN, 3);
    }

    __aicore__ inline void End()
    {
        for (uint32_t slot = 0; slot < l1Slots_; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        if (aResident_ || partialTiles_ != 0U || groupReuse_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
        }
        // Same lifetime fence as CANN's unit-flag CubeOutBuffer::Destroy.
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
    }

private:
    // NZ and multi-N ND (ComputePair/AllN) keep the drain. Single-N ND Compute
    // uses M_MTE1 ping-pong so L0 issues can overlap like BF16.
    __aicore__ inline void AfterMmad(bool drain = false)
    {
        if (weightNz_ || drain) {
            AscendC::PipeBarrier<PIPE_M>();
        }
    }

    __aicore__ inline void CopyAPanel(const AscendC::GlobalTensor<int8_t>& a, uint32_t curM, uint32_t kStart,
                                    uint32_t aPanel)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
        const uint32_t remainingK = k_ - kStart;
        const uint32_t copyK = remainingK < aPanel ? remainingK : aPanel;
        gm_to_l1<ArchType::ASCEND_V220, int8_t, DataFormat::ND, DataFormat::NZ>(
            l1_[kStart * aStride_], a[kStart], curM, mRound_, curM, copyK, copyK, batch_ * k_);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID7);
    }

    __aicore__ inline void CopyB(const AscendC::GlobalTensor<int8_t>& b, uint32_t slot, uint32_t kStart,
                                 uint32_t curN)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        const uint32_t remainingK = k_ - kStart;
        const uint32_t copyK = remainingK < bPanelK_ ? remainingK : bPanelK_;
        auto b1 = l1_[aReserve_ + slot * bPanelBytes_];
        const uint32_t kRound = (copyK + 15U) / 16U * 16U;
        const uint32_t nRound32 = (curN + 31U) / 32U * 32U;
        if (weightNz_) {
            const uint32_t kAlign = (k_ + 15U) / 16U * 16U;
            const uint32_t nAlign = (n_ + 31U) / 32U * 32U;
            gm_to_l1<ArchType::ASCEND_V220, int8_t, DataFormat::NZ, DataFormat::NZ>(
                b1, b[static_cast<unsigned long long>(kStart) * 32U], copyK, kRound, kAlign, curN, nRound32, nAlign);
        } else {
            gm_to_l1<ArchType::ASCEND_V220, int8_t, DataFormat::ND, DataFormat::NZ>(
                b1, b[static_cast<unsigned long long>(kStart) * n_], copyK, kRound, kRound, curN, nRound32, n_);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    }

    __aicore__ inline void CopyL1(const AscendC::GlobalTensor<int8_t>& a,
                                  const AscendC::GlobalTensor<int8_t>& b,
                                  uint32_t slot, uint32_t kStart, uint32_t curM, uint32_t curN)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        const uint32_t remainingK = k_ - kStart;
        const uint32_t copyK = remainingK < l1K_ ? remainingK : l1K_;
        auto a1 = l1_[slot * l1SlotBytes_];
        auto b1 = l1_[slot * l1SlotBytes_ + bL1Offset_];
        gm_to_l1<ArchType::ASCEND_V220, int8_t, DataFormat::ND, DataFormat::NZ>(
            a1, a[kStart], curM, (curM + 15U) / 16U * 16U, curM, copyK, copyK, batch_ * k_);
        const uint32_t kRound = (copyK + 15U) / 16U * 16U;
        const uint32_t nRound32 = (curN + 31U) / 32U * 32U;
        if (weightNz_) {
            const uint32_t kAlign = (k_ + 15U) / 16U * 16U;
            const uint32_t nAlign = (n_ + 31U) / 32U * 32U;
            gm_to_l1<ArchType::ASCEND_V220, int8_t, DataFormat::NZ, DataFormat::NZ>(
                b1, b[static_cast<unsigned long long>(kStart) * 32U], copyK, kRound, kAlign, curN, nRound32, nAlign);
        } else {
            gm_to_l1<ArchType::ASCEND_V220, int8_t, DataFormat::ND, DataFormat::NZ>(
                b1, b[static_cast<unsigned long long>(kStart) * n_], copyK, kRound, kRound, curN, nRound32, n_);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    }

    AscendC::LocalTensor<int8_t> l1_, l0a_, l0b_;
    AscendC::LocalTensor<int32_t> l0c_, c_;
    bool prefetched_ = false;
    bool weightNz_ = true;
    bool aResident_ = false;
    bool groupReuse_ = false;
    uint32_t l0cBuffers_, batch_, k_, n_, l1K_, l0cSlotElems_, bL1Offset_, l1SlotBytes_, l1Slots_, mRound_, nRound_;
    uint32_t aReserve_ = 0, aStride_ = 0, bPanelK_ = 256, bPanelBytes_ = 0, partialTiles_ = 0;
};
} // namespace PpMatMulNS
#endif
