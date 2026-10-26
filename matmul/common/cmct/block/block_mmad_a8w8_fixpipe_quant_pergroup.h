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
 * \file block_mmad_a8w8_fixpipe_quant_pergroup.h
 * \brief
 */

#pragma once
#include "../policy/dispatch_policy.h"
#include "../utils/common_utils.h"
#include "../utils/layout_utils.h"
#include "../utils/quant_batch_matmul_constant.h"
#include "../utils/qbmm_x2_pergroup_utils.h"
#include "../utils/tuple_utils.h"

namespace {
constexpr uint16_t X2PG_PC_SCALE_BUFFER_NUM = 2;
constexpr uint16_t X2PG_PC_AB_L1_TWO_BUFFER = 2;
constexpr uint8_t X2PG_PC_L0_BUFFER_NUM = 2;

constexpr uint64_t X2PG_PC_L0_TRANS_ALIGN = 2UL;

constexpr uint16_t X2PG_PC_SCALE_BUFFER_FLAG_0 = 0;
constexpr uint16_t X2PG_PC_SCALE_BUFFER_FLAG_1 = 1;
constexpr uint16_t X2PG_PC_L0C_BUFFER_FLAG_0 = 0;
constexpr uint16_t X2PG_PC_L0C_BUFFER_FLAG_1 = 1;
// Input-window credits use 0..3. Segmented A/B readiness and acknowledgement
// use two phases per resident L1 ping/pong window; they never release the
// resident L1 storage itself.
constexpr uint16_t X2PG_PC_INPUT_SEGMENT_FLAG_0 = 4;
constexpr uint16_t X2PG_PC_INPUT_SEGMENT_PHASES = 2;
constexpr uint16_t X2PG_PC_INPUT_SEGMENT_BUFFERS = 2;
} // namespace

namespace Cmct {
namespace Gemm {
namespace Block {
using namespace AscendC;
using namespace Cmct::Gemm::QuantBatchMatmul;

template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class LayoutA_, class BType_,
          class LayoutB_, class CType_, class LayoutC_, class ScaleType_, class Enable = void>
class BlockMmadA8W8FixpipeQuantPerGroup {
    static_assert(AscendC::Std::always_false_v<DispatchPolicy_>, "Should not be here!");
};

template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class LayoutA_, class BType_,
          class LayoutB_, class CType_, class LayoutC_, class ScaleType_>
class BlockMmadA8W8FixpipeQuantPerGroup<
    DispatchPolicy_, L1TileShape_, L0TileShape_, AType_, LayoutA_, BType_, LayoutB_, CType_, LayoutC_, ScaleType_,
    AscendC::Std::enable_if_t<
        AscendC::Std::is_base_of_v<MatmulWithScale<>, DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<MatmulWithScale<AscendC::Shape<_0, _0, _0, _0>, A_FULL_LOAD_MODE>,
                                   DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<MatmulWithScale<AscendC::Shape<_0, _0, _0, _0>, B_FULL_LOAD_MODE>,
                                   DispatchPolicy_>>> {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using X2ScaleType = ScaleType_;
    using LayoutA = LayoutA_;
    using LayoutB = LayoutB_;
    using LayoutC = LayoutC_;
    using L0CType = typename GetMmDstType<AType>::Type;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using DispatchPolicy = DispatchPolicy_;
    using WeightPolicy = X2PerGroupWeightTraits<BType>;
    static_assert(AscendC::IsSameType<AType, int8_t>::value,
                  "X2 per-group Basic API requires INT8 activations");
    static_assert(AscendC::IsSameType<BType, int8_t>::value ||
                      AscendC::IsSameType<BType, AscendC::int4b_t>::value,
                  "X2 per-group Basic API supports INT8 and INT4 weights");
    static_assert(AscendC::IsSameType<X2ScaleType, uint64_t>::value,
                  "X2 per-group Basic API requires UINT64 FixPipe scales");
    static_assert(AscendC::IsSameType<CType, half>::value,
                  "X2 per-group Vector epilogue currently produces FP16 output");
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    uint64_t m_;
    uint64_t n_;
    uint64_t k_;
    uint64_t l1BufNum_{1};
    uint64_t kL1Iter_{0};
    uint64_t kAL1Iter_{0};
    uint64_t kBL1Iter_{0};
    uint64_t kL1_{1};
    uint64_t kAL1_{1};
    uint64_t kBL1_{1};
    uint64_t baseM_{16};
    uint64_t baseN_{16};
    uint64_t baseK_{16};
    uint16_t aPingPongID_{0};
    uint16_t bPingPongID_{0};
    uint64_t abL1LoopCnt_{0};
    uint64_t scaleLoopCnt_{0};
    uint64_t scaleProducePhase_{0};
    uint64_t l0PingPong_{0};
    uint64_t l0cProducePhase_{0};
    bool enableL0cPingPong_{false};
    bool l1BufferOffsetCalculated_{false};
    static constexpr bool transA = TagToTrans<LayoutA>::value;
    static constexpr bool transB = TagToTrans<LayoutB>::value;

    __aicore__ inline static uint64_t WeightBytes(uint64_t elementCount)
    {
        return CeilDiv(elementCount, WeightPolicy::ELEMENTS_PER_BYTE);
    }

    struct Params {
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR bGmAddr{nullptr};
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR x1ScaleGmAddr{nullptr};
        GM_ADDR x2ScaleGmAddr{nullptr};
    };

    struct GroupContext {
        uint64_t groupIndex{0UL};
        uint64_t l0cOffset{0UL};
        uint64_t scaleRowOffset{0UL};
        uint8_t l0cBufferId{0U};
        uint8_t scaleL1BufferId{0U};
        bool waitScaleReady{false};
        bool releaseScale{true};
    };

    __aicore__ inline BlockMmadA8W8FixpipeQuantPerGroup()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_3);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_PC_SCALE_BUFFER_FLAG_0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_PC_SCALE_BUFFER_FLAG_1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(X2PG_PC_L0C_BUFFER_FLAG_0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(X2PG_PC_L0C_BUFFER_FLAG_1);
        AscendC::SetMMLayoutTransform(true); // true means column first when fixpipe_l0c2out
    }

    __aicore__ inline ~BlockMmadA8W8FixpipeQuantPerGroup()
    {
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
        if (enableSegmentedInputs_) {
            for (uint16_t bufferId = 0; bufferId < inputSegmentBufferCount_; ++bufferId) {
                for (uint16_t phase = 0; phase < X2PG_PC_INPUT_SEGMENT_PHASES; ++phase) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(
                        X2PG_PC_INPUT_SEGMENT_FLAG_0 +
                        bufferId * X2PG_PC_INPUT_SEGMENT_PHASES + phase);
                }
            }
        }
#endif
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_3);
        if (pipe_ != nullptr) {
            for (uint8_t slot = 0; slot < X2PG_PC_L0_BUFFER_NUM; ++slot) {
                // Consume the last MMAD completion (or the initial credit on
                // an unused slot) before returning ownership to TPipe.
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Event_[slot]);
                pipe_->ReleaseEventID<AscendC::HardEvent::M_MTE1>(l0Event_[slot]);
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_PC_SCALE_BUFFER_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_PC_SCALE_BUFFER_FLAG_1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(X2PG_PC_L0C_BUFFER_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(X2PG_PC_L0C_BUFFER_FLAG_1);
        AscendC::SetMMLayoutTransform(false); // false means row first when fixpipe_l0c2out
    }

public:
    __aicore__ inline void Init(const TupleShape& problemShape, const BlockShape& l0TileShape, const uint64_t& kAL1,
                                const uint64_t& kBL1, const uint64_t& scaleGroupCount,
                                const uint64_t& l1BufferNum,
                                QuantBatchMatmul::QuantMode quantMode, bool dbL0C,
                                uint64_t groupSizeK, AscendC::TPipe* pipe)
    {
        pipe_ = pipe;
        for (uint8_t slot = 0; slot < X2PG_PC_L0_BUFFER_NUM; ++slot) {
            // Match the old per-group kernel: each L0 slot owns a reserved
            // event and starts free before the first MTE1 wait.
            l0Event_[slot] = pipe_->AllocEventID<AscendC::HardEvent::M_MTE1>();
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Event_[slot]);
        }
        m_ = Get<IDX_M_IDX>(problemShape);
        n_ = Get<IDX_N_IDX>(problemShape);
        problemK_ = Get<IDX_K_IDX>(problemShape);
        groupSizeK_ = groupSizeK;
        groupCount_ = CeilDiv(problemK_, groupSizeK_);
        k_ = Cmct::Gemm::Min(problemK_, groupSizeK_);
        baseM_ = Get<IDX_M_IDX>(l0TileShape);
        baseN_ = Get<IDX_N_IDX>(l0TileShape);
        baseK_ = Get<IDX_K_IDX>(l0TileShape);
        l1BufNum_ = l1BufferNum;
        enableL0cPingPong_ = dbL0C;
        scaleRowStride_ = Cmct::Gemm::Align(baseN_, BLOCK_CUBE);
        scaleGroupsPerWindow_ = Cmct::Gemm::Max(1UL, scaleGroupCount);
        loadAllScales_ = scaleGroupsPerWindow_ >= groupCount_;
        if (quantMode == QuantBatchMatmul::QuantMode::PERGROUP_MODE) {
            x2ScaleL1OneBuffer_ = scaleGroupsPerWindow_ * scaleRowStride_ * sizeof(uint64_t);
        }
        if constexpr (DispatchPolicy::fullLoadMode == A_FULL_LOAD_MODE) {
            InitAFullLoad(kBL1);
        } else if constexpr (DispatchPolicy::fullLoadMode == B_FULL_LOAD_MODE) {
            InitBFullLoad(kAL1);
        } else {
            InitNormal(kAL1, kBL1, l1BufferNum);
        }
        const uint64_t groupsCoveredByInput = groupSizeK_ == 0UL ? 0UL : kL1_ / groupSizeK_;
        groupsPerL1Window_ = Cmct::Gemm::Min(
            groupCount_, Cmct::Gemm::Min(scaleGroupsPerWindow_, groupsCoveredByInput));
        const bool partialL1Window = groupsPerL1Window_ < groupCount_;
        enableMultiGroupL1_ = QBMM_X2_PERGROUP_MULTI_GROUP_L1 &&
                              groupsPerL1Window_ > 1UL && kAL1_ == kBL1_ &&
                              (!partialL1Window || l1BufNum_ >= X2PG_PC_INPUT_SEGMENT_BUFFERS);
        if (enableMultiGroupL1_) {
            l1WindowK_ = groupsPerL1Window_ * groupSizeK_;
        }
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
        inputSegmentK_ = baseK_ * QBMM_X2_PERGROUP_MTE2_BASEK_COUNT;
        // Partial windows can have the current and next window in flight at
        // the same time, so each physical L1 ping/pong buffer needs its own
        // pair of segment events and progress state. Four-way L1 buffering
        // retains the whole-window path because only four segment event IDs
        // are reserved here.
        inputSegmentBufferCount_ = partialL1Window ? X2PG_PC_INPUT_SEGMENT_BUFFERS : 1U;
        enableSegmentedInputs_ = enableMultiGroupL1_ && l1WindowK_ > inputSegmentK_ &&
                                 baseK_ != 0UL && groupSizeK_ != 0UL &&
                                 baseK_ % WeightPolicy::C0 == 0UL && groupSizeK_ % baseK_ == 0UL &&
                                 inputSegmentK_ % groupSizeK_ == 0UL &&
                                 (!partialL1Window || l1BufNum_ == X2PG_PC_INPUT_SEGMENT_BUFFERS);
        if (enableSegmentedInputs_) {
            for (uint16_t bufferId = 0; bufferId < inputSegmentBufferCount_; ++bufferId) {
                for (uint16_t phase = 0; phase < X2PG_PC_INPUT_SEGMENT_PHASES; ++phase) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(
                        X2PG_PC_INPUT_SEGMENT_FLAG_0 +
                        bufferId * X2PG_PC_INPUT_SEGMENT_PHASES + phase);
                }
            }
        }
#endif
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<AType> aGlobal,
                                      AscendC::GlobalTensor<BType> bGlobal,
                                      AscendC::GlobalTensor<X2ScaleType> scaleGlobal,
                                      const QbmmX2PerGroupOutputTensor& groupOutput,
                                      const QbmmX2PerGroupTile& tile, uint64_t groupIndex,
                                      uint64_t groupK)
    {
        GroupContext context;
        ComputeGroupMmad(aGlobal, bGlobal, scaleGlobal, tile, groupIndex, groupK, context);
        FixGroupResult(groupOutput, tile, context);
    }

    __aicore__ inline void ComputeGroupMmad(AscendC::GlobalTensor<AType> aGlobal,
                                            AscendC::GlobalTensor<BType> bGlobal,
                                            AscendC::GlobalTensor<X2ScaleType> scaleGlobal,
                                            const QbmmX2PerGroupTile& tile, uint64_t groupIndex,
                                            uint64_t groupK, GroupContext& context)
    {
        tile_ = tile;
        groupKOffset_ = groupIndex * groupSizeK_;
        k_ = groupK;
        if constexpr (DispatchPolicy::fullLoadMode == A_FULL_LOAD_MODE) {
            if (groupIndex == 0UL &&
                (!aFullLoadCacheValid_ || cachedABatch_ != tile.batchA ||
                 cachedMOffset_ != tile.mOffset || cachedActualM_ != tile.actualM)) {
                ReuseLastL1WindowOnCacheMiss(aFullLoadCacheValid_);
                aFullLoadReady_ = false;
                aFullLoadCacheValid_ = true;
                cachedABatch_ = tile.batchA;
                cachedMOffset_ = tile.mOffset;
                cachedActualM_ = tile.actualM;
            }
        } else if constexpr (DispatchPolicy::fullLoadMode == B_FULL_LOAD_MODE) {
            if (groupIndex == 0UL &&
                (!bFullLoadCacheValid_ || cachedBBatch_ != tile.batchB ||
                 cachedNOffset_ != tile.nOffset || cachedActualN_ != tile.actualN)) {
                ReuseLastL1WindowOnCacheMiss(bFullLoadCacheValid_);
                bFullLoadReady_ = false;
                bFullLoadCacheValid_ = true;
                cachedBBatch_ = tile.batchB;
                cachedNOffset_ = tile.nOffset;
                cachedActualN_ = tile.actualN;
            }
        }
        kL1Iter_ = CeilDiv(k_, kL1_);
        kAL1Iter_ = CeilDiv(k_, kAL1_);
        kBL1Iter_ = CeilDiv(k_, kBL1_);
        uint64_t curML1 = tile.actualM;
        uint64_t curNL1 = tile.actualN;
        AscendC::MmadParams mmadParams;
        mmadParams.m = curML1;
        mmadParams.n = curNL1;
        mmadParams.disableGemv = true;
        context.groupIndex = groupIndex;
        context.l0cBufferId =
            enableL0cPingPong_ ? static_cast<uint8_t>(l0cProducePhase_ & 1UL) : 0U;
        context.l0cOffset = static_cast<uint64_t>(context.l0cBufferId) * HALF_L0C_SIZE;
        if (enableL0cPingPong_) {
            // Reserve the physical C1 half when MMAD is produced, not when
            // FixPipe later consumes it. FIX_M below provides backpressure if
            // a caller attempts to queue more than two outstanding groups.
            ++l0cProducePhase_;
        }
        if (loadAllScales_) {
            context.scaleL1BufferId = static_cast<uint8_t>(scaleLoopCnt_ & 1UL);
            context.scaleRowOffset = groupIndex * scaleRowStride_;
            context.waitScaleReady = groupIndex == 0UL;
            context.releaseScale = groupIndex + 1UL == groupCount_;
            if (!enableMultiGroupL1_ && groupIndex == 0UL) {
                CopyX2ScaleWindowInL1(scaleGlobal, curNL1, 0UL, groupCount_,
                                      context.scaleL1BufferId);
            }
        }
        if (enableMultiGroupL1_) {
            ComputeGroupInL1Window(aGlobal, bGlobal, scaleGlobal, tile, groupIndex,
                                    groupK, context);
            return;
        }
        if (!loadAllScales_) {
            // Scale production must advance with ComputeGroupMmad. A rolling
            // L0C window may compute two groups before either reaches FixPipe.
            context.scaleL1BufferId = static_cast<uint8_t>(scaleProducePhase_ & 1UL);
            ++scaleProducePhase_;
            CopyX2ScaleInL1(scaleGlobal,
                            scaleL1Local_[l1BufferX2ScaleOffset_[context.scaleL1BufferId] / sizeof(uint64_t)],
                            curNL1, context.scaleL1BufferId, groupIndex);
        }
        // All C1 modes use the same explicit ownership protocol. UnitFlag is
        // disabled on both MMAD and FixPipe, so there is only one dependency
        // chain: FIX_M immediately before the first MMAD and M_FIX after the
        // last MMAD. L1->L0 loading remains outside the C1 ownership window.
        if (kAL1_ == kBL1_) {
            IterateABL1(aGlobal, bGlobal, mmadParams, curML1, curNL1,
                        context.l0cOffset, context.l0cBufferId);
        } else if (kAL1_ > kBL1_) {
            IterateAL1BL1(aGlobal, bGlobal, mmadParams, curML1, curNL1,
                          context.l0cOffset, context.l0cBufferId);
        } else {
            IterateBL1AL1(aGlobal, bGlobal, mmadParams, curML1, curNL1,
                          context.l0cOffset, context.l0cBufferId);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(
            X2PG_PC_L0C_BUFFER_FLAG_0 + context.l0cBufferId);
    }

    __aicore__ inline void FixGroupResult(const QbmmX2PerGroupOutputTensor& groupOutput,
                                          const QbmmX2PerGroupTile& tile,
                                          const GroupContext& context)
    {
        FixGroupResultSlice(groupOutput, tile, context, 0U, tile.actualM,
                            static_cast<uint8_t>(context.groupIndex & 1UL), true, true);
    }

    __aicore__ inline void FixGroupResultPair(const QbmmX2PerGroupOutputTensor& groupOutput,
                                              const QbmmX2PerGroupTile& tile,
                                              const GroupContext& context)
    {
        const bool firstInPair =
            context.groupIndex % QBMM_X2_PERGROUP_GROUPS_PER_BATCH == 0UL;
        const bool lastInPair = !firstInPair || context.groupIndex + 1UL == groupCount_;
        FixGroupResultSlice(groupOutput, tile, context, 0U, tile.actualM,
                            QbmmX2PerGroupBatchSlot(context.groupIndex), true, true,
                            firstInPair, lastInPair);
    }

    __aicore__ inline void FixGroupResultSlice(const QbmmX2PerGroupOutputTensor& groupOutput,
                                               const QbmmX2PerGroupTile& tile,
                                               const GroupContext& context,
                                               uint32_t mOffset, uint32_t actualM,
                                               uint8_t slot, bool firstSlice,
                                               bool lastSlice,
                                               bool acquireRingCredit = true,
                                               bool publishRingReady = true)
    {
        AscendC::MmadParams mmadParams;
        mmadParams.m = actualM;
        mmadParams.n = tile.actualN;
        if (firstSlice) {
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(
                X2PG_PC_L0C_BUFFER_FLAG_0 + context.l0cBufferId);
            if (context.waitScaleReady) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(context.scaleL1BufferId);
            }
        }
        // C1 is laid out as N1-M-C0 after SetMMLayoutTransform(true).
        // Advance one M row by C0 elements and retain the complete-M source
        // stride so the second 64-row FixPipe slice walks every N1 plane.
        AscendC::LocalTensor<L0CType> c1Local =
            c1Local_[context.l0cOffset + static_cast<uint64_t>(mOffset) * BLOCK_CUBE];
        CopyFixpipeTensor(
            groupOutput, c1Local, mmadParams,
            scaleL1Local_[l1BufferX2ScaleOffset_[context.scaleL1BufferId] / sizeof(uint64_t) +
                          context.scaleRowOffset],
            Cmct::Gemm::Align(tile.actualM, BLOCK_CUBE), slot,
            acquireRingCredit, publishRingReady);
        if (!lastSlice) {
            return;
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(
            X2PG_PC_L0C_BUFFER_FLAG_0 + context.l0cBufferId);
        if (context.releaseScale) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(context.scaleL1BufferId);
        }
        if (loadAllScales_) {
            if (context.groupIndex + 1UL == groupCount_) {
                scaleLoopCnt_++;
            }
        }
        if (context.groupIndex + 1UL == groupCount_) {
#if QBMM_X2_PERGROUP_TILE_PINGPONG
            if (enableMultiGroupL1_) {
                // Advance only after all contexts for this tile have been
                // submitted. Resident A/B addresses are independent of phase.
                l1WindowPhase_ += CeilDiv(groupCount_, groupsPerL1Window_);
            }
#endif
            if constexpr (DispatchPolicy::fullLoadMode == A_FULL_LOAD_MODE) {
                aFullLoadReady_ = true;
            } else if constexpr (DispatchPolicy::fullLoadMode == B_FULL_LOAD_MODE) {
                bFullLoadReady_ = true;
            }
        }
    }

private:
    __aicore__ inline void InitAFullLoad(const uint64_t& kBL1)
    {
        kBL1_ = kBL1;
        kAL1_ = kBL1_;
        kL1_ = kBL1;
        uint64_t mAlign = Cmct::Gemm::Align(baseM_, transA ? C0_SIZE : BLOCK_CUBE);
        uint64_t kAlign = Cmct::Gemm::Align(problemK_, transA ? BLOCK_CUBE : C0_SIZE);
        aL1OneBuffer_ = mAlign * kAlign;
        bL1OneBuffer_ = WeightBytes(baseN_ * kL1_);
        kL1Iter_ = CeilDiv(k_, kL1_);
        // 2 buffer: L1 space is : B0|Scale0|A|...|B1|Scale1|
        // 4 buffer: L1 space is : B0B2|Scale0|A|...|B1B3|Scale1|...
        l1BufferAOffset_[0] = bL1OneBuffer_ * (l1BufNum_ >> 1) + x2ScaleL1OneBuffer_;
        uint64_t b1Offset = l1BufferAOffset_[0] + aL1OneBuffer_ >= (AscendC::TOTAL_L1_SIZE >> 1) ?
                                l1BufferAOffset_[0] + aL1OneBuffer_ :
                                (AscendC::TOTAL_L1_SIZE >> 1);
        for (uint16_t bufferId = 0; bufferId < l1BufNum_; bufferId++) {
            l1BufferBOffset_[bufferId] = b1Offset * (bufferId & 1) + bL1OneBuffer_ * (bufferId >> 1);
        }
        for (uint16_t bufferId = 0; bufferId < X2PG_PC_SCALE_BUFFER_NUM; bufferId++) {
            l1BufferX2ScaleOffset_[bufferId] = l1BufferBOffset_[bufferId] + bL1OneBuffer_ * (l1BufNum_ >> 1);
        }
    }

    __aicore__ inline void InitBFullLoad(const uint64_t& kAL1)
    {
        kAL1_ = kAL1;
        kBL1_ = kAL1_;
        kL1_ = kAL1;
        aL1OneBuffer_ = baseM_ * kL1_;
        uint64_t nAlign = Cmct::Gemm::Align(baseN_, transB ? BLOCK_CUBE : WeightPolicy::C0);
        // The resident B layout uses one complete C0 (32 for INT8, 64 for
        // INT4) as its K pitch in both transpose modes.
        uint64_t kAlign = Cmct::Gemm::Align(problemK_, WeightPolicy::C0);
        bL1OneBuffer_ = WeightBytes(nAlign * kAlign);
        kL1Iter_ = CeilDiv(k_, kL1_);
        // 2 buffer: L1 space is : A0|Scale0|B|...|A1|Scale1|
        // 4 buffer: L1 space is : A0A2|Scale0|B|...|A1A3|Scale1|...
        l1BufferBOffset_[0] = aL1OneBuffer_ * (l1BufNum_ >> 1) + x2ScaleL1OneBuffer_;
        uint64_t a1Offset = l1BufferBOffset_[0] + bL1OneBuffer_ >= (AscendC::TOTAL_L1_SIZE >> 1) ?
                                l1BufferBOffset_[0] + bL1OneBuffer_ :
                                (AscendC::TOTAL_L1_SIZE >> 1);
        for (uint16_t bufferId = 0; bufferId < l1BufNum_; bufferId++) {
            l1BufferAOffset_[bufferId] = a1Offset * (bufferId & 1) + aL1OneBuffer_ * (bufferId >> 1);
        }
        for (uint16_t bufferId = 0; bufferId < X2PG_PC_SCALE_BUFFER_NUM; bufferId++) {
            l1BufferX2ScaleOffset_[bufferId] = l1BufferAOffset_[bufferId] + aL1OneBuffer_ * (l1BufNum_ >> 1);
        }
    }

    __aicore__ inline void InitNormal(const uint64_t& kAL1, const uint64_t& kBL1, const uint64_t& l1BufferNum)
    {
        if (l1BufferNum == X2PG_PC_AB_L1_TWO_BUFFER) {
            kAL1_ = kAL1;
            kBL1_ = kBL1;
            aL1OneBuffer_ = baseM_ * kAL1_;
            bL1OneBuffer_ = WeightBytes(baseN_ * kBL1_);
            kAL1Iter_ = CeilDiv(k_, kAL1_);
            kBL1Iter_ = CeilDiv(k_, kBL1_);
            if (kAL1 == kBL1) {
                kL1_ = kAL1;
                kL1Iter_ = CeilDiv(k_, kL1_);
            }
        } else {
            kL1_ = Cmct::Gemm::Min(kAL1, kBL1);
            aL1OneBuffer_ = baseM_ * kL1_;
            bL1OneBuffer_ = WeightBytes(baseN_ * kL1_);
            kL1Iter_ = CeilDiv(k_, kL1_);
            kAL1_ = kL1_;
            kBL1_ = kL1_;
        }
        // 2 buffer: L1 space is : A0|B0|Scale0|...|A1|B1|Scale1|...
        // 4 buffer: L1 space is : A0A2|B0B2|Scale0|...|A1A3|B1B3|Scale1|...
        for (uint16_t bufferId = 0; bufferId < l1BufNum_; bufferId++) {
            uint64_t l1Offset = (AscendC::TOTAL_L1_SIZE >> 1) * (bufferId & 1);
            l1BufferAOffset_[bufferId] = l1Offset + aL1OneBuffer_ * (bufferId >> 1);
            l1BufferBOffset_[bufferId] = l1Offset + aL1OneBuffer_ * (l1BufNum_ >> 1) + bL1OneBuffer_ * (bufferId >> 1);
        }
        for (uint16_t bufferId = 0; bufferId < X2PG_PC_SCALE_BUFFER_NUM; bufferId++) {
            l1BufferX2ScaleOffset_[bufferId] = l1BufferBOffset_[bufferId] + bL1OneBuffer_ * (l1BufNum_ >> 1);
        }
    }

    __aicore__ inline void DataCopyA(AscendC::GlobalTensor<AType> aGlobal, uint64_t curML1, uint64_t curKL1,
                                     uint64_t offsetA, uint64_t offsetAL1)
    {
        AscendC::Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        uint64_t nDim = transA ? curKL1 : curML1;
        uint64_t dDim = transA ? curML1 : curKL1;

        nd2nzParams.nValue = nDim;
        nd2nzParams.dValue = dDim;
        nd2nzParams.srcNdMatrixStride = 1;
        nd2nzParams.srcDValue = transA ? m_ : problemK_;
        nd2nzParams.dstNzC0Stride = Cmct::Gemm::CeilAlign(transA ? curKL1 : curML1, BLOCK_CUBE);
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 1;
        AscendC::DataCopy(aL1Local_[offsetAL1], aGlobal[offsetA], nd2nzParams);
    }

    __aicore__ inline void CopyAInL1(AscendC::GlobalTensor<AType> aGlobal, uint64_t curML1, uint64_t curKL1,
                                     uint64_t l1Iter, uint16_t l1BufId)
    {
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A
        static_assert(!transA, "X2 per-group Basic API only supports non-transposed A");
        uint64_t offsetA = tile_.batchA * m_ * problemK_ + tile_.mOffset * problemK_ +
                           groupKOffset_ + l1Iter * kAL1_;
        if constexpr (DispatchPolicy::fullLoadMode != A_FULL_LOAD_MODE) {
            uint64_t offsetAL1 = l1BufferAOffset_[l1BufId];
            DataCopyA(aGlobal, curML1, curKL1, offsetA, offsetAL1);
        } else {
            if (!aFullLoadReady_) {
                uint64_t offsetAL1 = l1BufferAOffset_[0] +
                                     (groupKOffset_ + l1Iter * kL1_) *
                                         Cmct::Gemm::CeilAlign(curML1, transA ? C0_SIZE : BLOCK_CUBE);
                DataCopyA(aGlobal, curML1, curKL1, offsetA, offsetAL1);
            }
        }
#endif
    }

    __aicore__ inline void CopyBInL1(AscendC::GlobalTensor<BType> bGlobal, uint64_t curNL1, uint64_t curKL1,
                                     uint64_t l1Iter, uint16_t l1BufId)
    {
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B
        constexpr uint64_t weightC0 = WeightPolicy::C0;
        const uint64_t kOffset = groupKOffset_ + l1Iter * kBL1_;
        const uint64_t residentKOffset = groupKOffset_ + l1Iter * kL1_;
        uint64_t offsetBL1 = l1BufferBOffset_[l1BufId];
        if constexpr (DispatchPolicy::fullLoadMode == B_FULL_LOAD_MODE) {
            if (bFullLoadReady_) {
                return;
            }
            if constexpr (transB) {
                offsetBL1 = l1BufferBOffset_[0] +
                            WeightBytes(residentKOffset * Cmct::Gemm::CeilAlign(curNL1, BLOCK_CUBE));
            } else {
                offsetBL1 = l1BufferBOffset_[0] + WeightBytes(residentKOffset * weightC0);
            }
        }
        const uint64_t l1KPad = Cmct::Gemm::Align(
            DispatchPolicy::fullLoadMode == B_FULL_LOAD_MODE ? problemK_ : curKL1, weightC0);
        DataCopyB(bGlobal, curNL1, curKL1, kOffset, offsetBL1, l1KPad);
#endif
    }

    __aicore__ inline void DataCopyB(AscendC::GlobalTensor<BType> bGlobal, uint64_t curNL1,
                                      uint64_t curKL1, uint64_t kOffset, uint64_t offsetBL1,
                                      uint64_t l1KPad)
    {
        constexpr uint64_t weightC0 = WeightPolicy::C0;
        constexpr uint64_t dataBlockBytes = 32UL;
        const uint64_t kAlign16 = Cmct::Gemm::Align(problemK_, BLOCK_CUBE);
        const uint64_t nAlign16 = Cmct::Gemm::Align(n_, BLOCK_CUBE);
        const uint64_t batchElements = transB ? Cmct::Gemm::Align(problemK_, weightC0) * nAlign16 :
                                                   Cmct::Gemm::Align(n_, weightC0) * kAlign16;
        const uint64_t batchBytes = CeilDiv(batchElements, WeightPolicy::ELEMENTS_PER_BYTE);

        AscendC::DataCopyExtParams copyParams;
        AscendC::DataCopyPadExtParams<uint8_t> padParams;
        uint64_t srcElementOffset = 0;
        if constexpr (transB) {
            const uint64_t copyN = Cmct::Gemm::Align(curNL1, BLOCK_CUBE);
            copyParams.blockCount = static_cast<uint32_t>(CeilDiv(curKL1, weightC0));
            copyParams.blockLen = static_cast<uint32_t>(
                CeilDiv(copyN * weightC0, WeightPolicy::ELEMENTS_PER_BYTE));
            copyParams.srcStride = static_cast<uint32_t>(
                CeilDiv((nAlign16 - copyN) * weightC0, WeightPolicy::ELEMENTS_PER_BYTE));
            copyParams.dstStride = 0;
            srcElementOffset = (kOffset / weightC0) * nAlign16 * weightC0 + tile_.nOffset * weightC0;
        } else {
            const uint64_t copyK = Cmct::Gemm::Align(curKL1, BLOCK_CUBE);
            // The destination pitch describes the allocated window, not the
            // current transfer. Segments must populate the same N1 slabs as
            // a single complete-K copy.
            copyParams.blockCount = static_cast<uint32_t>(Cmct::Gemm::Align(curNL1, weightC0) / weightC0);
            copyParams.blockLen = static_cast<uint32_t>(
                CeilDiv(copyK * weightC0, WeightPolicy::ELEMENTS_PER_BYTE));
            copyParams.srcStride = static_cast<uint32_t>(
                CeilDiv((kAlign16 - copyK) * weightC0, WeightPolicy::ELEMENTS_PER_BYTE));
            copyParams.dstStride = static_cast<uint32_t>(
                CeilDiv((l1KPad - copyK) * weightC0, WeightPolicy::ELEMENTS_PER_BYTE) / dataBlockBytes);
            srcElementOffset = (tile_.nOffset / weightC0) * kAlign16 * weightC0 + kOffset * weightC0;
        }
        auto srcBytes = bGlobal.template ReinterpretCast<uint8_t>();
        auto dstBytes = bL1Local_.template ReinterpretCast<uint8_t>();
        const uint64_t srcByteOffset = tile_.batchB * batchBytes +
            CeilDiv(srcElementOffset, WeightPolicy::ELEMENTS_PER_BYTE);
        const uint64_t dstByteOffset = offsetBL1;
        AscendC::DataCopyPad(dstBytes[dstByteOffset], srcBytes[srcByteOffset], copyParams, padParams);
    }

    __aicore__ inline void CopyX2ScaleInL1(const AscendC::GlobalTensor<X2ScaleType>& scaleGlobal,
                                           const AscendC::LocalTensor<uint64_t>& scaleL1Local, uint64_t curNL1,
                                           uint16_t scaleL1BufId, uint64_t groupIndex)
    {
        static_assert(AscendC::IsSameType<X2ScaleType, uint64_t>::value,
                      "X2 per-group FixPipe scale must be uint64_t");
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(scaleL1BufId);
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE
        const uint64_t fixpipeN = Cmct::Gemm::Align(curNL1, BLOCK_CUBE);
        if (fixpipeN != curNL1) {
            auto scaleWords = scaleL1Local.template ReinterpretCast<uint16_t>();
            AscendC::InitConstValueParams<uint16_t> initParams;
            initParams.repeatTimes = 1;
            initParams.blockNum = static_cast<uint16_t>(fixpipeN * sizeof(uint64_t) / 32UL);
            initParams.dstGap = 0;
            initParams.initValue = 0;
            AscendC::InitConstValue(scaleWords, initParams);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        const uint64_t gmOffset = (tile_.batchB * groupCount_ + groupIndex) * n_ + tile_.nOffset;
        AscendC::DataCopyExtParams scaleParam{
            1, static_cast<uint32_t>(curNL1 * sizeof(uint64_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint64_t> padParams{false, 0, 0, 0UL};
        AscendC::DataCopyPad(scaleL1Local, scaleGlobal[gmOffset], scaleParam, padParams);
#endif
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(scaleL1BufId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(scaleL1BufId);
    }

    __aicore__ inline void CopyX2ScaleWindowInL1(
        const AscendC::GlobalTensor<X2ScaleType>& scaleGlobal, uint64_t curNL1,
        uint64_t firstGroup, uint64_t actualGroupCount, uint16_t scaleL1BufId)
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(scaleL1BufId);
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE
        AscendC::LocalTensor<uint64_t> scaleL1Local =
            scaleL1Local_[l1BufferX2ScaleOffset_[scaleL1BufId] / sizeof(uint64_t)];
        if (scaleRowStride_ != curNL1) {
            auto scaleWords = scaleL1Local.template ReinterpretCast<uint16_t>();
            AscendC::InitConstValueParams<uint16_t> initParams;
            initParams.repeatTimes = 1;
            initParams.blockNum = static_cast<uint16_t>(
                actualGroupCount * scaleRowStride_ * sizeof(uint64_t) / 32UL);
            initParams.dstGap = 0;
            initParams.initValue = 0;
            AscendC::InitConstValue(scaleWords, initParams);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }

        const uint64_t gmOffset = (tile_.batchB * groupCount_ + firstGroup) * n_ + tile_.nOffset;
        const uint64_t scalePerBlock = 32UL / sizeof(uint64_t);
        const uint64_t paddedN = Cmct::Gemm::Align(curNL1, scalePerBlock);
        AscendC::DataCopyExtParams scaleParam;
        scaleParam.blockCount = static_cast<uint16_t>(actualGroupCount);
        scaleParam.blockLen = static_cast<uint32_t>(curNL1 * sizeof(uint64_t));
        scaleParam.srcStride = static_cast<uint32_t>((n_ - curNL1) * sizeof(uint64_t));
        scaleParam.dstStride = static_cast<uint32_t>(
            (scaleRowStride_ - paddedN) * sizeof(uint64_t) / 32UL);
        AscendC::DataCopyPadExtParams<uint64_t> padParams{
            true, 0, static_cast<uint8_t>(paddedN - curNL1), 0UL};
        AscendC::DataCopyPad(scaleL1Local, scaleGlobal[gmOffset], scaleParam, padParams);
#endif
        // Do not wait here. The first FixPipe consumer of this window waits for
        // MTE2_FIX, while MTE2 can continue issuing the next A/B/Scale window.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(scaleL1BufId);
    }

    __aicore__ inline void ReuseLastL1WindowOnCacheMiss(bool cacheValid)
    {
#if QBMM_X2_PERGROUP_TILE_PINGPONG
        if (cacheValid && enableMultiGroupL1_) {
            // A/B resident storage is shared by all window phases. When its
            // cache key changes, acquire the previous tile's LAST input credit
            // before overwriting it; a free alternate window is not a fence
            // for the old resident operand's outstanding MTE1 reads.
            --l1WindowPhase_;
        }
#endif
    }

    __aicore__ inline uint16_t GetInputL1BufferId(uint64_t windowIndex) const
    {
        return static_cast<uint16_t>((l1WindowPhase_ + windowIndex) & (l1BufNum_ - 1UL));
    }

    __aicore__ inline uint16_t GetScaleL1BufferId(uint64_t windowIndex) const
    {
        return static_cast<uint16_t>((l1WindowPhase_ + windowIndex) & 1UL);
    }

#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
    __aicore__ inline uint16_t GetInputSegmentBufferId(uint16_t inputL1BufId) const
    {
        return inputSegmentBufferCount_ == 1U ? 0U :
            static_cast<uint16_t>(inputL1BufId & 1U);
    }

    __aicore__ inline uint16_t GetInputSegmentEventId(uint16_t segmentBufferId,
                                                       uint64_t segmentIndex) const
    {
        return static_cast<uint16_t>(X2PG_PC_INPUT_SEGMENT_FLAG_0 +
            segmentBufferId * X2PG_PC_INPUT_SEGMENT_PHASES +
            (segmentIndex & 1UL));
    }

    __aicore__ inline void CopyInputsInL1Segment(AscendC::GlobalTensor<AType> aGlobal,
                                                 AscendC::GlobalTensor<BType> bGlobal,
                                                 uint64_t curML1, uint64_t curNL1,
                                                 uint64_t windowKOffset, uint64_t actualWindowK,
                                                 uint64_t segmentKOffset, uint64_t segmentIndex,
                                                 uint16_t inputL1BufId)
    {
        const uint16_t segmentBufferId = GetInputSegmentBufferId(inputL1BufId);
        const uint16_t eventId = GetInputSegmentEventId(segmentBufferId, segmentIndex);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(eventId);
        const uint64_t curKL1 = Cmct::Gemm::Min(inputSegmentK_, actualWindowK - segmentKOffset);
        const uint64_t absoluteKOffset = windowKOffset + segmentKOffset;
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A
        if constexpr (DispatchPolicy::fullLoadMode != A_FULL_LOAD_MODE) {
            const uint64_t mAlign = Cmct::Gemm::CeilAlign(curML1, BLOCK_CUBE);
            const uint64_t offsetA = tile_.batchA * m_ * problemK_ +
                                     tile_.mOffset * problemK_ + absoluteKOffset;
            const uint64_t offsetAL1 =
                l1BufferAOffset_[inputL1BufId] + segmentKOffset * mAlign;
            DataCopyA(aGlobal, curML1, curKL1, offsetA, offsetAL1);
        } else if (!aFullLoadReady_) {
            const uint64_t mAlign = Cmct::Gemm::CeilAlign(curML1, BLOCK_CUBE);
            const uint64_t offsetA = tile_.batchA * m_ * problemK_ +
                                     tile_.mOffset * problemK_ + absoluteKOffset;
            const uint64_t offsetAL1 = l1BufferAOffset_[0] + absoluteKOffset * mAlign;
            DataCopyA(aGlobal, curML1, curKL1, offsetA, offsetAL1);
        }
#endif
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B
        const uint64_t kOffsetStride = transB ? Cmct::Gemm::Align(curNL1, BLOCK_CUBE) : WeightPolicy::C0;
        if constexpr (DispatchPolicy::fullLoadMode != B_FULL_LOAD_MODE) {
            const uint64_t offsetBL1 =
                l1BufferBOffset_[inputL1BufId] + WeightBytes(segmentKOffset * kOffsetStride);
            DataCopyB(bGlobal, curNL1, curKL1, absoluteKOffset, offsetBL1,
                      Cmct::Gemm::Align(actualWindowK, WeightPolicy::C0));
        } else if (!bFullLoadReady_) {
            const uint64_t offsetBL1 =
                l1BufferBOffset_[0] + WeightBytes(absoluteKOffset * kOffsetStride);
            DataCopyB(bGlobal, curNL1, curKL1, absoluteKOffset, offsetBL1,
                      Cmct::Gemm::Align(problemK_, WeightPolicy::C0));
        }
#endif
        // One marker publishes both operands. The resident L1 window remains
        // protected independently by inputL1BufId until its final group ends.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(eventId);
    }

    __aicore__ inline void WaitInputsInL1Ready(AscendC::GlobalTensor<AType> aGlobal,
                                               AscendC::GlobalTensor<BType> bGlobal,
                                               uint64_t curML1, uint64_t curNL1,
                                               uint64_t requiredKEnd,
                                               uint16_t inputL1BufId)
    {
        const uint16_t segmentBufferId = GetInputSegmentBufferId(inputL1BufId);
        while (requiredKEnd > inputReadyK_[segmentBufferId]) {
            const uint64_t currentEnd = Cmct::Gemm::Min(
                inputReadyK_[segmentBufferId] + inputSegmentK_,
                inputWindowK_[segmentBufferId]);
            const uint16_t eventId = GetInputSegmentEventId(
                segmentBufferId, inputSegmentIndex_[segmentBufferId]);
            if (currentEnd < inputWindowK_[segmentBufferId]) {
                // Publish the next segment before consuming the current one.
                // MTE1/MMAD need only the current A/B marker, not complete K.
                CopyInputsInL1Segment(
                    aGlobal, bGlobal, curML1, curNL1,
                    inputWindowBaseK_[segmentBufferId], inputWindowK_[segmentBufferId],
                    currentEnd, inputSegmentIndex_[segmentBufferId] + 1UL,
                    inputL1BufId);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(eventId);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(eventId);
            inputReadyK_[segmentBufferId] = currentEnd;
            ++inputSegmentIndex_[segmentBufferId];
        }
    }
#endif

    __aicore__ inline void PrepareL1Window(AscendC::GlobalTensor<AType> aGlobal,
                                           AscendC::GlobalTensor<BType> bGlobal,
                                           AscendC::GlobalTensor<X2ScaleType> scaleGlobal,
                                           uint64_t windowIndex, uint64_t curML1, uint64_t curNL1)
    {
        const uint64_t windowKOffset = windowIndex * l1WindowK_;
        const uint64_t actualWindowK = Cmct::Gemm::Min(l1WindowK_, problemK_ - windowKOffset);
        const uint64_t firstGroup = windowIndex * groupsPerL1Window_;
        const uint64_t actualGroupCount = Cmct::Gemm::Min(groupsPerL1Window_, groupCount_ - firstGroup);
        const uint16_t inputL1BufId = GetInputL1BufferId(windowIndex);
        const uint16_t scaleL1BufId = GetScaleL1BufferId(windowIndex);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(inputL1BufId);
        groupKOffset_ = windowKOffset;
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
        if (enableSegmentedInputs_) {
            const uint16_t segmentBufferId = GetInputSegmentBufferId(inputL1BufId);
            inputWindowBaseK_[segmentBufferId] = windowKOffset;
            inputWindowK_[segmentBufferId] = actualWindowK;
            inputReadyK_[segmentBufferId] = 0UL;
            inputSegmentIndex_[segmentBufferId] = 0UL;
            // A/B segment 0 is deliberately issued before the merged Scale.
            CopyInputsInL1Segment(aGlobal, bGlobal, curML1, curNL1,
                                  windowKOffset, actualWindowK, 0UL, 0UL,
                                  inputL1BufId);
        } else
#endif
        {
            CopyAInL1(aGlobal, curML1, actualWindowK, 0UL, inputL1BufId);
            CopyBInL1(bGlobal, curNL1, actualWindowK, 0UL, inputL1BufId);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(inputL1BufId);
        }
        // Window-coupled Scale follows this window's A/B. All-group Scale is
        // deferred until the next A/B window has been published, so it cannot
        // block the next B prefetch on PIPE_MTE2.
        if (!loadAllScales_) {
            CopyX2ScaleWindowInL1(scaleGlobal, curNL1, firstGroup, actualGroupCount, scaleL1BufId);
        }
    }

    __aicore__ inline uint64_t GetMte1PipelineStepK(uint64_t totalK) const
    {
        uint64_t stepK = baseK_;
#if QBMM_X2_PERGROUP_MTE1_MMAD_PIPELINE && QBMM_X2_PERGROUP_MTE1_SPLIT_SINGLE_BLOCK && \
    QBMM_X2_PERGROUP_PROFILE_AIC_MTE1 && QBMM_X2_PERGROUP_PROFILE_AIC_MMAD
        if (totalK == baseK_ && baseK_ >= 256UL && (baseK_ & 1UL) == 0UL) {
            const uint64_t halfK = baseK_ >> 1;
            if (halfK % C0_SIZE == 0UL && halfK % WeightPolicy::C0 == 0UL) {
                stepK = halfK;
            }
        }
#endif
        return stepK;
    }

    __aicore__ inline void LoadL0Tile(uint64_t curML1, uint64_t curNL1,
                                      uint64_t aL1KStride, uint64_t bL1KStride,
                                      uint64_t offsetAL1, uint64_t offsetBL1,
                                      uint64_t curKL0, uint64_t l0KOffset,
                                      uint8_t l0BufferId)
    {
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Event_[l0BufferId]);
        CopyInL0A(GetA2(l0BufferId), aL1Local_[offsetAL1], curML1,
                  aL1KStride, curKL0, l0KOffset);
        CopyInL0B(GetB2(l0BufferId), GetB1(offsetBL1), curNL1,
                  bL1KStride, curKL0, l0KOffset);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Event_[l0BufferId]);
    }

    __aicore__ inline void IterateGroupInL1Window(AscendC::GlobalTensor<AType> aGlobal,
                                                  AscendC::GlobalTensor<BType> bGlobal,
                                                  MmadParams& mmParams, uint64_t curML1,
                                                  uint64_t curNL1, uint64_t groupK,
                                                  uint64_t windowIndex, uint64_t localGroup,
                                                  uint16_t inputL1BufId, uint64_t l0cOffset,
                                                  uint8_t l0cBufferId)
    {
        const uint64_t windowKOffset = windowIndex * l1WindowK_;
        const uint64_t actualWindowK = Cmct::Gemm::Min(l1WindowK_, problemK_ - windowKOffset);
        const uint64_t localKOffset = localGroup * groupSizeK_;
        const uint64_t absoluteKOffset = windowKOffset + localKOffset;
        const uint64_t mAlign = Cmct::Gemm::CeilAlign(curML1, BLOCK_CUBE);
        uint64_t offsetAL1 = l1BufferAOffset_[inputL1BufId] + localKOffset * mAlign;
        if constexpr (DispatchPolicy::fullLoadMode == A_FULL_LOAD_MODE) {
            offsetAL1 = l1BufferAOffset_[0] + absoluteKOffset * mAlign;
        }

        uint64_t offsetBL1 = l1BufferBOffset_[inputL1BufId];
        if constexpr (transB) {
            const uint64_t nAlign = Cmct::Gemm::CeilAlign(curNL1, BLOCK_CUBE);
            offsetBL1 += WeightBytes(localKOffset * nAlign);
            if constexpr (DispatchPolicy::fullLoadMode == B_FULL_LOAD_MODE) {
                offsetBL1 = l1BufferBOffset_[0] + WeightBytes(absoluteKOffset * nAlign);
            }
        } else {
            offsetBL1 += WeightBytes(localKOffset * WeightPolicy::C0);
            if constexpr (DispatchPolicy::fullLoadMode == B_FULL_LOAD_MODE) {
                offsetBL1 = l1BufferBOffset_[0] + WeightBytes(absoluteKOffset * WeightPolicy::C0);
            }
        }

        uint64_t bL1KStride = DispatchPolicy::fullLoadMode == B_FULL_LOAD_MODE && !transB ?
            Cmct::Gemm::Align(problemK_, WeightPolicy::TRANSPOSE_STEP * BLOCK_CUBE) : actualWindowK;
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
        if (enableSegmentedInputs_ && !transB) {
            bL1KStride = Cmct::Gemm::Align(actualWindowK, WeightPolicy::C0);
        }
#endif
        const uint64_t l0StepK = GetMte1PipelineStepK(groupK);
        const uint64_t kL0Iter = Cmct::Gemm::CeilDiv(groupK, l0StepK);
#if QBMM_X2_PERGROUP_MTE1_MMAD_PIPELINE
        uint64_t currentKL0 = Cmct::Gemm::Min(l0StepK, groupK);
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
        if (enableSegmentedInputs_) {
            WaitInputsInL1Ready(aGlobal, bGlobal, curML1, curNL1,
                                localKOffset + currentKL0, inputL1BufId);
        }
#endif
        uint8_t currentL0BufferId = static_cast<uint8_t>(l0PingPong_ & 1UL);
        LoadL0Tile(curML1, curNL1,
                   DispatchPolicy::fullLoadMode == A_FULL_LOAD_MODE ? problemK_ : actualWindowK,
                   bL1KStride, offsetAL1, offsetBL1, currentKL0, 0UL,
                   currentL0BufferId);
        ++l0PingPong_;

        for (uint64_t iter1 = 0UL; iter1 < kL0Iter; ++iter1) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Event_[currentL0BufferId]);
            uint8_t nextL0BufferId = 0U;
            uint64_t nextKOffset = 0UL;
            uint64_t nextKL0 = 0UL;
            if (iter1 + 1UL < kL0Iter) {
                nextKOffset = (iter1 + 1UL) * l0StepK;
                nextKL0 = Cmct::Gemm::Min(l0StepK, groupK - nextKOffset);
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
                if (enableSegmentedInputs_) {
                    WaitInputsInL1Ready(aGlobal, bGlobal, curML1, curNL1,
                                        localKOffset + nextKOffset + nextKL0,
                                        inputL1BufId);
                }
#endif
                nextL0BufferId = static_cast<uint8_t>(l0PingPong_ & 1UL);
                LoadL0Tile(curML1, curNL1,
                           DispatchPolicy::fullLoadMode == A_FULL_LOAD_MODE ? problemK_ : actualWindowK,
                           bL1KStride, offsetAL1, offsetBL1, nextKL0, nextKOffset,
                           nextL0BufferId);
                ++l0PingPong_;
            }
            if (iter1 == 0UL) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(
                    X2PG_PC_L0C_BUFFER_FLAG_0 + l0cBufferId);
            }
            mmParams.k = currentKL0;
            mmParams.unitFlag = 0U;
            mmParams.cmatrixInitVal = iter1 == 0UL;
            Mmad(mmParams, l0cOffset, currentL0BufferId);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Event_[currentL0BufferId]);
            currentL0BufferId = nextL0BufferId;
            currentKL0 = nextKL0;
        }
#else
        for (uint64_t iter1 = 0UL; iter1 < kL0Iter; ++iter1) {
            const uint64_t l0KOffset = iter1 * l0StepK;
            const uint64_t curKL0 = Cmct::Gemm::Min(l0StepK, groupK - l0KOffset);
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
            if (enableSegmentedInputs_) {
                WaitInputsInL1Ready(aGlobal, bGlobal, curML1, curNL1,
                                    localKOffset + l0KOffset + curKL0,
                                    inputL1BufId);
            }
#endif
            const uint8_t l0BufferId = static_cast<uint8_t>(l0PingPong_ & 1UL);
            LoadL0Tile(curML1, curNL1,
                       DispatchPolicy::fullLoadMode == A_FULL_LOAD_MODE ? problemK_ : actualWindowK,
                       bL1KStride, offsetAL1, offsetBL1, curKL0, l0KOffset, l0BufferId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Event_[l0BufferId]);
            if (iter1 == 0UL) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(
                    X2PG_PC_L0C_BUFFER_FLAG_0 + l0cBufferId);
            }
            mmParams.k = curKL0;
            mmParams.unitFlag = 0U;
            mmParams.cmatrixInitVal = iter1 == 0UL;
            Mmad(mmParams, l0cOffset, l0BufferId);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Event_[l0BufferId]);
            ++l0PingPong_;
        }
#endif
    }

    __aicore__ inline void ComputeGroupInL1Window(AscendC::GlobalTensor<AType> aGlobal,
                                                   AscendC::GlobalTensor<BType> bGlobal,
                                                   AscendC::GlobalTensor<X2ScaleType> scaleGlobal,
                                                   const QbmmX2PerGroupTile& tile,
                                                   uint64_t groupIndex, uint64_t groupK,
                                                   GroupContext& context)
    {
        const uint64_t windowIndex = groupIndex / groupsPerL1Window_;
        const uint64_t localGroup = groupIndex % groupsPerL1Window_;
        const uint64_t firstGroup = windowIndex * groupsPerL1Window_;
        const uint64_t actualGroupCount = Cmct::Gemm::Min(groupsPerL1Window_, groupCount_ - firstGroup);
        const uint16_t inputL1BufId = GetInputL1BufferId(windowIndex);
        if (!loadAllScales_) {
            context.scaleL1BufferId = static_cast<uint8_t>(GetScaleL1BufferId(windowIndex));
            context.scaleRowOffset = localGroup * scaleRowStride_;
            context.waitScaleReady = localGroup == 0UL;
            context.releaseScale = localGroup + 1UL == actualGroupCount;
        }

        if (groupIndex == 0UL) {
            PrepareL1Window(aGlobal, bGlobal, scaleGlobal, 0UL, tile.actualM, tile.actualN);
        }
        if (localGroup == 0UL) {
            const uint64_t nextWindowIndex = windowIndex + 1UL;
            if (nextWindowIndex * groupsPerL1Window_ < groupCount_) {
                // Publish the next ping/pong window before waiting for the
                // current one, so its GM->L1 traffic overlaps current MTE1/MMAD.
                PrepareL1Window(aGlobal, bGlobal, scaleGlobal, nextWindowIndex,
                                tile.actualM, tile.actualN);
            }
            if (loadAllScales_ && groupIndex == 0UL) {
                // Current and next A/B windows have already been issued. Put
                // the merged Scale behind them, where it can overlap MMAD of
                // group 0 instead of delaying the next B window.
                CopyX2ScaleWindowInL1(scaleGlobal, tile.actualN, 0UL, groupCount_,
                                      context.scaleL1BufferId);
            }
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
            if (!enableSegmentedInputs_)
#endif
            {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(inputL1BufId);
            }
        }

        AscendC::MmadParams mmParams;
        mmParams.m = tile.actualM;
        mmParams.n = tile.actualN;
        mmParams.disableGemv = true;
        IterateGroupInL1Window(aGlobal, bGlobal, mmParams, tile.actualM, tile.actualN, groupK,
                               windowIndex, localGroup, inputL1BufId, context.l0cOffset,
                               context.l0cBufferId);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(
            X2PG_PC_L0C_BUFFER_FLAG_0 + context.l0cBufferId);
        if (localGroup + 1UL == actualGroupCount) {
            // A/B and Scale have independent lifetimes. MTE1 returns each
            // input window after its last local group; FixPipe keeps the
            // all-group Scale buffer until the tile's final group.
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(inputL1BufId);
        }
    }

    __aicore__ inline void CopyInL0A(const AscendC::LocalTensor<AType>& l0aLocal,
                                     const AscendC::LocalTensor<AType>& al1Local, uint64_t curML1, uint64_t curKL1,
                                     uint64_t curKL0, uint64_t l0KOffset)
    {
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE1
        AscendC::LoadData2DParamsV2 loadDataParams;
        uint64_t m1 = Cmct::Gemm::CeilDiv(curML1, AscendC::BLOCK_CUBE);
        if constexpr (!transA) {
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = Cmct::Gemm::CeilDiv(l0KOffset, C0_SIZE);
            loadDataParams.mStep = m1;
            loadDataParams.kStep = Cmct::Gemm::CeilDiv(curKL0, C0_SIZE);
            loadDataParams.srcStride = loadDataParams.mStep;
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
        } else {
            loadDataParams.mStartPosition = Cmct::Gemm::CeilDiv(l0KOffset, AscendC::BLOCK_CUBE);
            loadDataParams.kStartPosition = 0;
            if ((m1 & 1) == 0) {
                loadDataParams.mStep = Cmct::Gemm::CeilAlign(Cmct::Gemm::CeilDiv(curKL0, AscendC::BLOCK_CUBE),
                                                             X2PG_PC_L0_TRANS_ALIGN);
            } else {
                loadDataParams.mStep = B8_MIN_STEP;
            }
            loadDataParams.kStep = Cmct::Gemm::CeilDiv(curML1, C0_SIZE);
            loadDataParams.srcStride = Cmct::Gemm::CeilDiv(curKL1, AscendC::BLOCK_CUBE);
            loadDataParams.dstStride = m1;
            loadDataParams.ifTranspose = true;
        }
        AscendC::LoadData(l0aLocal, al1Local, loadDataParams);
        if constexpr (transA) {
            if ((m1 & 1) != 0) {
                PipeBarrier<PIPE_MTE1>();
                uint64_t loadTimes = Cmct::Gemm::CeilDiv(Cmct::Gemm::CeilDiv(curKL0, BLOCK_CUBE), B8_MIN_STEP);
                for (uint16_t i = 1; i < loadTimes; i++) {
                    loadDataParams.mStartPosition = B8_MIN_STEP * i + Cmct::Gemm::CeilDiv(l0KOffset, BLOCK_CUBE);
                    AscendC::LoadData(l0aLocal[i * m1 * BLOCK_CUBE * C0_SIZE], al1Local, loadDataParams);
                    PipeBarrier<PIPE_MTE1>();
                }
            }
        }
#endif
    }

    __aicore__ inline void CopyInL0B(const AscendC::LocalTensor<BType>& l0bLocal,
                                     const AscendC::LocalTensor<BType>& bl1Local, uint64_t curNL1, uint64_t curKL1,
                                     uint64_t curKL0, uint64_t l0KOffset)
    {
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE1
        AscendC::LoadData2DParamsV2 loadDataParams;
        constexpr uint64_t bC0 = WeightPolicy::C0;
        uint64_t n1 = Cmct::Gemm::CeilDiv(curNL1, AscendC::BLOCK_CUBE);
        if constexpr (transB) {
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = Cmct::Gemm::CeilDiv(l0KOffset, bC0);
            loadDataParams.mStep = n1;
            loadDataParams.kStep = Cmct::Gemm::CeilDiv(curKL0, bC0);
            loadDataParams.srcStride = loadDataParams.mStep;
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
        } else {
            loadDataParams.mStartPosition = Cmct::Gemm::CeilDiv(l0KOffset, AscendC::BLOCK_CUBE);
            loadDataParams.kStartPosition = 0;
            if (n1 % WeightPolicy::TRANSPOSE_STEP == 0) {
                loadDataParams.mStep = Cmct::Gemm::CeilAlign(Cmct::Gemm::CeilDiv(curKL0, AscendC::BLOCK_CUBE),
                                                             WeightPolicy::TRANSPOSE_STEP);
            } else {
                loadDataParams.mStep = WeightPolicy::TRANSPOSE_STEP;
            }
            loadDataParams.kStep = Cmct::Gemm::CeilDiv(curNL1, bC0);
            loadDataParams.srcStride = Cmct::Gemm::CeilDiv(curKL1, AscendC::BLOCK_CUBE);
            loadDataParams.dstStride = n1;
            loadDataParams.ifTranspose = true;
        }
        AscendC::LoadData(l0bLocal, bl1Local, loadDataParams);
        if constexpr (!transB) {
            if (n1 % WeightPolicy::TRANSPOSE_STEP != 0) {
                PipeBarrier<PIPE_MTE1>();
                uint64_t loadTimes = Cmct::Gemm::CeilDiv(Cmct::Gemm::CeilDiv(curKL0, BLOCK_CUBE),
                                                         WeightPolicy::TRANSPOSE_STEP);
                for (uint16_t i = 1; i < loadTimes; i++) {
                    loadDataParams.mStartPosition = WeightPolicy::TRANSPOSE_STEP * i +
                                                    Cmct::Gemm::CeilDiv(l0KOffset, BLOCK_CUBE);
                    AscendC::LoadData(l0bLocal[i * n1 * AscendC::BLOCK_CUBE * bC0], bl1Local, loadDataParams);
                    PipeBarrier<PIPE_MTE1>();
                }
            }
        }
#endif
    }

    __aicore__ inline AscendC::LocalTensor<BType> GetB1(uint64_t byteOffset)
    {
        return bL1Local_[byteOffset * WeightPolicy::ELEMENTS_PER_BYTE];
    }

    __aicore__ inline AscendC::LocalTensor<AType> GetA2(uint8_t bufferId)
    {
        return l0aLocal_[static_cast<uint64_t>(bufferId) * HALF_L0A_ELEMENTS];
    }

    __aicore__ inline AscendC::LocalTensor<BType> GetB2(uint8_t bufferId)
    {
        // INT4 offsets count logical elements; use L0B's own byte capacity.
        return l0bLocal_[static_cast<uint64_t>(bufferId) * HALF_L0B_ELEMENTS];
    }

    __aicore__ inline void Mmad(AscendC::MmadParams& mmadParams, uint64_t l0cOffset, uint8_t l0BufferId)
    {
#if QBMM_X2_PERGROUP_PROFILE_AIC_MMAD
        mmadParams.cmatrixSource = false;
        AscendC::Mmad(c1Local_[l0cOffset], GetA2(l0BufferId), GetB2(l0BufferId), mmadParams);
#endif
    }

    __aicore__ inline void Iterate(MmadParams& mmadParams, uint64_t curML1, uint64_t curNL1, uint64_t curOuterKL1,
                                   uint64_t curInnerKL1, uint64_t l1Iter, uint16_t aL1BufId, uint16_t bL1BufId,
                                   uint64_t l0cOffset, uint8_t l0cBufferId)
    {
        uint64_t offsetAL1 = 0;
        if constexpr (DispatchPolicy::fullLoadMode != A_FULL_LOAD_MODE) {
            uint64_t kBL1Multiple = kAL1_ >= kBL1_ ?
                                        (l1Iter % (kAL1_ / kBL1_)) * kBL1_ *
                                            (transA ? C0_SIZE : Cmct::Gemm::CeilAlign(curML1, BLOCK_CUBE)) :
                                        0;
            offsetAL1 = l1BufferAOffset_[aL1BufId] + kBL1Multiple;
        } else {
            offsetAL1 = l1BufferAOffset_[0] +
                        (groupKOffset_ + l1Iter * kL1_) *
                            Cmct::Gemm::CeilAlign(curML1, transA ? C0_SIZE : BLOCK_CUBE);
        }
        uint64_t offsetBL1 = l1BufferBOffset_[bL1BufId];
        if constexpr (DispatchPolicy::fullLoadMode == B_FULL_LOAD_MODE) {
            if constexpr (transB) {
                offsetBL1 = l1BufferBOffset_[0] +
                            WeightBytes((groupKOffset_ + l1Iter * kL1_) *
                                        Cmct::Gemm::CeilAlign(curNL1, BLOCK_CUBE));
            } else {
                offsetBL1 = l1BufferBOffset_[0] +
                            WeightBytes((groupKOffset_ + l1Iter * kL1_) * WeightPolicy::C0);
            }
        } else if constexpr (DispatchPolicy::fullLoadMode == 0) {
            uint64_t kAL1Multiple = kBL1_ >= kAL1_ ?
                                        (l1Iter % (kBL1_ / kAL1_)) * kAL1_ *
                                            (transB ? Cmct::Gemm::CeilAlign(curNL1, BLOCK_CUBE) : WeightPolicy::C0) :
                                        0;
            offsetBL1 += WeightBytes(kAL1Multiple);
        }
        const uint64_t aL1KStride = kAL1_ >= kBL1_ ? curOuterKL1 : curInnerKL1;
        uint64_t bL1KStride = kBL1_ >= kAL1_ ? curOuterKL1 : curInnerKL1;
        if constexpr (DispatchPolicy::fullLoadMode == B_FULL_LOAD_MODE && !transB) {
            bL1KStride = Cmct::Gemm::Align(problemK_, WeightPolicy::TRANSPOSE_STEP * BLOCK_CUBE);
        }
        const uint64_t l0StepK = GetMte1PipelineStepK(curInnerKL1);
        const uint64_t kL0Iter = Cmct::Gemm::CeilDiv(curInnerKL1, l0StepK);
#if QBMM_X2_PERGROUP_MTE1_MMAD_PIPELINE
        uint64_t currentKL0 = Cmct::Gemm::Min(l0StepK, curInnerKL1);
        uint8_t currentL0BufferId = static_cast<uint8_t>(l0PingPong_ & 1UL);
        LoadL0Tile(curML1, curNL1, aL1KStride, bL1KStride,
                   offsetAL1, offsetBL1, currentKL0, 0UL, currentL0BufferId);
        ++l0PingPong_;

        for (uint64_t iter1 = 0UL; iter1 < kL0Iter; ++iter1) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Event_[currentL0BufferId]);
            uint8_t nextL0BufferId = 0U;
            uint64_t nextKL0 = 0UL;
            if (iter1 + 1UL < kL0Iter) {
                const uint64_t nextKOffset = (iter1 + 1UL) * l0StepK;
                nextKL0 = Cmct::Gemm::Min(l0StepK, curInnerKL1 - nextKOffset);
                nextL0BufferId = static_cast<uint8_t>(l0PingPong_ & 1UL);
                LoadL0Tile(curML1, curNL1, aL1KStride, bL1KStride,
                           offsetAL1, offsetBL1, nextKL0, nextKOffset,
                           nextL0BufferId);
                ++l0PingPong_;
            }
            if (l1Iter == 0UL && iter1 == 0UL) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(
                    X2PG_PC_L0C_BUFFER_FLAG_0 + l0cBufferId);
            }
            mmadParams.k = currentKL0;
            mmadParams.unitFlag = 0U;
            mmadParams.cmatrixInitVal = (l1Iter == 0UL && iter1 == 0UL);
            Mmad(mmadParams, l0cOffset, currentL0BufferId);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Event_[currentL0BufferId]);
            currentL0BufferId = nextL0BufferId;
            currentKL0 = nextKL0;
        }
#else
        for (uint64_t iter1 = 0UL; iter1 < kL0Iter; ++iter1) {
            const uint64_t l0KOffset = iter1 * l0StepK;
            const uint64_t curKL0 = Cmct::Gemm::Min(l0StepK, curInnerKL1 - l0KOffset);
            const uint8_t l0BufferId = static_cast<uint8_t>(l0PingPong_ & 1UL);
            LoadL0Tile(curML1, curNL1, aL1KStride, bL1KStride,
                       offsetAL1, offsetBL1, curKL0, l0KOffset, l0BufferId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Event_[l0BufferId]);
            if (l1Iter == 0UL && iter1 == 0UL) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(
                    X2PG_PC_L0C_BUFFER_FLAG_0 + l0cBufferId);
            }
            mmadParams.k = curKL0;
            mmadParams.unitFlag = 0U;
            mmadParams.cmatrixInitVal = (l1Iter == 0UL && iter1 == 0UL);
            Mmad(mmadParams, l0cOffset, l0BufferId);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Event_[l0BufferId]);
            ++l0PingPong_;
        }
#endif
    }

    __aicore__ inline void CopyFixpipeScalar(const AscendC::GlobalTensor<CType>& cGlobal,
                                             AscendC::LocalTensor<L0CType>& c1Local, MmadParams& mmadParams,
                                             uint64_t& scalarX2Scale)
    {
        AscendC::FixpipeParamsC310 intriParams;
        intriParams.nSize = mmadParams.n;
        intriParams.mSize = mmadParams.m;
        intriParams.dstStride = n_;
        intriParams.srcStride = Cmct::Gemm::Align(mmadParams.m, AscendC::BLOCK_CUBE);
        if constexpr (AscendC::IsSameType<L0CType, int32_t>::value) {
            if constexpr (AscendC::IsSameType<CType, int8_t>::value) {
                intriParams.quantPre = QuantMode_t::REQ8;
            } else if constexpr (AscendC::IsSameType<CType, half>::value) {
                intriParams.quantPre = QuantMode_t::DEQF16;
            } else if constexpr (AscendC::IsSameType<CType, bfloat16_t>::value) {
                intriParams.quantPre = QuantMode_t::QS322BF16_PRE;
            } else {
                intriParams.quantPre = QuantMode_t::NoQuant;
            }
        } else {
            if constexpr (AscendC::IsSameType<CType, float>::value) {
                intriParams.quantPre = QuantMode_t::QF322F32_PRE;
            } else if constexpr (AscendC::IsSameType<CType, half>::value) {
                intriParams.quantPre = QuantMode_t::QF322F16_PRE;
            } else if constexpr (AscendC::IsSameType<CType, bfloat16_t>::value) {
                intriParams.quantPre = QuantMode_t::QF322BF16_PRE;
            } else if constexpr (AscendC::IsSameType<CType, fp8_e4m3fn_t>::value) {
                intriParams.quantPre = QuantMode_t::QF322FP8_PRE;
            } else if constexpr (AscendC::IsSameType<CType, hifloat8_t>::value) {
                intriParams.quantPre = QuantMode_t::QF322HIF8_PRE;
            }
        }
        intriParams.deqScalar = scalarX2Scale;
        intriParams.unitFlag = FINAL_ACCUMULATION;
        intriParams.params = {1, 1, 1};
        AscendC::Fixpipe(cGlobal, c1Local, intriParams);
    }

    __aicore__ inline void CopyFixpipeTensor(const QbmmX2PerGroupOutputTensor& groupOutput,
                                             AscendC::LocalTensor<L0CType>& c1Local, MmadParams& mmaParams,
                                             const AscendC::LocalTensor<uint64_t>& tensorX2Scale,
                                             uint64_t sourceMStride, uint8_t slot,
                                             bool acquireRingCredit, bool publishRingReady)
    {
        if (acquireRingCredit) {
            QbmmX2PerGroupWaitCvFlag<QBMM_X2_PERGROUP_RING_VECTOR_PIPE, PIPE_FIX>(
                QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
        }
#if QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> intriParams;
        intriParams.nSize = Cmct::Gemm::Align(mmaParams.n, BLOCK_CUBE);
        intriParams.dstStride = intriParams.nSize;
        // MC62 is 1:1 coupled: the full M tile is written to one UB slot.
        intriParams.dualDstCtl = 0;
        intriParams.subBlockId = false;
        intriParams.mSize = mmaParams.m;
        intriParams.srcStride = sourceMStride;
        intriParams.quantPre = QuantMode_t::VDEQF16;
        // C1 ownership is carried only by explicit M_FIX/FIX_M events.
        intriParams.unitFlag = 0U;
        intriParams.params = {1, 1, 1};
        AscendC::Fixpipe<half, int32_t, QBMM_X2_PERGROUP_ROW_MAJOR_UB>(
            groupOutput, c1Local, tensorX2Scale, intriParams);
#endif
        if (publishRingReady) {
            QbmmX2PerGroupSetCvFlag<PIPE_FIX, QBMM_X2_PERGROUP_RING_VECTOR_PIPE>(
                QBMM_X2_PERGROUP_CUBE2VEC_FLAG + slot);
        }
    }
    __aicore__ inline void IterateAL1BL1(AscendC::GlobalTensor<AType> aGlobal, AscendC::GlobalTensor<BType> bGlobal,
                                         MmadParams& mmadParams, uint64_t curML1,
                                         uint64_t curNL1, uint64_t l0cOffset,
                                         uint8_t l0cBufferId)
    {
        for (uint64_t kAIter = 0; kAIter < kAL1Iter_; ++kAIter) {
            uint64_t curKAL1 = kAIter == kAL1Iter_ - 1 ? k_ - kAIter * kAL1_ : kAL1_;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0 + aPingPongID_);
            CopyAInL1(aGlobal, curML1, curKAL1, kAIter, aPingPongID_);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_0 + aPingPongID_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_0 + aPingPongID_);
            uint64_t kBL1Iter = Cmct::Gemm::CeilDiv(curKAL1, kBL1_);
            for (uint64_t kBIter = 0; kBIter < kBL1Iter; ++kBIter) {
                uint64_t curKBL1 = kAIter == kAL1Iter_ - 1 && kBIter == kBL1Iter - 1 ?
                                       k_ - kAIter * kAL1_ - kBIter * kBL1_ :
                                       kBL1_;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2 + bPingPongID_);
                CopyBInL1(bGlobal, curNL1, curKBL1, abL1LoopCnt_, bPingPongID_);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_2 + bPingPongID_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_2 + bPingPongID_);
                Iterate(mmadParams, curML1, curNL1, curKAL1, curKBL1, abL1LoopCnt_, aPingPongID_, bPingPongID_,
                        l0cOffset, l0cBufferId);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2 + bPingPongID_);
                bPingPongID_ = bPingPongID_ ^ 1;
                abL1LoopCnt_++;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0 + aPingPongID_);
            aPingPongID_ = aPingPongID_ ^ 1;
        }
        abL1LoopCnt_ = 0;
    }

    __aicore__ inline void IterateBL1AL1(AscendC::GlobalTensor<AType> aGlobal, AscendC::GlobalTensor<BType> bGlobal,
                                         MmadParams& mmadParams, uint64_t curML1,
                                         uint64_t curNL1, uint64_t l0cOffset,
                                         uint8_t l0cBufferId)
    {
        for (uint64_t kBIter = 0; kBIter < kBL1Iter_; ++kBIter) {
            uint64_t curKBL1 = kBIter == kBL1Iter_ - 1 ? k_ - kBIter * kBL1_ : kBL1_;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0 + bPingPongID_);
            CopyBInL1(bGlobal, curNL1, curKBL1, kBIter, bPingPongID_);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_0 + bPingPongID_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_0 + bPingPongID_);
            uint64_t kAL1Iter = Cmct::Gemm::CeilDiv(curKBL1, kAL1_);
            for (uint64_t kAIter = 0; kAIter < kAL1Iter; ++kAIter) {
                uint64_t curKAL1 = kBIter == kBL1Iter_ - 1 && kAIter == kAL1Iter - 1 ?
                                       k_ - kBIter * kBL1_ - kAIter * kAL1_ :
                                       kAL1_;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2 + aPingPongID_);
                CopyAInL1(aGlobal, curML1, curKAL1, abL1LoopCnt_, aPingPongID_);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_2 + aPingPongID_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_2 + aPingPongID_);
                Iterate(mmadParams, curML1, curNL1, curKBL1, curKAL1, abL1LoopCnt_, aPingPongID_, bPingPongID_,
                        l0cOffset, l0cBufferId);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2 + aPingPongID_);
                aPingPongID_ = aPingPongID_ ^ 1;
                abL1LoopCnt_++;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0 + bPingPongID_);
            bPingPongID_ = bPingPongID_ ^ 1;
        }
        abL1LoopCnt_ = 0;
    }

    __aicore__ inline void IterateABL1(AscendC::GlobalTensor<AType> aGlobal, AscendC::GlobalTensor<BType> bGlobal,
                                       MmadParams& mmadParams, uint64_t curML1,
                                       uint64_t curNL1, uint64_t l0cOffset,
                                       uint8_t l0cBufferId)
    {
        for (uint64_t iter0 = 0; iter0 < kL1Iter_; ++iter0) {
            uint64_t curKL1 = iter0 == kL1Iter_ - 1 ? k_ - iter0 * kL1_ : kL1_;
            uint16_t l1BufId = abL1LoopCnt_ & (l1BufNum_ - 1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            CopyAInL1(aGlobal, curML1, curKL1, iter0, l1BufId);
            CopyBInL1(bGlobal, curNL1, curKL1, iter0, l1BufId);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
            Iterate(mmadParams, curML1, curNL1, curKL1, curKL1, iter0, l1BufId, l1BufId,
                    l0cOffset, l0cBufferId);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            abL1LoopCnt_++;
        }
    }

private:
    // Use independent physical capacities and logical-element strides for L0A/B.
    constexpr static uint64_t HALF_L0A_ELEMENTS =
        AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT / sizeof(AType);
    constexpr static uint64_t HALF_L0B_ELEMENTS =
        AscendC::TOTAL_L0B_SIZE / DOUBLE_BUFFER_COUNT * WeightPolicy::ELEMENTS_PER_BYTE;
    static_assert(HALF_L0A_ELEMENTS > 0 && HALF_L0B_ELEMENTS > 0,
                  "X2 per-group requires non-zero L0A/B ping-pong strides");
    static_assert(AscendC::TOTAL_L0A_SIZE % DOUBLE_BUFFER_COUNT == 0 &&
                      AscendC::TOTAL_L0B_SIZE % DOUBLE_BUFFER_COUNT == 0,
                  "X2 per-group requires two equal L0A/B byte regions");
    constexpr static uint64_t HALF_L0C_SIZE = AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER_COUNT / sizeof(L0CType);
    constexpr static int32_t C0_SIZE = AscendC::AuxGetC0Size<AType>();
    constexpr static uint64_t BLOCK_CUBE = 16UL;

    AscendC::TPipe* pipe_{nullptr};
    AscendC::TEventID l0Event_[X2PG_PC_L0_BUFFER_NUM]{};
    uint64_t aL1OneBuffer_ = 0UL;
    uint64_t bL1OneBuffer_ = 0UL;
    uint64_t l1BufferAOffset_[4] = {0UL}; // default 4 buffer
    uint64_t l1BufferBOffset_[4] = {0UL}; // default 4 buffer
    uint64_t x2ScaleL1OneBuffer_ = 0UL;
    uint64_t l1BufferX2ScaleOffset_[2] = {0UL}; // default 2 buffer
    uint64_t scalarScale_ = 0UL;
    uint64_t problemK_{0UL};
    uint64_t groupSizeK_{0UL};
    uint64_t groupCount_{0UL};
    uint64_t groupKOffset_{0UL};
    uint64_t scaleRowStride_{0UL};
    uint64_t scaleGroupsPerWindow_{1UL};
    uint64_t groupsPerL1Window_{0UL};
    uint64_t l1WindowK_{0UL};
    uint64_t l1WindowPhase_{0UL};
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
    uint64_t inputSegmentK_{0UL};
    uint64_t inputWindowBaseK_[X2PG_PC_INPUT_SEGMENT_BUFFERS] = {0UL};
    uint64_t inputWindowK_[X2PG_PC_INPUT_SEGMENT_BUFFERS] = {0UL};
    uint64_t inputReadyK_[X2PG_PC_INPUT_SEGMENT_BUFFERS] = {0UL};
    uint64_t inputSegmentIndex_[X2PG_PC_INPUT_SEGMENT_BUFFERS] = {0UL};
    uint16_t inputSegmentBufferCount_{1U};
    bool enableSegmentedInputs_{false};
#endif
    bool loadAllScales_{false};
    bool enableMultiGroupL1_{false};
    bool aFullLoadCacheValid_{false};
    bool bFullLoadCacheValid_{false};
    bool aFullLoadReady_{false};
    bool bFullLoadReady_{false};
    uint64_t cachedABatch_{0UL};
    uint64_t cachedBBatch_{0UL};
    uint64_t cachedMOffset_{0UL};
    uint64_t cachedNOffset_{0UL};
    uint32_t cachedActualM_{0U};
    uint32_t cachedActualN_{0U};
    QbmmX2PerGroupTile tile_{};
    AscendC::LocalTensor<AType> l0aLocal_{AscendC::TPosition::A2, 0,
                                         AscendC::TOTAL_L0A_SIZE / sizeof(AType)};
    AscendC::LocalTensor<BType> l0bLocal_{AscendC::TPosition::B2, 0,
                                         AscendC::TOTAL_L0B_SIZE * WeightPolicy::ELEMENTS_PER_BYTE};
    AscendC::LocalTensor<L0CType> c1Local_{AscendC::TPosition::CO1, 0, AscendC::TOTAL_L0C_SIZE};
    AscendC::LocalTensor<AType> aL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
    AscendC::LocalTensor<BType> bL1Local_{AscendC::TPosition::A1, 0,
                                         AscendC::TOTAL_L1_SIZE * WeightPolicy::ELEMENTS_PER_BYTE};
    AscendC::LocalTensor<uint64_t> scaleL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE / sizeof(uint64_t)};
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
