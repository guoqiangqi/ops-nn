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
// Input-window credits use 0..3. Segment readiness/acknowledgement uses
// 4/5 on MTE2_MTE1/MTE1_MTE2; it never releases the resident L1 storage.
constexpr uint16_t X2PG_PC_B_SEGMENT_FLAG_0 = 4;
constexpr uint16_t X2PG_PC_B_SEGMENT_FLAG_1 = 5;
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
    uint64_t l0PingPong_{0};
    uint64_t l0cPingPong_{0};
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
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0);
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_1);
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2);
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_3);
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_PC_SCALE_BUFFER_FLAG_0);
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_PC_SCALE_BUFFER_FLAG_1);
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::FIX_M>(X2PG_PC_L0C_BUFFER_FLAG_0);
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::FIX_M>(X2PG_PC_L0C_BUFFER_FLAG_1);
        AscendC::SetMMLayoutTransform(true); // true means column first when fixpipe_l0c2out
    }

    __aicore__ inline ~BlockMmadA8W8FixpipeQuantPerGroup()
    {
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
        if (enableSegmentedB_) {
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_PC_B_SEGMENT_FLAG_0);
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_PC_B_SEGMENT_FLAG_1);
        }
#endif
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0);
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_1);
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2);
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_3);
        if (pipe_ != nullptr) {
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x02
            for (uint8_t slot = 0; slot < X2PG_PC_L0_BUFFER_NUM; ++slot) {
                DebugWaitForMmadSlot(debugL0Event_[slot], debugL0Pending_[slot]);
                pipe_->ReleaseEventID<AscendC::HardEvent::M_S>(debugL0Event_[slot]);
            }
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x04
            for (uint8_t slot = 0; slot < X2PG_PC_L0_BUFFER_NUM; ++slot) {
                DebugWaitForMmadSlot(debugL0cEvent_[slot], debugL0cPending_[slot]);
                pipe_->ReleaseEventID<AscendC::HardEvent::M_S>(debugL0cEvent_[slot]);
            }
#endif
            for (uint8_t slot = 0; slot < X2PG_PC_L0_BUFFER_NUM; ++slot) {
                // Consume the last MMAD completion (or the initial credit on
                // an unused slot) before returning ownership to TPipe.
                QbmmX2PerGroupWaitFlag<AscendC::HardEvent::M_MTE1>(l0Event_[slot]);
                pipe_->ReleaseEventID<AscendC::HardEvent::M_MTE1>(l0Event_[slot]);
            }
#if QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC || (QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x01)
            // Every diagnostic Set has already been consumed by its immediate
            // Scalar Wait. Do not add an unpaired final Wait here.
            pipe_->ReleaseEventID<AscendC::HardEvent::M_S>(debugMmadScalarEvent_);
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_SUBMIT_SYNC
            // Each submission-site Set is consumed immediately; no exit Wait.
            pipe_->ReleaseEventID<AscendC::HardEvent::M_S>(debugMmadSubmitEvent_);
#endif
        }
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_PC_SCALE_BUFFER_FLAG_0);
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_PC_SCALE_BUFFER_FLAG_1);
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::FIX_M>(X2PG_PC_L0C_BUFFER_FLAG_0);
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::FIX_M>(X2PG_PC_L0C_BUFFER_FLAG_1);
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
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::M_MTE1>(l0Event_[slot]);
        }
#if QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT > 0
        debugMmadIssued_ = 0UL;
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC || (QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x01)
        // A completion marker, not a free-buffer credit: no initial Set.
        debugMmadScalarEvent_ = pipe_->AllocEventID<AscendC::HardEvent::M_S>();
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_SUBMIT_SYNC
        // Completion marker, not a free-slot credit: deliberately no seed Set.
        debugMmadSubmitEvent_ = pipe_->AllocEventID<AscendC::HardEvent::M_S>();
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x02
        for (uint8_t slot = 0; slot < X2PG_PC_L0_BUFFER_NUM; ++slot) {
            debugL0Event_[slot] = pipe_->AllocEventID<AscendC::HardEvent::M_S>();
            debugL0Pending_[slot] = false;
        }
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x04
        for (uint8_t slot = 0; slot < X2PG_PC_L0_BUFFER_NUM; ++slot) {
            debugL0cEvent_[slot] = pipe_->AllocEventID<AscendC::HardEvent::M_S>();
            debugL0cPending_[slot] = false;
        }
#endif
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
        enableMultiGroupL1_ = groupsPerL1Window_ > 0UL && kAL1_ == kBL1_;
        if (enableMultiGroupL1_) {
            l1WindowK_ = groupsPerL1Window_ * groupSizeK_;
        }
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
        bSegmentK_ = baseK_ * QBMM_X2_PERGROUP_MTE2_BASEK_COUNT;
        if constexpr (DispatchPolicy::fullLoadMode != B_FULL_LOAD_MODE) {
            enableSegmentedB_ = enableMultiGroupL1_ && groupsPerL1Window_ == groupCount_ &&
                                problemK_ > bSegmentK_ && baseK_ != 0UL &&
                                baseK_ % WeightPolicy::C0 == 0UL && groupSizeK_ % baseK_ == 0UL;
        }
        if (enableSegmentedB_) {
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_PC_B_SEGMENT_FLAG_0);
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_PC_B_SEGMENT_FLAG_1);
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
        context.l0cBufferId = enableL0cPingPong_ ? static_cast<uint8_t>(l0cPingPong_ & 1UL) : 0U;
        context.l0cOffset = static_cast<uint64_t>(context.l0cBufferId) * HALF_L0C_SIZE;
        if (enableMultiGroupL1_) {
            ComputeGroupInL1Window(aGlobal, bGlobal, scaleGlobal, tile, groupIndex,
                                    groupK, context);
            return;
        }
        context.scaleL1BufferId = static_cast<uint8_t>(scaleLoopCnt_ & 1UL);
        CopyX2ScaleInL1(scaleGlobal,
                        scaleL1Local_[l1BufferX2ScaleOffset_[context.scaleL1BufferId] / sizeof(uint64_t)],
                        curNL1, context.scaleL1BufferId, groupIndex);
        // The data-move pipelines may run while the previous FixPipe drains
        // this C1 slot. Only the first MMAD write waits for C1 ownership.
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::FIX_M>(X2PG_PC_L0C_BUFFER_FLAG_0 + context.l0cBufferId);
        if (kAL1_ == kBL1_) {
            IterateABL1(aGlobal, bGlobal, mmadParams, curML1, curNL1, context.l0cOffset);
        } else if (kAL1_ > kBL1_) {
            IterateAL1BL1(aGlobal, bGlobal, mmadParams, curML1, curNL1, context.l0cOffset);
        } else {
            IterateBL1AL1(aGlobal, bGlobal, mmadParams, curML1, curNL1, context.l0cOffset);
        }
    }

    __aicore__ inline void FixGroupResult(const QbmmX2PerGroupOutputTensor& groupOutput,
                                          const QbmmX2PerGroupTile& tile,
                                          const GroupContext& context)
    {
        AscendC::MmadParams mmadParams;
        mmadParams.m = tile.actualM;
        mmadParams.n = tile.actualN;
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x04
        // One marker after the whole group's MMADs, not after each K chunk.
        // Record even a fully masked group so group-level events stay paired.
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::M_S>(debugL0cEvent_[context.l0cBufferId]);
        debugL0cPending_[context.l0cBufferId] = true;
#endif
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::M_FIX>(X2PG_PC_L0C_BUFFER_FLAG_0 + context.l0cBufferId);
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::M_FIX>(X2PG_PC_L0C_BUFFER_FLAG_0 + context.l0cBufferId);
        AscendC::LocalTensor<L0CType> c1Local = c1Local_[context.l0cOffset];
        if (context.waitScaleReady) {
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE2_FIX>(context.scaleL1BufferId);
        }
        CopyFixpipeTensor(
            groupOutput, c1Local, mmadParams,
            scaleL1Local_[l1BufferX2ScaleOffset_[context.scaleL1BufferId] / sizeof(uint64_t) +
                          context.scaleRowOffset],
            context.groupIndex);
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::FIX_M>(X2PG_PC_L0C_BUFFER_FLAG_0 + context.l0cBufferId);
        if (enableL0cPingPong_) {
            l0cPingPong_++;
        }
        if (context.releaseScale) {
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::FIX_MTE2>(context.scaleL1BufferId);
        }
        if (!enableMultiGroupL1_) {
            scaleLoopCnt_++;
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

#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x01
    __aicore__ inline void DebugWaitMmadAtExit()
    {
        // Called once after ALL tile work was submitted, before epilogue
        // event release and before this block resets MMLayout in its dtor.
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::M_S>(debugMmadScalarEvent_);
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::M_S>(debugMmadScalarEvent_);
    }
#endif

private:
#if QBMM_X2_PERGROUP_DEBUG_MMAD_SUBMIT_SYNC
    __aicore__ inline void DebugWaitMmadBeforeSubmit()
    {
        // Fresh marker after ALL previously submitted M work, including the
        // opposite L0 slot. Scalar cannot submit the following operation yet.
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::M_S>(debugMmadSubmitEvent_);
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::M_S>(debugMmadSubmitEvent_);
    }
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x06
    __aicore__ inline void DebugWaitForMmadSlot(AscendC::TEventID eventId, bool& pending)
    {
        if (pending) {
            // Wait for the marker recorded by THIS slot's last producer,
            // not a new marker behind all currently outstanding MMADs.
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::M_S>(eventId);
            pending = false;
        }
    }
#endif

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
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_A
        AscendC::DataCopy(aL1Local_[offsetAL1], aGlobal[offsetA], nd2nzParams);
#endif
    }

    __aicore__ inline void CopyAInL1(AscendC::GlobalTensor<AType> aGlobal, uint64_t curML1, uint64_t curKL1,
                                     uint64_t l1Iter, uint16_t l1BufId)
    {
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
    }

    __aicore__ inline void CopyBInL1(AscendC::GlobalTensor<BType> bGlobal, uint64_t curNL1, uint64_t curKL1,
                                     uint64_t l1Iter, uint16_t l1BufId)
    {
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
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_B
        AscendC::DataCopyPad(dstBytes[dstByteOffset], srcBytes[srcByteOffset], copyParams, padParams);
#endif
    }

    __aicore__ inline void CopyX2ScaleInL1(const AscendC::GlobalTensor<X2ScaleType>& scaleGlobal,
                                           const AscendC::LocalTensor<uint64_t>& scaleL1Local, uint64_t curNL1,
                                           uint16_t scaleL1BufId, uint64_t groupIndex)
    {
        static_assert(AscendC::IsSameType<X2ScaleType, uint64_t>::value,
                      "X2 per-group FixPipe scale must be uint64_t");
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::FIX_MTE2>(scaleL1BufId);
        const uint64_t fixpipeN = Cmct::Gemm::Align(curNL1, BLOCK_CUBE);
        if (fixpipeN != curNL1) {
            auto scaleWords = scaleL1Local.template ReinterpretCast<uint16_t>();
            AscendC::InitConstValueParams<uint16_t> initParams;
            initParams.repeatTimes = 1;
            initParams.blockNum = static_cast<uint16_t>(fixpipeN * sizeof(uint64_t) / 32UL);
            initParams.dstGap = 0;
            initParams.initValue = 0;
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE
            AscendC::InitConstValue(scaleWords, initParams);
#endif
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        const uint64_t gmOffset = (tile_.batchB * groupCount_ + groupIndex) * n_ + tile_.nOffset;
        AscendC::DataCopyExtParams scaleParam{
            1, static_cast<uint32_t>(curNL1 * sizeof(uint64_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint64_t> padParams{false, 0, 0, 0UL};
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE
        AscendC::DataCopyPad(scaleL1Local, scaleGlobal[gmOffset], scaleParam, padParams);
#endif
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE2_FIX>(scaleL1BufId);
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE2_FIX>(scaleL1BufId);
    }

    __aicore__ inline void CopyX2ScaleWindowInL1(
        const AscendC::GlobalTensor<X2ScaleType>& scaleGlobal, uint64_t curNL1,
        uint64_t firstGroup, uint64_t actualGroupCount, uint16_t scaleL1BufId)
    {
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::FIX_MTE2>(scaleL1BufId);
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
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE
            AscendC::InitConstValue(scaleWords, initParams);
#endif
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
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE2_SCALE
        AscendC::DataCopyPad(scaleL1Local, scaleGlobal[gmOffset], scaleParam, padParams);
#endif
        // Do not wait here. The first FixPipe consumer of this window waits for
        // MTE2_FIX, while MTE2 can continue issuing the next A/B/Scale window.
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE2_FIX>(scaleL1BufId);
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
    __aicore__ inline void CopyBInL1Segment(AscendC::GlobalTensor<BType> bGlobal,
                                            uint64_t curNL1, uint64_t kOffset,
                                            uint64_t segmentIndex, uint16_t inputL1BufId)
    {
        const uint16_t eventId = X2PG_PC_B_SEGMENT_FLAG_0 + (segmentIndex & 1UL);
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(eventId);
        const uint64_t curKL1 = Cmct::Gemm::Min(bSegmentK_, problemK_ - kOffset);
        const uint64_t kOffsetStride = transB ? Cmct::Gemm::Align(curNL1, BLOCK_CUBE) : WeightPolicy::C0;
        const uint64_t offsetBL1 = l1BufferBOffset_[inputL1BufId] + WeightBytes(kOffset * kOffsetStride);
        DataCopyB(bGlobal, curNL1, curKL1, kOffset, offsetBL1,
                  Cmct::Gemm::Align(problemK_, WeightPolicy::C0));
        // Segment 0 also publishes the preceding full-A load, if any.
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE2_MTE1>(eventId);
    }

    __aicore__ inline void WaitBInL1Ready(AscendC::GlobalTensor<BType> bGlobal,
                                          uint64_t curNL1, uint64_t requiredKEnd,
                                          uint16_t inputL1BufId)
    {
        while (requiredKEnd > bReadyK_) {
            const uint64_t currentEnd = Cmct::Gemm::Min(bReadyK_ + bSegmentK_, problemK_);
            const uint16_t eventId = X2PG_PC_B_SEGMENT_FLAG_0 + (bSegmentIndex_ & 1UL);
            if (currentEnd < problemK_) {
                // Publish the next segment before consuming the current one.
                // MTE1/MMAD need only the current marker, not the entire B.
#if QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_B_PREFETCH
                DebugWaitMmadBeforeSubmit();
#endif
                CopyBInL1Segment(bGlobal, curNL1, currentEnd, bSegmentIndex_ + 1UL, inputL1BufId);
            }
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE2_MTE1>(eventId);
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(eventId);
            bReadyK_ = currentEnd;
            ++bSegmentIndex_;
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

        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(inputL1BufId);
        groupKOffset_ = windowKOffset;
        CopyAInL1(aGlobal, curML1, actualWindowK, 0UL, inputL1BufId);
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
        if (enableSegmentedB_) {
            bReadyK_ = 0UL;
            bSegmentIndex_ = 0UL;
            CopyBInL1Segment(bGlobal, curNL1, 0UL, 0UL, inputL1BufId);
        } else
#endif
        {
            CopyBInL1(bGlobal, curNL1, actualWindowK, 0UL, inputL1BufId);
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE2_MTE1>(inputL1BufId);
        }
        // Publish the first B segment before bulk Scale. Its ready marker
        // lets MTE1 start independently of the remaining MTE2 work.
        CopyX2ScaleWindowInL1(scaleGlobal, curNL1, firstGroup, actualGroupCount, scaleL1BufId);
    }

    __aicore__ inline void IterateGroupInL1Window(AscendC::GlobalTensor<BType> bGlobal,
                                                  MmadParams& mmParams, uint64_t curML1,
                                                  uint64_t curNL1, uint64_t groupK,
                                                  uint64_t windowIndex, uint64_t localGroup,
                                                  uint16_t inputL1BufId, uint64_t l0cOffset)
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
        if (enableSegmentedB_ && !transB) {
            bL1KStride = Cmct::Gemm::Align(problemK_, WeightPolicy::C0);
        }
#endif
        const uint64_t kL0Iter = Cmct::Gemm::CeilDiv(groupK, baseK_);
        for (uint64_t iter1 = 0UL; iter1 < kL0Iter; ++iter1) {
            const uint64_t curKL0 = iter1 + 1UL == kL0Iter ? groupK - iter1 * baseK_ : baseK_;
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
            if (enableSegmentedB_) {
                WaitBInL1Ready(bGlobal, curNL1, absoluteKOffset + iter1 * baseK_ + curKL0, inputL1BufId);
            }
#endif
            const uint8_t l0BufferId = static_cast<uint8_t>(l0PingPong_ & 1UL);
#if QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_GROUP_LOAD
            if (iter1 == 0UL) {
                // Once per group, after any B prefetch above but before its
                // first LoadData. Do not serialize every baseK in the group.
                DebugWaitMmadBeforeSubmit();
            }
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x02
            DebugWaitForMmadSlot(debugL0Event_[l0PingPong_ & 1UL], debugL0Pending_[l0PingPong_ & 1UL]);
#endif
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::M_MTE1>(l0Event_[l0PingPong_ & 1UL]);
            CopyInL0A(GetA2(l0BufferId), aL1Local_[offsetAL1], curML1,
                      DispatchPolicy::fullLoadMode == A_FULL_LOAD_MODE ? problemK_ : actualWindowK,
                      curKL0, iter1);
            CopyInL0B(GetB2(l0BufferId), GetB1(offsetBL1),
                      curNL1, bL1KStride, curKL0, iter1);
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_M>(l0Event_[l0PingPong_ & 1UL]);
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_M>(l0Event_[l0PingPong_ & 1UL]);
            mmParams.k = curKL0;
            mmParams.unitFlag = (enableL0cPingPong_ || !QBMM_X2_PERGROUP_ENABLE_UNIT_FLAG) ? 0U :
                (iter1 + 1UL == kL0Iter ? FINAL_ACCUMULATION : NON_FINAL_ACCUMULATION);
            mmParams.cmatrixInitVal = iter1 == 0UL;
            Mmad(mmParams, l0cOffset, l0BufferId);
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::M_MTE1>(l0Event_[l0PingPong_ & 1UL]);
            l0PingPong_++;
        }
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
        context.scaleL1BufferId = static_cast<uint8_t>(GetScaleL1BufferId(windowIndex));
        context.scaleRowOffset = localGroup * scaleRowStride_;
        context.waitScaleReady = localGroup == 0UL;
        context.releaseScale = localGroup + 1UL == actualGroupCount;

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
#if QBMM_X2_PERGROUP_MTE2_SEGMENTED
            if (!enableSegmentedB_)
#endif
            {
                QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE2_MTE1>(inputL1BufId);
            }
        }

        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::FIX_M>(
            X2PG_PC_L0C_BUFFER_FLAG_0 + context.l0cBufferId);
        AscendC::MmadParams mmParams;
        mmParams.m = tile.actualM;
        mmParams.n = tile.actualN;
        mmParams.disableGemv = true;
        IterateGroupInL1Window(bGlobal, mmParams, tile.actualM, tile.actualN, groupK,
                               windowIndex, localGroup, inputL1BufId, context.l0cOffset);
        if (context.releaseScale) {
            // MTE1 is the last user of A/B. FixPipe retains the independent
            // Scale window until FixGroupResult releases its FIX_MTE2 credit.
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(inputL1BufId);
        }
    }

    __aicore__ inline void CopyInL0A(const AscendC::LocalTensor<AType>& l0aLocal,
                                     const AscendC::LocalTensor<AType>& al1Local, uint64_t curML1, uint64_t curKL1,
                                     uint64_t curKL0, uint64_t l0Iter)
    {
        AscendC::LoadData2DParamsV2 loadDataParams;
        uint64_t m1 = Cmct::Gemm::CeilDiv(curML1, AscendC::BLOCK_CUBE);
        if constexpr (!transA) {
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = Cmct::Gemm::CeilDiv(l0Iter * baseK_, C0_SIZE);
            loadDataParams.mStep = m1;
            loadDataParams.kStep = Cmct::Gemm::CeilDiv(curKL0, C0_SIZE);
            loadDataParams.srcStride = loadDataParams.mStep;
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
        } else {
            loadDataParams.mStartPosition = Cmct::Gemm::CeilDiv(l0Iter * baseK_, AscendC::BLOCK_CUBE);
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
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE1
        AscendC::LoadData(l0aLocal, al1Local, loadDataParams);
#endif
        if constexpr (transA) {
            if ((m1 & 1) != 0) {
                PipeBarrier<PIPE_MTE1>();
                uint64_t loadTimes = Cmct::Gemm::CeilDiv(Cmct::Gemm::CeilDiv(curKL0, BLOCK_CUBE), B8_MIN_STEP);
                for (uint16_t i = 1; i < loadTimes; i++) {
                    loadDataParams.mStartPosition = B8_MIN_STEP * i + Cmct::Gemm::CeilDiv(l0Iter * baseK_, BLOCK_CUBE);
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE1
                    AscendC::LoadData(l0aLocal[i * m1 * BLOCK_CUBE * C0_SIZE], al1Local, loadDataParams);
#endif
                    PipeBarrier<PIPE_MTE1>();
                }
            }
        }
    }

    __aicore__ inline void CopyInL0B(const AscendC::LocalTensor<BType>& l0bLocal,
                                     const AscendC::LocalTensor<BType>& bl1Local, uint64_t curNL1, uint64_t curKL1,
                                     uint64_t curKL0, uint64_t l0Iter)
    {
        AscendC::LoadData2DParamsV2 loadDataParams;
        constexpr uint64_t bC0 = WeightPolicy::C0;
        uint64_t n1 = Cmct::Gemm::CeilDiv(curNL1, AscendC::BLOCK_CUBE);
        if constexpr (transB) {
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = Cmct::Gemm::CeilDiv(l0Iter * baseK_, bC0);
            loadDataParams.mStep = n1;
            loadDataParams.kStep = Cmct::Gemm::CeilDiv(curKL0, bC0);
            loadDataParams.srcStride = loadDataParams.mStep;
            loadDataParams.dstStride = loadDataParams.mStep;
            loadDataParams.ifTranspose = false;
        } else {
            loadDataParams.mStartPosition = Cmct::Gemm::CeilDiv(l0Iter * baseK_, AscendC::BLOCK_CUBE);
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
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE1
        AscendC::LoadData(l0bLocal, bl1Local, loadDataParams);
#endif
        if constexpr (!transB) {
            if (n1 % WeightPolicy::TRANSPOSE_STEP != 0) {
                PipeBarrier<PIPE_MTE1>();
                uint64_t loadTimes = Cmct::Gemm::CeilDiv(Cmct::Gemm::CeilDiv(curKL0, BLOCK_CUBE),
                                                         WeightPolicy::TRANSPOSE_STEP);
                for (uint16_t i = 1; i < loadTimes; i++) {
                    loadDataParams.mStartPosition = WeightPolicy::TRANSPOSE_STEP * i +
                                                    Cmct::Gemm::CeilDiv(l0Iter * baseK_, BLOCK_CUBE);
#if QBMM_X2_PERGROUP_PROFILE_AIC_MTE1
                    AscendC::LoadData(l0bLocal[i * n1 * AscendC::BLOCK_CUBE * bC0], bl1Local, loadDataParams);
#endif
                    PipeBarrier<PIPE_MTE1>();
                }
            }
        }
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
        mmadParams.cmatrixSource = false;
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x04
        if (mmadParams.cmatrixInitVal) {
            // Callers have already submitted LoadData and MTE1_M. Delaying
            // only the first MMAD distinguishes this from the pre-LoadData
            // L0A/B probe. Run even when LIMIT will mask this MMAD below.
            const uint8_t slot = static_cast<uint8_t>(l0cOffset / HALF_L0C_SIZE);
            DebugWaitForMmadSlot(debugL0cEvent_[slot], debugL0cPending_[slot]);
        }
#endif
#if QBMM_X2_PERGROUP_PROFILE_AIC_MMAD
#if QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT > 0
        if (debugMmadIssued_ >= static_cast<uint64_t>(QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT)) {
            // Return only from this instruction wrapper. Callers still publish
            // M_MTE1/M_FIX and retain the complete credit/drain protocol.
            return;
        }
        ++debugMmadIssued_;
#endif
        AscendC::Mmad(c1Local_[l0cOffset], GetA2(l0BufferId), GetB2(l0BufferId), mmadParams);
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x02
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::M_S>(debugL0Event_[l0BufferId]);
        debugL0Pending_[l0BufferId] = true;
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC
        // Unlike PIPE_M barrier, M_S makes Scalar observe completion before
        // it submits the following loads, group work or credit operations.
        QbmmX2PerGroupSetFlag<AscendC::HardEvent::M_S>(debugMmadScalarEvent_);
        QbmmX2PerGroupWaitFlag<AscendC::HardEvent::M_S>(debugMmadScalarEvent_);
#endif
#endif
    }

    __aicore__ inline void Iterate(MmadParams& mmadParams, uint64_t curML1, uint64_t curNL1, uint64_t curOuterKL1,
                                   uint64_t curInnerKL1, uint64_t l1Iter, uint16_t aL1BufId, uint16_t bL1BufId,
                                   uint64_t l0cOffset, bool isL1LastRound)
    {
        uint64_t kL0Iter = Cmct::Gemm::CeilDiv(curInnerKL1, baseK_);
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
        for (uint16_t iter1 = 0; iter1 < kL0Iter; ++iter1) {
            uint64_t curKL0 = iter1 == kL0Iter - 1 ? curInnerKL1 - iter1 * baseK_ : baseK_;
            // Load data to L0 and open DB
            const uint8_t l0BufferId = static_cast<uint8_t>(l0PingPong_ & 0x1);
#if QBMM_X2_PERGROUP_DEBUG_WAIT_BEFORE_GROUP_LOAD
            if (l1Iter == 0UL && iter1 == 0) {
                // Fallback path may contain several L1 windows per group.
                DebugWaitMmadBeforeSubmit();
            }
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x02
            DebugWaitForMmadSlot(debugL0Event_[l0PingPong_ & 0x1], debugL0Pending_[l0PingPong_ & 0x1]);
#endif
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::M_MTE1>(l0Event_[l0PingPong_ & 0x1]);
            CopyInL0A(GetA2(l0BufferId), aL1Local_[offsetAL1], curML1, kAL1_ >= kBL1_ ? curOuterKL1 : curInnerKL1,
                      curKL0, iter1);
            uint64_t bL1KStride = kBL1_ >= kAL1_ ? curOuterKL1 : curInnerKL1;
            if constexpr (DispatchPolicy::fullLoadMode == B_FULL_LOAD_MODE && !transB) {
                bL1KStride =
                    Cmct::Gemm::Align(problemK_, WeightPolicy::TRANSPOSE_STEP * BLOCK_CUBE);
            }
            CopyInL0B(GetB2(l0BufferId), GetB1(offsetBL1), curNL1,
                      bL1KStride, curKL0, iter1);
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_M>(l0Event_[l0PingPong_ & 0x1]);
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_M>(l0Event_[l0PingPong_ & 0x1]);
            mmadParams.k = curKL0;
            // Double-buffered L0C ownership is controlled explicitly by
            // FIX_M/M_FIX. UnitFlag must stay disabled in that mode, or the
            // implicit completion protocol serializes the two C1 halves.
            mmadParams.unitFlag = (enableL0cPingPong_ || !QBMM_X2_PERGROUP_ENABLE_UNIT_FLAG) ? 0U :
                ((isL1LastRound && iter1 + 1 == kL0Iter) ?
                    FINAL_ACCUMULATION : NON_FINAL_ACCUMULATION);
            mmadParams.cmatrixInitVal = (l1Iter == 0 && iter1 == 0);
            Mmad(mmadParams, l0cOffset, l0BufferId);
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::M_MTE1>(l0Event_[l0PingPong_ & 0x1]);
            l0PingPong_++;
        }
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
        intriParams.unitFlag = QBMM_X2_PERGROUP_ENABLE_UNIT_FLAG ? FINAL_ACCUMULATION : 0U;
        intriParams.params = {1, 1, 1};
#if QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE
        AscendC::Fixpipe(cGlobal, c1Local, intriParams);
#endif
    }

    __aicore__ inline void CopyFixpipeTensor(const QbmmX2PerGroupOutputTensor& groupOutput,
                                             AscendC::LocalTensor<L0CType>& c1Local, MmadParams& mmaParams,
                                             const AscendC::LocalTensor<uint64_t>& tensorX2Scale,
                                             uint64_t groupIndex)
    {
        const uint8_t slot = static_cast<uint8_t>(groupIndex & 1UL);
        QbmmX2PerGroupWaitCvFlag<QBMM_X2_PERGROUP_RING_VECTOR_PIPE, PIPE_FIX>(
            QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> intriParams;
        intriParams.nSize = Cmct::Gemm::Align(mmaParams.n, BLOCK_CUBE);
        intriParams.dstStride = intriParams.nSize;
        // MC62 is 1:1 coupled: the full M tile is written to one UB slot.
        intriParams.dualDstCtl = 0;
        intriParams.subBlockId = false;
        intriParams.mSize = mmaParams.m;
        intriParams.srcStride = Cmct::Gemm::Align(mmaParams.m, AscendC::BLOCK_CUBE);
        intriParams.quantPre = QuantMode_t::VDEQF16;
        // Match the MMAD side: dbL0C uses explicit FIX_M/M_FIX events; the
        // single-buffer fallback keeps the original UnitFlag protocol.
        intriParams.unitFlag = (enableL0cPingPong_ || !QBMM_X2_PERGROUP_ENABLE_UNIT_FLAG) ?
            0U : FINAL_ACCUMULATION;
        intriParams.params = {1, 1, 1};
#if QBMM_X2_PERGROUP_PROFILE_AIC_FIXPIPE
        AscendC::Fixpipe<half, int32_t, QBMM_X2_PERGROUP_ROW_MAJOR_UB>(
            groupOutput, c1Local, tensorX2Scale, intriParams);
#endif
        QbmmX2PerGroupSetCvFlag<PIPE_FIX, QBMM_X2_PERGROUP_RING_VECTOR_PIPE>(
            QBMM_X2_PERGROUP_CUBE2VEC_FLAG + slot);
    }
    __aicore__ inline void IterateAL1BL1(AscendC::GlobalTensor<AType> aGlobal, AscendC::GlobalTensor<BType> bGlobal,
                                         MmadParams& mmadParams, uint64_t curML1,
                                         uint64_t curNL1, uint64_t l0cOffset)
    {
        for (uint64_t kAIter = 0; kAIter < kAL1Iter_; ++kAIter) {
            uint64_t curKAL1 = kAIter == kAL1Iter_ - 1 ? k_ - kAIter * kAL1_ : kAL1_;
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0 + aPingPongID_);
            CopyAInL1(aGlobal, curML1, curKAL1, kAIter, aPingPongID_);
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_0 + aPingPongID_);
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_0 + aPingPongID_);
            uint64_t kBL1Iter = Cmct::Gemm::CeilDiv(curKAL1, kBL1_);
            for (uint64_t kBIter = 0; kBIter < kBL1Iter; ++kBIter) {
                uint64_t curKBL1 = kAIter == kAL1Iter_ - 1 && kBIter == kBL1Iter - 1 ?
                                       k_ - kAIter * kAL1_ - kBIter * kBL1_ :
                                       kBL1_;
                QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2 + bPingPongID_);
                CopyBInL1(bGlobal, curNL1, curKBL1, abL1LoopCnt_, bPingPongID_);
                QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_2 + bPingPongID_);
                QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_2 + bPingPongID_);
                Iterate(mmadParams, curML1, curNL1, curKAL1, curKBL1, abL1LoopCnt_, aPingPongID_, bPingPongID_,
                        l0cOffset, kAIter == kAL1Iter_ - 1 && kBIter == kBL1Iter - 1);
                QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2 + bPingPongID_);
                bPingPongID_ = bPingPongID_ ^ 1;
                abL1LoopCnt_++;
            }
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0 + aPingPongID_);
            aPingPongID_ = aPingPongID_ ^ 1;
        }
        abL1LoopCnt_ = 0;
    }

    __aicore__ inline void IterateBL1AL1(AscendC::GlobalTensor<AType> aGlobal, AscendC::GlobalTensor<BType> bGlobal,
                                         MmadParams& mmadParams, uint64_t curML1,
                                         uint64_t curNL1, uint64_t l0cOffset)
    {
        for (uint64_t kBIter = 0; kBIter < kBL1Iter_; ++kBIter) {
            uint64_t curKBL1 = kBIter == kBL1Iter_ - 1 ? k_ - kBIter * kBL1_ : kBL1_;
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0 + bPingPongID_);
            CopyBInL1(bGlobal, curNL1, curKBL1, kBIter, bPingPongID_);
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_0 + bPingPongID_);
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_0 + bPingPongID_);
            uint64_t kAL1Iter = Cmct::Gemm::CeilDiv(curKBL1, kAL1_);
            for (uint64_t kAIter = 0; kAIter < kAL1Iter; ++kAIter) {
                uint64_t curKAL1 = kBIter == kBL1Iter_ - 1 && kAIter == kAL1Iter - 1 ?
                                       k_ - kBIter * kBL1_ - kAIter * kAL1_ :
                                       kAL1_;
                QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2 + aPingPongID_);
                CopyAInL1(aGlobal, curML1, curKAL1, abL1LoopCnt_, aPingPongID_);
                QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_2 + aPingPongID_);
                QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE2_MTE1>(INPUT_BUFFER_FLAG_2 + aPingPongID_);
                Iterate(mmadParams, curML1, curNL1, curKBL1, curKAL1, abL1LoopCnt_, aPingPongID_, bPingPongID_,
                        l0cOffset, kBIter == kBL1Iter_ - 1 && kAIter == kAL1Iter - 1);
                QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2 + aPingPongID_);
                aPingPongID_ = aPingPongID_ ^ 1;
                abL1LoopCnt_++;
            }
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0 + bPingPongID_);
            bPingPongID_ = bPingPongID_ ^ 1;
        }
        abL1LoopCnt_ = 0;
    }

    __aicore__ inline void IterateABL1(AscendC::GlobalTensor<AType> aGlobal, AscendC::GlobalTensor<BType> bGlobal,
                                       MmadParams& mmadParams, uint64_t curML1,
                                       uint64_t curNL1, uint64_t l0cOffset)
    {
        for (uint64_t iter0 = 0; iter0 < kL1Iter_; ++iter0) {
            uint64_t curKL1 = iter0 == kL1Iter_ - 1 ? k_ - iter0 * kL1_ : kL1_;
            uint16_t l1BufId = abL1LoopCnt_ & (l1BufNum_ - 1);
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            CopyAInL1(aGlobal, curML1, curKL1, iter0, l1BufId);
            CopyBInL1(bGlobal, curNL1, curKL1, iter0, l1BufId);
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
            QbmmX2PerGroupWaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
            Iterate(mmadParams, curML1, curNL1, curKL1, curKL1, iter0, l1BufId, l1BufId, l0cOffset,
                    iter0 == kL1Iter_ - 1);
            QbmmX2PerGroupSetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            abL1LoopCnt_++;
        }
    }

private:
    // Match the old 1952 kernel. ASC_L0A/B_SIZE may be zero in this SDK;
    // deriving both slots from it aliases ping and pong at address zero.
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
#if QBMM_X2_PERGROUP_DEBUG_MMAD_LIMIT > 0
    uint64_t debugMmadIssued_{0UL};
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_SCALAR_SYNC || (QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x01)
    AscendC::TEventID debugMmadScalarEvent_{};
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_SUBMIT_SYNC
    AscendC::TEventID debugMmadSubmitEvent_{};
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x02
    AscendC::TEventID debugL0Event_[X2PG_PC_L0_BUFFER_NUM]{};
    bool debugL0Pending_[X2PG_PC_L0_BUFFER_NUM]{};
#endif
#if QBMM_X2_PERGROUP_DEBUG_MMAD_WAIT_MASK & 0x04
    AscendC::TEventID debugL0cEvent_[X2PG_PC_L0_BUFFER_NUM]{};
    bool debugL0cPending_[X2PG_PC_L0_BUFFER_NUM]{};
#endif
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
    uint64_t bSegmentK_{0UL};
    uint64_t bReadyK_{0UL};
    uint64_t bSegmentIndex_{0UL};
    bool enableSegmentedB_{false};
#endif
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
