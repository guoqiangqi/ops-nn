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
 * \file block_mmad_weight_prologue_mx.h
 * \brief AIC-side block MMAD for weight-only MX matmul.
 */
#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif

#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/tile/compute.h"
#include "blaze/gemm/tile/tile_trait.h"
#include "blaze/gemm/utils/buffer_manager.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Gemm {
namespace Block {

#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510)
template <class ATypeTuple_, class LayoutATuple_, class BTypeTuple_, class LayoutBTuple_, class CType_, class LayoutC_,
          class BiasType_, class LayoutBias_>
class BlockMmad<MatmulWithWeightQuantMx, ATypeTuple_, LayoutATuple_, BTypeTuple_, LayoutBTuple_, CType_, LayoutC_,
                BiasType_, LayoutBias_> {
public:
    static_assert(AscendC::Std::tuple_size_v<ATypeTuple_> == 2, "A type tuple must contain A and ScaleA");
    static_assert(AscendC::Std::tuple_size_v<LayoutATuple_> == 2, "A layout tuple must contain A and ScaleA");
    static_assert(AscendC::Std::tuple_size_v<BTypeTuple_> == 2, "B type tuple must contain B and ScaleB");
    static_assert(AscendC::Std::tuple_size_v<LayoutBTuple_> == 2, "B layout tuple must contain B and ScaleB");
    using AType = typename AscendC::Std::tuple_element<0, ATypeTuple_>::type;
    using ScaleAType = typename AscendC::Std::tuple_element<1, ATypeTuple_>::type;
    using BType = typename AscendC::Std::tuple_element<0, BTypeTuple_>::type;
    using ScaleBType = typename AscendC::Std::tuple_element<1, BTypeTuple_>::type;
    using CType = CType_;
    using ConvertedBType = AType;
    using BiasType = BiasType_;

    using LayoutA = typename AscendC::Std::tuple_element<0, LayoutATuple_>::type;
    using LayoutScaleA = typename AscendC::Std::tuple_element<1, LayoutATuple_>::type;
    using LayoutB = typename AscendC::Std::tuple_element<0, LayoutBTuple_>::type;
    using LayoutScaleB = typename AscendC::Std::tuple_element<1, LayoutBTuple_>::type;
    using LayoutC = LayoutC_;
    using LayoutBias = LayoutBias_;
    using DispatchPolicy = MatmulWithWeightQuantMx;
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using L1TileShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using L0TileShape = asc::te::shape<int64_t, int64_t, int64_t>;

    static_assert(IsFp4<BType>(), "Weight Quant MX expects packed FP4 B");
    static_assert(sizeof(AType) == 1, "Weight Quant MX expects 8-bit A");
    static_assert(IsTrans<LayoutB>::value, "Weight Quant MX expects a transposed B layout");
    static_assert(AscendC::Std::is_same_v<ScaleAType, AscendC::fp8_e8m0_t> &&
                      AscendC::Std::is_same_v<ScaleBType, AscendC::fp8_e8m0_t>,
                  "Weight Quant MX expects E8M0 scales");

    struct Params {
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR scaleAGmAddr{nullptr};
        GM_ADDR scaleBGmAddr{nullptr};
        GM_ADDR cGmAddr{nullptr};
        L1TileShape l1TileShape;
        L0TileShape l0TileShape;
        uint64_t l1BufferNum{0};
        bool hasBias{false};
    };

    __aicore__ inline explicit BlockMmad(const Params& params) { Init(params); }

    __aicore__ inline ~BlockMmad() { AscendC::SetMMLayoutTransform(false); }

    template <typename TensorA_, typename TensorScaleA_, typename TensorScaleB_, typename TensorC_>
    __aicore__ inline void operator()(const TensorA_& tensorA, const TensorScaleA_& tensorScaleA,
                                      const TensorScaleB_& tensorScaleB, const TensorC_& tensorC)
    {
        InitBlockShape(tensorA, tensorC);
        ProcessBlock(tensorA, tensorScaleA, tensorScaleB, tensorC);
    }

    static constexpr uint64_t MX_GROUP_SIZE = MXFP_DIVISOR_SIZE / MXFP_MULTI_BASE_SIZE;

    struct SyncProtocol {
        static constexpr uint16_t MODE = 4U;
        static constexpr uint16_t AIV_READY_FLAG = 6U;
        static constexpr uint16_t AIC_FREE_FLAG = 8U;
        static constexpr uint16_t FLAG_ID_MAX = 16U;
    };

    class WeightL1Storage {
    public:
        __aicore__ inline void Init(uint64_t baseN, uint64_t kL1Size, uint64_t bufferNum, bool hasBias)
        {
            bufferNum_ = bufferNum;
            buffersPerHalf_ = bufferNum / DOUBLE_BUFFER_COUNT;
            kL1SizeAligned_ = Align64(kL1Size);
            weightBufferSize_ = baseN * kL1SizeAligned_ * sizeof(ConvertedBType);
            biasBufferSize_ = hasBias ? Align16(baseN) * sizeof(BiasType) : 0UL;

            constexpr uint64_t HALF_L1_SIZE = AscendC::TOTAL_L1_SIZE / DOUBLE_BUFFER_COUNT;
            for (uint16_t bufferId = 0; bufferId < bufferNum_; ++bufferId) {
                uint64_t halfOffset = (bufferId & 1U) * HALF_L1_SIZE;
                uint64_t slotInHalf = bufferId >> 1U;
                weightOffsets_[bufferId] = halfOffset + slotInHalf * weightBufferSize_;
                biasOffsets_[bufferId] = halfOffset + buffersPerHalf_ * weightBufferSize_ +
                                         slotInHalf * biasBufferSize_;
            }
        }

        __aicore__ inline uint64_t WeightBufferSize() const { return weightBufferSize_; }

        __aicore__ inline uint64_t BiasBufferSize() const { return biasBufferSize_; }

        __aicore__ inline uint64_t BuffersPerHalf() const { return buffersPerHalf_; }

        __aicore__ inline auto MakeWeightTensor(uint64_t bufferId, uint64_t nOffset, uint64_t kOffset, uint64_t nStride,
                                                int64_t nSize, int64_t kSize) const
        {
            auto fullLayout = asc::te::make_frame_layout<asc::te::zn_layout_ptn,
                                                         AscendC::Std::Int<asc::te::c0_element<ConvertedBType>>>(
                static_cast<int64_t>(kL1SizeAligned_), static_cast<int64_t>(nStride));
            auto fullTensor = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l1, ConvertedBType>(weightOffsets_[bufferId]), fullLayout);
            return fullTensor.slice(asc::te::make_coord(static_cast<int64_t>(kOffset), static_cast<int64_t>(nOffset)),
                                    asc::te::make_shape(kSize, nSize));
        }

        __aicore__ inline auto MakeBiasTensor(uint64_t bufferId, int64_t nSize) const
        {
            auto layout = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(
                static_cast<int64_t>(1), static_cast<int64_t>(Align16(static_cast<uint64_t>(nSize))));
            return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, BiasType>(biasOffsets_[bufferId]),
                                        layout);
        }

    private:
        uint64_t weightOffsets_[QUADRUPLE_BUFFER_COUNT] = {0UL};
        uint64_t biasOffsets_[QUADRUPLE_BUFFER_COUNT] = {0UL};
        uint64_t kL1SizeAligned_{0};
        uint64_t weightBufferSize_{0};
        uint64_t biasBufferSize_{0};
        uint64_t bufferNum_{0};
        uint64_t buffersPerHalf_{0};
    };

private:
    struct GemvTraitMX {
        using TraitType = asc::te::mmad_trait;
        static constexpr TraitType value{0, false, false, false, asc::te::mmad_type::mx};
    };

    class L1Storage {
    public:
        __aicore__ inline void Init(uint64_t baseM, uint64_t baseN, uint64_t kL1Size, uint64_t scaleKL1Size,
                                    uint64_t bufferNum, bool hasBias)
        {
            weightStorage_.Init(baseN, kL1Size, bufferNum, hasBias);
            uint64_t buffersPerHalf = weightStorage_.BuffersPerHalf();
            uint64_t aBufferSize = baseM * Align64(kL1Size) * sizeof(AType);
            uint64_t scaleBBufferSize = baseN * Align64(scaleKL1Size) / MX_GROUP_SIZE * sizeof(ScaleBType);

            constexpr uint64_t HALF_L1_SIZE = AscendC::TOTAL_L1_SIZE / DOUBLE_BUFFER_COUNT;
            for (uint16_t bufferId = 0; bufferId < bufferNum; ++bufferId) {
                uint64_t halfOffset = (bufferId & 1U) * HALF_L1_SIZE;
                uint64_t slotInHalf = bufferId >> 1U;
                aOffsets_[bufferId] = halfOffset +
                                      buffersPerHalf *
                                          (weightStorage_.WeightBufferSize() + weightStorage_.BiasBufferSize()) +
                                      slotInHalf * aBufferSize;
            }
            for (uint16_t bufferId = 0; bufferId < DOUBLE_BUFFER_COUNT; ++bufferId) {
                uint64_t halfOffset = (bufferId & 1U) * HALF_L1_SIZE;
                scaleBOffsets_[bufferId] = halfOffset +
                                           buffersPerHalf * (weightStorage_.WeightBufferSize() +
                                                             weightStorage_.BiasBufferSize() + aBufferSize);
                scaleAOffsets_[bufferId] = scaleBOffsets_[bufferId] + scaleBBufferSize;
            }
        }

        __aicore__ inline auto MakeWeightTensor(uint64_t bufferId, uint64_t nOffset, uint64_t kOffset, uint64_t nStride,
                                                int64_t nSize, int64_t kSize) const
        {
            return weightStorage_.MakeWeightTensor(bufferId, nOffset, kOffset, nStride, nSize, kSize);
        }

        __aicore__ inline auto MakeATensor(uint64_t bufferId, int64_t mSize, int64_t kSize) const
        {
            auto layout = asc::te::make_frame_layout<asc::te::nz_layout_ptn,
                                                     AscendC::Std::Int<asc::te::c0_element<AType>>>(mSize, kSize);
            return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, AType>(aOffsets_[bufferId]),
                                        layout);
        }

        __aicore__ inline auto MakeScaleATensor(uint64_t bufferId, int64_t mSize, int64_t scaleSize) const
        {
            auto layout = asc::te::make_frame_layout<asc::te::zz_layout_ptn, AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(
                mSize, scaleSize);
            return asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l1, ScaleAType>(scaleAOffsets_[bufferId]), layout);
        }

        __aicore__ inline auto MakeScaleBTensor(uint64_t bufferId, int64_t scaleSize, int64_t nSize) const
        {
            auto layout = asc::te::make_frame_layout<asc::te::nn_layout_ptn, AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(
                scaleSize, nSize);
            return asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l1, ScaleBType>(scaleBOffsets_[bufferId]), layout);
        }

        __aicore__ inline auto MakeBiasTensor(uint64_t bufferId, int64_t nSize) const
        {
            return weightStorage_.MakeBiasTensor(bufferId, nSize);
        }

        __aicore__ inline uint64_t AOffset(uint64_t bufferId) const { return aOffsets_[bufferId]; }

        __aicore__ inline uint64_t ScaleAOffset(uint64_t bufferId) const { return scaleAOffsets_[bufferId]; }

        __aicore__ inline uint64_t ScaleBOffset(uint64_t bufferId) const { return scaleBOffsets_[bufferId]; }

    private:
        WeightL1Storage weightStorage_;
        uint64_t aOffsets_[QUADRUPLE_BUFFER_COUNT] = {0UL};
        uint64_t scaleAOffsets_[DOUBLE_BUFFER_COUNT] = {0UL};
        uint64_t scaleBOffsets_[DOUBLE_BUFFER_COUNT] = {0UL};
    };

    __aicore__ inline void Init(const Params& params)
    {
        uint64_t l1BaseM = static_cast<uint64_t>(asc::te::get<MNK_M>(params.l1TileShape));
        uint64_t l1BaseN = static_cast<uint64_t>(asc::te::get<MNK_N>(params.l1TileShape));
        kL1Size_ = static_cast<uint64_t>(asc::te::get<MNK_K>(params.l1TileShape));
        scaleKL1Size_ = static_cast<uint64_t>(asc::te::get<3>(params.l1TileShape));
        kL0Size_ = static_cast<uint64_t>(asc::te::get<MNK_K>(params.l0TileShape));
        l1BufferNum_ = params.l1BufferNum;
        l1BufferMask_ = l1BufferNum_ - 1U;
        hasBias_ = params.hasBias;
        // Reuse only the A storage already reserved in the first L1 half.
        // Converted B and both scale windows retain their original addresses.
        aHalfCapacity_ = (l1BufferNum_ / 2U) * l1BaseM * Align64(kL1Size_);
        l1Storage_.Init(l1BaseM, l1BaseN, kL1Size_, scaleKL1Size_, l1BufferNum_, hasBias_);
        InitBufferSlots(l1BaseN);
        for (uint16_t index = 0; index < l1BufferNum_; ++index) {
            ReleaseWeightBufferToVector();
        }
        AscendC::SetMMLayoutTransform(true);
    }

    template <typename TensorA, typename TensorC>
    __aicore__ inline void InitBlockShape(const TensorA& tensorA, const TensorC& tensorC)
    {
        const auto& layoutA = tensorA.layout();
        const auto& layoutC = tensorC.layout();
        kSize_ = static_cast<uint64_t>(asc::te::get_total_column_shape(layoutA));
        mL1Len_ = static_cast<uint64_t>(asc::te::get_total_row_shape(layoutC));
        nL1Len_ = static_cast<uint64_t>(asc::te::get_total_column_shape(layoutC));
        kTileCount_ = CeilDiv(kSize_, kL1Size_);
        // GEMV retains the existing W4 producer and SWAT tile schedule. K64
        // alignment keeps all MMAD input lanes valid without an A-tail fill.
        gemv_ = IsWeightNz<LayoutB>::value && !IsTrans<LayoutA>::value &&
                !hasBias_ && mL1Len_ == 1U && kSize_ % 64U == 0U;
        // Load2D reads whole 512B units even for a short final K step.
        // Reserve one extra unit inside the existing A allocation.
        fullA_ = gemv_ && kSize_ + 512U <= aHalfCapacity_;
        gemvK_ = (CanSplitNForK256() || CanMergeK128Steps()) ? 256U : kL0Size_;

    }

    template <typename TensorA, typename TensorScaleA, typename TensorScaleB, typename TensorC>
    __aicore__ inline void ProcessBlock(const TensorA& tensorA, const TensorScaleA& tensorScaleA,
                                        const TensorScaleB& tensorScaleB, const TensorC& tensorC)
    {
        auto layoutL0C = asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<BLOCK_CUBE>>(mL1Len_,
                                                                                                           nL1Len_);
        const auto& l0cSlot = bufferManager_.GetL0CSlot(0U);
        auto tensorL0C = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, float>(l0cSlot.Addr()),
                                              layoutL0C);

        // Recompute for every actual M/N tile. The configured K remains immutable.
        const bool mergeK128Steps = CanMergeK128Steps();
        const bool splitNForK256 = CanSplitNForK256();
        uint64_t scaleWindowIter = 0;
        uint64_t scaleWindowCols = 0;
        for (uint64_t kLoopIdx = 0; kLoopIdx < kTileCount_; ++kLoopIdx) {
            uint64_t l1BufIdx = l1BufIdx_;
            uint64_t scaleBufIdx = scaleBufIdx_;
            uint64_t kL1Offset = kLoopIdx * kL1Size_;
            uint64_t kL1Len = Min(kSize_ - kL1Offset, kL1Size_);
            uint64_t kL1LenAligned = Align64(kL1Len);
            uint64_t scaleKOffset = kL1Offset / MX_GROUP_SIZE;
            fullAKOffset_ = fullA_ ? kL1Offset : 0U;
            auto tensorAL1 = l1Storage_.MakeATensor(fullA_ ? 0U : l1BufIdx, mL1Len_, kL1LenAligned);
            auto tensorBL1 = l1Storage_.MakeWeightTensor(l1BufIdx, 0, 0, Align16(nL1Len_), nL1Len_, kL1LenAligned);

            if (scaleWindowIter == 0) {
                scaleWindowCols = CalcScaleWindowCols(kL1Offset);
            }
            auto tensorScaleAL1 = l1Storage_.MakeScaleATensor(scaleBufIdx, mL1Len_, scaleWindowCols);
            auto tensorScaleBL1 = l1Storage_.MakeScaleBTensor(scaleBufIdx, scaleWindowCols, nL1Len_);
            auto tensorBiasL1 = l1Storage_.MakeBiasTensor(l1BufIdx, nL1Len_);
            const auto& l1DataSlot = bufferManager_.GetL1ASlot(fullA_ ? 0U : l1BufIdx);
            const auto& scaleASlot = bufferManager_.GetL1BSlot(SCALE_A_SLOT_BASE + scaleBufIdx);
            const auto& scaleBSlot = bufferManager_.GetL1BSlot(SCALE_B_SLOT_BASE + scaleBufIdx);
            if (scaleWindowIter == 0) {
                auto scaleALock = scaleASlot.LockMte2();
                auto scaleBLock = scaleBSlot.LockMte2();
                CopyMxScaleGmToL1(tensorScaleA, tensorScaleB, tensorScaleAL1, tensorScaleBL1, scaleKOffset,
                                  scaleWindowCols);
            }
            if (fullA_) {
                // A is the same vector for all N tiles on this core. The
                // persistent MTE1 lease keeps it live until kernel completion.
                if (!fullALoaded_) {
                    auto l1DataLock = l1DataSlot.LockMte2();
                    CopyAGmToL1(tensorA, tensorAL1, 0U, kSize_);
                    fullALoaded_ = true;
                }
            } else {
                auto l1DataLock = l1DataSlot.LockMte2();
                CopyAGmToL1(tensorA, tensorAL1, kL1Offset, kL1Len);
                ClearConvertedWeightL1Tail(tensorBL1, kL1Len);
            }
            if constexpr (IsWeightNz<LayoutB>::value) {
                const bool splitThisStage = splitNForK256 && kL1Len == SPLIT_K;
                if (splitThisStage) {
                    SwitchSplitNL0Mode(true);
                    IterateNFragmentsK256(kLoopIdx, tensorL0C, tensorAL1, tensorBL1, tensorScaleAL1,
                                         tensorScaleBL1, scaleWindowIter * kL1Size_, l1DataSlot,
                                         scaleASlot, scaleBSlot, l0cSlot);
                } else {
                    WaitConvertedWeightReady();
                    SwitchSplitNL0Mode(false);
                    if (mergeK128Steps && kL1Len == 256U) {
                        IterateMatmul<256U>(kLoopIdx, tensorL0C, tensorAL1, tensorBL1, tensorScaleAL1, tensorScaleBL1,
                                           tensorBiasL1, 256U, scaleWindowIter * kL1Size_, l1DataSlot,
                                           scaleASlot, scaleBSlot, l0cSlot);
                    } else {
                        IterateMatmul<0U>(kLoopIdx, tensorL0C, tensorAL1, tensorBL1, tensorScaleAL1, tensorScaleBL1,
                                         tensorBiasL1, kL1Len, scaleWindowIter * kL1Size_, l1DataSlot,
                                         scaleASlot, scaleBSlot, l0cSlot);
                    }
                }
            } else {
                WaitConvertedWeightReady();
                IterateMatmul<0U>(kLoopIdx, tensorL0C, tensorAL1, tensorBL1, tensorScaleAL1, tensorScaleBL1,
                                 tensorBiasL1, kL1Len, scaleWindowIter * kL1Size_, l1DataSlot,
                                 scaleASlot, scaleBSlot, l0cSlot);
            }
            bool releaseScaleBuffer = ((scaleWindowIter + 1U) * kL1Size_ >= scaleKL1Size_) ||
                                      (kLoopIdx + 1U == kTileCount_);
            PostProcess(releaseScaleBuffer, l1BufIdx);
            scaleWindowIter = releaseScaleBuffer ? 0U : scaleWindowIter + 1U;
        }
        CopyCL0c2Gm(tensorC, tensorL0C, l0cSlot);
    }

    // Exchange two K128 steps for two N fragments with K256, reusing A.
    // Half-L0 resource limits derive both fragment bounds.
    static constexpr uint64_t SPLIT_K = 256U;
    static constexpr uint64_t SPLIT_N =
        AscendC::TOTAL_L0B_SIZE / DOUBLE_BUFFER_COUNT / SPLIT_K / sizeof(ConvertedBType);

    __aicore__ inline bool CanSplitNForK256() const
    {
        if constexpr (IsWeightNz<LayoutB>::value) {
            constexpr uint64_t MAX_M =
                AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT / SPLIT_K / sizeof(AType);
            // A partial K256 stage falls back to the K128 layout. Switching
            // those aliased L0 layouts drains both A/B slots and breaks the
            // pipeline at the tail; keep one layout for the whole K loop.
            // Both N fragments must fill a half-L0B slot. A short second
            // fragment keeps the same transfer/MMAD setup with less work.
            return !hasBias_ && kL0Size_ == 128U && kL1Size_ == SPLIT_K &&
                   kSize_ % SPLIT_K == 0U &&
                   scaleKL1Size_ >= SPLIT_K && scaleKL1Size_ % SPLIT_K == 0U &&
                   mL1Len_ != 0U && Align16(mL1Len_) <= MAX_M &&
                   nL1Len_ == DOUBLE_BUFFER_COUNT * SPLIT_N;
        }
        return false;
    }

    __aicore__ inline BufferSlot GetSplitBL0Slot(uint64_t index) const
    {
        // 0..14 belong to BufferIdLayout, including its otherwise unused
        // ScaleBufferId. Reserve 16/17 here; the hardware range is 0..31.
        constexpr uint8_t FIRST_SPLIT_B_ID = 16U;
        static_assert(FIRST_SPLIT_B_ID >= BufferLayout::SCALE_MAX);
        return {(AscendC::TOTAL_L0B_SIZE / DOUBLE_BUFFER_COUNT) * index,
                static_cast<uint8_t>(FIRST_SPLIT_B_ID + index)};
    }

    __aicore__ inline void SwitchSplitNL0Mode(bool enabled)
    {
        if (splitNL0Mode_ == enabled) {
            return;
        }
        // Existing IDs 10/11 cover A and, on the generic path, B. Split B
        // uses 16/17. Before changing that aliasing relationship, wait for
        // every previous M consumer through its actual resource ID. A's M
        // release follows BOTH N-fragment MMADs. Fixpipe is not the fence.
        auto a0 = bufferManager_.GetL0Slot(0U).LockMte1();
        auto a1 = bufferManager_.GetL0Slot(1U).LockMte1();
        auto b0 = GetSplitBL0Slot(0U).LockMte1();
        auto b1 = GetSplitBL0Slot(1U).LockMte1();
        splitNL0Mode_ = enabled;
    }

    template <typename TensorL0C, typename TensorAL1, typename TensorBL1,
              typename TensorScaleAL1, typename TensorScaleBL1>
    __aicore__ inline void IterateNFragmentsK256(
        uint64_t kLoopIdx, const TensorL0C& tensorL0C, const TensorAL1& tensorAL1,
        const TensorBL1& tensorBL1, const TensorScaleAL1& tensorScaleAL1,
        const TensorScaleBL1& tensorScaleBL1, uint64_t kOffsetInScaleWindow,
        const BufferSlot& l1DataSlot, const BufferSlot& scaleASlot,
        const BufferSlot& scaleBSlot, const BufferSlot& l0cSlot)
    {
        const auto& aSlot = bufferManager_.GetL0Slot(l0BufIdx_ & 1U);
        const uint64_t scaleKOffset = kOffsetInScaleWindow / MX_GROUP_SIZE;
        constexpr uint64_t SCALE_COLS = SPLIT_K / MX_GROUP_SIZE;
        auto tensorAL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0a, AType>(aSlot.Addr()),
            asc::te::make_frame_layout<asc::te::nz_layout_ptn,
                AscendC::Std::Int<asc::te::c0_element<AType>>>(mL1Len_, SPLIT_K));
        auto scaleAL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scalea, ScaleAType>(aSlot.Addr() >> 4),
            asc::te::make_frame_layout<asc::te::zz_layout_ptn,
                AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(mL1Len_, SCALE_COLS));
        auto dataSource = l1DataSlot.LockMte1();
        {
            auto scaleSource = scaleASlot.LockMte1();
            auto aWrite = aSlot.LockMte1();
            CopyAL1ToL0(tensorAL0, tensorAL1, 0U, SPLIT_K);
            if (gemv_) {
                asc_copy_l12l0a_mx(aSlot.Addr() >> 4,
                    (__cbuf__ ScaleAType*)tensorScaleAL1.data().get() + GemvScaleOffset(scaleKOffset),
                    0U, 0U, 1U, 1U, 1U, 0U);
            } else {
                asc::te::copy(asc::te::make_copy(asc::te::copy_l1_to_l0scalea{}), scaleAL0,
                    tensorScaleAL1.slice(asc::te::make_coord(uint64_t{0}, scaleKOffset),
                        asc::te::make_shape(mL1Len_, SCALE_COLS)));
            }
        }
        // Ready uses initial or earlier-stage free credits, independent of this source lease.
        // A/scaleA are protected by their MTE2/MTE1 and L0A/M mutexes.
        // Only B consumers need this stage's converted-weight handoff.
        WaitConvertedWeightReady();

        // A alternates between KL stages and is live until BOTH consumers
        // finish. Each B fragment has an independent producer/consumer lock.
        auto aRead = aSlot.LockM();
        auto cRead = l0cSlot.LockM();
        auto scaleBSource = scaleBSlot.LockMte1();
        for (uint64_t fragment = 0U; fragment < DOUBLE_BUFFER_COUNT; ++fragment) {
            const uint64_t nOffset = fragment * SPLIT_N;
            const uint64_t nLength = Min(nL1Len_ - nOffset, SPLIT_N);
            const auto bSlot = GetSplitBL0Slot(fragment);
            auto tensorBL0 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0b, ConvertedBType>(bSlot.Addr()),
                asc::te::make_frame_layout<asc::te::zn_layout_ptn,
                    AscendC::Std::Int<asc::te::c0_element<AType>>>(SPLIT_K, nLength));
            auto scaleBL0 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0scaleb, ScaleBType>(bSlot.Addr() >> 4),
                asc::te::make_frame_layout<asc::te::nn_layout_ptn,
                    AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(SCALE_COLS, nLength));
            {
                auto bWrite = bSlot.LockMte1();
                asc::te::copy(asc::te::make_copy(asc::te::copy_l1_to_l0b{}), tensorBL0,
                    tensorBL1.slice(asc::te::make_coord(uint64_t{0}, nOffset),
                        asc::te::make_shape(SPLIT_K, nLength)));
                asc::te::copy(asc::te::make_copy(asc::te::copy_l1_to_l0scaleb{}), scaleBL0,
                    tensorScaleBL1.slice(asc::te::make_coord(scaleKOffset, nOffset),
                        asc::te::make_shape(SCALE_COLS, nLength)));
            }
            // Slice the ORIGINAL C frame: its M stride is the actual tile's
            // Align16(M), including when the second N fragment is a tail.
            auto cFragment = tensorL0C.slice(asc::te::make_coord(uint64_t{0}, nOffset),
                asc::te::make_shape(mL1Len_, nLength));
            asc::te::mmad_params params;
            params.m = static_cast<uint16_t>(mL1Len_);
            params.k = SPLIT_K;
            params.n = static_cast<uint16_t>(Align16(nLength));
            params.init_with_zero = kLoopIdx == 0U; // Final K must publish both fragments' 512B C units.
            params.unit_flag = kLoopIdx + 1U == kTileCount_ ?
                asc::te::unit_flag_mode::enable_update : asc::te::unit_flag_mode::enable_keep;
            auto bRead = bSlot.LockM();
            auto atom = asc::te::make_mmad(asc::te::mmad_operation{}, Blaze::Gemm::Tile::MmadTraitMX{}).with(params);
            if (gemv_) {
                auto gemvAtom = asc::te::make_mmad(asc::te::mmad_operation{}, GemvTraitMX{}).with(params);
                asc::te::mmad(gemvAtom, cFragment, tensorAL0, tensorBL0);
            } else {
                asc::te::mmad(atom, cFragment, tensorAL0, tensorBL0);
            }
        }
        l0BufIdx_ ^= 1U;
    }

    __aicore__ inline bool CanMergeK128Steps() const
    {
        if constexpr (IsWeightNz<LayoutB>::value) {
            constexpr uint64_t MERGED_K = 256U;
            constexpr uint64_t MAX_M = AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT / MERGED_K / sizeof(AType);
            constexpr uint64_t MAX_N = AscendC::TOTAL_L0B_SIZE / DOUBLE_BUFFER_COUNT / MERGED_K / sizeof(ConvertedBType);
            // Complete scale windows are KL1 multiples. A full K256 stage then
            // has all eight K32 scale columns; partial final stages keep K128.
            return !hasBias_ && kL0Size_ == 128U && kL1Size_ == MERGED_K &&
                   scaleKL1Size_ >= MERGED_K && scaleKL1Size_ % MERGED_K == 0U &&
                   mL1Len_ != 0U && nL1Len_ != 0U &&
                   Align16(mL1Len_) <= MAX_M && Align16(nL1Len_) <= MAX_N;
        }
        return false;
    }

    __aicore__ inline void InitBufferSlots(uint64_t baseN)
    {
        for (uint32_t index = 0; index < l1BufferNum_; ++index) {
            uint8_t bufferId = BufferLayout::L1ADataBufferId(index);
            // This ID guards the composite A/converted-B/bias L1 stage; AIV handoff remains cross-core.
            bufferManager_.InitAL1(index, l1Storage_.AOffset(index), bufferId);
        }
        for (uint32_t index = 0; index < DOUBLE_BUFFER_COUNT; ++index) {
            uint32_t scaleASlot = SCALE_A_SLOT_BASE + index;
            uint32_t scaleBSlot = SCALE_B_SLOT_BASE + index;
            bufferManager_.InitBL1(scaleASlot, l1Storage_.ScaleAOffset(index),
                                   BufferLayout::L1BDataBufferId(scaleASlot));
            bufferManager_.InitBL1(scaleBSlot, l1Storage_.ScaleBOffset(index),
                                   BufferLayout::L1BDataBufferId(scaleBSlot));
        }
        bufferManager_.InitBT(Align16(baseN) * sizeof(float));
        bufferManager_.InitL0();
        bufferManager_.InitL0C();
    }

    __aicore__ inline void WaitConvertedWeightReady() { WaitWeightFlag<SyncProtocol::AIV_READY_FLAG>(); }

    __aicore__ inline void ReleaseWeightBufferToVector() { SetWeightFlag<SyncProtocol::AIC_FREE_FLAG>(); }

    template <uint64_t FLAG>
    __aicore__ inline void WaitWeightFlag() const
    {
        AscendC::CrossCoreWaitFlag<SyncProtocol::MODE, PIPE_MTE1>(FLAG + SyncProtocol::FLAG_ID_MAX);
        AscendC::CrossCoreWaitFlag<SyncProtocol::MODE, PIPE_MTE1>(FLAG);
    }

    template <uint64_t FLAG>
    __aicore__ inline void SetWeightFlag() const
    {
        AscendC::CrossCoreSetFlag<SyncProtocol::MODE, PIPE_MTE1>(FLAG + SyncProtocol::FLAG_ID_MAX);
        AscendC::CrossCoreSetFlag<SyncProtocol::MODE, PIPE_MTE1>(FLAG);
    }

    __aicore__ inline uint64_t CalcScaleWindowCols(uint64_t kL1Offset) const
    {
        uint64_t totalScaleCols = Align64(kSize_) / MX_GROUP_SIZE;
        uint64_t scaleKOffset = kL1Offset / MX_GROUP_SIZE;
        if (scaleKOffset >= totalScaleCols) {
            return 0UL;
        }
        uint64_t scaleWindowKLen = Min(kSize_ - kL1Offset, scaleKL1Size_);
        uint64_t scaleWindowCols = Align64(scaleWindowKLen) / MX_GROUP_SIZE;
        return Min(scaleWindowCols, totalScaleCols - scaleKOffset);
    }

    template <typename TensorA, typename TensorAL1>
    __aicore__ inline void CopyAGmToL1(const TensorA& tensorA, const TensorAL1& tensorAL1, uint64_t kL1Offset,
                                       uint64_t kL1Len)
    {
        auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{});
        auto gmBlockA = tensorA.slice(asc::te::make_coord(0, static_cast<int64_t>(kL1Offset)),
                                      asc::te::make_shape(static_cast<int64_t>(mL1Len_), static_cast<int64_t>(kL1Len)));
        if (gemv_) {
            asc_set_gm2l1_loop_size(1U, 1U);
            asc_copy_gm2l1_align((__cbuf__ int8_t*)tensorAL1.data().get(),
                (__gm__ int8_t*)gmBlockA.data().get(), 1U, kL1Len, 0U, 0U, false, 0U, 0U, 0U);
            return;
        }
        asc::te::copy(copyGM2L1, tensorAL1, gmBlockA);
        Blaze::Gemm::Tile::PadMxKAL1::PadZero(tensorAL1, gmBlockA);
    }

    template <typename TensorBL1>
    __aicore__ inline void ClearConvertedWeightL1Tail(const TensorBL1& tensorBL1, uint64_t kL1Len)
    {
        uint64_t kPhysicalLen = Align32(kL1Len);
        uint64_t kMmadLen = Align64(kL1Len);
        if (kPhysicalLen == kMmadLen) {
            return;
        }

        // AIV writes through the final physical K32 block. Clearing starts at the next block,
        // so AIC fill and AIV UB2L1 can run concurrently before their existing barriers converge.
        auto tailTensor = tensorBL1.slice(
            asc::te::make_coord(static_cast<int64_t>(kPhysicalLen), 0),
            asc::te::make_shape(static_cast<int64_t>(kMmadLen - kPhysicalLen), static_cast<int64_t>(Align16(nL1Len_))));
        Blaze::Gemm::Tile::PadMxKL1Base::PadZero(tailTensor, 1U, nL1Len_, 0U);
    }

    template <typename TensorScaleA, typename TensorScaleB, typename TensorScaleAL1, typename TensorScaleBL1>
    __aicore__ inline void CopyMxScaleGmToL1(const TensorScaleA& tensorScaleA, const TensorScaleB& tensorScaleB,
                                             const TensorScaleAL1& tensorScaleAL1, const TensorScaleBL1& tensorScaleBL1,
                                             uint64_t scaleKOffset, uint64_t scaleWindowCols)
    {
        auto copyScaleGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{});
        auto gmBlockScaleA = tensorScaleA.slice(
            asc::te::make_coord(0, static_cast<int64_t>(scaleKOffset)),
            asc::te::make_shape(static_cast<int64_t>(mL1Len_), static_cast<int64_t>(scaleWindowCols)));
        if (gemv_) {
            asc_set_gm2l1_loop_size(1U, 1U);
            // One scale row per effective MMAD K step. Each row starts on
            // 32B, including K256 (8 valid scale bytes) and the final short row.
            const uint64_t cols = gemvK_ / MX_GROUP_SIZE;
            const uint64_t stride = Align32(cols);
            const uint64_t rows = scaleWindowCols / cols;
            auto dst = (__cbuf__ int8_t*)tensorScaleAL1.data().get();
            auto src = (__gm__ int8_t*)gmBlockScaleA.data().get();
            if (rows != 0U) {
                asc_copy_gm2l1_align(dst, src, rows, cols, 0U, stride - cols,
                    false, 0U, cols, stride);
            }
            const uint64_t tail = scaleWindowCols % cols;
            if (tail != 0U) {
                asc_copy_gm2l1_align(dst + rows * stride, src + rows * cols,
                    1U, tail, 0U, Align32(tail) - tail, false, 0U, 0U, 0U);
            }
        } else {
            asc::te::copy(copyScaleGM2L1, tensorScaleAL1, gmBlockScaleA);
        }

        auto gmBlockScaleB = tensorScaleB.slice(
            asc::te::make_coord(static_cast<int64_t>(scaleKOffset), 0),
            asc::te::make_shape(static_cast<int64_t>(scaleWindowCols), static_cast<int64_t>(nL1Len_)));
        asc::te::copy(copyScaleGM2L1, tensorScaleBL1, gmBlockScaleB);
    }

    template <uint64_t StaticK = 0U, typename TensorL0C, typename TensorAL1, typename TensorBL1,
              typename TensorScaleAL1, typename TensorScaleBL1, typename TensorBiasL1>
    __aicore__ inline void IterateMatmul(uint64_t kLoopIdx, const TensorL0C& tensorL0C, const TensorAL1& tensorAL1,
                                         const TensorBL1& tensorBL1, const TensorScaleAL1& tensorScaleAL1,
                                         const TensorScaleBL1& tensorScaleBL1, const TensorBiasL1& tensorBiasL1,
                                         uint64_t kL1Len, uint64_t kOffsetInScaleWindow, const BufferSlot& l1DataSlot,
                                         const BufferSlot& scaleASlot, const BufferSlot& scaleBSlot,
                                         const BufferSlot& l0cSlot)
    {
        // StaticK==0 folds back to the original configured-K generic loop.
        const uint64_t kL0Size = StaticK == 0U ? kL0Size_ : StaticK;
        uint64_t kL0Iter = CeilDiv(kL1Len, kL0Size);
        for (uint64_t kL0Idx = 0; kL0Idx < kL0Iter; ++kL0Idx) {
            uint64_t kL0Offset = kL0Idx * kL0Size;
            uint64_t realL0K = Min(kL1Len - kL0Offset, kL0Size);
            uint64_t realL0KAligned = Align64(realL0K);
            uint64_t l0BufIdx = l0BufIdx_ & 1U;
            const auto& l0Slot = bufferManager_.GetL0Slot(l0BufIdx);
            const auto& btSlot = bufferManager_.GetBTSlot(0U);
            uint64_t l0Offset = l0Slot.Addr();

            auto layoutAL0 = asc::te::make_frame_layout<asc::te::nz_layout_ptn,
                                                        AscendC::Std::Int<asc::te::c0_element<AType>>>(mL1Len_,
                                                                                                       realL0KAligned);
            auto tensorAL0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0a, AType>(l0Offset),
                                                  layoutAL0);
            auto layoutBL0 = asc::te::make_frame_layout<asc::te::zn_layout_ptn,
                                                        AscendC::Std::Int<asc::te::c0_element<AType>>>(realL0KAligned,
                                                                                                       nL1Len_);
            auto tensorBL0 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0b, ConvertedBType>(l0Offset), layoutBL0);
            auto layoutBt = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(
                static_cast<int64_t>(1), static_cast<int64_t>(Align16(nL1Len_)));
            auto tensorBt = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::bias, float>(btSlot.Addr()),
                                                 layoutBt);
            bool needBias = hasBias_ && kLoopIdx == 0U && kL0Idx == 0U;
            {
                auto l1DataLock = l1DataSlot.LockMte1();
                auto scaleALock = scaleASlot.LockMte1();
                auto scaleBLock = scaleBSlot.LockMte1();
                auto l0Lock = l0Slot.LockMte1();
                CopyAL1ToL0(tensorAL0, tensorAL1, kL0Offset, realL0KAligned);
                CopyBL1ToL0(tensorBL0, tensorBL1, kL0Offset, realL0KAligned);
                CopyScaleL1ToL0(tensorScaleAL1, tensorScaleBL1, kOffsetInScaleWindow + kL0Offset, realL0K, l0Offset);
                if (needBias) {
                    auto btLock = btSlot.LockMte1();
                    auto copyL12BT = asc::te::make_copy(asc::te::copy_l1_to_biastable{});
                    asc::te::copy(copyL12BT, tensorBt, tensorBiasL1);
                }
            }

            auto mmadParams = MakeMmadParams(kLoopIdx, kL0Idx, kL0Iter, realL0K, needBias);
            ComputeMmad(mmadParams, tensorL0C, tensorAL0, tensorBL0, tensorBt, needBias, l0Slot, l0cSlot, btSlot);
            l0BufIdx_ ^= 1U;
        }
    }

    __aicore__ inline asc::te::mmad_params MakeMmadParams(uint64_t kLoopIdx, uint64_t kL0Idx, uint64_t kL0Iter,
                                                          uint64_t realL0K, bool needBias) const
    {
        asc::te::mmad_params mmadParams;
        mmadParams.m = static_cast<uint16_t>(mL1Len_);
        mmadParams.k = static_cast<uint16_t>(Align64(realL0K));
        mmadParams.n = static_cast<uint16_t>(Align16(nL1Len_));
        mmadParams.unit_flag = (kLoopIdx + 1U == kTileCount_ && kL0Idx + 1U == kL0Iter) ?
                                   asc::te::unit_flag_mode::enable_update :
                                   asc::te::unit_flag_mode::enable_keep;
        mmadParams.init_with_zero = (kLoopIdx == 0U && kL0Idx == 0U && !needBias);
        return mmadParams;
    }

    template <typename TensorL0C, typename TensorAL0, typename TensorBL0, typename TensorBt>
    __aicore__ inline void ComputeMmad(const asc::te::mmad_params& mmadParams, const TensorL0C& tensorL0C,
                                       const TensorAL0& tensorAL0, const TensorBL0& tensorBL0, const TensorBt& tensorBt,
                                       bool needBias, const BufferSlot& l0Slot, const BufferSlot& l0cSlot,
                                       const BufferSlot& btSlot)
    {
        auto mmadAtom = asc::te::make_mmad(asc::te::mmad_operation{}, Blaze::Gemm::Tile::MmadTraitMX{})
                            .with(mmadParams);
        auto l0Lock = l0Slot.LockM();
        auto l0cLock = l0cSlot.LockM();
        if (needBias) {
            auto btLock = btSlot.LockM();
            asc::te::mmad(mmadAtom, tensorL0C, tensorAL0, tensorBL0, tensorBt);
        } else if (gemv_) {
            auto gemvAtom = asc::te::make_mmad(asc::te::mmad_operation{}, GemvTraitMX{}).with(mmadParams);
            asc::te::mmad(gemvAtom, tensorL0C, tensorAL0, tensorBL0);
        } else {
            asc::te::mmad(mmadAtom, tensorL0C, tensorAL0, tensorBL0);
        }
    }

    template <typename TensorAL0, typename TensorAL1>
    __aicore__ inline void CopyAL1ToL0(const TensorAL0& tensorAL0, const TensorAL1& tensorAL1, uint64_t kL0Offset,
                                       uint64_t realL0K)
    {
        if (gemv_) {
            // GEMV consumes a contiguous K vector, not a padded M16 NZ matrix.
            asc_copy_l12l0a((__ca__ AType*)tensorAL0.data().get(),
                (__cbuf__ AType*)tensorAL1.data().get() + fullAKOffset_ + kL0Offset,
                0U, 0U, 1U, CeilDiv(realL0K, 512UL), 1U, 1U);
            return;
        }
        auto copyL12L0A = asc::te::make_copy(asc::te::copy_l1_to_l0a{});
        auto tensorBlockAL1 = tensorAL1.slice(
            asc::te::make_coord(0, static_cast<int64_t>(kL0Offset)),
            asc::te::make_shape(static_cast<int64_t>(mL1Len_), static_cast<int64_t>(realL0K)));
        asc::te::copy(copyL12L0A, tensorAL0, tensorBlockAL1);
    }

    template <typename TensorBL0, typename TensorBL1>
    __aicore__ inline void CopyBL1ToL0(const TensorBL0& tensorBL0, const TensorBL1& tensorBL1, uint64_t kL0Offset,
                                       uint64_t realL0K)
    {
        auto copyL12L0B = asc::te::make_copy(asc::te::copy_l1_to_l0b{});
        auto tensorBlockBL1 = tensorBL1.slice(
            asc::te::make_coord(static_cast<int64_t>(kL0Offset), 0),
            asc::te::make_shape(static_cast<int64_t>(realL0K), static_cast<int64_t>(nL1Len_)));
        asc::te::copy(copyL12L0B, tensorBL0, tensorBlockBL1);
    }

    __aicore__ inline uint64_t GemvScaleOffset(uint64_t scaleColumn) const
    {
        const uint64_t cols = gemvK_ / MX_GROUP_SIZE;
        return (scaleColumn / cols) * Align32(cols);
    }

    template <typename TensorScaleAL1, typename TensorScaleBL1>
    __aicore__ inline void CopyScaleL1ToL0(const TensorScaleAL1& tensorScaleAL1, const TensorScaleBL1& tensorScaleBL1,
                                           uint64_t kOffsetInScaleWindow, uint64_t realL0K, uint64_t l0Offset)
    {
        uint64_t realL0ScaleCols = CeilDiv(realL0K, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        auto layoutScaleAL0 = asc::te::make_frame_layout<asc::te::zz_layout_ptn,
                                                         AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(mL1Len_,
                                                                                                  realL0ScaleCols);
        auto tensorScaleAL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scalea, ScaleAType>(l0Offset >> 4), layoutScaleAL0);
        auto copyScaleA = asc::te::make_copy(asc::te::copy_l1_to_l0scalea{});
        uint64_t scaleKOffset = (kOffsetInScaleWindow / MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        auto tensorBlockScaleAL1 = tensorScaleAL1.slice(
            asc::te::make_coord(0, static_cast<int64_t>(scaleKOffset)),
            asc::te::make_shape(static_cast<int64_t>(mL1Len_), static_cast<int64_t>(realL0ScaleCols)));
        if (gemv_) {
            uint8_t steps = CeilDiv(realL0K, 1024UL);
            asc_copy_l12l0a_mx(l0Offset >> 4,
                (__cbuf__ ScaleAType*)tensorScaleAL1.data().get() + GemvScaleOffset(scaleKOffset),
                0U, 0U, 1U, steps, steps, 0U);
        } else {
            asc::te::copy(copyScaleA, tensorScaleAL0, tensorBlockScaleAL1);
        }

        auto layoutScaleBL0 = asc::te::make_frame_layout<asc::te::nn_layout_ptn,
                                                         AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(realL0ScaleCols,
                                                                                                  nL1Len_);
        auto tensorScaleBL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scaleb, ScaleBType>(l0Offset >> 4), layoutScaleBL0);
        auto copyScaleB = asc::te::make_copy(asc::te::copy_l1_to_l0scaleb{});
        auto tensorBlockScaleBL1 = tensorScaleBL1.slice(
            asc::te::make_coord(static_cast<int64_t>(scaleKOffset), 0),
            asc::te::make_shape(static_cast<int64_t>(realL0ScaleCols), static_cast<int64_t>(nL1Len_)));
        asc::te::copy(copyScaleB, tensorScaleBL0, tensorBlockScaleBL1);
    }

    template <typename TensorC, typename TensorL0C>
    __aicore__ inline void CopyCL0c2Gm(const TensorC& tensorC, const TensorL0C& tensorL0C, const BufferSlot& l0cSlot)
    {
        constexpr uint64_t FP32_64_AS_UINT64 = 0x42800000;
        auto copyL0C2GM = asc::te::make_copy(asc::te::copy_l0c_to_gm{});
        asc::te::copy(copyL0C2GM.with(asc::te::l0c_to_gm_params{asc::te::unit_flag_mode::enable_update}), tensorC,
                      tensorL0C, FP32_64_AS_UINT64);
    }

    __aicore__ inline void PostProcess(bool releaseScaleBuffer, uint64_t l1BufIdx)
    {
        ReleaseWeightBufferToVector();
        l1BufIdx_ = (l1BufIdx + 1U) & l1BufferMask_;
        if (releaseScaleBuffer) {
            scaleBufIdx_ ^= 1U;
        }
    }

    using BufferLayout = BufferIdLayout<QUADRUPLE_BUFFER_COUNT, QUADRUPLE_BUFFER_COUNT, DOUBLE_BUFFER_COUNT>;
    static constexpr uint32_t SCALE_A_SLOT_BASE = 0U;
    static constexpr uint32_t SCALE_B_SLOT_BASE = DOUBLE_BUFFER_COUNT;

    uint64_t kSize_{0};
    uint64_t kL1Size_{0};
    uint64_t scaleKL1Size_{0};
    uint64_t kL0Size_{0};
    uint64_t mL1Len_{0};
    uint64_t nL1Len_{0};
    uint64_t kTileCount_{0};
    uint64_t l1BufIdx_{0};
    uint64_t scaleBufIdx_{0};
    uint64_t l0BufIdx_{0};
    uint64_t l1BufferNum_{DOUBLE_BUFFER_COUNT};
    uint64_t l1BufferMask_{DOUBLE_BUFFER_COUNT - 1U};
    bool hasBias_{false};
    bool gemv_{false};
    uint64_t gemvK_{0};
    uint64_t aHalfCapacity_{0};
    uint64_t fullAKOffset_{0};
    bool fullA_{false};
    bool fullALoaded_{false};
    bool splitNL0Mode_{false};
    L1Storage l1Storage_;
    BufferManager<QUADRUPLE_BUFFER_COUNT, QUADRUPLE_BUFFER_COUNT, DOUBLE_BUFFER_COUNT> bufferManager_;
};
#endif

} // namespace Block
} // namespace Gemm
} // namespace Blaze
