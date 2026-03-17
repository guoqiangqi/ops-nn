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
 * \file block_mmad_b_prologue_mx.h
 * \brief
 */

#ifndef CMCT_BLOCK_BLOCK_MMAD_B_PROLOGUE_MX_H
#define CMCT_BLOCK_BLOCK_MMAD_B_PROLOGUE_MX_H

#include "../utils/common_utils.h"
#include "../utils/gemm_type.h"
#include "../utils/tensor_utils.h"
#include "../utils/tuple_utils.h"
#include "../policy/dispatch_policy.h"
#include "block_mmad.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "lib/matmul_intf.h"
#include "include/experimental/tensor_api/tensor.h"
#include "../tile/tile_mmad_mx.h"
#include "../tile/copy_scale_l1_to_l0a.h"
#include "../tile/copy_scale_l1_to_l0b.h"
#include "../tile/copy_scale_gm_to_l1.h"
#include "../tile/copy_l0c_to_gm.h"

namespace Cmct::Gemm::Block {
using AscendC::BLOCK_CUBE;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;
using AscendC::HardEvent;
using AscendC::IsSameType;
using AscendC::MakeCoord;
using AscendC::MakeShape;
using AscendC::PipeBarrier;
using AscendC::QuePosition;
using AscendC::SetFlag;
using AscendC::SYNC_AIC_AIV_FLAG;
using AscendC::TEventID;
using AscendC::TPosition;
using AscendC::WaitFlag;

template <
    class L1TileShape_, class L0TileShape_, class ATypeTuple_, class BTypeTuple_, class CType_, class BiasType_,
    class TileCopy_, class TileMmad_>
class BlockMmad<
    Cmct::Gemm::UbAntiquantWithScSc, L1TileShape_, L0TileShape_, ATypeTuple_, BTypeTuple_, CType_, BiasType_, TileCopy_,
    TileMmad_> {
public:
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using AType = typename AscendC::Std::tuple_element<0, ATypeTuple_>::type;
    using ScaleAType = typename AscendC::Std::tuple_element<1, ATypeTuple_>::type;
    using BiasType = BiasType_;
    using BType = typename AscendC::Std::tuple_element<0, BTypeTuple_>::type;;
    using ScaleBType = typename AscendC::Std::tuple_element<1, BTypeTuple_>::type;
    using CType = CType_;
    using TileCopy = TileCopy_;
    using TileMmad = TileMmad_;
    using ElementA = typename AType::Element;
    using LayoutA = typename AType::Layout;
    using ElementC = typename CType::Element;
    using LayoutC = typename CType::Layout;
    using ElementBias = typename BiasType::Element;
    using LayoutBias = typename BiasType::Layout;
    using ElementScaleA = typename ScaleAType::Element;
    using LayoutScaleA = typename ScaleAType::Layout;
    using ElementScaleB = typename ScaleBType::Element;
    using LayoutScaleB = typename ScaleBType::Layout;
    using L0DataType = typename AscendC::GetL0DataType<ElementA, true>::Type;
    static_assert(AscendC::IsSameTypeV<ElementA, fp8_e4m3fn_t>);
    static_assert(AscendC::IsSameTypeV<L0DataType, AscendC::mx_fp8_e4m3_t>);

    struct Arguments {
        GM_ADDR ptrA = nullptr;
        GM_ADDR ptrC = nullptr;
        GM_ADDR ptrAScale = nullptr;
        GM_ADDR ptrBScale = nullptr;
        LayoutA layoutA;
        LayoutC layoutC;
        LayoutScaleA layoutScaleA;
        LayoutScaleB layoutScaleB;
    };

    struct Params {
        GM_ADDR ptrA = nullptr;
        GM_ADDR ptrC = nullptr;
        GM_ADDR ptrAScale = nullptr;
        GM_ADDR ptrBScale = nullptr;
        LayoutA layoutA;
        LayoutC layoutC;
        LayoutScaleA layoutScaleA;
        LayoutScaleB layoutScaleB;
        L1TileShape tileShapeL1;
        L0TileShape tileShapeL0;
        int64_t scaleFactor;
        uint64_t aL1BufNum;
        bool isBias;
    };

    template <class TensorA, class TensorAScale, class TensorBScale, class TensorC, class Shape>
    __aicore__ inline void operator()(
        const TensorA& tensorA, const TensorAScale& scaleA, const TensorBScale& scaleB, const TensorC& tensorC,
        const Shape& actualShape, [[maybe_unused]] const Params& params)
    {
        mL1Len_ = Get<0>(actualShape);
        nL1Len_ = Get<1>(actualShape);
        mL0Len_ = mL1Len_;
        nL0Len_ = nL1Len_;
        auto layoutL0C = AscendC::Te::MakeL0CLayout(mL0Len_, nL0Len_);
        auto tensorL0C = AscendC::Te::MakeTensor(AscendC::Te::MakeL0CmemPtr<float>((madLoopIdx_ & 1) << BUFFER_L0C_HALF_SHL), layoutL0C);
        for (uint64_t kLoopIdx = 0; kLoopIdx < kTileCount_; kLoopIdx++) {
            kL1Offset_ = kLoopIdx * kL1Size_;
            kL1Len_ = Cmct::Gemm::Min(kSize_ - kL1Offset_, kL1Size_);
            WaitFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2_[l1BufIdx_]);
            auto tensorBlockA =
                tensorA(AscendC::Te::MakeCoord(0, kL1Offset_), AscendC::Te::MakeShape(mL1Len_, static_cast<uint64_t>(kL1Len_)));

            // GetAL1
            int64_t scaleKL1Size = kL1Size_ * scaleFactor_;
            if (kL1Offset_ + scaleKL1Size > kSize_) {
                scaleKL1Size = kSize_ - kL1Offset_;
            }
            auto layoutScaleAL1 = AscendC::Te::MakeZzLayout<ElementScaleA>(mL1Len_, scaleKL1Size / GROUP_SIZE_32);
            auto tensorScaleAL1 = AscendC::Te::MakeTensor(AscendC::Te::MakeL1memPtr<ElementScaleA>(l1BufferScaleAOffset_[scaleABufIdx_]), layoutScaleAL1);
            if (kLoopIdx % scaleFactor_ == 0) {
                WaitFlag<HardEvent::MTE1_MTE2>(eventIdsScaleAMte1ToMte2_[scaleABufIdx_]);
                auto tensorBlockScaleA = scaleA(AscendC::Te::MakeCoord(0, kL1Offset_ / GROUP_SIZE_32),
                    AscendC::Te::MakeShape(mL1Len_, static_cast<uint64_t>(CeilDiv(kL1Len_, GROUP_SIZE_32))));
                AscendC::Te::Copy(AscendC::Te::CopyAtom<AscendC::Te::CopyTraits<Cmct::Gemm::Tile::CopyScaleGM2L1>>{}, tensorScaleAL1, tensorBlockScaleA);
            }
            auto layoutAL1 = AscendC::Te::MakeNzLayout<ElementA>(mL1Len_, kL1Size_);
            auto tensorAL1 = AscendC::Te::MakeTensor(
                AscendC::Te::MakeL1memPtr<ElementA>(l1BufferAOffset_[l1BufIdx_]), layoutAL1);
            AscendC::Te::Copy(
                AscendC::Te::CopyAtom<
                    AscendC::Te::CopyTraits<AscendC::Te::CopyGM2L1, AscendC::Te::DataCopyTraitDefault>>{},
                tensorAL1, tensorBlockA);

            // GetBL1
            auto layoutScaleBL1 = AscendC::Te::MakeNnLayout<ElementScaleB>(scaleKL1Size / GROUP_SIZE_32, nL1Len_);
            auto tensorScaleBL1 = AscendC::Te::MakeTensor(AscendC::Te::MakeL1memPtr<ElementScaleB>(l1BufferScaleBOffset_[scaleBBufIdx_]), layoutScaleBL1);
            if (kLoopIdx % scaleFactor_ == 0) {
                auto tensorBlockScaleB = scaleB(AscendC::Te::MakeCoord(0, kL1Offset_ / GROUP_SIZE_32),
                    AscendC::Te::MakeShape(static_cast<uint64_t>(CeilDiv(kL1Len_, GROUP_SIZE_32)), nL1Len_));
                WaitFlag<HardEvent::MTE1_MTE2>(eventIdsScaleBMte1ToMte2_[scaleBBufIdx_]);
                AscendC::Te::Copy(AscendC::Te::CopyAtom<AscendC::Te::CopyTraits<Cmct::Gemm::Tile::CopyScaleGM2L1>>{}, tensorScaleBL1, tensorBlockScaleB);
            }
            auto layoutBL1 = AscendC::Te::MakeZnLayout<ElementA>(kL1Size_, nL1Len_);
            auto tensorBL1 = AscendC::Te::MakeTensor(
                AscendC::Te::MakeL1memPtr<ElementA>(l1BufferBOffset_[l1BufIdx_]), layoutBL1);
            WaitForVector(l1BufIdx_);


            SetFlag<HardEvent::MTE2_MTE1>(0);
            WaitFlag<HardEvent::MTE2_MTE1>(0);

            mL1AlignLen_ = CeilAlign(mL1Len_, BLOCK_CUBE);
            nL1AlignLen_ = CeilAlign(nL1Len_, BLOCK_CUBE);
    
            LocalTensor<float> biasBtTensor;
            bool cmatrixInitVal = kLoopIdx == 0;
            int32_t kFractalIdx = totalKLoopIdx_ * kL1Size_ / kL0Size_;
            int32_t stepK = CeilDiv(kL1Len_, static_cast<int64_t>(kL0Size_));
            bool needPipeM = CeilAlign(mL0Len_, static_cast<int64_t>(BLOCK_CUBE)) * CeilAlign(nL0Len_, static_cast<int64_t>(BLOCK_CUBE)) < 2560;
            for (int32_t kL0Idx = 0; kL0Idx < stepK; kL0Idx++) {
                int32_t baseK = (kL0Idx == stepK - 1) ? kL1Len_ - kL0Idx * kL0Size_ : kL0Size_;
                kFractalIdx += kL0Idx;

                auto layoutAL0 = AscendC::Te::MakeNzLayout<ElementA>(mL0Len_, baseK);
                auto aL0Tensor = AscendC::Te::MakeTensor(AscendC::Te::MakeL0AmemPtr<ElementA>((kFractalIdx & 1) << BUFFER_L0A_HALF_SHL), layoutAL0);
                auto tensorBlockAL1 = tensorAL1(AscendC::Te::MakeCoord(0, kL0Idx * kL0Size_), AscendC::Te::MakeShape(mL0Len_, baseK));

                auto layoutBL0 = AscendC::Te::MakeZnLayout<ElementA>(baseK, nL0Len_);
                auto bL0Tensor = AscendC::Te::MakeTensor(AscendC::Te::MakeL0BmemPtr<ElementA>((kFractalIdx & 1) << BUFFER_L0B_HALF_SHL), layoutBL0);
                auto tensorBlockBL1 = tensorBL1(AscendC::Te::MakeCoord(kL0Idx * kL0Size_, 0), AscendC::Te::MakeShape(baseK, mL0Len_));

                auto layoutScaleAL0 = AscendC::Te::MakeZzLayout<ElementScaleA>(mL0Len_, Cmct::Gemm::CeilDiv(baseK, 64) * 2);
                auto scaleAL0Tensor = AscendC::Te::MakeTensor(AscendC::Te::MakeL0AmemPtr<ElementScaleA>((kFractalIdx & 1) << BUFFER_L0A_HALF_SHL), layoutScaleAL0);
                auto tensorBlockScaleAL1 = tensorScaleAL1(AscendC::Te::MakeCoord(0, kL0Idx * kL0Size_), AscendC::Te::MakeShape(mL0Len_, Cmct::Gemm::CeilDiv(baseK, 64) * 2));

                auto layoutScaleBL0 = AscendC::Te::MakeNnLayout<ElementScaleB>(Cmct::Gemm::CeilDiv(baseK, 64) * 2, nL0Len_);
                auto scaleBL0Tensor = AscendC::Te::MakeTensor(AscendC::Te::MakeL0BmemPtr<ElementScaleB>((kFractalIdx & 1) << BUFFER_L0B_HALF_SHL), layoutScaleBL0);
                auto tensorBlockScaleBL1 = tensorScaleBL1(AscendC::Te::MakeCoord(kL0Idx * kL0Size_, 0), AscendC::Te::MakeShape(Cmct::Gemm::CeilDiv(baseK, 64) * 2, nL0Len_));

                WaitFlag<HardEvent::M_MTE1>(eventIdsMToMte1_[kFractalIdx & 1]);
                AscendC::Te::Copy(AscendC::Te::CopyAtom<AscendC::Te::CopyTraits<AscendC::Te::CopyL12L0>>{}, aL0Tensor, tensorBlockAL1);
                AscendC::Te::Copy(AscendC::Te::CopyAtom<AscendC::Te::CopyTraits<AscendC::Te::CopyL12L0>>{}, bL0Tensor, tensorBlockBL1);
                AscendC::Te::Copy(AscendC::Te::CopyAtom<AscendC::Te::CopyTraits<Cmct::Gemm::Tile::CopyL12L0MxScaleA3510>>{}, scaleAL0Tensor, tensorBlockScaleAL1);
                AscendC::Te::Copy(AscendC::Te::CopyAtom<AscendC::Te::CopyTraits<Cmct::Gemm::Tile::CopyL12L0MxScaleB3510>>{}, scaleBL0Tensor, tensorBlockScaleBL1);

                if (kFractalIdx == 0) {
                    WaitFlag<HardEvent::FIX_M>(eventIdsFixToM_[madLoopIdx_ & 1]);
                }
                if (kL0Idx > 0) {
                    cmatrixInitVal = false;
                }
                SetFlag<HardEvent::MTE1_M>(eventIdsMte1ToM_[kFractalIdx & 1]);
                WaitFlag<HardEvent::MTE1_M>(eventIdsMte1ToM_[kFractalIdx & 1]);
                if (hasBias_ && kFractalIdx == 0) {
                    // AscendC::Te::Mmad(tensorL0C, aL0Tensor, bL0Tensor, AscendC::Te::MmadAtom<AscendC::Te::MmadTraits<Tile::MmadMx>>{}.with(mL0Len_, baseK, nL0Len_, true, false, false));
                } else {
                    AscendC::Te::Mad(AscendC::Te::MmadAtom<AscendC::Te::MmadTraits<Tile::MmadMx>>{}.with(static_cast<uint16_t>(mL0Len_), static_cast<uint16_t>(baseK), static_cast<uint16_t>(nL0Len_), true, false, cmatrixInitVal), tensorL0C, aL0Tensor, bL0Tensor);
                }
                if (needPipeM) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_MTE1>(eventIdsMToMte1_[kFractalIdx & 1]);
            }
            totalKLoopIdx_ += 1;

            PostProcess(kLoopIdx);
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        AscendC::Te::Copy(AscendC::Te::CopyAtom<AscendC::Te::CopyTraits<AscendC::Te::CopyL0C2GM, AscendC::Te::MxFixpipeTrait>>{}, tensorC, tensorL0C, FIXP_QUANT_SCALAR_VALUE);
        SetFlag<HardEvent::FIX_M>(eventIdsFixToM_[madLoopIdx_ & 1]);
        PostUpdateParams();
    }

    __aicore__ inline BlockMmad() = delete;
    __aicore__ inline BlockMmad(const Params& params)
    {
        hasBias_ = params.isBias;
        l1BufNum_ = params.aL1BufNum;
        scaleFactor_ = params.scaleFactor;
        kSize_ = GetEleFromLayout<decltype(params.layoutA), AttrInfo::SHAPE, AttrInfo::COLUMN, 1>(params.layoutA);
        nSize_ = GetEleFromLayout<decltype(params.layoutC), AttrInfo::SHAPE, AttrInfo::COLUMN, 1>(params.layoutC);
        kL1Size_ = Get<2>(params.tileShapeL1); // 2 in order to obtain k
        auto nBL1Size = Get<1>(params.tileShapeL1);
        kL0Size_ = Get<2>(params.tileShapeL0);                   // 2 in order to obtain k
        bL1Size_ = nBL1Size * Get<3>(params.tileShapeL1);        // 3 in order to obtain kb
        aL1Size_ = Get<0>(params.tileShapeL1) * kL1Size_;        // 0 in order to obtain m
        scaleAL1Size_ = aL1Size_ * scaleFactor_ / GROUP_SIZE_32; // aL1Size is an integer multiple of 32
        scaleBL1Size_ = bL1Size_ * scaleFactor_ / GROUP_SIZE_32;
        InitBuf(nBL1Size);
        for (uint16_t index = 0; index < l1BufNum_; index++) {
            NotifyVector(index);
            SetFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2_[index]);
        }
        SetFlag<HardEvent::MTE1_MTE2>(eventIdsScaleAMte1ToMte2_[0]);
        SetFlag<HardEvent::MTE1_MTE2>(eventIdsScaleAMte1ToMte2_[1]);
        SetFlag<HardEvent::MTE1_MTE2>(eventIdsScaleBMte1ToMte2_[0]);
        SetFlag<HardEvent::MTE1_MTE2>(eventIdsScaleBMte1ToMte2_[1]);
        SetFlag<HardEvent::M_MTE1>(eventIdsMToMte1_[0]);
        SetFlag<HardEvent::M_MTE1>(eventIdsMToMte1_[1]);
        SetFlag<HardEvent::FIX_M>(eventIdsFixToM_[0]);
        SetFlag<HardEvent::FIX_M>(eventIdsFixToM_[1]);
        kTileCount_ = CeilDiv(kSize_, Get<2>(params.tileShapeL1)); // 2 in order to obtain k
    }

    __aicore__ inline ~BlockMmad()
    {
        WaitFlag<HardEvent::MTE1_MTE2>(eventIdsScaleAMte1ToMte2_[0]);
        WaitFlag<HardEvent::MTE1_MTE2>(eventIdsScaleAMte1ToMte2_[1]);
        WaitFlag<HardEvent::MTE1_MTE2>(eventIdsScaleBMte1ToMte2_[0]);
        WaitFlag<HardEvent::MTE1_MTE2>(eventIdsScaleBMte1ToMte2_[1]);
        WaitFlag<HardEvent::M_MTE1>(eventIdsMToMte1_[0]);
        WaitFlag<HardEvent::M_MTE1>(eventIdsMToMte1_[1]);
        WaitFlag<HardEvent::FIX_M>(eventIdsFixToM_[0]);
        WaitFlag<HardEvent::FIX_M>(eventIdsFixToM_[1]);
        for (uint16_t index = 0; index < l1BufNum_; index++) {
            WaitFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2_[index]);
        }
    }

private:
    __aicore__ inline void InitBuf(uint64_t nBL1Size)
    {
        uint64_t l1BufOffsetPart1 = 0;
        uint64_t l1BufOffsetPart2 = L1_BUFFER_HALF_SIZE;

        l1BufferBOffset_[0] = 0UL;
        l1BufOffsetPart1 += bL1Size_ * sizeof(ElementA);
        l1BufferBOffset_[1] = l1BufOffsetPart2;
        l1BufOffsetPart2 += bL1Size_ * sizeof(ElementA);
        if (l1BufNum_ == QUADRUPLE_BUFFER) {
            l1BufferBOffset_[2] = l1BufOffsetPart1;
            l1BufOffsetPart1 += bL1Size_ * sizeof(ElementA);
            l1BufferBOffset_[3] = l1BufOffsetPart2;
            l1BufOffsetPart2 += bL1Size_ * sizeof(ElementA);
        }

        InitBiasBuf(nBL1Size, l1BufOffsetPart1, l1BufOffsetPart2);

        l1BufferAOffset_[0] = l1BufOffsetPart1;
        l1BufOffsetPart1 += aL1Size_ * sizeof(ElementA);
        l1BufferAOffset_[1] = l1BufOffsetPart2;
        l1BufOffsetPart2 += aL1Size_ * sizeof(ElementA);
        if (l1BufNum_ == QUADRUPLE_BUFFER) {
            l1BufferAOffset_[2] = l1BufOffsetPart1;
            l1BufOffsetPart1 += aL1Size_ * sizeof(ElementA);
            l1BufferAOffset_[3] = l1BufOffsetPart2;
            l1BufOffsetPart2 += aL1Size_ * sizeof(ElementA);
        }
        l1BufferScaleBOffset_[0] = l1BufOffsetPart1;
        l1BufOffsetPart1 += scaleBL1Size_ * sizeof(ElementScaleB);
        l1BufferScaleBOffset_[1] = l1BufOffsetPart2;
        l1BufOffsetPart2 += scaleBL1Size_ * sizeof(ElementScaleB);
        l1BufferScaleAOffset_[0] = l1BufOffsetPart1;
        l1BufOffsetPart1 += scaleAL1Size_ * sizeof(ElementScaleB);
        l1BufferScaleAOffset_[1] = l1BufOffsetPart2;
        l1BufOffsetPart2 += scaleAL1Size_ * sizeof(ElementScaleB);
    }

    __aicore__ inline void InitBiasBuf(uint64_t nBL1Size, uint64_t& l1BufOffsetPart1, uint64_t& l1BufOffsetPart2)
    {
        if (hasBias_) {
            uint64_t nBiasL1Size = CeilAlign(nBL1Size, static_cast<uint64_t>(BLOCK_CUBE));
            l1BufferBiasOffset_[0] = l1BufOffsetPart1;
            l1BufOffsetPart1 += nBiasL1Size * sizeof(ElementBias);
            l1BufferBiasOffset_[1] = l1BufOffsetPart2;
            l1BufOffsetPart2 += nBiasL1Size * sizeof(ElementBias);
            if (l1BufNum_ == QUADRUPLE_BUFFER) {
                l1BufferBiasOffset_[2] = l1BufOffsetPart1;
                l1BufOffsetPart1 += nBiasL1Size * sizeof(ElementBias);
                l1BufferBiasOffset_[3] = l1BufOffsetPart2;
                l1BufOffsetPart2 += nBiasL1Size * sizeof(ElementBias);
            }
        }
    }

    __aicore__ inline void WaitForVector(uint64_t bL1BufIdx)
    {
        if (likely(l1BufNum_ == QUADRUPLE_BUFFER)) {
            CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1 + FLAG_ID_MAX);
            CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);
            return;
        }
        if (likely(l1BufNum_ == DOUBLE_BUFFER)) {
            if (bL1BufIdx == 1) {
                CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1 + FLAG_ID_MAX);
            } else {
                CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);
            }
        }
        if (unlikely(l1BufNum_ == 1)) {
            CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(1);
            return;
        }
    }

    __aicore__ inline void NotifyVector(uint64_t bL1BufIdx)
    {
        if (likely(l1BufNum_ == QUADRUPLE_BUFFER)) {
            CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);
            CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);
            return;
        }
        if (likely(l1BufNum_ == DOUBLE_BUFFER)) {
            if (bL1BufIdx == IDX_1) {
                CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);
            } else {
                CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);
            }
        }
        if (unlikely(l1BufNum_ == 1)) {
            CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);
            return;
        }
    }

    __aicore__ inline void PostProcess(uint64_t kLoopIdx)
    {
        NotifyVector(l1BufIdx_);
        SetFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2_[l1BufIdx_]);
        l1BufIdx_ = (l1BufIdx_ + 1) % l1BufNum_;
        if ((kLoopIdx + 1) % scaleFactor_ == 0 || kLoopIdx == (kTileCount_ - 1)) {
            SetFlag<HardEvent::MTE1_MTE2>(eventIdsScaleAMte1ToMte2_[scaleABufIdx_]);
            scaleABufIdx_ = (scaleABufIdx_ + 1) % DOUBLE_BUFFER;
        }
        if ((kLoopIdx + 1) % scaleFactor_ == 0 || kLoopIdx == (kTileCount_ - 1)) {
            SetFlag<HardEvent::MTE1_MTE2>(eventIdsScaleBMte1ToMte2_[scaleBBufIdx_]);
            scaleBBufIdx_ = (scaleBBufIdx_ + 1) % DOUBLE_BUFFER;
        }
    }

    __aicore__ inline void PostUpdateParams()
    {
        madLoopIdx_ += 1;
        totalKLoopIdx_ = 0;
    }

    uint64_t l1BufferAOffset_[4] = {0UL};
    uint64_t l1BufferBOffset_[4] = {0UL};
    uint64_t l1BufferBiasOffset_[4] = {0UL};
    uint64_t l1BufferScaleAOffset_[2] = {0UL};
    uint64_t l1BufferScaleBOffset_[2] = {0UL};
    bool hasBias_;
    uint8_t l1BufIdx_ = 0;
    int64_t madLoopIdx_ = 0;
    int64_t totalKLoopIdx_ = 0;
    uint64_t scaleABufIdx_ = 0;
    uint64_t scaleBBufIdx_ = 0;
    int64_t kSize_;
    int64_t aL1Size_;
    int64_t bL1Size_;
    int64_t scaleAL1Size_;
    int64_t scaleBL1Size_;
    int64_t kL1Size_;
    int64_t kL1Len_;
    int64_t mL1AlignLen_;
    int64_t nL1AlignLen_;
    int64_t scaleFactor_;
    int64_t kL1Offset_;
    uint64_t nSize_;
    uint64_t mL0Len_;
    uint64_t nL0Len_;
    uint64_t kL0Size_;
    uint64_t mL1Len_;
    uint64_t nL1Len_;
    uint64_t kTileCount_;
    uint64_t l1BufNum_;

    static constexpr int32_t BUFFER_L0C_HALF_SHL = 17;
    static constexpr int32_t BUFFER_L0A_HALF_SHL = 15;
    static constexpr int32_t BUFFER_L0B_HALF_SHL = 15;
    static constexpr int32_t GROUP_SIZE_32 = 32;
    static constexpr int32_t SCALE_COPY_GROUP_SIZE = 2;
    static constexpr int32_t SCALE_COPY_DEFAULT_STRIDE = 0;
    static constexpr int32_t SCALE_COPY_DEFAULT_NS_STRIDE = 1;
    static constexpr uint64_t IDX_0 = 0;
    static constexpr uint64_t IDX_1 = 1;
    static constexpr uint64_t IDX_2 = 2;
    static constexpr uint64_t IDX_3 = 3;
    static constexpr uint64_t SYNC_MODE4 = 4;
    static constexpr uint64_t SYNC_AIV_AIC_FLAG = 2;
    static constexpr uint64_t QUADRUPLE_BUFFER = 4;
    static constexpr uint64_t FLAG_ID_MAX = 16;
    static constexpr uint64_t L1_BUFFER_HALF_SIZE = 256 * 1024;
    static constexpr uint64_t DOUBLE_BUFFER = 2;
    static constexpr uint64_t C0_SIZE_B8 = 32;
    static constexpr uint64_t FRACTAL_SIZE = 512; // 16 * 32
    static constexpr uint64_t C0_SIZE_MX_B8 = 2;
    static constexpr uint8_t MAX_AL1_BUF_NUM = 4;
    static constexpr uint64_t FIXP_QUANT_SCALAR_VALUE = 0x42800000; // FP32类型的64的16进制表示
    static constexpr TEventID eventIdsMte1ToMte2_[MAX_AL1_BUF_NUM] = {0, 1, 2, 3};
    static constexpr TEventID eventIdsScaleAMte1ToMte2_[DOUBLE_BUFFER] = {4, 5};
    static constexpr TEventID eventIdsScaleBMte1ToMte2_[DOUBLE_BUFFER] = {6, 7};
    static constexpr TEventID eventIdsMToMte1_[2] = {0, 1};
    static constexpr TEventID eventIdsMte1ToM_[2] = {0, 1};
    static constexpr TEventID eventIdsFixToM_[2] = {0, 1};
};
} // namespace Cmct::Gemm::Block

#endif