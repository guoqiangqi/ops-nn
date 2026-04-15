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
 * \file block_mmad_streamk.h
 * \brief
 */

#ifndef INCLUDE_MATMUL_BLOCK_BLOCK_MMAD_STREAMK_DEMO_H
#define INCLUDE_MATMUL_BLOCK_BLOCK_MMAD_STREAMK_DEMO_H
#include "./block_mmad.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../policy/dispatch_policy.h"
#include "include/tensor_api/tensor.h"

namespace Cmct {
namespace Gemm {
namespace Block {

constexpr AscendC::Te::MmadTrait MMAD_TRAIT{0, false, false, true, AscendC::Te::MmadType::NORMAL};
struct MmadMmTraitConfig {
    using TraitType = AscendC::Te::MmadTrait;
    static constexpr const TraitType value = MMAD_TRAIT;
};

template <
    class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_,
    class BiasType_, class TileCopy_>
class BlockMmad<
    DispatchPolicy_, L1TileShape_, L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_,
    AscendC::Std::enable_if_t<
        AscendC::Std::is_base_of_v<MatmulMultiBlockWithStreamKDemo<MatMulL0C2Out::ON_THE_FLY>, DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<MatmulMultiBlockWithStreamKDemo<MatMulL0C2Out::ND_FIXPIPE_1_2>, DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<
            MatmulMultiBlockWithStreamKDemo<MatMulL0C2Out::ON_THE_FLY, OP_TYPE_RELU>, DispatchPolicy_> ||
        AscendC::Std::is_base_of_v<
            MatmulMultiBlockWithStreamKDemo<MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_RELU>, DispatchPolicy_>>> {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using BiasType = BiasType_;
    using A_T = typename AType::T;
    using B_T = typename BType::T;
    using C_T = typename CType::T;
    using Bias_T = typename BiasType::T;
    using DispatchPolicy = DispatchPolicy_;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    uint64_t m_;
    uint64_t n_;
    uint64_t k_;
    uint64_t mL1_{1};
    uint64_t nL1_{1};
    uint64_t kL1_{1};
    uint64_t baseM_{16};
    uint64_t baseN_{16};
    uint64_t baseK_{16};

    bool isBias_{false};
    constexpr static uint64_t BUFFER_NUM = 2;
    constexpr static uint64_t HALF_L0_SIZE = L0A_SIZE / BUFFER_NUM / sizeof(A_T);
    // C0_SIZE equals 8 in order to adapt to the fp32 matrix
    constexpr static int32_t C0_SIZE = AscendC::AuxGetC0Size<typename AType::T>();
    constexpr static int32_t BIAS_C0 = AscendC::AuxGetC0Size<typename BiasType::T>();
    constexpr static uint64_t halfL0Size_ = L0AUF_SIZE / BUFFER_NUM / sizeof(A_T);
    // Set unitflag state: 3 = final accumulation, 2 = non-final accumulation
    constexpr static uint32_t FINAL_ACCUMULATION = 3;
    constexpr static uint32_t NON_FINAL_ACCUMULATION = 2;
    uint64_t abL1LoopCnt_{0};
    uint64_t l0PingPong_{0};

    using MakeLayoutAL1 = AscendC::Std::conditional_t<
        AType::isTrans, AscendC::Te::FrameLayoutFormat<AscendC::Te::ZnLayoutPtn, AscendC::Std::Int<C0_SIZE>>,
        AscendC::Te::FrameLayoutFormat<AscendC::Te::NzLayoutPtn, AscendC::Std::Int<C0_SIZE>>>;
    using MakeLayoutBL1 = AscendC::Std::conditional_t<
        BType::isTrans, AscendC::Te::FrameLayoutFormat<AscendC::Te::ZnLayoutPtn, AscendC::Std::Int<C0_SIZE>>,
        AscendC::Te::FrameLayoutFormat<AscendC::Te::NzLayoutPtn, AscendC::Std::Int<C0_SIZE>>>;

    __aicore__ inline BlockMmad()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ZERO_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(FIRST_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SECOND_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(THIRD_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(FOURTH_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(FIFTH_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SIXTH_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SEVENTH_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ZERO_FLAG);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(FIRST_FLAG);
    }

    __aicore__ inline ~BlockMmad()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ZERO_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(FIRST_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SECOND_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(THIRD_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(FOURTH_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(FIFTH_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SIXTH_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SEVENTH_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ZERO_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(FIRST_FLAG);
    }

public:
    __aicore__ inline void Init(
        const TupleShape& shape, const TupleShape& tileL1, const TupleShape& tileL0, bool isBias)
    {
        m_ = Get<DIMENSION_M>(shape);
        n_ = Get<DIMENSION_N>(shape);
        k_ = Get<DIMENSION_K>(shape);

        mL1_ = Get<DIMENSION_M>(tileL1);
        nL1_ = Get<DIMENSION_N>(tileL1);
        kL1_ = Get<DIMENSION_K>(tileL1);

        baseM_ = Get<DIMENSION_M>(tileL0);
        baseN_ = Get<DIMENSION_N>(tileL0);
        baseK_ = Get<DIMENSION_K>(tileL0);
        isBias_ = isBias;
        // init tensor
        if (isBias_) {
            biasL1Offset_ = nL1_ * sizeof(Bias_T) * BUFFER_NUM;
        }
        aL1OneBuffer_ = mL1_ * kL1_;
        bL1Init_ = biasL1Offset_ + aL1OneBuffer_ * BUFFER_NUM;
        bL1OneBuffer_ = nL1_ * kL1_;
        l0PingPong_ = 0;
        abL1LoopCnt_ = 0;
    }

    template <typename TensorC, typename TensorA, typename TensorB, typename TensorBias, typename TensorWorkspace>
    __aicore__ inline void operator()(
        TensorC gmC, TensorA gmA, TensorB gmB, TensorBias gmBias, TensorWorkspace gmWorkspace, TupleShape tileShape,
        int64_t kCntIndex, bool checkIsSkScene, bool nzFlag)
    {
        // mL1_ == ml0, nL1_ == nl0
        uint64_t curML1 = Get<0>(tileShape);
        uint64_t curNL1 = Get<1>(tileShape);
        uint64_t curSingleCoreK = Get<2>(tileShape);
        uint64_t curKL1Iter = (curSingleCoreK + kL1_ - 1) / kL1_;
        uint64_t ml1Align = Cmct::Gemm::Align(curML1, AscendC::BLOCK_CUBE);
        uint64_t nl1Align = Cmct::Gemm::Align(curNL1, AscendC::BLOCK_CUBE);
        AscendC::MmadParams mmadParams;
        mmadParams.m = curML1;
        mmadParams.n = curNL1;
        mmadParams.disableGemv = true;
        uint64_t l0cOffset = 0;
        auto layoutL0C = AscendC::Te::FrameLayoutFormat<
            AscendC::Te::ZnLayoutPtn, AscendC::Std::Int<AscendC::AuxGetC0Size<float>()>>{}(curML1, curNL1);
        auto tensorL0C =
            AscendC::Te::MakeTensor(AscendC::Te::MakeL0CmemPtr<float>(l0cOffset * sizeof(float)), layoutL0C);
        for (uint64_t iter0 = 0; iter0 < curKL1Iter; ++iter0) {
            uint64_t curKL1 = (iter0 + 1 == curKL1Iter) ? (curSingleCoreK - iter0 * kL1_) : kL1_;
            // switch on pingpong, now only support double buffer in streamk
            uint64_t l1BufId = abL1LoopCnt_ & (BUFFER_NUM - 1);
            uint64_t offsetA = AType::isTrans ? iter0 * kL1_ * m_ : iter0 * kL1_;
            uint64_t offsetAl1 = biasL1Offset_ + aL1OneBuffer_ * l1BufId;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            auto copyGM2L1 = AscendC::Te::MakeCopy(AscendC::Te::CopyGM2L1());
            uint64_t biasBufId = abL1LoopCnt_ & 0x1;
            auto layoutBiasL1 = AscendC::Te::MakeFrameLayout<AscendC::Te::NDLayoutPtn>(1UL, curNL1);
            auto tensorBiasL1 = AscendC::Te::MakeTensor(
                AscendC::Te::MakeL1memPtr<Bias_T>(nL1_ * l1BufId * sizeof(Bias_T)), layoutBiasL1);
            if (isBias_ && iter0 == 0 && kCntIndex == 0) {
                AscendC::Te::Copy(copyGM2L1, tensorBiasL1, gmBias);
            }

            auto layoutAL1 = MakeLayoutAL1{}(static_cast<int64_t>(curML1), static_cast<int64_t>(curKL1));
            auto tensorAL1 =
                AscendC::Te::MakeTensor(AscendC::Te::MakeL1memPtr<A_T>(offsetAl1 * sizeof(A_T)), layoutAL1);
            auto gmAL1 = gmA(AscendC::Te::MakeCoord(0, iter0 * kL1_), AscendC::Te::MakeShape(curML1, curKL1));
            AscendC::Te::Copy(copyGM2L1, tensorAL1, gmAL1);

            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);

            uint64_t offsetBl1 = bL1Init_ + bL1OneBuffer_ * l1BufId;
            // bl1Local = l1Local_[bL1Init_ + bL1OneBuffer_ * l1BufId];
            uint64_t offsetB = BType::isTrans ? iter0 * kL1_ : iter0 * kL1_ * n_;
            if (nzFlag) {
                if constexpr (BType::isTrans) {
                    offsetB = iter0 * kL1_ * Cmct::Gemm::Align(n_, AscendC::BLOCK_CUBE);
                } else {
                    offsetB = iter0 * kL1_ * C0_SIZE;
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId + L1_EVENT_ID_OFFSET);
            auto layoutBL1 = MakeLayoutBL1{}(static_cast<int64_t>(curKL1), static_cast<int64_t>(curNL1));
            auto tensorBL1 =
                AscendC::Te::MakeTensor(AscendC::Te::MakeL1memPtr<B_T>(offsetBl1 * sizeof(B_T)), layoutBL1);
            auto gmBL1 = gmB(AscendC::Te::MakeCoord(iter0 * kL1_, 0), AscendC::Te::MakeShape(curKL1, curNL1));
            AscendC::Te::Copy(copyGM2L1, tensorBL1, gmBL1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId + L1_EVENT_ID_OFFSET);

            uint64_t kL0Iter = (curKL1 + baseK_ - 1) / baseK_;
            for (uint64_t iter1 = 0; iter1 < kL0Iter; ++iter1) {
                auto CopyL12L0A = AscendC::Te::MakeCopy(AscendC::Te::CopyL12L0A{});
                uint64_t curK0 = (iter1 + 1 == kL0Iter) ? (curKL1 - iter1 * baseK_) : baseK_;
                uint64_t l0Offset = HALF_L0_SIZE * (l0PingPong_ & 0x1);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0PingPong_ & 0x1);
                auto layoutAL0 =
                    AscendC::Te::MakeFrameLayout<AscendC::Te::NzLayoutPtn, AscendC::Std::Int<C0_SIZE>>(curML1, curK0);
                auto tensorAL0 =
                    AscendC::Te::MakeTensor(AscendC::Te::MakeL0AmemPtr<A_T>(l0Offset * sizeof(A_T)), layoutAL0);
                auto tensorBlockAL1 =
                    tensorAL1(AscendC::Te::MakeCoord(0, iter1 * baseK_), AscendC::Te::MakeShape(curML1, curK0));
                AscendC::Te::Copy(CopyL12L0A, tensorAL0, tensorBlockAL1);
                if (iter1 == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId + L1_EVENT_ID_OFFSET);
                }
                uint64_t btAlign = AscendC::BLOCK_CUBE / BIAS_C0;
                auto layoutBiasL0 = AscendC::Te::MakeFrameLayout<AscendC::Te::NDLayoutPtn>(1UL, nl1Align);
                auto tensorBiasL0 = AscendC::Te::MakeTensor(
                    AscendC::Te::MakeBiasmemPtr<float>(nL1_ * biasBufId * sizeof(float)), layoutBiasL0);
                // copy bias to biastable
                if (NeedBias(iter0, iter1, kCntIndex)) {
                    auto copyL12BT = AscendC::Te::MakeCopy(AscendC::Te::CopyL12BT{});
                    AscendC::Te::Copy(copyL12BT, tensorBiasL0, tensorBiasL1);
                }

                uint64_t offsetBl1 = BType::isTrans ? iter1 * baseK_ * nl1Align : iter1 * baseK_ * C0_SIZE;
                auto CopyL12L0B = AscendC::Te::MakeCopy(AscendC::Te::CopyL12L0B{});
                auto layoutBL0 =
                    AscendC::Te::MakeFrameLayout<AscendC::Te::ZnLayoutPtn, AscendC::Std::Int<C0_SIZE>>(curK0, curNL1);
                auto tensorBL0 =
                    AscendC::Te::MakeTensor(AscendC::Te::MakeL0BmemPtr<B_T>(l0Offset * sizeof(B_T)), layoutBL0);
                auto tensorBlockBL1 =
                    tensorBL1(AscendC::Te::MakeCoord(iter1 * baseK_, 0), AscendC::Te::MakeShape(curK0, curNL1));
                AscendC::Te::Copy(CopyL12L0B, tensorBL0, tensorBlockBL1);
                // CopyInB2(l0bLocal_[l0Offset], bl1Local[offsetBl1], curNL1, curKL1, curK0);

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0PingPong_ & 0x1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0PingPong_ & 0x1);
                mmadParams.k = curK0;
                mmadParams.unitFlag =
                    (iter0 + 1 == curKL1Iter && iter1 + 1 == kL0Iter) ? FINAL_ACCUMULATION : NON_FINAL_ACCUMULATION;
                mmadParams.cmatrixInitVal = (iter0 == 0 && iter1 == 0 && (!isBias_ || (isBias_ && kCntIndex != 0)));

                if (NeedBias(iter0, iter1, kCntIndex)) {
                    mmadParams.cmatrixSource = true;
                    AscendC::Te::Mmad(
                        AscendC::Te::MmadAtom<AscendC::Te::MmadTraits<AscendC::Te::MmadOperation, MmadMmTraitConfig>>{},
                        tensorL0C, tensorAL0, tensorBL0, tensorBiasL0, mmadParams);
                } else {
                    mmadParams.cmatrixSource = false;
                    AscendC::Te::Mmad(
                        AscendC::Te::MmadAtom<AscendC::Te::MmadTraits<AscendC::Te::MmadOperation, MmadMmTraitConfig>>{},
                        tensorL0C, tensorAL0, tensorBL0, mmadParams);
                }

                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0PingPong_ & 0x1);
                l0PingPong_++;
            }
            if (iter0 + 1 == curKL1Iter) {
                auto CopyL0C2GM = AscendC::Te::MakeCopy(AscendC::Te::CopyL0C2GM{});
                if (checkIsSkScene) {
                    AscendC::Te::Copy(
                        CopyL0C2GM, gmWorkspace, tensorL0C, AscendC::Te::FixpipeParams(FINAL_ACCUMULATION));
                } else {
                    AscendC::Te::Copy(CopyL0C2GM, gmC, tensorL0C, AscendC::Te::FixpipeParams(FINAL_ACCUMULATION));
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId + L1_EVENT_ID_OFFSET);
            abL1LoopCnt_++;
        }
    }

    __aicore__ inline bool NeedBias(uint64_t kIter0, uint64_t kIter1, int64_t kCntIndex)
    {
        return isBias_ && kIter0 == 0 && kIter1 == 0 && kCntIndex == 0;
    }

private:
    constexpr static uint16_t L1_EVENT_ID_OFFSET = 4;
    constexpr static uint16_t DIMENSION_M = 0;
    constexpr static uint16_t DIMENSION_N = 1;
    constexpr static uint16_t DIMENSION_K = 2;
    constexpr static uint16_t ZERO_FLAG = 0;
    constexpr static uint16_t FIRST_FLAG = 1;
    constexpr static uint16_t SECOND_FLAG = 2;
    constexpr static uint16_t THIRD_FLAG = 3;
    constexpr static uint16_t FOURTH_FLAG = 4;
    constexpr static uint16_t FIFTH_FLAG = 5;
    constexpr static uint16_t SIXTH_FLAG = 6;
    constexpr static uint16_t SEVENTH_FLAG = 7;
    constexpr static uint16_t M_ALIGN = 16;
    constexpr static uint16_t TWO_ALIGN = 2;
    constexpr static int32_t BT_SIZE = 4096;
    uint64_t biasL1Offset_ = 0;
    uint64_t bL1Init_ = 0;
    uint64_t aL1OneBuffer_ = 0;
    uint64_t bL1OneBuffer_ = 0;
    AscendC::LocalTensor<A_T> l0aLocal_{AscendC::TPosition::A2, 0, L0A_SIZE};
    AscendC::LocalTensor<B_T> l0bLocal_{AscendC::TPosition::B2, 0, L0B_SIZE};
    AscendC::LocalTensor<float> c1Local_{AscendC::TPosition::CO1, 0, AscendC::TOTAL_L0C_SIZE};
    AscendC::LocalTensor<float> biasBt_{AscendC::TPosition::C2, 0, BT_SIZE};
    AscendC::LocalTensor<A_T> l1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
#endif