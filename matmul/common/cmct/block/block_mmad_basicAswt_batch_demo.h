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
 * \file block_mmad_basicAswt_batch_demo.h
 * \brief
 */

#ifndef MATMUL_BLOCK_BLOCK_MMAD_BASICASWT_BATCH_DEMO_H
#define MATMUL_BLOCK_BLOCK_MMAD_BASICASWT_BATCH_DEMO_H
#include "./block_mmad.h"
#include "../utils/common_utils.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../policy/dispatch_policy.h"
#include "include/experimental/tensor_api/tensor.h"

namespace Cmct {
namespace Gemm {
namespace Block {

// 自定义mmadTrait内部的vaule类型
constexpr AscendC::Te::MmadTrait MMAD_TRAIT{0, false, false, true, AscendC::Te::MmadType::NORMAL}; // disableGemv=true
struct MmadMmTraitConfig {                                                                         // 自定义Trait类
    using TraitType = AscendC::Te::MmadTrait;
    static constexpr const TraitType value = MMAD_TRAIT;
};

template <
    class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_,
    class BiasType_, class TileCopy_>
class BlockMmad<
    DispatchPolicy_, L1TileShape_, L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_,
    AscendC::Std::enable_if_t<
        AscendC::Std::is_base_of_v<BatchMatmulBasicAswtDemo<>, DispatchPolicy_>>> {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using BiasType = BiasType_;
    using A_T = typename AType::T;
    using B_T = typename BType::T;
    using C_T = typename CType::T;
    using Bias_T = typename BiasType::T;

    using MakeLayoutAL1 =
        AscendC::Std::conditional_t<AType::isTrans, AscendC::Te::ZnLayoutFormat<A_T>, AscendC::Te::NzLayoutFormat<A_T>>;
    using MakeLayoutBL1 =
        AscendC::Std::conditional_t<BType::isTrans, AscendC::Te::ZnLayoutFormat<B_T>, AscendC::Te::NzLayoutFormat<B_T>>;

    using DispatchPolicy = DispatchPolicy_;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using TupleL1L0Shape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    uint64_t m_{1};
    uint64_t n_{1};
    uint64_t k_{1};
    uint64_t blkK_{1};
    uint64_t kAlign_{1};
    uint64_t l1BufNum_{1};
    uint64_t kL1Iter_{0};
    uint64_t mL1_{1};
    uint64_t nL1_{1};
    uint64_t kL1_{1};
    bool isSplitSingleK_{false};
    uint64_t baseM_{16};
    uint64_t baseN_{16};
    uint64_t baseK_{16};
    bool isBias_{false};
    uint64_t sliceM_{1};
    uint64_t srcNdStride_{1};
    int64_t innerBatch_{1};
    constexpr static uint64_t BUFFER_NUM = 2;
    constexpr static uint64_t SPLIT_M_ALIGN = 2;
    constexpr static uint64_t HALF_L0_SIZE = L0A_SIZE / DOUBLE_BUFFER_COUNT / sizeof(A_T);
    constexpr static uint64_t HALF_L0C_SIZE = AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER_COUNT / sizeof(float);
    // C0_SIZE equals 8 in order to adapt to the fp32 matrix
    constexpr static int32_t C0_SIZE = AscendC::AuxGetC0Size<typename AType::T>();
    constexpr static int32_t BIAS_C0 = AscendC::AuxGetC0Size<typename BiasType::T>();
    constexpr static uint64_t HALF_L1_SIZE = AscendC::TOTAL_L1_SIZE / DOUBLE_BUFFER_COUNT / sizeof(A_T);
    // Set unitflag state: 3 = final accumulation, 2 = non-final accumulation
    constexpr static uint32_t FINAL_ACCUMULATION = 3;
    constexpr static uint32_t NON_FINAL_ACCUMULATION = 2;
    constexpr static uint64_t BLOCK_BYTE_SIZE = 32;
    uint64_t abL1LoopCnt_{0};
    uint64_t l0PingPong_{0};
    uint64_t l0cPingPong_{0};
    bool enableL0cPingPong_{false};
    bool splitM_{false};
    uint64_t fullLoadMode_{0};

    struct L1Params {
        uint64_t mL1;
        uint64_t nL1;
        uint64_t kL1;
        uint64_t l1BufNum;
    };

    __aicore__ inline BlockMmad()
    {
        if ASCEND_IS_AIC {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ZERO_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(FIRST_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SECOND_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(THIRD_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ZERO_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(FIRST_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(SIXTH_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(SEVENTH_FLAG);
        }
    }

    __aicore__ inline ~BlockMmad()
    {
        if ASCEND_IS_AIC {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(FIRST_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SECOND_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(THIRD_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(FIRST_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(SIXTH_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(SEVENTH_FLAG);
        }
    }

public:
    template <uint64_t FULL_LOAD_MODE_ = B_FULL_LOAD_MODE>
    __aicore__ inline void Init(
        const TupleShape& shape, const TupleShape& tileL1, const TupleShape& tileL0, bool isBias, uint64_t l1BufNum,
        bool l0cDB, const AscendC::Shape<int64_t, int64_t, int64_t>& nonContinuousParam, bool isSplitSingleK = false)
    {
        m_ = Get<DIMENSION_M>(shape);
        n_ = Get<DIMENSION_N>(shape);
        k_ = Get<DIMENSION_K>(shape);
        blkK_ = Get<DIMENSION_K>(shape);
        mL1_ = Get<DIMENSION_M>(tileL1);
        nL1_ = Get<DIMENSION_N>(tileL1);
        kL1_ = Get<DIMENSION_K>(tileL1);
        isSplitSingleK_ = isSplitSingleK;
        baseM_ = Get<DIMENSION_M>(tileL0);
        baseN_ = Get<DIMENSION_N>(tileL0);
        baseK_ = Get<DIMENSION_K>(tileL0);
        kAlign_ = Cmct::Gemm::Align(blkK_, AscendC::BLOCK_CUBE);
        isBias_ = isBias;
        l1BufNum_ = l1BufNum;
        enableL0cPingPong_ = l0cDB;
        // // init tensor
        // if (isBias_) {
        //     // l1Loca以A_T为单位
        //     biasL1Offset_ = nL1_ * sizeof(Bias_T) / sizeof(A_T) * l1BufNum_;
        // }
        if constexpr (FULL_LOAD_MODE_ == A_FULL_LOAD_MODE) {
            // A全载
            aL1OneBuffer_ = mL1_ * kAlign_;
            // bL1Init_ = biasL1Offset_ + aL1OneBuffer_;
        } else {
            // 非全载和B全载
            aL1OneBuffer_ = mL1_ * kL1_;
            // bL1Init_ = biasL1Offset_ + aL1OneBuffer_ * l1BufNum_;
        }
        // 当前B全载后续未用到bL1OneBuffer_
        if constexpr (FULL_LOAD_MODE_ == B_FULL_LOAD_MODE) {
            bL1OneBuffer_ = nL1_ * kAlign_;
        } else {
            bL1OneBuffer_ = nL1_ * kL1_;
        }
        fullLoadMode_ = FULL_LOAD_MODE_;
        kL1Iter_ = CeilDiv(blkK_, kL1_);
        l0PingPong_ = 0;
        abL1LoopCnt_ = 0;
        l0cPingPong_ = 0;
        sliceM_ = Get<0>(nonContinuousParam);
        srcNdStride_ = Get<1>(nonContinuousParam);
        innerBatch_ = Get<2>(nonContinuousParam);
    }

    __aicore__ inline void SetDualParam(bool splitM)
    {
        splitM_ = splitM;
    }

    template <typename TensorC, typename TensorA, typename TensorB, typename TensorBias>
    __aicore__ inline void operator()(TensorC gmC, TensorA gmA, TensorB gmB, TensorBias gmBias, TupleL1L0Shape tileShape, bool isFirstTile)
    {   
        // m0 n0
        uint64_t curM = Get<MNK_M0>(tileShape);
        uint64_t curN = Get<MNK_N0>(tileShape);
        uint64_t ml1Align = Cmct::Gemm::Align(curM, AscendC::BLOCK_CUBE);
        uint64_t nl1Align = Cmct::Gemm::Align(curN, AscendC::BLOCK_CUBE);
        uint64_t l0cOffset = (l0cPingPong_ & 0x1) * HALF_L0C_SIZE;
        if (enableL0cPingPong_) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cPingPong_ & 0x1);
        }
        kL1_ = Min(k_, kL1_);

        // LoC搬出
        auto layoutL0C = AscendC::Te::MakeL0CLayout(curM, curN);
        auto tensorL0C =
            AscendC::Te::MakeTensor(AscendC::Te::MakeL0CmemPtr<float>(l0cOffset * sizeof(float)), layoutL0C);

        kL1Iter_ = CeilDiv(k_, kL1_);
        // bool isFirstLoopKL1Half = false;
        // uint64_t curKL1Iter = kL1Iter_;
        // // 若stepK>=2,则开启首轮减半
        // if (isFirstTile && kL1_ / baseK_ >= NUM_TWO) {
        //     isFirstLoopKL1Half = true;
        //     curKL1Iter++;
        // }
        uint64_t kL1OffsetLength = 0;
        for (uint64_t iter0 = 0; iter0 < kL1Iter_; ++iter0) {
            auto curKL1 = (iter0 + 1 == kL1Iter_) ? (k_ - kL1OffsetLength) : kL1_;
            // //前两轮将搬运量减半，提前mmad计算
            // if (isFirstLoopKL1Half) {
            //     if (iter0 == 0) {
            //         curKL1 = CeilAlign(kL1_ / NUM_TWO, AscendC::BLOCK_CUBE);
            //     } else if (iter0 == 1) {
            //         curKL1 = kL1_ - kL1OffsetLength;
            //     }
            // }
            // A搬运数据到L1，开启4buffer
            uint64_t l1BufId = abL1LoopCnt_ & (l1BufNum_ - 1);
            // uint64_t offsetAl1 = biasL1Offset_ + aL1OneBuffer_ * l1BufId; 
            // 普通模板-2buffer-AL1搬入偏移位置：*AL1Ping*-BL1Ping-BiasPing|*AL1Pong*-BL1Pong-BiasPong
            // 普通模板-4buffer-AL1搬入偏移位置: *AL1Ping-AL1Pong*-BL1Ping-BL1Pong-BiasPing-BiasPong
            uint64_t offsetAl1 = (DispatchPolicy::fullLoadMode == 0 && l1BufNum_ == DOUBLE_BUFFER_COUNT) ?
                                 (HALF_L1_SIZE * l1BufId) :
                                 aL1OneBuffer_ * l1BufId;

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            uint64_t biasBufId = abL1LoopCnt_ & 0x1;

            // 普通模板-2buffer-BL1搬入偏移位置：AL1Ping-*BL1Ping*-BiasPing|AL1Pong-*BL1Pong*-BiasPong
            // 普通模板-4buffer-BL1搬入偏移位置: AL1Ping-AL1Pong-*BL1Ping-BL1Pong*-BiasPing-BiasPong
            uint64_t offsetBl1 = (l1BufNum_ == DOUBLE_BUFFER_COUNT) ?
                                     (HALF_L1_SIZE * l1BufId + aL1OneBuffer_) :
                                     (aL1OneBuffer_ * l1BufNum_ + bL1OneBuffer_ * l1BufId);
            // uint64_t offsetBl1 = bL1Init_ + bL1OneBuffer_ * l1BufId;

            // A GM->L1
            auto layoutAL1 = MakeLayoutAL1{}(static_cast<int64_t>(curM), static_cast<int64_t>(curKL1));
            auto copyGM2L1 = AscendC::Te::MakeCopy(AscendC::Te::CopyGM2L1{});
            auto tensorAL1 =
                AscendC::Te::MakeTensor(AscendC::Te::MakeL1memPtr<A_T>(offsetAl1 * sizeof(A_T)), layoutAL1);
            // 先切片
            auto gmTileA = gmA(AscendC::Te::MakeCoord(0, iter0 * kL1_), AscendC::Te::MakeShape(curM, curKL1));
            // 拷贝AL1
            AscendC::Te::Copy(copyGM2L1, tensorAL1, gmTileA);

            auto tensorBiasL1 = AscendC::Te::MakeTensor(
                AscendC::Te::MakeL1memPtr<Bias_T>(0UL), AscendC::Te::MakeNDLayout<Bias_T>(1UL, 0UL));
            // 非全载
            if (isBias_ && iter0 == 0) {
                auto layoutBiasL1 = AscendC::Te::MakeNDLayout<Bias_T>(1UL, curN);
                // uint64_t biasOffset = nL1_ * l1BufId;
                // 普通模板-2buffer-Bias搬入偏移位置：AL1Ping-BL1Ping-*BiasPing*|AL1Pong-BL1Pong-*BiasPong*
                // 普通模板-4buffer-Bias搬入偏移位置: AL1Ping-AL1Pong-BL1Ping-BL1Pong-*BiasPing-BiasPong*
                uint64_t biasOffset = (l1BufNum_ == DOUBLE_BUFFER_COUNT) ?
                                          HALF_L1_SIZE * l1BufId + aL1OneBuffer_ + bL1OneBuffer_ :
                                          aL1OneBuffer_ * l1BufNum_ + bL1OneBuffer_ * l1BufNum_ + nL1_ * l1BufId * sizeof(Bias_T);
                biasOffset += (l1BufNum_ == DOUBLE_BUFFER_COUNT) ? 0 : nL1_ * l1BufId * sizeof(Bias_T);
                tensorBiasL1 = AscendC::Te::MakeTensor(
                    AscendC::Te::MakeL1memPtr<Bias_T>(biasOffset * sizeof(Bias_T)), layoutBiasL1);
                AscendC::Te::Copy(copyGM2L1, tensorBiasL1, gmBias);
            }

            // B GM->L1
            auto layoutBL1 = MakeLayoutBL1{}(static_cast<int64_t>(curKL1), static_cast<int64_t>(curN));
            auto tensorBL1 =
                AscendC::Te::MakeTensor(AscendC::Te::MakeL1memPtr<B_T>(offsetBl1 * sizeof(B_T)), layoutBL1);
            // 先切片
            auto gmTileB = gmB(AscendC::Te::MakeCoord(iter0 * kL1_, 0), AscendC::Te::MakeShape(curKL1, curN));
            // 拷贝BL1
            AscendC::Te::Copy(copyGM2L1, tensorBL1, gmTileB);

            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);

            kL1OffsetLength += curKL1;
            uint64_t kL0Iter = (curKL1 + baseK_ - 1) / baseK_;

            for (uint64_t iter1 = 0; iter1 < kL0Iter; ++iter1) {
                uint64_t curK0 = (iter1 + 1 == kL0Iter) ? (curKL1 - iter1 * baseK_) : baseK_;
                uint64_t l0Offset = HALF_L0_SIZE * (l0PingPong_ & 0x1);
                uint64_t mte1Flag = ((l0PingPong_ & 0x1) + SIXTH_FLAG);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<uint16_t>(mte1Flag));
                offsetAl1 += AType::isTrans ? baseK_ * C0_SIZE : ml1Align * baseK_;
                // A L1->L0
                auto copyL12L0 = AscendC::Te::MakeCopy(AscendC::Te::CopyL12L0{});
                auto layoutAL0 = AscendC::Te::MakeNzLayout<A_T>(curM, curK0);
                auto tensorAL0 =
                    AscendC::Te::MakeTensor(AscendC::Te::MakeL0AmemPtr<A_T>(l0Offset * sizeof(A_T)), layoutAL0);
                auto tensorBlockAL1 =
                    tensorAL1(AscendC::Te::MakeCoord(0, iter1 * baseK_), AscendC::Te::MakeShape(curM, curK0));
                AscendC::Te::Copy(copyL12L0, tensorAL0, tensorBlockAL1);

                // Bias L1->L0
                // fp32 need to two parts merge, so align to (nl1Align / 8, 2)
                uint64_t btAlign = AscendC::BLOCK_CUBE / BIAS_C0;
                uint64_t nl1Align = Cmct::Gemm::Align(curN, AscendC::BLOCK_CUBE);
                // uint16_t burstLength = Cmct::Gemm::Align(nl1Align / BIAS_C0, btAlign);
                auto layoutBiasL0 = AscendC::Te::MakeNDLayout<float>(1UL, nl1Align);
                auto biasOffset = baseN_ * biasBufId;
                auto tensorBiasL0 = AscendC::Te::MakeTensor(
                    AscendC::Te::MakeBiasmemPtr<float>(biasOffset * sizeof(float)), layoutBiasL0);
                if (NeedBias(iter0, iter1)) {
                    auto copyL12BT = AscendC::Te::MakeCopy(AscendC::Te::CopyL12BT{});
                    AscendC::Te::Copy(copyL12BT, tensorBiasL0, tensorBiasL1);
                }

                // B L1->L0
                auto layoutBL0 = AscendC::Te::MakeZnLayout<B_T>(curK0, curN);
                auto tensorBL0 =
                    AscendC::Te::MakeTensor(AscendC::Te::MakeL0BmemPtr<B_T>(l0Offset * sizeof(B_T)), layoutBL0);
                auto tensorBlockBL1 =
                    tensorBL1(AscendC::Te::MakeCoord(iter1 * baseK_, 0), AscendC::Te::MakeShape(curK0, curN));
                AscendC::Te::Copy(copyL12L0, tensorBL0, tensorBlockBL1);

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<uint16_t>(mte1Flag));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<uint16_t>(mte1Flag));

                // 原mmad参数
                AscendC::Te::MmadParams mmadParams;
                mmadParams.m = curM;
                mmadParams.n = curN;
                mmadParams.k = curK0;
                mmadParams.unitFlag =
                    enableL0cPingPong_ ?
                        0 :
                        ((iter0 + 1 == kL1Iter_ && iter1 + 1 == kL0Iter) ? FINAL_ACCUMULATION : NON_FINAL_ACCUMULATION);
                mmadParams.cmatrixInitVal = (iter0 == 0 && iter1 == 0 && !isBias_);
                // 传入自定义Trait类型
                if (NeedBias(iter0, iter1)) {
                    AscendC::Te::Mad(
                        AscendC::Te::MmadAtom<AscendC::Te::MmadTraits<AscendC::Te::MmadOperation, MmadMmTraitConfig>>{},
                        tensorL0C, tensorAL0, tensorBL0, tensorBiasL0, mmadParams);
                } else {
                    AscendC::Te::Mad(
                        AscendC::Te::MmadAtom<AscendC::Te::MmadTraits<AscendC::Te::MmadOperation, MmadMmTraitConfig>>{},
                        tensorL0C, tensorAL0, tensorBL0, mmadParams);
                }

                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<uint16_t>(mte1Flag));
                l0PingPong_++;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
            abL1LoopCnt_++;
        }
        if (enableL0cPingPong_) {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0cPingPong_ & 0x1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0cPingPong_ & 0x1);
        }

        // 数据搬出到GM
        AscendC::Te::FixpipeParams fixpParams;
        fixpParams.unitFlag = enableL0cPingPong_ ? 0 : FINAL_ACCUMULATION;
        auto copyL0C2GM = AscendC::Te::MakeCopy(AscendC::Te::CopyL0C2GM{});
        AscendC::Te::Copy(copyL0C2GM, gmC, tensorL0C, fixpParams);

        if (enableL0cPingPong_) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0cPingPong_ & 0x1);
            l0cPingPong_++;
        }
    }

private:
    __aicore__ inline bool NeedBias(uint64_t kIter0, uint64_t kIter1)
    {
        return isBias_ && kIter0 == 0 && kIter1 == 0;
    }

private:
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
    constexpr static uint16_t NUM_TWO = 2;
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