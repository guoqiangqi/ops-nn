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
 * \file block_mmad_fma_mul.h
 * \brief fp32高精度模式vector FMA矩阵乘: C[i][j:j+64] += A[i][k] * B[k][j:j+64], regbase大小256B, fp32一次处理64个数;
 *        baseN不足64时由maskReg控制仅前nBub个lane参与计算, 超过64时按FMA_BLOCK_N分轮计算
 */

#pragma once
#include "./block_mmad.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../policy/dispatch_policy.h"

namespace Cmct {
namespace Gemm {
namespace Block {
template <class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_, class BiasType_,
          class TileCopy_>
class BlockMmad<MatmulFmaMul<>, L1TileShape_, L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_> {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using A_T = typename AType::T;
    using B_T = typename BType::T;
    using C_T = typename CType::T;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    uint64_t m_;
    uint64_t n_;
    uint64_t k_;
    uint64_t baseM_{0};
    uint64_t baseN_{0};
    uint64_t alignN_{0};
    uint64_t baseK_{64};
    uint64_t tailM_{0};
    uint64_t tailN_{0};
    uint64_t tailK_{0};
    uint64_t currentK_{0};
    uint64_t loopK_{0};
    bool hasBias_{false};

    __aicore__ inline BlockMmad()
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0x0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0x1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0x0);
    }

    __aicore__ inline ~BlockMmad()
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0x0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0x1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0x0);
    }

public:
    __aicore__ inline void Init(const TupleShape& shape, const TupleShape& blockInfo, uint64_t tailK, uint64_t loopK,
                                bool hasBias)
    {
        m_ = Get<DIMENSION_M>(shape);
        n_ = Get<DIMENSION_N>(shape);
        k_ = Get<DIMENSION_K>(shape);
        baseM_ = Get<0>(blockInfo);
        baseN_ = Get<1>(blockInfo);
        alignN_ = CeilAlign(baseN_, ALIGN_NUM);
        tailM_ = baseM_;
        tailN_ = baseN_;
        tailK_ = tailK;
        currentK_ = baseK_;
        loopK_ = loopK;
        hasBias_ = hasBias;
    }

    __aicore__ inline void SetTailM(int64_t tailM) { tailM_ = tailM; }

    __aicore__ inline void SetTailN(int64_t tailN) { tailN_ = tailN; }

    // 搬入A矩阵分块(tailM, currentK), A为(m, k)行优先
    __aicore__ inline void CopyInA(const AscendC::GlobalTensor<float>& aGlobal,
                                   const AscendC::LocalTensor<float>& aubLocal)
    {
        uint32_t alignK = AscendC::CeilAlign(currentK_, ALIGN_NUM);
        uint8_t rightPadding = static_cast<uint8_t>(alignK - currentK_);
        AscendC::DataCopyPadExtParams<float> copyPadParams{true, 0, rightPadding, 0};
        uint32_t srcStride = static_cast<uint32_t>((k_ - currentK_) * sizeof(float));
        uint32_t dstStride = static_cast<uint32_t>((baseK_ - alignK) / ALIGN_NUM);
        AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(tailM_), static_cast<uint32_t>(currentK_ * sizeof(float)), srcStride, dstStride, 0};
        AscendC::DataCopyPad(aubLocal, aGlobal, copyParams, copyPadParams);
    }

    // 搬入B矩阵分块(currentK, tailN), B为(k, n)行优先, 每行n方向tailN个连续数据, 行宽对齐到alignN_
    __aicore__ inline void CopyInB(const AscendC::GlobalTensor<float>& bGlobal,
                                   const AscendC::LocalTensor<float>& bubLocal)
    {
        uint32_t alignN = AscendC::CeilAlign(tailN_, ALIGN_NUM);
        uint8_t rightPadding = static_cast<uint8_t>(alignN - tailN_);
        AscendC::DataCopyPadExtParams<float> copyPadParams{true, 0, rightPadding, 0};
        uint32_t srcStride = static_cast<uint32_t>((n_ - tailN_) * sizeof(float));
        uint32_t dstStride = static_cast<uint32_t>((alignN_ - alignN) / ALIGN_NUM);
        AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(currentK_),
                                              static_cast<uint32_t>(tailN_ * sizeof(float)), srcStride, dstStride, 0};
        AscendC::DataCopyPad(bubLocal, bGlobal, copyParams, copyPadParams);
    }

    // C[i][j:j+64] += A[i][k] * B[k][j:j+64], regbase 256B, fp32一次64个数;
    // nBub不足64时maskReg控制仅前nBub个lane参与计算, 超过64时按FMA_BLOCK_N分轮计算
    static __simd_vf__ inline void FmaVf(__ubuf__ float* cubPtr, __ubuf__ float* aubPtr, __ubuf__ float* bubPtr,
                                         uint64_t mAub, uint64_t kBub, uint64_t baseK, uint64_t nBub, uint64_t alignN)
    {
        AscendC::Reg::RegTensor<float> regTensorA;
        AscendC::Reg::RegTensor<float> regTensorB;
        AscendC::Reg::RegTensor<float> regTensorC;
        AscendC::Reg::MaskReg maskReg;
        uint32_t alignN32 = static_cast<uint32_t>(alignN);
        uint16_t nLoopNum = static_cast<uint16_t>((nBub + FMA_BLOCK_N - 1) / FMA_BLOCK_N);
        for (uint16_t mIdx = 0; mIdx < static_cast<uint16_t>(mAub); ++mIdx) {
            // UpdateMask收非const引用并自动消耗剩余元素数, 每行重新初始化
            uint32_t remainN = static_cast<uint32_t>(nBub);
            for (uint16_t nIdx = 0; nIdx < nLoopNum; ++nIdx) {
                maskReg = AscendC::Reg::UpdateMask<float>(remainN);
                auto addrRegC = AscendC::Reg::CreateAddrReg<float>(mIdx, alignN32, nIdx, FMA_BLOCK_N);
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC, cubPtr, addrRegC);
                for (uint16_t kIdx = 0; kIdx < static_cast<uint16_t>(kBub); ++kIdx) {
                    // load将A[i][k]扩充搬进regTensorA, 广播到64个lane
                    AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA,
                                                                                        aubPtr + mIdx * baseK + kIdx);
                    // 将B[k][j:j+64]搬到regTensorB
                    auto addrRegB = AscendC::Reg::CreateAddrReg<float>(kIdx, alignN32, nIdx, FMA_BLOCK_N);
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB, bubPtr, addrRegB);
                    // regTensorC = regTensorC + regTensorA * regTensorB
                    AscendC::Reg::MulAddDst(regTensorC, regTensorA, regTensorB, maskReg);
                }
                AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(cubPtr, regTensorC, addrRegC,
                                                                                        maskReg);
            }
        }
    }

    __aicore__ inline void Process(uint64_t ubOffsetA, uint64_t ubOffsetB, uint64_t ubOffsetC)
    {
        AscendC::LocalTensor<float> aubLocal = ubLocal_[ubOffsetA];
        AscendC::LocalTensor<float> bubLocal = ubLocal_[ubOffsetB];
        AscendC::LocalTensor<float> cubLocal = ubLocal_[ubOffsetC];
        __ubuf__ float* cubPtr = (__ubuf__ float*)cubLocal.GetPhyAddr();
        __ubuf__ float* bubPtr = (__ubuf__ float*)bubLocal.GetPhyAddr();
        __ubuf__ float* aubPtr = (__ubuf__ float*)aubLocal.GetPhyAddr();
        AscendC::VF_CALL<FmaVf>(cubPtr, aubPtr, bubPtr, tailM_, currentK_, baseK_, tailN_, alignN_);
    }

    __aicore__ inline void CopyOut(const AscendC::GlobalTensor<float>& cGlobal,
                                   const AscendC::LocalTensor<float>& outubLocal)
    {
        uint16_t blockCount = static_cast<uint16_t>(tailM_);
        uint32_t blockLen = static_cast<uint32_t>(tailN_ * sizeof(float));
        uint32_t srcStride = static_cast<uint32_t>((alignN_ - tailN_) / ALIGN_NUM);
        uint32_t dstStride = static_cast<uint32_t>((n_ - tailN_) * sizeof(float));
        AscendC::DataCopyExtParams copyParams{blockCount, blockLen, srcStride, dstStride, 0};
        AscendC::DataCopyPad(cGlobal, outubLocal, copyParams);
    }

    __aicore__ inline void operator()(const AscendC::GlobalTensor<float>& cGlobal,
                                      const AscendC::GlobalTensor<float>& aGlobal,
                                      const AscendC::GlobalTensor<float>& bGlobal)
    {
        uint64_t ubOffsetAPing = 0;
        uint64_t ubOffsetBPing = baseM_ * baseK_ + ubOffsetAPing;
        // for C accumulate
        uint64_t ubOffsetC = baseK_ * alignN_ + ubOffsetBPing;
        uint64_t ubOffsetAPong = baseM_ * alignN_ + ubOffsetC;
        uint64_t ubOffsetBPong = baseM_ * baseK_ + ubOffsetAPong;
        uint64_t ubOffsetA[] = {ubOffsetAPing, ubOffsetAPong};
        uint64_t ubOffsetB[] = {ubOffsetBPing, ubOffsetBPong};

        // k累加地址ubOffsetC需要清0
        AscendC::Duplicate<float>(ubLocal_[ubOffsetC], 0, static_cast<int32_t>(baseM_ * alignN_));
        for (uint64_t j = 0; j < loopK_; ++j) {
            currentK_ = (j + 1 == loopK_) ? tailK_ : baseK_;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(j & 0x1);
            CopyInA(aGlobal[j * baseK_], ubLocal_[ubOffsetA[j & 0x1]]);
            // B为(k, n)行优先, 第j轮k分块位于第j * baseK_行
            CopyInB(bGlobal[j * baseK_ * n_], ubLocal_[ubOffsetB[j & 0x1]]);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(j & 0x1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(j & 0x1);
            // 微指令完成(tailM, currentK) * (currentK, tailN) -> (tailM, tailN)
            Process(ubOffsetA[j & 0x1], ubOffsetB[j & 0x1], ubOffsetC);
            // A矩阵和B矩阵使用完毕，可以搬新的进来了
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(j & 0x1);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0x0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0x0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0x0);
        CopyOut(cGlobal, ubLocal_[ubOffsetC]);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0x0);
    }

private:
    constexpr static uint16_t DIMENSION_M = 0;
    constexpr static uint16_t DIMENSION_N = 1;
    constexpr static uint16_t DIMENSION_K = 2;
    // regbase大小256B, fp32一次只能做64个数
    constexpr static uint32_t FMA_BLOCK_N = 64;
    constexpr static uint64_t ALIGN_NUM = 8;
    AscendC::LocalTensor<float> ubLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
