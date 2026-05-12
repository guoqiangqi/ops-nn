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
 * \file block_mmad_to_vector.h
 * \brief
 */

#pragma once
#include "./block_mmad.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../policy/dispatch_policy.h"
#include "adv_api/reduce/reduce.h"

namespace Cmct {
namespace Gemm {
namespace Block {
template <
    class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_, class BiasType_, class TileCopy_>
class BlockMmad<MatmulToVector<>, L1TileShape_, L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_> {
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
    uint64_t baseK_{64};
    uint64_t tailM_{0};
    uint64_t tailN_{0};
    uint64_t tailK_{0};
    uint64_t currentK_{64};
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
    __aicore__ inline void Init(
        const TupleShape& shape, const TupleShape& blockInfo, bool hasBias)
    {
        m_ = Get<DIMENSION_M>(shape);
        n_ = Get<DIMENSION_N>(shape);
        k_ = Get<DIMENSION_K>(shape);
        baseM_ = Get<0>(blockInfo);
        baseN_ = Get<1>(blockInfo);
        tailM_ = baseM_;
        tailN_ = baseN_;
        tailK_ = k_ % baseK_ == 0 ? baseK_ : k_ % baseK_;
        loopK_ = CeilDiv(k_, baseK_);
        hasBias_ = hasBias;
    }

    __aicore__ inline void SetTailM(int64_t tailM)
    {
        tailM_ = tailM;
    }

    __aicore__ inline void SetTailN(int64_t tailN)
    {
        tailN_ = tailN;
    }

    __aicore__ inline void CopyIn(
        const AscendC::GlobalTensor<float>& srcGlobal, const AscendC::LocalTensor<float>& dstLocal, uint64_t blockCount)
    {
        uint32_t alignK = AscendC::CeilAlign(currentK_, ALIGN_NUM);
        uint8_t rightPadding = static_cast<uint8_t>(alignK - currentK_);
        AscendC::DataCopyPadExtParams<float> copyPadParams{true, 0, rightPadding, 0};
        uint32_t srcStride = static_cast<uint32_t>((k_ - currentK_) * sizeof(float));
        AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(blockCount), static_cast<uint32_t>(currentK_ * sizeof(float)), srcStride, 0, 0};
        AscendC::DataCopyPad(dstLocal, srcGlobal, copyParams, copyPadParams);
    }

    // static __simd_vf__ inline void MulsVf(
    //     __ubuf__ float* dstPtr, __ubuf__ float* bubPtr, __ubuf__ float* aubPtr, uint32_t count, uint64_t nBub, uint64_t baseK)
    // {
    //     AscendC::MicroAPI::RegTensor<float> vSrcAReg;
    //     AscendC::MicroAPI::RegTensor<float> vSrcBReg0;
    //     AscendC::MicroAPI::RegTensor<float> vSrcBReg1;
    //     AscendC::MicroAPI::RegTensor<float> vSrcBReg2;
    //     AscendC::MicroAPI::RegTensor<float> vSrcBReg3;
    //     AscendC::MicroAPI::RegTensor<float> vDstReg0;
    //     AscendC::MicroAPI::RegTensor<float> vDstReg1;
    //     AscendC::MicroAPI::RegTensor<float> vDstReg2;
    //     AscendC::MicroAPI::RegTensor<float> vDstReg3;
    //     // AscendC::MicroAPI::UnalignRegForStore unReg;
    //     AscendC::MicroAPI::MaskReg maskReg;
    //     uint32_t tmpCount = count;
    //     maskReg = AscendC::MicroAPI::UpdateMask<float>(tmpCount);
    //     // 搬入A矩阵一行
    //     AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vSrcAReg, aubPtr);
    //     // B矩阵baseN行去乘A矩阵同一行
    //     for (uint16_t nIdx = 0; nIdx < static_cast<uint16_t>(nBub); nIdx += 4) {
    //         auto addrReg0 = AscendC::MicroAPI::CreateAddrReg<float>(nIdx, baseK);
    //         auto addrReg1 = AscendC::MicroAPI::CreateAddrReg<float>(nIdx + 1, baseK);
    //         auto addrReg2 = AscendC::MicroAPI::CreateAddrReg<float>(nIdx + 2, baseK);
    //         auto addrReg3 = AscendC::MicroAPI::CreateAddrReg<float>(nIdx + 3, baseK);
    //         // auto storeReg0 = AscendC::MicroAPI::CreateAddrReg<float>(nIdx, baseK);
    //         // auto storeReg1 = AscendC::MicroAPI::CreateAddrReg<float>(nIdx + 1, baseK);
    //         // auto storeReg2 = AscendC::MicroAPI::CreateAddrReg<float>(nIdx + 2, baseK);
    //         // auto storeReg3 = AscendC::MicroAPI::CreateAddrReg<float>(nIdx + 3, baseK);
    //         AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vSrcBReg0, bubPtr, addrReg0);
    //         AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vSrcBReg1, bubPtr, addrReg1);
    //         AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vSrcBReg2, bubPtr, addrReg2);
    //         AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vSrcBReg3, bubPtr, addrReg3);
    //         AscendC::MicroAPI::Mul(vDstReg0, vSrcAReg, vSrcBReg0, maskReg);
    //         AscendC::MicroAPI::Mul(vDstReg1, vSrcAReg, vSrcBReg1, maskReg);
    //         AscendC::MicroAPI::Mul(vDstReg2, vSrcAReg, vSrcBReg2, maskReg);
    //         AscendC::MicroAPI::Mul(vDstReg3, vSrcAReg, vSrcBReg3, maskReg);
    //         AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(dstPtr + nIdx * baseK, vDstReg0, maskReg);
    //         AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(dstPtr + (nIdx + 1) * baseK, vDstReg1, maskReg);
    //         AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(dstPtr + (nIdx + 2) * baseK, vDstReg2, maskReg);
    //         AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(dstPtr + (nIdx + 3) * baseK, vDstReg3, maskReg);
    //         // AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(dstPtr, vDstReg0, storeReg0, maskReg);
    //         // AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(dstPtr, vDstReg1, storeReg1, maskReg);
    //         // AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(dstPtr, vDstReg2, storeReg2, maskReg);
    //         // AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM>(dstPtr, vDstReg3, storeReg3, maskReg);
    //         // 乘出来的64个数直接做reduce成1个数
    //         // AscendC::MicroAPI::Reduce<AscendC::MicroAPI::ReduceType::SUM>(vDstReg1, vDstReg0, maskReg0);
    //         // AscendC::MicroAPI::StoreUnAlign(dstPtr, vDstReg1, unReg, 1);
    //     }
    //     // AscendC::MicroAPI::StoreUnAlignPost(dstPtr, unReg, 0);
    // }

    // __aicore__ inline void AivProcess(uint64_t ubOffsetA, uint64_t ubOffsetB, uint64_t ubOffsetC)
    // {
    //     AscendC::LocalTensor<float> aubLocal = ubLocal_[ubOffsetA];
    //     AscendC::LocalTensor<float> bubLocal = ubLocal_[ubOffsetB];
    //     AscendC::LocalTensor<float> cubLocal = ubLocal_[ubOffsetC];
    //     uint32_t count = static_cast<uint32_t>(currentK_);
    //     __ubuf__ float* dstPtr = (__ubuf__ float*)cubLocal.GetPhyAddr();
    //     __ubuf__ float* bubPtr = (__ubuf__ float*)bubLocal.GetPhyAddr();
    //     __ubuf__ float* aubPtr = (__ubuf__ float*)aubLocal.GetPhyAddr();
    //     AscendC::VF_CALL<MulsVf>(dstPtr, bubPtr, aubPtr, count, tailN_, baseK_);
    // }

    static __simd_vf__ inline void MulsVf(
        __ubuf__ float* dstPtr, __ubuf__ float* bubPtr, __ubuf__ float* aubPtr, uint32_t count, uint64_t mAub, uint64_t nBub, uint64_t baseK)
    {
        AscendC::MicroAPI::RegTensor<float> vSrcAReg0;
        AscendC::MicroAPI::RegTensor<float> vSrcBReg0;
        AscendC::MicroAPI::RegTensor<float> vDstReg0;
        AscendC::MicroAPI::RegTensor<float> vDstReg1;
        AscendC::MicroAPI::UnalignRegForStore unReg;
        AscendC::MicroAPI::MaskReg maskReg0;
        uint32_t tmpCount0 = count;
        maskReg0 = AscendC::MicroAPI::UpdateMask<float>(tmpCount0);
        for (uint16_t mIdx = 0; mIdx < static_cast<uint16_t>(mAub); ++mIdx) {
            // 搬入A矩阵一行
            auto addrReg0 = AscendC::MicroAPI::CreateAddrReg<float>(mIdx, baseK);
            AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vSrcAReg0, aubPtr, addrReg0);
            // B矩阵baseN行去乘A矩阵同一行
            for (uint16_t nIdx = 0; nIdx < static_cast<uint16_t>(nBub); ++nIdx) {
                auto addrReg1 = AscendC::MicroAPI::CreateAddrReg<float>(nIdx, baseK);
                AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(vSrcBReg0, bubPtr, addrReg1);
                AscendC::MicroAPI::Mul(vDstReg0, vSrcAReg0, vSrcBReg0, maskReg0);
                // 乘出来的64个数直接做reduce成1个数
                AscendC::MicroAPI::Reduce<AscendC::MicroAPI::ReduceType::SUM>(vDstReg1, vDstReg0, maskReg0);
                AscendC::MicroAPI::StoreUnAlign(dstPtr, vDstReg1, unReg, 1);
            }
            // AscendC::MicroAPI::StoreUnAlignPost(dstPtr, unReg, 0);
        }
        AscendC::MicroAPI::StoreUnAlignPost(dstPtr, unReg, 0);
    }

    __aicore__ inline void AivProcess(uint64_t ubOffsetA, uint64_t ubOffsetB, uint64_t ubOffsetC)
    {
        AscendC::LocalTensor<float> aubLocal = ubLocal_[ubOffsetA];
        AscendC::LocalTensor<float> bubLocal = ubLocal_[ubOffsetB];
        AscendC::LocalTensor<float> cubLocal = ubLocal_[ubOffsetC];
        uint32_t count = static_cast<uint32_t>(currentK_);
        __ubuf__ float* dstPtr = (__ubuf__ float*)cubLocal.GetPhyAddr();
        __ubuf__ float* bubPtr = (__ubuf__ float*)bubLocal.GetPhyAddr();
        __ubuf__ float* aubPtr = (__ubuf__ float*)aubLocal.GetPhyAddr();
        AscendC::VF_CALL<MulsVf>(dstPtr, bubPtr, aubPtr, count, baseM_, baseN_, baseK_);
    }

    __aicore__ inline void CopyOut(
        const AscendC::GlobalTensor<float>& cGlobal, const AscendC::LocalTensor<float>& outubLocal)
    {
        uint16_t blockCount = static_cast<uint16_t>(tailM_);
        uint32_t blockLen = static_cast<uint32_t>(tailN_ * sizeof(float));
        uint32_t srcStride = static_cast<uint32_t>((baseN_ - tailN_) * sizeof(float));
        uint32_t dstStride = static_cast<uint32_t>((n_ - tailN_) * sizeof(float));
        AscendC::DataCopyExtParams copyParams{blockCount, blockLen, srcStride, dstStride, 0};
        AscendC::DataCopyPad(cGlobal, outubLocal, copyParams);
    }

    __aicore__ inline void operator()(
        const AscendC::GlobalTensor<float>& cGlobal, const AscendC::GlobalTensor<float>& aGlobal,
        const AscendC::GlobalTensor<float>& bGlobal)
    {
        // uint64_t ubOffsetAPing = 0;
        // uint64_t ubOffsetBPing = baseM_ * baseK_ + ubOffsetAPing;
        // // for mul ping
        // uint64_t ubOffsetCPing = baseN_ * baseK_ + ubOffsetBPing;
        // // for reduceSum ping
        // uint64_t ubOffsetDPing = baseN_ * baseK_ + ubOffsetCPing;
        // // for add ping
        // uint64_t ubOffsetEPing = baseM_ * baseN_ + ubOffsetDPing;

        // uint64_t ubOffsetAPong = baseM_ * baseN_ + ubOffsetEPing;
        // uint64_t ubOffsetBPong = baseM_ * baseK_ + ubOffsetAPong;
        // // for mul pong
        // uint64_t ubOffsetCPong = baseN_ * baseK_ + ubOffsetBPong;
        // // for add pong
        // uint64_t ubOffsetDPong = baseN_ * baseK_ + ubOffsetCPong;
        // uint64_t ubOffsetEPong = baseM_ * baseN_ + ubOffsetDPong;

        // // for add out ping + pong
        // uint64_t ubOffsetOut = baseM_ * baseN_ + ubOffsetEPong;

        uint64_t ubOffsetAPing = 0;
        uint64_t ubOffsetBPing = baseM_ * baseK_ + ubOffsetAPing;
        // for mul and reduceSum ping
        uint64_t ubOffsetCPing = baseN_ * baseK_ + ubOffsetBPing;
        // for add ping
        uint64_t ubOffsetDPing = baseM_ * baseN_ + ubOffsetCPing;

        uint64_t ubOffsetAPong = baseM_ * baseN_ + ubOffsetDPing;
        uint64_t ubOffsetBPong = baseM_ * baseK_ + ubOffsetAPong;
        // for mul and reduceSum pong
        uint64_t ubOffsetCPong = baseN_ * baseK_ + ubOffsetBPong;
        // for add pong
        uint64_t ubOffsetDPong = baseM_ * baseN_ + ubOffsetCPong;

        // for add out ping + pong
        uint64_t ubOffsetOut = baseM_ * baseN_ + ubOffsetDPong;

        uint64_t ubOffsetA[] = {ubOffsetAPing, ubOffsetAPong};
        uint64_t ubOffsetB[] = {ubOffsetBPing, ubOffsetBPong};
        uint64_t ubOffsetC[] = {ubOffsetCPing, ubOffsetCPong};
        uint64_t ubOffsetD[] = {ubOffsetDPing, ubOffsetDPong};
        constexpr bool isReuse = true;

        //reduceSum结果累加地址ubOffsetD需要清0
        // AscendC::Duplicate<float>(ubLocal_[ubOffsetEPing], 0, static_cast<int32_t>(baseM_ * baseN_));
        // AscendC::Duplicate<float>(ubLocal_[ubOffsetEPong], 0, static_cast<int32_t>(baseM_ * baseN_));
        for (uint64_t j = 0; j < loopK_; ++j) {
            // currentK_ = (j + 1 == loopK_) ? tailK_ : baseK_;
            // if (j == loopK_ - 1) {
            //     // 尾轮不允许脏数据污染
            //     AscendC::Duplicate<float>(ubLocal_[ubOffsetC[j & 0x1]], 0, static_cast<int32_t>(baseN_ * baseK_));
            //     AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_FLAG1);
            //     AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_FLAG1);
            // }
            // AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(j & 0x1);
            CopyIn(aGlobal[j * baseK_], ubLocal_[ubOffsetA[j & 0x1]], tailM_);
            CopyIn(bGlobal[j * baseK_], ubLocal_[ubOffsetB[j & 0x1]], tailN_);

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(j & 0x1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(j & 0x1);
            // 取一行与B完成Mul
            // for (uint64_t i = 0; i < tailM_; ++i) {
                // 微指令完成(1,baseK) * (baseN, baseK)
                // AivProcess(ubOffsetA[j & 0x1] + i * baseK_, ubOffsetB[j & 0x1], ubOffsetC[j & 0x1]);
            AivProcess(ubOffsetA[j & 0x1], ubOffsetB[j & 0x1], ubOffsetC[j & 0x1]);
                // 尝试是否需要该同步
                // AscendC::PipeBarrier<PIPE_V>();
                // (baseN, baseK) reduceSum -> baseN
            //     uint32_t shape[] = {static_cast<uint32_t>(tailN_), static_cast<uint32_t>(currentK_)};
            //     AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, isReuse>(
            //         ubLocal_[ubOffsetD[j & 0x1] + i * baseN_], ubLocal_[ubOffsetC[j & 0x1]], shape, true);
            // }
            // // A矩阵和B矩阵使用完毕，可以搬新的进来了
            // AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(j & 0x1);
            // // 把算好的(baseM, baseN)加到out
            // // todo: 保序
            // AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0x0);
            // AscendC::PipeBarrier<PIPE_V>();
            // AscendC::Add(
            //     ubLocal_[ubOffsetE[j & 0x1]], ubLocal_[ubOffsetE[j & 0x1]], ubLocal_[ubOffsetD[j & 0x1]],
            //     static_cast<int32_t>(baseM_ * baseN_));
            AscendC::Add(
                ubLocal_[ubOffsetD[j & 0x1]], ubLocal_[ubOffsetD[j & 0x1]], ubLocal_[ubOffsetC[j & 0x1]],
                static_cast<int32_t>(baseM_ * baseN_));
        }
        // AscendC::Add(
        //         ubLocal_[ubOffsetOut], ubLocal_[ubOffsetEPing], ubLocal_[ubOffsetEPong],
        //         static_cast<int32_t>(baseM_ * baseN_));
        AscendC::Add(
                ubLocal_[ubOffsetOut], ubLocal_[ubOffsetDPing], ubLocal_[ubOffsetDPong],
                static_cast<int32_t>(baseM_ * baseN_));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0x0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0x0);
        CopyOut(cGlobal, ubLocal_[ubOffsetOut]);
        // AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0x0);
    }

private:
    constexpr static uint16_t DIMENSION_M = 0;
    constexpr static uint16_t DIMENSION_N = 1;
    constexpr static uint16_t DIMENSION_K = 2;
    constexpr static uint16_t DOUBLE_BUFFER_NUM = 2;
    constexpr static uint64_t ALIGN_NUM = 8;
    constexpr static uint16_t SYNC_FLAG1 = 2;
    constexpr static uint16_t SYNC_FLAG2 = 3;
    constexpr static uint8_t DIMENSION = 2;
    AscendC::LocalTensor<float> ubLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct