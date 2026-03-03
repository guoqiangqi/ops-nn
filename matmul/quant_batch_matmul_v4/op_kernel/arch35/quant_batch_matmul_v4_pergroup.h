/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_pergroup.h
 * \brief
 */

#ifndef QUANT_BATCH_MATMUL_V4_PERGROUP_H
#define QUANT_BATCH_MATMUL_V4_PERGROUP_H

#include "quant_batch_matmul_v4_tiling_data.h"
#include "../quant_batch_matmul_v4_common.h"
#include "../../quant_batch_matmul_v3/arch35/mm_extension_interface/qbmm_custom_mm_policy.h"
namespace AscendC {

template <typename xType, typename wType, typename biasType, typename scaleType, typename yType>
class QuantBatchMatmulV4Pergroup : public QuantBatchMatmulV4Common {
public:
    __aicore__ inline QuantBatchMatmulV4Pergroup(){};
    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale, GM_ADDR y_scale, GM_ADDR x1_offset,
        GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR y, GM_ADDR workspace,
        const QuantBatchMatmulV3TilingData* tilingData, TPipe* tPipe)
    {
        const TCubeTiling* matmulTiling = &(tilingData->matmulTiling);

        blockIdx_ = AscendC::GetBlockIdx();
        if ASCEND_IS_AIV {
            blockIdx_ = blockIdx_ / AscendC::GetTaskRation();
            subBlockIdx_ = AscendC::GetSubBlockIdx();
        }

        usedCoreNum_ = matmulTiling->usedCoreNum;
        pipe_ = tPipe;

        if (blockIdx_ >= usedCoreNum_) {
            return;
        }
        baseM_ = matmulTiling->baseM;
        baseN_ = matmulTiling->baseN;
        stepka_ = matmulTiling->stepKa;
        stepkb_ = matmulTiling->stepKb;
        offsetWorkspaceC_ = BUFFER_NUM * blockIdx_ * baseM_ * baseN_;
        offsetWorkspacePong_ = offsetWorkspaceC_ + baseM_ * baseN_;
        groupSizeK_ = tilingData->params.groupSizeK;

        x1Global_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
        x2Global_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
        biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ biasType*>(bias));
        mmOutGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace));
        x1ScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ scaleType*>(x1_scale));
        x2ScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ scaleType*>(x2_scale));
        x2OffsetGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x2_offset));
        yGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ yType*>(y));

        ubCalcM_ = tilingData->params.ubCalcM;
        ubCalcN_ = tilingData->params.ubCalcN;
        SingleVecM = CeilDiv(baseM_, VECCORE_NUM);

        block_.Init(tilingData);
        update_.template Init<FORMAT_X1, FORMAT_X2, false, true>(&tilingData->matmulTiling, block_.params_);
        nKgroups_ = CeilDiv(block_.matmulTilingData_->Ka, groupSizeK_);
        mmObj_.SetSubBlockIdx(0);
        mmObj_.Init(&(tilingData->matmulTiling), pipe_);
        mmObj_.SetOrgShape(baseM_, baseN_, groupSizeK_ * stepka_, groupSizeK_ * stepkb_, 0);
        InitLocalBuffers();
    };

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }
        if ASCEND_IS_AIV {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
            CrossCoreSetFlag<2, PIPE_MTE2>(V2C_PING_FLAG);
            CrossCoreSetFlag<2, PIPE_MTE2>(V2C_PONG_FLAG);
        }
        // 首块计算，兼容无L2cache切分场景，减少scalar计算
        // 反向flag
        if ASCEND_IS_AIC {
            initEventID();
            eAL1_12_ = eAL1Ping12_;
            eAL1_21_ = eAL1Ping21_;
            eBL1_12_ = eBL1Ping12_;
            eBL1_21_ = eBL1Ping21_;
            SetFlag<HardEvent::MTE1_MTE2>(eAL1Ping12_);
            SetFlag<HardEvent::MTE1_MTE2>(eAL1Pong12_);
            SetFlag<HardEvent::MTE1_MTE2>(eBL1Ping12_);
            SetFlag<HardEvent::MTE1_MTE2>(eBL1Pong12_);
        }

        bool reverse = true;
        block_.InitFirstTileBlockIndex();
        OneTileCompute(0, 0);

        for (uint64_t mTileIndex = 0; mTileIndex < block_.params_.mTileCntL2; mTileIndex++) {
            reverse = !reverse;
            for (uint64_t nTileIndexTemp = 0; nTileIndexTemp < block_.params_.nTileCntL2; nTileIndexTemp++) {
                uint64_t nTileIndex = reverse ? (block_.params_.nTileCntL2 - nTileIndexTemp - 1) : nTileIndexTemp;
                if (mTileIndex > 0 || nTileIndex > 0) { // 跳过首块
                    block_.UpdateBlockCnt(mTileIndex, nTileIndex);
                    block_.InitBlockIndex();
                    OneTileCompute(mTileIndex, nTileIndex);
                }
            }
        }

        // 反向flag
        if ASCEND_IS_AIC {
            WaitFlag<HardEvent::MTE1_MTE2>(eAL1Ping12_);
            WaitFlag<HardEvent::MTE1_MTE2>(eAL1Pong12_);
            WaitFlag<HardEvent::MTE1_MTE2>(eBL1Ping12_);
            WaitFlag<HardEvent::MTE1_MTE2>(eBL1Pong12_);
            CrossCoreWaitFlag(V2C_PING_FLAG);
            CrossCoreWaitFlag(V2C_PONG_FLAG);
            mmObj_.End();
            releaseEventID();
        }
        if ASCEND_IS_AIV {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
        }
    }

    __aicore__ inline void InitLocalBuffers()
    {
        if ASCEND_IS_AIC {
            // Note: assume xtype == wtype
            pipe_->InitBuffer(L1Buf_, L1_MAX_SIZE_910B);
            uint32_t a_size = baseM_ * groupSizeK_ * stepka_;
            uint32_t b_size = baseN_ * groupSizeK_ * stepkb_;
            aL1Ping_ = L1Buf_.Get<xType>()[0];
            aL1Pong_ = aL1Ping_[a_size];
            bL1Ping_ = aL1Pong_[a_size];
            bL1Pong_ = bL1Ping_[b_size];
            aL1_ = aL1Ping_;
            bL1_ = bL1Ping_;
        }

        if ASCEND_IS_AIV {
            // mmOutFp32 和 x2scale需要避免bank冲突
            // mmOutFp32 和 dequantAccu需要避免bank冲突

            uint64_t offset = 0;
            dequantAccu = LocalTensor<float>(TPosition::VECIN, offset, SingleVecM * ubCalcN_);
            offset += SingleVecM * ubCalcN_ * sizeof(float);

            mmOutPing = LocalTensor<int32_t>(TPosition::VECIN, offset, SingleVecM * ubCalcN_);
            mmOutFp32Ping = LocalTensor<float>(TPosition::VECIN, offset, SingleVecM * ubCalcN_);
            offset += SingleVecM * ubCalcN_ * sizeof(int32_t);

            mmOutPong = LocalTensor<int32_t>(TPosition::VECIN, offset, SingleVecM * ubCalcN_);
            mmOutFp32Pong = LocalTensor<float>(TPosition::VECIN, offset, SingleVecM * ubCalcN_);
            offset += SingleVecM * ubCalcN_ * sizeof(int32_t);

            /**
             * 内存复用 策略
             * groupSizeK_ = 256，
             *
             * int8 是输入，cast 成 half，在 cast 成 fp32
             * 之后会做 RowSum ，结果保存到了下面的地方
             * 随后对 RowSum 的结果进行广播可以存放在这里， 在 tiling 侧会保证 ubCalcN_ <= groupSizeK_，可以复用内存
             * 和 x2offset mul 之后的结果也可以存放在这里 X1BCastMulX2Offset
             * X1BrcbScale 用于存放的 x1 scale brcb的结果
             */
            X1INT8 = LocalTensor<int8_t>(TPosition::VECIN, offset, SingleVecM * groupSizeK_);
            X1Fp32 = LocalTensor<float>(TPosition::VECIN, offset, SingleVecM * groupSizeK_);
            X1RowSumBCast = LocalTensor<float>(
                TPosition::VECIN, offset, SingleVecM * ubCalcN_); // reducesum 结果，进行广播 ，[SingleVecM, ubCalcN_]
            X1BCastMulX2Offset = LocalTensor<float>(TPosition::VECIN, offset, SingleVecM * ubCalcN_);
            X1BrcbScale = LocalTensor<float>(TPosition::VECIN, offset, SingleVecM * ubCalcN_);
            offset += SingleVecM * groupSizeK_ * sizeof(float);
            /**
             * 内存复用 策略
             * x1 half 作为辅助内存，完成 cast 之后不在使用
             * 可以存放 RowSum 的结果
             * 同事其余内存会用作 RowSum 的临时内存
             */
            X1Half = LocalTensor<half>(
                TPosition::VECIN, offset, SingleVecM * groupSizeK_); // x1 after cast ，[SingleVecM, groupSizeK_]
            X1RowSum = LocalTensor<float>(TPosition::VECIN, offset, SingleVecM); // reducesum 结果 ，[SingleVecM, 1]
            uint64_t tmpOffset = offset;
            tmpOffset += SingleVecM * sizeof(float);
            RowSumTmpBuffer = LocalTensor<uint8_t>(
                TPosition::VECIN, tmpOffset, SingleVecM * groupSizeK_ * sizeof(half) - SingleVecM * sizeof(float));
            offset += SingleVecM * groupSizeK_ * sizeof(half);

            X2OffsetFP16 = LocalTensor<half>(TPosition::VECIN, offset, ubCalcN_); // x2 offset，[ubCalcN_]
            offset += ubCalcN_ * sizeof(half);

            X2Offset = LocalTensor<float>(TPosition::VECIN, offset, ubCalcN_); // x2 offset，[ubCalcN_]
            offset += ubCalcN_ * sizeof(float);

            X2Scale = LocalTensor<float>(TPosition::VECIN, offset, ubCalcN_);
            offset += ubCalcN_ * sizeof(float);

            X1Scale = LocalTensor<float>(TPosition::VECIN, offset, SingleVecM);
            offset += SingleVecM * sizeof(float);

            // offset += ubCalcM_ * ubCalcN_;
            // // 解bank冲突： mmOutFp32 和 dequantAccu 需要隔开256B
            // // offset += 64;
            // mmOutFp32 = ubBuf_.Get<float>()[offset];
            // offset += ubCalcM_ * ubCalcN_;
            // // ubCalcN_ 32B对齐
            // X2Scale = ubBuf_.Get<float>()[offset];
            // offset += ubCalcN_;
            // bias = ubBuf_.Get<float>()[offset];
            // offset += ubCalcN_;
            // X1Scale = ubBuf_.Get<float>()[offset];
            // offset += CeilAlign(SingleVecM, ALIGN_UNIT_8);
            // X1BrcbScale = ubBuf_.Get<float>()[offset];
            // offset += (CeilAlign(SingleVecM, ALIGN_UNIT_8) * ALIGN_UNIT_8);

            // X1Fp32 = ubBuf_.Get<float>()[offset];
            // X1INT8 = X1Fp32.ReinterpretCast<int8_t>();
            // X1INT4 = X1Fp32.ReinterpretCast<int4b_t>();
            // offset += ubCalcM_ * groupSizeK_;
            // X1Half = ubBuf_.Get<float>()[offset].ReinterpretCast<half>();
            // offset += ubCalcM_ * groupSizeK_ >> 1;
            // X1RowSum = ubBuf_.Get<float>()[offset];
            // offset += CeilAlign(SingleVecM, 8);
            // X1BCast = ubBuf_.Get<float>()[offset];
            // offset += ubCalcM_ * ubCalcN_;
            // X2Offset = ubBuf_.Get<float>()[offset];
            // offset += ubCalcN_;
            // X2OffsetFP16 = ubBuf_.Get<float>()[offset].ReinterpretCast<half>();
            // offset += ubCalcN_ >> 1;
            // X1BCastMulX2Offset = ubBuf_.Get<float>()[offset];
            // offset += ubCalcM_ * ubCalcN_;
        }
    };

private:
    QBmmBlockOffset preload_offset_;

    TEventID eAL1_12_;
    TEventID eAL1_21_;
    TEventID eBL1_12_;
    TEventID eBL1_21_;

    bool aL1PingFlag_ = true;
    bool bL1PingFlag_ = true;
    bool wsPingFlag_ = true;
    bool ubPingFlag_ = true;
    bool x2ScalePingFlag_ = true;

    GlobalTensor<int8_t> x1Global_;
    GlobalTensor<int8_t> x2Global_;
    GlobalTensor<biasType> biasGlobal_;
    GlobalTensor<int32_t> mmOutGlobal_;
    // GlobalTensor<float16_t> mmOutGlobal_;
    GlobalTensor<scaleType> x1ScaleGlobal_;
    GlobalTensor<scaleType> x2ScaleGlobal_;
    GlobalTensor<half> x2OffsetGlobal_;
    GlobalTensor<yType> yGlobal_;
    // define pingpong buf
    TBuf<TPosition::A1> L1Buf_;
    LocalTensor<xType> aL1_;
    LocalTensor<wType> bL1_;
    LocalTensor<xType> aL1Ping_;
    LocalTensor<wType> aL1Pong_;
    LocalTensor<xType> bL1Ping_;
    LocalTensor<wType> bL1Pong_;

    // Vec buffer
    // 不切N ubCalcN_ = BaseN
    // mmOut, mmOutFp32, dequantOut可共享内存
    TBuf<> ubBuf_;
    LocalTensor<float> dequantAccu; // [AivM_, ubCalcN_] 最上面
    LocalTensor<int32_t> mmOut;
    LocalTensor<int32_t> mmOutFp32;
    LocalTensor<yType> dequantOut;    // [AivM_, ubCalcN_]
    LocalTensor<int32_t> mmOutPing;   // [AivM_, ubCalcN_]
    LocalTensor<float> mmOutFp32Ping; // [AivM_, ubCalcN_]
    LocalTensor<int32_t> mmOutPong;   // [AivM_, ubCalcN_]
    LocalTensor<float> mmOutFp32Pong; // [AivM_, ubCalcN_]
    LocalTensor<int8_t> X1INT8;       // [AivM_, groupsizeK]
    LocalTensor<float> X1Fp32;        // [AivM_, groupsizeK]
    LocalTensor<half> X1Half;         // [AivM_, groupsizeK]
    LocalTensor<float> X1BrcbScale;   // [AivM_, 8]
    LocalTensor<float> X1Scale;       // [AivM_]
    LocalTensor<float> X2Scale;       // [ubCalcN_] // 32B align
    LocalTensor<float> bias;          // [ubCalcN_]

    LocalTensor<float> X2Offset;           // [ubCalcN_]
    LocalTensor<half> X2OffsetFP16;        // [ubCalcN_]
    LocalTensor<float> X1RowSum;           // [AivM_]
    LocalTensor<float> X1RowSumBCast;      // [AivM_, ubCalcN_]
    LocalTensor<float> X1BCastMulX2Offset; // [ubCalcM_, ubCalcN_]

    TEventID eX1Scale_ = EVENT_ID0;
    TEventID eX2Scale_ = EVENT_ID1;
    TEventID eMmOut_ = EVENT_ID2;
    TEventID eX2Offset_ = EVENT_ID3;
    TEventID eX1_ = EVENT_ID4;

    uint32_t SingleVecM;

    // tilingData
    using inputX1Type = AscendC::MatmulType<TPosition::TSCM, CubeFormat::NZ, xType, false>;
    using inputX2Type = AscendC::MatmulType<TPosition::TSCM, CubeFormat::NZ, wType, true>;
    using inputBiasType = AscendC::MatmulType<TPosition::GM, CubeFormat::ND, biasType, false>;
    using outputYType = AscendC::MatmulType<TPosition::VECIN, CubeFormat::ND_ALIGN, l0cDtype>;
    AscendC::MatmulImpl<
        inputX1Type, inputX2Type, outputYType, inputBiasType, CFG_MDL,
        AscendC::MatmulCallBackFunc<nullptr, nullptr, nullptr>, AscendC::QBmmCustomMatmulPolicy>
        mmObj_;

    __aicore__ inline void CopyInX1Scale(uint32_t curAivM)
    {
        // X1Scale [AivM_] // 32B align
        uint32_t offset = offset_.offsetPertoken + subBlockIdx_ * SingleVecM;
        DataCopyPad(
            X1Scale, x1ScaleGlobal_[offset], {/*blk_count*/ 1, /*blk_len*/ uint32_t(curAivM * sizeof(float)), 0, 0, 0},
            {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(eX1Scale_);
    }

    __aicore__ inline void CopyInX2Scale(uint32_t kidx, uint32_t curAivN)
    {
        // X2Scale; // [ubCalcN_] // 32B align
        // x2ScaleGlobal_ [nKgroups_, n]
        uint32_t offset = kidx * block_.matmulTilingData_->N + offset_.offsetScale;
        DataCopyPad(
            X2Scale, x2ScaleGlobal_[offset], {/*blk_count*/ 1, /*blk_len*/ uint32_t(curAivN * sizeof(float)), 0, 0, 0},
            {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(eX2Scale_);
    }

    __aicore__ inline void CopyInX2Offset(uint32_t kidx, uint32_t curAivN)
    {
        // X2Offset; // [ubCalcN_] // 32B align
        // x2SOffset_ [nKgroups_, n]
        uint32_t offset = kidx * block_.matmulTilingData_->N + offset_.offsetScale;
        DataCopyPad(
            X2OffsetFP16, x2OffsetGlobal_[offset],
            {/*blk_count*/ 1, /*blk_len*/ uint32_t(curAivN * sizeof(half)), 0, 0, 0}, {false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(eX2Offset_);
    }

    __aicore__ inline void CopyInX1INT8(uint32_t kidx, uint32_t midx, uint32_t curAivM)
    {
        // CopyIn X1
        // Copy INT4 as INT8
        // [m, k]
        /**
         * X1_offset 计算逻辑
         * offset_.offsetA 对应这个 base 块在A 的起始地址
         * kidx * groupSizeK_ 表示第几个 basek
         * vec 分核 ，相当于在 M 维度增加 ，对于尾块的情况，之前 aivM 为 0 的时候直接返回了，所以不会有错误
         *
         */
        uint32_t X1_offset =
            offset_.offsetA + kidx * groupSizeK_ + (subBlockIdx_ * SingleVecM) * block_.matmulTilingData_->Ka;
        uint16_t blockCount = curAivM;
        uint16_t blockLen = groupSizeK_ / DATA_BLOCK_LEN;
        uint16_t srcGap = (block_.matmulTilingData_->Ka - groupSizeK_) / DATA_BLOCK_LEN;
        uint16_t dstGap = 0;
        DataCopy(X1INT8, x1Global_[X1_offset], {blockCount, blockLen, srcGap, dstGap});
        SetFlag<HardEvent::MTE2_V>(eX1_);
        WaitFlag<HardEvent::MTE2_V>(eX1_);
    }

    __aicore__ inline void X2OffsetProcess(uint32_t curAivM, uint32_t curAivN, uint32_t kidx, uint32_t midx)
    {
        CopyInX1INT8(kidx, midx, curAivM);
        uint8_t dstRepeatStride = 8UL;
        uint8_t srcRepeatStride1 = 2UL;
        Cast<half, int8_t>(X1Half, X1INT8, RoundMode::CAST_NONE, curAivM * groupSizeK_);
        PipeBarrier<PIPE_V>();
        uint8_t srcRepeatStride2 = 4UL;
        Cast<float, half>(X1Fp32, X1Half, RoundMode::CAST_NONE, curAivM * groupSizeK_);
        PipeBarrier<PIPE_V>();
        // // use X1BCastMulX2Offset as sharedTmpBuffer
        // // 文档未说明此处tmpbuffer会用多大，但已X1BCastMulX2Offset为起点的ub空间不会踩踏前面有用的空间
        // // 后面再用到X1BCastMulX2Offset时通过pipe_V隔离
        uint32_t shape[] = {curAivM, groupSizeK_};
        // todo 临时内存的使用确认
        ReduceSum<float, Pattern::Reduce::AR, false>(
            X1RowSum, X1Fp32, /*tmp*/ X1BCastMulX2Offset.ReinterpretCast<uint8_t>(), shape, true);
        PipeBarrier<PIPE_V>();
        uint32_t dstShape_[] = {curAivM, curAivN};
        uint32_t srcShape_[] = {curAivM, 1};
        LocalTensor<uint8_t> sharedTmpBuffer = X1BCastMulX2Offset.ReinterpretCast<uint8_t>();
        constexpr int32_t dim = 2;
        constexpr int32_t axis = 1;
        // todo 临时内存的使用确认
        Broadcast<float, dim, axis, false>(X1RowSumBCast, X1RowSum, dstShape_, srcShape_, sharedTmpBuffer);
        PipeBarrier<PIPE_V>();
        int32_t resN = curAivN;
        uint8_t repeatStride = CeilDiv(curAivN, ALIGN_UNIT_8);//需要32 字节对齐
        uint32_t repeatTime = 4;
        // if (midx == 0) {
        WaitFlag<HardEvent::MTE2_V>(eX2Offset_);
        Cast<float, half>(X2Offset, X2OffsetFP16, RoundMode::CAST_NONE, curAivN);
        PipeBarrier<PIPE_V>();
        // }
        /**
         * 对于 尾块 数据，如果这里使用 basen 应该也是可以的，相当于计算了一些脏数据，对这些脏数据  进行 mul
         * 操作，应该不影响
         *
         * 1. 两种方案
         *    在 Broadcast 的时候，强制广播成 [curAivM,ubCalcN_]，相当于 [curAivM,ubCalcN_] * [1,ubCalcN_] 做乘法，通过设置的 repeat 参数可以控制
         *    在 Broadcast 的时候，广播成真是的数据 [curAivM,curAivN]，
         *
         */
        // while (resN >= NUM_ELEMENTS_PER_ITER) {
        //     Mul<float, false>(
        //         X1BCastMulX2Offset[curAivN - resN], X2Offset[curAivN - resN], X1BCast[curAivN - resN], 0UL, curAivM,
        //         {1, 1, 1, repeatStride, 0, repeatStride});
        //     resN = resN - NUM_ELEMENTS_PER_ITER;
        // }
        // if (resN > 0) {
        //     Mul<float, true>(
        //         X1BCastMulX2Offset[curAivN - resN], X2Offset[curAivN - resN], X1BCast[curAivN - resN], resN, curAivM,
        //         {1, 1, 1, repeatStride, 0, repeatStride});
        // }
        /**
         * X1BCast
         */
        Mul<float, false>(
            X1BCastMulX2Offset[curAivN - resN], X2Offset[curAivN - resN], X1RowSumBCast[curAivN - resN], 0UL, curAivM,
            {1, 1, 1, repeatStride, 0, repeatStride});

        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void DequantAndAccu(uint32_t curAivM, uint32_t curAivN, uint32_t kidx, uint32_t midx)
    {
        WaitFlag<HardEvent::MTE2_V>(eMmOut_);
        uint8_t dstRepeatStride = 8UL;
        uint8_t srcRepeatStride = 8UL;

        Cast<float, int32_t>(mmOutFp32, mmOut, RoundMode::CAST_NONE, curAivM * ubCalcN_);
        PipeBarrier<PIPE_V>();
        X2OffsetProcess(curAivM, curAivN, kidx, midx);
        uint8_t src0RepeatStride = 8UL;
        uint8_t src1RepeatStride = 8UL;
        Sub<float, false>(
            mmOutFp32, mmOutFp32, X1BCastMulX2Offset, 0UL, FOLD4 * curAivM,
            {1, 1, 1, dstRepeatStride, src0RepeatStride, src1RepeatStride});
        PipeBarrier<PIPE_V>();
        int32_t resN = curAivN;
        uint8_t repeatStride = CeilDiv(curAivN, ALIGN_UNIT_8);

        // if (midx == 0) {
        WaitFlag<HardEvent::MTE2_V>(eX2Scale_);
        // }
        while (resN >= NUM_ELEMENTS_PER_ITER) {
            Mul<float, false>(
                mmOutFp32[curAivN - resN], X2Scale[curAivN - resN], mmOutFp32[curAivN - resN], 0UL, curAivM,
                {1, 1, 1, repeatStride, 0, repeatStride});
            resN = resN - NUM_ELEMENTS_PER_ITER;
        }
        if (resN > 0) {
            Mul<float, true>(
                mmOutFp32[curAivN - resN], X2Scale[curAivN - resN], mmOutFp32[curAivN - resN], resN, curAivM,
                {1, 1, 1, repeatStride, 0, repeatStride});
        }
        PipeBarrier<PIPE_V>();
        uint32_t moffset = ubCalcM_ * midx * curAivN;
        Add<float, false>(
            dequantAccu[moffset], mmOutFp32, dequantAccu[moffset], 0UL, FOLD4 * curAivM,
            {1, 1, 1, dstRepeatStride, src0RepeatStride, src1RepeatStride});
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyInMMOut(uint32_t midx, uint32_t realM, uint32_t CurAicN)
    {
        GlobalTensor<int32_t> src = mmOutGlobal_[wsPingFlag_ ? offsetWorkspaceC_ : offsetWorkspacePong_];
        uint32_t moffset = (subBlockIdx_ * SingleVecM + ubCalcM_ * midx) * CurAicN;
        src = src[moffset];
        DataCopy(mmOut, src, realM * CurAicN);
        SetFlag<HardEvent::MTE2_V>(eMmOut_);
    }

    __aicore__ inline void CastCopyOut(uint32_t curAivM, uint32_t curAivN)
    {
        WaitFlag<HardEvent::MTE2_V>(eX1Scale_);
        uint8_t dstRepeatStride = 8UL;
        Brcb(X1BrcbScale, X1Scale, CeilDiv(curAivM, ALIGN_UNIT_8), {1, dstRepeatStride});
        PipeBarrier<PIPE_V>();
        int32_t resN = curAivN;
        uint8_t repeatStride = CeilDiv(curAivN, ALIGN_UNIT_8);
        while (resN >= NUM_ELEMENTS_PER_ITER) {
            Mul(dequantAccu[curAivN - resN], X1BrcbScale, dequantAccu[curAivN - resN], NUM_ELEMENTS_PER_ITER, curAivM,
                {1, 0, 1, repeatStride, 1, repeatStride});
            resN = resN - NUM_ELEMENTS_PER_ITER;
        }
        if (resN > 0) {
            Mul(dequantAccu[curAivN - resN], X1BrcbScale, dequantAccu[curAivN - resN], resN, curAivM,
                {1, 0, 1, repeatStride, 1, repeatStride});
        }
        PipeBarrier<PIPE_V>();
        Cast(dequantOut, dequantAccu, RoundMode::CAST_RINT, curAivM * curAivN);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
        uint64_t stride = DATA_BLOCK / sizeof(yType);
        DataCopyParams copyParams{
            uint16_t(curAivM), uint16_t(curAivN / stride), // * sizeof(bfloat16) / 32B
            0, uint16_t((block_.matmulTilingData_->N - curAivN) / stride)};
        uint64_t offset = offset_.offsetC;
        offset += subBlockIdx_ * SingleVecM * block_.matmulTilingData_->N;
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
        DataCopy(yGlobal_[offset], dequantOut, copyParams);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
        return;
    }

    __aicore__ inline void shiftFlagAL1()
    {
        aL1PingFlag_ = !aL1PingFlag_;
        aL1_ = aL1PingFlag_ ? aL1Ping_ : aL1Pong_;
        eAL1_12_ = aL1PingFlag_ ? eAL1Ping12_ : eAL1Pong12_;
        eAL1_21_ = aL1PingFlag_ ? eAL1Ping21_ : eAL1Pong21_;
    }

    __aicore__ inline void shiftFlagBL1()
    {
        bL1PingFlag_ = !bL1PingFlag_;
        bL1_ = bL1PingFlag_ ? bL1Ping_ : bL1Pong_;
        eBL1_12_ = bL1PingFlag_ ? eBL1Ping12_ : eBL1Pong12_;
        eBL1_21_ = bL1PingFlag_ ? eBL1Ping21_ : eBL1Pong21_;
    }

    __aicore__ inline void CubeProcess(uint32_t CurAicM, uint32_t CurAicN, uint32_t kidx)
    {
        if (kidx % stepka_ == 0) {
            // INT4也要按照INT8搬
            WaitFlag<HardEvent::MTE1_MTE2>(eAL1_12_);
            Nd2NzParams nd2nzParamsA;
            nd2nzParamsA.ndNum = 1;
            nd2nzParamsA.srcDValue = block_.matmulTilingData_->Ka;
            nd2nzParamsA.srcNdMatrixStride = 0;
            nd2nzParamsA.dstNzNStride = 1;
            nd2nzParamsA.dstNzMatrixStride = 0;
            nd2nzParamsA.dstNzC0Stride = CeilAlign(CurAicM, ALIGN_UNIT_16);
            nd2nzParamsA.nValue = CurAicM;               //这次实际实际的计算的东西
            nd2nzParamsA.dValue = stepka_ * groupSizeK_; //拷贝K的长度
            DataCopy(
                aL1_.template ReinterpretCast<int8_t>(), x1Global_[offset_.offsetA + kidx * groupSizeK_], nd2nzParamsA);
            SetFlag<HardEvent::MTE2_MTE1>(eAL1_21_);
            WaitFlag<HardEvent::MTE2_MTE1>(eAL1_21_);
        }
        if (kidx % stepkb_ == 0) {
            WaitFlag<HardEvent::MTE1_MTE2>(eBL1_12_);
            Nd2NzParams nd2nzParamsB;
            nd2nzParamsB.ndNum = 1;
            nd2nzParamsB.srcDValue = block_.matmulTilingData_->Ka;
            nd2nzParamsB.srcNdMatrixStride = 0;
            nd2nzParamsB.dstNzNStride = 1;
            nd2nzParamsB.dstNzMatrixStride = 0;
            nd2nzParamsB.dstNzC0Stride = CeilAlign(CurAicN, ALIGN_UNIT_16);
            nd2nzParamsB.nValue = CurAicN;
            nd2nzParamsB.dValue = stepkb_ * groupSizeK_;
            DataCopy(
                bL1_.template ReinterpretCast<int8_t>(), x2Global_[offset_.offsetB + kidx * groupSizeK_], nd2nzParamsB);
            SetFlag<HardEvent::MTE2_MTE1>(eBL1_21_);
            WaitFlag<HardEvent::MTE2_MTE1>(eBL1_21_);
        }

        mmObj_.SetTensorA(aL1_[kidx % stepka_ * groupSizeK_ * CeilAlign(CurAicM, ALIGN_UNIT_16)], /*transa*/ false);
        mmObj_.SetTensorB(bL1_[kidx % stepkb_ * groupSizeK_ * baseN_], /*transb*/ true);

        mmObj_.SetSingleShape(block_.params_.singleCoreM, block_.params_.singleCoreN, groupSizeK_);
        mmObj_.Iterate(false);
        if ((kidx + 1) % stepka_ == 0) {
            SetFlag<HardEvent::MTE1_MTE2>();
            shiftFlagAL1();
        }
        if ((kidx + 1) % stepkb_ == 0) {
            SetFlag<HardEvent::MTE1_MTE2>(eBL1_12_);
            shiftFlagBL1();
        }
        mmOut = wsPingFlag_ ? mmOutPing : mmOutPong;
        mmOutFp32 = wsPingFlag_ ? mmOutFp32Ping : mmOutFp32Pong;
        CrossCoreWaitFlag(V2C_PING_FLAG | wsPingFlag_);
        mmObj_.GetTensorC(mmOut, 0, true);
        CrossCoreSetFlag<CV_SYNC_FLAG, PIPE_FIX>(C2V_PING_FLAG | wsPingFlag_);
    }

    __aicore__ inline void BasicMMDequantCompute(uint32_t CurAicM, uint32_t CurAicN, uint32_t kidx, int32_t CurAivM)
    {
        if ASCEND_IS_AIC {
            CubeProcess(CurAicM, CurAicN, kidx);
        }
        if ASCEND_IS_AIV {
            if (CurAivM > 0) {
                uint64_t mloop = CeilDiv(CurAivM, ubCalcM_);
                uint32_t tailM = CurAivM - ubCalcM_ * (mloop - 1);
                // for (uint32_t mUbLoopIdx = 0; mUbLoopIdx < mloop; ++mUbLoopIdx) {// 不需要循环了

                // if (mUbLoopIdx == 0) {
                // }
                // CopyInMMOut(mUbLoopIdx, mloop == 1 ? tailM : ubCalcM_, CurAicN);
                // if (mUbLoopIdx == mloop - 1) {
                // }
                CrossCoreWaitFlag(C2V_PING_FLAG | wsPingFlag_); // wait4cube
                // DequantAndAccu(mUbLoopIdx == mloop - 1 ? tailM : ubCalcM_, CurAicN, kidx, mUbLoopIdx);
                DequantAndAccu(CurAivM, CurAicN, kidx);
                CrossCoreSetFlag<2, PIPE_MTE2>(V2C_PING_FLAG | wsPingFlag_); // NotifyCube
                // }
            } else {
                CrossCoreWaitFlag(C2V_PING_FLAG | wsPingFlag_);
                CrossCoreSetFlag<2, PIPE_MTE2>(V2C_PING_FLAG | wsPingFlag_);
            }
        }
        wsPingFlag_ = !wsPingFlag_;
    }

    __aicore__ inline uint32_t GetCurAivM()
    { // 计算m轴尾块
        uint32_t curAivM = SingleVecM;
        if (block_.params_.singleCoreM != baseM_) {
            if (subBlockIdx_ == 0) {
                curAivM = block_.params_.singleCoreM > curAivM ? curAivM : block_.params_.singleCoreM;
            } else {
                curAivM = block_.params_.singleCoreM > curAivM ? block_.params_.singleCoreM - curAivM : 0UL;
            }
        }
        return curAivM;
    }

    __aicore__ inline void OneTileCompute(uint64_t mTileIndex, uint64_t nTileIndex)
    {
        for (uint64_t j = 0; j < block_.realRound_; j++) {
            // 更新此次基本块的大小和输入输出地址
            update_.template UpdateBlockParamsAndCalcGmOffset<FORMAT_X1, FORMAT_X2, /*atrans*/ false, /*btrans*/ true>(
                block_.params_, offset_, mTileIndex, nTileIndex);
            uint32_t aivM = GetCurAivM(); // 本次迭代的 实际的M
            if ASCEND_IS_AIV {
                if (aivM > 0) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
                    Duplicate(dequantAccu, float(0), aivM* ubCalcN_);
                    PipeBarrier<PIPE_V>();
                    CopyInX1Scale(aivM);
                }
            }
            for (uint64_t k = 0; k < nKgroups_; k++) { // for k 遍历
                if (aivM > 0) {
                    CopyInX2Scale(k, block_.params_.singleCoreN);
                    CopyInX2Offset(k, block_.params_.singleCoreN);
                }
                BasicMMDequantCompute(block_.params_.singleCoreM, block_.params_.singleCoreN, k, aivM);
            }
            block_.UpdateBlockIndex();
            if ASCEND_IS_AIV {
                if (aivM > 0) {
                    CastCopyOut(aivM, block_.params_.singleCoreN);
                }
            }
        }
    }
};

} // namespace AscendC
#endif