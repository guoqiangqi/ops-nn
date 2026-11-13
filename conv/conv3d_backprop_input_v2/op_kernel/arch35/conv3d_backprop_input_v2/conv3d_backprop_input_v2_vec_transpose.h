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
 * \file conv3d_backprop_input_v2_vec_transpose.h
 * \brief
 */

#ifndef CONV3D_BACKPROP_INPUT_V2_VEC_TRANSPOSE_ADVANCE_H
#define CONV3D_BACKPROP_INPUT_V2_VEC_TRANSPOSE_ADVANCE_H

namespace AscendC {
namespace DxVecTranspose {
static constexpr uint8_t SYNC_MODE0 = 0;
static constexpr uint8_t SYNC_MODE2 = 2;
static constexpr uint16_t SYNC_AIV_ONLY_ALL_DET_FLAG = 2;
static constexpr uint16_t SYNC_AIV_AIC_DET_FLAG = 6;
#if (__CUBE_VECTOR_FUSION_ONLY__ || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
static constexpr uint32_t MULTIPLE_AIV_TO_AIC = 1;
#else
static constexpr uint32_t MULTIPLE_AIV_TO_AIC = 2;
#endif
static constexpr uint32_t DATA_BLOCK_SIZE = 32;
static constexpr uint32_t POWER_5 = 5;

static constexpr uint32_t POINTS_PER_BLOCK_FP32 = 8;  // 8: 32bit数据VNCHWCONV一个dataBlock是8个point
static constexpr uint32_t POINTS_PER_BLOCK_FP16 = 16; // 16: 16bit数据VNCHWCONV一个dataBlock是16个point
static constexpr uint32_t POINTS_PER_BLOCK_INT8 = 64; // 64: 8bit时需要用到高低位，一次高低位完成2个dataBlock

template <typename filterType>
class Conv3dDxVecTranspose {
protected:
    static constexpr uint32_t CIN0 = 16;
    static constexpr uint32_t MAX_COPY_IN_CHANNELS = 4095; // DataCopyPad blockCount 的 12 位上限
    static constexpr bool IS_8BIT_FILTER = std::is_same<filterType, hifloat8_t>::value ||
                                           std::is_same<filterType, fp8_e4m3fn_t>::value ||
                                           std::is_same<filterType, int8_t>::value;
    using CopyOutParams = typename std::conditional<IS_8BIT_FILTER, DataCopyExtParams, DataCopyParams>::type;

    GlobalTensor<filterType> filterGm_;
    GlobalTensor<filterType> ubOutGm_; // tmp workspace to store filter matrix with format NDHWC1C0
    TPipe tPipe_;
    TQue<QuePosition::VECIN, 1> vecInQueue_;
    TQue<QuePosition::VECOUT, 1> vecOutQueue_;
    uint32_t cout_ = 0;
    uint32_t cin_ = 0;
    uint32_t cin0Tail_ = 0;
    uint32_t cin1_ = 0;
    uint32_t dkhkwk_ = 0;
    uint32_t dkhkwkSize_ = 0;
    uint32_t dkhkwkSizeAlign_ = 0;
    uint64_t totalCnt_ = 0; // cout * cin1
    uint32_t tailBlockCnt_ = 0;
    uint64_t calBlockRound_ = 0;
    uint32_t usedCoreNum_ = 0;
    uint32_t c0InBytes_ = 0;
    uint32_t c0OutBytes_ = 0;
    uint8_t rightPadPoint_ = 0;
    uint64_t coutInStride_ = 0;
    uint64_t coutOutStride_ = 0;
    uint32_t maxBatchBlocks_ = 1;
    DataCopyExtParams copyInParams_{};
    CopyOutParams copyOutParams_{};
    TransDataTo5HDParams transDataParams_{};

    __aicore__ inline void InitTilingData(const Conv3DBackpropInputArch35TilingData& tilingData)
    {
        cout_ = tilingData.cout;
        cin_ = tilingData.cin;
        cin1_ = (cin_ + CIN0 - 1) / CIN0;
        cin0Tail_ = cin_ - (cin1_ - 1) * CIN0;
        // 每个通道完整搬入 DHW，UB 内按 32B 对齐。
        dkhkwk_ = tilingData.dk * tilingData.hk * tilingData.wk;
        dkhkwkSize_ = dkhkwk_ * sizeof(filterType);
        dkhkwkSizeAlign_ = ((dkhkwkSize_ + DATA_BLOCK_SIZE - 1) >> POWER_5) * DATA_BLOCK_SIZE;
        totalCnt_ = static_cast<uint64_t>(cout_) * static_cast<uint64_t>(cin1_); // 一共处理多少个cin0_*dkhkwk_
        if (totalCnt_ < GetBlockNum() * MULTIPLE_AIV_TO_AIC) {                   // vec视角
            usedCoreNum_ = (totalCnt_ + 1) >> 1;                                 // cube视角
        } else {
            usedCoreNum_ = GetBlockNum();
        }
        calBlockRound_ = totalCnt_ / (usedCoreNum_ * MULTIPLE_AIV_TO_AIC);
        tailBlockCnt_ = this->totalCnt_ - this->calBlockRound_ * (this->usedCoreNum_ * MULTIPLE_AIV_TO_AIC);

        c0InBytes_ = CIN0 * dkhkwkSizeAlign_;
        // 8bit 的 VNCHWCONV 将两半输出排成 32 lane，其他类型使用 16 lane。
        c0OutBytes_ = IS_8BIT_FILTER ? 2 * c0InBytes_ : c0InBytes_;
        rightPadPoint_ = static_cast<uint8_t>((dkhkwkSizeAlign_ - dkhkwkSize_) / sizeof(filterType));
        coutInStride_ = static_cast<uint64_t>(cin_) * dkhkwk_;
        coutOutStride_ = static_cast<uint64_t>(cin1_) * CIN0 * dkhkwk_;
        copyInParams_.blockLen = dkhkwkSize_;
        copyOutParams_.blockCount = dkhkwk_;
        if constexpr (IS_8BIT_FILTER) {
            // 每个 32B UB 行只有前 16B 有效，写出时由 DataCopyPad 跳过其余部分。
            copyOutParams_.dstStride = (cin1_ - 1) * CIN0 * sizeof(filterType);
            copyOutParams_.blockLen = CIN0 * sizeof(filterType);
        } else {
            copyOutParams_.dstStride = ((cin1_ - 1) * CIN0 * sizeof(filterType)) >> POWER_5;
            copyOutParams_.blockLen = (CIN0 * sizeof(filterType)) >> POWER_5;
        }
        InitTransDataTo5DParams(transDataParams_);
    }

    __aicore__ inline void CopyInToUB(uint64_t srcGmOffset, uint16_t blockCount)
    {
        LocalTensor<filterType> vecInBuf = vecInQueue_.template AllocTensor<filterType>();
        DataCopyExtParams loadGm2UbParams = copyInParams_;
        loadGm2UbParams.blockCount = blockCount;
        if constexpr (IS_8BIT_FILTER) {
            // 指令不支持hifloat8_t,fp8_e4m3fn_t，用uint8_t伪装
            DataCopyPadExtParams<uint8_t> padExtParams{true, 0, rightPadPoint_, 0};
            DataCopyPad<uint8_t, PaddingMode::Normal>(vecInBuf.template ReinterpretCast<uint8_t>(),
                                                      filterGm_.template ReinterpretCast<uint8_t>()[srcGmOffset],
                                                      loadGm2UbParams, padExtParams);
        } else {
            DataCopyPadExtParams<filterType> padExtParams{true, 0, rightPadPoint_, 0};
            DataCopyPad<filterType, PaddingMode::Normal>(vecInBuf, filterGm_[srcGmOffset], loadGm2UbParams,
                                                         padExtParams);
        }
        vecInQueue_.EnQue(vecInBuf);
    }

    __aicore__ inline void InitTransDataTo5DParams(TransDataTo5HDParams& transDataParams)
    {
        transDataParams.dstHighHalf = false;
        transDataParams.srcHighHalf = false;
        transDataParams.repeatTimes = static_cast<uint16_t>(dkhkwkSizeAlign_ >> POWER_5); // 只针对16和32bit
        if (transDataParams.repeatTimes == 1) { // 参考AscendC API的使用说明，当repeatTimes为1时，repStride需要设置为0
            transDataParams.dstRepStride = 0; // 单位 dataBlock
            transDataParams.srcRepStride = 0; // 单位 dataBlock
        } else {
            if constexpr (std::is_same<filterType, float>::value) { // 单位 dataBlock
                transDataParams.dstRepStride = (CIN0 * POINTS_PER_BLOCK_FP32 * sizeof(filterType)) >> POWER_5;
            } else if constexpr (std::is_same<filterType, bfloat16_t>::value || std::is_same<filterType, half>::value) {
                transDataParams.dstRepStride = (CIN0 * POINTS_PER_BLOCK_FP16 * sizeof(filterType)) >> POWER_5;
            } else if constexpr (IS_8BIT_FILTER) {
                transDataParams.dstRepStride = (CIN0 * POINTS_PER_BLOCK_INT8 * sizeof(filterType)) >> POWER_5;
            }
            transDataParams.srcRepStride = 1; // 单位 dataBlock
        }
    }

    __aicore__ inline void TransFormat(uint64_t srcAddr, uint64_t dstAddr)
    {
        TransDataTo5HDParams transDataParams = transDataParams_;
        uint64_t dstLocalList[16]; // 16: VNCHWCONV一次处理16个dataBlock，此处必须是立即数
        uint64_t srcLocalList[16]; // 16: VNCHWCONV一次处理16个dataBlock，此处必须是立即数
        // 各支持类型的目标地址都是连续的 32B 块，源地址按对齐后的 DHW 字节数递增。
#pragma unroll
        for (uint32_t i = 0; i < CIN0; ++i) {
            dstLocalList[i] = dstAddr + i * DATA_BLOCK_SIZE;
            srcLocalList[i] = srcAddr + i * dkhkwkSizeAlign_;
        }

        if constexpr (IS_8BIT_FILTER) {
            TransDataTo5HD<uint8_t>(dstLocalList, srcLocalList, transDataParams);
            transDataParams.srcHighHalf = true;
#pragma unroll
            for (uint32_t i = 0; i < CIN0; ++i) {
                dstLocalList[i] += CIN0 * DATA_BLOCK_SIZE;
            }
            TransDataTo5HD<uint8_t>(dstLocalList, srcLocalList, transDataParams);
        } else {
            TransDataTo5HD<filterType>(dstLocalList, srcLocalList, transDataParams);
        }
    }

    __aicore__ inline void CopyOutToGm(const LocalTensor<filterType>& vecOutBuf, uint64_t dstGmOffset)
    {
        if constexpr (IS_8BIT_FILTER) {
            DataCopyPad<filterType>(ubOutGm_[dstGmOffset], vecOutBuf, copyOutParams_);
        } else {
            DataCopy<filterType>(ubOutGm_[dstGmOffset], vecOutBuf, copyOutParams_);
        }
    }

    __aicore__ inline void CopyOutBatch(
        LocalTensor<filterType>& vecOutBuf, uint64_t& dstGmOffset, uint32_t& cin1Idx, uint32_t batchBlocks)
    {
        const uint32_t outBlockElems = c0OutBytes_ / sizeof(filterType);
        uint32_t outOffset = 0;
        if (cin1_ == 1) {
            for (uint32_t i = 0; i < batchBlocks; ++i) {
                CopyOutToGm(vecOutBuf[outOffset], dstGmOffset);
                outOffset += outBlockElems;
                dstGmOffset += coutOutStride_;
            }
            return;
        }

        const uint64_t coutGap = coutOutStride_ - static_cast<uint64_t>(cin1_) * CIN0;
        while (batchBlocks > 0) {
            const uint32_t coutRemaining = cin1_ - cin1Idx;
            const uint32_t count = batchBlocks < coutRemaining ? batchBlocks : coutRemaining;
            for (uint32_t i = 0; i < count; ++i) {
                CopyOutToGm(vecOutBuf[outOffset], dstGmOffset);
                outOffset += outBlockElems;
                dstGmOffset += CIN0;
            }
            cin1Idx += count;
            if (cin1Idx == cin1_) {
                cin1Idx = 0;
                dstGmOffset += coutGap;
            }
            batchBlocks -= count;
        }
    }

    __aicore__ inline void ProcessBatch(
        uint64_t srcGmOffset, uint64_t& dstGmOffset, uint32_t& cin1Idx, uint32_t batchBlocks, uint16_t channels)
    {
        CopyInToUB(srcGmOffset, channels);
        LocalTensor<filterType> vecInBuf = vecInQueue_.template DeQue<filterType>();
        LocalTensor<filterType> vecOutBuf = vecOutQueue_.template AllocTensor<filterType>();
        uint64_t srcAddr = reinterpret_cast<uint64_t>(vecInBuf.GetPhyAddr());
        uint64_t dstAddr = reinterpret_cast<uint64_t>(vecOutBuf.GetPhyAddr());
        for (uint32_t i = 0; i < batchBlocks; ++i) {
            TransFormat(srcAddr, dstAddr);
            srcAddr += c0InBytes_;
            dstAddr += c0OutBytes_;
        }
        // 整批转置发出后释放输入 UB，队列保证后续 MTE2 复用前等待 VEC 读取结束。
        vecInQueue_.FreeTensor(vecInBuf);
        vecOutQueue_.EnQue(vecOutBuf);

        vecOutBuf = vecOutQueue_.template DeQue<filterType>();
        CopyOutBatch(vecOutBuf, dstGmOffset, cin1Idx, batchBlocks);
        vecOutQueue_.FreeTensor(vecOutBuf);
    }

    __aicore__ inline void ProcessRange(uint64_t firstBlock, uint64_t remaining)
    {
        const uint64_t coutIdx = firstBlock / cin1_;
        uint32_t cin1Idx = firstBlock % cin1_;
        uint64_t srcGmOffset = coutIdx * coutInStride_ + static_cast<uint64_t>(cin1Idx) * CIN0 * dkhkwk_;
        uint64_t dstGmOffset = coutIdx * coutOutStride_ + static_cast<uint64_t>(cin1Idx) * CIN0;

        while (remaining > 0) {
            uint32_t batchBlocks = remaining < maxBatchBlocks_ ? static_cast<uint32_t>(remaining) : maxBatchBlocks_;
            uint32_t channels = batchBlocks * CIN0;
            const uint32_t coutRemaining = cin1_ - cin1Idx;
            // 非整块 Cin 只能出现在批末，避免下一 Cout 的通道落入尾块的 UB 区间。
            if (cin0Tail_ != CIN0 && batchBlocks >= coutRemaining) {
                batchBlocks = coutRemaining;
                channels = (batchBlocks - 1) * CIN0 + cin0Tail_;
            }
            ProcessBatch(srcGmOffset, dstGmOffset, cin1Idx, batchBlocks, static_cast<uint16_t>(channels));
            srcGmOffset += static_cast<uint64_t>(channels) * dkhkwk_;
            remaining -= batchBlocks;
        }
    }
    __aicore__ inline void VecNotifyCube()
    {
#if __CUBE_VECTOR_FUSION_ONLY__
        ffts_cross_core_sync(PIPE_MTE3, GetffstMsg(0x0, SYNC_AIV_AIC_DET_FLAG)); // don't support mode 0
        wait_flag_dev(PIPE_MTE3, SYNC_AIV_AIC_DET_FLAG);
        AscendC::TQueSync<PIPE_MTE3, PIPE_MTE2> sync;
        sync.SetFlag((event_t)SYNC_AIV_AIC_DET_FLAG);
#else
        CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL_DET_FLAG);
        CrossCoreWaitFlag(SYNC_AIV_ONLY_ALL_DET_FLAG);
        CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_AIV_AIC_DET_FLAG);
#endif
    }

public:
    __aicore__ inline Conv3dDxVecTranspose() {}
    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR workSpace,
                                const Conv3DBackpropInputArch35TilingData& tilingData)
    {
        InitTilingData(tilingData);
        filterGm_.SetGlobalBuffer((__gm__ filterType*)filter);   // ub输入数据
        ubOutGm_.SetGlobalBuffer((__gm__ filterType*)workSpace); // ub输出数据
        const uint32_t ubBlocks = TOTAL_UB_SIZE / (c0InBytes_ + c0OutBytes_);
        const uint32_t dmaBlocks = MAX_COPY_IN_CHANNELS / CIN0;
        // 合法 tiling 至少容纳一块；保留旧的单块分配，避免零块批次。
        if (ubBlocks == 0) {
            const uint32_t halfUbSize = TOTAL_UB_SIZE / HALF_FACTOR;
            maxBatchBlocks_ = 1;
            tPipe_.InitBuffer(vecInQueue_, 1, halfUbSize);
            tPipe_.InitBuffer(vecOutQueue_, 1, halfUbSize);
            return;
        }
        maxBatchBlocks_ = ubBlocks < dmaBlocks ? ubBlocks : dmaBlocks;
        if (cin0Tail_ != CIN0 && maxBatchBlocks_ > cin1_) {
            maxBatchBlocks_ = cin1_;
        }
        const uint64_t maxCoreBlocks = calBlockRound_ + (tailBlockCnt_ != 0 ? 1 : 0);
        if (maxBatchBlocks_ > maxCoreBlocks) {
            maxBatchBlocks_ = static_cast<uint32_t>(maxCoreBlocks);
        }
        tPipe_.InitBuffer(vecInQueue_, 1, maxBatchBlocks_ * c0InBytes_);
        tPipe_.InitBuffer(vecOutQueue_, 1, maxBatchBlocks_ * c0OutBytes_);
    }
    __aicore__ inline void Process()
    {
        // here is AIV
        if (GetBlockIdx() >= usedCoreNum_ * MULTIPLE_AIV_TO_AIC) {
            VecNotifyCube();
            return;
        }

        uint64_t blockCntOffset = 0;
        if (GetBlockIdx() < tailBlockCnt_) {
            ++calBlockRound_;
            blockCntOffset = calBlockRound_ * GetBlockIdx();
        } else {
            blockCntOffset = tailBlockCnt_ + calBlockRound_ * GetBlockIdx();
        }

        ProcessRange(blockCntOffset, calBlockRound_);
        VecNotifyCube();
    }
    __aicore__ inline void Destroy()
    {
        vecInQueue_.FreeAllEvent();
        vecOutQueue_.FreeAllEvent();
        tPipe_.Destroy();
    }
};
} // namespace DxVecTranspose
} // namespace AscendC

#endif // CONV3D_BACKPROP_INPUT_V2_VEC_TRANSPOSE_ADVANCE_H
