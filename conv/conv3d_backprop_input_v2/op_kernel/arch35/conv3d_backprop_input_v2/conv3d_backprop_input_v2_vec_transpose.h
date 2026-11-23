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
    // 按双缓冲可容纳的有效批大小判断，拆分后的小批和尾批可以低于该值。
    static constexpr uint32_t DOUBLE_BUFFER_MIN_BATCH_BLOCKS = 4;
    static constexpr bool IS_8BIT_FILTER = std::is_same<filterType, hifloat8_t>::value ||
                                           std::is_same<filterType, fp8_e4m3fn_t>::value ||
                                           std::is_same<filterType, int8_t>::value;
    using CopyOutParams = typename std::conditional<IS_8BIT_FILTER, DataCopyExtParams, DataCopyParams>::type;

    GlobalTensor<filterType> filterGm_;
    GlobalTensor<filterType> ubOutGm_; // tmp workspace to store filter matrix with format NDHWC1C0
    TPipe tPipe_;
    TQue<QuePosition::VECIN, 2> vecInQueue_;
    TQue<QuePosition::VECOUT, 1> vecOutQueue_;
    uint32_t cout_ = 0;
    uint32_t cin_ = 0;
    uint32_t cin0Tail_ = 0;
    uint32_t cin1_ = 0;
    uint32_t dkhkwk_ = 0;
    uint32_t dkhkwkSize_ = 0;
    uint32_t dkhkwkSizeAlign_ = 0;
    uint64_t firstBlock_ = 0;
    uint64_t coreBlocks_ = 0;
    uint32_t c0InBytes_ = 0;
    uint32_t c0OutBytes_ = 0;
    uint8_t rightPadPoint_ = 0;
    uint64_t coutInStride_ = 0;
    uint64_t coutOutStride_ = 0;
    uint32_t maxBatchBlocks_ = 1;
    uint32_t smallBatchBlocks_ = 0;
    uint64_t largeBatchesLeft_ = 0;
    uint64_t batchesLeft_ = 0;
    bool useDoubleBuffer_ = false;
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
        const uint64_t totalBlocks = static_cast<uint64_t>(cout_) * cin1_;
        const uint32_t usedCoreNum = totalBlocks < GetBlockNum() * MULTIPLE_AIV_TO_AIC ? (totalBlocks + 1) >> 1 :
                                                                                         GetBlockNum();
        const uint32_t usedVecCores = usedCoreNum * MULTIPLE_AIV_TO_AIC;
        const uint32_t coreIdx = GetBlockIdx();
        if (coreIdx < usedVecCores) {
            const uint64_t baseBlocks = totalBlocks / usedVecCores;
            const uint32_t extraCores = totalBlocks % usedVecCores;
            coreBlocks_ = baseBlocks + (coreIdx < extraCores ? 1 : 0);
            firstBlock_ = baseBlocks * coreIdx + (coreIdx < extraCores ? coreIdx : extraCores);
        }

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

    __aicore__ inline void CopyOutBatch(LocalTensor<filterType>& vecOutBuf, uint64_t& dstGmOffset, uint32_t& cin1Idx,
                                        uint32_t batchBlocks)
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

    __aicore__ inline void TransposeBatch(uint32_t batchBlocks)
    {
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
    }

    __aicore__ inline void WriteBatch(uint64_t& dstGmOffset, uint32_t& cin1Idx, uint32_t batchBlocks)
    {
        LocalTensor<filterType> vecOutBuf = vecOutQueue_.template DeQue<filterType>();
        CopyOutBatch(vecOutBuf, dstGmOffset, cin1Idx, batchBlocks);
        vecOutQueue_.FreeTensor(vecOutBuf);
    }

    template <bool BALANCED>
    __aicore__ inline uint32_t CopyInNextBatch(uint64_t& srcGmOffset, uint32_t& srcCin1Idx, uint64_t& remaining)
    {
        uint32_t batchBlocks = remaining < maxBatchBlocks_ ? static_cast<uint32_t>(remaining) : maxBatchBlocks_;
        if constexpr (BALANCED) {
            if (batchesLeft_ == 0) {
                uint64_t segmentBlocks = remaining;
                if (cin0Tail_ != CIN0 && segmentBlocks > cin1_ - srcCin1Idx) {
                    segmentBlocks = cin1_ - srcCin1Idx;
                }
                // 每个连续 GM 段只计算一次均分参数，避免每次预取重复除法。
                batchesLeft_ = (segmentBlocks - 1) / maxBatchBlocks_ + 1;
                smallBatchBlocks_ = static_cast<uint32_t>(segmentBlocks / batchesLeft_);
                largeBatchesLeft_ = segmentBlocks - static_cast<uint64_t>(smallBatchBlocks_) * batchesLeft_;
            }
            batchBlocks = smallBatchBlocks_;
            if (largeBatchesLeft_ > 0) {
                ++batchBlocks;
                --largeBatchesLeft_;
            }
            --batchesLeft_;
        }
        uint32_t channels = batchBlocks * CIN0;
        if (cin0Tail_ != CIN0) {
            const uint32_t coutRemaining = cin1_ - srcCin1Idx;
            // 非整块 Cin 只能出现在批末，避免下一 Cout 的通道落入尾块的 UB 区间。
            if (batchBlocks >= coutRemaining) {
                batchBlocks = coutRemaining;
                channels = (batchBlocks - 1) * CIN0 + cin0Tail_;
                srcCin1Idx = 0;
            } else {
                srcCin1Idx += batchBlocks;
            }
        }
        CopyInToUB(srcGmOffset, static_cast<uint16_t>(channels));
        srcGmOffset += static_cast<uint64_t>(channels) * dkhkwk_;
        remaining -= batchBlocks;
        return batchBlocks;
    }

    template <bool PREFETCH>
    __aicore__ inline void ProcessRange()
    {
        const uint64_t coutIdx = firstBlock_ / cin1_;
        uint32_t srcCin1Idx = firstBlock_ % cin1_;
        uint32_t dstCin1Idx = srcCin1Idx;
        uint64_t srcGmOffset = coutIdx * coutInStride_ + static_cast<uint64_t>(srcCin1Idx) * CIN0 * dkhkwk_;
        uint64_t dstGmOffset = coutIdx * coutOutStride_ + static_cast<uint64_t>(dstCin1Idx) * CIN0;
        uint64_t remaining = coreBlocks_;

        if constexpr (PREFETCH) {
            uint32_t batchBlocks = CopyInNextBatch<true>(srcGmOffset, srcCin1Idx, remaining);
            uint32_t nextBatchBlocks = CopyInNextBatch<true>(srcGmOffset, srcCin1Idx, remaining);
            while (nextBatchBlocks > 0) {
                TransposeBatch(batchBlocks);
                // 释放当前输入槽后先提交后续 MTE2，再发出本批 MTE3，避免写回抢先占用 Scalar。
                const uint32_t prefetchedBlocks = remaining > 0 ?
                                                      CopyInNextBatch<true>(srcGmOffset, srcCin1Idx, remaining) :
                                                      0;
                WriteBatch(dstGmOffset, dstCin1Idx, batchBlocks);
                batchBlocks = nextBatchBlocks;
                nextBatchBlocks = prefetchedBlocks;
            }
            TransposeBatch(batchBlocks);
            WriteBatch(dstGmOffset, dstCin1Idx, batchBlocks);
        } else {
            while (remaining > 0) {
                const uint32_t batchBlocks = CopyInNextBatch<false>(srcGmOffset, srcCin1Idx, remaining);
                TransposeBatch(batchBlocks);
                WriteBatch(dstGmOffset, dstCin1Idx, batchBlocks);
            }
        }
    }

    __aicore__ inline void InitBuffers()
    {
        const uint32_t ubBlocks = TOTAL_UB_SIZE / (c0InBytes_ + c0OutBytes_);
        const uint32_t dmaBlocks = MAX_COPY_IN_CHANNELS / CIN0;
        // 合法 tiling 至少容纳一块。保留原来的单块分配分支。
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
        if (coreBlocks_ == 0) {
            maxBatchBlocks_ = 1;
        } else if (maxBatchBlocks_ > coreBlocks_) {
            maxBatchBlocks_ = static_cast<uint32_t>(coreBlocks_);
        }

        // 双缓冲为输入和输出各保留两个槽，单批容量减半。
        const uint32_t doubleUbBlocks = ubBlocks / 2;
        const uint32_t doubleBatchBlocks = doubleUbBlocks < maxBatchBlocks_ ? doubleUbBlocks : maxBatchBlocks_;
        if (coreBlocks_ > 1 && doubleBatchBlocks >= DOUBLE_BUFFER_MIN_BATCH_BLOCKS) {
            uint32_t firstBatchBlocks = doubleBatchBlocks;
            if (cin0Tail_ != CIN0) {
                const uint32_t firstCoutBlocks = cin1_ - firstBlock_ % cin1_;
                if (firstCoutBlocks < firstBatchBlocks) {
                    firstBatchBlocks = firstCoutBlocks;
                }
            }
            const uint64_t followingBlocks = coreBlocks_ - firstBatchBlocks;
            const bool hasLargeBatch = firstBatchBlocks >= DOUBLE_BUFFER_MIN_BATCH_BLOCKS ||
                                       followingBlocks >= DOUBLE_BUFFER_MIN_BATCH_BLOCKS;
            if (hasLargeBatch) {
                useDoubleBuffer_ = true;
                // 双缓冲仍能一次装下时拆成两批，让第二批 MTE2 可以与第一批 VEC 重叠。
                maxBatchBlocks_ = followingBlocks == 0 ? (firstBatchBlocks + 1) / 2 : doubleBatchBlocks;
            }
        }

        const uint8_t bufferSlots = useDoubleBuffer_ ? 2 : 1;
        tPipe_.InitBuffer(vecInQueue_, bufferSlots, maxBatchBlocks_ * c0InBytes_);
        tPipe_.InitBuffer(vecOutQueue_, bufferSlots, maxBatchBlocks_ * c0OutBytes_);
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
        InitBuffers();
    }
    __aicore__ inline void Process()
    {
        if (coreBlocks_ > 0) {
            if (useDoubleBuffer_) {
                ProcessRange<true>();
            } else {
                ProcessRange<false>();
            }
        }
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
