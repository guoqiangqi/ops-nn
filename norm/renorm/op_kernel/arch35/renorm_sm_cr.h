/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

// Template C: Slice-Major Cross-Core Reduction (SM-CR)
// 适用条件: blockSize × numBlocks > UB 容量 (归约量太大，单核无法完成)
// 沿归约轴 (numBlocks) 切分，多核协作归约，通过 workspace + SyncAll 聚合
// 对应 CCE: G5/G10/G11/G16 (reduce_rf + sync_0)

#ifndef _RENORM_SM_CR_H_
#define _RENORM_SM_CR_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "renorm_tiling_data.h"
#include "renorm_tiling_key.h"
#include "common/renorm_common.h"
#include "renorm_p_positive.h"
#include "renorm_p_zero.h"
#include "renorm_p_inf.h"
#include "renorm_maxnorm_zero.h"

namespace NsRenormSmCr {

using namespace AscendC;

constexpr int32_t NORM_MODE_P_POSITIVE = 0;
constexpr int32_t NORM_MODE_P_ZERO = 1;
constexpr int32_t NORM_MODE_P_INF = 2;
constexpr int32_t NORM_MODE_MAXNORM_ZERO = 3;

template <typename D_T_X>
class RenormSmCr {
public:
    __aicore__ inline RenormSmCr() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const RenormTilingData* tilingData);
    __aicore__ inline void Process();

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> dataBuf;
    TBuf<QuePosition::VECCALC> workBuf;
    TBuf<QuePosition::VECCALC> maskBuf;
    TBuf<QuePosition::VECCALC> zerosBuf;
    TBuf<QuePosition::VECCALC> onesBuf;
    TBuf<QuePosition::VECCALC> reduceBuf;
    TBuf<QuePosition::VECCALC> scaleBuf;
    TBuf<QuePosition::VECCALC> tmpBuf;
    TBuf<QuePosition::VECCALC> partialBuf;  // 跨核归约: 部分和 buffer

    GlobalTensor<D_T_X> inputGM;
    GlobalTensor<D_T_X> outputGM;
    GlobalTensor<float> workspaceGM;  // 跨核归约 workspace

    int64_t totalElements_ = 0;
    int64_t sliceCount_ = 0;
    int64_t blockSize_ = 0;
    int64_t numBlocks_ = 0;
    int64_t tileLength_ = 0;
    int64_t reduceSplitsPerCore_ = 0;
    int64_t coreNum_ = 0;
    float p_ = 0.0f;
    float maxNorm_ = 0.0f;
    float eps_ = 0.0f;
    int32_t normMode_ = 0;
};

template <typename D_T_X>
__aicore__ inline void RenormSmCr<D_T_X>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
    const RenormTilingData* tilingData)
{
    totalElements_ = tilingData->totalElements;
    sliceCount_ = tilingData->sliceCount;
    blockSize_ = tilingData->blockSize;
    numBlocks_ = tilingData->numBlocks;
    tileLength_ = tilingData->tileLength;
    reduceSplitsPerCore_ = tilingData->reduceSplitsPerCore;
    p_ = tilingData->p;
    maxNorm_ = tilingData->maxNorm;
    eps_ = tilingData->eps;
    normMode_ = tilingData->normMode;

    if (totalElements_ == 0 || sliceCount_ == 0 || reduceSplitsPerCore_ == 0) {
        return;
    }

    inputGM.SetGlobalBuffer((__gm__ D_T_X*)x, totalElements_);
    outputGM.SetGlobalBuffer((__gm__ D_T_X*)y, totalElements_);

    // workspace: coreNum × sliceCount × sizeof(float) 用于 partial norm
    workspaceGM.SetGlobalBuffer((__gm__ float*)workspace, tilingData->workspaceSize / sizeof(float));

    int64_t typeSize = sizeof(D_T_X);
    int64_t alignedTileLen = (tileLength_ + 63) / 64 * 64;
    pipe.InitBuffer(dataBuf, alignedTileLen * typeSize);
    pipe.InitBuffer(workBuf, alignedTileLen * sizeof(float));
    pipe.InitBuffer(maskBuf, alignedTileLen);
    pipe.InitBuffer(zerosBuf, alignedTileLen * sizeof(float));
    pipe.InitBuffer(onesBuf, alignedTileLen * sizeof(float));
    pipe.InitBuffer(reduceBuf, 32);
    // scaleBuf: 每个 slice 一个 scale 值
    int64_t scaleBufSize = NsRenorm::AlignUpFp32(sliceCount_) * sizeof(float);
    if (scaleBufSize < 32) {
        scaleBufSize = 32;
    }
    pipe.InitBuffer(scaleBuf, scaleBufSize);
    pipe.InitBuffer(tmpBuf, 32);
    // partialBuf: 用于存储和聚合部分归约结果
    pipe.InitBuffer(partialBuf, NsRenorm::AlignUpFp32(sliceCount_) * sizeof(float));
}

template <typename D_T_X>
__aicore__ inline void RenormSmCr<D_T_X>::Process()
{
    if (totalElements_ == 0 || sliceCount_ == 0 || reduceSplitsPerCore_ == 0) {
        return;
    }

    int64_t blockIdx = GetBlockIdx();
    LocalTensor<float> workLocal = workBuf.Get<float>();
    LocalTensor<D_T_X> dataLocal = dataBuf.Get<D_T_X>();
    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<float> zerosLocal = zerosBuf.Get<float>();
    LocalTensor<float> onesLocal = onesBuf.Get<float>();
    LocalTensor<uint8_t> reduceLocal = reduceBuf.Get<uint8_t>();
    LocalTensor<float> tmpLocal = tmpBuf.Get<float>();
    LocalTensor<float> scaleLocal = scaleBuf.Get<float>();
    LocalTensor<float> partialLocal = partialBuf.Get<float>();

    if (normMode_ == NORM_MODE_MAXNORM_ZERO) {
        // maxNorm=0: 直接输出全零，不需要跨核归约
        for (int64_t sliceIdx = 0; sliceIdx < sliceCount_; ++sliceIdx) {
            NsRenorm::StoreZerosSlice<D_T_X>(dataLocal, outputGM, sliceIdx,
                blockSize_, numBlocks_, sliceCount_, tileLength_);
        }
        return;
    }

    // === Phase 1: 每个 core 计算自己负责的 block 范围的部分归约 ===
    int64_t blockStart = blockIdx * reduceSplitsPerCore_;
    int64_t blockEnd = blockStart + reduceSplitsPerCore_;
    if (blockEnd > numBlocks_) {
        blockEnd = numBlocks_;
    }

    // 初始化 partialLocal 为 0
    Duplicate(partialLocal, 0.0f, static_cast<int32_t>(NsRenorm::AlignUpFp32(sliceCount_)));
    PipeBarrier<PIPE_V>();

    // 累加每个 slice 的部分范数
    for (int64_t sliceIdx = 0; sliceIdx < sliceCount_; ++sliceIdx) {
        float partialNorm = 0.0f;

        for (int64_t b = blockStart; b < blockEnd; ++b) {
            int64_t remaining = blockSize_;
            int64_t chunkStart = 0;
            while (remaining > 0) {
                int64_t chunkLen = (remaining > tileLength_) ? tileLength_ : remaining;
                int64_t alignedLen = NsRenorm::LoadChunkAndCastToFP32(workLocal, dataLocal, inputGM,
                    b * sliceCount_ * blockSize_ + sliceIdx * blockSize_ + chunkStart, chunkLen);

                if (normMode_ == NORM_MODE_P_ZERO) {
                    // P_ZERO: 非零计数
                    Abs(workLocal, workLocal, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                    // Compare > 0 → mask → Select 1/0 → ReduceSum
                    // 简化: 直接用已有的 ComputeNormPZero 逻辑
                    partialNorm += NsRenorm::ComputeNormPZero<D_T_X>(workLocal, dataLocal, maskLocal,
                        zerosLocal, onesLocal, reduceLocal, inputGM, sliceIdx,
                        blockSize_, 1, sliceCount_, tileLength_);
                    break; // ComputeNormPZero 已处理整个 slice
                } else if (normMode_ == NORM_MODE_P_INF) {
                    // P_INF: 最大绝对值
                    Abs(workLocal, workLocal, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                    LocalTensor<float> reduceFloat = reduceLocal.ReinterpretCast<float>();
                    ReduceMax<float>(reduceFloat, workLocal, workLocal, static_cast<uint32_t>(alignedLen));
                    TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::V_S);
                    SetFlag<HardEvent::V_S>(eventID);
                    WaitFlag<HardEvent::V_S>(eventID);
                    float maxVal = reduceFloat.GetValue(0);
                    if (maxVal > partialNorm) {
                        partialNorm = maxVal;
                    }
                } else {
                    // P_POSITIVE
                    Abs(workLocal, workLocal, static_cast<int32_t>(alignedLen));
                    PipeBarrier<PIPE_V>();
                    if (p_ == 1.0f || p_ == 2.0f) {
                        if (p_ == 2.0f) {
                            Mul(workLocal, workLocal, workLocal, static_cast<int32_t>(alignedLen));
                            PipeBarrier<PIPE_V>();
                        }
                        LocalTensor<float> reduceFloat = reduceLocal.ReinterpretCast<float>();
                        ReduceSum<float>(reduceFloat, workLocal, workLocal, static_cast<uint32_t>(alignedLen));
                        TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::V_S);
                        SetFlag<HardEvent::V_S>(eventID);
                        WaitFlag<HardEvent::V_S>(eventID);
                        partialNorm += reduceFloat.GetValue(0);
                    } else {
                        // 通用 p: log-sum-exp
                        Maxs(workLocal, workLocal, eps_, static_cast<int32_t>(alignedLen));
                        PipeBarrier<PIPE_V>();
                        Log(workLocal, workLocal, static_cast<int32_t>(alignedLen));
                        PipeBarrier<PIPE_V>();
                        Muls(workLocal, workLocal, p_, static_cast<int32_t>(alignedLen));
                        PipeBarrier<PIPE_V>();
                        Exp(workLocal, workLocal, static_cast<int32_t>(alignedLen));
                        PipeBarrier<PIPE_V>();
                        LocalTensor<float> reduceFloat = reduceLocal.ReinterpretCast<float>();
                        ReduceSum<float>(reduceFloat, workLocal, workLocal, static_cast<uint32_t>(alignedLen));
                        TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::V_S);
                        SetFlag<HardEvent::V_S>(eventID);
                        WaitFlag<HardEvent::V_S>(eventID);
                        partialNorm += reduceFloat.GetValue(0);
                    }
                }
                remaining -= chunkLen;
                chunkStart += chunkLen;
            }
        }

        // 后处理 (Sqrt/Pow)
        if (normMode_ == NORM_MODE_P_POSITIVE) {
            if (p_ == 2.0f) {
                partialNorm = NsRenorm::ScalarSqrt(tmpLocal, partialNorm);
            } else if (p_ != 1.0f) {
                partialNorm = NsRenorm::ScalarPow(tmpLocal, partialNorm, 1.0f / p_, eps_);
            }
        }

        // 存入 partialLocal
        partialLocal.SetValue(sliceIdx, partialNorm);
    }

    // === Phase 2: 写入 workspace 并跨核同步 ===
    TEventID eventIDVS = GetTPipePtr()->FetchEventID(HardEvent::V_S);
    SetFlag<HardEvent::V_S>(eventIDVS);
    WaitFlag<HardEvent::V_S>(eventIDVS);

    // 将 partialLocal 写入 workspace[blockIdx]
    // V→MTE3 同步
    TEventID eventIDVMte3 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
    SetFlag<HardEvent::V_MTE3>(eventIDVMte3);
    WaitFlag<HardEvent::V_MTE3>(eventIDVMte3);

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(sliceCount_ * sizeof(float));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(workspaceGM[blockIdx * sliceCount_], partialLocal, copyParams);

    // MTE3→V 同步
    TEventID eventIDMte3V = GetTPipePtr()->FetchEventID(HardEvent::MTE3_V);
    SetFlag<HardEvent::MTE3_V>(eventIDMte3V);
    WaitFlag<HardEvent::MTE3_V>(eventIDMte3V);

    // 跨核屏障
    SyncAll();

    // === Phase 3: 所有核读取 workspace 聚合，计算 scale 并应用 ===
    // 每个核负责一部分 slice 的 scale 计算和应用
    int64_t coreNum = GetBlockNum();
    int64_t slicesPerCore = (sliceCount_ + coreNum - 1) / coreNum;
    int64_t startSlice = blockIdx * slicesPerCore;
    int64_t endSlice = startSlice + slicesPerCore;
    if (endSlice > sliceCount_) {
        endSlice = sliceCount_;
    }

    for (int64_t sliceIdx = startSlice; sliceIdx < endSlice; ++sliceIdx) {
        // 聚合所有核的部分范数
        float totalNorm = 0.0f;
        if (normMode_ == NORM_MODE_P_INF) {
            totalNorm = 0.0f; // 取 max
        }

        for (int64_t c = 0; c < coreNum; ++c) {
            // MTE2→V 同步
            TEventID eventIDMte2V = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
            SetFlag<HardEvent::MTE2_V>(eventIDMte2V);
            WaitFlag<HardEvent::MTE2_V>(eventIDMte2V);

            // 从 workspace 读取
            // 简化: 直接通过 GM 地址读取标量
            float partialVal = workspaceGM.GetValue(c * sliceCount_ + sliceIdx);

            TEventID eventIDGmV = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
            SetFlag<HardEvent::MTE2_V>(eventIDGmV);
            WaitFlag<HardEvent::MTE2_V>(eventIDGmV);

            if (normMode_ == NORM_MODE_P_INF) {
                if (partialVal > totalNorm) {
                    totalNorm = partialVal;
                }
            } else {
                totalNorm += partialVal;
            }
        }

        float scale = NsRenorm::ComputeScale(totalNorm, maxNorm_, eps_);

        // 应用 scale 到该 slice 的所有 block
        NsRenorm::ScaleAndStoreSlice<D_T_X>(workLocal, dataLocal, inputGM, outputGM, sliceIdx,
            blockSize_, numBlocks_, sliceCount_, tileLength_, scale);
    }
}

} // namespace NsRenormSmCr

#endif // _RENORM_SM_CR_H_
