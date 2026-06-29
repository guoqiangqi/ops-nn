/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _RENORM_H_
#define _RENORM_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "renorm_tiling_data.h"
#include "renorm_tiling_key.h"
#include "common/renorm_common.h"
#include "renorm_p_positive.h"
#include "renorm_p_zero.h"
#include "renorm_p_inf.h"
#include "renorm_maxnorm_zero.h"

namespace NsRenorm {

using namespace AscendC;

// normMode 常量（与 tiling 中保持一致）
constexpr int32_t NORM_MODE_P_POSITIVE = 0;
constexpr int32_t NORM_MODE_P_ZERO = 1;
constexpr int32_t NORM_MODE_P_INF = 2;
constexpr int32_t NORM_MODE_MAXNORM_ZERO = 3;

template <typename D_T_X>
class Renorm {
public:
    __aicore__ inline Renorm() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const RenormTilingData* tilingData);
    __aicore__ inline void Process();

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> dataBuf;    // 输入数据加载 buffer
    TBuf<QuePosition::VECCALC> workBuf;    // FP32 工作空间
    TBuf<QuePosition::VECCALC> maskBuf;    // Compare mask（p_zero 场景）
    TBuf<QuePosition::VECCALC> zerosBuf;   // zeros buffer（p_zero 场景）
    TBuf<QuePosition::VECCALC> onesBuf;    // ones buffer（p_zero 场景 Select 用）
    TBuf<QuePosition::VECCALC> reduceBuf;  // ReduceSum/ReduceMax 输出
    TBuf<QuePosition::VECCALC> scaleBuf;   // 缩放因子输出
    TBuf<QuePosition::VECCALC> tmpBuf;     // 标量计算临时 buffer

    GlobalTensor<D_T_X> inputGM;
    GlobalTensor<D_T_X> outputGM;

    // Tiling 参数
    int64_t totalElements_ = 0;
    int64_t dim_ = 0;
    int64_t sliceCount_ = 0;
    int64_t blockSize_ = 0;
    int64_t numBlocks_ = 0;
    int64_t tileLength_ = 0;
    int64_t slicesPerCore_ = 0;
    int64_t startSlice_ = 0;
    int64_t endSlice_ = 0;
    int64_t slicesThisCore_ = 0;
    float p_ = 0.0f;
    float maxNorm_ = 0.0f;
    float eps_ = 0.0f;
    int32_t normMode_ = 0;
};

template <typename D_T_X>
__aicore__ inline void Renorm<D_T_X>::Init(GM_ADDR x, GM_ADDR y, const RenormTilingData* tilingData)
{
    // 读取 tiling 参数
    totalElements_ = tilingData->totalElements;
    dim_ = tilingData->dim;
    sliceCount_ = tilingData->sliceCount;
    blockSize_ = tilingData->blockSize;
    numBlocks_ = tilingData->numBlocks;
    tileLength_ = tilingData->tileLength;
    slicesPerCore_ = tilingData->slicesPerCore;
    p_ = tilingData->p;
    maxNorm_ = tilingData->maxNorm;
    eps_ = tilingData->eps;
    normMode_ = tilingData->normMode;

    // 空张量处理
    if (totalElements_ == 0 || sliceCount_ == 0 || slicesPerCore_ == 0) {
        return;
    }

    // 计算每核处理的子张量范围
    int64_t blockIdx = GetBlockIdx();
    startSlice_ = blockIdx * slicesPerCore_;
    endSlice_ = startSlice_ + slicesPerCore_;
    if (endSlice_ > sliceCount_) {
        endSlice_ = sliceCount_;
    }
    slicesThisCore_ = endSlice_ - startSlice_;

    if (slicesThisCore_ <= 0) {
        return;
    }

    // 设置 GM buffer
    inputGM.SetGlobalBuffer((__gm__ D_T_X*)x, totalElements_);
    // 输出是 input * scale，shape 与 input 相同
    outputGM.SetGlobalBuffer((__gm__ D_T_X*)y, totalElements_);

    // 初始化 UB buffer
    int64_t typeSize = sizeof(D_T_X);
    // 确保 tileLength 至少 64（Compare API 要求 256 字节对齐 = 64 个 FP32）
    int64_t alignedTileLen = (tileLength_ > 64) ? tileLength_ : 64;
    pipe.InitBuffer(dataBuf, alignedTileLen * typeSize);
    pipe.InitBuffer(workBuf, alignedTileLen * sizeof(float));
    pipe.InitBuffer(maskBuf, alignedTileLen);  // uint8_t, 1 byte per element
    pipe.InitBuffer(zerosBuf, alignedTileLen * sizeof(float));
    pipe.InitBuffer(onesBuf, alignedTileLen * sizeof(float));
    pipe.InitBuffer(reduceBuf, 32);  // 最小 32 字节，用于 ReduceSum/ReduceMax 输出
    int64_t scaleBufSize = AlignUpFp32(slicesThisCore_) * sizeof(float);
    if (scaleBufSize < 32) {
        scaleBufSize = 32;
    }
    pipe.InitBuffer(scaleBuf, scaleBufSize);
    pipe.InitBuffer(tmpBuf, 32);  // 标量计算临时 buffer
}

template <typename D_T_X>
__aicore__ inline void Renorm<D_T_X>::Process()
{
    if (slicesThisCore_ <= 0) {
        return;
    }

    // 获取各 buffer 的 LocalTensor
    LocalTensor<float> workLocal = workBuf.Get<float>();
    LocalTensor<D_T_X> dataLocal = dataBuf.Get<D_T_X>();
    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<float> zerosLocal = zerosBuf.Get<float>();
    LocalTensor<float> onesLocal = onesBuf.Get<float>();
    LocalTensor<uint8_t> reduceLocal = reduceBuf.Get<uint8_t>();
    LocalTensor<float> tmpLocal = tmpBuf.Get<float>();
    LocalTensor<float> scaleLocal = scaleBuf.Get<float>();

    if (normMode_ == NORM_MODE_MAXNORM_ZERO) {
        // maxNorm=0: 输出全零（直接写入 outputGM，无需计算范数）
        for (int64_t i = 0; i < slicesThisCore_; ++i) {
            int64_t sliceIdx = startSlice_ + i;
            StoreZerosSlice<D_T_X>(dataLocal, outputGM, sliceIdx,
                blockSize_, numBlocks_, sliceCount_, tileLength_);
        }
        return;
    }

    // 其他场景：计算范数 → 缩放因子 → 乘以输入 → 写入 outputGM
    for (int64_t i = 0; i < slicesThisCore_; ++i) {
        int64_t sliceIdx = startSlice_ + i;
        float norm = 0.0f;

        if (normMode_ == NORM_MODE_P_ZERO) {
            norm = ComputeNormPZero<D_T_X>(workLocal, dataLocal, maskLocal,
                zerosLocal, onesLocal, reduceLocal, inputGM, sliceIdx,
                blockSize_, numBlocks_, sliceCount_, tileLength_);
        } else if (normMode_ == NORM_MODE_P_INF) {
            norm = ComputeNormPInf<D_T_X>(workLocal, dataLocal, reduceLocal,
                inputGM, sliceIdx,
                blockSize_, numBlocks_, sliceCount_, tileLength_);
        } else {
            // NORM_MODE_P_POSITIVE
            norm = ComputeNormPPositive<D_T_X>(workLocal, dataLocal, reduceLocal,
                tmpLocal, inputGM, sliceIdx,
                blockSize_, numBlocks_, sliceCount_, tileLength_, p_, eps_);
        }

        // 计算缩放因子
        float scale = ComputeScale(norm, maxNorm_, eps_);

        // V→MTE2 同步（确保范数计算的 V 操作完成后再开始 ScaleAndStoreSlice 的 MTE2 加载）
        TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::V_MTE2);
        SetFlag<HardEvent::V_MTE2>(eventID);
        WaitFlag<HardEvent::V_MTE2>(eventID);

        // 对该子张量所有元素乘以 scale 并写入 outputGM
        ScaleAndStoreSlice<D_T_X>(workLocal, dataLocal, inputGM, outputGM, sliceIdx,
            blockSize_, numBlocks_, sliceCount_, tileLength_, scale);
    }
}

} // namespace NsRenorm

#endif // _RENORM_H_
