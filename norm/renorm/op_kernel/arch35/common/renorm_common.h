/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _RENORM_COMMON_H_
#define _RENORM_COMMON_H_

#include "kernel_operator.h"

namespace NsRenorm {

using namespace AscendC;

// FP32 对齐元素数（32 字节 / 4 字节 = 8）
constexpr int64_t FP32_ALIGN = 8;

// 将 chunkLen 向上对齐到 FP32_ALIGN
__aicore__ inline int64_t AlignUpFp32(int64_t count)
{
    return (count + FP32_ALIGN - 1) / FP32_ALIGN * FP32_ALIGN;
}

// 从 GM 加载 chunk 到 dataBuf，并 Cast 到 FP32 workBuf
// dataBuf: 输入 dtype 的 LocalTensor
// workBuf: FP32 的 LocalTensor
// 返回对齐后的元素数（用于后续 Vector API 调用）
template <typename D_T_X>
__aicore__ inline int64_t LoadChunkAndCastToFP32(
    LocalTensor<float>& workBuf,
    LocalTensor<D_T_X>& dataBuf,
    GlobalTensor<D_T_X>& inputGM,
    int64_t gmOffset,
    int64_t chunkLen)
{
    // V→MTE2 同步（确保上一次 V 读 dataBuf 完成，防止循环间数据覆盖）
    TEventID eventIDV = GetTPipePtr()->FetchEventID(HardEvent::V_MTE2);
    SetFlag<HardEvent::V_MTE2>(eventIDV);
    WaitFlag<HardEvent::V_MTE2>(eventIDV);

    // DataCopyPad 从 GM 加载到 dataBuf，同时 padding 到 32 字节对齐
    int64_t alignedLen = AlignUpFp32(chunkLen);
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(chunkLen * sizeof(D_T_X));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    uint8_t rightPad = static_cast<uint8_t>(alignedLen - chunkLen);
    DataCopyPadExtParams<D_T_X> padParams = {true, 0, rightPad, 0};
    DataCopyPad(dataBuf, inputGM[gmOffset], copyParams, padParams);

    // MTE2 → Vector 同步
    TEventID eventID0 = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
    SetFlag<HardEvent::MTE2_V>(eventID0);
    WaitFlag<HardEvent::MTE2_V>(eventID0);

    // Cast 到 FP32（FP32→FP32 时 Cast 会被编译器优化掉，需用 DataCopy）
    if constexpr (sizeof(D_T_X) == sizeof(float)) {
        DataCopy(workBuf, dataBuf, static_cast<int32_t>(alignedLen));
    } else {
        Cast(workBuf, dataBuf, RoundMode::CAST_NONE, static_cast<int32_t>(alignedLen));
    }
    PipeBarrier<PIPE_V>();

    return alignedLen;
}

// 计算缩放因子
// scale = maxNorm / max(norm, eps) if norm > maxNorm else 1.0
__aicore__ inline float ComputeScale(float norm, float maxNorm, float eps)
{
    if (norm > maxNorm) {
        float denom = (norm > eps) ? norm : eps;
        return maxNorm / denom;
    }
    return 1.0f;
}

// 将 FP32 workBuf 转换回 D_T_X dtype 的 dataBuf
template <typename D_T_X>
__aicore__ inline void CastBackToDtype(
    LocalTensor<D_T_X>& dataBuf,
    LocalTensor<float>& workBuf,
    int64_t alignedLen)
{
    // FP32→FP32 时 Cast 会被编译器优化掉，需用 DataCopy
    if constexpr (sizeof(D_T_X) == sizeof(float)) {
        DataCopy(dataBuf, workBuf, static_cast<int32_t>(alignedLen));
    } else {
        Cast(dataBuf, workBuf, RoundMode::CAST_RINT, static_cast<int32_t>(alignedLen));
    }
}

// 对一个子张量的所有元素乘以 scale 后写入 outputGM
template <typename D_T_X>
__aicore__ inline void ScaleAndStoreSlice(
    LocalTensor<float>& workBuf,
    LocalTensor<D_T_X>& dataBuf,
    GlobalTensor<D_T_X>& inputGM,
    GlobalTensor<D_T_X>& outputGM,
    int64_t sliceIdx,
    int64_t blockSize, int64_t numBlocks, int64_t sliceCount,
    int64_t tileLength,
    float scale)
{
    for (int64_t b = 0; b < numBlocks; ++b) {
        int64_t gmOffset = b * sliceCount * blockSize + sliceIdx * blockSize;
        int64_t remaining = blockSize;
        int64_t chunkStart = 0;
        while (remaining > 0) {
            int64_t chunkLen = (remaining > tileLength) ? tileLength : remaining;

            // 加载输入并 Cast 到 FP32
            int64_t alignedLen = LoadChunkAndCastToFP32(workBuf, dataBuf, inputGM,
                gmOffset + chunkStart, chunkLen);

            // 乘以 scale
            Muls(workBuf, workBuf, scale, static_cast<int32_t>(alignedLen));
            PipeBarrier<PIPE_V>();

            // Cast 回原 dtype
            CastBackToDtype<D_T_X>(dataBuf, workBuf, alignedLen);

            // V→MTE3 同步
            TEventID eventID1 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
            SetFlag<HardEvent::V_MTE3>(eventID1);
            WaitFlag<HardEvent::V_MTE3>(eventID1);

            // 写入 outputGM
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(chunkLen * sizeof(D_T_X));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(outputGM[gmOffset + chunkStart], dataBuf, copyParams);

            // MTE3→MTE2 同步
            TEventID eventID2 = GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2);
            SetFlag<HardEvent::MTE3_MTE2>(eventID2);
            WaitFlag<HardEvent::MTE3_MTE2>(eventID2);

            remaining -= chunkLen;
            chunkStart += chunkLen;
        }
    }
}

// 对一个子张量的所有位置写入零到 outputGM（maxNorm=0 场景）
template <typename D_T_X>
__aicore__ inline void StoreZerosSlice(
    LocalTensor<D_T_X>& dataBuf,
    GlobalTensor<D_T_X>& outputGM,
    int64_t sliceIdx,
    int64_t blockSize, int64_t numBlocks, int64_t sliceCount,
    int64_t tileLength)
{
    for (int64_t b = 0; b < numBlocks; ++b) {
        int64_t gmOffset = b * sliceCount * blockSize + sliceIdx * blockSize;
        int64_t remaining = blockSize;
        int64_t chunkStart = 0;
        while (remaining > 0) {
            int64_t chunkLen = (remaining > tileLength) ? tileLength : remaining;
            int64_t alignedLen = AlignUpFp32(chunkLen);

            Duplicate(dataBuf, static_cast<D_T_X>(0), static_cast<int32_t>(alignedLen));

            TEventID eventID1 = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
            SetFlag<HardEvent::V_MTE3>(eventID1);
            WaitFlag<HardEvent::V_MTE3>(eventID1);

            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(chunkLen * sizeof(D_T_X));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(outputGM[gmOffset + chunkStart], dataBuf, copyParams);

            TEventID eventID2 = GetTPipePtr()->FetchEventID(HardEvent::MTE3_V);
            SetFlag<HardEvent::MTE3_V>(eventID2);
            WaitFlag<HardEvent::MTE3_V>(eventID2);

            remaining -= chunkLen;
            chunkStart += chunkLen;
        }
    }
}

// 标量 Sqrt
__aicore__ inline float ScalarSqrt(LocalTensor<float>& tmpBuf, float val)
{
    Duplicate(tmpBuf, 0.0f, static_cast<int32_t>(FP32_ALIGN));
    {
        TEventID eventID0 = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(eventID0);
        WaitFlag<HardEvent::V_S>(eventID0);
    }
    tmpBuf.SetValue(0, val);
    {
        TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(eventID);
        WaitFlag<HardEvent::S_V>(eventID);
    }
    Sqrt(tmpBuf, tmpBuf, static_cast<int32_t>(FP32_ALIGN));
    {
        TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(eventID);
        WaitFlag<HardEvent::V_S>(eventID);
    }
    return tmpBuf.GetValue(0);
}

// 标量 Pow(val, exponent) = exp(exponent * log(val))
__aicore__ inline float ScalarPow(LocalTensor<float>& tmpBuf, float val, float exponent, float eps)
{
    Duplicate(tmpBuf, 0.0f, static_cast<int32_t>(FP32_ALIGN));
    {
        TEventID eventID0 = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(eventID0);
        WaitFlag<HardEvent::V_S>(eventID0);
    }
    tmpBuf.SetValue(0, val);
    {
        TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(eventID);
        WaitFlag<HardEvent::S_V>(eventID);
    }
    Maxs(tmpBuf, tmpBuf, eps, static_cast<int32_t>(FP32_ALIGN));
    PipeBarrier<PIPE_V>();
    Log(tmpBuf, tmpBuf, static_cast<int32_t>(FP32_ALIGN));
    PipeBarrier<PIPE_V>();
    Muls(tmpBuf, tmpBuf, exponent, static_cast<int32_t>(FP32_ALIGN));
    PipeBarrier<PIPE_V>();
    Exp(tmpBuf, tmpBuf, static_cast<int32_t>(FP32_ALIGN));
    {
        TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(eventID);
        WaitFlag<HardEvent::V_S>(eventID);
    }
    return tmpBuf.GetValue(0);
}

// 标量 Log
__aicore__ inline float ScalarLog(LocalTensor<float>& tmpBuf, float val)
{
    Duplicate(tmpBuf, 0.0f, static_cast<int32_t>(FP32_ALIGN));
    {
        TEventID eventID0 = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(eventID0);
        WaitFlag<HardEvent::V_S>(eventID0);
    }
    tmpBuf.SetValue(0, val);
    {
        TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(eventID);
        WaitFlag<HardEvent::S_V>(eventID);
    }
    Log(tmpBuf, tmpBuf, static_cast<int32_t>(FP32_ALIGN));
    {
        TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(eventID);
        WaitFlag<HardEvent::V_S>(eventID);
    }
    return tmpBuf.GetValue(0);
}

// 标量 Exp
__aicore__ inline float ScalarExp(LocalTensor<float>& tmpBuf, float val)
{
    Duplicate(tmpBuf, 0.0f, static_cast<int32_t>(FP32_ALIGN));
    {
        TEventID eventID0 = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(eventID0);
        WaitFlag<HardEvent::V_S>(eventID0);
    }
    tmpBuf.SetValue(0, val);
    {
        TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(eventID);
        WaitFlag<HardEvent::S_V>(eventID);
    }
    Exp(tmpBuf, tmpBuf, static_cast<int32_t>(FP32_ALIGN));
    {
        TEventID eventID = GetTPipePtr()->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(eventID);
        WaitFlag<HardEvent::V_S>(eventID);
    }
    return tmpBuf.GetValue(0);
}

} // namespace NsRenorm

#endif // _RENORM_COMMON_H_
