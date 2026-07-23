// /**
//  * Copyright (c) 2026 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// #ifndef MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_
// #define MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_

// #include "max_pool3d_with_argmax_v2_base.h"
// #include "max_pool3d_with_argmax_v2_tiling_struct.h"

// namespace MaxPool3DWithArgmaxV2KsizeOneNameSpace {
// using namespace AscendC;

// constexpr uint32_t BUFFER_NUM = 2;

// template <typename T1, typename T2>
// class MaxPool3DWithArgmaxV2KsizeOneKernel {
// public:
//     __aicore__ inline MaxPool3DWithArgmaxV2KsizeOneKernel(
//         TPipe& pipeIn, const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2KsizeOneTilingData& tilingData)
//         : pipe_(pipeIn), tilingData_(tilingData){};
//     __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax);
//     __aicore__ inline void Process();

// private:
//     __aicore__ inline void ProcessTile(int64_t globalElemOffset, int64_t tileLen);
//     __aicore__ inline void DirectCopy(int64_t srcGmOffset, int64_t dstGmOffset, int64_t dataLen);
//     __aicore__ inline void BatchArgmax(int64_t dstGmOffset, int64_t dataLen, int64_t baseIdx);

//     TPipe& pipe_;
//     const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2KsizeOneTilingData& tilingData_;
//     TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM> dataQueue_;
//     TQue<QuePosition::VECOUT, BUFFER_NUM> argmaxQue_;

//     GlobalTensor<T1> xGm_;
//     GlobalTensor<T1> yGm_;
//     GlobalTensor<T2> argmaxGm_;

//     uint32_t blockIdx_ = 0;
// };

// template <typename T1, typename T2>
// __aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax)
// {
//     blockIdx_ = GetBlockIdx();
//     if (blockIdx_ >= tilingData_.usedCoreNum) {
//         return;
//     }
//     xGm_.SetGlobalBuffer((__gm__ T1*)x);
//     yGm_.SetGlobalBuffer((__gm__ T1*)y);
//     argmaxGm_.SetGlobalBuffer((__gm__ T2*)argmax);

//     pipe_.InitBuffer(dataQueue_, BUFFER_NUM, tilingData_.inputBufferSize);
//     pipe_.InitBuffer(argmaxQue_, BUFFER_NUM, tilingData_.argmaxBufferSize);
// }

// template <typename T1, typename T2>
// __aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::Process()
// {
//     if (blockIdx_ >= tilingData_.usedCoreNum) {
//         return;
//     }

//     bool isTailCore = (blockIdx_ == tilingData_.usedCoreNum - 1);
//     int64_t coreLoop = isTailCore ? tilingData_.tailCoreLoop : tilingData_.coreLoop;
//     int64_t tailTileSize = isTailCore ? tilingData_.tailCoreTailUbFactor : tilingData_.tailUbFactor;

//     int64_t globalOffset = blockIdx_ * tilingData_.blockFactor;

//     for (int64_t loop = 0; loop < coreLoop; loop++) {
//         int64_t tileLen = (loop < coreLoop - 1) ? tilingData_.ubFactor : tailTileSize;
//         if (tileLen <= 0) {
//             break;
//         }
//         int64_t globalElemOffset = globalOffset + loop * tilingData_.ubFactor;
//         ProcessTile(globalElemOffset, tileLen);
//     }
// }

// template <typename T1, typename T2>
// __aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::ProcessTile(int64_t globalElemOffset,
//                                                                                 int64_t tileLen)
// {
//     DirectCopy(globalElemOffset, globalElemOffset, tileLen);

//     int64_t outDHW = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput;
//     int64_t ncPlaneOffset = globalElemOffset - (globalElemOffset / outDHW) * outDHW;
//     int64_t dstOffset = globalElemOffset;
//     int64_t remaining = tileLen;

//     while (remaining > 0) {
//         int64_t elemsInThisNc = outDHW - ncPlaneOffset;
//         int64_t chunk = (remaining < elemsInThisNc) ? remaining : elemsInThisNc;
//         BatchArgmax(dstOffset, chunk, ncPlaneOffset);
//         dstOffset += chunk;
//         remaining -= chunk;
//         ncPlaneOffset = 0;
//     }
// }

// template <typename T1, typename T2>
// __aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::DirectCopy(int64_t srcGmOffset, int64_t dstGmOffset,
//                                                                                int64_t dataLen)
// {
//     LocalTensor<T1> dataLocal = dataQueue_.AllocTensor<T1>();
//     DataCopyExtParams extParams;
//     extParams.blockCount = 1;
//     extParams.blockLen = dataLen * sizeof(T1);
//     extParams.srcStride = 0;
//     extParams.dstStride = 0;
//     DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
//     DataCopyPad(dataLocal, xGm_[srcGmOffset], extParams, padExtParams);
//     dataQueue_.EnQue(dataLocal);

//     LocalTensor<T1> outLocal = dataQueue_.DeQue<T1>();
//     DataCopyExtParams outParams;
//     outParams.blockCount = 1;
//     outParams.blockLen = dataLen * sizeof(T1);
//     outParams.srcStride = 0;
//     outParams.dstStride = 0;
//     DataCopyPad(yGm_[dstGmOffset], outLocal, outParams);
//     dataQueue_.FreeTensor(outLocal);
// }

// template <typename T1, typename T2>
// __aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::BatchArgmax(int64_t dstGmOffset, int64_t dataLen,
//                                                                                 int64_t baseIdx)
// {
//     LocalTensor<T2> argmaxLocal = argmaxQue_.AllocTensor<T2>();

//     AscendC::Arange(argmaxLocal, static_cast<T2>(baseIdx), static_cast<T2>(1), static_cast<int32_t>(dataLen));

//     argmaxQue_.EnQue(argmaxLocal);
//     LocalTensor<T2> argmaxOut = argmaxQue_.DeQue<T2>();
//     DataCopyExtParams extParams;
//     extParams.blockCount = 1;
//     extParams.blockLen = dataLen * sizeof(T2);
//     extParams.srcStride = 0;
//     extParams.dstStride = 0;
//     DataCopyPad(argmaxGm_[dstGmOffset], argmaxOut, extParams);
//     argmaxQue_.FreeTensor(argmaxOut);
// }

// } // namespace MaxPool3DWithArgmaxV2KsizeOneNameSpace
// #endif // MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_

// optimV1
// /**
//  * Copyright (c) 2026 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// #ifndef MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_
// #define MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_

// #include "max_pool3d_with_argmax_v2_base.h"
// #include "max_pool3d_with_argmax_v2_tiling_struct.h"
// #include <type_traits>

// namespace MaxPool3DWithArgmaxV2KsizeOneNameSpace {
// using namespace AscendC;

// constexpr uint32_t BUFFER_NUM = 2;
// // float(fp32) 尾数 23 位，可精确表示的最大连续整数为 2^24。快路径整段索引值域须不超过此界，
// // 以保证 Cast float 做向下取整取模时无精度丢失。
// constexpr int64_t FLOAT_EXACT_INT_LIMIT = 16777216;

// template <typename T1, typename T2>
// class MaxPool3DWithArgmaxV2KsizeOneKernel {
// public:
//     __aicore__ inline MaxPool3DWithArgmaxV2KsizeOneKernel(
//         TPipe& pipeIn, const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2KsizeOneTilingData& tilingData)
//         : pipe_(pipeIn), tilingData_(tilingData){};
//     __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax);
//     __aicore__ inline void Process();

// private:
//     __aicore__ inline void ProcessTile(int64_t globalElemOffset, int64_t tileLen);
//     __aicore__ inline void DirectCopy(int64_t srcGmOffset, int64_t dstGmOffset, int64_t dataLen);
//     __aicore__ inline void BatchArgmax(int64_t dstGmOffset, int64_t dataLen, int64_t baseIdx, int64_t outDHW);

//     TPipe& pipe_;
//     const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2KsizeOneTilingData& tilingData_;
//     TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM> dataQueue_;
//     TQue<QuePosition::VECOUT, BUFFER_NUM> argmaxQue_;
//     TBuf<TPosition::VECCALC> calcBuf_;

//     GlobalTensor<T1> xGm_;
//     GlobalTensor<T1> yGm_;
//     GlobalTensor<T2> argmaxGm_;

//     uint32_t blockIdx_ = 0;
// };

// template <typename T1, typename T2>
// __aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax)
// {
//     blockIdx_ = GetBlockIdx();
//     if (blockIdx_ >= tilingData_.usedCoreNum) {
//         return;
//     }
//     xGm_.SetGlobalBuffer((__gm__ T1*)x);
//     yGm_.SetGlobalBuffer((__gm__ T1*)y);
//     argmaxGm_.SetGlobalBuffer((__gm__ T2*)argmax);

//     pipe_.InitBuffer(dataQueue_, BUFFER_NUM, tilingData_.inputBufferSize);
//     pipe_.InitBuffer(argmaxQue_, BUFFER_NUM, tilingData_.argmaxBufferSize);
//     pipe_.InitBuffer(calcBuf_, tilingData_.calcBufferSize);
// }

// template <typename T1, typename T2>
// __aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::Process()
// {
//     if (blockIdx_ >= tilingData_.usedCoreNum) {
//         return;
//     }

//     bool isTailCore = (blockIdx_ == tilingData_.usedCoreNum - 1);
//     int64_t coreLoop = isTailCore ? tilingData_.tailCoreLoop : tilingData_.coreLoop;
//     int64_t tailTileSize = isTailCore ? tilingData_.tailCoreTailUbFactor : tilingData_.tailUbFactor;

//     int64_t globalOffset = blockIdx_ * tilingData_.blockFactor;

//     for (int64_t loop = 0; loop < coreLoop; loop++) {
//         int64_t tileLen = (loop < coreLoop - 1) ? tilingData_.ubFactor : tailTileSize;
//         if (tileLen <= 0) {
//             break;
//         }
//         int64_t globalElemOffset = globalOffset + loop * tilingData_.ubFactor;
//         ProcessTile(globalElemOffset, tileLen);
//     }
// }

// template <typename T1, typename T2>
// __aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::ProcessTile(int64_t globalElemOffset,
//                                                                                 int64_t tileLen)
// {
//     DirectCopy(globalElemOffset, globalElemOffset, tileLen);

//     int64_t outDHW = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput;
//     int64_t ncPlaneOffset = globalElemOffset - (globalElemOffset / outDHW) * outDHW;

//     // 快路径：tile 起点对齐 NC 平面边界(ncPlaneOffset==0)且整段元素值域不超过 float 可精确表示的范围
//     // (2^24)。此时可整段构造锯齿索引 + 单次搬出，消除按平面碎搬。tiling 已尽量对齐 outDHW 命中此路径。
//     if (ncPlaneOffset == 0 && tileLen <= FLOAT_EXACT_INT_LIMIT) {
//         BatchArgmax(globalElemOffset, tileLen, 0, outDHW);
//         return;
//     }

//     // 慢路径(回退)：单平面(outDHW)大于一个 tile 或起点未对齐时，按平面边界分段生成，保证正确性。
//     int64_t dstOffset = globalElemOffset;
//     int64_t remaining = tileLen;
//     while (remaining > 0) {
//         int64_t elemsInThisNc = outDHW - ncPlaneOffset;
//         int64_t chunk = (remaining < elemsInThisNc) ? remaining : elemsInThisNc;
//         BatchArgmax(dstOffset, chunk, ncPlaneOffset, outDHW);
//         dstOffset += chunk;
//         remaining -= chunk;
//         ncPlaneOffset = 0;
//     }
// }

// template <typename T1, typename T2>
// __aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::DirectCopy(int64_t srcGmOffset, int64_t dstGmOffset,
//                                                                                int64_t dataLen)
// {
//     LocalTensor<T1> dataLocal = dataQueue_.AllocTensor<T1>();
//     DataCopyExtParams extParams;
//     extParams.blockCount = 1;
//     extParams.blockLen = dataLen * sizeof(T1);
//     extParams.srcStride = 0;
//     extParams.dstStride = 0;
//     DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
//     DataCopyPad(dataLocal, xGm_[srcGmOffset], extParams, padExtParams);
//     dataQueue_.EnQue(dataLocal);

//     LocalTensor<T1> outLocal = dataQueue_.DeQue<T1>();
//     DataCopyExtParams outParams;
//     outParams.blockCount = 1;
//     outParams.blockLen = dataLen * sizeof(T1);
//     outParams.srcStride = 0;
//     outParams.dstStride = 0;
//     DataCopyPad(yGm_[dstGmOffset], outLocal, outParams);
//     dataQueue_.FreeTensor(outLocal);
// }

// template <typename T1, typename T2>
// __aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::BatchArgmax(int64_t dstGmOffset, int64_t dataLen,
//                                                                                 int64_t baseIdx, int64_t outDHW)
// {
//     LocalTensor<T2> argmaxLocal = argmaxQue_.AllocTensor<T2>();

//     // 索引计算统一在 int32/float 域进行（对齐 nc_transpose 的做法：arch35 不直接对 int64 做 Arange/向量运算），
//     // 仅在 int64 输出场景于最后一步 int32->int64 Cast。calcBuf_ 按 3*ubFactor 分配，切成三段独立缓冲：
//     // seqI(int32) 原始序列/最终 int32 结果，seqF(float) 原始 seq，qF(float) 商与 q*outDHW。三段互不重叠，避免原地混叠。
//     LocalTensor<int32_t> seqI = calcBuf_.Get<int32_t>();
//     LocalTensor<float> seqF = calcBuf_.Get<float>()[tilingData_.ubFactor];
//     LocalTensor<float> qF = calcBuf_.Get<float>()[tilingData_.ubFactor * 2];

//     // 整段生成连续序列 [baseIdx, baseIdx+1, ..., baseIdx+dataLen-1]
//     AscendC::Arange(seqI, static_cast<int32_t>(baseIdx), static_cast<int32_t>(1), static_cast<int32_t>(dataLen));

//     // 若整段跨 NC 平面边界，则整段按 outDHW 取模：idx = seq - floor(seq / outDHW) * outDHW。
//     // 进入此分支时 baseIdx 恒为 0（仅快路径命中），seq 值域 [0, dataLen) 远小于 int32/2^24，float 运算无精度丢失。
//     // 不跨边界时（慢路径每段、dataLen<=outDHW）序列本身即为平面内索引，无需取模。
//     if (baseIdx + dataLen > outDHW) {
//         Cast(seqF, seqI, RoundMode::CAST_NONE, static_cast<int32_t>(dataLen)); // seqF = seq
//         Muls(qF, seqF, static_cast<float>(1.0f / static_cast<float>(outDHW)), static_cast<int32_t>(dataLen));
//         Cast(seqI, qF, RoundMode::CAST_FLOOR, static_cast<int32_t>(dataLen)); // q = floor(seq / outDHW)
//         Cast(qF, seqI, RoundMode::CAST_NONE, static_cast<int32_t>(dataLen));
//         Muls(qF, qF, static_cast<float>(outDHW), static_cast<int32_t>(dataLen)); // q * outDHW
//         Sub(seqF, seqF, qF, static_cast<int32_t>(dataLen));                      // idx = seq - q*outDHW
//         Cast(seqI, seqF, RoundMode::CAST_ROUND, static_cast<int32_t>(dataLen));
//     }

//     if constexpr (std::is_same_v<T2, int32_t>) {
//         Adds(argmaxLocal, seqI, static_cast<int32_t>(0), static_cast<int32_t>(dataLen)); // 拷贝到搬出队列
//     } else {
//         Cast(argmaxLocal, seqI, RoundMode::CAST_NONE, static_cast<int32_t>(dataLen)); // int32 -> int64
//     }

//     argmaxQue_.EnQue(argmaxLocal);
//     LocalTensor<T2> argmaxOut = argmaxQue_.DeQue<T2>();
//     DataCopyExtParams extParams;
//     extParams.blockCount = 1;
//     extParams.blockLen = dataLen * sizeof(T2);
//     extParams.srcStride = 0;
//     extParams.dstStride = 0;
//     DataCopyPad(argmaxGm_[dstGmOffset], argmaxOut, extParams);
//     argmaxQue_.FreeTensor(argmaxOut);
// }

// } // namespace MaxPool3DWithArgmaxV2KsizeOneNameSpace
// #endif // MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_

// wsunmoon optimV2
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_
#define MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_

#include "max_pool3d_with_argmax_v2_base.h"
#include "max_pool3d_with_argmax_v2_tiling_struct.h"
#include <type_traits>

namespace MaxPool3DWithArgmaxV2KsizeOneNameSpace {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;
// float(fp32) 尾数 23 位，可精确表示的最大连续整数为 2^24。快路径整段索引值域须不超过此界，
// 以保证 Cast float 做向下取整取模时无精度丢失。
constexpr int64_t FLOAT_EXACT_INT_LIMIT = 16777216;

template <typename T1, typename T2>
class MaxPool3DWithArgmaxV2KsizeOneKernel {
public:
    __aicore__ inline MaxPool3DWithArgmaxV2KsizeOneKernel(
        TPipe& pipeIn, const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2KsizeOneTilingData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessTile(int64_t globalElemOffset, int64_t tileLen);
    __aicore__ inline void DirectCopy(int64_t srcGmOffset, int64_t dstGmOffset, int64_t dataLen);
    __aicore__ inline void BatchArgmax(int64_t dstGmOffset, int64_t dataLen, int64_t baseIdx, int64_t outDHW);

    TPipe& pipe_;
    const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2KsizeOneTilingData& tilingData_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM> dataQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> argmaxQue_;
    TBuf<TPosition::VECCALC> calcBuf_;

    GlobalTensor<T1> xGm_;
    GlobalTensor<T1> yGm_;
    GlobalTensor<T2> argmaxGm_;

    uint32_t blockIdx_ = 0;
};

template <typename T1, typename T2>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax)
{
    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= tilingData_.usedCoreNum) {
        return;
    }
    xGm_.SetGlobalBuffer((__gm__ T1*)x);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);
    argmaxGm_.SetGlobalBuffer((__gm__ T2*)argmax);

    pipe_.InitBuffer(dataQueue_, BUFFER_NUM, tilingData_.inputBufferSize);
    pipe_.InitBuffer(argmaxQue_, BUFFER_NUM, tilingData_.argmaxBufferSize);
    pipe_.InitBuffer(calcBuf_, tilingData_.calcBufferSize);
}

template <typename T1, typename T2>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::Process()
{
    if (blockIdx_ >= tilingData_.usedCoreNum) {
        return;
    }

    bool isTailCore = (blockIdx_ == tilingData_.usedCoreNum - 1);
    int64_t coreLoop = isTailCore ? tilingData_.tailCoreLoop : tilingData_.coreLoop;
    int64_t tailTileSize = isTailCore ? tilingData_.tailCoreTailUbFactor : tilingData_.tailUbFactor;

    int64_t globalOffset = blockIdx_ * tilingData_.blockFactor;

    for (int64_t loop = 0; loop < coreLoop; loop++) {
        int64_t tileLen = (loop < coreLoop - 1) ? tilingData_.ubFactor : tailTileSize;
        if (tileLen <= 0) {
            break;
        }
        int64_t globalElemOffset = globalOffset + loop * tilingData_.ubFactor;
        ProcessTile(globalElemOffset, tileLen);
    }
}

template <typename T1, typename T2>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::ProcessTile(int64_t globalElemOffset,
                                                                                int64_t tileLen)
{
    DirectCopy(globalElemOffset, globalElemOffset, tileLen);

    int64_t outDHW = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput;
    int64_t ncPlaneOffset = globalElemOffset - (globalElemOffset / outDHW) * outDHW;

    // 快路径：tile 起点对齐 NC 平面边界(ncPlaneOffset==0)且整段元素值域不超过 float 可精确表示的范围
    // (2^24)。此时可整段构造锯齿索引 + 单次搬出，消除按平面碎搬。tiling 已尽量对齐 outDHW 命中此路径。
    if (ncPlaneOffset == 0 && tileLen <= FLOAT_EXACT_INT_LIMIT) {
        BatchArgmax(globalElemOffset, tileLen, 0, outDHW);
        return;
    }

    // 慢路径(回退)：单平面(outDHW)大于一个 tile 或起点未对齐时，按平面边界分段生成，保证正确性。
    int64_t dstOffset = globalElemOffset;
    int64_t remaining = tileLen;
    while (remaining > 0) {
        int64_t elemsInThisNc = outDHW - ncPlaneOffset;
        int64_t chunk = (remaining < elemsInThisNc) ? remaining : elemsInThisNc;
        BatchArgmax(dstOffset, chunk, ncPlaneOffset, outDHW);
        dstOffset += chunk;
        remaining -= chunk;
        ncPlaneOffset = 0;
    }
}

template <typename T1, typename T2>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::DirectCopy(int64_t srcGmOffset, int64_t dstGmOffset,
                                                                               int64_t dataLen)
{
    LocalTensor<T1> dataLocal = dataQueue_.AllocTensor<T1>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = dataLen * sizeof(T1);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
    DataCopyPad(dataLocal, xGm_[srcGmOffset], extParams, padExtParams);
    dataQueue_.EnQue(dataLocal);

    LocalTensor<T1> outLocal = dataQueue_.DeQue<T1>();
    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen = dataLen * sizeof(T1);
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    DataCopyPad(yGm_[dstGmOffset], outLocal, outParams);
    dataQueue_.FreeTensor(outLocal);
}

template <typename T1, typename T2>
__aicore__ inline void MaxPool3DWithArgmaxV2KsizeOneKernel<T1, T2>::BatchArgmax(int64_t dstGmOffset, int64_t dataLen,
                                                                                int64_t baseIdx, int64_t outDHW)
{
    LocalTensor<T2> argmaxLocal = argmaxQue_.AllocTensor<T2>();

    // 索引计算统一在 int32/float 域进行（对齐 nc_transpose 的做法：arch35 不直接对 int64 做 Arange/向量运算），
    // 仅在 int64 输出场景于最后一步 int32->int64 Cast。calcBuf_ 按 3*ubFactor 分配，切成三段独立缓冲：
    // seqI(int32) 原始序列/最终 int32 结果，seqF(float) 原始 seq，qF(float) 商与 q*outDHW。
    // 三段互不重叠，避免原地混叠。段间步长按 32 字节(8 float)对齐，防止 VEC_ERROR(errcode 340)。
    constexpr int64_t CALC_ALIGN = 8; // 32 bytes / sizeof(float)
    int64_t calcStride = (tilingData_.ubFactor + CALC_ALIGN - 1) / CALC_ALIGN * CALC_ALIGN;
    LocalTensor<int32_t> seqI = calcBuf_.Get<int32_t>();
    LocalTensor<float> seqF = calcBuf_.Get<float>()[calcStride];
    LocalTensor<float> qF = calcBuf_.Get<float>()[calcStride * 2];

    // 整段生成连续序列 [baseIdx, baseIdx+1, ..., baseIdx+dataLen-1]
    AscendC::Arange(seqI, static_cast<int32_t>(baseIdx), static_cast<int32_t>(1), static_cast<int32_t>(dataLen));

    // 若整段跨 NC 平面边界，则整段按 outDHW 取模：idx = seq - floor(seq / outDHW) * outDHW。
    // 进入此分支时 baseIdx 恒为 0（仅快路径命中），seq 值域 [0, dataLen) 远小于 int32/2^24，float 运算无精度丢失。
    // 不跨边界时（慢路径每段、dataLen<=outDHW）序列本身即为平面内索引，无需取模。
    if (baseIdx + dataLen > outDHW) {
        Cast(seqF, seqI, RoundMode::CAST_NONE, static_cast<int32_t>(dataLen)); // seqF = seq
        Muls(qF, seqF, static_cast<float>(1.0f / static_cast<float>(outDHW)), static_cast<int32_t>(dataLen));
        Cast(seqI, qF, RoundMode::CAST_FLOOR, static_cast<int32_t>(dataLen)); // q = floor(seq / outDHW)
        Cast(qF, seqI, RoundMode::CAST_NONE, static_cast<int32_t>(dataLen));
        Muls(qF, qF, static_cast<float>(outDHW), static_cast<int32_t>(dataLen)); // q * outDHW
        Sub(seqF, seqF, qF, static_cast<int32_t>(dataLen));                      // idx = seq - q*outDHW
        Cast(seqI, seqF, RoundMode::CAST_ROUND, static_cast<int32_t>(dataLen));
    }

    if constexpr (std::is_same_v<T2, int32_t>) {
        Adds(argmaxLocal, seqI, static_cast<int32_t>(0), static_cast<int32_t>(dataLen)); // 拷贝到搬出队列
    } else {
        Cast(argmaxLocal, seqI, RoundMode::CAST_NONE, static_cast<int32_t>(dataLen)); // int32 -> int64
    }

    argmaxQue_.EnQue(argmaxLocal);
    LocalTensor<T2> argmaxOut = argmaxQue_.DeQue<T2>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = dataLen * sizeof(T2);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad(argmaxGm_[dstGmOffset], argmaxOut, extParams);
    argmaxQue_.FreeTensor(argmaxOut);
}

} // namespace MaxPool3DWithArgmaxV2KsizeOneNameSpace
#endif // MAX_POOL3D_WITH_ARGMAX_V2_KSIZE_ONE_H_