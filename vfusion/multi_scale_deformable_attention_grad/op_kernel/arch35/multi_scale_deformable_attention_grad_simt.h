/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file multi_scale_deformable_attention_grad_simt.h
 * \brief SIMT (non-deterministic) kernel for MultiScaleDeformableAttentionGrad on 950
 */
#ifndef MULTI_SCALE_DEFORMABLE_ATTENTION_GRAD_SIMT_H_
#define MULTI_SCALE_DEFORMABLE_ATTENTION_GRAD_SIMT_H_

#include "simt_api/asc_simt.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "simt_api/device_atomic_functions.h"
#include "kernel_operator.h"

using namespace AscendC;

namespace MultiScaleDeformableAttentionGradSimt {

constexpr uint32_t VF_MAX_THREAD_NUM = 1024;
constexpr int32_t TWO = 2;
constexpr int32_t FOUR = 4;
constexpr int32_t WORKSPACE_INDEX = 9;
constexpr int32_t GM_PARAMS_SIZE = 10;

template <typename T>
class MultiScaleDeformableAttentionGradSimtKernel {
public:
    __aicore__ inline MultiScaleDeformableAttentionGradSimtKernel() {}
    __aicore__ inline void Init(const MultiScaleDeformableAttentionGradRegbaseTilingData* tilingData,
                                 GM_ADDR inputTensors[GM_PARAMS_SIZE]);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputeTask(uint32_t taskIdx);
    __aicore__ inline void ComputeQuery(uint32_t queryIdx, uint32_t thisCycleNum);

    const MultiScaleDeformableAttentionGradRegbaseTilingData* tiling_;
    uint32_t blockId_ = GetBlockIdx();

    GlobalTensor<T> valueGm;
    GlobalTensor<int32_t> spatialShapesGm;
    GlobalTensor<int32_t> levelStartIndexGm;
    GlobalTensor<T> locationGm;
    GlobalTensor<T> attnWeightGm;
    GlobalTensor<T> gradOutputGm;
    GlobalTensor<T> gradValueGm;
    GlobalTensor<T> gradLocationGm;
    GlobalTensor<T> gradWeightGm;

    uint32_t batchSize_, numKeys_, numHeads_, embedDims_, numLevels_, numQueries_, numPoints_;
    uint32_t maxUbNum_, coreNum_;
    uint32_t numQueriesper_, numQueriestail_, numQueriesAlign_, numLevelsAlign_;
    uint32_t taskNum_, taskNumPerCore_, startOffset_, endOffset_;

    uint32_t gradOutStride0_, gradOutStride1_, gradOutStride2_;
    uint32_t weightStride0_, weightStride1_, weightStride2_, weightStride3_;
    uint32_t valueStride0_, valueStride1_, valueStride2_;
    uint32_t wStride_;

    uint32_t batch_, head_, level_, point_, nqloop_;
    uint32_t offsetValue_, offsetWeight_, offsetLocation_, offsetGrad_;
    int32_t h_, w_;
};

template <typename T>
__aicore__ inline void MultiScaleDeformableAttentionGradSimtKernel<T>::Init(
    const MultiScaleDeformableAttentionGradRegbaseTilingData* tilingData,
    GM_ADDR inputTensors[GM_PARAMS_SIZE])
{
    tiling_ = tilingData;
    batchSize_ = tilingData->batchSize;
    numKeys_ = tilingData->numKeys;
    numHeads_ = tilingData->numHeads;
    embedDims_ = tilingData->embedDims;
    numLevels_ = tilingData->numLevels;
    numQueries_ = tilingData->numQueries;
    numPoints_ = tilingData->numPoints;
    maxUbNum_ = tilingData->maxUbNum;
    coreNum_ = tilingData->coreNum;

    uint32_t dataAlign = 32 / sizeof(T);
    numLevelsAlign_ = (numLevels_ + dataAlign - 1) / dataAlign * dataAlign;
    numQueriesper_ = (numQueries_ + maxUbNum_ - 1) / maxUbNum_;
    numQueriestail_ = numQueries_ - (numQueriesper_ - 1) * maxUbNum_;
    numQueriestail_ = (numQueriestail_ + dataAlign - 1) / dataAlign * dataAlign;
    numQueriesAlign_ = numQueries_ <= maxUbNum_ ? numQueriestail_ : maxUbNum_;

    taskNum_ = batchSize_ * numHeads_ * numLevels_ * numPoints_ * numQueriesper_;
    taskNumPerCore_ = (taskNum_ + coreNum_ - 1) / coreNum_;
    startOffset_ = blockId_ * taskNumPerCore_;
    endOffset_ = (blockId_ + 1) * taskNumPerCore_;
    if (endOffset_ > taskNum_) endOffset_ = taskNum_;

    gradOutStride0_ = embedDims_;
    gradOutStride1_ = numHeads_ * gradOutStride0_;
    gradOutStride2_ = numQueries_ * gradOutStride1_;

    weightStride0_ = numQueries_;
    weightStride1_ = numPoints_ * weightStride0_;
    weightStride2_ = numLevels_ * weightStride1_;
    weightStride3_ = numHeads_ * weightStride2_;

    valueStride0_ = embedDims_;
    valueStride1_ = numHeads_ * valueStride0_;
    valueStride2_ = numKeys_ * valueStride1_;
    wStride_ = numHeads_ * embedDims_;

    valueGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputTensors[0]),
                            batchSize_ * numKeys_ * numHeads_ * embedDims_);
    spatialShapesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inputTensors[1]),
                                     numLevels_ * TWO);
    levelStartIndexGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inputTensors[2]),
                                       numLevels_);
    locationGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputTensors[3]),
                                batchSize_ * numQueries_ * numHeads_ * numLevels_ * numPoints_ * TWO);
    attnWeightGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputTensors[4]),
                                  batchSize_ * numQueries_ * numHeads_ * numLevels_ * numPoints_);
    gradOutputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputTensors[5]),
                                  batchSize_ * numQueries_ * numHeads_ * embedDims_);
    gradValueGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputTensors[6]),
                                 batchSize_ * numKeys_ * numHeads_ * embedDims_);
    gradLocationGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputTensors[7]),
                                    batchSize_ * numQueries_ * numHeads_ * numLevels_ * TWO * numPoints_);
    gradWeightGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputTensors[8]),
                                  batchSize_ * numQueries_ * numHeads_ * numLevels_ * numPoints_);
}

template <typename T>
__simt_callee__ __inline__ void AtomicAddFloat4(__gm__ T* addr, float4 val)
{
    asc_atomic_add(addr, static_cast<T>(val.x));
    asc_atomic_add(addr + 1, static_cast<T>(val.y));
    asc_atomic_add(addr + 2, static_cast<T>(val.z));
    asc_atomic_add(addr + 3, static_cast<T>(val.w));
}

template <typename T>
__simt_vf__ LAUNCH_BOUND(VF_MAX_THREAD_NUM) __aicore__
void ComputeMsdaGrad(
    __gm__ T* valuePtr, __gm__ int32_t* shapesPtr, __gm__ int32_t* offsetPtr,
    __gm__ T* locationPtr, __gm__ T* attnWeightPtr, __gm__ T* gradOutputPtr,
    __gm__ T* gradValuePtr, __gm__ T* gradLocationPtr, __gm__ T* gradWeightPtr,
    uint32_t batchSize, uint32_t numKeys, uint32_t numHeads, uint32_t embedDims,
    uint32_t numLevels, uint32_t numQueries, uint32_t numPoints,
    uint32_t maxUbNum, uint32_t numQueriesper, uint32_t numQueriestail,
    uint32_t gradOutStride0, uint32_t gradOutStride1, uint32_t gradOutStride2,
    uint32_t weightStride0, uint32_t weightStride1, uint32_t weightStride2, uint32_t weightStride3,
    uint32_t valueStride0, uint32_t valueStride1, uint32_t valueStride2,
    uint32_t wStride, uint32_t startOffset, uint32_t endOffset, uint32_t blockNum, uint32_t blockId)
{
    for (uint32_t taskIdx = startOffset; taskIdx < endOffset; taskIdx++) {
        uint32_t tmpIdx = taskIdx;
        uint32_t nqloop = tmpIdx % numQueriesper;
        tmpIdx /= numQueriesper;
        uint32_t point = tmpIdx % numPoints;
        tmpIdx /= numPoints;
        uint32_t level = tmpIdx % numLevels;
        tmpIdx /= numLevels;
        uint32_t head = tmpIdx % numHeads;
        uint32_t batch = tmpIdx / numHeads;

        int32_t levelStartId = offsetPtr[level];
        int32_t h = shapesPtr[level * TWO];
        int32_t w = shapesPtr[level * TWO + 1];

        uint32_t offsetGrad = batch * gradOutStride2 + nqloop * maxUbNum * gradOutStride1 + head * gradOutStride0;
        uint32_t offsetWeight = batch * weightStride3 + head * weightStride2 + level * weightStride1 + point * weightStride0;
        uint32_t offsetLocation = TWO * offsetWeight;
        uint32_t offsetValue = batch * valueStride2 + levelStartId * valueStride1 + head * valueStride0;
        uint32_t hStride = w * wStride;

        uint32_t thisCycleNum = (nqloop == numQueriesper - 1) ?
            static_cast<uint32_t>(numQueries - (numQueriesper - 1) * maxUbNum) :
            static_cast<uint32_t>(maxUbNum);

        for (uint32_t query = threadIdx.x; query < thisCycleNum; query += VF_MAX_THREAD_NUM) {
            float locW = static_cast<float>(locationPtr[offsetLocation + nqloop * maxUbNum + query]);
            float locH = static_cast<float>(locationPtr[offsetLocation + numQueries + nqloop * maxUbNum + query]);
            float attnWeight = static_cast<float>(attnWeightPtr[offsetWeight + nqloop * maxUbNum + query]);

            float wIm = locW * static_cast<float>(w) - 0.5f;
            float hIm = locH * static_cast<float>(h) - 0.5f;

            if (hIm <= -1.0f || wIm <= -1.0f || hIm >= static_cast<float>(h) || wIm >= static_cast<float>(w)) {
                gradLocationPtr[offsetLocation + nqloop * maxUbNum + query] = static_cast<T>(0);
                gradLocationPtr[offsetLocation + numQueries + nqloop * maxUbNum + query] = static_cast<T>(0);
                gradWeightPtr[offsetWeight + nqloop * maxUbNum + query] = static_cast<T>(0);
                continue;
            }

            int32_t hLow = static_cast<int32_t>(floorf(hIm));
            int32_t wLow = static_cast<int32_t>(floorf(wIm));
            float distH = hIm - static_cast<float>(hLow);
            float distW = wIm - static_cast<float>(wLow);
            float w4 = distH * distW;
            float w1 = w4 + 1.0f - distH - distW;
            float w2 = distW - w4;
            float w3 = distH - w4;

            float gradWeightSum = 0.0f;
            float gradWWeightSum = 0.0f;
            float gradHWeightSum = 0.0f;

            __gm__ T* baseGradPtr = gradOutputPtr + offsetGrad + query * gradOutStride1;
            __gm__ T* baseV1Ptr = (hLow >= 0 && wLow >= 0)
                ? valuePtr + offsetValue + hLow * hStride + wLow * wStride : nullptr;
            __gm__ T* baseV2Ptr = (hLow >= 0 && wLow < w - 1)
                ? valuePtr + offsetValue + hLow * hStride + (wLow + 1) * wStride : nullptr;
            __gm__ T* baseV3Ptr = (hLow < h - 1 && wLow >= 0)
                ? valuePtr + offsetValue + (hLow + 1) * hStride + wLow * wStride : nullptr;
            __gm__ T* baseV4Ptr = (hLow < h - 1 && wLow < w - 1)
                ? valuePtr + offsetValue + (hLow + 1) * hStride + (wLow + 1) * wStride : nullptr;

            __gm__ T* baseGV1Ptr = (hLow >= 0 && wLow >= 0)
                ? gradValuePtr + offsetValue + hLow * hStride + wLow * wStride : nullptr;
            __gm__ T* baseGV2Ptr = (hLow >= 0 && wLow < w - 1)
                ? gradValuePtr + offsetValue + hLow * hStride + (wLow + 1) * wStride : nullptr;
            __gm__ T* baseGV3Ptr = (hLow < h - 1 && wLow >= 0)
                ? gradValuePtr + offsetValue + (hLow + 1) * hStride + wLow * wStride : nullptr;
            __gm__ T* baseGV4Ptr = (hLow < h - 1 && wLow < w - 1)
                ? gradValuePtr + offsetValue + (hLow + 1) * hStride + (wLow + 1) * wStride : nullptr;

            uint32_t embedDimsVec = embedDims & ~3ULL;

            for (uint32_t m = 0; m < embedDimsVec; m += 4) {
                float4 topGrad4 = *reinterpret_cast<__gm__ float4*>(baseGradPtr + m);
                float4 topGradAttn4 = make_float4(
                    topGrad4.x * attnWeight, topGrad4.y * attnWeight,
                    topGrad4.z * attnWeight, topGrad4.w * attnWeight);

                float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 v2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 v3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (baseV1Ptr) v1 = *reinterpret_cast<__gm__ float4*>(baseV1Ptr + m);
                if (baseV2Ptr) v2 = *reinterpret_cast<__gm__ float4*>(baseV2Ptr + m);
                if (baseV3Ptr) v3 = *reinterpret_cast<__gm__ float4*>(baseV3Ptr + m);
                if (baseV4Ptr) v4 = *reinterpret_cast<__gm__ float4*>(baseV4Ptr + m);

                if (baseGV1Ptr) AtomicAddFloat4<T>(baseGV1Ptr + m, make_float4(
                    w1 * topGradAttn4.x, w1 * topGradAttn4.y,
                    w1 * topGradAttn4.z, w1 * topGradAttn4.w));
                if (baseGV2Ptr) AtomicAddFloat4<T>(baseGV2Ptr + m, make_float4(
                    w2 * topGradAttn4.x, w2 * topGradAttn4.y,
                    w2 * topGradAttn4.z, w2 * topGradAttn4.w));
                if (baseGV3Ptr) AtomicAddFloat4<T>(baseGV3Ptr + m, make_float4(
                    w3 * topGradAttn4.x, w3 * topGradAttn4.y,
                    w3 * topGradAttn4.z, w3 * topGradAttn4.w));
                if (baseGV4Ptr) AtomicAddFloat4<T>(baseGV4Ptr + m, make_float4(
                    w4 * topGradAttn4.x, w4 * topGradAttn4.y,
                    w4 * topGradAttn4.z, w4 * topGradAttn4.w));

                gradWeightSum += topGrad4.x * (w1 * v1.x + w2 * v2.x + w3 * v3.x + w4 * v4.x)
                               + topGrad4.y * (w1 * v1.y + w2 * v2.y + w3 * v3.y + w4 * v4.y)
                               + topGrad4.z * (w1 * v1.z + w2 * v2.z + w3 * v3.z + w4 * v4.z)
                               + topGrad4.w * (w1 * v1.w + w2 * v2.w + w3 * v3.w + w4 * v4.w);

                float4 gradH4 = make_float4(
                    topGradAttn4.x * ((v3.x - v1.x) + (v4.x + v1.x - v3.x - v2.x) * distW),
                    topGradAttn4.y * ((v3.y - v1.y) + (v4.y + v1.y - v3.y - v2.y) * distW),
                    topGradAttn4.z * ((v3.z - v1.z) + (v4.z + v1.z - v3.z - v2.z) * distW),
                    topGradAttn4.w * ((v3.w - v1.w) + (v4.w + v1.w - v3.w - v2.w) * distW));
                float4 gradW4 = make_float4(
                    topGradAttn4.x * ((v2.x - v1.x) + (v4.x + v1.x - v3.x - v2.x) * distH),
                    topGradAttn4.y * ((v2.y - v1.y) + (v4.y + v1.y - v3.y - v2.y) * distH),
                    topGradAttn4.z * ((v2.z - v1.z) + (v4.z + v1.z - v3.z - v2.z) * distH),
                    topGradAttn4.w * ((v2.w - v1.w) + (v4.w + v1.w - v3.w - v2.w) * distH));

                gradHWeightSum += gradH4.x + gradH4.y + gradH4.z + gradH4.w;
                gradWWeightSum += gradW4.x + gradW4.y + gradW4.z + gradW4.w;
            }

            for (uint32_t m = embedDimsVec; m < embedDims; m++) {
                float topGrad = static_cast<float>(baseGradPtr[m]);
                float topGradAttn = topGrad * attnWeight;

                float v1 = baseV1Ptr ? static_cast<float>(baseV1Ptr[m]) : 0.0f;
                float v2 = baseV2Ptr ? static_cast<float>(baseV2Ptr[m]) : 0.0f;
                float v3 = baseV3Ptr ? static_cast<float>(baseV3Ptr[m]) : 0.0f;
                float v4 = baseV4Ptr ? static_cast<float>(baseV4Ptr[m]) : 0.0f;

                if (baseGV1Ptr) asc_atomic_add(baseGV1Ptr + m, static_cast<T>(w1 * topGradAttn));
                if (baseGV2Ptr) asc_atomic_add(baseGV2Ptr + m, static_cast<T>(w2 * topGradAttn));
                if (baseGV3Ptr) asc_atomic_add(baseGV3Ptr + m, static_cast<T>(w3 * topGradAttn));
                if (baseGV4Ptr) asc_atomic_add(baseGV4Ptr + m, static_cast<T>(w4 * topGradAttn));

                gradWeightSum += topGrad * (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);
                gradHWeightSum += topGradAttn * ((v3 - v1) + (v4 + v1 - v3 - v2) * distW);
                gradWWeightSum += topGradAttn * ((v2 - v1) + (v4 + v1 - v3 - v2) * distH);
            }

            gradWeightPtr[offsetWeight + nqloop * maxUbNum + query] = static_cast<T>(gradWeightSum);
            gradLocationPtr[offsetLocation + nqloop * maxUbNum + query] =
                static_cast<T>(gradWWeightSum * static_cast<float>(w));
            gradLocationPtr[offsetLocation + numQueries + nqloop * maxUbNum + query] =
                static_cast<T>(gradHWeightSum * static_cast<float>(h));
        }
    }
}

template <typename T>
__aicore__ inline void MultiScaleDeformableAttentionGradSimtKernel<T>::Process()
{
    if (blockId_ == 0) {
        InitOutput<T>(gradValueGm, batchSize_ * numKeys_ * numHeads_ * embedDims_, static_cast<T>(0));
    }
    SyncAll();

    if (startOffset_ >= endOffset_) return;

    asc_vf_call<ComputeMsdaGrad<T>>(
        dim3{VF_MAX_THREAD_NUM, 1, 1},
        (__gm__ T*)(valueGm.GetPhyAddr()),
        (__gm__ int32_t*)(spatialShapesGm.GetPhyAddr()),
        (__gm__ int32_t*)(levelStartIndexGm.GetPhyAddr()),
        (__gm__ T*)(locationGm.GetPhyAddr()),
        (__gm__ T*)(attnWeightGm.GetPhyAddr()),
        (__gm__ T*)(gradOutputGm.GetPhyAddr()),
        (__gm__ T*)(gradValueGm.GetPhyAddr()),
        (__gm__ T*)(gradLocationGm.GetPhyAddr()),
        (__gm__ T*)(gradWeightGm.GetPhyAddr()),
        batchSize_, numKeys_, numHeads_, embedDims_,
        numLevels_, numQueries_, numPoints_,
        maxUbNum_, numQueriesper_, numQueriestail_,
        gradOutStride0_, gradOutStride1_, gradOutStride2_,
        weightStride0_, weightStride1_, weightStride2_, weightStride3_,
        valueStride0_, valueStride1_, valueStride2_,
        wStride_, startOffset_, endOffset_,
        static_cast<uint32_t>(coreNum_), blockId_);
}

} // namespace MultiScaleDeformableAttentionGradSimt

#endif // MULTI_SCALE_DEFORMABLE_ATTENTION_GRAD_SIMT_H_
