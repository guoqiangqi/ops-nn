/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /*!
 * \file segment_sum_simt_net.h
 * \brief
 */

#ifndef SEGMENT_SUM_SIMT_NET_H
#define SEGMENT_SUM_SIMT_NET_H

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include "segment_sum_struct.h"
#include "kernel_operator.h"

#ifdef __DAV_FPGA__
constexpr uint32_t MAX_THREAD_NUM = 512;
#else
constexpr uint32_t MAX_THREAD_NUM = 2048;
#endif

namespace SegmentSum {
using namespace AscendC;


template <typename SEGMENTIDS_T>
__aicore__ inline SEGMENTIDS_T Clip(SEGMENTIDS_T id, uint32_t segmentNum)
{
    return min(
        static_cast<SEGMENTIDS_T>(max(SEGMENTIDS_T(-1), id)),
        static_cast<SEGMENTIDS_T>(segmentNum)
    );
}

template <typename SEGMENTIDS_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREAD_NUM) inline void SimtGetSegmentOffset(uint32_t blockId, int64_t outterSize, uint32_t blockNums, uint32_t segmentNum,
                                                                                              __gm__ uint32_t* segment_offset, __gm__ SEGMENTIDS_T* segment_ids)
{
    for (int64_t i = blockId * Simt::GetThreadNum() + Simt::GetThreadIdx(); i < outterSize + 1;
            i = i + blockNums * Simt::GetThreadNum()) {
        
        const SEGMENTIDS_T curId = (i < outterSize) ? Clip(segment_ids[i], segmentNum) : segmentNum;
        const SEGMENTIDS_T prevId = (i == 0) ? SEGMENTIDS_T(-1) : Clip(segment_ids[i - 1], segmentNum);

        for (SEGMENTIDS_T id = prevId + 1; id <= curId; ++id) {
            segment_offset[id] = i;
        }
    }
}

template <typename X_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(MAX_THREAD_NUM) inline void SimtNetComputer(int64_t segOffsetBase, int64_t curCoreSegments,
                                                                                                uint32_t innerSize, int64_t xDim0, __gm__ X_T* x, __gm__ volatile X_T* y,
                                                                                                __gm__ uint32_t* segment_offset)
{
    for (int64_t seg = Simt::GetThreadIdx<1>(); seg < curCoreSegments; seg += Simt::GetThreadNum<1>())
    {
        int64_t globalSeg = segOffsetBase + seg;
        uint32_t begin = segment_offset[globalSeg];
        uint32_t end = segment_offset[globalSeg + 1];
        X_T res = 0;
        for (uint32_t idxOffset = begin; idxOffset < end; idxOffset += 1) {
            int64_t inputIdx = idxOffset * innerSize + Simt::GetThreadIdx<0>();
            res += x[inputIdx];
        }
        bool empty = (begin >= end);
        res = empty ? 0 : res;
        int64_t outputIdx = globalSeg * innerSize + Simt::GetThreadIdx<0>();
        y[outputIdx] = res;
    }
}


template <typename X_T, typename SEGMENTIDS_T>
class SegmentSumSimtNetwork {
public:
  __aicore__ inline SegmentSumSimtNetwork(){};
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR segment_ids, GM_ADDR y,
                              GM_ADDR workspace, const SegmentSumSimtTilingData* tilingData);
  __aicore__ inline void Process();

private:
    GlobalTensor<X_T> xGm_;
    GlobalTensor<SEGMENTIDS_T> segmentIdsGm_;
    GlobalTensor<X_T> yGm_;
    GlobalTensor<uint32_t> workspaceSegmentOffset_;
    
    const SegmentSumSimtTilingData* tilingData_ = nullptr;

    uint32_t segOffsetBase_ = 0;
    uint32_t curCoreSegments_ = 0;
    uint32_t segmentNum_ = 0;
    uint32_t blockIdx_ = 0;
    uint32_t blockNums_ = 0;
};

template <typename X_T, typename SEGMENTIDS_T>
__aicore__ inline void SegmentSumSimtNetwork<X_T, SEGMENTIDS_T>::Init(GM_ADDR x, GM_ADDR segment_ids, GM_ADDR y,
                                                                                GM_ADDR workspace, const SegmentSumSimtTilingData* tilingData) 
{
    tilingData_ = tilingData;
    xGm_.SetGlobalBuffer((__gm__ X_T*)x);
    segmentIdsGm_.SetGlobalBuffer((__gm__ SEGMENTIDS_T*)segment_ids);
    yGm_.SetGlobalBuffer((__gm__ X_T*)y);
    segmentNum_ = static_cast<uint32_t>(tilingData_->segmentNum);
    workspaceSegmentOffset_.SetGlobalBuffer((__gm__ uint32_t*)workspace);

    blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
    blockNums_ = static_cast<uint32_t>(GetBlockNum());

    // cal core offset
    if (blockIdx_ < tilingData_->resSegmentNum) {
        segOffsetBase_ = (tilingData_->perCoreSegmentNum + 1) * blockIdx_;
        curCoreSegments_ = tilingData_->perCoreSegmentNum + 1;
    } else {
        segOffsetBase_ = tilingData_->perCoreSegmentNum * blockIdx_ + tilingData_->resSegmentNum;
        curCoreSegments_ = tilingData_->perCoreSegmentNum;
    }
}

template <typename X_T, typename SEGMENTIDS_T>
__aicore__ inline void SegmentSumSimtNetwork<X_T, SEGMENTIDS_T>::Process()
{
    if (blockIdx_ >= blockNums_) {
        return;
    }

    int64_t outterSize = tilingData_->outerDim;
    uint32_t threadNumX = static_cast<uint32_t>(tilingData_->threadNumX);
    uint32_t threadNumY = static_cast<uint32_t>(tilingData_->threadNumY);
    uint32_t innerSize = static_cast<uint32_t>(tilingData_->innerDim);

    AscendC::Simt::VF_CALL<SimtGetSegmentOffset<SEGMENTIDS_T>>(Simt::Dim3(MAX_THREAD_NUM), blockIdx_, outterSize, blockNums_, segmentNum_,
                                                               (__gm__ uint32_t*) (workspaceSegmentOffset_.GetPhyAddr()), (__gm__ SEGMENTIDS_T*) (segmentIdsGm_.GetPhyAddr()));
    
    SyncAll();

    AscendC::Simt::VF_CALL<SimtNetComputer<X_T>>(Simt::Dim3{threadNumX, threadNumY}, segOffsetBase_, curCoreSegments_, innerSize,
                                                                   (__gm__ X_T*) (xGm_.GetPhyAddr()), (__gm__ volatile X_T*) (yGm_.GetPhyAddr()),
                                                                   (__gm__ uint32_t*) (workspaceSegmentOffset_.GetPhyAddr()));
}




}  // namespace SegmentSum
#endif  // SEGMENT_SUM_SIMT_NET_H