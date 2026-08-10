/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL3D_GRAD_SEPARABLE_KERNEL_H
#define MAX_POOL3D_GRAD_SEPARABLE_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "max_pool3d_grad_struct.h"

namespace MaxPool3DSmallKernelNameSpace {
using namespace AscendC;
using namespace Pool3DGradNameSpace;

constexpr uint32_t SEP_BUFFER_NUM = 1;
constexpr int64_t SEP_BLOCK_SIZE = 32;
constexpr float SEP_NEG_INF = -1e30f;

template <typename VALUE_T, typename INDEX_T>
class MaxPool3DGradSeparableKernel {
public:
    __aicore__ inline MaxPool3DGradSeparableKernel(TPipe& pipeIn,
                                                    const MaxPool3DGradSeparableTilingData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR grads, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    __aicore__ inline void Pass1Forward();
    __aicore__ inline void Pass2Forward();
    __aicore__ inline void Pass3Forward();
    __aicore__ inline void Pass3Backward();
    __aicore__ inline void Pass2Backward();
    __aicore__ inline void Pass1Backward();
    __aicore__ inline void ParseTilingData(const MaxPool3DGradSeparableTilingData& tilingData);

    TPipe& pipe_;
    const MaxPool3DGradSeparableTilingData& tilingData_;

    GlobalTensor<VALUE_T> origxGm_;
    GlobalTensor<VALUE_T> gradGm_;
    GlobalTensor<VALUE_T> yGm_;
    GlobalTensor<VALUE_T> mid1Gm_;
    GlobalTensor<VALUE_T> mid2Gm_;
    GlobalTensor<int32_t> argmaxWGm_;
    GlobalTensor<int32_t> argmaxHGm_;
    GlobalTensor<int32_t> argmaxDGm_;
    GlobalTensor<VALUE_T> mid1GradGm_;
    GlobalTensor<VALUE_T> mid2GradGm_;

    TBuf<TPosition::VECCALC> inputBuf_;
    TBuf<TPosition::VECCALC> outputBuf_;
    TBuf<TPosition::VECCALC> argmaxBuf_;

    uint32_t blockIdx_ = 0;

    int64_t nDim_ = 1;
    int64_t cDim_ = 1;
    int64_t dInDim_ = 1;
    int64_t hInDim_ = 1;
    int64_t wInDim_ = 1;
    int64_t dOutDim_ = 1;
    int64_t hOutDim_ = 1;
    int64_t wOutDim_ = 1;
    int64_t kSizeD_ = 1;
    int64_t kSizeH_ = 1;
    int64_t kSizeW_ = 1;
    int64_t stridesD_ = 1;
    int64_t stridesH_ = 1;
    int64_t stridesW_ = 1;
    int64_t padD_ = 0;
    int64_t padH_ = 0;
    int64_t padW_ = 0;

    int64_t mid1Offset_ = 0;
    int64_t mid2Offset_ = 0;
    int64_t argmaxWOffset_ = 0;
    int64_t argmaxHOffset_ = 0;
    int64_t argmaxDOffset_ = 0;
    int64_t mid1GradOffset_ = 0;
    int64_t mid2GradOffset_ = 0;

    int64_t pass1UsedCoreNum_ = 1;
    int64_t pass2UsedCoreNum_ = 1;
    int64_t pass3UsedCoreNum_ = 1;
    int64_t pass1BlocksPerCore_ = 1;
    int64_t pass2BlocksPerCore_ = 1;
    int64_t pass3BlocksPerCore_ = 1;
};

template <typename VALUE_T, typename INDEX_T>
__aicore__ inline void MaxPool3DGradSeparableKernel<VALUE_T, INDEX_T>::ParseTilingData(
    const MaxPool3DGradSeparableTilingData& tilingData)
{
    nDim_ = tilingData.nDim;
    cDim_ = tilingData.cDim;
    dInDim_ = tilingData.dInDim;
    hInDim_ = tilingData.hInDim;
    wInDim_ = tilingData.wInDim;
    dOutDim_ = tilingData.dOutDim;
    hOutDim_ = tilingData.hOutDim;
    wOutDim_ = tilingData.wOutDim;
    kSizeD_ = tilingData.kSizeD;
    kSizeH_ = tilingData.kSizeH;
    kSizeW_ = tilingData.kSizeW;
    stridesD_ = tilingData.stridesD;
    stridesH_ = tilingData.stridesH;
    stridesW_ = tilingData.stridesW;
    padD_ = tilingData.padD;
    padH_ = tilingData.padH;
    padW_ = tilingData.padW;
    mid1Offset_ = tilingData.mid1Offset;
    mid2Offset_ = tilingData.mid2Offset;
    argmaxWOffset_ = tilingData.argmaxWOffset;
    argmaxHOffset_ = tilingData.argmaxHOffset;
    argmaxDOffset_ = tilingData.argmaxDOffset;
    mid1GradOffset_ = tilingData.mid1GradOffset;
    mid2GradOffset_ = tilingData.mid2GradOffset;
    pass1UsedCoreNum_ = tilingData.pass1UsedCoreNum;
    pass2UsedCoreNum_ = tilingData.pass2UsedCoreNum;
    pass3UsedCoreNum_ = tilingData.pass3UsedCoreNum;
    pass1BlocksPerCore_ = tilingData.pass1BlocksPerCore;
    pass2BlocksPerCore_ = tilingData.pass2BlocksPerCore;
    pass3BlocksPerCore_ = tilingData.pass3BlocksPerCore;
}

template <typename VALUE_T, typename INDEX_T>
__aicore__ inline void MaxPool3DGradSeparableKernel<VALUE_T, INDEX_T>::Init(GM_ADDR orig_x, GM_ADDR grads,
                                                                             GM_ADDR y, GM_ADDR workspace)
{
    ParseTilingData(tilingData_);
    blockIdx_ = GetBlockIdx();

    origxGm_.SetGlobalBuffer((__gm__ VALUE_T*)(orig_x));
    gradGm_.SetGlobalBuffer((__gm__ VALUE_T*)(grads));
    yGm_.SetGlobalBuffer((__gm__ VALUE_T*)(y));

    __gm__ uint8_t* wsPtr = (__gm__ uint8_t*)(workspace);
    mid1Gm_.SetGlobalBuffer((__gm__ VALUE_T*)(wsPtr + mid1Offset_));
    mid2Gm_.SetGlobalBuffer((__gm__ VALUE_T*)(wsPtr + mid2Offset_));
    argmaxWGm_.SetGlobalBuffer((__gm__ int32_t*)(wsPtr + argmaxWOffset_));
    argmaxHGm_.SetGlobalBuffer((__gm__ int32_t*)(wsPtr + argmaxHOffset_));
    argmaxDGm_.SetGlobalBuffer((__gm__ int32_t*)(wsPtr + argmaxDOffset_));
    mid1GradGm_.SetGlobalBuffer((__gm__ VALUE_T*)(wsPtr + mid1GradOffset_));
    mid2GradGm_.SetGlobalBuffer((__gm__ VALUE_T*)(wsPtr + mid2GradOffset_));

    int64_t maxDim = wInDim_;
    if (hInDim_ > maxDim) { maxDim = hInDim_; }
    if (dInDim_ > maxDim) { maxDim = dInDim_; }
    if (wOutDim_ > maxDim) { maxDim = wOutDim_; }
    if (hOutDim_ > maxDim) { maxDim = hOutDim_; }
    if (dOutDim_ > maxDim) { maxDim = dOutDim_; }

    int64_t inputBufSize = (maxDim * sizeof(VALUE_T) + SEP_BLOCK_SIZE - 1) / SEP_BLOCK_SIZE * SEP_BLOCK_SIZE;
    int64_t outputBufSize = (maxDim * sizeof(VALUE_T) + SEP_BLOCK_SIZE - 1) / SEP_BLOCK_SIZE * SEP_BLOCK_SIZE;
    int64_t argmaxBufSize = (maxDim * sizeof(int32_t) + SEP_BLOCK_SIZE - 1) / SEP_BLOCK_SIZE * SEP_BLOCK_SIZE;

    pipe_.InitBuffer(inputBuf_, inputBufSize);
    pipe_.InitBuffer(outputBuf_, outputBufSize);
    pipe_.InitBuffer(argmaxBuf_, argmaxBufSize);
}

template <typename VALUE_T, typename INDEX_T>
__aicore__ inline void MaxPool3DGradSeparableKernel<VALUE_T, INDEX_T>::Process()
{
    if (blockIdx_ < pass1UsedCoreNum_) {
        Pass1Forward();
    }
    SyncAll();

    if (blockIdx_ < pass2UsedCoreNum_) {
        Pass2Forward();
    }
    SyncAll();

    if (blockIdx_ < pass3UsedCoreNum_) {
        Pass3Forward();
        Pass3Backward();
    }
    SyncAll();

    if (blockIdx_ < pass2UsedCoreNum_) {
        Pass2Backward();
    }
    SyncAll();

    if (blockIdx_ < pass1UsedCoreNum_) {
        Pass1Backward();
    }
}

template <typename VALUE_T, typename INDEX_T>
__aicore__ inline void MaxPool3DGradSeparableKernel<VALUE_T, INDEX_T>::Pass1Forward()
{
    int64_t ncDim = nDim_ * cDim_;
    int64_t dhDim = dInDim_ * hInDim_;
    int64_t totalBlocks = ncDim * dhDim;
    int64_t startBlock = blockIdx_ * pass1BlocksPerCore_;
    int64_t endBlock = startBlock + pass1BlocksPerCore_;
    if (endBlock > totalBlocks) { endBlock = totalBlocks; }

    LocalTensor<VALUE_T> inputLocal = inputBuf_.Get<VALUE_T>();
    LocalTensor<VALUE_T> mid1Local = outputBuf_.Get<VALUE_T>();
    LocalTensor<int32_t> argmaxWLocal = argmaxBuf_.Get<int32_t>();

    __local_mem__ VALUE_T* inputAddr = (__local_mem__ VALUE_T*)inputLocal.GetPhyAddr();
    __local_mem__ VALUE_T* mid1Addr = (__local_mem__ VALUE_T*)mid1Local.GetPhyAddr();
    __local_mem__ int32_t* argmaxWAddr = (__local_mem__ int32_t*)argmaxWLocal.GetPhyAddr();

    DataCopyExtParams copyInParams = {1, static_cast<uint32_t>(wInDim_ * sizeof(VALUE_T)), 0, 0, 0};
    DataCopyPadExtParams<VALUE_T> copyInExtParams = {false, 0, 0, 0};

    for (int64_t b = startBlock; b < endBlock; b++) {
        int64_t ncIdx = b / dhDim;
        int64_t dhIdx = b % dhDim;
        int64_t dIdx = dhIdx / hInDim_;
        int64_t hIdx = dhIdx % hInDim_;

        int64_t gmOffset = ncIdx * dInDim_ * hInDim_ * wInDim_ + dIdx * hInDim_ * wInDim_ + hIdx * wInDim_;
        DataCopyPad(inputLocal, origxGm_[gmOffset], copyInParams, copyInExtParams);

        for (int64_t wOut = 0; wOut < wOutDim_; wOut++) {
            float maxVal = SEP_NEG_INF;
            int32_t maxIdx = 0;
            int64_t wBase = wOut * stridesW_;
            for (int64_t kw = 0; kw < kSizeW_; kw++) {
                int64_t wIn = wBase + kw;
                if (wIn >= wInDim_) { break; }
                float val = static_cast<float>(inputAddr[wIn]);
                if (val > maxVal) {
                    maxVal = val;
                    maxIdx = static_cast<int32_t>(wIn);
                }
            }
            mid1Addr[wOut] = static_cast<VALUE_T>(maxVal);
            argmaxWAddr[wOut] = maxIdx;
        }

        int64_t mid1GmOffset = ncIdx * dInDim_ * hInDim_ * wOutDim_ + dIdx * hInDim_ * wOutDim_ + hIdx * wOutDim_;
        DataCopyExtParams copyOutMid1 = {1, static_cast<uint32_t>(wOutDim_ * sizeof(VALUE_T)), 0, 0, 0};
        DataCopyPad(mid1Gm_[mid1GmOffset], mid1Local, copyOutMid1);

        int64_t argmaxGmOffset = ncIdx * dInDim_ * hInDim_ * wOutDim_ + dIdx * hInDim_ * wOutDim_ + hIdx * wOutDim_;
        DataCopyExtParams copyOutArgmax = {1, static_cast<uint32_t>(wOutDim_ * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(argmaxWGm_[argmaxGmOffset], argmaxWLocal, copyOutArgmax);
    }
}

template <typename VALUE_T, typename INDEX_T>
__aicore__ inline void MaxPool3DGradSeparableKernel<VALUE_T, INDEX_T>::Pass2Forward()
{
    int64_t ncDim = nDim_ * cDim_;
    int64_t dwDim = dInDim_ * wOutDim_;
    int64_t totalBlocks = ncDim * dwDim;
    int64_t startBlock = blockIdx_ * pass2BlocksPerCore_;
    int64_t endBlock = startBlock + pass2BlocksPerCore_;
    if (endBlock > totalBlocks) { endBlock = totalBlocks; }

    LocalTensor<VALUE_T> mid1Local = inputBuf_.Get<VALUE_T>();
    LocalTensor<VALUE_T> mid2Local = outputBuf_.Get<VALUE_T>();
    LocalTensor<int32_t> argmaxHLocal = argmaxBuf_.Get<int32_t>();

    __local_mem__ VALUE_T* mid1Addr = (__local_mem__ VALUE_T*)mid1Local.GetPhyAddr();
    __local_mem__ VALUE_T* mid2Addr = (__local_mem__ VALUE_T*)mid2Local.GetPhyAddr();
    __local_mem__ int32_t* argmaxHAddr = (__local_mem__ int32_t*)argmaxHLocal.GetPhyAddr();

    DataCopyExtParams copyOne = {1, static_cast<uint32_t>(sizeof(VALUE_T)), 0, 0, 0};
    DataCopyPadExtParams<VALUE_T> copyOneExt = {false, 0, 0, 0};
    DataCopyExtParams copyOneArgmax = {1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> copyOneArgmaxExt = {false, 0, 0, 0};

    for (int64_t b = startBlock; b < endBlock; b++) {
        int64_t ncIdx = b / dwDim;
        int64_t dwIdx = b % dwDim;
        int64_t dIdx = dwIdx / wOutDim_;
        int64_t wOutIdx = dwIdx % wOutDim_;

        for (int64_t h = 0; h < hInDim_; h++) {
            int64_t mid1GmOffset = ncIdx * dInDim_ * hInDim_ * wOutDim_ +
                                   dIdx * hInDim_ * wOutDim_ + h * wOutDim_ + wOutIdx;
            DataCopyPad(mid1Local, mid1Gm_[mid1GmOffset], copyOne, copyOneExt);
            mid1Addr[h] = mid1Addr[0];
        }

        for (int64_t hOut = 0; hOut < hOutDim_; hOut++) {
            float maxVal = SEP_NEG_INF;
            int32_t maxIdx = 0;
            int64_t hBase = hOut * stridesH_;
            for (int64_t kh = 0; kh < kSizeH_; kh++) {
                int64_t hIn = hBase + kh;
                if (hIn >= hInDim_) { break; }
                float val = static_cast<float>(mid1Addr[hIn]);
                if (val > maxVal) {
                    maxVal = val;
                    maxIdx = static_cast<int32_t>(hIn);
                }
            }
            mid2Addr[hOut] = static_cast<VALUE_T>(maxVal);
            argmaxHAddr[hOut] = maxIdx;
        }

        for (int64_t hOut = 0; hOut < hOutDim_; hOut++) {
            int64_t mid2GmOffset = ncIdx * dInDim_ * hOutDim_ * wOutDim_ +
                                   dIdx * hOutDim_ * wOutDim_ + hOut * wOutDim_ + wOutIdx;
            mid2Addr[0] = mid2Addr[hOut];
            DataCopyPad(mid2Gm_[mid2GmOffset], mid2Local, copyOne);

            int64_t argmaxGmOffset = ncIdx * dInDim_ * hOutDim_ * wOutDim_ +
                                     dIdx * hOutDim_ * wOutDim_ + hOut * wOutDim_ + wOutIdx;
            argmaxHAddr[0] = argmaxHAddr[hOut];
            DataCopyPad(argmaxHGm_[argmaxGmOffset], argmaxHLocal, copyOneArgmax);
        }
    }
}

template <typename VALUE_T, typename INDEX_T>
__aicore__ inline void MaxPool3DGradSeparableKernel<VALUE_T, INDEX_T>::Pass3Forward()
{
    int64_t ncDim = nDim_ * cDim_;
    int64_t hwDim = hOutDim_ * wOutDim_;
    int64_t totalBlocks = ncDim * hwDim;
    int64_t startBlock = blockIdx_ * pass3BlocksPerCore_;
    int64_t endBlock = startBlock + pass3BlocksPerCore_;
    if (endBlock > totalBlocks) { endBlock = totalBlocks; }

    LocalTensor<VALUE_T> mid2Local = inputBuf_.Get<VALUE_T>();
    LocalTensor<int32_t> argmaxDLocal = argmaxBuf_.Get<int32_t>();

    __local_mem__ VALUE_T* mid2Addr = (__local_mem__ VALUE_T*)mid2Local.GetPhyAddr();
    __local_mem__ int32_t* argmaxDAddr = (__local_mem__ int32_t*)argmaxDLocal.GetPhyAddr();

    DataCopyExtParams copyOne = {1, static_cast<uint32_t>(sizeof(VALUE_T)), 0, 0, 0};
    DataCopyPadExtParams<VALUE_T> copyOneExt = {false, 0, 0, 0};
    DataCopyExtParams copyOneArgmax = {1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};

    for (int64_t b = startBlock; b < endBlock; b++) {
        int64_t ncIdx = b / hwDim;
        int64_t hwIdx = b % hwDim;
        int64_t hOutIdx = hwIdx / wOutDim_;
        int64_t wOutIdx = hwIdx % wOutDim_;

        for (int64_t d = 0; d < dInDim_; d++) {
            int64_t mid2GmOffset = ncIdx * dInDim_ * hOutDim_ * wOutDim_ +
                                   d * hOutDim_ * wOutDim_ + hOutIdx * wOutDim_ + wOutIdx;
            DataCopyPad(mid2Local, mid2Gm_[mid2GmOffset], copyOne, copyOneExt);
            mid2Addr[d] = mid2Addr[0];
        }

        for (int64_t dOut = 0; dOut < dOutDim_; dOut++) {
            float maxVal = SEP_NEG_INF;
            int32_t maxIdx = 0;
            int64_t dBase = dOut * stridesD_;
            for (int64_t kd = 0; kd < kSizeD_; kd++) {
                int64_t dIn = dBase + kd;
                if (dIn >= dInDim_) { break; }
                float val = static_cast<float>(mid2Addr[dIn]);
                if (val > maxVal) {
                    maxVal = val;
                    maxIdx = static_cast<int32_t>(dIn);
                }
            }
            argmaxDAddr[dOut] = maxIdx;
        }

        for (int64_t dOut = 0; dOut < dOutDim_; dOut++) {
            int64_t argmaxGmOffset = ncIdx * dOutDim_ * hOutDim_ * wOutDim_ +
                                     dOut * hOutDim_ * wOutDim_ + hOutIdx * wOutDim_ + wOutIdx;
            argmaxDAddr[0] = argmaxDAddr[dOut];
            DataCopyPad(argmaxDGm_[argmaxGmOffset], argmaxDLocal, copyOneArgmax);
        }
    }
}

template <typename VALUE_T, typename INDEX_T>
__aicore__ inline void MaxPool3DGradSeparableKernel<VALUE_T, INDEX_T>::Pass3Backward()
{
    int64_t ncDim = nDim_ * cDim_;
    int64_t hwDim = hOutDim_ * wOutDim_;
    int64_t totalBlocks = ncDim * hwDim;
    int64_t startBlock = blockIdx_ * pass3BlocksPerCore_;
    int64_t endBlock = startBlock + pass3BlocksPerCore_;
    if (endBlock > totalBlocks) { endBlock = totalBlocks; }

    LocalTensor<VALUE_T> gradLocal = inputBuf_.Get<VALUE_T>();
    LocalTensor<VALUE_T> mid2GradLocal = outputBuf_.Get<VALUE_T>();
    LocalTensor<int32_t> argmaxDLocal = argmaxBuf_.Get<int32_t>();

    __local_mem__ VALUE_T* gradAddr = (__local_mem__ VALUE_T*)gradLocal.GetPhyAddr();
    __local_mem__ VALUE_T* mid2GradAddr = (__local_mem__ VALUE_T*)mid2GradLocal.GetPhyAddr();
    __local_mem__ int32_t* argmaxDAddr = (__local_mem__ int32_t*)argmaxDLocal.GetPhyAddr();

    DataCopyExtParams copyOne = {1, static_cast<uint32_t>(sizeof(VALUE_T)), 0, 0, 0};
    DataCopyPadExtParams<VALUE_T> copyOneExt = {false, 0, 0, 0};
    DataCopyExtParams copyOneArgmax = {1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> copyOneArgmaxExt = {false, 0, 0, 0};

    for (int64_t b = startBlock; b < endBlock; b++) {
        int64_t ncIdx = b / hwDim;
        int64_t hwIdx = b % hwDim;
        int64_t hOutIdx = hwIdx / wOutDim_;
        int64_t wOutIdx = hwIdx % wOutDim_;

        for (int64_t dOut = 0; dOut < dOutDim_; dOut++) {
            int64_t gradGmOffset = ncIdx * dOutDim_ * hOutDim_ * wOutDim_ +
                                   dOut * hOutDim_ * wOutDim_ + hOutIdx * wOutDim_ + wOutIdx;
            DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyOne, copyOneExt);
            gradAddr[dOut] = gradAddr[0];

            int64_t argmaxGmOffset = ncIdx * dOutDim_ * hOutDim_ * wOutDim_ +
                                     dOut * hOutDim_ * wOutDim_ + hOutIdx * wOutDim_ + wOutIdx;
            DataCopyPad(argmaxDLocal, argmaxDGm_[argmaxGmOffset], copyOneArgmax, copyOneArgmaxExt);
            argmaxDAddr[dOut] = argmaxDAddr[0];
        }

        for (int64_t d = 0; d < dInDim_; d++) {
            mid2GradAddr[d] = static_cast<VALUE_T>(0);
        }

        for (int64_t dOut = 0; dOut < dOutDim_; dOut++) {
            int32_t dIn = argmaxDAddr[dOut];
            if (dIn >= 0 && dIn < dInDim_) {
                float cur = static_cast<float>(mid2GradAddr[dIn]);
                mid2GradAddr[dIn] = static_cast<VALUE_T>(cur + static_cast<float>(gradAddr[dOut]));
            }
        }

        for (int64_t d = 0; d < dInDim_; d++) {
            int64_t mid2GradGmOffset = ncIdx * dInDim_ * hOutDim_ * wOutDim_ +
                                       d * hOutDim_ * wOutDim_ + hOutIdx * wOutDim_ + wOutIdx;
            mid2GradAddr[0] = mid2GradAddr[d];
            DataCopyPad(mid2GradGm_[mid2GradGmOffset], mid2GradLocal, copyOne);
        }
    }
}

template <typename VALUE_T, typename INDEX_T>
__aicore__ inline void MaxPool3DGradSeparableKernel<VALUE_T, INDEX_T>::Pass2Backward()
{
    int64_t ncDim = nDim_ * cDim_;
    int64_t dwDim = dInDim_ * wOutDim_;
    int64_t totalBlocks = ncDim * dwDim;
    int64_t startBlock = blockIdx_ * pass2BlocksPerCore_;
    int64_t endBlock = startBlock + pass2BlocksPerCore_;
    if (endBlock > totalBlocks) { endBlock = totalBlocks; }

    LocalTensor<VALUE_T> mid2GradLocal = inputBuf_.Get<VALUE_T>();
    LocalTensor<VALUE_T> mid1GradLocal = outputBuf_.Get<VALUE_T>();
    LocalTensor<int32_t> argmaxHLocal = argmaxBuf_.Get<int32_t>();

    __local_mem__ VALUE_T* mid2GradAddr = (__local_mem__ VALUE_T*)mid2GradLocal.GetPhyAddr();
    __local_mem__ VALUE_T* mid1GradAddr = (__local_mem__ VALUE_T*)mid1GradLocal.GetPhyAddr();
    __local_mem__ int32_t* argmaxHAddr = (__local_mem__ int32_t*)argmaxHLocal.GetPhyAddr();

    DataCopyExtParams copyOne = {1, static_cast<uint32_t>(sizeof(VALUE_T)), 0, 0, 0};
    DataCopyPadExtParams<VALUE_T> copyOneExt = {false, 0, 0, 0};
    DataCopyExtParams copyOneArgmax = {1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> copyOneArgmaxExt = {false, 0, 0, 0};

    for (int64_t b = startBlock; b < endBlock; b++) {
        int64_t ncIdx = b / dwDim;
        int64_t dwIdx = b % dwDim;
        int64_t dIdx = dwIdx / wOutDim_;
        int64_t wOutIdx = dwIdx % wOutDim_;

        for (int64_t hOut = 0; hOut < hOutDim_; hOut++) {
            int64_t mid2GradGmOffset = ncIdx * dInDim_ * hOutDim_ * wOutDim_ +
                                       dIdx * hOutDim_ * wOutDim_ + hOut * wOutDim_ + wOutIdx;
            DataCopyPad(mid2GradLocal, mid2GradGm_[mid2GradGmOffset], copyOne, copyOneExt);
            mid2GradAddr[hOut] = mid2GradAddr[0];

            int64_t argmaxGmOffset = ncIdx * dInDim_ * hOutDim_ * wOutDim_ +
                                     dIdx * hOutDim_ * wOutDim_ + hOut * wOutDim_ + wOutIdx;
            DataCopyPad(argmaxHLocal, argmaxHGm_[argmaxGmOffset], copyOneArgmax, copyOneArgmaxExt);
            argmaxHAddr[hOut] = argmaxHAddr[0];
        }

        for (int64_t h = 0; h < hInDim_; h++) {
            mid1GradAddr[h] = static_cast<VALUE_T>(0);
        }

        for (int64_t hOut = 0; hOut < hOutDim_; hOut++) {
            int32_t hIn = argmaxHAddr[hOut];
            if (hIn >= 0 && hIn < hInDim_) {
                float cur = static_cast<float>(mid1GradAddr[hIn]);
                mid1GradAddr[hIn] = static_cast<VALUE_T>(cur + static_cast<float>(mid2GradAddr[hOut]));
            }
        }

        for (int64_t h = 0; h < hInDim_; h++) {
            int64_t mid1GradGmOffset = ncIdx * dInDim_ * hInDim_ * wOutDim_ +
                                       dIdx * hInDim_ * wOutDim_ + h * wOutDim_ + wOutIdx;
            mid1GradAddr[0] = mid1GradAddr[h];
            DataCopyPad(mid1GradGm_[mid1GradGmOffset], mid1GradLocal, copyOne);
        }
    }
}

template <typename VALUE_T, typename INDEX_T>
__aicore__ inline void MaxPool3DGradSeparableKernel<VALUE_T, INDEX_T>::Pass1Backward()
{
    int64_t ncDim = nDim_ * cDim_;
    int64_t dhDim = dInDim_ * hInDim_;
    int64_t totalBlocks = ncDim * dhDim;
    int64_t startBlock = blockIdx_ * pass1BlocksPerCore_;
    int64_t endBlock = startBlock + pass1BlocksPerCore_;
    if (endBlock > totalBlocks) { endBlock = totalBlocks; }

    LocalTensor<VALUE_T> mid1GradLocal = inputBuf_.Get<VALUE_T>();
    LocalTensor<VALUE_T> yLocal = outputBuf_.Get<VALUE_T>();
    LocalTensor<int32_t> argmaxWLocal = argmaxBuf_.Get<int32_t>();

    __local_mem__ VALUE_T* mid1GradAddr = (__local_mem__ VALUE_T*)mid1GradLocal.GetPhyAddr();
    __local_mem__ VALUE_T* yAddr = (__local_mem__ VALUE_T*)yLocal.GetPhyAddr();
    __local_mem__ int32_t* argmaxWAddr = (__local_mem__ int32_t*)argmaxWLocal.GetPhyAddr();

    DataCopyExtParams copyInParams = {1, static_cast<uint32_t>(wOutDim_ * sizeof(VALUE_T)), 0, 0, 0};
    DataCopyPadExtParams<VALUE_T> copyInExtParams = {false, 0, 0, 0};
    DataCopyExtParams copyArgmaxParams = {1, static_cast<uint32_t>(wOutDim_ * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> copyArgmaxExtParams = {false, 0, 0, 0};
    DataCopyExtParams copyOutParams = {1, static_cast<uint32_t>(wInDim_ * sizeof(VALUE_T)), 0, 0, 0};

    for (int64_t b = startBlock; b < endBlock; b++) {
        int64_t ncIdx = b / dhDim;
        int64_t dhIdx = b % dhDim;
        int64_t dIdx = dhIdx / hInDim_;
        int64_t hIdx = dhIdx % hInDim_;

        int64_t mid1GradGmOffset = ncIdx * dInDim_ * hInDim_ * wOutDim_ +
                                   dIdx * hInDim_ * wOutDim_ + hIdx * wOutDim_;
        DataCopyPad(mid1GradLocal, mid1GradGm_[mid1GradGmOffset], copyInParams, copyInExtParams);

        int64_t argmaxGmOffset = ncIdx * dInDim_ * hInDim_ * wOutDim_ +
                                 dIdx * hInDim_ * wOutDim_ + hIdx * wOutDim_;
        DataCopyPad(argmaxWLocal, argmaxWGm_[argmaxGmOffset], copyArgmaxParams, copyArgmaxExtParams);

        for (int64_t w = 0; w < wInDim_; w++) {
            yAddr[w] = static_cast<VALUE_T>(0);
        }

        for (int64_t wOut = 0; wOut < wOutDim_; wOut++) {
            int32_t wIn = argmaxWAddr[wOut];
            if (wIn >= 0 && wIn < wInDim_) {
                float cur = static_cast<float>(yAddr[wIn]);
                yAddr[wIn] = static_cast<VALUE_T>(cur + static_cast<float>(mid1GradAddr[wOut]));
            }
        }

        int64_t yGmOffset = ncIdx * dInDim_ * hInDim_ * wInDim_ +
                            dIdx * hInDim_ * wInDim_ + hIdx * wInDim_;
        DataCopyPad(yGm_[yGmOffset], yLocal, copyOutParams);
    }
}

} // namespace MaxPool3DSmallKernelNameSpace

#endif // MAX_POOL3D_GRAD_SEPARABLE_KERNEL_H
