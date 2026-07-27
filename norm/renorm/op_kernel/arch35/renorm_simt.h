/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

#ifndef _RENORM_SIMT_H_
#define _RENORM_SIMT_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"
#include "renorm_tiling_data.h"
#include "renorm_tiling_key.h"

namespace NsRenorm {

using namespace AscendC;

// SIMT 线程数（待定，后续根据性能数据调整）
constexpr uint32_t SIMT_THREAD_NUM = 512;

// normMode 常量（与 tiling 中保持一致）
constexpr int32_t SIMT_NORM_MODE_P_POSITIVE = 0;
constexpr int32_t SIMT_NORM_MODE_P_ZERO = 1;
constexpr int32_t SIMT_NORM_MODE_P_INF = 2;
constexpr int32_t SIMT_NORM_MODE_MAXNORM_ZERO = 3;

// ============================================================
// 纯 SIMT VF 函数：每个线程独立完成 norm 计算 -> scale -> 写 output
// 无需 GM workspace，无需 DCache 同步，无需 SIMD/SIMT 跨范式同步
// ============================================================
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM)
inline void RenormSimtProcess(
    __gm__ T* inputGm,
    __gm__ T* outputGm,
    int64_t sliceCount, int64_t blockSize, int64_t numBlocks,
    int64_t startSlice, int64_t slicesThisCore,
    float p, float maxNorm, float eps, int32_t normMode)
{
    uint32_t tid = threadIdx.x;

    for (int64_t s = static_cast<int64_t>(tid); s < slicesThisCore; s += SIMT_THREAD_NUM) {
        int64_t sliceIdx = startSlice + s;

        // maxNorm=0: 直接写零
        if (normMode == SIMT_NORM_MODE_MAXNORM_ZERO) {
            for (int64_t b = 0; b < numBlocks; ++b) {
                int64_t baseOffset = b * sliceCount * blockSize + sliceIdx * blockSize;
                for (int64_t e = 0; e < blockSize; ++e) {
                    outputGm[baseOffset + e] = static_cast<T>(0.0f);
                }
            }
            continue;
        }

        // Step 1: 计算 raw norm（直接 GM 标量读）
        float norm = 0.0f;
        for (int64_t b = 0; b < numBlocks; ++b) {
            int64_t baseOffset = b * sliceCount * blockSize + sliceIdx * blockSize;
            for (int64_t e = 0; e < blockSize; ++e) {
                float val = static_cast<float>(inputGm[baseOffset + e]);
                float absVal = val < 0.0f ? -val : val;

                if (normMode == SIMT_NORM_MODE_P_POSITIVE) {
                    if (p == 2.0f) {
                        norm += val * val;
                    } else if (p == 1.0f) {
                        norm += absVal;
                    } else {
                        norm += powf(absVal, p);
                    }
                } else if (normMode == SIMT_NORM_MODE_P_ZERO) {
                    if (val != 0.0f) {
                        norm += 1.0f;
                    }
                } else if (normMode == SIMT_NORM_MODE_P_INF) {
                    if (absVal > norm) {
                        norm = absVal;
                    }
                }
            }
        }

        // Step 2: 标量变换（sqrtf/powf，线程局部变量）
        if (normMode == SIMT_NORM_MODE_P_POSITIVE && p != 1.0f) {
            if (p == 2.0f) {
                norm = sqrtf(norm);
            } else {
                float safeNorm = norm > eps ? norm : eps;
                norm = powf(safeNorm, 1.0f / p);
            }
        }

        // Step 3: 计算 scale（R-01 修复：与 SIMD 路径 ComputeScale 逻辑一致）
        float scale;
        if (norm > maxNorm) {
            float denom = norm > eps ? norm : eps;
            scale = maxNorm / denom;
        } else {
            scale = 1.0f;
        }

        // Step 4: 应用 scale，写 output（直接 GM 标量读写）
        for (int64_t b = 0; b < numBlocks; ++b) {
            int64_t baseOffset = b * sliceCount * blockSize + sliceIdx * blockSize;
            for (int64_t e = 0; e < blockSize; ++e) {
                float val = static_cast<float>(inputGm[baseOffset + e]);
                outputGm[baseOffset + e] = static_cast<T>(val * scale);
            }
        }
    }
}

// ============================================================
// RenormSimt 类：纯 SIMT 包装
// ============================================================
template <typename D_T_X>
class RenormSimt {
public:
    __aicore__ inline RenormSimt() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const RenormTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __gm__ D_T_X* inputGm_;
    __gm__ D_T_X* outputGm_;

    int64_t totalElements_ = 0;
    int64_t sliceCount_ = 0;
    int64_t blockSize_ = 0;
    int64_t numBlocks_ = 0;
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
__aicore__ inline void RenormSimt<D_T_X>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const RenormTilingData* tilingData)
{
    totalElements_ = tilingData->totalElements;
    sliceCount_ = tilingData->sliceCount;
    blockSize_ = tilingData->blockSize;
    numBlocks_ = tilingData->numBlocks;
    slicesPerCore_ = tilingData->slicesPerCore;
    p_ = tilingData->p;
    maxNorm_ = tilingData->maxNorm;
    eps_ = tilingData->eps;
    normMode_ = tilingData->normMode;

    if (totalElements_ == 0 || sliceCount_ == 0 || slicesPerCore_ == 0) {
        return;
    }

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

    inputGm_ = (__gm__ D_T_X*)x;
    outputGm_ = (__gm__ D_T_X*)y;
}

template <typename D_T_X>
__aicore__ inline void RenormSimt<D_T_X>::Process()
{
    if (slicesThisCore_ <= 0) {
        return;
    }

    Simt::VF_CALL<RenormSimtProcess<D_T_X>>(
        Simt::Dim3(SIMT_THREAD_NUM),
        inputGm_, outputGm_,
        sliceCount_, blockSize_, numBlocks_,
        startSlice_, slicesThisCore_,
        p_, maxNorm_, eps_, normMode_);
}

} // namespace NsRenorm

#endif // _RENORM_SIMT_H_
