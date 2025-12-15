/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied, including but not limited to non-infringement, merchantability,
 * or fitness for a particular purpose.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_v3.h
 * \brief LogSoftmaxV3 aicore kernel head file (vectorized ND version)
 */
#ifndef LOG_SOFTMAX_V3_KERNEL_H
#define LOG_SOFTMAX_V3_KERNEL_H

#include <cfloat>
#include <cstdint>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "log_softmax_v3_tiling_data.h"
#include "log_softmax_v3_tiling_key.h"

namespace LogSoftmaxV3 {
using namespace AscendC;

constexpr int32_t AXIS_TILE_MAX = 1024;

union FloatBits {
    float    f;
    uint32_t u;
};

__aicore__ inline float deviceExp(float x)
{
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) x = 80.0f;

    const float LOG2E = 1.44269504088896341f;
    const float LN2   = 0.69314718055994531f;

    float kf = x * LOG2E;
    int   k  = (kf >= 0.0f) ? static_cast<int>(kf + 0.5f)
                            : static_cast<int>(kf - 0.5f);
    float r = x - static_cast<float>(k) * LN2;

    float r2 = r * r;
    float r3 = r2 * r;
    float r4 = r3 * r;
    float r5 = r4 * r;
    float r6 = r5 * r;
    float r7 = r6 * r;

    float poly = 1.0f
               + r
               + 0.5f          * r2
               + (1.0f/6.0f)   * r3
               + (1.0f/24.0f)  * r4
               + (1.0f/120.0f) * r5
               + (1.0f/720.0f) * r6
               + (1.0f/5040.0f)* r7;

    int expBits = k + 127;
    if (expBits <= 0) return 0.0f;
    if (expBits >= 255) expBits = 254;

    FloatBits fb;
    fb.u = static_cast<uint32_t>(expBits) << 23;
    return fb.f * poly;
}

__aicore__ inline float deviceLog(float x)
{
    if (x <= 0.0f) return -87.33654475f;

    FloatBits fb; fb.f = x;
    int expBits = static_cast<int>((fb.u >> 23) & 0xFFU);
    int e       = expBits - 127;

    fb.u = (fb.u & 0x7FFFFFU) | (127U << 23);
    float m = fb.f;

    float t  = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float t3 = t2 * t;
    float t5 = t3 * t2;
    float t7 = t5 * t2;
    float t9 = t7 * t2;

    float logm = 2.0f * (t
                       + (1.0f/3.0f) * t3
                       + (1.0f/5.0f) * t5
                       + (1.0f/7.0f) * t7
                       + (1.0f/9.0f) * t9);

    const float LN2 = 0.69314718055994531f;
    return static_cast<float>(e) * LN2 + logm;
}

template <typename T>
__aicore__ inline float ToFloat(T v) { return static_cast<float>(v); }

template <>
__aicore__ inline float ToFloat<float>(float v) { return v; }

template <typename T>
__aicore__ inline T FromFloat(float v) { return static_cast<T>(v); }

template <>
__aicore__ inline float FromFloat<float>(float v) { return v; }

template <typename T>
class LogSoftmaxV3ND {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, GM_ADDR workspace,
                               const LogSoftmaxV3TilingData *td)
    {
        (void)workspace;
        inputGm_  = reinterpret_cast<__gm__ const T *>(input);
        outputGm_ = reinterpret_cast<__gm__ T *>(output);

        outerSize_   = td->outerSize;
        axisSize_    = td->axisSize;
        innerSize_   = td->innerSize;

        // ✅ 这些字段现在会被真正用于分块
        needCoreNum_ = td->needCoreNum;
        axis_        = td->axis;

        blockIdx_    = static_cast<uint32_t>(GetBlockIdx());
    }

    __aicore__ inline void Process()
    {
        if (outerSize_ <= 0 || axisSize_ <= 0 || innerSize_ <= 0) return;

        int64_t totalLines = outerSize_ * innerSize_;
        if (totalLines <= 0) return;

        // ✅ 按 tiling 的 needCoreNum_ 分块（与 SetBlockDim 保持一致）
        uint32_t blocks = needCoreNum_;
        if (blocks == 0) blocks = 1;

        // （可选）防御：如果运行时返回了合法 blockNum，就以运行时为准
        uint32_t rtBlocks = static_cast<uint32_t>(GetBlockNum());
        if (rtBlocks != 0) blocks = rtBlocks;

        int64_t linesPerBlock =
            (totalLines + static_cast<int64_t>(blocks) - 1) / static_cast<int64_t>(blocks);

        int64_t startLine = static_cast<int64_t>(blockIdx_) * linesPerBlock;
        int64_t endLine   = startLine + linesPerBlock;

        if (startLine >= totalLines) return;
        if (endLine > totalLines) endLine = totalLines;

        ComputeRange(startLine, endLine);
    }

private:
    __aicore__ inline void ComputeRange(int64_t startLine, int64_t endLine)
    {
        float xUb[AXIS_TILE_MAX];
        float expUb[AXIS_TILE_MAX];
        float yUb[AXIS_TILE_MAX];

        for (int64_t line = startLine; line < endLine; ++line) {
            int64_t outerIdx = line / innerSize_;
            int64_t innerIdx = line % innerSize_;

            const int64_t baseOffset =
                outerIdx * axisSize_ * innerSize_ + innerIdx;

            float maxVal = -FLT_MAX;

            for (int64_t a = 0; a < axisSize_; a += AXIS_TILE_MAX) {
                int64_t curTile = axisSize_ - a;
                if (curTile > AXIS_TILE_MAX) curTile = AXIS_TILE_MAX;

                for (int64_t i = 0; i < curTile; ++i) {
                    const int64_t idx = baseOffset + (a + i) * innerSize_;
                    xUb[i] = ToFloat<T>(inputGm_[idx]);
                }

                float tileMax = xUb[0];
                for (int64_t i = 1; i < curTile; ++i) {
                    tileMax = (xUb[i] > tileMax) ? xUb[i] : tileMax;
                }
                maxVal = (tileMax > maxVal) ? tileMax : maxVal;
            }

            float sumVal = 0.0f;
            for (int64_t a = 0; a < axisSize_; a += AXIS_TILE_MAX) {
                int64_t curTile = axisSize_ - a;
                if (curTile > AXIS_TILE_MAX) curTile = AXIS_TILE_MAX;

                for (int64_t i = 0; i < curTile; ++i) {
                    const int64_t idx = baseOffset + (a + i) * innerSize_;
                    xUb[i] = ToFloat<T>(inputGm_[idx]) - maxVal;
                }
                for (int64_t i = 0; i < curTile; ++i) {
                    expUb[i] = deviceExp(xUb[i]);
                    sumVal += expUb[i];
                }
            }

            if (sumVal <= 0.0f) sumVal = 1.0f;
            const float logS = deviceLog(sumVal);

            for (int64_t a = 0; a < axisSize_; a += AXIS_TILE_MAX) {
                int64_t curTile = axisSize_ - a;
                if (curTile > AXIS_TILE_MAX) curTile = AXIS_TILE_MAX;

                for (int64_t i = 0; i < curTile; ++i) {
                    const int64_t idx = baseOffset + (a + i) * innerSize_;
                    yUb[i] = ToFloat<T>(inputGm_[idx]) - maxVal - logS;
                }
                for (int64_t i = 0; i < curTile; ++i) {
                    const int64_t idx = baseOffset + (a + i) * innerSize_;
                    outputGm_[idx] = FromFloat<T>(yUb[i]);
                }
            }
        }
    }

private:
    __gm__ const T *inputGm_{nullptr};
    __gm__ T *outputGm_{nullptr};

    int64_t outerSize_{0};
    int64_t axisSize_{0};
    int64_t innerSize_{0};

    uint32_t needCoreNum_{1};
    int32_t  axis_{-1};

    uint32_t blockIdx_{0};
};

using LogSoftmaxV3ND_F16 = LogSoftmaxV3ND<half>;
using LogSoftmaxV3ND_F32 = LogSoftmaxV3ND<float>;

} // namespace LogSoftmaxV3
#endif
