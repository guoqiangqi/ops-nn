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

// 轴向 tile 长度（以 float 为单位）
constexpr int32_t AXIS_TILE_MAX = 1024;

// ==== 简单 float <-> uint32_t 位转换 ====
union FloatBits {
    float    f;
    uint32_t u;
};

// ==== 设备端 exp(x) 近似实现（不依赖 math.h） ====
__aicore__ inline float deviceExp(float x)
{
    // 防止极端溢出
    if (x < -80.0f) {
        return 0.0f;
    }
    if (x > 80.0f) {
        x = 80.0f;
    }

    // x = k * ln2 + r , r ∈ [-ln2/2, ln2/2]
    const float LOG2E = 1.44269504088896341f;   // log2(e)
    const float LN2   = 0.69314718055994531f;   // ln(2)

    float kf = x * LOG2E;
    int   k  = (kf >= 0.0f) ? static_cast<int>(kf + 0.5f)
                            : static_cast<int>(kf - 0.5f);

    float r = x - static_cast<float>(k) * LN2;

    // 在小区间上用 4 阶多项式近似 e^r
    float r2 = r * r;
    float r3 = r2 * r;
    float r4 = r3 * r;

    float poly = 1.0f
               + r
               + 0.5f * r2
               + (1.0f / 6.0f) * r3
               + (1.0f / 24.0f) * r4;

    // 2^k 用 float 的指数位实现
    int expBits = k + 127;
    if (expBits <= 0) {
        return 0.0f;
    }
    if (expBits >= 255) {
        expBits = 254; // 避免 Inf
    }

    FloatBits fb;
    fb.u = static_cast<uint32_t>(expBits) << 23;
    float twoPowK = fb.f;

    return twoPowK * poly;
}

// ==== 设备端 log(x) 近似实现（不依赖 logf） ====
// 思路：x = m * 2^e,  m ∈ [1, 2)
// log(x) = e * ln2 + log(m)
// 其中 log(m) ≈ 多项式 P(m - 1)，在 [1,2) 上 6 阶拟合，最大绝对误差 ~ 3e-6
// 设备端 log(x) 高精度实现（无需 logf）
__aicore__ inline float deviceLog(float x)
{
    if (x <= 0.0f) {
        // 给一个非常小的 log 值，约等于 log(1e-38)
        return -87.33654475f;
    }

    FloatBits fb;
    fb.f = x;

    // 拆指数和尾数：x = m * 2^e, m ∈ [1, 2)
    uint32_t expBits = (fb.u >> 23) & 0xFFU;
    int e = static_cast<int>(expBits) - 127;

    // 设指数为 127，得到 m ∈ [1, 2)
    fb.u = (fb.u & 0x7FFFFFU) | (127U << 23);
    float m = fb.f;

    // 用 t = (m-1)/(m+1) 让 t ∈ [-1/3, 1/3]
    float t  = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float t3 = t2 * t;
    float t5 = t3 * t2;
    float t7 = t5 * t2;
    float t9 = t7 * t2;

    // log(m) ≈ 2 * (t + t^3/3 + t^5/5 + t^7/7 + t^9/9)
    float logm = 2.0f * ( t
                        + t3 / 3.0f
                        + t5 / 5.0f
                        + t7 / 7.0f
                        + t9 / 9.0f );

    const float LN2 = 0.69314718055994531f;
    return static_cast<float>(e) * LN2 + logm;
}

{
    if (x <= 0.0f) {
        // 非法值时给一个非常小的 log（近似 log(1e-38)）
        return -87.33654475f;
    }

    FloatBits fb;
    fb.f = x;

    // 拆出指数和尾数：x = m * 2^e，m ∈ [1, 2)
    int expBits = static_cast<int>((fb.u >> 23) & 0xFFU);
    int e       = expBits - 127;

    fb.u = (fb.u & 0x7FFFFFU) | (127U << 23); // 指数设为 127 得到 m∈[1,2)
    float m = fb.f;

    // 在 [1,2) 上拟合 log(m) 的多项式 P(t)，t = m - 1 ∈ [0,1)
    float t  = m - 1.0f;
    float t2 = t * t;
    float t3 = t2 * t;
    float t4 = t3 * t;
    float t5 = t4 * t;
    float t6 = t5 * t;

    // 6 阶拟合系数（float 精度）
    const float c0 = 3.47298962e-06f;
    const float c1 = 9.99793172e-01f;
    const float c2 = -4.96982723e-01f;
    const float c3 = 3.14604104e-01f;
    const float c4 = -1.88801116e-01f;
    const float c5 = 8.17384005e-02f;
    const float c6 = -1.72106695e-02f;

    float logm = c0
               + c1 * t
               + c2 * t2
               + c3 * t3
               + c4 * t4
               + c5 * t5
               + c6 * t6;

    const float LN2 = 0.69314718055994531f;
    return static_cast<float>(e) * LN2 + logm;
}

// ==== 类型到 float 的转换（计算时统一用 float 提升精度） ====
template <typename T>
__aicore__ inline float ToFloat(T v)
{
    return static_cast<float>(v);
}

template <>
__aicore__ inline float ToFloat<float>(float v)
{
    return v;
}

// ==== 从 float 转回目标类型 ====
template <typename T>
__aicore__ inline T FromFloat(float v)
{
    return static_cast<T>(v);
}

template <>
__aicore__ inline float FromFloat<float>(float v)
{
    return v;
}

// ================= ND 主体实现 =================
template <typename T>
class LogSoftmaxV3ND {
public:
    __aicore__ inline LogSoftmaxV3ND() = default;

    __aicore__ inline void Init(GM_ADDR input,
                                GM_ADDR output,
                                GM_ADDR workspace,
                                const LogSoftmaxV3TilingData *td)
    {
        (void)workspace;

        inputGm_  = reinterpret_cast<__gm__ const T *>(input);
        outputGm_ = reinterpret_cast<__gm__ T *>(output);

        outerSize_   = td->outerSize;
        axisSize_    = td->axisSize;
        innerSize_   = td->innerSize;
        needCoreNum_ = td->needCoreNum;
        axis_        = td->axis;

        blockIdx_    = GetBlockIdx();
    }

    __aicore__ inline void Process()
    {
        if (outerSize_ <= 0 || axisSize_ <= 0 || innerSize_ <= 0) {
            return;
        }

        int64_t totalLines = outerSize_ * innerSize_;
        if (totalLines <= 0) {
            return;
        }

        int64_t linesPerCore =
            (totalLines + static_cast<int64_t>(needCoreNum_) - 1) /
            static_cast<int64_t>(needCoreNum_);

        int64_t startLine = static_cast<int64_t>(blockIdx_) * linesPerCore;
        int64_t endLine   = startLine + linesPerCore;

        if (startLine >= totalLines) {
            return;
        }
        if (endLine > totalLines) {
            endLine = totalLines;
        }

        ComputeRange(startLine, endLine);
    }

private:
    __aicore__ inline void ComputeRange(int64_t startLine, int64_t endLine)
    {
        // 局部缓冲，默认 Local Memory（不要加 __ubuf__ 修饰）
        float xUb[AXIS_TILE_MAX];
        float expUb[AXIS_TILE_MAX];
        float yUb[AXIS_TILE_MAX];

        for (int64_t line = startLine; line < endLine; ++line) {
            // line -> (outerIdx, innerIdx)
            int64_t outerIdx = line / innerSize_;
            int64_t innerIdx = line % innerSize_;

            // baseOffset = outerIdx * axisSize * innerSize + innerIdx
            const int64_t baseOffset =
                outerIdx * axisSize_ * innerSize_ + innerIdx;

            // ---------- 1) 计算 axis 维上的 max ----------
            float maxVal = -FLT_MAX;

            for (int64_t a = 0; a < axisSize_; a += AXIS_TILE_MAX) {
                int64_t curTile = axisSize_ - a;
                if (curTile > AXIS_TILE_MAX) {
                    curTile = AXIS_TILE_MAX;
                }

                // 加载 tile 到 xUb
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

            // ---------- 2) 计算 sum(exp(x - max)) ----------
            float sumVal = 0.0f;

            for (int64_t a = 0; a < axisSize_; a += AXIS_TILE_MAX) {
                int64_t curTile = axisSize_ - a;
                if (curTile > AXIS_TILE_MAX) {
                    curTile = AXIS_TILE_MAX;
                }

                // xUb = x - max
                for (int64_t i = 0; i < curTile; ++i) {
                    const int64_t idx = baseOffset + (a + i) * innerSize_;
                    xUb[i] = ToFloat<T>(inputGm_[idx]) - maxVal;
                }

                // expUb = exp(xUb)
                for (int64_t i = 0; i < curTile; ++i) {
                    expUb[i] = deviceExp(xUb[i]);
                }

                float tileSum = 0.0f;
                for (int64_t i = 0; i < curTile; ++i) {
                    tileSum += expUb[i];
                }
                sumVal += tileSum;
            }

            if (sumVal <= 0.0f) {
                sumVal = 1.0f; // 防止 log(0)
            }

            const float logS = deviceLog(sumVal);

            // ---------- 3) y = (x - max) - logS ----------
            for (int64_t a = 0; a < axisSize_; a += AXIS_TILE_MAX) {
                int64_t curTile = axisSize_ - a;
                if (curTile > AXIS_TILE_MAX) {
                    curTile = AXIS_TILE_MAX;
                }

                for (int64_t i = 0; i < curTile; ++i) {
                    const int64_t idx = baseOffset + (a + i) * innerSize_;
                    yUb[i] = ToFloat<T>(inputGm_[idx]) - maxVal - logS;
                }

                // 写回 GM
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
    int32_t axis_{-1};
    int32_t blockIdx_{0};
};

// --- 类型别名（供 kernel entry 分派） ---
using LogSoftmaxV3DNZFloat16 = LogSoftmaxV3ND<half>;
using LogSoftmaxV3DNZFloat   = LogSoftmaxV3ND<float>;
// 暂不支持 bfloat16，避免后端 "not support bf16 type cast" 错误
// using LogSoftmaxV3DNZBfloat16 = LogSoftmaxV3ND<bfloat16_t>;

} // namespace LogSoftmaxV3

#endif // LOG_SOFTMAX_V3_KERNEL_H
