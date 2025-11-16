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
 * \file logsoftmax_v2.h
 * \brief LogSoftmaxV2 aicore kernel head file (UB tiled version)
 */

#ifndef LOGSOFTMAX_V2_KERNEL_H
#define LOGSOFTMAX_V2_KERNEL_H

#include <cfloat>
#include <cmath>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace LogSoftmaxV2 {

using namespace AscendC;

/*
 * 这里的 LogSoftmaxV2TilingData 结构体需要和 host 侧
 * op_host/logsoftmax_v2_tiling.h 中的定义一致：
 *
 * BEGIN_TILING_DATA_DEF(LogSoftmaxV2TilingData)
 *   TILING_DATA_FIELD_DEF(int64_t, totalSize);
 *   TILING_DATA_FIELD_DEF(int64_t, outerSize);
 *   TILING_DATA_FIELD_DEF(int64_t, axisSize);
 *   TILING_DATA_FIELD_DEF(int64_t, innerSize);
 *   TILING_DATA_FIELD_DEF(uint32_t, needCoreNum);
 *   TILING_DATA_FIELD_DEF(int32_t, axis);
 * END_TILING_DATA_DEF;
 *
 * 这里直接复用同名字段，类型保持一致即可。
 */
struct LogSoftmaxV2TilingData {
    int64_t totalSize;
    int64_t outerSize;
    int64_t axisSize;
    int64_t innerSize;
    uint32_t needCoreNum;
    int32_t axis;
};

/*
 * ND + dim 的逻辑展开：
 *
 * 假设原始 shape = [d0, d1, ..., d(k-1)]
 * 归一化轴为 axis (0 <= axis < k)，tiling 已经处理负轴。
 *
 * 定义：
 *   outerSize = ∏_{i < axis} d[i]      (axis 之前所有维度乘积，若 axis==0 则为 1)
 *   axisSize  = d[axis]                (被归一化的维度长度)
 *   innerSize = ∏_{i > axis} d[i]      (axis 之后所有维度乘积，若 axis==k-1 则为 1)
 *   totalSize = outerSize * axisSize * innerSize
 *
 * 逻辑视图是 [outerSize, axisSize, innerSize]：
 * 对每个 (outerIdx, innerIdx) 上的一条 axisSize 长度向量做：
 *   y = logsoftmax(x, axis)
 *
 * 物理 index 映射（flat 数组）：
 *   每个 "line" 由 (outerIdx, innerIdx) 唯一标识：
 *     line = outerIdx * innerSize + innerIdx
 *
 *   对于该 line 上 axis 维的第 i 个元素 (i ∈ [0, axisSize)) 的 flat index:
 *     idx = outerIdx * axisSize * innerSize + i * innerSize + innerIdx
 *         = baseOffset + i * innerSize
 *     其中 baseOffset = outerIdx * axisSize * innerSize + innerIdx
 *
 * 这样 innerSize 表示在 axis 之后的所有维度展开后的“步长”（stride）。
 */

/* UB tile 的最大 axis 片段长度。
 * 仅在单条 line 的 axis 方向上做 tile，不限制整体 axisSize。
 * 请根据实际芯片 UB 大小和 dtype 调整此值。
 */
constexpr int32_t LOGSOFTMAX_AXIS_TILE_MAX = 1024;

/* 不同 dtype 与 float 之间的转换工具 */
template <typename T>
__aicore__ inline float ToFloat(const T &v)
{
    return static_cast<float>(v);
}

template <>
__aicore__ inline float ToFloat<float>(const float &v)
{
    return v;
}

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

/* LogSoftmaxV2 的 ND 实现，使用 UB 做 tile 计算 */
template <typename T>
class LogSoftmaxV2ND {
public:
    __aicore__ inline LogSoftmaxV2ND() = default;

    __aicore__ inline void Init(GM_ADDR input,
                                GM_ADDR output,
                                GM_ADDR workspace,
                                const LogSoftmaxV2TilingData *td)
    {
        (void)workspace;
        inputGm_  = reinterpret_cast<__gm__ const T *>(input);
        outputGm_ = reinterpret_cast<__gm__ T *>(output);

        outerSize_   = td->outerSize;
        axisSize_    = td->axisSize;
        innerSize_   = td->innerSize;
        needCoreNum_ = td->needCoreNum;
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
        // UB 缓冲：存一段 axis 方向上的 x 和 exp(x - max)
        __ub__ float xUb[LOGSOFTMAX_AXIS_TILE_MAX];
        __ub__ float expUb[LOGSOFTMAX_AXIS_TILE_MAX];

        for (int64_t line = startLine; line < endLine; ++line) {
            // line -> (outerIdx, innerIdx)
            int64_t outerIdx = line / innerSize_;
            int64_t innerIdx = line % innerSize_;

            int64_t baseOffset = outerIdx * axisSize_ * innerSize_ + innerIdx;

            // 1) 全局 max：多 tile 扫描，每个 tile 在 UB 中计算局部 max
            float maxVal = -FLT_MAX;
            for (int64_t a = 0; a < axisSize_; a += LOGSOFTMAX_AXIS_TILE_MAX) {
                int64_t curTile = axisSize_ - a;
                if (curTile > LOGSOFTMAX_AXIS_TILE_MAX) {
                    curTile = LOGSOFTMAX_AXIS_TILE_MAX;
                }

                // 将本 tile 的元素搬到 UB（按 stride innerSize_ 采样）
                for (int64_t i = 0; i < curTile; ++i) {
                    int64_t idx = baseOffset + (a + i) * innerSize_;
                    xUb[i] = ToFloat<T>(inputGm_[idx]);
                }

                // UB 内计算 tile 最大值
                float tileMax = xUb[0];
                for (int64_t i = 1; i < curTile; ++i) {
                    if (xUb[i] > tileMax) {
                        tileMax = xUb[i];
                    }
                }
                if (tileMax > maxVal) {
                    maxVal = tileMax;
                }
            }

            // 2) 计算 S = sum(exp(x - maxVal))
            float sumVal = 0.0f;
            for (int64_t a = 0; a < axisSize_; a += LOGSOFTMAX_AXIS_TILE_MAX) {
                int64_t curTile = axisSize_ - a;
                if (curTile > LOGSOFTMAX_AXIS_TILE_MAX) {
                    curTile = LOGSOFTMAX_AXIS_TILE_MAX;
                }

                // 重新搬 tile 到 UB，计算 exp(x - maxVal)
                for (int64_t i = 0; i < curTile; ++i) {
                    int64_t idx = baseOffset + (a + i) * innerSize_;
                    float v = ToFloat<T>(inputGm_[idx]);
                    float t = v - maxVal;
                    // 这里可以替换成芯片的 vexp 向量指令
                    expUb[i] = expf(t);
                }

                // 归约求和
                float tileSum = 0.0f;
                for (int64_t i = 0; i < curTile; ++i) {
                    tileSum += expUb[i];
                }
                sumVal += tileSum;
            }

            // 防止 log(0)，保持数值稳定
            if (sumVal <= 0.0f) {
                sumVal = 1.0f;
            }
            // 这里可以替换成芯片的 vln/log 向量指令
            float logS = logf(sumVal);

            // 3) 计算输出 y = x - maxVal - logS 并写回 GM
            for (int64_t a = 0; a < axisSize_; a += LOGSOFTMAX_AXIS_TILE_MAX) {
                int64_t curTile = axisSize_ - a;
                if (curTile > LOGSOFTMAX_AXIS_TILE_MAX) {
                    curTile = LOGSOFTMAX_AXIS_TILE_MAX;
                }

                // 搬本 tile 的 x 到 UB，计算 y，再写回 GM
                for (int64_t i = 0; i < curTile; ++i) {
                    int64_t idx = baseOffset + (a + i) * innerSize_;
                    float v = ToFloat<T>(inputGm_[idx]);
                    float yv = v - maxVal - logS;
                    outputGm_[idx] = FromFloat<T>(yv);
                }
            }
        }
    }

private:
    __gm__ const T *inputGm_ {nullptr};
    __gm__ T *outputGm_ {nullptr};

    int64_t outerSize_ {0};
    int64_t axisSize_ {0};
    int64_t innerSize_ {0};
    uint32_t needCoreNum_ {1};
    int32_t blockIdx_ {0};
};

} // namespace LogSoftmaxV2

#endif // LOGSOFTMAX_V2_KERNEL_H
