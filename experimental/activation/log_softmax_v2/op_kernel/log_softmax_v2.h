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
 * \file log_softmax_v2.h
 * \brief LogSoftmaxV2 aicore kernel head file (vectorized UB version)
 */

#ifndef LOG_SOFTMAX_V2_KERNEL_H
#define LOG_SOFTMAX_V2_KERNEL_H

#include <cstdint>
#include <cfloat>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "log_softmax_v2_tiling_data.h"

namespace LogSoftmaxV2 {

using namespace AscendC;

/*
 * 约定：当前矢量化实现只支持基于 **最后一维** 做 log_softmax，
 * 对应 Python 里的 dim = -1。
 *
 * 你的 JSON 中 attrs 配置为：
 *   "attrs": [{"name": "axes", "dtype": "listint", "value": [-1]}]
 * 所以这里假定 innerSize == 1，逻辑上视为：
 *
 *   shape = [outerSize, axisSize]
 *
 * 每个 “line” 长度为 axisSize，在 last 轴上做 log_softmax：
 *
 *   y[i] = x[i] - max(x) - log( sum_j exp(x[j] - max(x)) )
 */

/* UB axis 方向 tile 的最大长度（元素数） */
constexpr int32_t LOGSOFTMAX_AXIS_TILE_MAX = 1024;

/*
 * 通用的 ND(last-axis) LogSoftmax，实现使用 AscendC 高阶数学 API：
 *   - GM ↔ UB：DataCopy
 *   - exp：Exp<float, 15, true>(...)
 *   - log：Log<float>(...)
 *
 * 模板实参 T = half / float / bfloat16
 */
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

        // 记录 tiling 信息
        tiling_ = *td;

        outerSize_   = tiling_.outerSize;
        axisSize_    = tiling_.axisSize;
        innerSize_   = tiling_.innerSize;    // 这里假定 == 1（axis == last dim）
        needCoreNum_ = tiling_.needCoreNum;

        // 只支持 innerSize == 1 的矢量化实现（last-dim）
        // 若后续要支持任意 axis，可在 host 侧折叠/转置后在这里复用相同实现
        if (innerSize_ != 1) {
            // 简单兜底，防止 innerSize 异常；实际可改为返回或断言
            innerSize_ = 1;
        }

        // 当前 block index
        blockIdx_ = GetBlockIdx();

        // 绑定 GM tensor（总长度 = totalSize）
        int64_t totalSize = tiling_.totalSize;
        inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(input), totalSize);
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(output), totalSize);

        // 按 axis 方向做 tile，tile 长度不超过 LOGSOFTMAX_AXIS_TILE_MAX
        axisTileSize_ = static_cast<int32_t>(axisSize_);
        if (axisTileSize_ > LOGSOFTMAX_AXIS_TILE_MAX) {
            axisTileSize_ = LOGSOFTMAX_AXIS_TILE_MAX;
        }
        if (axisTileSize_ <= 0) {
            axisTileSize_ = 1;
        }

        // 初始化 pipeline & 队列/缓冲
        pipe_.Init();

        // 输入/输出队列：存放 T 类型（half/float/bfloat16）
        pipe_.InitBuffer(inQueue_, 1, static_cast<uint32_t>(axisTileSize_ * sizeof(T)));
        pipe_.InitBuffer(outQueue_, 1, static_cast<uint32_t>(axisTileSize_ * sizeof(T)));

        // 计算队列：存放 float 类型，用于：
        //   - tile 内 exp(x - max) 计算
        //   - 单元素 sum / log 计算
        pipe_.InitBuffer(tmpQueue_, 1, static_cast<uint32_t>(axisTileSize_ * sizeof(float)));
    }

    __aicore__ inline void Process()
    {
        if (outerSize_ <= 0 || axisSize_ <= 0) {
            return;
        }

        // totalLines = outerSize * innerSize（这里 innerSize == 1）
        int64_t totalLines = outerSize_ * innerSize_;
        if (totalLines <= 0) {
            return;
        }

        // 简单均匀划分行到多个 AICore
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

        for (int64_t line = startLine; line < endLine; ++line) {
            ComputeOneLine(line);
        }
    }

private:
    /*
     * 对单条 “line” 做 log_softmax：
     *
     *   输入：x[line, 0..axisSize-1]
     *   输出：y[line, 0..axisSize-1]
     *
     * 假定 axis == last 维，因此该条 line 对应 GM 中一段连续的 axisSize 个元素。
     *
     * 三个 pass：
     *   1) 计算 maxVal = max_i x[i]
     *   2) 计算 sumVal = sum_i exp(x[i] - maxVal)
     *   3) 计算 y[i] = x[i] - maxVal - log(sumVal)
     *
     * heavy 的 exp/log 都通过 AscendC 高阶数学 API 做矢量化。
     */
    __aicore__ inline void ComputeOneLine(int64_t line)
    {
        // 该 line 在 GM 中的起始下标（单位：元素）
        const int64_t baseOffset = line * axisSize_;

        // ------------------ Pass 1: 求 max(x) ------------------
        float maxVal = -FLT_MAX;

        for (int64_t a = 0; a < axisSize_; a += axisTileSize_) {
            int32_t curTile = static_cast<int32_t>(axisSize_ - a);
            if (curTile > axisTileSize_) {
                curTile = axisTileSize_;
            }

            // 从 GM 搬一段 tile 到 UB（T 类型）
            LocalTensor<T> xLocal = inQueue_.AllocTensor<T>();
            DataCopy(xLocal, inputGm_[baseOffset + a], curTile);

            // 在 UB 中做标量 reduce max（数据已经在本地，开销很小）
            for (int32_t i = 0; i < curTile; ++i) {
                float v = static_cast<float>(xLocal.GetValue(i));
                if (v > maxVal) {
                    maxVal = v;
                }
            }

            inQueue_.FreeTensor(xLocal);
        }

        // 如果全是 -inf，则直接返回（输出无意义）
        if (maxVal == -FLT_MAX) {
            return;
        }

        // ------------------ Pass 2: 求 sum(exp(x - maxVal)) ------------------
        float sumVal = 0.0f;

        for (int64_t a = 0; a < axisSize_; a += axisTileSize_) {
            int32_t curTile = static_cast<int32_t>(axisSize_ - a);
            if (curTile > axisTileSize_) {
                curTile = axisTileSize_;
            }

            // GM → UB（T）
            LocalTensor<T> xLocal = inQueue_.AllocTensor<T>();
            DataCopy(xLocal, inputGm_[baseOffset + a], curTile);

            // UB 中将 T 转 float，顺便减去 maxVal，结果暂存到 float buffer
            LocalTensor<float> expLocal = tmpQueue_.AllocTensor<float>();
            for (int32_t i = 0; i < curTile; ++i) {
                float v = static_cast<float>(xLocal.GetValue(i));
                float t = v - maxVal;
                expLocal.SetValue(i, t);
            }

            // 使用 AscendC Exp 高阶 API 进行向量化 exp 计算：
            //   expLocal[i] = exp( expLocal[i] )
            //
            // 这里使用 isReuseSource = true，表示允许就地更新。
            Exp<float, 15, true>(expLocal, expLocal, static_cast<uint32_t>(curTile));

            // tile 内做标量 reduce sum（数据已经是本地 float）
            float tileSum = 0.0f;
            for (int32_t i = 0; i < curTile; ++i) {
                tileSum += expLocal.GetValue(i);
            }
            sumVal += tileSum;

            tmpQueue_.FreeTensor(expLocal);
            inQueue_.FreeTensor(xLocal);
        }

        if (sumVal <= 0.0f) {
            // 防止 log(0)，保证数值稳定
            sumVal = 1.0f;
        }

        // 使用 AscendC Log 高阶 API 计算 log(sumVal)：
        float logS = 0.0f;
        {
            LocalTensor<float> sumLocal = tmpQueue_.AllocTensor<float>();
            sumLocal.SetValue(0, sumVal);
            // dst = log(src)
            Log(sumLocal, sumLocal, 1U);
            logS = sumLocal.GetValue(0);
            tmpQueue_.FreeTensor(sumLocal);
        }

        // ------------------ Pass 3: 计算输出 y = x - maxVal - logS ------------------
        for (int64_t a = 0; a < axisSize_; a += axisTileSize_) {
            int32_t curTile = static_cast<int32_t>(axisSize_ - a);
            if (curTile > axisTileSize_) {
                curTile = axisTileSize_;
            }

            // GM → UB（输入）
            LocalTensor<T> xLocal = inQueue_.AllocTensor<T>();
            DataCopy(xLocal, inputGm_[baseOffset + a], curTile);

            // 计算 y = x - maxVal - logS（在 UB 内用 float 中间变量）
            LocalTensor<T> yLocal = outQueue_.AllocTensor<T>();
            for (int32_t i = 0; i < curTile; ++i) {
                float xVal = static_cast<float>(xLocal.GetValue(i));
                float yVal = xVal - maxVal - logS;
                yLocal.SetValue(i, static_cast<T>(yVal));
            }

            // UB → GM（输出）
            DataCopy(outputGm_[baseOffset + a], yLocal, curTile);

            outQueue_.FreeTensor(yLocal);
            inQueue_.FreeTensor(xLocal);
        }
    }

private:
    // pipeline & buffer/queue
    TPipe pipe_;
    TQue<TPosition::VECIN, 1>   inQueue_;
    TQue<TPosition::VECOUT, 1>  outQueue_;
    TQue<TPosition::VECCALC, 1> tmpQueue_;

    GlobalTensor<T> inputGm_;
    GlobalTensor<T> outputGm_;

    LogSoftmaxV2TilingData tiling_{};

    int64_t outerSize_{0};
    int64_t axisSize_{0};
    int64_t innerSize_{0};
    uint32_t needCoreNum_{1};
    int32_t blockIdx_{0};

    int32_t axisTileSize_{LOGSOFTMAX_AXIS_TILE_MAX};
};

/*
 * 三种 dtype 的别名，与你在 log_softmax_v2.cpp 里使用的类名保持一致
 */
using LogSoftmaxV2DNZFloat16   = LogSoftmaxV2ND<half>;
using LogSoftmaxV2DNZFloat     = LogSoftmaxV2ND<float>;
// using LogSoftmaxV2DNZBfloat16  = LogSoftmaxV2ND<bfloat16_t>;

} // namespace LogSoftmaxV2

#endif // LOG_SOFTMAX_V2_KERNEL_H
