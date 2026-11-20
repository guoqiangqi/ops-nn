/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file repeat_interleave_nc_reader.h
 * \brief 非连续视图行读取: NDDMA 多维搬运(GM->UB, dav-3510/5102/9201/9202)。
 *
 * 视图按 repeat 轴切成 (outer, K, inner); 调用方给出当前行 (o..., k) 的 GM 元素偏移 rowBase,
 * reader 只负责行内 H 维寻址: addr(rowBase, i) = rowBase + Σ innerCoord_d * tailDimStride[d]。
 * rowBase 由 kernel 通过 outer 坐标 + k*axisStride 计算, 因此 repeat 轴可在任意维。
 *
 * tiling 保证每次填充 [colStart, colStart+copyElemCount) 落在内层块边界上:
 *   最内 innerFullElemCount 个内层维被整块覆盖, 再外一层只覆盖一部分 -> 一次 NDDMA 即可表达。
 * dmaLevel=1: 填充落在最内层维内部(部分), 单层等差;
 * dmaLevel=2: 最内层维整块 + 次内层维部分;
 * dmaLevel=3: 最内两层整块 + 最外层维部分。
 *
 * 约束: stride 非负且 < 2^40; loopSize/loopDstStride < 2^20(由 xIn 缓冲容量保证);
 *       每次 DataCopy 前调用 NdDmaDci() 刷新 NDDMA DataCache。
 */

#ifndef REPEAT_INTERLEAVE_NC_READER_H
#define REPEAT_INTERLEAVE_NC_READER_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"

namespace RepeatInterleave {
using namespace AscendC;

constexpr int64_t NC_READER_MAX_DIM = 3;

template <typename T>
class NcRowReader {
public:
    __aicore__ inline NcRowReader() {}

    __aicore__ inline void Init(const AscendC::GlobalTensor<T>& xGm, int64_t tailDimNum, const int64_t* tailDimSize,
                                const int64_t* tailDimStride, int64_t dmaLevel)
    {
        xGm_ = xGm;
        tailDimNum_ = tailDimNum;
        for (int64_t i = 0; i < NC_READER_MAX_DIM; ++i) {
            tailDimSize_[i] = tailDimSize[i];
            tailDimStride_[i] = tailDimStride[i];
        }
        dmaLevel_ = dmaLevel;
    }

    /* 读取基址为 rowBase 的行 [colStart, colStart+copyElemCount) 到 dst(紧凑布局) */
    __aicore__ inline void Load(const AscendC::LocalTensor<T>& dst, int64_t rowBase, int64_t colStart,
                                int64_t copyElemCount)
    {
        if (tailDimNum_ == 0) {
            /* 每行仅 1 个元素 */
            NdDmaDci();
            static constexpr NdDmaConfig nddmaCfg = {};
            NdDmaLoopInfo<1> li{};
            li.loopSize[0] = 1;
            li.loopSrcStride[0] = 0;
            li.loopDstStride[0] = 1;
            NdDmaParams<T, 1> param{li, (T)0};
            DataCopy<T, 1, nddmaCfg>(dst, xGm_[rowBase], param);
            return;
        }

        /* innerDimProd[i] = prod_{j>i} size[j] */
        int64_t innerDimProd[NC_READER_MAX_DIM] = {1, 1, 1};
        for (int64_t i = tailDimNum_ - 2; i >= 0; --i) {
            innerDimProd[i] = innerDimProd[i + 1] * tailDimSize_[i + 1];
        }

        // dmaLevel 夹紧到 [1, tailDimNum]; partialDimIdx 是本次只覆盖一段的那一维
        int64_t effectiveLevel = dmaLevel_;
        if (effectiveLevel < 1) {
            effectiveLevel = 1;
        }
        if (effectiveLevel > tailDimNum_) {
            effectiveLevel = tailDimNum_;
        }
        const int64_t partialDimIdx = tailDimNum_ - effectiveLevel;
        // innerFullElemCount: 部分维之下所有满维的元素数; partialElemCount: 部分维覆盖的块数
        const int64_t innerFullElemCount = innerDimProd[partialDimIdx];
        const int64_t partialElemCount = copyElemCount / innerFullElemCount;

        /* 基址: 行基址(由调用方给出) + 固定维坐标 + 部分维起始坐标 */
        int64_t gmElemOffset = rowBase;
        for (int64_t i = 0; i < partialDimIdx; ++i) {
            gmElemOffset += ((colStart / innerDimProd[i]) % tailDimSize_[i]) * tailDimStride_[i];
        }
        gmElemOffset += ((colStart / innerDimProd[partialDimIdx]) % tailDimSize_[partialDimIdx]) *
                        tailDimStride_[partialDimIdx];

        // 按层数生成 1/2/3 层 NDDMA 描述符: 满维整块(dst 步长逐层递增) + 部分维
        NdDmaDci();
        static constexpr NdDmaConfig nddmaCfg = {};
        if (effectiveLevel == 1) {
            NdDmaLoopInfo<1> li{};
            li.loopSize[0] = static_cast<uint32_t>(partialElemCount);
            li.loopSrcStride[0] = static_cast<uint64_t>(tailDimStride_[partialDimIdx]);
            li.loopDstStride[0] = 1;
            NdDmaParams<T, 1> param{li, (T)0};
            DataCopy<T, 1, nddmaCfg>(dst, xGm_[gmElemOffset], param);
        } else if (effectiveLevel == 2) {
            NdDmaLoopInfo<2> li{};
            li.loopSize[0] = static_cast<uint32_t>(tailDimSize_[tailDimNum_ - 1]);
            li.loopSrcStride[0] = static_cast<uint64_t>(tailDimStride_[tailDimNum_ - 1]);
            li.loopDstStride[0] = 1;
            li.loopSize[1] = static_cast<uint32_t>(partialElemCount);
            li.loopSrcStride[1] = static_cast<uint64_t>(tailDimStride_[partialDimIdx]);
            li.loopDstStride[1] = static_cast<uint32_t>(tailDimSize_[tailDimNum_ - 1]);
            NdDmaParams<T, 2> param{li, (T)0};
            DataCopy<T, 2, nddmaCfg>(dst, xGm_[gmElemOffset], param);
        } else {
            NdDmaLoopInfo<3> li{};
            li.loopSize[0] = static_cast<uint32_t>(tailDimSize_[tailDimNum_ - 1]);
            li.loopSrcStride[0] = static_cast<uint64_t>(tailDimStride_[tailDimNum_ - 1]);
            li.loopDstStride[0] = 1;
            li.loopSize[1] = static_cast<uint32_t>(tailDimSize_[tailDimNum_ - 2]);
            li.loopSrcStride[1] = static_cast<uint64_t>(tailDimStride_[tailDimNum_ - 2]);
            li.loopDstStride[1] = static_cast<uint32_t>(tailDimSize_[tailDimNum_ - 1]);
            li.loopSize[2] = static_cast<uint32_t>(partialElemCount);
            li.loopSrcStride[2] = static_cast<uint64_t>(tailDimStride_[partialDimIdx]);
            li.loopDstStride[2] = static_cast<uint32_t>(tailDimSize_[tailDimNum_ - 1] * tailDimSize_[tailDimNum_ - 2]);
            NdDmaParams<T, 3> param{li, (T)0};
            DataCopy<T, 3, nddmaCfg>(dst, xGm_[gmElemOffset], param);
        }
    }

private:
    AscendC::GlobalTensor<T> xGm_;
    int64_t tailDimNum_{0};
    int64_t tailDimSize_[NC_READER_MAX_DIM] = {0, 0, 0};
    int64_t tailDimStride_[NC_READER_MAX_DIM] = {0, 0, 0};
    int64_t dmaLevel_{1};
};
} // namespace RepeatInterleave
#endif // REPEAT_INTERLEAVE_NC_READER_H
