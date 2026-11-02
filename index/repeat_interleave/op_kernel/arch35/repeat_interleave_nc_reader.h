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
 * \brief 非连续视图行读取: NDDMA 多维搬运(GM->UB, dav-3510/5102)。
 *
 * 视图形状抽象为 (D, A, B, C) 补齐, repeat 轴固定 dim0。
 * 行内地址: addr(d, i) = d*strideD + a*strideA + b*strideB + c*strideC。
 *
 * tiling 保证每次填充 [c0, c0+count) 落在内层块边界上:
 *   最内 fullProd 个内层维被整块覆盖, 再外一层只覆盖一部分 -> 一次 NDDMA 即可表达。
 * level=1: 填充落在最内层维内部(部分), 单层等差;
 * level=2: 最内层维整块 + 次内层维部分;
 * level=3: 最内两层整块 + 最外层维部分。
 *
 * 约束: stride 非负且 < 2^40; loopSize/loopDstStride < 2^20(由 ubFactor 上界保证);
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

    __aicore__ inline void Init(const AscendC::GlobalTensor<T>& xGm, int64_t strideD, int64_t keptNum,
                                const int64_t* keptSize, const int64_t* keptStride, int64_t level)
    {
        xGm_ = xGm;
        strideD_ = strideD;
        keptNum_ = keptNum;
        for (int64_t i = 0; i < NC_READER_MAX_DIM; ++i) {
            size_[i] = keptSize[i];
            stride_[i] = keptStride[i];
        }
        level_ = level;
    }

    /* 读取第 d 行 [c0, c0+count) 到 dst(紧凑布局) */
    __aicore__ inline void Load(const AscendC::LocalTensor<T>& dst, int64_t d, int64_t c0, int64_t count)
    {
        if (keptNum_ == 0) {
            /* 每行仅 1 个元素 */
            NdDmaDci();
            static constexpr NdDmaConfig nddmaCfg = {};
            NdDmaLoopInfo<1> li{};
            li.loopSize[0] = 1;
            li.loopSrcStride[0] = 0;
            li.loopDstStride[0] = 1;
            NdDmaParams<T, 1> param{li, (T)0};
            DataCopy<T, 1, nddmaCfg>(dst, xGm_[d * strideD_], param);
            return;
        }

        /* suffix[i] = prod_{j>i} size[j] */
        int64_t suffix[NC_READER_MAX_DIM] = {1, 1, 1};
        for (int64_t i = keptNum_ - 2; i >= 0; --i) {
            suffix[i] = suffix[i + 1] * size_[i + 1];
        }

        int64_t k = level_;
        if (k < 1) {
            k = 1;
        }
        if (k > keptNum_) {
            k = keptNum_;
        }
        const int64_t partialDim = keptNum_ - k;
        const int64_t fullProd = suffix[partialDim];
        const int64_t partExtent = count / fullProd;

        /* 基址: 行偏移 + 固定维坐标 + 部分维起始坐标 */
        int64_t gmBase = d * strideD_;
        for (int64_t i = 0; i < partialDim; ++i) {
            gmBase += ((c0 / suffix[i]) % size_[i]) * stride_[i];
        }
        gmBase += ((c0 / suffix[partialDim]) % size_[partialDim]) * stride_[partialDim];

        NdDmaDci();
        static constexpr NdDmaConfig nddmaCfg = {};
        if (k == 1) {
            NdDmaLoopInfo<1> li{};
            li.loopSize[0] = static_cast<uint32_t>(partExtent);
            li.loopSrcStride[0] = static_cast<uint64_t>(stride_[partialDim]);
            li.loopDstStride[0] = 1;
            NdDmaParams<T, 1> param{li, (T)0};
            DataCopy<T, 1, nddmaCfg>(dst, xGm_[gmBase], param);
        } else if (k == 2) {
            NdDmaLoopInfo<2> li{};
            li.loopSize[0] = static_cast<uint32_t>(size_[keptNum_ - 1]);
            li.loopSrcStride[0] = static_cast<uint64_t>(stride_[keptNum_ - 1]);
            li.loopDstStride[0] = 1;
            li.loopSize[1] = static_cast<uint32_t>(partExtent);
            li.loopSrcStride[1] = static_cast<uint64_t>(stride_[partialDim]);
            li.loopDstStride[1] = static_cast<uint32_t>(size_[keptNum_ - 1]);
            NdDmaParams<T, 2> param{li, (T)0};
            DataCopy<T, 2, nddmaCfg>(dst, xGm_[gmBase], param);
        } else {
            NdDmaLoopInfo<3> li{};
            li.loopSize[0] = static_cast<uint32_t>(size_[keptNum_ - 1]);
            li.loopSrcStride[0] = static_cast<uint64_t>(stride_[keptNum_ - 1]);
            li.loopDstStride[0] = 1;
            li.loopSize[1] = static_cast<uint32_t>(size_[keptNum_ - 2]);
            li.loopSrcStride[1] = static_cast<uint64_t>(stride_[keptNum_ - 2]);
            li.loopDstStride[1] = static_cast<uint32_t>(size_[keptNum_ - 1]);
            li.loopSize[2] = static_cast<uint32_t>(partExtent);
            li.loopSrcStride[2] = static_cast<uint64_t>(stride_[partialDim]);
            li.loopDstStride[2] = static_cast<uint32_t>(size_[keptNum_ - 1] * size_[keptNum_ - 2]);
            NdDmaParams<T, 3> param{li, (T)0};
            DataCopy<T, 3, nddmaCfg>(dst, xGm_[gmBase], param);
        }
    }

private:
    AscendC::GlobalTensor<T> xGm_;
    int64_t strideD_{0};
    int64_t keptNum_{0};
    int64_t size_[NC_READER_MAX_DIM] = {0, 0, 0};
    int64_t stride_[NC_READER_MAX_DIM] = {0, 0, 0};
    int64_t level_{1};
};
} // namespace RepeatInterleave
#endif // REPEAT_INTERLEAVE_NC_READER_H
