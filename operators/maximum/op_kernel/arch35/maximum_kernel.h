/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Source Software License Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.ascend.com/license
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MAXIMUM_KERNEL_H_
#define MAXIMUM_KERNEL_H_

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "op_common/op_kernel/platform_util.h"
#include "op_common/op_kernel/math_util.h"
#include "../../op_host/maximum_tiling_data.h"

namespace AscendC {
namespace MaximumOps {

using namespace Ops::Base;

template <typename T>
class Maximum {
public:
    __aicore__ inline Maximum(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const MaximumTilingData* td)
    {
        td_ = td;
        x1Gm_.SetGlobalBuffer((__gm__ T*)x1);
        x2Gm_.SetGlobalBuffer((__gm__ T*)x2);
        yGm_.SetGlobalBuffer((__gm__ T*)y);

        pipe_.InitBuffer(qx1_, 2, td_->elemNum * sizeof(T));
        pipe_.InitBuffer(qx2_, 2, td_->elemNum * sizeof(T));
        pipe_.InitBuffer(qy_, 2, td_->elemNum * sizeof(T));
        pipe_.InitBuffer(bufSrc1_, td_->elemNum * sizeof(T));
        pipe_.InitBuffer(bufSrc2_, td_->elemNum * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        int64_t loops = (GetBlockIdx() == td_->blockNum - 1) ? td_->blockTail : td_->blockFormer;
        int64_t axes[MAX_DIM] = {0};
        GetAxesIndices(axes, td_->blockFormer * GetBlockIdx(), td_->outputDims,
                       td_->ubSplitAxis, td_->dimProductBeforeUbInner);

        for (int64_t loop = 0; loop < loops; loop++) {
            if (loop != 0) UpdateAxesIndices(axes, td_->outputDims, td_->ubSplitAxis, td_->ubOuter);
            int64_t rows = (axes[td_->ubSplitAxis] == td_->ubOuter - 1) ? td_->ubTail : td_->ubFormer;
            int64_t tile = rows * td_->outputStrides[td_->ubSplitAxis];
            ProcessTile(axes, rows, tile);
        }
    }

private:
    __aicore__ inline void GetAxesIndices(int64_t (&axes)[MAX_DIM], int64_t tileLinear,
        const int64_t* dims, int64_t splitAxis, int64_t tileTotal)
    {
        int64_t rem = tileTotal;
        for (int64_t i = 0; i < splitAxis; i++) {
            rem /= dims[i];
            axes[i] = tileLinear / rem;
            tileLinear -= axes[i] * rem;
        }
        axes[splitAxis] = tileLinear;
    }

    __aicore__ inline void UpdateAxesIndices(int64_t (&axes)[MAX_DIM],
        const int64_t* dims, int64_t splitAxis, int64_t ubOuter)
    {
        axes[splitAxis]++;
        if (axes[splitAxis] == ubOuter) {
            axes[splitAxis] = 0;
            if (splitAxis > 0) axes[splitAxis - 1]++;
        }
        for (int64_t i = splitAxis - 1; i >= 1; i--) {
            if (axes[i] == dims[i]) { axes[i] = 0; axes[i - 1]++; }
        }
    }

    __aicore__ inline int64_t GetGmOffset(const int64_t* axes,
        const int64_t* strides, int64_t splitAxis, int64_t ubFormer)
    {
        int64_t off = 0;
        for (int64_t i = 0; i < splitAxis; i++) off += axes[i] * strides[i];
        off += axes[splitAxis] * strides[splitAxis] * ubFormer;
        return off;
    }

    __aicore__ inline void DataCopyPadCompact(const GlobalTensor<T>& gm, const LocalTensor<T>& ub, int64_t lenEle)
    {
        DataCopyExtParams ext{1, (uint32_t)(lenEle * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(ub, gm, ext, pad);
    }

    __aicore__ inline MultiCopyParams<T, NDDMA_DIM> MakeNddmaParams(
        const int64_t* outputDims, const int64_t* outputStrides,
        const int64_t* inputStrides, int64_t shapeLen, int64_t ubSplitAxis, int64_t ubSplitSize)
    {
        MultiCopyLoopInfo<NDDMA_DIM> loop;
        int64_t axisInsideUb = NDDMA_DIM - (shapeLen - ubSplitAxis);
        if (axisInsideUb < 0) axisInsideUb = 0;
        for (int64_t i = 0; i < axisInsideUb; i++) {
            loop.loopSize[NDDMA_DIM - 1 - i] = 1;
            loop.loopSrcStride[NDDMA_DIM - 1 - i] = inputStrides[ubSplitAxis];
            loop.loopDstStride[NDDMA_DIM - 1 - i] = outputStrides[ubSplitAxis];
        }
        loop.loopSize[NDDMA_DIM - 1 - axisInsideUb] = ubSplitSize;
        loop.loopSrcStride[NDDMA_DIM - 1 - axisInsideUb] = inputStrides[ubSplitAxis];
        loop.loopDstStride[NDDMA_DIM - 1 - axisInsideUb] = outputStrides[ubSplitAxis];
        for (int64_t i = axisInsideUb + 1; i < NDDMA_DIM; i++) {
            int64_t axis = ubSplitAxis + i - axisInsideUb;
            loop.loopSize[NDDMA_DIM - 1 - i] = outputDims[axis];
            loop.loopSrcStride[NDDMA_DIM - 1 - i] = inputStrides[axis];
            loop.loopDstStride[NDDMA_DIM - 1 - i] = outputStrides[axis];
        }
        return MultiCopyParams<T, NDDMA_DIM>{loop, (T)0};
    }

    __aicore__ inline void LoadInput(const LocalTensor<T>& dst, int idx,
        const int64_t (&axes)[MAX_DIM], int64_t rows)
    {
        const GlobalTensor<T>& gm = (idx == 0) ? x1Gm_ : x2Gm_;
        const int64_t* inStrides = td_->inputStrides[idx];
        const int64_t* inDims = td_->inputDims[idx];
        int64_t off = GetGmOffset(axes, inStrides, td_->ubSplitAxis, td_->ubFormer);
        int mode = td_->brcMode[idx];

        if (mode == BRC_NONE) {
            int64_t len = rows * inStrides[td_->ubSplitAxis];
            DataCopyPadCompact(gm[off], dst, len);
        } else if (mode == BRC_NDDMA) {
            if (td_->outputStrides[td_->ubSplitAxis] != inStrides[td_->ubSplitAxis]) {
                auto params = MakeNddmaParams(td_->outputDims, td_->outputStrides,
                    inStrides, td_->shapeLen, td_->ubSplitAxis, rows);
                static constexpr MultiCopyConfig cfg = {false, 0, 0, false};
                DataCopy<T, NDDMA_DIM, cfg>(dst, gm[off], params);
            } else {
                int64_t len = rows * inStrides[td_->ubSplitAxis];
                DataCopyPadCompact(gm[off], dst, len);
            }
        } else if (mode == BRC_DATACOPYPAD) {
            int64_t len = rows * inStrides[td_->ubSplitAxis];
            DataCopyPadCompact(gm[off], dst, len);
        } else {
            LocalTensor<T> src = (idx == 0) ? bufSrc1_.Get<T>() : bufSrc2_.Get<T>();
            int64_t srcRows = (inStrides[td_->ubSplitAxis] != 0) ? rows : 1;
            int64_t inner = 1;
            for (int64_t j = td_->ubSplitAxis + 1; j < td_->shapeLen; j++) inner *= inDims[j];
            int64_t srcLen = srcRows * inner;
            DataCopyPadCompact(gm[off], src, srcLen);
            uint32_t dShape[MAX_DIM], sShape[MAX_DIM];
            dShape[0] = (uint32_t)rows;
            sShape[0] = (inDims[td_->ubSplitAxis] == 1) ? 1u : (uint32_t)rows;
            for (int64_t i = td_->ubSplitAxis + 1, j = 1; i < td_->shapeLen; i++, j++) {
                dShape[j] = (uint32_t)td_->outputDims[i];
                sShape[j] = (uint32_t)inDims[i];
            }
            BroadcastTiling bt;
            int64_t brank = td_->shapeLen - td_->ubSplitAxis;
            bool anyExpand = false; int64_t cnt = 1;
            for (int64_t k = 0; k < brank; k++) {
                uint32_t dk = dShape[k];
                uint32_t sk = sShape[k];
                if (dk > sk) anyExpand = true;
                cnt *= dk;
            }
            if (!anyExpand) {
                Adds<T>(dst, src, static_cast<T>(0), static_cast<int32_t>(cnt));
            } else {
                GetBroadcastTilingInfo<T>(brank, dShape, sShape, false, bt);
                Broadcast<T>(dst, src, dShape, sShape, &bt);
            }
        }
    }

    __aicore__ inline void ProcessTile(const int64_t (&axes)[MAX_DIM], int64_t rows, int64_t tile)
    {
        LocalTensor<T> x1l = qx1_.AllocTensor<T>();
        LoadInput(x1l, 0, axes, rows);
        qx1_.EnQue(x1l);

        LocalTensor<T> x2l = qx2_.AllocTensor<T>();
        LoadInput(x2l, 1, axes, rows);
        qx2_.EnQue(x2l);

        LocalTensor<T> x1v = qx1_.DeQue<T>();
        LocalTensor<T> x2v = qx2_.DeQue<T>();
        LocalTensor<T> yl = qy_.AllocTensor<T>();
        Max<T>(yl, x1v, x2v, tile);
        qy_.EnQue(yl);

        qx1_.FreeTensor(x1v);
        qx2_.FreeTensor(x2v);
        LocalTensor<T> yo = qy_.DeQue<T>();
        int64_t yoff = GetGmOffset(axes, td_->outputStrides, td_->ubSplitAxis, td_->ubFormer);
        DataCopyExtParams ext{1, (uint32_t)(tile * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[yoff], yo, ext);
        qy_.FreeTensor(yo);
    }

private:
    const MaximumTilingData* td_;
    TPipe pipe_;
    TQue<TPosition::VECIN, 2> qx1_;
    TQue<TPosition::VECIN, 2> qx2_;
    TQue<TPosition::VECOUT, 2> qy_;
    TBuf<TPosition::VECCALC> bufSrc1_;
    TBuf<TPosition::VECCALC> bufSrc2_;
    GlobalTensor<T> x1Gm_;
    GlobalTensor<T> x2Gm_;
    GlobalTensor<T> yGm_;
};

}  // namespace MaximumOps
}  // namespace AscendC

#endif  // MAXIMUM_KERNEL_H_
