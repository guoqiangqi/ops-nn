/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

// Template F: Block-Major Vector Grouped (BM-VG)
// 适用条件: 1 < blockSize ≤ THRESHOLD (block 内有多个元素，需先分组归约再累加)
// 新增模板（无 CCE 对应），预留扩展
// 初始版本不实现，blockSize>1 回退到模板 A

// ───────────── 小白入门解读 ─────────────
// 这个模板预留给 1 < blockSize ≤ 阈值 的中间场景(block 内不止 1 个元素，但也不算太多)。
// 计划思路("分组归约"): 因为 block 内有多个元素，不能像 Template E 那样直接向量 Add，
//   需要先用 ReduceSum 把每个 block 内的 blockSize 个元素归约成一个标量，
//   再把这些标量跨 block 用向量 Add 累加，最终得到每个 slice 的范数。
// 但当前初始版本尚未实现这个逻辑，所以当 blockSize > 1 时会回退到 Template A 处理。
// 等后续补齐后，本模板才会在 blockSize 适中时启用以获得更好性能。

#ifndef _RENORM_BM_VG_H_
#define _RENORM_BM_VG_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "renorm_tiling_data.h"
#include "renorm_tiling_key.h"
#include "common/renorm_common.h"

namespace NsRenormBmVg {

using namespace AscendC;

constexpr int32_t NORM_MODE_P_POSITIVE = 0;
constexpr int32_t NORM_MODE_P_ZERO = 1;
constexpr int32_t NORM_MODE_P_INF = 2;
constexpr int32_t NORM_MODE_MAXNORM_ZERO = 3;

constexpr int64_t CMP_ALIGN = 64;

template <typename D_T_X>
class RenormBmVg {
public:
    __aicore__ inline RenormBmVg() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const RenormTilingData* tilingData);
    __aicore__ inline void Process();

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> dataBuf;
    TBuf<QuePosition::VECCALC> workBuf;
    TBuf<QuePosition::VECCALC> normBuf;
    TBuf<QuePosition::VECCALC> scaleBuf;
    TBuf<QuePosition::VECCALC> maskBuf;
    TBuf<QuePosition::VECCALC> zerosBuf;
    TBuf<QuePosition::VECCALC> onesBuf;
    TBuf<QuePosition::VECCALC> maxNormBuf;
    TBuf<QuePosition::VECCALC> tmpBuf;
    TBuf<QuePosition::VECCALC> reduceBuf;   // 分组归约用

    GlobalTensor<D_T_X> inputGM;
    GlobalTensor<D_T_X> outputGM;

    int64_t totalElements_ = 0;
    int64_t sliceCount_ = 0;
    int64_t blockSize_ = 0;
    int64_t numBlocks_ = 0;
    int64_t sliceTileLength_ = 0;
    int64_t slicesPerCore_ = 0;
    float p_ = 0.0f;
    float maxNorm_ = 0.0f;
    float eps_ = 0.0f;
    int32_t normMode_ = 0;
};

template <typename D_T_X>
__aicore__ inline void RenormBmVg<D_T_X>::Init(GM_ADDR x, GM_ADDR y, const RenormTilingData* tilingData)
{
    totalElements_ = tilingData->totalElements;
    sliceCount_ = tilingData->sliceCount;
    blockSize_ = tilingData->blockSize;
    numBlocks_ = tilingData->numBlocks;
    sliceTileLength_ = tilingData->sliceTileLength;
    slicesPerCore_ = tilingData->slicesPerCore;
    p_ = tilingData->p;
    maxNorm_ = tilingData->maxNorm;
    eps_ = tilingData->eps;
    normMode_ = tilingData->normMode;

    if (totalElements_ == 0 || sliceCount_ == 0 || blockSize_ <= 1) {
        return;
    }

    inputGM.SetGlobalBuffer((__gm__ D_T_X*)x, totalElements_);
    outputGM.SetGlobalBuffer((__gm__ D_T_X*)y, totalElements_);

    int64_t typeSize = sizeof(D_T_X);
    int64_t alignedTile = (sliceTileLength_ + CMP_ALIGN - 1) / CMP_ALIGN * CMP_ALIGN;

    // Buffer 规划: dataBuf 需要容纳 sliceTile × blockSize 个元素
    pipe.InitBuffer(dataBuf, alignedTile * blockSize_ * typeSize);
    pipe.InitBuffer(workBuf, alignedTile * blockSize_ * sizeof(float));
    pipe.InitBuffer(normBuf, alignedTile * sizeof(float));
    pipe.InitBuffer(scaleBuf, alignedTile * sizeof(float));
    pipe.InitBuffer(maskBuf, alignedTile);
    pipe.InitBuffer(zerosBuf, alignedTile * sizeof(float));
    pipe.InitBuffer(onesBuf, alignedTile * sizeof(float));
    pipe.InitBuffer(maxNormBuf, alignedTile * sizeof(float));
    pipe.InitBuffer(tmpBuf, alignedTile * sizeof(float));
    pipe.InitBuffer(reduceBuf, 32);
}

template <typename D_T_X>
__aicore__ inline void RenormBmVg<D_T_X>::Process()
{
    // 预留模板: 初始版本不实现
    // blockSize > 1 时回退到 Template A
    // TODO: 实现分组归约 + Block-Major 向量累加
    return;
}

} // namespace NsRenormBmVg

#endif // _RENORM_BM_VG_H_
