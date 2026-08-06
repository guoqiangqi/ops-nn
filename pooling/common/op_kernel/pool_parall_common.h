/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the CANN Open Software License Agreement Version 2.0.
 */

/*!
 * \file pool_parall_common.h
 * \brief Common parall pool functions for adaptive_avg_pool3d and adaptive_max_pool3d.
 */

#ifndef POOLING_COMMON_POOL_PARALL_COMMON_H_
#define POOLING_COMMON_POOL_PARALL_COMMON_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace PoolingCommon {

struct BlockSplitParam {
    int64_t ncIdx = 0;
    int64_t ncNum = 0;
    int64_t doIdx = 0;
    int64_t doNum = 0;
    int64_t hoIdx = 0;
    int64_t hoNum = 0;
    int64_t woIdx = 0;
    int64_t woNum = 0;
    int64_t kerDStartIdx = 0;
    int64_t kerHStartIdx = 0;
    int64_t kerWStartIdx = 0;
    int64_t diDataLen = 0;
    int64_t hiDataLen = 0;
    int64_t wiDataLen = 0;
    int64_t xOffset = 0;
};

// ============================================================
// CalInputBlockPara — identical between avg/max parall_pool
// ============================================================
template <typename TilingDataType>
__aicore__ inline void CalInputBlockParaCommon(int64_t curBlockIdx, BlockSplitParam& blockPara,
                                               const TilingDataType& tilingData, int64_t inDHW, int64_t inHW)
{
    int64_t dhwOuter = tilingData.doOuter * tilingData.hoOuter * tilingData.woOuter;
    int64_t hwOuter = tilingData.hoOuter * tilingData.woOuter;
    blockPara.ncIdx = curBlockIdx / dhwOuter;
    blockPara.ncNum = (blockPara.ncIdx == (tilingData.ncOuter - 1)) ? tilingData.ncTail : tilingData.ncFactor;
    int64_t blockIdxOnNc = curBlockIdx % dhwOuter;
    blockPara.doIdx = blockIdxOnNc / hwOuter;
    blockPara.doNum = (blockPara.doIdx == (tilingData.doOuter - 1)) ? tilingData.doTail : tilingData.doFactor;
    int64_t blockIdxOnD = blockIdxOnNc % hwOuter;
    blockPara.hoIdx = blockIdxOnD / tilingData.woOuter;
    blockPara.hoNum = (blockPara.hoIdx == (tilingData.hoOuter - 1)) ? tilingData.hoTail : tilingData.hoFactor;
    int64_t blockIdxOnDH = blockIdxOnD % tilingData.woOuter;
    blockPara.woIdx = blockIdxOnDH % tilingData.woOuter;
    blockPara.woNum = (blockPara.woIdx == (tilingData.woOuter - 1)) ? tilingData.woTail : tilingData.woFactor;
    blockPara.kerDStartIdx = ((blockPara.doIdx * tilingData.doFactor) * tilingData.dIn) / tilingData.dOut;
    blockPara.kerHStartIdx = ((blockPara.hoIdx * tilingData.hoFactor) * tilingData.hIn) / tilingData.hOut;
    blockPara.kerWStartIdx = ((blockPara.woIdx * tilingData.woFactor) * tilingData.wIn) / tilingData.wOut;
    int64_t kerDEndIdx = Ops::Base::CeilDiv((blockPara.doIdx * tilingData.doFactor + blockPara.doNum) * tilingData.dIn,
                                            static_cast<int64_t>(tilingData.dOut));
    int64_t kerHEndIdx = Ops::Base::CeilDiv((blockPara.hoIdx * tilingData.hoFactor + blockPara.hoNum) * tilingData.hIn,
                                            static_cast<int64_t>(tilingData.hOut));
    int64_t kerWEndIdx = Ops::Base::CeilDiv((blockPara.woIdx * tilingData.woFactor + blockPara.woNum) * tilingData.wIn,
                                            static_cast<int64_t>(tilingData.wOut));
    blockPara.diDataLen = kerDEndIdx - blockPara.kerDStartIdx;
    blockPara.hiDataLen = kerHEndIdx - blockPara.kerHStartIdx;
    blockPara.wiDataLen = kerWEndIdx - blockPara.kerWStartIdx;
    blockPara.xOffset = blockPara.ncIdx * tilingData.ncFactor * inDHW + blockPara.kerDStartIdx * inHW +
                        blockPara.kerHStartIdx * tilingData.wIn + blockPara.kerWStartIdx;
}

// ============================================================
// CopyInput — identical between avg/max parall_pool
// ============================================================
template <typename T, typename QueType>
__aicore__ inline void CopyInputCommon(QueType& inputQue, GlobalTensor<T>& xGm, uint32_t ncNum, uint32_t diDataLen,
                                       uint32_t hiDataLen, uint32_t wiDataLen, int64_t xOffset, uint32_t ubAlignNum,
                                       int64_t wInDim, int64_t inHW, int64_t inDHW)
{
    LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    uint32_t wiDataAlign = Ops::Base::CeilAlign(wiDataLen, static_cast<uint32_t>(ubAlignNum));
    DataCopyExtParams paramsIn = {static_cast<uint16_t>(hiDataLen), static_cast<uint32_t>(wiDataLen * sizeof(T)),
                                  static_cast<uint32_t>((wInDim - wiDataLen) * sizeof(T)), static_cast<uint32_t>(0),
                                  static_cast<uint32_t>(0)};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = diDataLen;
    loopModeParams.loop2Size = ncNum;
    loopModeParams.loop1SrcStride = inHW * sizeof(T);
    loopModeParams.loop2SrcStride = inDHW * sizeof(T);
    loopModeParams.loop1DstStride = hiDataLen * wiDataAlign * sizeof(T);
    loopModeParams.loop2DstStride = diDataLen * hiDataLen * wiDataAlign * sizeof(T);
    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(xLocal, xGm[xOffset], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue.template EnQue(xLocal);
}

} // namespace PoolingCommon
#endif // POOLING_COMMON_POOL_PARALL_COMMON_H_
