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
 * \file matmul_base.h
 * \brief
 */
#ifndef ASCENDC_MATMUL_BASE_H_
#define ASCENDC_MATMUL_BASE_H_

#include "matmul_base_utils.h"

using namespace MM_NORMAL;

namespace MATMUL_BASE {

constexpr uint32_t thresholdBlockNum = 8; // 8 is obtained by tests, indicating the threshold of basic block numbers
                                          // in both directions when assigning data blocks to cube cores when using
                                          // diagnal strategy
constexpr uint32_t thresholdDimM = 1;     // 1 is obtained by tests, indicating the threshold for distinguishing

/*@brief store variables for core split configuration
 */
struct MNConfig {
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t mIdx;
    uint32_t nIdx;
    uint32_t blockDimM;
    uint32_t blockDimN;
    uint32_t singleM;
    uint32_t singleN;
};

/** @brief MatmulBase operator Class
 */
template <typename ComputeType>
class MatmulBaseProcess {
private:
    __aicore__ inline void Process_();
    ComputeType& computeOp; // inernal computation operator
    const MatmulBaseTilingData& tilingData;
    uint32_t coreIdx;
    MNConfig mnConfig;

public:
    /** @brief constructor */
    __aicore__ inline MatmulBaseProcess(ComputeType& computeOp_, const MatmulBaseTilingData& tilingData)
        : computeOp(computeOp_), tilingData(tilingData)
    {}

    __aicore__ inline void Init();

    __aicore__ inline void Process();
};

template <typename ComputeType>
__aicore__ inline void MatmulBaseProcess<ComputeType>::Init()
{
    coreIdx = GetBlockIdx();
    mnConfig.m = tilingData.matmulBaseBaseParams.M;
    mnConfig.n = tilingData.matmulBaseBaseParams.N;
    mnConfig.k = tilingData.matmulBaseBaseParams.K;
}

template <typename ComputeType>
__aicore__ inline void MatmulBaseProcess<ComputeType>::Process()
{
    Process_();
}

template <typename ComputeType>
__aicore__ inline void MatmulBaseProcess<ComputeType>::Process_()
{
    uint32_t dimM = Ceil(mnConfig.m, tilingData.matmulBaseBaseParams.singleM);
    uint32_t dimN = Ceil(mnConfig.n, tilingData.matmulBaseBaseParams.singleN);
    auto tileNum = dimM * dimN;
    mnConfig.blockDimM = dimM;
    mnConfig.blockDimN = dimN;
    mnConfig.singleM = tilingData.matmulBaseBaseParams.singleM;
    mnConfig.singleN = tilingData.matmulBaseBaseParams.singleN;

    uint32_t thresholdM_dimN = thresholdBlockNum * dimN;

    uint32_t curBlock = coreIdx;
    while (curBlock < tileNum) {
        if (dimM > thresholdDimM) {
            uint32_t relativeBlock = curBlock;
            uint32_t curThresholdM = relativeBlock >= MM_NORMAL::AlignDown(dimM * dimN, thresholdM_dimN) ?
                                         dimM % thresholdBlockNum :
                                         thresholdBlockNum;
            uint32_t curThresholdM_thresholdN = curThresholdM * thresholdBlockNum;
            uint32_t curThresholdN = relativeBlock % thresholdM_dimN >=
                                             MM_NORMAL::AlignDown(curThresholdM * dimN, curThresholdM_thresholdN) ?
                                         dimN % thresholdBlockNum :
                                         thresholdBlockNum;
            uint32_t localRelativeBlock = relativeBlock % thresholdM_dimN % curThresholdM_thresholdN;
            mnConfig.mIdx = localRelativeBlock % curThresholdM + relativeBlock / thresholdM_dimN * thresholdBlockNum;
            mnConfig.nIdx = (localRelativeBlock +
                             localRelativeBlock / MM_NORMAL::LeastCommonMultiple(curThresholdM, curThresholdN)) %
                                curThresholdN +
                            relativeBlock % thresholdM_dimN / curThresholdM_thresholdN * thresholdBlockNum;
        } else {
            mnConfig.mIdx = curBlock / dimN;
            mnConfig.nIdx = curBlock % dimN;
        }
        computeOp.MMCompute(mnConfig);
        curBlock += tilingData.matmulBaseBaseParams.usedCoreNum;
    }
}

/** @brief internal computation class
 */
template <typename mmType, typename AT, typename CT, bool trans_a = false, bool trans_b = false>
class MatmulBaseCompute {
public:
    using BT = AT;

    /** @brief constructor */
    __aicore__ inline MatmulBaseCompute(mmType& mm_, const MatmulBaseTilingData& tilingData_)
        : mm(mm_), tilingData(tilingData_)
    {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR y);

    __aicore__ inline void MMCompute(const MNConfig& mnConfig);

private:
    // matmul operator
    mmType& mm;
    // tiling
    const MatmulBaseTilingData& tilingData;

    // inputs & outputs
    GlobalTensor<AT> aGm;
    GlobalTensor<BT> bGm;
    GlobalTensor<CT> yGm;

    // matmul parameters
    uint32_t curSingleM;
    uint32_t curSingleN;
    uint32_t cuM;
    uint32_t cuN;
    uint32_t xOffset;
    uint32_t wOffset;
};

template <typename mmType, typename AT, typename CT, bool trans_a, bool trans_b>
__aicore__ inline void MatmulBaseCompute<mmType, AT, CT, trans_a, trans_b>::Init(GM_ADDR a, GM_ADDR b, GM_ADDR y)
{
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ AT*>(a));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ BT*>(b));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ CT*>(y));
}

template <typename mmType, typename AT, typename CT, bool trans_a, bool trans_b>
__aicore__ inline void MatmulBaseCompute<mmType, AT, CT, trans_a, trans_b>::MMCompute(const MNConfig& mnConfig)
{
    curSingleN = mnConfig.singleN;
    cuN = mnConfig.nIdx * mnConfig.singleN;
    if (mnConfig.nIdx == mnConfig.blockDimN - 1) {
        curSingleN = mnConfig.n - cuN;
    }
    curSingleM = mnConfig.singleM;
    cuM = mnConfig.mIdx * curSingleM;
    if (mnConfig.mIdx == mnConfig.blockDimM - 1) {
        curSingleM = mnConfig.m - cuM;
    }
    // calc offset for this basic block
    if (trans_a) {
        xOffset = cuM;
    } else {
        xOffset = cuM * mnConfig.k;
    }

    if (trans_b) {
        wOffset = cuN * mnConfig.k;
    } else {
        wOffset = cuN;
    }

    // 直接输出到yGm
    mm.SetOrgShape(mnConfig.m, mnConfig.n, mnConfig.k, mnConfig.k, mnConfig.n);
    mm.SetSingleShape(curSingleM, curSingleN, mnConfig.k);
    mm.SetTensorA(aGm[xOffset], trans_a);
    mm.SetTensorB(bGm[wOffset], trans_b);

    // 将结果直接写入全局内存y
    mm.template IterateAll<true>(yGm[cuM * mnConfig.n + cuN], 0);
}

} // namespace MATMUL_BASE

#endif // ASCENDC_MATMUL_BASE_H_
