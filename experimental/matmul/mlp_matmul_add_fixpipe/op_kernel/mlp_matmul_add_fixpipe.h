/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _MLP_MATMUL_ADD_FIXPIPE_H_
#define _MLP_MATMUL_ADD_FIXPIPE_H_

#include "../inc/mlp_matmul_add_utils.h"

using namespace AscendC;

namespace mlp_ops_matmul_add_fixpipe {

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

/** @brief MatmulAdd operator Class
 */
template <typename ComputeType>
class MatmulAddFixpipeProcess {
private:
    __aicore__ inline void Process_();

    ComputeType& computeOp; // inernal computation operator
    const MatmulAddFixpipeTilingData& tilingData_;
    uint32_t coreIdx;
    MNConfig mnConfig;

public:
    /** @brief constructor */
    __aicore__ inline MatmulAddFixpipeProcess(ComputeType& computeOp_, const MatmulAddFixpipeTilingData& tilingData_)
        : computeOp(computeOp_), tilingData_(tilingData_)
    {}

    __aicore__ inline void Init();

    __aicore__ inline void Process();
};

template <typename ComputeType>
__aicore__ inline void MatmulAddFixpipeProcess<ComputeType>::Init()
{
    coreIdx = GetBlockIdx();
    mnConfig.m = tilingData_.matmulAddBaseParams.M;
    mnConfig.n = tilingData_.matmulAddBaseParams.N;
    mnConfig.k = tilingData_.matmulAddBaseParams.K;
}

template <typename ComputeType>
__aicore__ inline void MatmulAddFixpipeProcess<ComputeType>::Process()
{
    Process_();
}

template <typename ComputeType>
__aicore__ inline void MatmulAddFixpipeProcess<ComputeType>::Process_()
{
    mnConfig.singleM = 256;
    mnConfig.singleN = 256;
    uint32_t dimM = Ceil(mnConfig.m, mnConfig.singleM);
    uint32_t dimN = Ceil(mnConfig.n, mnConfig.singleN);
    auto tileNum = dimM * dimN;
    mnConfig.blockDimM = dimM;
    mnConfig.blockDimN = dimN;
    uint32_t thresholdM_dimN = thresholdBlockNum * dimN;

    uint32_t curBlock = coreIdx;
    while (curBlock < tileNum) {
        uint32_t relativeBlock = curBlock;
        uint32_t curThresholdM = relativeBlock >= mlp_matmul_add_utils::AlignDown(dimM * dimN, thresholdM_dimN) ?
                                     dimM % thresholdBlockNum :
                                     thresholdBlockNum;
        uint32_t curThresholdM_thresholdN = curThresholdM * thresholdBlockNum;
        uint32_t curThresholdN = relativeBlock % thresholdM_dimN >=
                                         mlp_matmul_add_utils::AlignDown(curThresholdM * dimN,
                                                                         curThresholdM_thresholdN) ?
                                     dimN % thresholdBlockNum :
                                     thresholdBlockNum;
        uint32_t localRelativeBlock = relativeBlock % thresholdM_dimN % curThresholdM_thresholdN;
        mnConfig.mIdx = localRelativeBlock % curThresholdM + relativeBlock / thresholdM_dimN * thresholdBlockNum;
        mnConfig.nIdx = (localRelativeBlock +
                         localRelativeBlock / mlp_matmul_add_utils::LeastCommonMultiple(curThresholdM, curThresholdN)) %
                            curThresholdN +
                        relativeBlock % thresholdM_dimN / curThresholdM_thresholdN * thresholdBlockNum;

        computeOp.MMCompute(mnConfig);
        curBlock += tilingData_.matmulAddBaseParams.usedCoreNum;
    }
}

/** @brief internal computation class
 */
template <typename mmType, typename AT, typename CT, bool transA, bool transB>
class MatmulAddFixpipeCompute {
public:
    using BT = AT;

    /** @brief constructor */
    __aicore__ inline MatmulAddFixpipeCompute(mmType& mm, const MatmulAddFixpipeTilingData& tilingData)
        : mm_(mm), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y);

    __aicore__ inline void MMCompute(const MNConfig& mnConfig);

private:
    // matmul operator
    mmType& mm_;
    // tiling
    const MatmulAddFixpipeTilingData& tilingData_;

    // inputs & workspace & outputs
    GlobalTensor<AT> aGm_;
    GlobalTensor<BT> bGm_;
    GlobalTensor<CT> cGm_;
    GlobalTensor<CT> yGm_;

    // offset for matmul
    uint32_t curSingleM;
    uint32_t curSingleN;
    uint32_t curSingleNAligned;
    uint32_t cuM;
    uint32_t cuN;

    uint32_t xOffset;
    uint32_t wOffset;
    uint32_t yOffset;
};

template <typename mmType, typename AT, typename CT, bool transA, bool transB>
__aicore__ inline void MatmulAddFixpipeCompute<mmType, AT, CT, transA, transB>::Init(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                                                                     GM_ADDR y)
{
    aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ AT*>(a));
    bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ BT*>(b));
    cGm_.SetGlobalBuffer(reinterpret_cast<__gm__ CT*>(c));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ CT*>(y));
}

template <typename mmType, typename AT, typename CT, bool transA, bool transB>
__aicore__ inline void MatmulAddFixpipeCompute<mmType, AT, CT, transA, transB>::MMCompute(const MNConfig& mnConfig)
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
    if (transA) {
        xOffset = cuM;
    } else {
        xOffset = cuM * mnConfig.k;
    }

    if (transB) {
        wOffset = cuN * mnConfig.k;
    } else {
        wOffset = cuN;
    }
    yOffset = cuM * mnConfig.n + cuN;

    mm_.SetOrgShape(mnConfig.m, mnConfig.n, mnConfig.k);
    mm_.SetSingleShape(curSingleM, curSingleN, mnConfig.k);
    mm_.SetTensorA(aGm_[xOffset], transA);
    mm_.SetTensorB(bGm_[wOffset], transB);
    mm_.template IterateAll<true>(yGm_[yOffset], /*enAtomicAdd*/ true);
}

} // namespace mlp_ops_matmul_add_fixpipe

#endif
