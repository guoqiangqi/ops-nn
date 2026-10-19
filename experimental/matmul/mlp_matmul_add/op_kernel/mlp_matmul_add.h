/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _MLP_MATMUL_ADD_H_
#define _MLP_MATMUL_ADD_H_

#include "../inc/mlp_matmul_add_utils.h"

using namespace AscendC;

namespace mlp_ops_matmul_add {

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
class MatmulAddProcess {
private:
    __aicore__ inline void Process_();

    ComputeType& computeOp; // inernal computation operator
    const MatmulAddTilingData& tilingData_;
    uint32_t coreIdx;
    MNConfig mnConfig;

public:
    /** @brief constructor */
    __aicore__ inline MatmulAddProcess(ComputeType& computeOp_, const MatmulAddTilingData& tilingData_)
        : computeOp(computeOp_), tilingData_(tilingData_)
    {}

    __aicore__ inline void Init();

    __aicore__ inline void Process();
};

template <typename ComputeType>
__aicore__ inline void MatmulAddProcess<ComputeType>::Init()
{
    coreIdx = GetBlockIdx();
    mnConfig.m = tilingData_.matmulAddBaseParams.M;
    mnConfig.n = tilingData_.matmulAddBaseParams.N;
    mnConfig.k = tilingData_.matmulAddBaseParams.K;
}

template <typename ComputeType>
__aicore__ inline void MatmulAddProcess<ComputeType>::Process()
{
    Process_();
}

template <typename ComputeType>
__aicore__ inline void MatmulAddProcess<ComputeType>::Process_()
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
        if (dimM > thresholdDimM) {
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
            mnConfig.nIdx = (localRelativeBlock + localRelativeBlock / mlp_matmul_add_utils::LeastCommonMultiple(
                                                                           curThresholdM, curThresholdN)) %
                                curThresholdN +
                            relativeBlock % thresholdM_dimN / curThresholdM_thresholdN * thresholdBlockNum;
        } else {
            mnConfig.mIdx = curBlock / dimN;
            mnConfig.nIdx = curBlock % dimN;
        }
        computeOp.MMCompute(mnConfig);
        curBlock += tilingData_.matmulAddBaseParams.usedCoreNum;
    }
}

/** @brief internal computation class
 */
template <typename mmType, typename AT, typename CT, bool transA, bool transB>
class MatmulAddCompute {
public:
    using BT = AT;

    /** @brief constructor */
    __aicore__ inline MatmulAddCompute(mmType& mm, TPipe& pipe, const MatmulAddTilingData& tilingData)
        : mm_(mm), pipe_(pipe), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR workspace);

    __aicore__ inline void MMCompute(const MNConfig& mnConfig);

    __aicore__ inline void CopyInMatmulRes()
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = real_rows;
        copyParams.blockLen = curSingleN * sizeof(CT);
        copyParams.srcStride = (tilingData_.matmulAddBaseParams.singleN - curSingleN) * sizeof(CT);
        copyParams.dstStride = 0;

        DataCopyPadExtParams<CT> padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.paddingValue = 0;
        padParams.rightPadding = curSingleNAligned - curSingleN;

        DataCopyPad(matmulResTensor, workspaceGm_[offsetM * tilingData_.matmulAddBaseParams.singleN], copyParams,
                    padParams);
    }

    __aicore__ inline void CopyInTensorC(const MNConfig& mnConfig)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = real_rows;
        copyParams.blockLen = curSingleN * sizeof(CT);
        copyParams.srcStride = (mnConfig.n - curSingleN) * sizeof(CT);
        copyParams.dstStride = 0;

        DataCopyPadExtParams<CT> padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.paddingValue = 0;
        padParams.rightPadding = curSingleNAligned - curSingleN;
        DataCopyPad(cTensor, cGm_[(cuM + offsetM) * mnConfig.n + cuN], copyParams, padParams);
    }

    __aicore__ inline void CopyOut(const MNConfig& mnConfig)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = real_rows;
        copyParams.blockLen = curSingleN * sizeof(CT);
        copyParams.srcStride = 0;
        copyParams.dstStride = (mnConfig.n - curSingleN) * sizeof(CT);
        DataCopyPad(yGm_[(cuM + offsetM) * mnConfig.n + cuN], cTensor, copyParams);
    }

private:
    // matmul operator
    mmType& mm_;
    // memory manager
    TPipe& pipe_;
    // tiling
    const MatmulAddTilingData& tilingData_;

    // inputs & workspace & outputs
    GlobalTensor<AT> aGm_;
    GlobalTensor<BT> bGm_;
    GlobalTensor<CT> cGm_;
    GlobalTensor<CT> yGm_;
    GlobalTensor<CT> workspaceGm_;

    // ub tmp buffer
    TBuf<> cBuf;
    TBuf<> matmulResBuf;

    // total elements per ADD
    const int NUMS_PER_ADD = 128 * 128;

    // const values
    const int BLOCK_BYTE = 32;
    const int FLOAT_BYTE = 4;
    const int BLOCK_FLOAT_NUM = BLOCK_BYTE / FLOAT_BYTE;

    // lhs and rhs tensor for Add
    LocalTensor<CT> cTensor;
    LocalTensor<CT> matmulResTensor;

    // offset for matmul
    uint32_t curSingleM;
    uint32_t curSingleN;
    uint32_t curSingleNAligned;
    uint32_t cuM;
    uint32_t cuN;

    uint32_t xOffset;
    uint32_t wOffset;

    // offset for Add loop
    uint32_t offsetM;
    uint32_t rows_per_loop;
    uint32_t real_rows;
};

template <typename mmType, typename AT, typename CT, bool transA, bool transB>
__aicore__ inline void MatmulAddCompute<mmType, AT, CT, transA, transB>::Init(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                                                              GM_ADDR y, GM_ADDR workspace)
{
    aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ AT*>(a));
    bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ BT*>(b));
    cGm_.SetGlobalBuffer(reinterpret_cast<__gm__ CT*>(c));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ CT*>(y));

    // workspace offset: elements count
    const auto workspaceOffset = GetBlockIdx() * tilingData_.matmulAddBaseParams.singleM *
                                 tilingData_.matmulAddBaseParams.singleN;
    workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ CT*>(workspace) + workspaceOffset);

    // 64kb
    pipe_.InitBuffer(cBuf, NUMS_PER_ADD * sizeof(CT));
    // 64kb
    pipe_.InitBuffer(matmulResBuf, NUMS_PER_ADD * sizeof(CT));
}

template <typename mmType, typename AT, typename CT, bool transA, bool transB>
__aicore__ inline void MatmulAddCompute<mmType, AT, CT, transA, transB>::MMCompute(const MNConfig& mnConfig)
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

    // 注意，这里的gemm结果存放到workspace里，输出C矩阵的N需要设置成singeN，这样的话，向gm里写入tensorc时，每一行跳singeN这么多个元素
    mm_.SetOrgShape(mnConfig.m, mnConfig.n, mnConfig.k, mnConfig.k, tilingData_.matmulAddBaseParams.singleN);
    mm_.SetSingleShape(curSingleM, curSingleN, mnConfig.k);
    mm_.SetTensorA(aGm_[xOffset], transA);
    mm_.SetTensorB(bGm_[wOffset], transB);
    // 这里使用同步模式，等待结果ready
    // 结果写入到该core对应的workspace位置
    mm_.template IterateAll<true>(workspaceGm_[0], 0);

    ////////////////////// 进行add计算： load lhs、load rhs-> add -> 写回gm
    curSingleNAligned = (curSingleN + BLOCK_FLOAT_NUM - 1) / BLOCK_FLOAT_NUM * BLOCK_FLOAT_NUM;
    rows_per_loop = NUMS_PER_ADD / curSingleNAligned;

    const auto loopCount = (curSingleM + rows_per_loop - 1) / rows_per_loop;
    const auto tailRows = curSingleM - (loopCount - 1) * rows_per_loop;

    event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_MTE2>());
    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_V>());
    event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE3>());

    for (int idx = 0; idx < loopCount; ++idx) {
        if (idx > 0) {
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        }
        // 执行本次循环前，M方向的offset
        offsetM = idx * rows_per_loop;
        // 本次循环实际有效的rows
        real_rows = (idx == loopCount - 1 ? tailRows : rows_per_loop);
        // 获取对齐到32B的ub tensor
        const auto elementNum = real_rows * curSingleNAligned;
        cTensor = cBuf.Get<CT>(elementNum);
        matmulResTensor = matmulResBuf.Get<CT>(elementNum);
        // 搬入Add计算所需的(最多)64kb的lhs和(最多)64kb的rhs
        CopyInMatmulRes();
        CopyInTensorC(mnConfig);

        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

        Add(cTensor, cTensor, matmulResTensor, elementNum);

        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);

        // 结果写回GM
        CopyOut(mnConfig);
        if (idx < loopCount - 1) {
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        }
    }
}

} // namespace mlp_ops_matmul_add

#endif
