/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _MLP_BATCH_SYMMETRIC_MATMUL_H_
#define _MLP_BATCH_SYMMETRIC_MATMUL_H_

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

namespace mlp_ops_batch_symmetric_matmul {

struct MNConfig {
    uint32_t batch;
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t batchIdx;
    uint32_t mIdx;
    uint32_t nIdx;
    uint32_t blockDimM;
    uint32_t blockDimN;
    uint32_t singleM;
    uint32_t singleN;
};

template <typename ComputeType>
class SymmetricMatmulProcess {
private:
    __aicore__ inline void Process_();

    ComputeType& computeOp; // inernal computation operator
    const SymmetricMatmulTilingData& tilingData_;
    uint32_t coreIdx;
    MNConfig mnConfig;

public:
    /** @brief constructor */
    __aicore__ inline SymmetricMatmulProcess(ComputeType& computeOp_, const SymmetricMatmulTilingData& tilingData_)
        : computeOp(computeOp_), tilingData_(tilingData_)
    {}

    __aicore__ inline void Init();

    __aicore__ inline void Process();
};

template <typename ComputeType>
__aicore__ inline void SymmetricMatmulProcess<ComputeType>::Init()
{
    coreIdx = GetBlockIdx();
    mnConfig.batch = tilingData_.matmulBaseParams.B;
    mnConfig.m = tilingData_.matmulBaseParams.M;
    mnConfig.n = tilingData_.matmulBaseParams.N;
    mnConfig.k = tilingData_.matmulBaseParams.K;
}

template <typename ComputeType>
__aicore__ inline void SymmetricMatmulProcess<ComputeType>::Process()
{
    Process_();
}

template <typename ComputeType>
__aicore__ inline void SymmetricMatmulProcess<ComputeType>::Process_()
{
    mnConfig.singleM = tilingData_.matmulBaseParams.singleM;
    mnConfig.singleN = tilingData_.matmulBaseParams.singleN;

    uint32_t dimM = Ceil(mnConfig.m, mnConfig.singleM);
    uint32_t dimN = Ceil(mnConfig.n, mnConfig.singleN);
    mnConfig.blockDimM = dimM;
    mnConfig.blockDimN = dimN;

    uint32_t curBlock = coreIdx;
    int curRow = 0;
    int accumTiles = 0; // 前序累加tiles(不包含本行)
    while (curBlock < tilingData_.matmulBaseParams.validTileNum) {
        for (int row = curRow; row < dimM * mnConfig.batch; ++row) {
            // TODO: 方形tile才可以保证第row行有(row + 1)个tile
            if (accumTiles + (row % dimM + 1) > curBlock) {
                curRow = row;
                break;
            }
            accumTiles += (row % dimM + 1);
        }
        mnConfig.batchIdx = curRow / dimM;
        mnConfig.mIdx = curRow % dimM;
        mnConfig.nIdx = curBlock - accumTiles;

        computeOp.MMCompute(mnConfig);
        curBlock += tilingData_.matmulBaseParams.usedCoreNum;
    }
}

template <typename mmType, typename AT, typename CT, bool transB>
class SymmetricMatmulCompute {
public:
    __aicore__ inline SymmetricMatmulCompute(mmType& mm, TPipe& pipe, SymmetricMatmulTilingData& tilingData)
        : mm_(mm), pipe_(pipe), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR y, GM_ADDR workspace);

    __aicore__ inline void MMCompute(const MNConfig& mnConfig);

    __aicore__ inline void CopyInSrc()
    {
        // 从GM搬运real_rows * curSingleN到ub，inner轴对齐到curSingleN,右侧补零
        DataCopyExtParams copyParams;
        // 实际的行数
        copyParams.blockCount = realRows;
        // 这里的单位是字节，即Byte
        copyParams.blockLen = curSingleN * sizeof(float);
        // 源操作数，相邻连续数据块的间隔（前面一个数据块的尾与后面数据块的头的间隔），如果源操作数的逻辑位置为VECIN/VECOUT，则单位为dataBlock(32Bytes),
        // 如果源操作数的逻辑位置为GM,则单位为Byte
        copyParams.srcStride = (tilingData_.matmulBaseParams.singleN - curSingleN) * sizeof(float);
        // 目的操作数，相邻连续数据块间的间隔（前面一个数据块的尾与后面数据块的头的间隔），如果目的操作数的逻辑位置为VECIN/VECOUT，则单位为dataBlock(32Bytes)，如果目的操作数的逻辑位置为GM，则单位为Byte
        copyParams.dstStride = 0;

        DataCopyPadExtParams<float> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.paddingValue = 0;
        padParams.rightPadding = 0;

        DataCopyPad(srcTensor, workspaceGm_[static_cast<uint64_t>(offsetM) * tilingData_.matmulBaseParams.singleN],
                    copyParams, padParams);
    }

    __aicore__ inline void CopyOut(const MNConfig& mnConfig, const LocalTensor<AT>& src, bool needTrans)
    {
        if (needTrans) { // 把[tile_N, tile_M] shape tile搬运到[cuN, cuM] position
            DataCopyExtParams copyParams;
            copyParams.blockCount = curSingleN;
            copyParams.blockLen = realRows * sizeof(AT);
            copyParams.srcStride = 0;
            copyParams.dstStride = (mnConfig.n - realRows) * sizeof(AT);
            DataCopyPad(yGm_[mnConfig.batchIdx * mnConfig.m * mnConfig.n + cuN * mnConfig.n + (cuM + offsetM)], src,
                        copyParams);
        } else { // 把[tile_M, tile_N] shape tile搬运到[cuM, cuN] position
            DataCopyExtParams copyParams;
            copyParams.blockCount = realRows;
            copyParams.blockLen = curSingleN * sizeof(AT);
            copyParams.srcStride = 0;
            copyParams.dstStride = (mnConfig.n - curSingleN) * sizeof(AT);
            DataCopyPad(yGm_[mnConfig.batchIdx * mnConfig.m * mnConfig.n + (cuM + offsetM) * mnConfig.n + cuN], src,
                        copyParams);
        }
    }

private:
    // matmul operator
    mmType& mm_;
    // memory manager
    TPipe& pipe_;
    // tiling
    SymmetricMatmulTilingData& tilingData_;

    // inputs & workspace & outputs
    GlobalTensor<AT> aGm_;
    GlobalTensor<AT> yGm_;
    GlobalTensor<CT> workspaceGm_;

    TBuf<> srcBuf;
    TBuf<> transBuf;
    TBuf<> workBuf;

    int NUMS_PER_LOOP = 0;
    const int WORKSPACE_NUM = 48 * 256;

    LocalTensor<CT> srcTensor;
    LocalTensor<CT> transTensor;
    LocalTensor<AT> transDstTensor;
    LocalTensor<AT> dstTensor;
    LocalTensor<CT> workspaceTensor;
    LocalTensor<uint8_t> shareTensor;

    // offset for matmul
    uint32_t curSingleM;
    uint32_t curSingleN;
    uint32_t cuM;
    uint32_t cuN;

    uint32_t xOffset;
    uint32_t wOffset;

    // offset for vec loop
    uint32_t offsetM;
    uint32_t rowsPerLoop;
    uint32_t realRows;
};

template <typename mmType, typename AT, typename CT, bool transB>
__aicore__ inline void SymmetricMatmulCompute<mmType, AT, CT, transB>::Init(GM_ADDR a, GM_ADDR y, GM_ADDR workspace)
{
    aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ AT*>(a));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ AT*>(y));

    // workspace offset: elements count
    const auto workspaceOffset = GetBlockIdx() * tilingData_.matmulBaseParams.singleM *
                                 tilingData_.matmulBaseParams.singleN;
    workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ CT*>(workspace) + workspaceOffset);
    NUMS_PER_LOOP = tilingData_.matmulBaseParams.transMSize * tilingData_.matmulBaseParams.transNSize;
    pipe_.InitBuffer(srcBuf, NUMS_PER_LOOP * sizeof(CT));
    pipe_.InitBuffer(transBuf, NUMS_PER_LOOP * sizeof(CT));
    pipe_.InitBuffer(workBuf, WORKSPACE_NUM * sizeof(CT));
}

template <typename mmType, typename AT, typename CT, bool transB>
__aicore__ inline void SymmetricMatmulCompute<mmType, AT, CT, transB>::MMCompute(const MNConfig& mnConfig)
{
    curSingleN = mnConfig.singleN;
    cuN = mnConfig.nIdx * mnConfig.singleN;
    // if (mnConfig.nIdx == mnConfig.blockDimN - 1) {
    //     curSingleN = mnConfig.n - cuN;
    // }
    curSingleM = mnConfig.singleM;
    cuM = mnConfig.mIdx * curSingleM;
    // if (mnConfig.mIdx == mnConfig.blockDimM - 1) {
    //     curSingleM = mnConfig.m - cuM;
    // }
    // calc offset for this basic block
    xOffset = mnConfig.batchIdx * mnConfig.m * mnConfig.k + cuM * mnConfig.k;

    if (transB) { // [n, k]
        wOffset = mnConfig.batchIdx * mnConfig.n * mnConfig.k + cuN * mnConfig.k;
    } else { // [k, n]
        wOffset = mnConfig.batchIdx * mnConfig.n * mnConfig.k + cuN;
    }

    // 注意，这里的gemm结果存放到workspace里，输出C矩阵的N需要设置成singeN，这样的话，向gm里写入tensorc时，每一行跳singeN这么多个元素
    mm_.SetOrgShape(mnConfig.m, mnConfig.n, mnConfig.k, mnConfig.k, tilingData_.matmulBaseParams.singleN);
    mm_.SetSingleShape(curSingleM, curSingleN, mnConfig.k);
    mm_.SetTensorA(aGm_[xOffset], false);
    mm_.SetTensorB(aGm_[wOffset], transB);
    // 这里使用同步模式，等待结果ready
    // 结果写入到该core对应的workspace位置
    mm_.template IterateAll<true>(workspaceGm_[0], 0);

    ////////////////////// 进行trans计算： load c -> trans -> cast to bf16 -> 写回gm
    rowsPerLoop = tilingData_.matmulBaseParams.transMSize;
    srcTensor = srcBuf.Get<CT>(rowsPerLoop * curSingleN);
    transTensor = transBuf.Get<CT>(rowsPerLoop * curSingleN);
    transDstTensor = transTensor.template ReinterpretCast<AT>();
    dstTensor = srcTensor.template ReinterpretCast<AT>();

    workspaceTensor = workBuf.Get<CT>(WORKSPACE_NUM);
    shareTensor = workspaceTensor.template ReinterpretCast<uint8_t>();

    const auto loopCount = curSingleM / rowsPerLoop;

    event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_MTE2>());
    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_V>());
    event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE3>());
    for (int idx = 0; idx < loopCount; ++idx) {
        if (idx > 0) {
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        }
        // 执行本次循环前，M方向的offset
        offsetM = idx * rowsPerLoop;
        // 本次循环实际有效的rows
        realRows = rowsPerLoop;
        // 获取对齐到32B的ub tensor
        const auto elementNum = realRows * curSingleN;

        CopyInSrc();

        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

        if (mnConfig.mIdx != mnConfig.nIdx) {
            ConfusionTranspose<CT>(transTensor, srcTensor, /*LocalTensor<uint8_t>*/ shareTensor,
                                   /*TransposeType*/ AscendC::TransposeType::TRANSPOSE_ND2ND_ONLY,
                                   tilingData_.transTilingData);
            PipeBarrier<PIPE_V>();
            if constexpr (IsSameType<AT, float>::value) {
                transDstTensor = transTensor;
                dstTensor = srcTensor;
            } else {
                Cast(transDstTensor, transTensor, RoundMode::CAST_RINT, elementNum);
                PipeBarrier<PIPE_V>();
                Cast(dstTensor, srcTensor, RoundMode::CAST_RINT, elementNum);
                PipeBarrier<PIPE_V>();
            }

            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);

            CopyOut(mnConfig, dstTensor, /*needTrans*/ false);
            CopyOut(mnConfig, transDstTensor, /*needTrans*/ true);
        } else { // 对角线上的块，不需要trans
            if constexpr (IsSameType<AT, float>::value) {
                dstTensor = srcTensor;
            } else {
                Cast(dstTensor, srcTensor, RoundMode::CAST_RINT, elementNum);
                PipeBarrier<PIPE_V>();
            }

            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);

            CopyOut(mnConfig, dstTensor, /*needTrans*/ false);
        }

        if (idx < loopCount - 1) {
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        }
    }
}

} // namespace mlp_ops_batch_symmetric_matmul

#endif
