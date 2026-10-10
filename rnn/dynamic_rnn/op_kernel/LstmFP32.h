/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file LstmFP32.h
 * \brief
 */
#ifndef _ASCENDC_LSTMFP32_H_
#define _ASCENDC_LSTMFP32_H_

#include "dynamic_rnn_common.h"

// 高精度输入 GEMM 的 UB 内视图与搬运参数，供分步 helper 复用。
struct LstmHiAccLocals {
    AscendC::LocalTensor<float> accA;
    AscendC::LocalTensor<float> accB;
    AscendC::LocalTensor<float> corrBuf;
    AscendC::LocalTensor<float> xBuf;
    AscendC::LocalTensor<float> pBuf;
    AscendC::LocalTensor<float> blkBuf;
    AscendC::LocalTensor<float> biasBuf;
    AscendC::DataCopyParams cpCol;
    AscendC::DataCopyParams cpX;
    AscendC::DataCopyPadParams ppCol;
    AscendC::DataCopyPadParams ppX;
};

// 高精度输入 GEMM 单次列/行分块的处理参数。
struct LstmHiAccRun {
    int64_t rowBeg = 0;  // 本核负责的首行
    int64_t g0 = 0;      // 行批在核内的偏移
    int64_t gRows = 0;   // 本批实际行数
    int64_t c0 = 0;      // 列分块起始列
    int64_t cnt = 0;     // 本列分块实际列数
    int64_t cntAl = 0;   // 本列分块对齐后列数
    int64_t kBlk = 0;    // W 行块大小
    int64_t kEnd = 0;    // K 方向总长度
    int64_t nKBlk = 0;   // K 方向分块数
    int64_t hidden4 = 0; // 4 倍隐层宽度
};

template <typename T>
class LstmMmSplitNDNDFP32 : public LstmMmSplitNDNDBase<T> {
public:
    __aicore__ inline LstmMmSplitNDNDFP32() = default;
    __aicore__ inline void Process();

protected:
    __aicore__ inline void ProcessInputMM();
    __aicore__ inline void ProcessInputMMHighAcc();
    __aicore__ inline void HiAccInitLocals(int64_t rowBatch, int64_t cch, int64_t kAl, int64_t inputSize,
                                           LstmHiAccLocals& lc);
    __aicore__ inline void HiAccLoadInputRows(const LstmHiAccRun& run, int64_t kAl, int64_t inputSize, int64_t batch,
                                              LstmHiAccLocals& lc);
    __aicore__ inline void HiAccZeroAccumulators(const LstmHiAccRun& run, LstmHiAccLocals& lc);
    __aicore__ inline void HiAccAccumulateBlocks(const LstmHiAccRun& run, int64_t kAl, LstmHiAccLocals& lc);
    __aicore__ inline void HiAccPrefetchWBlock(const LstmHiAccRun& run, int64_t bi, LstmHiAccLocals& lc);
    __aicore__ inline void HiAccInnerBlockAcc(const LstmHiAccRun& run, const AscendC::LocalTensor<float>& wRow,
                                              int64_t bi, int64_t kAl, LstmHiAccLocals& lc);
    __aicore__ inline void HiAccCombineBlock(const LstmHiAccRun& run, bool useB, LstmHiAccLocals& lc);
    __aicore__ inline void HiAccWriteWorkspaceRows(const LstmHiAccRun& run, LstmHiAccLocals& lc);
    __aicore__ inline void ProcessHiddenMM(int64_t tIdx);
    __aicore__ inline void ProcessVectorOnce(int64_t tIdx, int64_t mIdx, int64_t nIdx, AscendC::GlobalTensor<T>& mixGm);
    __aicore__ inline void ProcessVectorGateF(int64_t tIdx, int64_t mIdx, int64_t nIdx,
                                              AscendC::GlobalTensor<T>& mixGm);
    __aicore__ inline void ProcessVectorGateIJ(int64_t tIdx, int64_t mIdx, int64_t nIdx,
                                               AscendC::GlobalTensor<T>& mixGm);
    __aicore__ inline void ProcessVectorCellOutput(int64_t tIdx, int64_t mIdx, int64_t nIdx,
                                                   AscendC::GlobalTensor<T>& mixGm);
    __aicore__ inline void ProcessVectorInitHC(int64_t mIdx, int64_t nIdx, AscendC::GlobalTensor<T>& mixGm);
    __aicore__ inline void ProcessVector(int64_t tIdx);
    __aicore__ inline void ProcessInitalT();
    __aicore__ inline void CopyGate(AscendC::LocalTensor<T>& ub, AscendC::GlobalTensor<T>& gm, int64_t mIdx,
                                    int64_t nIdx, int64_t gateOffset);
    __aicore__ inline void CopyWithSigmoid(AscendC::LocalTensor<T>& dstUb, AscendC::GlobalTensor<T>& mixGm,
                                           int64_t mIdx, int64_t nIdx, int64_t gateOffset);
    __aicore__ inline void CopyWithSigmoidAddBias(AscendC::LocalTensor<float>& dstUb,
                                                  AscendC::GlobalTensor<float>& mixGm, int64_t mIdx, int64_t nIdx,
                                                  int64_t gateOffset);
    __aicore__ inline void CopyWithTanh(AscendC::LocalTensor<T>& dstUb, AscendC::GlobalTensor<T>& mixGm, int64_t mIdx,
                                        int64_t nIdx, int64_t gateOffset);
    __aicore__ inline void CopyWithMul(AscendC::LocalTensor<T>& dstUb, AscendC::LocalTensor<T>& other,
                                       AscendC::GlobalTensor<T>& mixGm, int64_t mIdx, int64_t nIdx);
    __aicore__ inline void CopyInHC(AscendC::LocalTensor<T>& dstUb, AscendC::GlobalTensor<T>& mixGm, int64_t tIdx,
                                    int64_t mIdx, int64_t nIdx);
    __aicore__ inline void CopyInSeq(AscendC::LocalTensor<T>& dstUb, AscendC::GlobalTensor<T>& mixGm, int64_t tIdx,
                                     int64_t mIdx, int64_t nIdx);
    __aicore__ inline void CopyOutput(AscendC::GlobalTensor<T>& gm, AscendC::LocalTensor<T>& ub, int64_t tIdx,
                                      int64_t mIdx, int64_t nIdx);
    __aicore__ inline void CopyWithTanhHighPrecision(LocalTensor<T>& dstUb, GlobalTensor<T>& mixGm, int64_t mIdx,
                                                     int64_t nIdx, int64_t gateOffset, LocalTensor<T>& temp1,
                                                     LocalTensor<T>& temp2, int64_t calcSizeAlign);
    __aicore__ inline void CalcVectorBlockSize(int64_t mIdx, int64_t nIdx);
    __aicore__ inline void ProcessTanhC(LocalTensor<T>& updateC, LocalTensor<T>& temp1, int64_t tIdx, int64_t mIdx,
                                        int64_t nIdx);
    __aicore__ inline void ProcessSeqLengthUpdateC(LocalTensor<T>& updateC, int64_t tIdx, int64_t mIdx, int64_t nIdx);
    __aicore__ inline void ProcessSeqLengthUpdateH(LocalTensor<T>& updateH, int64_t tIdx, int64_t mIdx, int64_t nIdx);
    __aicore__ inline void ProcessInitSeqLengthC(LocalTensor<T>& updateC, int64_t mIdx, int64_t nIdx);
    __aicore__ inline void ProcessInitSeqLengthH(LocalTensor<T>& updateH, int64_t mIdx, int64_t nIdx);

public:
    // describe Matmul input/output dtype&format
    matmul::Matmul<matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                   matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                   matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>,
                   matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>>
        inputMM;

    matmul::Matmul<matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                   matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, T>,
                   matmul::MatmulType<AscendC::TPosition::VECCALC, CubeFormat::ND, float>>
        hiddenMM;
};

#endif
