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
 * \file gru_fp32_vector.h
 * \brief
 */

__aicore__ inline void CopyGateFromWorkspace(LocalTensor<float>& ub, GlobalTensor<float>& gm, int64_t offset,
                                             int64_t calcM, int64_t calcN, int64_t rowLen)
{
    DataCopyParams dataCopyParams;
    dataCopyParams.blockCount = calcM;
    dataCopyParams.blockLen = calcN * sizeof(float);
    dataCopyParams.srcStride = (rowLen - calcN) * sizeof(float);
    dataCopyParams.dstStride = 0;

    DataCopyPadParams padParams;
    padParams.isPad = true;
    padParams.leftPadding = 0;
    padParams.rightPadding = this->Ceil(calcN, this->floatCalBlockSize) * this->floatCalBlockSize - calcN;
    padParams.paddingValue = 0;

    DataCopyPad(ub, gm[offset], dataCopyParams, padParams);
}

__aicore__ inline void CopyFormHGm(LocalTensor<float>& ub, GlobalTensor<T>& gm, int64_t offset, int64_t calcM,
                                   int64_t calcN, int64_t rowLen)
{
    if constexpr (std::is_same_v<T, half>) {
        DataCopyParams dataCopyParams;
        dataCopyParams.blockCount = calcM;
        dataCopyParams.blockLen = calcN * sizeof(half);
        dataCopyParams.srcStride = (rowLen - calcN) * sizeof(half);
        dataCopyParams.dstStride = 0;

        DataCopyPadParams padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = this->Ceil(calcN, this->calBlockSize) * this->calBlockSize - calcN;
        padParams.paddingValue = 0;

        auto ubH = this->ubFp16;
        DataCopyPad(ubH, gm[offset], dataCopyParams, padParams);
        SyncM2toV();
        for (int i = 0; i < calcM; i++) {
            Cast(ub[this->Ceil(calcN, ALIGN_8_BYTES) * ALIGN_8_BYTES * i],
                 ubH[this->Ceil(calcN, ALIGN_16_BYTES) * ALIGN_16_BYTES * i], RoundMode::CAST_NONE, calcN);
            SyncVtoS();
        }
    } else {
        DataCopyParams dataCopyParams;
        dataCopyParams.blockCount = calcM;
        dataCopyParams.blockLen = calcN * sizeof(float);
        dataCopyParams.srcStride = (rowLen - calcN) * sizeof(float);
        dataCopyParams.dstStride = 0;

        DataCopyPadParams padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = this->Ceil(calcN, this->calBlockSize) * this->calBlockSize - calcN;
        padParams.paddingValue = 0;

        DataCopyPad(ub, gm[offset], dataCopyParams, padParams);
    }
}

__aicore__ inline void CopyToOutput(GlobalTensor<T>& gm, LocalTensor<float>& ub, int64_t offset, int64_t calcM,
                                    int64_t calcN, int64_t rowLen)
{
    if constexpr (std::is_same_v<T, half>) {
        auto ubH = this->ubFp16;
        for (int i = 0; i < calcM; i++) {
            Cast(ubH[this->Ceil(calcN, ALIGN_16_BYTES) * ALIGN_16_BYTES * i],
                 ub[this->Ceil(calcN, ALIGN_8_BYTES) * ALIGN_8_BYTES * i], RoundMode::CAST_RINT, calcN);
            SyncVtoS();
        }
        DataCopyParams dataCopyParams;
        dataCopyParams.blockCount = calcM;
        dataCopyParams.blockLen = calcN * sizeof(half);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = (rowLen - calcN) * sizeof(half);

        DataCopyPad(gm[offset], ubH, dataCopyParams);
    } else {
        DataCopyParams dataCopyParams;
        dataCopyParams.blockCount = calcM;
        dataCopyParams.blockLen = calcN * sizeof(float);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = (rowLen - calcN) * sizeof(float);

        DataCopyPad(gm[offset], ub, dataCopyParams);
    }
}

__aicore__ inline void CopyBiasFromGM(LocalTensor<float>& ub, GlobalTensor<T>& gm, int64_t offset, int64_t calcM,
                                      int64_t calcN)
{
    int64_t alignedCalcN = this->Ceil(calcN, this->calBlockSize) * this->calBlockSize;
    int64_t calcSizeAlign = calcM * alignedCalcN;

    if constexpr (std::is_same_v<T, half>) {
        DataCopyParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = calcN * sizeof(half);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        DataCopyPadParams padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = alignedCalcN - calcN;
        padParams.paddingValue = 0;

        auto ubH = this->ubFp16;
        for (int64_t i = 0; i < calcM; i++) {
            DataCopyPad(ubH[i * alignedCalcN], gm[offset], dataCopyParams, padParams);
        }
        SyncM2toV();
        Cast(ub, ubH, RoundMode::CAST_NONE, calcSizeAlign);
        SyncVtoM3();
    } else {
        DataCopyParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = calcN * sizeof(float);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        DataCopyPadParams padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = alignedCalcN - calcN;
        padParams.paddingValue = 0;

        for (int64_t i = 0; i < calcM; i++) {
            DataCopyPad(ub[i * alignedCalcN], gm[offset], dataCopyParams, padParams);
        }
    }
}

__aicore__ inline int64_t GetInputMMRowOffset(int64_t seqIdx)
{
    int64_t offset = 0;
    for (int64_t i = 0; i < seqIdx; i++) {
        offset += this->inputGm.batchSizesGm.GetValue(i);
    }
    return offset;
}

__aicore__ inline void ProcessVectorOnce(int64_t tIdx, int64_t mIdx, int64_t nIdx, int64_t vecMIndx, int64_t vecNIndx)
{
    bool isTailM = (vecMIndx == this->tiling->mCnt - 1);
    bool isTailN = (vecNIndx == this->tiling->nCnt - 1);
    auto curCoreM = isTailM ? this->tiling->singleCoreMTail : this->tiling->singleCoreM;
    auto curCoreN = isTailN ? this->tiling->singleCoreNTail : this->tiling->singleCoreN;

    // 核内，当前UB计算的M、N大小
    int64_t calcM = (mIdx == this->Ceil(curCoreM, this->tiling->baseM) - 1) ? (curCoreM - mIdx * this->tiling->baseM) :
                                                                              this->tiling->baseM;
    int64_t calcN = (nIdx == this->Ceil(curCoreN, this->tiling->baseN) - 1) ? (curCoreN - nIdx * this->tiling->baseN) :
                                                                              this->tiling->baseN;
    // 对齐后的实际计算长度
    int64_t calcSizeAlign = calcM * this->Ceil(calcN, this->calBlockSize) * this->calBlockSize;

    // 全局偏移计算
    auto coreStartM = vecMIndx * this->tiling->singleCoreM; //  核起始行
    auto blockStartM = mIdx * this->tiling->baseM;          //  UB内起始行
    auto allStartM = coreStartM + blockStartM;              //  总的起始行

    auto coreStartN = vecNIndx * this->tiling->singleCoreN; //  核起始列
    auto blockStartN = nIdx * this->tiling->baseN;          //  UB内起始列
    auto allStartN = coreStartN + blockStartN;              //  总的起始列

    int64_t seqIdx = (this->tiling->direction == 1) ? (this->tiling->timeStep - 1 - tIdx) : tIdx;
    //  gm里的门偏移
    auto curBatch = this->tiling->batch;
    if (this->tiling->isSeqLength != 0) {
        curBatch = this->inputGm.batchSizesGm.GetValue(seqIdx);
        if (allStartM >= curBatch) {
            return;
        }
        if (allStartM + calcM > curBatch) {
            calcM = curBatch - allStartM;
            calcSizeAlign = calcM * this->Ceil(calcN, this->calBlockSize) * this->calBlockSize;
        }
    }

    int64_t inputMMRow;
    if (this->tiling->isSeqLength != 0) {
        inputMMRow = this->GetInputMMRowOffset(seqIdx) + allStartM;
    } else {
        inputMMRow = seqIdx * this->tiling->batch + allStartM;
    }
    int64_t hiddenMMRow = seqIdx * this->tiling->batch + allStartM;

    auto workspaceRowLen = GRU_GATE_SIZE * this->tiling->hiddenSize;
    auto inputGateR = inputMMRow * workspaceRowLen + allStartN;
    auto inputGateZ = inputMMRow * workspaceRowLen + allStartN + this->tiling->hiddenSize;
    auto inputGateN = inputMMRow * workspaceRowLen + allStartN + 2 * this->tiling->hiddenSize;

    auto hiddenGateR = hiddenMMRow * workspaceRowLen + allStartN;
    auto hiddenGateZ = hiddenMMRow * workspaceRowLen + allStartN + this->tiling->hiddenSize;
    auto hiddenGateN = hiddenMMRow * workspaceRowLen + allStartN + 2 * this->tiling->hiddenSize;
    //  h_prev偏移 [B,H]
    auto hPrevAddr = allStartM * this->tiling->hiddenSize + allStartN;

    //  输出偏移
    auto baseOut = tIdx * this->tiling->batch * this->tiling->hiddenSize + allStartM * this->tiling->hiddenSize +
                   allStartN;
    auto compactBaseOut = inputMMRow * this->tiling->hiddenSize + allStartN;
    if (this->tiling->direction == 1) {
        baseOut = (this->tiling->timeStep - tIdx - 1) * this->tiling->batch * this->tiling->hiddenSize +
                  allStartM * this->tiling->hiddenSize + allStartN;
    }

    //  不定长:outHGm紧凑，直接写allStartM*H + allStartN
    if (this->tiling->isSeqLength != 0) {
        baseOut = allStartM * this->tiling->hiddenSize + allStartN;
    }
    auto outputRowLen = this->tiling->hiddenSize;

    PipeBarrier<PIPE_V>();

    //  重置门 r
    auto ubInputR = this->ubLocal1;
    auto ubHiddenR = this->ubLocal2;
    auto ubResetGate = this->ubLocal3;

    CopyGateFromWorkspace(ubInputR, this->outputGm.inputMMWorkspace, inputGateR, calcM, calcN, workspaceRowLen);
    CopyGateFromWorkspace(ubHiddenR, this->outputGm.hiddenMMWorkspace, hiddenGateR, calcM, calcN, workspaceRowLen);
    SyncM2toV();

    Add(ubResetGate, ubInputR, ubHiddenR, calcSizeAlign);
    Sigmoid(ubResetGate, ubResetGate, calcSizeAlign); //  r = sigmoid(i_r + h_r)  Ub3
    SyncVtoM3();
    SyncVtoM2();
    if (this->tiling->isTraining == 1) {
        CopyToOutput(this->outputGm.outRGm, ubResetGate, compactBaseOut, calcM, calcN, outputRowLen);
        SyncM3toM2();
    }

    //  更新门 z
    auto ubInputZ = this->ubLocal1;
    auto ubHiddenZ = this->ubLocal2;
    auto ubUpdateGate = this->ubLocal4;

    CopyGateFromWorkspace(ubInputZ, this->outputGm.inputMMWorkspace, inputGateZ, calcM, calcN, workspaceRowLen);
    CopyGateFromWorkspace(ubHiddenZ, this->outputGm.hiddenMMWorkspace, hiddenGateZ, calcM, calcN, workspaceRowLen);
    SyncM2toV();

    Add(ubUpdateGate, ubInputZ, ubHiddenZ, calcSizeAlign);
    Sigmoid(ubUpdateGate, ubUpdateGate, calcSizeAlign); // z = sigmoid(i_z + h_z)  Ub4
    SyncVtoM3();
    SyncVtoM2();
    if (this->tiling->isTraining == 1) {
        CopyToOutput(this->outputGm.outZGm, ubUpdateGate, compactBaseOut, calcM, calcN, outputRowLen);
        SyncM3toM2();
    }

    //  new_gate
    auto ubInputN = this->ubLocal1;
    auto ubHiddenN = this->ubLocal2;
    auto ubNewGate = this->ubLocal5;

    CopyGateFromWorkspace(ubInputN, this->outputGm.inputMMWorkspace, inputGateN, calcM, calcN, workspaceRowLen);
    CopyGateFromWorkspace(ubHiddenN, this->outputGm.hiddenMMWorkspace, hiddenGateN, calcM, calcN, workspaceRowLen);
    PipeBarrier<PIPE_ALL>();

    //  反向输出h_n 存疑？
    if (this->tiling->isTraining == 1) {
        CopyToOutput(this->outputGm.outNHGm, ubHiddenN, compactBaseOut, calcM, calcN, outputRowLen);
        SyncM3toV();
    }

    Mul(ubHiddenN, ubResetGate, ubHiddenN, calcSizeAlign);
    Add(this->ubLocal1, ubInputN, ubHiddenN, calcSizeAlign);
    //  n = tanh(i_n + r * h_n) Ub5 —— 自适应精度版（小值域衰减场景，见 TanhAdaptive 注释）
    TanhAdaptive(ubNewGate, this->ubLocal1, calcSizeAlign);
    SyncVtoS();
    if (this->tiling->isTraining == 1) {
        CopyToOutput(this->outputGm.outNGm, ubNewGate, compactBaseOut, calcM, calcN, outputRowLen);
        SyncM3toM2();
    }

    //  h_t
    auto ubHPrev = this->ubLocal3;
    CopyFormHGm(ubHPrev, this->inputGm.initHGm, hPrevAddr, calcM, calcN, outputRowLen);
    SyncM2toV();

    auto ubHt = this->ubLocal1;
    auto ubBufTemp = this->ubLocal2;

    //  1 - z
    Duplicate(ubBufTemp, 1.0f, calcSizeAlign);
    Sub(ubBufTemp, ubBufTemp, ubUpdateGate, calcSizeAlign);
    //  (1 - z) * new_gate
    Mul(ubBufTemp, ubBufTemp, ubNewGate, calcSizeAlign);
    //  z * h_prev
    Mul(ubHt, ubUpdateGate, ubHPrev, calcSizeAlign);
    //  (1 - z) * new_gate + z * h_t
    Add(ubHt, ubHt, ubBufTemp, calcSizeAlign);
    SyncVtoM3();
    CopyToOutput(this->outputGm.outHGm, ubHt, baseOut, calcM, calcN, outputRowLen);
    CopyToOutput(this->outputGm.outYGm, ubHt, compactBaseOut, calcM, calcN, outputRowLen);
    PipeBarrier<PIPE_ALL>();
}

// --------------------------------------------------------------------------------------------
// TanhAdaptive：自适应精度 tanh。3510 代际（Ascend950）使用
// adv_api/math TanhConfig{SUBSECTION_COMPENSATION} 分段补偿算法——basic Tanh（INTRINSIC）
// 有 ~1e-8 绝对精度底，n 门值衰减到 ~2e-5 时相对误差达 50%，经 (1-z)·δn 注入 h 形成恒定
// 输出噪声底，小值域精度不足；补偿版 |x|≤0.55 走 x·P(x²) minimax 拟合，其余走
// (e^2x-1)/(e^2x+1)，Compare+Select 硬切换。其余代际（910b/910_93 等）TanhConfig 不可用，
// 走通用 Tanh 实现（与 adv_api/math/tanh.h 门控一致）。
// ⚠ 补偿版要求 dst 与 src 不重叠（调用点源写 ubLocal1，输出写 ubNewGate）；
// AIC 上为空操作（本调用位于 AIV 向量段）。
// --------------------------------------------------------------------------------------------
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    static constexpr AscendC::TanhConfig GG_TANH_HP_CFG = {AscendC::TanhAlgo::SUBSECTION_COMPENSATION};

    __aicore__ inline void TanhAdaptive(LocalTensor<float>& dst, LocalTensor<float>& src, int64_t n)
    {
        Tanh<float, false, GG_TANH_HP_CFG>(dst, src, static_cast<uint32_t>(n));
    }
#else
    __aicore__ inline void TanhAdaptive(LocalTensor<float>& dst, LocalTensor<float>& src, int64_t n)
    {
        Tanh<float, false>(dst, src, static_cast<uint32_t>(n));
    }
#endif

__aicore__ inline void ProcessVectorInitH(int64_t mIdx, int64_t nIdx, int64_t vecMIndx, int64_t vecNIndx)
{
    bool isTailM = (vecMIndx == this->tiling->mCnt - 1);
    bool isTailN = (vecNIndx == this->tiling->nCnt - 1);
    auto curCoreM = isTailM ? this->tiling->singleCoreMTail : this->tiling->singleCoreM;
    auto curCoreN = isTailN ? this->tiling->singleCoreNTail : this->tiling->singleCoreN;

    // 核内，当前UB计算的M、N大小
    int64_t calcN = (nIdx == this->Ceil(curCoreN, this->tiling->baseN) - 1) ? (curCoreN - nIdx * this->tiling->baseN) :
                                                                              this->tiling->baseN;
    int64_t calcM = (mIdx == this->Ceil(curCoreM, this->tiling->baseM) - 1) ? (curCoreM - mIdx * this->tiling->baseM) :
                                                                              this->tiling->baseM;
    // 对齐后的实际计算长度
    int64_t calcSizeAlign = calcM * this->Ceil(calcN, this->calBlockSize) * this->calBlockSize;

    // 全局偏移计算
    auto coreStartM = vecMIndx * this->tiling->singleCoreM; //  核起始行
    auto blockStartM = mIdx * this->tiling->baseM;          //  UB内起始行
    auto allStartM = blockStartM + coreStartM;              //  总的起始行

    auto coreStartN = vecNIndx * this->tiling->singleCoreN; //  核起始列
    auto blockStartN = nIdx * this->tiling->baseN;          //  UB内起始列
    auto allStartN = coreStartN + blockStartN;              //  总的起始列

    int64_t seqIdx = (this->tiling->direction == 1) ? (this->tiling->timeStep - 1) : 0;
    if (this->tiling->isSeqLength != 0) {
        int64_t curBatch = this->inputGm.batchSizesGm.GetValue(seqIdx);
        if (allStartM >= curBatch) {
            return;
        }
        if (calcM + allStartM > curBatch) {
            calcM = curBatch - allStartM;
            calcSizeAlign = calcM * this->Ceil(calcN, this->calBlockSize) * this->calBlockSize;
        }
    }

    int64_t inputMMRow;
    if (this->tiling->isSeqLength != 0) {
        inputMMRow = this->GetInputMMRowOffset(seqIdx) + allStartM;
    } else {
        inputMMRow = this->tiling->batch * seqIdx + allStartM;
    }

    auto workspaceRowLen = GRU_GATE_SIZE * this->tiling->hiddenSize;
    auto inputGateR = inputMMRow * workspaceRowLen + allStartN;
    auto inputGateZ = inputMMRow * workspaceRowLen + allStartN + this->tiling->hiddenSize;
    auto inputGateN = inputMMRow * workspaceRowLen + allStartN + 2 * this->tiling->hiddenSize;

    auto biasHiddenR = allStartN;
    auto biasHiddenZ = allStartN + this->tiling->hiddenSize;
    auto biasHiddenN = allStartN + 2 * this->tiling->hiddenSize;

    int64_t tIdx = 0;
    if (this->tiling->direction == 1) {
        tIdx = this->tiling->timeStep - 1;
    }
    auto baseOut = tIdx * this->tiling->batch * this->tiling->hiddenSize + allStartM * this->tiling->hiddenSize +
                   allStartN;

    //  不定长:outHGm紧凑，直接写allStartM*H + allStartN
    if (this->tiling->isSeqLength != 0) {
        baseOut = allStartM * this->tiling->hiddenSize + allStartN;
    }

    auto compactBaseOut = inputMMRow * this->tiling->hiddenSize + allStartN;

    auto outputRowLen = this->tiling->hiddenSize;
    PipeBarrier<PIPE_V>();

    //  sigmod(input_r + bh)
    auto ubInputR = this->ubLocal1;
    auto ubHiddenR = this->ubLocal2;
    auto ubResetGate = this->ubLocal3;

    CopyGateFromWorkspace(ubInputR, this->outputGm.inputMMWorkspace, inputGateR, calcM, calcN, workspaceRowLen);
    if (this->tiling->isBias == 1) {
        CopyBiasFromGM(ubHiddenR, this->inputGm.biasHiddenGm, biasHiddenR, calcM, calcN);
    } else {
        Duplicate(ubHiddenR, 0.0f, calcSizeAlign);
    }
    SyncM2toV();

    Add(ubResetGate, ubInputR, ubHiddenR, calcSizeAlign);
    Sigmoid(ubResetGate, ubResetGate, calcSizeAlign);
    SyncVtoS();
    if (this->tiling->isTraining == 1) {
        CopyToOutput(this->outputGm.outRGm, ubResetGate, compactBaseOut, calcM, calcN, outputRowLen);
        SyncM3toM2();
    }

    //  sigmoid(input_z + bh)
    auto ubInputZ = this->ubLocal1;
    auto ubHiddenZ = this->ubLocal2;
    auto ubUpdateGate = this->ubLocal4;

    CopyGateFromWorkspace(ubInputZ, this->outputGm.inputMMWorkspace, inputGateZ, calcM, calcN, workspaceRowLen);
    if (this->tiling->isBias == 1) {
        CopyBiasFromGM(ubHiddenZ, this->inputGm.biasHiddenGm, biasHiddenZ, calcM, calcN);
    } else {
        Duplicate(ubHiddenZ, 0.0f, calcSizeAlign);
    }
    SyncM2toV();

    Add(ubUpdateGate, ubInputZ, ubHiddenZ, calcSizeAlign);
    Sigmoid(ubUpdateGate, ubUpdateGate, calcSizeAlign);
    SyncVtoS();
    if (this->tiling->isTraining == 1) {
        CopyToOutput(this->outputGm.outZGm, ubUpdateGate, compactBaseOut, calcM, calcN, outputRowLen);
        SyncM3toM2();
    }

    //  tanh(input_n)
    auto ubInputN = this->ubLocal1;
    auto ubHiddenN = this->ubLocal2;
    auto ubNewGate = this->ubLocal5;

    CopyGateFromWorkspace(ubInputN, this->outputGm.inputMMWorkspace, inputGateN, calcM, calcN, workspaceRowLen);
    if (this->tiling->isBias == 1) {
        CopyBiasFromGM(ubHiddenN, this->inputGm.biasHiddenGm, biasHiddenN, calcM, calcN);
    } else {
        Duplicate(ubHiddenN, 0.0f, calcSizeAlign);
    }
    SyncM2toS();

    if (this->tiling->isTraining == 1) {
        CopyToOutput(this->outputGm.outNHGm, ubHiddenN, compactBaseOut, calcM, calcN, outputRowLen);
        SyncM3toV();
    }

    Mul(ubHiddenN, ubResetGate, ubHiddenN, calcSizeAlign);
    Add(this->ubLocal1, ubInputN, ubHiddenN, calcSizeAlign);
    TanhAdaptive(ubNewGate, this->ubLocal1, calcSizeAlign);
    SyncVtoS();
    if (this->tiling->isTraining == 1) {
        CopyToOutput(this->outputGm.outNGm, ubNewGate, compactBaseOut, calcM, calcN, outputRowLen);
        SyncM3toV();
    }

    //  h_t = (1-z) * n
    auto ubHt = this->ubLocal1;
    auto ubBufTemp = this->ubLocal2;

    Duplicate(ubBufTemp, 1.0f, calcSizeAlign);
    Sub(ubBufTemp, ubBufTemp, ubUpdateGate, calcSizeAlign);
    Mul(ubHt, ubBufTemp, ubNewGate, calcSizeAlign);
    SyncVtoS();

    CopyToOutput(this->outputGm.outHGm, ubHt, baseOut, calcM, calcN, outputRowLen);
    CopyToOutput(this->outputGm.outYGm, ubHt, compactBaseOut, calcM, calcN, outputRowLen);
}

__aicore__ inline void ProcessVector(int64_t tIdx)
{
    auto CoreIndex = GetBlockIdx();
    int64_t vecMIndx = CoreIndex / this->tiling->nCnt;
    int64_t vecNIndx = CoreIndex % this->tiling->nCnt;
    if (vecMIndx >= this->tiling->mCnt || vecNIndx >= this->tiling->nCnt) {
        return;
    }

    //  判断是否是M、N方向上的尾块
    bool isTailN = (vecNIndx == this->tiling->nCnt - 1);
    bool isTailM = (vecMIndx == this->tiling->mCnt - 1);

    //  当前核处理的M、N
    auto curCoreM = isTailM ? this->tiling->singleCoreMTail : this->tiling->singleCoreM;
    auto curCoreN = isTailN ? this->tiling->singleCoreNTail : this->tiling->singleCoreN;

    //  核内切UB的次数
    int64_t coreLoopN = this->Ceil(curCoreN, this->tiling->baseN);
    int64_t coreLoopM = this->Ceil(curCoreM, this->tiling->baseM);

    for (int64_t j = 0; j < coreLoopM; ++j) {
        for (int64_t k = 0; k < coreLoopN; ++k) {
            ProcessVectorOnce(tIdx, j, k, vecMIndx, vecNIndx);
        }
    }
}
