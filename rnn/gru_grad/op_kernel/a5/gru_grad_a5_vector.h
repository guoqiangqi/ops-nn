/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gru_grad_a5_vector.h
 * \brief AIV 段：FP32 门控梯度链 + 偏置规约 + A5 新增的转置物化与输出回投。
 *
 * 本文件被 #include 进 GruGradA5Kernel<DTYPE> 类体（沿用基线 gru_grad_vector.h 的组织方式）。
 * 相对 A2/A3 基线的差异：
 *  1. CopyInRow/CopyOutRow 的 UB 行距修复：多行搬运的 UB 侧行距按 32B 块表达
 *     （DataCopyPad UB 侧 stride 单位为 32B 块，dav_c310/kernel_operator_data_copy_impl.h 实证）。
 *     blockLen 32B 对齐时走单次多行快路径（srcStride/dstStride = (行距-块长)/32 块）；
 *     非对齐尾块（"fp32尾块UB行距"缺陷类）退化为逐行搬运，保证两种 stride 语义下均正确。
 *  2. AccumulateDhPrev 改读 dhPrevF32（fp32 workspace，AIC Fixpipe 直写），
 *     与 dhFromHGm 相加后 round 回输入 dtype 写 dhPrevWs（精度路径约束 §5.2）。
 *  3. 新增 TransposeGiGhT：dGi/dGh [TS,3H] -> [3H,TS] 物化（dW 两路 TransA GEMM 的 A 侧转置，
 *     硬件无 A 侧镜像载入，范式不变量 #11 的明码代价），16 行分组 + 列分块双 DataCopyPad 完成。
 *  4. 新增 ConvertOutputs：dwI/dwH/dx 的 fp32 workspace -> 输入 dtype 回投。
 *  5. 门控导数链（ComputeDINew/DReset/DUpdate/DGhNewAndDhFromH）与基线逐行一致（已商用验证）。
 */

// ---- 核内管线事件（基线同名同义）------------------------------------------------------------
__aicore__ inline void SyncM2toV()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);
};

__aicore__ inline void SyncVtoM3()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
};

__aicore__ inline void SyncVtoM2()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventId);
    WaitFlag<HardEvent::V_MTE2>(eventId);
};

__aicore__ inline void SyncM3toV()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventId);
    WaitFlag<HardEvent::MTE3_V>(eventId);
}

__aicore__ inline void SyncM3toM2()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventId);
    WaitFlag<HardEvent::MTE3_MTE2>(eventId);
};

__aicore__ inline void SyncM2toM3()
{
    event_t eventId = static_cast<event_t>(this->pipe.FetchEventID(HardEvent::MTE2_MTE3));
    SetFlag<HardEvent::MTE2_MTE3>(eventId);
    WaitFlag<HardEvent::MTE2_MTE3>(eventId);
};

// ---- GM<->UB 行搬运（行距修复版）------------------------------------------------------------
// 语义：把 GM 中以 gmStride（元素）为行距的 rows 行、每行 length 个 T 元素，
//       搬到 UB 中以 rowAlign（元素，32B 对齐垫后行距）为行距的 tile。
// fp16 时先落入本 buffer 后半的 half 暂存区（fp32 偏移 allocLength），再 Cast 回 fp32 布局保持。
template <typename T>
__aicore__ inline void CopyInRow(GlobalTensor<T>& gm, LocalTensor<float>& ub, int64_t gmOffset, int64_t rows,
                                 int64_t length, int64_t rowAlign, int64_t gmStride)
{
    constexpr int64_t dSize = static_cast<int64_t>(sizeof(T));
    const int64_t blockLen = length * dSize;
    const int64_t pitchBytes = rowAlign * static_cast<int64_t>(sizeof(float)); // fp32 布局行距（字节）
    if constexpr (sizeof(T) == 2) {
        auto tmpUb = ub.template ReinterpretCast<T>()[2 * allocLength]; // half 暂存区（16KB buffer 后半）
        if (blockLen % BLOCK_BYTES == 0) {
            // 快路径：块长 32B 对齐，UB 行距可精确表达（(行距-块长)/32 个 32B 块）
            DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(blockLen),
                                 static_cast<int64_t>(gmStride * dSize),
                                 (pitchBytes - blockLen) / BLOCK_BYTES, 0);
            DataCopyPadExtParams<T> pp(true, 0, 0, 0);
            DataCopyPad(tmpUb, gm[gmOffset], cp, pp);
        } else {
            // 尾块非对齐：逐行搬运（行距缺陷只在多行 + 非对齐时存在，逐行构造闭合）
            for (int64_t r = 0; r < rows; ++r) {
                DataCopyExtParams cp(1, static_cast<uint32_t>(blockLen), 0, 0, 0);
                DataCopyPadExtParams<T> pp(true, 0, 0, 0);
                DataCopyPad(tmpUb[r * (pitchBytes / dSize)], gm[gmOffset + r * gmStride], cp, pp);
            }
        }
        SyncM2toV();
        // 布局保持的位置逐元素 Cast：fp32 tile 行距 pitchBytes 与 half 暂存行距一致
        AscendC::Cast(ub, tmpUb, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(rows * rowAlign));
        PipeBarrier<PIPE_V>();
    } else {
        if (blockLen % BLOCK_BYTES == 0) {
            DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(blockLen),
                                 static_cast<int64_t>(gmStride * dSize),
                                 (pitchBytes - blockLen) / BLOCK_BYTES, 0);
            DataCopyPadExtParams<T> pp(true, 0, 0, 0);
            DataCopyPad(ub, gm[gmOffset], cp, pp);
        } else {
            for (int64_t r = 0; r < rows; ++r) {
                DataCopyExtParams cp(1, static_cast<uint32_t>(blockLen), 0, 0, 0);
                DataCopyPadExtParams<T> pp(true, 0, 0, 0);
                DataCopyPad(ub[rowAlign * r], gm[gmOffset + r * gmStride], cp, pp);
            }
        }
    }
}

// UB（fp32 布局，行距 rowAlign 个 fp32 元素）-> GM（行距 gmStride 个 T 元素）。
// fp16 时先在 ubTmp2 的 half 视图做位置保持 Cast，再按 half 行距搬运。
template <typename T>
__aicore__ inline void CopyOutRow(GlobalTensor<T>& gm, LocalTensor<float>& ub, int64_t gmOffset, int64_t rows,
                                  int64_t length, int64_t gmStride, int64_t rowAlign)
{
    constexpr int64_t dSize = static_cast<int64_t>(sizeof(T));
    const int64_t blockLen = length * dSize;
    const int64_t pitchBytes = rowAlign * static_cast<int64_t>(sizeof(float));
    if constexpr (sizeof(T) == 2) {
        auto tmpUb = this->ubTmp2.template ReinterpretCast<T>();
        AscendC::Cast(tmpUb, ub, AscendC::RoundMode::CAST_RINT, static_cast<uint32_t>(rows * rowAlign));
        SyncVtoM3();
        const int64_t halfPitch = pitchBytes / dSize; // half 元素行距
        if (blockLen % BLOCK_BYTES == 0) {
            DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(blockLen),
                                 (pitchBytes - blockLen) / BLOCK_BYTES,
                                 static_cast<int64_t>(gmStride * dSize), 0);
            DataCopyPad(gm[gmOffset], tmpUb, cp);
        } else {
            for (int64_t r = 0; r < rows; ++r) {
                DataCopyExtParams cp(1, static_cast<uint32_t>(blockLen), 0, 0, 0);
                DataCopyPad(gm[gmOffset + r * gmStride], tmpUb[r * halfPitch], cp);
            }
        }
    } else {
        SyncVtoM3();
        if (blockLen % BLOCK_BYTES == 0) {
            DataCopyExtParams cp(static_cast<uint16_t>(rows), static_cast<uint32_t>(blockLen),
                                 (pitchBytes - blockLen) / BLOCK_BYTES,
                                 static_cast<int64_t>(gmStride * dSize), 0);
            DataCopyPad(gm[gmOffset], ub, cp);
        } else {
            for (int64_t r = 0; r < rows; ++r) {
                DataCopyExtParams cp(1, static_cast<uint32_t>(blockLen), 0, 0, 0);
                DataCopyPad(gm[gmOffset + r * gmStride], ub[rowAlign * r], cp);
            }
        }
    }
}

__aicore__ inline void ReadHPrev(int64_t tIdx, int64_t mStart, int64_t bOff, int64_t bRows, int64_t hOff, int64_t hLen,
                                 int64_t hAligned, LocalTensor<float>& ub)
{
    const bool isReverse = (this->tiling->direction != 0);
    if (tIdx == 0) {
        CopyInRow(this->inputGm.initHGm, ub, (mStart + bOff) * this->H + hOff, bRows, hLen, hAligned, 0);
        return;
    }
    int64_t prevIdx = isReverse ? (this->T - tIdx) : (tIdx - 1);
    if (!this->tiling->isSeqLength) {
        CopyInRow(this->inputGm.outputHGm, ub, prevIdx * this->B * this->H + (mStart + bOff) * this->H + hOff, bRows,
                  hLen, hAligned, 0);
        return;
    }
    int64_t compactOutputRow = this->GetCompactRowOffset(prevIdx);
    int64_t bsPrev = this->inputGm.batchSizesGm.GetValue(prevIdx);
    int64_t rowStart = mStart + bOff; // 全局 batch 起点
    if (rowStart >= bsPrev) {
        CopyInRow(this->inputGm.initHGm, ub, rowStart * this->H + hOff, bRows, hLen, hAligned, 0);
    } else if (rowStart + bRows <= bsPrev) {
        CopyInRow(this->inputGm.outputHGm, ub, (compactOutputRow + rowStart) * this->H + hOff, bRows, hLen, hAligned,
                  0);
    } else {
        int64_t nActive = bsPrev - rowStart;
        int64_t nNew = bRows - nActive;
        CopyInRow(this->inputGm.outputHGm, ub, (compactOutputRow + rowStart) * this->H + hOff, nActive, hLen, hAligned,
                  0);
        auto ubNewPart = ub[nActive * hAligned];
        CopyInRow(this->inputGm.initHGm, ubNewPart, (rowStart + nActive) * this->H + hOff, nNew, hLen, hAligned, 0);
    }
}

// grad_h_t = dy[t] + dh_next
__aicore__ inline void LoadGradH(int64_t tIdx, int64_t ghOff, int64_t batchHOff, int64_t bRows, int64_t hLen,
                                 int64_t hAligned)
{
    CopyInRow(this->inputGm.dyGm, this->ubGradH, ghOff, bRows, hLen, hAligned, 0);
    if (tIdx == T - 1) {
        CopyInRow(this->inputGm.dhGm, this->ubTmp, batchHOff, bRows, hLen, hAligned, 0);
    } else {
        CopyInRow(this->workGm.dhPrevWsGm, this->ubTmp, batchHOff, bRows, hLen, hAligned, 0);
    }
    SyncM2toV();
    Add(this->ubGradH, this->ubGradH, this->ubTmp, bRows * hAligned);
}

__aicore__ inline void LoadGatesAndHPrev(int64_t tIdx, int64_t ghOff, int64_t mStart, int64_t bOff, int64_t bRows,
                                         int64_t hOff, int64_t hLen, int64_t hAligned)
{
    CopyInRow(this->inputGm.updateGateGm, this->ubUpdate, ghOff, bRows, hLen, hAligned, 0);
    CopyInRow(this->inputGm.newGateGm, this->ubNew, ghOff, bRows, hLen, hAligned, 0);
    CopyInRow(this->inputGm.resetGateGm, this->ubReset, ghOff, bRows, hLen, hAligned, 0);
    CopyInRow(this->inputGm.hNGm, this->ubHN, ghOff, bRows, hLen, hAligned, 0);
    this->ReadHPrev(tIdx, mStart, bOff, bRows, hOff, hLen, hAligned, this->ubHPrev);
}

// d_i_new = grad_h_t * (1-z) * (1-n^2)  -> dGi[new]
__aicore__ inline void ComputeDINew(int64_t gmOffGi, int64_t bRows, int64_t hLen, int64_t gmGateStride,
                                    int64_t hAligned)
{
    SyncM2toV();
    Duplicate(this->ubGate, 1.0f, bRows * hAligned);
    Sub(this->ubTmp, this->ubGate, this->ubUpdate, bRows * hAligned);
    Mul(this->ubTmp2, this->ubGradH, this->ubTmp, bRows * hAligned);
    Mul(this->ubTmp, this->ubNew, this->ubNew, bRows * hAligned);
    Sub(this->ubTmp, this->ubGate, this->ubTmp, bRows * hAligned);
    Mul(this->ubDHPrevFromH, this->ubTmp2, this->ubTmp, bRows * hAligned);
    SyncVtoM3();
    CopyOutRow(this->workGm.dGiGm, this->ubDHPrevFromH, gmOffGi + GATE_IDX_NEW * H, bRows, hLen, gmGateStride,
               hAligned);
    SyncM3toV();
}

// d_reset = (d_i_new * h_n) * r * (1-r)  -> dGi[reset], dGh[reset]
__aicore__ inline void ComputeDReset(int64_t gmOffGi, int64_t bRows, int64_t hLen, int64_t gmGateStride,
                                     int64_t hAligned)
{
    Mul(this->ubTmp, this->ubDHPrevFromH, this->ubHN, bRows * hAligned);
    Mul(this->ubTmp2, this->ubTmp, this->ubReset, bRows * hAligned);
    Sub(this->ubTmp, this->ubGate, this->ubReset, bRows * hAligned);
    Mul(this->ubTmp3, this->ubTmp2, this->ubTmp, bRows * hAligned);
    SyncVtoM3();
    CopyOutRow(this->workGm.dGiGm, this->ubTmp3, gmOffGi, bRows, hLen, gmGateStride, hAligned);
    CopyOutRow(this->workGm.dGhGm, this->ubTmp3, gmOffGi, bRows, hLen, gmGateStride, hAligned);
    SyncM3toV();
}

// d_update = grad_h_t * (hp-n) * z * (1-z)  -> dGi[update], dGh[update]
__aicore__ inline void ComputeDUpdate(int64_t gmOffGi, int64_t bRows, int64_t hLen, int64_t gmGateStride,
                                      int64_t hAligned)
{
    Sub(this->ubTmp, this->ubHPrev, this->ubNew, bRows * hAligned);
    Mul(this->ubTmp2, this->ubGradH, this->ubTmp, bRows * hAligned);
    Mul(this->ubTmp, this->ubTmp2, this->ubUpdate, bRows * hAligned);
    Sub(this->ubTmp2, this->ubGate, this->ubUpdate, bRows * hAligned);
    Mul(this->ubTmp3, this->ubTmp, this->ubTmp2, bRows * hAligned);
    SyncVtoM3();
    CopyOutRow(this->workGm.dGiGm, this->ubTmp3, gmOffGi + H, bRows, hLen, gmGateStride, hAligned);
    CopyOutRow(this->workGm.dGhGm, this->ubTmp3, gmOffGi + H, bRows, hLen, gmGateStride, hAligned);
    SyncM3toV();
}

// d_gh[new] = d_i_new * r;  dh_prev_from_h = grad_h_t * z  -> dhFromH
__aicore__ inline void ComputeDGhNewAndDhFromH(int64_t gmOffGi, int64_t batchHOff, int64_t bRows, int64_t hLen,
                                               int64_t gmGateStride, int64_t hAligned)
{
    Mul(this->ubTmp3, this->ubDHPrevFromH, this->ubReset, bRows * hAligned);
    SyncVtoM3();
    CopyOutRow(this->workGm.dGhGm, this->ubTmp3, gmOffGi + GATE_IDX_NEW * H, bRows, hLen, gmGateStride, hAligned);
    SyncM3toV();
    Mul(this->ubDHPrevFromH, this->ubGradH, this->ubUpdate, bRows * hAligned);
    SyncVtoM3();
    CopyOutRow(this->workGm.dhFromHGm, this->ubDHPrevFromH, batchHOff, bRows, hLen, 0, hAligned);
    SyncM3toV();
}

__aicore__ inline void ProcessVectorHTile(int64_t tIdx, int64_t gateIdx, int64_t mStart, int64_t bOff, int64_t bRows,
                                          int64_t ht, int64_t compactGateRow, int64_t gm3H, int64_t gmGateStride,
                                          int64_t hTiles)
{
    int64_t hLen = this->vecHTile_;
    int64_t hOff = ht * this->vecHTile_;
    if (ht == hTiles - 1) {
        hLen = H - hOff;
    }
    int64_t hAligned = ((hLen + this->alignMask) / this->alignPara) * this->alignPara; // dtype 感知行距
    int64_t blkAligned = bRows * hAligned;

    // ⚠ hTiles>=2（H>4096）时的跨 tile WAR：本 tile 的 MTE2 装载（写 ubGradH/ubTmp/ubUpdate 等）
    // 与上一 tile 仍在 V 管线排队的计算（读/写同名 UB）无序——V 标志链只护 MTE3 不护 MTE2。
    // 实证（20260914 H4097/4104）：上一 tile 的 V 写晚到覆盖本 tile 的 dh 装载（ubTmp 写写冲突）
    // → tile-1 全域输出错；上一 tile 的 V 读被本 tile 装载提前覆盖 → tile-0 区 h=0..7 散点错。
    // 单 tile（H<=4096）不跨 tile 故从未触发；步进循环有 SyncAll 全栅栏护住。
    SyncVtoM2();

    int64_t ghOff, gmOffGi;
    if (this->tiling->isSeqLength) {
        ghOff = (compactGateRow + mStart + bOff) * H + hOff;
        gmOffGi = (compactGateRow + mStart + bOff) * gm3H + hOff;
    } else {
        ghOff = gateIdx * B * H + (mStart + bOff) * H + hOff;
        gmOffGi = gateIdx * B * gm3H + (mStart + bOff) * gm3H + hOff;
    }
    int64_t batchHOff = (mStart + bOff) * H + hOff;

    this->LoadGradH(tIdx, ghOff, batchHOff, bRows, hLen, hAligned);
    this->LoadGatesAndHPrev(tIdx, ghOff, mStart, bOff, bRows, hOff, hLen, hAligned);
    this->ComputeDINew(gmOffGi, bRows, hLen, gmGateStride, hAligned);
    this->ComputeDReset(gmOffGi, bRows, hLen, gmGateStride, hAligned);
    this->ComputeDUpdate(gmOffGi, bRows, hLen, gmGateStride, hAligned);
    this->ComputeDGhNewAndDhFromH(gmOffGi, batchHOff, bRows, hLen, gmGateStride, hAligned);
}

__aicore__ inline void StoreHPrevHTile(int64_t tIdx, int64_t gateIdx, int64_t mStart, int64_t bOff, int64_t bRows,
                                       int64_t ht, int64_t compactGateRow, int64_t hTiles)
{
    int64_t hLen = this->vecHTile_;
    int64_t hOff = ht * this->vecHTile_;
    if (ht == hTiles - 1) {
        hLen = H - hOff;
    }
    int64_t hAligned = ((hLen + this->alignMask) / this->alignPara) * this->alignPara;

    // 跨 tile WAR（同上）：本 tile Duplicate(V 写 ubTmp2) 需等上一 tile CopyOutRow(MTE3 读 ubTmp2) 排空
    SyncM3toV();
    Duplicate(this->ubTmp2, 0.0f, bRows * hAligned);
    SyncVtoM2();
    this->ReadHPrev(tIdx, mStart, bOff, bRows, hOff, hLen, hAligned, this->ubTmp2);
    SyncM2toM3();
    int64_t hPrevWsOff;
    if (this->tiling->isSeqLength) {
        hPrevWsOff = (compactGateRow + mStart + bOff) * H + hOff;
    } else {
        hPrevWsOff = (gateIdx * B + mStart + bOff) * H + hOff;
    }
    CopyOutRow(this->workGm.hPrevWsGm, this->ubTmp2, hPrevWsOff, bRows, hLen, 0, hAligned);
    SyncM3toM2();  // 下一 hTile 的 ReadHPrev（MTE2 写 ubTmp2）与本写（MTE3 读）防同型 WAR
}

__aicore__ inline void ProcessVector(int64_t tIdx)
{
    const int64_t bTile = this->vecBTile_, hTile = this->vecHTile_;
    const bool isReverse = (this->tiling->direction != 0);
    const int64_t gateIdx = isReverse ? (this->T - 1 - tIdx) : tIdx;
    const int64_t gm3H = this->H * GRU_GATE_SIZE;
    const int64_t gmGateStride = this->H * GATE_IDX_NEW;

    int64_t compactGateRow = 0, curBatch = this->B;
    if (this->tiling->isSeqLength) {
        compactGateRow = this->GetCompactRowOffset(gateIdx);
        curBatch = this->inputGm.batchSizesGm.GetValue(gateIdx);
    }

    int64_t mStart = 0, mCnt = 0;
    if (!this->GetCoreRows(mStart, mCnt)) {
        return;
    }
    if (this->tiling->isSeqLength) {
        if (mStart >= curBatch) {
            return;
        }
        if (mStart + mCnt > curBatch) {
            mCnt = curBatch - mStart;
        }
    }

    int64_t bTiles = (mCnt + bTile - 1) / bTile;
    int64_t hTiles = (H + hTile - 1) / hTile;
    for (int64_t bt = 0; bt < bTiles; bt++) {
        int64_t bRows = bTile;
        int64_t bOff = bt * bTile;
        if (bt == bTiles - 1) {
            bRows = mCnt - bOff;
        }
        for (int64_t ht = 0; ht < hTiles; ht++) {
            this->ProcessVectorHTile(tIdx, gateIdx, mStart, bOff, bRows, ht, compactGateRow, gm3H, gmGateStride,
                                     hTiles);
        }
        for (int64_t ht = 0; ht < hTiles; ht++) {
            this->StoreHPrevHTile(tIdx, gateIdx, mStart, bOff, bRows, ht, compactGateRow, hTiles);
        }
    }
}

__aicore__ inline void InitDhPrev()
{
    if (!this->tiling->isSeqLength) {
        return;
    }
    const int64_t bTile = this->vecBTile_, hTile = this->vecHTile_;
    int64_t mStart = 0, mCnt = 0;
    if (!this->GetCoreRows(mStart, mCnt)) {
        return;
    }
    int64_t bTiles = (mCnt + bTile - 1) / bTile;
    int64_t hTiles = (H + hTile - 1) / hTile;
    for (int64_t bT = 0; bT < bTiles; bT++) {
        int64_t bOff = bT * bTile, bRows = bTile;
        if (bT == bTiles - 1)
            bRows = mCnt - bOff;
        for (int64_t hT = 0; hT < hTiles; hT++) {
            int64_t hOff = hT * hTile, hLen = hTile;
            if (hT == hTiles - 1)
                hLen = H - hOff;
            int64_t hAligned = ((hLen + this->alignMask) / this->alignPara) * this->alignPara;
            CopyInRow(this->inputGm.dhGm, this->ubTmp, (mStart + bOff) * H + hOff, bRows, hLen, hAligned, 0);
            SyncM2toM3();
            CopyOutRow(this->workGm.dhPrevWsGm, this->ubTmp, (mStart + bOff) * H + hOff, bRows, hLen, 0, hAligned);
            SyncM3toM2();
        }
    }
}

// grad_h_prev = dgateMM_result(fp32) + dh_prev_from_h -> round 回输入 dtype 写 dhPrevWs
__aicore__ inline void AccumulateDhPrev(int64_t tIdx)
{
    const int64_t bTile = this->vecBTile_, hTile = this->vecHTile_;
    int64_t mStart = 0, mCnt = 0;
    if (!this->GetCoreRows(mStart, mCnt)) {
        return;
    }
    if (this->tiling->isSeqLength) {
        const bool isReverse = (this->tiling->direction != 0);
        int64_t gateIdx = isReverse ? (this->T - 1 - tIdx) : tIdx;
        int64_t curBatch = this->inputGm.batchSizesGm.GetValue(gateIdx);
        if (mStart >= curBatch) {
            return;
        }
        if (mStart + mCnt > curBatch) {
            mCnt = curBatch - mStart;
        }
    }
    int64_t bTiles = (mCnt + bTile - 1) / bTile;
    int64_t hTiles = (H + hTile - 1) / hTile;
    for (int64_t bT = 0; bT < bTiles; bT++) {
        int64_t bOff = bT * bTile, bRows = bTile;
        if (bT == bTiles - 1)
            bRows = mCnt - bOff;
        for (int64_t hT = 0; hT < hTiles; hT++) {
            int64_t hOff = hT * hTile, hLen = hTile;
            if (hT == hTiles - 1)
                hLen = H - hOff;
            int64_t hAligned = ((hLen + this->alignMask) / this->alignPara) * this->alignPara;
            // dhPrevF32 为 fp32 workspace：直接 fp32 搬入（rowAlign 为 fp32 元素距）
            CopyInRow(this->dhPrevF32Gm, this->ubTmp, (mStart + bOff) * H + hOff, bRows, hLen, hAligned, 0);
            CopyInRow(this->workGm.dhFromHGm, this->ubTmp2, (mStart + bOff) * H + hOff, bRows, hLen, hAligned, 0);
            SyncM2toV();
            Add(this->ubTmp3, this->ubTmp, this->ubTmp2, bRows * hAligned);
            SyncVtoM3();
            CopyOutRow(this->workGm.dhPrevWsGm, this->ubTmp3, (mStart + bOff) * H + hOff, bRows, hLen, 0, hAligned);
            SyncM3toM2();
        }
    }
}

__aicore__ inline void StoreDhPrev()
{
    const int64_t bTile = this->vecBTile_, hTile = this->vecHTile_;
    int64_t mStart = 0, mCnt = 0;
    if (!this->GetCoreRows(mStart, mCnt)) {
        return;
    }
    int64_t bTiles = (mCnt + bTile - 1) / bTile;
    int64_t hTiles = (H + hTile - 1) / hTile;
    for (int64_t bT = 0; bT < bTiles; bT++) {
        int64_t bOff = bT * bTile, bRows = bTile;
        if (bT == bTiles - 1)
            bRows = mCnt - bOff;
        for (int64_t hT = 0; hT < hTiles; hT++) {
            int64_t hOff = hT * hTile, hLen = hTile;
            if (hT == hTiles - 1)
                hLen = H - hOff;
            int64_t hAligned = ((hLen + this->alignMask) / this->alignPara) * this->alignPara;
            CopyInRow(this->workGm.dhPrevWsGm, this->ubTmp, (mStart + bOff) * H + hOff, bRows, hLen, hAligned, 0);
            SyncM2toM3();
            CopyOutRow(this->outputGm.dhPrevGm, this->ubTmp, (mStart + bOff) * H + hOff, bRows, hLen, 0, hAligned);
            SyncM3toM2();
        }
    }
}

// ------------------------------------------------------------------------------------------------
// TransposeGiGhT：dGi/dGh [TS,3H] -> dGiT/dGhT [3H,TS]（dW GEMM 的 A 侧，输入 dtype 存储）。
// 16 行分组（TS 维）× 列逐根处理：
//   对每个输出行 m（=源列 m）：CopyInRow 按列收集 rCnt 个元素（GM 行距 cols，length=1 逐元素
//   fallback 路径）落 UB（行距 8 fp32 元素），再 CopyOutRow 按行散布到 dstGm[m*TS + r0..]。
// 历史缺陷（20260914 定位）：原实现写侧以 srcTile[m*rowElems] 行基址取数——落进 dst 的是源的
// "行片段"而非"列"，dGiT 实为 dGi 的行拷贝（f2a ws 实证 dGiT[0:4]==dGi[0:4]），dW 两路 A 侧全错。
// 每任务写完即对本块 DataCacheCleanAndInvalid（cv-sync 纪律 5：生产者侧刷新）。
// ------------------------------------------------------------------------------------------------
__aicore__ inline void TransposeOnePlane(GlobalTensor<DTYPE>& srcGm, GlobalTensor<DTYPE>& dstGm, int64_t rows,
                                         int64_t cols, int64_t colStart, int64_t colEnd, int64_t localIdx,
                                         int64_t pairStride)
{
    // 列带归属：本簇仅处理源列 [colStart, colEnd)（= dst 行带），生产/消费同簇闭环，
    // 全簇并行且不跨 block（范式"没有数据跨 block"）。
    const int64_t groups = (rows + TRANS_GROUP - 1) / TRANS_GROUP;
    const int64_t bandCols = colEnd - colStart;
    const int64_t totalTasks = groups * bandCols;
    for (int64_t task = localIdx; task < totalTasks; task += pairStride) {
        const int64_t g = task / bandCols;
        const int64_t m = colStart + task % bandCols;
        const int64_t r0 = g * TRANS_GROUP;
        const int64_t rCnt = (rows - r0 < TRANS_GROUP) ? (rows - r0) : TRANS_GROUP;
        // 按列收集：源 [rows, cols] 的第 m 列 [r0..r0+rCnt) -> ubTmp[r*8]（fp32 行距 alignPara）
        CopyInRow(srcGm, this->ubTmp, r0 * cols + m, rCnt, 1, this->alignPara, cols);
        SyncM2toV();
        // 按行散布：dst 第 m 行的 [r0..r0+rCnt) -> dstGm[m*rows + r0 + r]，GM 行距 1 元素
        CopyOutRow(dstGm, this->ubTmp, m * rows + r0, rCnt, 1, 1, this->alignPara);
        // ⚠ 下一任务的 gather（MTE2 写 ubTmp）与本任务 scatter（MTE3 读 ubTmp）分属不同 pipe，
        // 无序即 WAR 竞态（实测：同一列数据出现在多个输出行、行内混列）。先等 MTE3 排空。
        SyncM3toM2();
        // 纪律 5：本核写过的 GM 块，在参与 V->C 栅栏前刷新
        GlobalTensor<DTYPE> dstView;
        dstView.SetGlobalBuffer(dstGm.GetPhyAddr(m * rows + r0), rCnt);
        DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(dstView);
    }
}

__aicore__ inline void TransposeGiGhT()
{
    const int64_t ts = this->totalSteps_;
    const int64_t cols = this->H * GRU_GATE_SIZE;
    const int64_t cluster = static_cast<int64_t>(GetBlockIdx()) / AIV_PER_AIC;
    const int64_t localIdx = static_cast<int64_t>(GetBlockIdx()) % AIV_PER_AIC;
    // 行带分簇：cluster c 处理列带 [c*band,(c+1)*band)——与 RunBatchedGmms 的 dwI/dwH 行带一致
    const int64_t numClusters = static_cast<int64_t>(GetBlockNum());
    const int64_t band = (cols + numClusters - 1) / numClusters;
    const int64_t c0 = cluster * band;
    if (c0 < cols) {
        const int64_t c1 = (cols - c0 < band) ? cols : (c0 + band);
        this->TransposeOnePlane(this->workGm.dGiGm, this->dGiTGm, ts, cols, c0, c1, localIdx, AIV_PER_AIC);
        this->TransposeOnePlane(this->workGm.dGhGm, this->dGhTGm, ts, cols, c0, c1, localIdx, AIV_PER_AIC);
    }
}

// ------------------------------------------------------------------------------------------------
// ConvertOutputs：fp32 workspace -> 输入 dtype（dwI/dwH/dx）。
// 按 AIV 行切片；每行 CopyInRow(fp32) + CopyOutRow(DTYPE)。
// ------------------------------------------------------------------------------------------------
__aicore__ inline void ConvertOnePlane(GlobalTensor<float>& srcGm, GlobalTensor<DTYPE>& dstGm, int64_t rows,
                                       int64_t cols, int64_t rowStart, int64_t rowEnd, int64_t localIdx,
                                       int64_t pairStride)
{
    // 行带归属：与 RunBatchedGmms 的 C 平面行带一致，同簇生产同簇消费
    for (int64_t r = rowStart + localIdx; r < rowEnd; r += pairStride) {
        CopyInRow(srcGm, this->ubTmp, r * cols, 1, cols, cols, 0);
        SyncM2toV();
        CopyOutRow(dstGm, this->ubTmp, r * cols, 1, cols, 0, cols);
        // ⚠ 下一迭代 CopyInRow（MTE2 写 ubTmp）与本迭代 CopyOutRow（MTE3 读 ubTmp）分属不同 pipe，
        // SyncM3toV 只拦 V 管线、拦不住 MTE2 队列——确定性 WAR（20260914 实证：dW 输出行 0/1 内容
        // = 同 AIV 后续读的行 14/15，末行内容大面积重复）。补 MTE3->MTE2 事件（转置同款修复）。
        SyncM3toM2();
    }
}

__aicore__ inline void ConvertOutputs()
{
    const int64_t cols3H = this->H * GRU_GATE_SIZE;
    const int64_t cluster = static_cast<int64_t>(GetBlockIdx()) / AIV_PER_AIC;
    const int64_t localIdx = static_cast<int64_t>(GetBlockIdx()) % AIV_PER_AIC;
    // 行带分簇：与 RunBatchedGmms 的 C 平面行带一致（dwI/dwH 沿 3H、dx 沿 TS）
    const int64_t numClusters = static_cast<int64_t>(GetBlockNum());
    const int64_t band3H = (cols3H + numClusters - 1) / numClusters;
    const int64_t r0 = cluster * band3H;
    if (r0 < cols3H) {
        const int64_t r1 = (cols3H - r0 < band3H) ? cols3H : (r0 + band3H);
        this->ConvertOnePlane(this->dwIF32Gm, this->outputGm.dwInputGm, cols3H, this->I, r0, r1, localIdx,
                              AIV_PER_AIC);
        this->ConvertOnePlane(this->dwHF32Gm, this->outputGm.dwHiddenGm, cols3H, this->H, r0, r1, localIdx,
                              AIV_PER_AIC);
    }
    const int64_t TS = this->totalSteps_;
    const int64_t bandTS = (TS + numClusters - 1) / numClusters;
    const int64_t d0 = cluster * bandTS;
    if (d0 < TS) {
        const int64_t d1 = (TS - d0 < bandTS) ? TS : (d0 + bandTS);
        this->ConvertOnePlane(this->dxF32Gm, this->outputGm.dxGm, TS, this->I, d0, d1, localIdx, AIV_PER_AIC);
    }
}

__aicore__ inline void ProcessBiasReduce(GlobalTensor<DTYPE>& srcGm, GlobalTensor<DTYPE>& dstGm, int64_t rows,
                                         int64_t cols)
{
    SyncM3toV();
    int64_t nReduceCnt = this->tiling->nReduceCnt;
    int64_t singleCoreReduceN = this->tiling->singleCoreReduceN;
    if (nReduceCnt <= 0)
        return;
    if (static_cast<int64_t>(GetBlockIdx()) >= nReduceCnt)
        return;
    int64_t nIdx = GetBlockIdx();
    int64_t nStart = nIdx * singleCoreReduceN;
    int64_t nCnt = (nIdx == nReduceCnt - 1) ? this->tiling->singleCoreReduceNTail : singleCoreReduceN;
    if (nStart >= cols || nCnt <= 0)
        return;
    if (nStart + nCnt > cols)
        nCnt = cols - nStart;

    int64_t maxNOnce = allocLength;

    for (int64_t cStart = 0; cStart < nCnt; cStart += maxNOnce) {
        int64_t cCnt = (cStart + maxNOnce > nCnt) ? (nCnt - cStart) : maxNOnce;
        int64_t cAligned = ((cCnt + this->alignMask) / this->alignPara) * this->alignPara;
        int64_t cGlobalOff = nStart + cStart;

        Duplicate(this->ubTmp, 0.0f, cAligned);
        SyncVtoM2();
        for (int64_t r = 0; r < rows; ++r) {
            CopyInRow(srcGm, this->ubTmp2, r * cols + cGlobalOff, 1, cCnt, cAligned, 0);
            SyncM2toV();
            Add(this->ubTmp, this->ubTmp, this->ubTmp2, cAligned);
            SyncVtoM2();
        }
        SyncVtoM3();
        CopyOutRow(dstGm, this->ubTmp, cGlobalOff, 1, cCnt, 0, cAligned);
        SyncM3toV();
    }
}
