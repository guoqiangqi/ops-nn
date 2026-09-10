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
 * \file conv3d_bp_small_kernel_split_func.h
 * \brief CLS2 member function implementations for Conv3dDxSmallKernelSplit.
 */

#ifndef CONV3D_BP_SMALL_KERNEL_SPLIT_FUNC_H
#define CONV3D_BP_SMALL_KERNEL_SPLIT_FUNC_H

__aicore__ inline void ComputeScalarTiling()
{
    Base::ComputeScalarTiling();

    classSplit2_ = false;
    if constexpr (CLS2_TMPL) {
        constexpr bool typeAndFormatSupported = IsSameType<filterType, half>::value &&
                                                IsSameType<dedyType, half>::value && IsSameType<yType, half>::value &&
                                                filterFormat == FORMAT_NDHWC && dedyFormat == FORMAT_NCDHW &&
                                                yFormat == FORMAT_NCDHW;
        const uint64_t mTotal = static_cast<uint64_t>(tiling_->ho) * tiling_->wo;
        const uint64_t cinAlign = DivCeil(static_cast<uint64_t>(tiling_->cin), 16ULL) * 16ULL;
        const uint64_t rows = tiling_->wo == 0 ? 0 : tiling_->singleCoreM / tiling_->wo;
        const bool hostFieldsValid = tiling_->wo != 0 && tiling_->coreNum != 0 && tiling_->singleCoreM != 0 &&
                                     tiling_->singleCoreM % tiling_->wo == 0 && tiling_->singleCoreM <= 16384 &&
                                     rows >= 1 && rows <= 4095 && static_cast<uint64_t>(tiling_->wo) * 16ULL <= 16384 &&
                                     tiling_->baseM >= 16 && tiling_->baseM <= 256 && tiling_->baseM % 16 == 0 &&
                                     tiling_->baseN >= 16 && tiling_->baseN <= 4095 && tiling_->baseN % 16 == 0 &&
                                     tiling_->singleCoreCin == tiling_->baseN && tiling_->c0 == 16 &&
                                     tiling_->c0BitsA == 4 && tiling_->c0BitsB == 4 && tiling_->al0Pbuffer == 2 &&
                                     tiling_->bl0Pbuffer == 2 &&
                                     (tiling_->cl0Pbuffer == 1 || tiling_->cl0Pbuffer == 2) &&
                                     (tiling_->al1Pbuffer == 1 || tiling_->al1Pbuffer == 2) &&
                                     (tiling_->bl1Pbuffer == 1 || tiling_->bl1Pbuffer == 2) && mTotal != 0 &&
                                     mTotal <= UINT32_MAX && cinAlign != 0 && cinAlign <= UINT32_MAX;
        const bool exactGeometry = tiling_->oriGroup == 1 && tiling_->di == 1 && tiling_->dout == 1 &&
                                   tiling_->dk == 1 && tiling_->strideD == 1 && tiling_->strideH == 2 &&
                                   tiling_->strideW == 2 && tiling_->hk == 2 && tiling_->wk == 2 &&
                                   tiling_->dilationD == 1 && tiling_->dilationH == 1 && tiling_->dilationW == 1 &&
                                   tiling_->padFront == 0 && tiling_->padBack == 0 && tiling_->padUp == 0 &&
                                   tiling_->padDown == 0 && tiling_->padLeft == 0 && tiling_->padRight == 0 &&
                                   static_cast<uint64_t>(tiling_->hi) == 2ULL * tiling_->ho &&
                                   static_cast<uint64_t>(tiling_->wi) == 2ULL * tiling_->wo && tiling_->wo % 16 == 0;
        classSplit2_ = typeAndFormatSupported && (!hasBias_ || IsSameType<biasType, float>::value) &&
                       (tiling_->smallKernelFlags & SMALL_KERNEL_CLS2_MASK) != 0 && exactGeometry && hostFieldsValid &&
                       tiling_->enableVecTrans == 0 && tiling_->hf32Flag == 0 && tiling_->quantMode0 == 0 &&
                       tiling_->quantMode1 == 0 && !IsVectorQuantPath();
        if (classSplit2_) {
            const uint32_t hostRows = static_cast<uint32_t>(rows);
            const uint64_t slotElems = static_cast<uint64_t>(tiling_->baseM) * tiling_->baseN;
            const uint32_t vfLen = platform::GetVRegSize() / sizeof(yType);
            const uint64_t ubAvailable = TOTAL_UB_SIZE > VECTOR_REG_WIDTH ? TOTAL_UB_SIZE - VECTOR_REG_WIDTH : 0;
            const uint64_t maxPaddedL = (ubAvailable / (4ULL * sizeof(yType)) / vfLen) * vfLen;
            if (hostRows == 0 || !IsSmallKernelCls2L0cLayoutValid(slotElems * tiling_->cl0Pbuffer, sizeof(L0cT)) ||
                maxPaddedL < tiling_->wo) {
                classSplit2_ = false;
            } else {
                residentB0_ = false;
                b1FullLoad_ = false;
                cs2Wo_ = tiling_->wo;
                cs2MTotal_ = static_cast<uint32_t>(mTotal);
                cs2Rows_ = hostRows;
                cs2Scm_ = static_cast<uint32_t>(tiling_->singleCoreM);
                cs2MCnt_ = static_cast<uint32_t>(DivCeil(mTotal, tiling_->singleCoreM));
                cs2BaseM_ = tiling_->baseM;
                cs2CinAlign_ = static_cast<uint32_t>(cinAlign);
                cs2VecRows_ = min(hostRows, static_cast<uint32_t>(maxPaddedL / tiling_->wo));
                const uint64_t cls2Total = static_cast<uint64_t>(tiling_->batch) * cs2MCnt_ * nCnt_;
                usedCoreNum_ = min(cls2Total, static_cast<uint64_t>(tiling_->coreNum));
                calRound_ = usedCoreNum_ == 0 ? 0 : cls2Total / usedCoreNum_;
                tailCnt_ = usedCoreNum_ == 0 ? 0 : cls2Total - calRound_ * usedCoreNum_;
                a1ElemCount_ = static_cast<uint32_t>(tiling_->singleCoreM * coutAlign_);
                a1Pbuffer_ = tiling_->al1Pbuffer;
                a1BufBytes_ = a1ElemCount_ * sizeof(dedyType);
                b1OffBytes_ = a1Pbuffer_ * a1BufBytes_;
                b1Pbuffer_ = tiling_->bl1Pbuffer;
                a0Pbuffer_ = 2;
                b0Pbuffer_ = 2;
                al0BufBytes_ = SMALL_KERNEL_L0_AB_BUF_SIZE / 2;
                bl0BufBytes_ = SMALL_KERNEL_L0_AB_BUF_SIZE / 2;
                cs2C0Pbuffer_ = tiling_->cl0Pbuffer;
                cs2C0BankBytes_ = SMALL_KERNEL_L0C_BUF_SIZE / cs2C0Pbuffer_;
            }
        }
    }
}

// ==================== CLS2 ====================
// ==================== cls2 kernel（AIC 侧） ====================
// A0 采样：1×1 子核、stride 1、pad 0 —— m'' 网格与 canvas 1:1（纯 reshape，相位无关）。
// l1H 必须与 PreloadSplit2A1 的实际 canvas 行数一致（尾任务半窗时 < cs2Rows_）：
// A1 的 Dn2Nz dstNzC0Stride = 实际行数×wo，load3d 按 l1H 布局寻址 C0 平面，
// 两者不一致 → A0 读错位（39/40 尾任务 8 行整段错的根因）。
__aicore__ inline void LoadSplit2A0(LocalTensor<dedyType>& a0, const LocalTensor<dedyType>& a1, uint32_t validM,
                                    uint32_t mStartPt, uint32_t kOffC, uint32_t curK, uint32_t taskRows)
{
    if constexpr (CLS2_TMPL) {
        LoadData3DParamsV2<dedyType> params;
        params.filterW = 1;
        params.filterH = 1;
        params.filterSizeW = 0;
        params.filterSizeH = 0;
        params.dilationFilterW = 1;
        params.dilationFilterH = 1;
        params.channelSize = coutAlign_;
        params.l1H = taskRows;
        params.l1W = cs2Wo_;
        params.padList[PAD_LIST_IDX_LEFT] = 0;
        params.padList[PAD_LIST_IDX_RIGHT] = 0;
        params.padList[PAD_LIST_IDX_UP] = 0;
        params.padList[PAD_LIST_IDX_DOWN] = LOAD3D_PAD_DOWN_VALUE;
        params.strideW = 1;
        params.strideH = 1;
        params.mStartPt = static_cast<uint16_t>(mStartPt);
        params.mExtension = validM;
        params.kStartPt = kOffC;
        params.kExtension = curK;
        params.enTranspose = 0;
        params.fMatrixCtrl = 0;
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
        LoadDataRepeatParamWithStride repeatParam = {0, 1, 0, static_cast<uint16_t>(DivCeil(validM, 16))};
        SetLoadDataRepeatWithStride(repeatParam);
        LoadDataWithStride(a0, a1, params);
#else
        LoadDataRepeatParam repeatParam = {0, 1, 0, static_cast<uint16_t>(DivCeil(validM, 16))};
        SetLoadDataRepeat(repeatParam);
        LoadData(a0, a1, params);
#endif
    }
}

// A1 紧凑 canvas：dedy 行 [h0, h0+rows) 1:1 Dn2Nz（无 stride 展开、无零填充）。
__aicore__ inline void PreloadSplit2A1(uint32_t batchIdx, uint32_t m0Double, uint32_t a1Buf)
{
    if constexpr (CLS2_TMPL) {
        const uint32_t wo = cs2Wo_;
        const uint32_t h0 = m0Double / wo;
        uint32_t rows = cs2Rows_;
        if (static_cast<uint64_t>(h0) + rows > tiling_->ho) {
            rows = static_cast<uint32_t>(tiling_->ho) > h0 ? static_cast<uint32_t>(tiling_->ho) - h0 : 0;
        }
        if (rows == 0) {
            rows = 1;
        }
        LocalTensor<dedyType> a1(TPosition::A1, a1Buf * a1BufBytes_, a1ElemCount_);
        Dn2NzParams params;
        params.dnNum = rows;
        params.nValue = wo;
        params.dValue = coutAlign_;
        params.srcDnMatrixStride = wo;
        params.srcDValue = static_cast<uint32_t>(doHoWo_);
        params.dstNzC0Stride = rows * wo;
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = wo << tiling_->c0BitsA;
        uint64_t srcOffset = static_cast<uint64_t>(batchIdx) * tiling_->cout * doHoWo_ + static_cast<uint64_t>(h0) * wo;
        DataCopy(a1, dedyGm_[srcOffset], params);
    }
}

// B1 原生 tap' 布局下相位 slot 的 k 偏移：tap = a·2+b（slot 编码），tap' = hkWk-1-tap。
__aicore__ inline uint32_t tapKOff(uint32_t cblk, uint32_t slot) const
{
    if constexpr (CLS2_TMPL) {
        const uint32_t tapPrime = static_cast<uint32_t>(hkWk_) - 1 - slot;
        return (cblk * static_cast<uint32_t>(hkWk_) + tapPrime) * tiling_->c0;
    } else {
        return 0;
    }
}

// 单 slot 单 m'' 块的 L0C → ws 直写。ws 全体区域 +128 元素（256B）：
// ws 分配的绝对字节 [64,128) 存在 fixpipe 写毒点（两例实测），整体跳过。
// bias 已在 Mmad 侧以 C2 BT 为 C 初值混入 L0C（fp32 累加域），fixpipe F322F16 直出
// 即 golden 前置 RINT16(convF32+biasF32)——AIV 直织无需再加 bias（AIV 侧 fp16 域加
// bias 的二次舍入在 TTK 紧容差 rtol-only 下 T74 超差；fixpipe float→float 与
// VQF322F16_PRE quantTensor 路线在 dav_3510 分别实测 AIC trap 与写飞，均不可行）。
__aicore__ inline void CopyOutSplit2Slot(uint32_t slot, uint32_t batchIdx, uint32_t nStart, uint32_t computeN,
                                         uint32_t computeM, uint32_t c0Bank, uint32_t slotBytes, uint32_t m0,
                                         uint32_t validM)
{
    if constexpr (CLS2_TMPL) {
        LocalTensor<L0cT> c0All(TPosition::CO1, 0, SMALL_KERNEL_L0C_BUF_SIZE / sizeof(L0cT));
        FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> params;
        params.params.dnNum = 1;
        params.params.srcNzMatrixStride = 0;
        params.params.dstDnMatrixStride = 0;
        params.params.srcNzC0Stride = 1;
        params.mSize = validM;
        params.nSize = computeN;
        params.srcStride = computeM;
        params.dstStride = cs2MTotal_;
        this->template SetFixpipeQuant<yType>(params);
        static constexpr uint32_t CS2_WS_SKIP_ELEMS = 128;
        uint64_t dstOffset = CS2_WS_SKIP_ELEMS +
                             (((static_cast<uint64_t>(slot) * tiling_->batch + batchIdx) * cs2CinAlign_ + nStart) *
                              cs2MTotal_) +
                             m0;
        uint32_t srcBytes = c0Bank * cs2C0BankBytes_ + slot * slotBytes;
        Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(cs2WsGm_[dstOffset], c0All[srcBytes / sizeof(L0cT)], params);
    }
}

__aicore__ inline void CalSplit2Task(uint32_t batchIdx, uint32_t taskIdx, uint32_t nIdx, uint32_t a1Buf, uint32_t b1Buf,
                                     bool needReuseA1, bool needReuseB1)
{
    if constexpr (CLS2_TMPL) {
        const uint64_t m0 = static_cast<uint64_t>(taskIdx) * cs2Scm_;
        if (m0 >= cs2MTotal_) {
            return;
        }
        uint32_t validTask = static_cast<uint32_t>(cs2MTotal_ - m0);
        validTask = validTask < cs2Scm_ ? validTask : cs2Scm_;
        const uint32_t nStart = nIdx * tiling_->singleCoreCin;
        uint32_t curN = tiling_->cin - nStart;
        curN = curN < tiling_->singleCoreCin ? curN : tiling_->singleCoreCin;
        const uint32_t computeN = Convolution3DBackpropFunc::AlignUp16(curN);
        const uint32_t ncblk = static_cast<uint32_t>(DivCeil(coutAlign_, static_cast<uint64_t>(tiling_->c0)));
        LocalTensor<dedyType> a1(TPosition::A1, a1Buf * a1BufBytes_, a1ElemCount_);
        LocalTensor<filterType> b1(TPosition::B1, GetB1OffBytes(b1Buf), b1ElemCount_);
        const uint32_t maxComputeM = Convolution3DBackpropFunc::AlignUp16(validTask < cs2BaseM_ ? validTask :
                                                                                                  cs2BaseM_);
        const uint64_t slotElems64 = static_cast<uint64_t>(maxComputeM) * computeN;
        // The defensive mirror in Init proves both conversions and all four byte ranges fit.
        const uint32_t slotElems = static_cast<uint32_t>(slotElems64);
        const uint32_t slotBytes = static_cast<uint32_t>(slotElems64 * sizeof(L0cT));
        const uint32_t b0SlotElems = bl0BufBytes_ / sizeof(filterType) / 4;
        const uint32_t mBlkCnt = static_cast<uint32_t>(DivCeil(validTask, cs2BaseM_));

        SetFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT0);
        SetFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT1);
        WaitFlag<HardEvent::MTE2_MTE1>(a1Buf == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1);
        WaitFlag<HardEvent::MTE2_MTE1>(GetB1EventId(b1Buf));
        // bias→C2 BT 装载（P1e PrepareSmallBlockChannelWise 同款：FIX_M_BIAS 自握手）。
        // 任务级一次（BT 被 Mmad 只读消费，跨 blk 复用）。
        if (hasBias_) {
            LoadBiasToBT(computeN);
            SetFlag<HardEvent::FIX_M>(LOCAL_EVT_AUX);
            WaitFlag<HardEvent::FIX_M>(LOCAL_EVT_AUX);
        }

        // 任务实际 canvas 行数（与 PreloadSplit2A1 同式）：尾任务半窗时 < cs2Rows_
        const uint32_t h0 = static_cast<uint32_t>(m0 / cs2Wo_);
        uint32_t taskRows = cs2Rows_;
        if (static_cast<uint64_t>(h0) + taskRows > tiling_->ho) {
            taskRows = static_cast<uint32_t>(tiling_->ho) > h0 ? static_cast<uint32_t>(tiling_->ho) - h0 : 1U;
        }
        if (taskRows == 0) {
            taskRows = 1;
        }

        for (uint32_t blk = 0; blk < mBlkCnt; ++blk) {
            const uint32_t c0Bank = cs2C0Pbuffer_ > 1 ? static_cast<uint32_t>(cs2C0BlockIdx_ & 1U) : 0;
            ++cs2C0BlockIdx_;
            const event_t c0Evt = c0Bank == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1;
            if (cs2C0BankUsed_[c0Bank]) {
                WaitFlag<HardEvent::FIX_M>(c0Evt);
            }
            cs2C0BankUsed_[c0Bank] = true;
            const uint32_t blkOff = blk * cs2BaseM_;
            uint32_t validM = validTask - blkOff;
            validM = validM < cs2BaseM_ ? validM : cs2BaseM_;
            const uint32_t computeM = Convolution3DBackpropFunc::AlignUp16(validM);
            // step0 预装：A0(blk, cblk0，相位无关) + 4 相位 B0 → buf0
            {
                LocalTensor<dedyType> a0p(TPosition::A2, 0, al0BufBytes_ / sizeof(dedyType));
                LocalTensor<filterType> b0w(TPosition::B2, 0, bl0BufBytes_ / sizeof(filterType));
                WaitFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT0);
                LoadSplit2A0(a0p, a1, computeM, blkOff, 0, tiling_->c0, taskRows);
                for (uint32_t slot = 0; slot < 4; ++slot) {
                    LocalTensor<filterType> b0seg = b0w[slot * b0SlotElems];
                    LoadBL0(b0seg, b1, tapKOff(0, slot), tiling_->c0, computeN);
                }
                SetFlag<HardEvent::MTE1_M>(LOCAL_EVT_SLOT0);
            }
            for (uint32_t cblk = 0; cblk < ncblk; ++cblk) {
                const uint8_t buf = static_cast<uint8_t>(cblk & 1U);
                event_t readyEvt = buf == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1;
                event_t freeEvt = buf == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1;
                if (cblk + 1 < ncblk) {
                    const uint8_t nbuf = static_cast<uint8_t>((cblk + 1) & 1U);
                    event_t nextReadyEvt = nbuf == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1;
                    event_t nextFreeEvt = nbuf == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1;
                    LocalTensor<dedyType> a0n(TPosition::A2, nbuf * al0BufBytes_, al0BufBytes_ / sizeof(dedyType));
                    LocalTensor<filterType> b0n(TPosition::B2, nbuf * bl0BufBytes_, bl0BufBytes_ / sizeof(filterType));
                    WaitFlag<HardEvent::M_MTE1>(nextFreeEvt);
                    LoadSplit2A0(a0n, a1, computeM, blkOff, (cblk + 1) * tiling_->c0, tiling_->c0, taskRows);
                    for (uint32_t slot = 0; slot < 4; ++slot) {
                        LocalTensor<filterType> b0seg = b0n[slot * b0SlotElems];
                        LoadBL0(b0seg, b1, tapKOff(cblk + 1, slot), tiling_->c0, computeN);
                    }
                    SetFlag<HardEvent::MTE1_M>(nextReadyEvt);
                }
                LocalTensor<dedyType> a0(TPosition::A2, buf * al0BufBytes_, al0BufBytes_ / sizeof(dedyType));
                LocalTensor<filterType> b0w(TPosition::B2, buf * bl0BufBytes_, bl0BufBytes_ / sizeof(filterType));
                WaitFlag<HardEvent::MTE1_M>(readyEvt);
                for (uint32_t slot = 0; slot < 4; ++slot) {
                    LocalTensor<filterType> b0s = b0w[slot * b0SlotElems];
                    LocalTensor<L0cT> c0s(TPosition::CO1, c0Bank * cs2C0BankBytes_ + slot * slotBytes, slotElems);
                    MmadParams mmCommand;
                    mmCommand.m = computeM;
                    mmCommand.n = computeN;
                    mmCommand.k = tiling_->c0;
                    // bias 混入：cblk==0 的每 slot 首个 Mmad 以 C2 的 BT 为 C 初值
                    // （P1e 先例：cmatrixSource=true + isBias + LoadBiasToBT/FIX_M_BIAS 握手），
                    // L0C = bias + A·B → fixpipe F322F16 直出即 golden 前置
                    // （RINT16(convF32+biasF32)），AIV 直织无需再加。
                    if (cblk == 0 && hasBias_) {
                        LocalTensor<L0cT> biasBT(TPosition::C2, 0, computeN);
                        mmCommand.cmatrixInitVal = false;
                        Mmad(c0s, a0, b0s, biasBT, mmCommand);
                    } else {
                        mmCommand.cmatrixInitVal = (cblk == 0);
                        mmCommand.cmatrixSource = false;
                        Mmad(c0s, a0, b0s, mmCommand);
                    }
                }
                if (computeM * computeN < SMALL_KERNEL_MN_PIPE_BARRIER_THRESHOLD) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_MTE1>(freeEvt);
            }
            // 本 blk 全 cblk 累加完成：M_FIX 语义已覆盖"全部 Mmad 完成"，
            // 此处不得 drain E0/E1（会吃掉下一 blk step0 依赖的 bank token → 多块任务死锁）。
            SetFlag<HardEvent::M_FIX>(c0Evt);
            WaitFlag<HardEvent::M_FIX>(c0Evt);
            for (uint32_t slot = 0; slot < 4; ++slot) {
                CopyOutSplit2Slot(slot, batchIdx, nStart, computeN, computeM, c0Bank, slotBytes,
                                  static_cast<uint32_t>(m0 + blkOff), validM);
            }
            SetFlag<HardEvent::FIX_M>(c0Evt);
        }
        // 任务尾：排空 E0/E1 bank token（末 cblk 的 Mmad Set 各留 1）+ FIX_M 残留
        WaitFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT0);
        WaitFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT1);
        if (needReuseA1) {
            SetFlag<HardEvent::MTE1_MTE2>(a1Buf == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1);
        }
        if (needReuseB1) {
            SetFlag<HardEvent::MTE1_MTE2>(GetB1EventId(b1Buf));
        }
    }
}

__aicore__ inline void CalSplit2Blocks()
{
    if constexpr (CLS2_TMPL) {
        const uint64_t blockIdx = GetAicBlockIdx();
        // 任务 = (batch, m'' 任务, nIdx)，相位 a/b 在任务内并行（4 slot）。
        // usedCoreNum_/calRound_/tailCnt_ 已由 ComputeScalarTiling 的 cls2 分支计算。
        uint64_t curRound = calRound_ + (blockIdx < tailCnt_ ? 1 : 0);
        const uint64_t nCnt = nCnt_;
        const uint64_t perBatch = cs2MCnt_ * nCnt;
        uint64_t basicIdx = blockIdx;
        SetFlag<HardEvent::MTE1_MTE2>(LOCAL_EVT_SLOT0);
        SetFlag<HardEvent::MTE1_MTE2>(GetB1EventId(0));
        if (a1Pbuffer_ > 1 && curRound > 1) {
            SetFlag<HardEvent::MTE1_MTE2>(LOCAL_EVT_SLOT1);
        }
        if (b1Pbuffer_ > 1 && curRound > 1) {
            SetFlag<HardEvent::MTE1_MTE2>(GetB1EventId(1));
        }
        uint32_t batchIdx = static_cast<uint32_t>(basicIdx / perBatch);
        uint64_t rem = basicIdx - static_cast<uint64_t>(batchIdx) * perBatch;
        uint32_t mTask = static_cast<uint32_t>(rem / nCnt);
        uint32_t nIdx = static_cast<uint32_t>(rem - static_cast<uint64_t>(mTask) * nCnt);
        WaitFlag<HardEvent::MTE1_MTE2>(LOCAL_EVT_SLOT0);
        WaitFlag<HardEvent::MTE1_MTE2>(GetB1EventId(0));
        PreloadSplit2A1(batchIdx, mTask * cs2Scm_, 0);
        InitStaticL1(nIdx, 0);
        SetFlag<HardEvent::MTE2_MTE1>(LOCAL_EVT_SLOT0);
        SetFlag<HardEvent::MTE2_MTE1>(GetB1EventId(0));
        for (uint64_t round = 0; round < curRound; ++round) {
            const uint32_t a1Buf = a1Pbuffer_ > 1 ? static_cast<uint32_t>(round & 1U) : 0;
            const uint32_t b1Buf = b1Pbuffer_ > 1 ? static_cast<uint32_t>(round & 1U) : 0;
            const bool hasNext = round + 1 < curRound;
            const bool needReuseA1 = a1Pbuffer_ > 1 ? round + 2 < curRound : hasNext;
            const bool needReuseB1 = b1Pbuffer_ > 1 ? round + 2 < curRound : hasNext;
            uint32_t nextBatchIdx = 0;
            uint32_t nextMTask = 0;
            uint32_t nextNIdx = 0;
            if (hasNext) {
                uint64_t nextBasicIdx = basicIdx + usedCoreNum_;
                nextBatchIdx = static_cast<uint32_t>(nextBasicIdx / perBatch);
                uint64_t nextRem = nextBasicIdx - static_cast<uint64_t>(nextBatchIdx) * perBatch;
                nextMTask = static_cast<uint32_t>(nextRem / nCnt);
                nextNIdx = static_cast<uint32_t>(nextRem - static_cast<uint64_t>(nextMTask) * nCnt);
                if (a1Pbuffer_ > 1) {
                    const uint32_t nextA1Buf = a1Buf ^ 1U;
                    WaitFlag<HardEvent::MTE1_MTE2>(nextA1Buf == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1);
                    PreloadSplit2A1(nextBatchIdx, nextMTask * cs2Scm_, nextA1Buf);
                }
                if (b1Pbuffer_ > 1) {
                    const uint32_t nextB1Buf = b1Buf ^ 1U;
                    WaitFlag<HardEvent::MTE1_MTE2>(GetB1EventId(nextB1Buf));
                    LoadSmallBlockB1(nextNIdx, nextB1Buf);
                    SetFlag<HardEvent::MTE2_MTE1>(GetB1EventId(nextB1Buf));
                }
                if (a1Pbuffer_ > 1 && nextNIdx == nIdx) {
                    const uint32_t nextA1Buf = a1Buf ^ 1U;
                    SetFlag<HardEvent::MTE2_MTE1>(nextA1Buf == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1);
                }
            }
            CalSplit2Task(batchIdx, mTask, nIdx, a1Buf, b1Buf, needReuseA1, needReuseB1);
            if (hasNext) {
                if (a1Pbuffer_ == 1) {
                    WaitFlag<HardEvent::MTE1_MTE2>(LOCAL_EVT_SLOT0);
                    PreloadSplit2A1(nextBatchIdx, nextMTask * cs2Scm_, 0);
                }
                if (b1Pbuffer_ == 1) {
                    WaitFlag<HardEvent::MTE1_MTE2>(GetB1EventId(0));
                    LoadSmallBlockB1(nextNIdx, 0);
                    SetFlag<HardEvent::MTE2_MTE1>(GetB1EventId(0));
                }
                const bool switchN = nextNIdx != nIdx;
                if (switchN) {
                    LoadSmallBlockChannelWise(nextNIdx);
                }
                if (a1Pbuffer_ == 1 || switchN) {
                    const uint32_t nextA1Buf = a1Pbuffer_ > 1 ? a1Buf ^ 1U : 0;
                    SetFlag<HardEvent::MTE2_MTE1>(nextA1Buf == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1);
                }
                basicIdx += usedCoreNum_;
                batchIdx = nextBatchIdx;
                mTask = nextMTask;
                nIdx = nextNIdx;
            }
        }
        for (uint32_t bank = 0; bank < cs2C0Pbuffer_; ++bank) {
            if (cs2C0BankUsed_[bank]) {
                WaitFlag<HardEvent::FIX_M>(bank == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1);
            }
        }
        // AIC 全部任务完成（FIX 管道序）→ 通知配对 AIV interleave
        CrossCoreSetFlag<CLS2_CROSS_SYNC_MODE, PIPE_FIX>(CLS2_CROSS_FLAG_ID);
    }
}

// ==================== cls2 AIV interleave ====================
// W 交织寄存器内联在文件级自由函数 Cls2InterleaveVf（见文件头部）；类内 static 成员版
// 在 vec 核上指令静默丢弃（实测每任务仅前几批执行）。
// y[n, 2h+a, 2j+b] = ws[a*2+b, n, h*wo+j] + bias[n]；W 交织用 Interleave 指令（输入输出等长，
// 两源寄存器 → 交织连续输出），H 交织按行落点（行级无 shuffle）。

// 单批（hRows 行 × 相位 a）：两 slot 段 GM→UB → interleave → (+bias) → y 行批。
// evtMte3ToMte2：批间 MTE3_MTE2 链（KS 原版 Rearrange2GmForL0cToWorkSpace 先例）——
// 上批 MTE3（y 写）完成后才允许本批 MTE2 覆盖 inBuf；缺失时 a=1 批的 MTE2 装载
// 与 a=0 批的 V interleave 读竞态，a=0 批织出相位 1 数据（偶行整行错相位）。
__aicore__ inline void Cls2InterleaveBatch(uint32_t batchIdx, uint32_t nStart, uint32_t nCount, uint32_t hStart,
                                           uint32_t hRows, uint32_t a, bool firstBatch)
{
    if constexpr (CLS2_TMPL) {
        const uint32_t wo = cs2Wo_;
        const uint32_t wi = tiling_->wi;
        const uint32_t mt = cs2MTotal_;
        const uint32_t vfLen = platform::GetVRegSize() / sizeof(yType);
        const uint32_t batchL = hRows * wo;
        const uint32_t streamL = nCount * batchL;
        const uint32_t paddedTotal = static_cast<uint32_t>(DivCeil(streamL, vfLen)) * vfLen;
        const uint16_t repeatTimes = static_cast<uint16_t>(paddedTotal / vfLen);
        const uint32_t ubSpanElems = cs2UbSpanBytes_ / sizeof(yType);
        LocalTensor<yType> inBuf(TPosition::VECIN, 0, ubSpanElems);
        LocalTensor<yType> outBuf(TPosition::VECOUT, cs2UbSpanBytes_, ubSpanElems);
        const uint64_t base0 = 128ULL +
                               ((static_cast<uint64_t>(a * 2) * tiling_->batch + batchIdx) * cs2CinAlign_ + nStart) *
                                   mt;
        const uint64_t base1 = 128ULL + ((static_cast<uint64_t>(a * 2 + 1) * tiling_->batch + batchIdx) * cs2CinAlign_ +
                                         nStart) *
                                            mt;
        if (!firstBatch) {
            WaitFlag<HardEvent::MTE3_MTE2>(LOCAL_EVT_SLOT0);
        }
        // DataCopyExtParams::blockLen is in bytes for GM<->UB DataCopyPad.  相位内相邻 n 的
        // ws 源间隔 mTotal、段长 batchL（均为 32B 对齐：wo%16==0）；UB 侧 dstStride=0 紧拼。
        DataCopyExtParams gmToUbParams{static_cast<uint16_t>(nCount), static_cast<uint32_t>(batchL * sizeof(yType)),
                                       static_cast<uint32_t>((mt - batchL) * sizeof(yType)), 0, 0};
        DataCopyPadExtParams<yType> noPadParams{false, 0, 0, 0};
        DataCopyPad<yType, PaddingMode::Normal>(inBuf, cs2WsGm_[base0 + static_cast<uint64_t>(hStart) * wo],
                                                gmToUbParams, noPadParams);
        DataCopyPad<yType, PaddingMode::Normal>(
            inBuf[paddedTotal], cs2WsGm_[base1 + static_cast<uint64_t>(hStart) * wo], gmToUbParams, noPadParams);
        SetFlag<HardEvent::MTE2_V>(LOCAL_EVT_SLOT0);
        WaitFlag<HardEvent::MTE2_V>(LOCAL_EVT_SLOT0);
        // bias 已在 AIC 侧 Mmad 以 C2 BT 为 C 初值混入（fp32 域），AIV 只织不加。
        // n 维折进 vfLen：[n 段平铺] 两相位流一次交织即 [n][hRows 完整行] 紧拼流
        // （pad 垃圾只在流尾，MTE3 不触碰）；lane 利用率从 batchL/vfLen 提到 1。
        Cls2InterleaveVf<yType>((__ubuf__ yType*)inBuf.GetPhyAddr(), (__ubuf__ yType*)(inBuf[paddedTotal]).GetPhyAddr(),
                                (__ubuf__ yType*)outBuf.GetPhyAddr(), (__ubuf__ yType*)(outBuf[vfLen]).GetPhyAddr(),
                                vfLen, vfLen * 2, static_cast<uint16_t>(repeatTimes));
        SetFlag<HardEvent::V_MTE3>(LOCAL_EVT_SLOT0);
        WaitFlag<HardEvent::V_MTE3>(LOCAL_EVT_SLOT0);
        // 逐 h 跨 n strided 写：行 2(hStart+h)+a、宽 wi=2*wo；同 h 相邻 n 的源差 2*batchL、
        // 目的差 diHiWi（目的/burstLen 均 32B 对齐：wo%16==0 → 4wo B）。UB->GM 的 srcStride
        // 单位是 32B 块而非字节（arch35 契约，conv_bp_sub_func_deterministic_common 先例
        // gapBytes >> 5）；dstStride 仍为字节。gap = 4wo(hRows-1) B 恒为 64B 倍数可整除。
        DataCopyExtParams ubToGmParams{static_cast<uint16_t>(nCount), static_cast<uint32_t>(2U * wo * sizeof(yType)),
                                       static_cast<uint32_t>((2U * batchL - 2U * wo) * sizeof(yType) >> 5),
                                       static_cast<uint32_t>((diHiWi_ - 2U * wo) * sizeof(yType)), 0};
        for (uint32_t h = 0; h < hRows; ++h) {
            const uint64_t dstBase = (static_cast<uint64_t>(batchIdx) * tiling_->cin + nStart) * diHiWi_ +
                                     static_cast<uint64_t>(2 * (hStart + h) + a) * wi;
            DataCopyPad(yGm_[dstBase], outBuf[static_cast<uint64_t>(h) * wo * 2U], ubToGmParams);
        }
        SetFlag<HardEvent::MTE3_MTE2>(LOCAL_EVT_SLOT0);
    }
}

// AIV 侧任务：与配对 AIC 相同的任务划分，逐 (n, a, 行批) interleave。
__aicore__ inline void Cls2InterleaveAll()
{
    if constexpr (CLS2_TMPL) {
        const uint64_t blockIdx = GetAicBlockIdx();
        const uint64_t nCnt = nCnt_;
        const uint64_t perBatch = cs2MCnt_ * nCnt;
        // usedCoreNum_/calRound_/tailCnt_ 已由 ComputeScalarTiling 的 cls2 分支按同一公式计算
        uint64_t curRound = calRound_ + (blockIdx < tailCnt_ ? 1 : 0);
        uint64_t basicIdx = blockIdx;
        if (curRound > 0) {
            // 等 AIC 配对核的 ws 全部落盘（AIC 末尾 FIX 管道置位）
            CrossCoreWaitFlag<CLS2_CROSS_SYNC_MODE, PIPE_MTE2>(CLS2_CROSS_FLAG_ID);
        }
        bool firstBatch = true;
        for (uint64_t round = 0; round < curRound; ++round) {
            uint32_t batchIdx = static_cast<uint32_t>(basicIdx / perBatch);
            uint64_t rem = basicIdx - static_cast<uint64_t>(batchIdx) * perBatch;
            uint32_t mTask = static_cast<uint32_t>(rem / nCnt);
            uint32_t nIdx = static_cast<uint32_t>(rem - static_cast<uint64_t>(mTask) * nCnt);
            const uint32_t nStart = nIdx * tiling_->singleCoreCin;
            uint32_t curN = tiling_->cin - nStart;
            curN = curN < tiling_->singleCoreCin ? curN : tiling_->singleCoreCin;
            const uint64_t m0 = static_cast<uint64_t>(mTask) * cs2Scm_;
            uint32_t valid = static_cast<uint32_t>(cs2MTotal_ - m0);
            valid = valid < cs2Scm_ ? valid : cs2Scm_;
            const uint32_t hStart = m0 / cs2Wo_;
            const uint32_t tRows = (valid + cs2Wo_ - 1) / cs2Wo_;
            for (uint32_t n = nStart; n < nStart + curN; n += cs2NBlk_) {
                const uint32_t nCount = (nStart + curN - n) < cs2NBlk_ ? (nStart + curN - n) : cs2NBlk_;
                for (uint32_t a = 0; a < 2; ++a) {
                    uint32_t done = 0;
                    while (done < tRows) {
                        const uint32_t batch = (tRows - done) < cs2VecRows_ ? (tRows - done) : cs2VecRows_;
                        Cls2InterleaveBatch(batchIdx, n, nCount, hStart + done, batch, a, firstBatch);
                        firstBatch = false;
                        done += batch;
                    }
                }
            }
            basicIdx += usedCoreNum_;
        }
        if (!firstBatch) {
            // 消费最后一个写完成 token，保证静态事件槽在 kernel 返回前收支闭合。
            WaitFlag<HardEvent::MTE3_MTE2>(LOCAL_EVT_SLOT0);
        }
    }
}

#endif // CONV3D_BP_SMALL_KERNEL_SPLIT_FUNC_H
