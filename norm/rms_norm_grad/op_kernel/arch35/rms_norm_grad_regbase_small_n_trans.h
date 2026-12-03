/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_grad_regbase_small_n_trans.h
 * \brief RmsNormGrad 小 N 转置模板（arch35 / RegBase）
 *
 * dy/x 按 [A,R] 行主序搬入，在 VF 内转成 [R,A] 后沿 A 向量量化：每个 A chunk 内先求
 * mean_i = sum_j(dy_ij * gamma_j * xhat_ij) / N，再算 dx_ij = (dy_ij * gamma_j - xhat_ij * mean_i) * rstd_i，
 * 同时累加 dgamma_j = sum_i(dy_ij * xhat_ij)。各核 dgamma 部分和写入 workspace，SyncAll 后由 0 核合并。
 */
#ifndef OPS_BUILT_IN_TBE_IMPL_ASCENDC_RMS_NORM_GRAD_REGBASE_SMALL_N_TRANS_H
#define OPS_BUILT_IN_TBE_IMPL_ASCENDC_RMS_NORM_GRAD_REGBASE_SMALL_N_TRANS_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "rms_norm_grad_regbase_common.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace RmsNormGrad {
using namespace AscendC;
using NormCommon::NormCommonRegbase::LoadRegForDtype;

constexpr int32_t TRANS_ADDR_LIST_SIZE = NCHW_CONV_ADDR_LIST_SIZE;
// 各核 dgamma 部分和在 workspace 中按一个 FP32 向量长度对齐。
constexpr uint32_t WS_PARTIAL_ALIGN = 64;

template <typename T_DY, typename T_X, typename T_GAMMA, typename T_DGAMMA>
class RmsNormGradSmallNTrans {
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
    static constexpr uint32_t VL_FP32 = RmsNormGradRegbase::GetVRegSize() / sizeof(float);

public:
    __aicore__ inline explicit RmsNormGradSmallNTrans(TPipe* pipe) { pPipe = pipe; }

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma,
                                GM_ADDR workspace, const RmsNormGradSmallNTransTilingData* tiling)
    {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        numRow = tiling->numRow;
        numCol = tiling->numCol;
        rAligned = tiling->rAligned;
        rTileBase = tiling->rTileBase;
        tileALen = tiling->tileALen;
        usedCoreNum = tiling->usedCoreNum;
        avgFactor = tiling->avgFactor;
        rBlocks = ops::CeilDiv(static_cast<int64_t>(rAligned), static_cast<int64_t>(rTileBase));

        // 商余法把连续 A 行均衡分核。
        int64_t blockIdx = GetBlockIdx();
        int64_t baseRowsPerCore = static_cast<int64_t>(numRow) / usedCoreNum;
        int64_t extraRowCoreNum = static_cast<int64_t>(numRow) % usedCoreNum;
        beginRow = blockIdx * baseRowsPerCore + (blockIdx < extraRowCoreNum ? blockIdx : extraRowCoreNum);
        coreRowNum = baseRowsPerCore + (blockIdx < extraRowCoreNum ? 1 : 0);

        dyGm.SetGlobalBuffer((__gm__ T_DY*)dy);
        xGm.SetGlobalBuffer((__gm__ T_X*)x);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd);
        gammaGm.SetGlobalBuffer((__gm__ T_GAMMA*)gamma);
        dxGm.SetGlobalBuffer((__gm__ T_X*)dx);
        dgammaGm.SetGlobalBuffer((__gm__ T_DGAMMA*)dgamma);
        wsGm.SetGlobalBuffer((__gm__ float*)GetUserWorkspace(workspace));

        uint64_t xShapeLen = tileALen * rAligned;
        pPipe->InitBuffer(dyRowQueue_, BUFFER_NUM, xShapeLen * sizeof(T_DY));
        pPipe->InitBuffer(xRowQueue_, BUFFER_NUM, xShapeLen * sizeof(T_X));
        pPipe->InitBuffer(rstdQueue_, BUFFER_NUM, tileALen * sizeof(float));
        pPipe->InitBuffer(gammaQueue_, 1, rAligned * sizeof(T_GAMMA));
        pPipe->InitBuffer(dyTransBuf_, xShapeLen * sizeof(T_DY));
        pPipe->InitBuffer(xTransBuf_, xShapeLen * sizeof(T_X));
        pPipe->InitBuffer(dxTransBuf_, xShapeLen * sizeof(T_X));
        pPipe->InitBuffer(dxRowQueue_, 1, xShapeLen * sizeof(T_X));
        // 每个 A chunk 的中间量，列 j 占一个 FP32 向量。
        pPipe->InitBuffer(qBuf_, rAligned * VL_FP32 * sizeof(float));
        pPipe->InitBuffer(xhatBuf_, rAligned * VL_FP32 * sizeof(float));
        pPipe->InitBuffer(dgammaAccBuf_, rAligned * VL_FP32 * sizeof(float));
        pPipe->InitBuffer(partialBuf_, WS_PARTIAL_ALIGN * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        InitDgammaAcc();
        CopyInGamma();
        LocalTensor<T_GAMMA> gammaLocal = gammaQueue_.DeQue<T_GAMMA>();
        __ubuf__ T_GAMMA* gammaAddr = (__ubuf__ T_GAMMA*)gammaLocal.GetPhyAddr();

        uint64_t coreTileCount = static_cast<uint64_t>(coreRowNum) / tileALen +
                                 static_cast<uint64_t>(static_cast<uint64_t>(coreRowNum) % tileALen != 0);
        int64_t endRow = beginRow + coreRowNum;
        if (coreTileCount > 0) {
            uint32_t firstTileALen = static_cast<uint32_t>(
                coreRowNum < static_cast<int64_t>(tileALen) ? coreRowNum : static_cast<int64_t>(tileALen));
            CopyInTile(beginRow, firstTileALen);
        }
        for (uint64_t tileIdx = 0; tileIdx < coreTileCount; ++tileIdx) {
            int64_t curRow = beginRow + static_cast<int64_t>(tileIdx * tileALen);
            uint32_t curTileALen = static_cast<uint32_t>(
                endRow - curRow < static_cast<int64_t>(tileALen) ? endRow - curRow : static_cast<int64_t>(tileALen));
            int64_t nextRow = curRow + curTileALen;
            bool hasNextTile = nextRow < endRow;
            int64_t nextRowNum = endRow - nextRow;
            uint32_t nextTileALen = static_cast<uint32_t>(
                nextRowNum < static_cast<int64_t>(tileALen) ? nextRowNum : static_cast<int64_t>(tileALen));
            Compute(curTileALen, gammaAddr);
            // 计算完成后再搬入下一 tile，避免 MTE2 写 UB 与 VF 读写 UB 争用。
            if (hasNextTile) {
                CopyInTile(nextRow, nextTileALen);
            }
            CopyOutDx(curRow * numCol, curTileALen);
        }
        gammaQueue_.FreeTensor(gammaLocal);
        ReduceAndMergeDgamma();
    }

private:
    // 行主序 [A,R] 整块搬入；R 无补齐时一个 burst，有补齐时按行加 dstStride。
    __aicore__ inline void CopyInTile(int64_t startRow, uint32_t tileRows)
    {
        DataCopyExtParams params;
        params.blockCount = rAligned == numCol ? 1 : static_cast<uint16_t>(tileRows);
        params.blockLen = rAligned == numCol ?
                              static_cast<uint32_t>(static_cast<uint64_t>(tileRows) * numCol * sizeof(T_DY)) :
                              static_cast<uint32_t>(numCol * sizeof(T_DY));
        params.srcStride = 0;
        params.dstStride = rAligned == numCol ? 0 :
                                                static_cast<uint32_t>((rAligned - numCol) * sizeof(T_DY) / BLOCK_SIZE);
        params.rsv = 0;
        // 补齐列不参与计算、也不搬出，这里不做补零；按行搬运时用 dstStride 跳过补齐区。
        DataCopyPadExtParams<T_DY> padParams;
        padParams.isPad = false;
        LocalTensor<T_DY> dyLocal = dyRowQueue_.AllocTensor<T_DY>();
        DataCopyPad(dyLocal, dyGm[startRow * numCol], params, padParams);
        dyRowQueue_.EnQue(dyLocal);

        DataCopyExtParams xParams;
        xParams.blockCount = params.blockCount;
        xParams.blockLen = params.blockLen / sizeof(T_DY) * sizeof(T_X);
        xParams.srcStride = 0;
        xParams.dstStride = static_cast<uint32_t>((rAligned - numCol) * sizeof(T_X) / BLOCK_SIZE);
        xParams.rsv = 0;
        DataCopyPadExtParams<T_X> xPadParams;
        xPadParams.isPad = false;
        LocalTensor<T_X> xLocal = xRowQueue_.AllocTensor<T_X>();
        DataCopyPad(xLocal, xGm[startRow * numCol], xParams, xPadParams);
        xRowQueue_.EnQue(xLocal);

        DataCopyExtParams rstdParams;
        rstdParams.blockCount = 1;
        rstdParams.blockLen = tileRows * sizeof(float);
        rstdParams.srcStride = 0;
        rstdParams.dstStride = 0;
        rstdParams.rsv = 0;
        DataCopyPadExtParams<float> rstdPadParams;
        rstdPadParams.isPad = false;
        LocalTensor<float> rstdLocal = rstdQueue_.AllocTensor<float>();
        DataCopyPad(rstdLocal, rstdGm[startRow], rstdParams, rstdPadParams);
        rstdQueue_.EnQue(rstdLocal);
    }

    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T_GAMMA> gammaLocal = gammaQueue_.AllocTensor<T_GAMMA>();
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = numCol * sizeof(T_GAMMA);
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        DataCopyPadExtParams<T_GAMMA> padParams;
        padParams.isPad = false;
        DataCopyPad(gammaLocal, gammaGm, params, padParams);
        gammaQueue_.EnQue(gammaLocal);
    }

    // [A,R] -> [R,A]：按 16x16 B16 块转置，A 向每迭代 16 行，R 向每个 rTileBase 列一个块。
    __aicore__ inline void TransposeToColMajor(const LocalTensor<T_DY>& src, const LocalTensor<T_DY>& dst,
                                               uint32_t curTileALen)
    {
        uint32_t aRepeatTimes = ops::CeilDiv(curTileALen, static_cast<uint32_t>(rTileBase));
        for (int i = 0; i < rBlocks; i++) {
            TransDataTo5HDParams params;
            params.repeatTimes = aRepeatTimes;
            // 迭代间 A 向前进 16 行：源跨 16*rAligned 个 B16，目的跨 16 个 B16，步长单位为 32B。
            params.srcRepStride = aRepeatTimes == 1 ? 0 : rAligned;
            params.dstRepStride = aRepeatTimes == 1 ? 0 : 1;
            LocalTensor<T_DY> srcLocalList[TRANS_ADDR_LIST_SIZE];
            LocalTensor<T_DY> dstLocalList[TRANS_ADDR_LIST_SIZE];
            for (int j = 0; j < TRANS_ADDR_LIST_SIZE; j++) {
                srcLocalList[j] = src[rAligned * j + rTileBase * i];
                dstLocalList[j] = dst[(rTileBase * i + j) * tileALen];
            }
            AscendC::TransDataTo5HD<T_DY>(dstLocalList, srcLocalList, params);
        }
    }

    // [R,A] -> [A,R]：源表项为 R 向连续 16 列，目的表项为 A 向连续 16 行。
    __aicore__ inline void TransposeToRowMajor(const LocalTensor<T_X>& src, const LocalTensor<T_X>& dst,
                                               uint32_t curTileALen)
    {
        uint32_t aRepeatTimes = ops::CeilDiv(curTileALen, static_cast<uint32_t>(rTileBase));
        for (int i = 0; i < rBlocks; i++) {
            TransDataTo5HDParams params;
            params.repeatTimes = aRepeatTimes;
            params.srcRepStride = aRepeatTimes == 1 ? 0 : 1;
            params.dstRepStride = aRepeatTimes == 1 ? 0 : rAligned;
            LocalTensor<T_X> srcLocalList[TRANS_ADDR_LIST_SIZE];
            LocalTensor<T_X> dstLocalList[TRANS_ADDR_LIST_SIZE];
            for (int j = 0; j < TRANS_ADDR_LIST_SIZE; j++) {
                srcLocalList[j] = src[rTileBase * tileALen * i + tileALen * j];
                dstLocalList[j] = dst[rTileBase * i + rAligned * j];
            }
            AscendC::TransDataTo5HD<T_X>(dstLocalList, srcLocalList, params);
        }
    }

    __aicore__ inline void InitDgammaAcc()
    {
        __ubuf__ float* dgammaAccAddr = (__ubuf__ float*)dgammaAccBuf_.Get<float>().GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> zeroReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            Duplicate(zeroReg, float(0.0), pregFull);
            for (uint16_t r = 0; r < static_cast<uint16_t>(numCol); ++r) {
                StoreAlign(dgammaAccAddr + r * VL_FP32, zeroReg, pregFull);
            }
        }
    }

    __aicore__ inline void Compute(uint32_t curTileALen, __ubuf__ T_GAMMA* gammaAddr)
    {
        LocalTensor<T_DY> dyRowLocal = dyRowQueue_.DeQue<T_DY>();
        LocalTensor<T_X> xRowLocal = xRowQueue_.DeQue<T_X>();
        LocalTensor<float> rstdLocal = rstdQueue_.DeQue<float>();
        LocalTensor<T_DY> dyTrans = dyTransBuf_.Get<T_DY>();
        LocalTensor<T_X> xTrans = xTransBuf_.Get<T_X>();
        LocalTensor<T_X> dxTrans = dxTransBuf_.Get<T_X>();
        TransposeToColMajor(dyRowLocal, dyTrans, curTileALen);
        TransposeToColMajor(xRowLocal, xTrans, curTileALen);
        dyRowQueue_.FreeTensor(dyRowLocal);
        xRowQueue_.FreeTensor(xRowLocal);

        __ubuf__ T_DY* dyAddr = (__ubuf__ T_DY*)dyTrans.GetPhyAddr();
        __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xTrans.GetPhyAddr();
        __ubuf__ T_X* dxAddr = (__ubuf__ T_X*)dxTrans.GetPhyAddr();
        __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        __ubuf__ float* qAddr = (__ubuf__ float*)qBuf_.Get<float>().GetPhyAddr();
        __ubuf__ float* xhatAddr = (__ubuf__ float*)xhatBuf_.Get<float>().GetPhyAddr();
        __ubuf__ float* dgammaAccAddr = (__ubuf__ float*)dgammaAccBuf_.Get<float>().GetPhyAddr();

        uint32_t sreg = curTileALen;
        uint16_t aChunks = (sreg + VL_FP32 - 1) / VL_FP32;
        // UpdateMask 会递减 maskCount，必须跨 A chunk 持久保存。
        uint32_t maskCount = sreg;

        // 整个 tile 放在一个 VF 内：同一 UB 地址跨 chunk 读写（q/xhat/dgammaAcc）必须用 LocalMemBar 显式保序，
        // VF 边界和 PipeBarrier<PIPE_V> 都不保证该顺序。列地址用 32 位偏移逐步递增，减少标量侧的乘加开销。
        // 两遍的寄存器用内层作用域隔开、列循环不做全展开：寄存器再多就会溢出 VF 栈（编译期报 stack size 超限）。
        uint16_t numRows = static_cast<uint16_t>(numCol);
        uint32_t colStride = static_cast<uint32_t>(tileALen);
        __VEC_SCOPE__
        {
            RegTensor<float> rstdReg, negMeanRstdReg;
            MaskReg pregLoop;
            for (uint16_t a = 0; a < aChunks; ++a) {
                uint32_t aOff = a * VL_FP32;
                uint32_t vecOff = 0;
                pregLoop = UpdateMask<float>(maskCount);
                {
                    RegTensor<float> dyReg, xReg, gammaReg, xhatReg, qReg, meanReg, dgAccReg;
                    // 同一 A chunk 内：先求每行 mean，再算 dx；rstd/mean 以向量形式直接留在寄存器中。
                    LoadAlign(rstdReg, rstdAddr + aOff);
                    Duplicate(meanReg, float(0.0), pregLoop);
                    for (uint16_t r = 0; r < numRows; ++r) {
                        LoadAndCast(dyReg, dyAddr, pregLoop, aOff + r * colStride);
                        LoadAndCast(xReg, xAddr, pregLoop, aOff + r * colStride);
                        LoadRegForDtype<T_GAMMA, LoadDist::DIST_BRC_B32, LoadDist::DIST_BRC_B16>(gammaAddr, gammaReg,
                                                                                                 pregLoop, r);
                        Mul(xhatReg, xReg, rstdReg, pregLoop);
                        StoreAlign(xhatAddr + vecOff, xhatReg, pregLoop);
                        Mul(qReg, dyReg, gammaReg, pregLoop);
                        StoreAlign(qAddr + vecOff, qReg, pregLoop);
                        // FMA: mean += q * xhat。
                        AscendC::Reg::MulAddDst(meanReg, qReg, xhatReg, pregLoop);
                        // x 已用完，寄存器复用为 dgamma 分量 dy * xhat。
                        Mul(xReg, dyReg, xhatReg, pregLoop);
                        LoadAlign(dgAccReg, dgammaAccAddr + vecOff);
                        Add(dgAccReg, dgAccReg, xReg, pregLoop);
                        StoreAlign(dgammaAccAddr + vecOff, dgAccReg, pregLoop);
                        vecOff += VL_FP32;
                    }
                    // dx = (q - xhat * mean) * rstd = q * rstd + xhat * (-mean * rstd)。
                    Muls(meanReg, meanReg, -avgFactor, pregLoop);
                    Mul(negMeanRstdReg, meanReg, rstdReg, pregLoop);
                }
                // q/xhat 刚写入 UB，读之前需要保序。
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                {
                    RegTensor<float> qReg, xhatReg, dxReg;
                    RegTensor<T_X> dxRegB16;
                    vecOff = 0;
                    for (uint16_t r = 0; r < numRows; ++r) {
                        LoadAlign(qReg, qAddr + vecOff);
                        LoadAlign(xhatReg, xhatAddr + vecOff);
                        Mul(dxReg, qReg, rstdReg, pregLoop);
                        // FMA: q * rstd + xhat * (-mean * rstd)。
                        AscendC::Reg::MulAddDst(dxReg, xhatReg, negMeanRstdReg, pregLoop);
                        Cast<T_X, float, castTraitB322B16>(dxRegB16, dxReg, pregLoop);
                        StoreAlign<T_X, StoreDist::DIST_PACK_B32>(dxAddr + aOff + r * colStride, dxRegB16, pregLoop);
                        vecOff += VL_FP32;
                    }
                }
                // 下一 chunk 会覆写 q/xhat/dgammaAcc，先等本 chunk 的读写全部完成。
                LocalMemBar<MemType::VEC_ALL, MemType::VEC_ALL>();
            }
        }

        rstdQueue_.FreeTensor(rstdLocal);

        // dx 转回 [A,R] 后搬出。
        LocalTensor<T_X> dxRowLocal = dxRowQueue_.AllocTensor<T_X>();
        TransposeToRowMajor(dxTrans, dxRowLocal, curTileALen);
        dxRowQueue_.EnQue(dxRowLocal);
    }

    __aicore__ inline void CopyOutDx(int64_t dxGmOffset, uint32_t curTileALen)
    {
        LocalTensor<T_X> dxRowLocal = dxRowQueue_.DeQue<T_X>();
        DataCopyExtParams params;
        params.blockCount = rAligned == numCol ? 1 : static_cast<uint16_t>(curTileALen);
        params.blockLen = rAligned == numCol ?
                              static_cast<uint32_t>(static_cast<uint64_t>(curTileALen) * numCol * sizeof(T_X)) :
                              static_cast<uint32_t>(numCol * sizeof(T_X));
        params.srcStride = rAligned == numCol ? 0 :
                                                static_cast<uint32_t>((rAligned - numCol) * sizeof(T_X) / BLOCK_SIZE);
        params.dstStride = 0;
        params.rsv = 0;
        DataCopyPad(dxGm[dxGmOffset], dxRowLocal, params);
        dxRowQueue_.FreeTensor(dxRowLocal);
    }

    __aicore__ inline void ReduceAndMergeDgamma()
    {
        // 各列沿 A 累加得到本核 dgamma 部分和。
        __ubuf__ float* dgammaAccAddr = (__ubuf__ float*)dgammaAccBuf_.Get<float>().GetPhyAddr();
        __ubuf__ float* partialAddr = (__ubuf__ float*)partialBuf_.Get<float>().GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> accReg, sumReg;
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            for (uint16_t r = 0; r < static_cast<uint16_t>(numCol); ++r) {
                LoadAlign(accReg, dgammaAccAddr + r * VL_FP32);
                Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, accReg, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(partialAddr + r, sumReg, pregOne);
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = rAligned * sizeof(float);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPad(wsGm[GetBlockIdx() * WS_PARTIAL_ALIGN], partialBuf_.Get<float>(), params);
        // 部分和落 GM 后再跨核同步。
        SyncAll();

        int64_t blockIdx = GetBlockIdx();
        if (blockIdx != 0) {
            return;
        }
        // 0 核合并各核部分和：workspace 连续，借 dy 转置 buffer 存放 [usedCoreNum, VL] 的 FP32 矩阵。
        // 准入保证单核行数 >= 8*VL，故 tileALen >= 512，dy 转置 buffer（>=512*16*2B）足以容纳 64 根 * 256B。
        uint16_t coreNum = static_cast<uint16_t>(usedCoreNum);
        LocalTensor<float> wsLocal = dyTransBuf_.Get<float>();
        DataCopyExtParams wsParams;
        wsParams.blockCount = 1;
        wsParams.blockLen = coreNum * WS_PARTIAL_ALIGN * sizeof(float);
        wsParams.srcStride = 0;
        wsParams.dstStride = 0;
        DataCopyPadExtParams<float> wsPadParams;
        wsPadParams.isPad = false;
        DataCopyPad(wsLocal, wsGm, wsParams, wsPadParams);
        PipeBarrier<PIPE_ALL>();

        __ubuf__ float* wsAddr = (__ubuf__ float*)wsLocal.GetPhyAddr();
        __ubuf__ float* sumAddr = (__ubuf__ float*)partialBuf_.Get<float>().GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> sumReg, curReg;
            uint32_t colCount = static_cast<uint32_t>(numCol);
            MaskReg pregCol = UpdateMask<float>(colCount);
            LoadAlign(sumReg, wsAddr);
            for (uint16_t c = 1; c < coreNum; ++c) {
                LoadAlign(curReg, wsAddr + c * WS_PARTIAL_ALIGN);
                Add(sumReg, sumReg, curReg, pregCol);
            }
            StoreAlign(sumAddr, sumReg, pregCol);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams dgParams;
        dgParams.blockCount = 1;
        dgParams.blockLen = numCol * sizeof(T_DGAMMA);
        dgParams.srcStride = 0;
        dgParams.dstStride = 0;
        DataCopyPad(dgammaGm, partialBuf_.Get<T_DGAMMA>(), dgParams);
    }

private:
    TPipe* pPipe;

    TQue<QuePosition::VECIN, 1> dyRowQueue_;
    TQue<QuePosition::VECIN, 1> xRowQueue_;
    TQue<QuePosition::VECIN, 1> rstdQueue_;
    TQue<QuePosition::VECIN, 1> gammaQueue_;
    TQue<QuePosition::VECOUT, 1> dxRowQueue_;
    TBuf<TPosition::VECCALC> dyTransBuf_;
    TBuf<TPosition::VECCALC> xTransBuf_;
    TBuf<TPosition::VECCALC> dxTransBuf_;
    TBuf<TPosition::VECCALC> qBuf_;
    TBuf<TPosition::VECCALC> xhatBuf_;
    TBuf<TPosition::VECCALC> dgammaAccBuf_;
    TBuf<TPosition::VECCALC> partialBuf_;

    GlobalTensor<T_DY> dyGm;
    GlobalTensor<T_X> xGm;
    GlobalTensor<float> rstdGm;
    GlobalTensor<T_GAMMA> gammaGm;
    GlobalTensor<T_X> dxGm;
    GlobalTensor<T_DGAMMA> dgammaGm;
    GlobalTensor<float> wsGm;

    int64_t numRow;
    int64_t numCol;
    int64_t rAligned;
    int64_t rTileBase;
    int64_t tileALen;
    int64_t usedCoreNum;
    int64_t beginRow{0};
    int64_t coreRowNum{0};
    int32_t rBlocks{1};
    float avgFactor;
};
} // namespace RmsNormGrad
#endif // OPS_BUILT_IN_TBE_IMPL_ASCENDC_RMS_NORM_GRAD_REGBASE_SMALL_N_TRANS_H
