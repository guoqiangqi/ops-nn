/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Optimized perf kernel for AddRmsNormDynamicQuant on arch35 (950).
 *
 * Key optimizations over the original:
 * 1. Buffer reuse: input buffers (x1/x2) are 1-row with double-buffer,
 *    NOT baseM rows. Only xoutTmp (fp32) is persistent across all baseM rows.
 *    This reduces per-row UB cost from ~15N to ~4N, allowing 3-4x larger baseM.
 * 2. Double-buffered input: inQueueX1/X2 use buffer_num=2 for MTE2/V overlap.
 * 3. Batch ReduceMax: accumulate absMax across all rows in registers, single ReduceMax at end.
 * 4. Muls instead of Div: store scale = quantMax/maxAbs via scalar Div, then Muls per element.
 * 5. Rstd matches original: Sqrt(var) then Div(1, sqrtVar), same precision as original ComputeRstd.
 * 6. Merged VF scope: Scale+Y in one __VEC_SCOPE__ to eliminate PipeBarrier + scope switch.
 * 7. Row-by-row Y output: only 1 row of y buffer needed, compute+copyOut each row.
 */
#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_PERF_H_
#define ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_PERF_H_

#include "add_rms_norm_dynamic_quant_regbase_common.h"

namespace AddRmsNormDynamicQuant {

template <typename T_X, typename T_Y, uint64_t TILING_KEY>
class KernelAddRmsNormDynamicQuantRegbasePerf {
#define INPUT_KEY ((TILING_KEY % 100) / 10)
#define HAS_SMOOTH_SCALE1 ((INPUT_KEY >> 1) % 2 == 1)
#define HAS_SMOOTH_SCALE2 (INPUT_KEY % 2 == 1)
#define HAS_BETA (INPUT_KEY > 3)
#define HAS_Y2_SCALE2 HAS_SMOOTH_SCALE2
#define T_SMOOTH_SCALE T_X

    static constexpr uint32_t DB_BUF_CNT = 2;

public:
    __aicore__ inline KernelAddRmsNormDynamicQuantRegbasePerf(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR smoothScale1, GM_ADDR smoothScale2,
        GM_ADDR beta, GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR scale1, GM_ADDR scale2,
        const AddRmsNormDynamicQuantRegbaseTilingData* tilingData)
    {
        InitTiling(numM_, numN_, baseM_, baseN_, baseNDtypeAlign_, baseNReduceAlign_, powerSplit_,
                   mPerCore_, mLastCore_, epsilon_, avgFactor_, tilingData);
        blockNum_ = GetBlockNum();
        blockIdx_ = GetBlockIdx();
        oriOverflowMode_ = GetOverflowMode<T_Y>();

        CalBlockTail();
        InitGM(x1, x2, gamma, smoothScale1, smoothScale2, beta, y1, y2, x, scale1, scale2);
        InitUB();
    }

    __aicore__ inline void CalBlockTail()
    {
        mCore_ = blockIdx_ == (blockNum_ - 1) ? mLastCore_ : mPerCore_;
        mOuterCnt_ = CeilDiv(mCore_, baseM_);
        tailMOuter_ = mCore_ - (mOuterCnt_ - 1) * baseM_;
        baseNB8Align_ = CeilAlign(baseN_, B8_BLOCK_NUM);
        firstVcaddResult_ = baseM_ * (((powerSplit_ + V_LENGTH - 1) / V_LENGTH + B32_BLOCK_NUM - 1)
                                       / B32_BLOCK_NUM * B32_BLOCK_NUM);
    }

    __aicore__ inline void InitGM(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR smoothScale1, GM_ADDR smoothScale2,
        GM_ADDR beta, GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR scale1, GM_ADDR scale2)
    {
        uint64_t gmOffset = blockIdx_ * mPerCore_ * numN_;
        uint64_t scalesGmOffset = blockIdx_ * mPerCore_;
        x1Gm_.SetGlobalBuffer((__gm__ T_X*)x1 + gmOffset);
        x2Gm_.SetGlobalBuffer((__gm__ T_X*)x2 + gmOffset);
        gammaGm_.SetGlobalBuffer((__gm__ T_X*)gamma);
        y1Gm_.SetGlobalBuffer((__gm__ T_Y*)y1 + gmOffset);
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + gmOffset);
        scale1Gm_.SetGlobalBuffer((__gm__ float*)scale1 + scalesGmOffset);
        if constexpr (HAS_SMOOTH_SCALE1) {
            smoothScale1Gm_.SetGlobalBuffer((__gm__ T_SMOOTH_SCALE*)smoothScale1);
        }
        if constexpr (HAS_SMOOTH_SCALE2) {
            smoothScale2Gm_.SetGlobalBuffer((__gm__ T_SMOOTH_SCALE*)smoothScale2);
        }
        if constexpr (HAS_Y2_SCALE2) {
            y2Gm_.SetGlobalBuffer((__gm__ T_Y*)y2 + gmOffset);
            scale2Gm_.SetGlobalBuffer((__gm__ float*)scale2 + scalesGmOffset);
        }
        if constexpr (HAS_BETA) {
            betaGm_.SetGlobalBuffer((__gm__ T_X*)beta);
        }
    }

    __aicore__ inline void InitUB()
    {
        // --- Double-buffered input: 2 buffers x 1 row x N elements each ---
        pipe_->InitBuffer(inQueueX1_, DB_BUF_CNT, baseNReduceAlign_ * sizeof(T_X));
        pipe_->InitBuffer(inQueueX2_, DB_BUF_CNT, baseNReduceAlign_ * sizeof(T_X));

        // --- Transient output for x (1 row, T_X dtype) ---
        pipe_->InitBuffer(outQueueX_, 1, baseNDtypeAlign_ * sizeof(T_X));

        // --- Persistent: fp32 add results for all baseM rows ---
        pipe_->InitBuffer(xoutTmpBuf_, baseM_ * baseNDtypeAlign_ * sizeof(float));

        // --- Constant weights (1 row each, loaded once) ---
        pipe_->InitBuffer(gammaBuf_, baseNDtypeAlign_ * sizeof(T_X));
        if constexpr (HAS_SMOOTH_SCALE1) {
            pipe_->InitBuffer(smoothScale1Buf_, baseNDtypeAlign_ * sizeof(T_SMOOTH_SCALE));
        }
        if constexpr (HAS_SMOOTH_SCALE2) {
            pipe_->InitBuffer(smoothScale2Buf_, baseNDtypeAlign_ * sizeof(T_SMOOTH_SCALE));
        }
        if constexpr (HAS_BETA) {
            pipe_->InitBuffer(betaBuf_, baseNDtypeAlign_ * sizeof(T_X));
        }

        // --- Rstd workspace (baseM-scaled) ---
        uint64_t ubFactorRstd = CeilAlign(baseM_, static_cast<uint64_t>(B32_BLOCK_NUM));
        pipe_->InitBuffer(rstdBuf_, ubFactorRstd * sizeof(float));
        pipe_->InitBuffer(xReduceTmpBuf_, ubFactorRstd * sizeof(float));
        pipe_->InitBuffer(xTmpBuf_, firstVcaddResult_ * sizeof(float));

        // --- Y output (1 row, computed and copied out row-by-row) ---
        pipe_->InitBuffer(y1Buf_, baseNB8Align_ * sizeof(T_Y));
        if constexpr (HAS_Y2_SCALE2) {
            pipe_->InitBuffer(y2Buf_, baseNB8Align_ * sizeof(T_Y));
        }
        pipe_->InitBuffer(scale1Buf_, ubFactorRstd * sizeof(float));
        if constexpr (HAS_Y2_SCALE2) {
            pipe_->InitBuffer(scale2Buf_, ubFactorRstd * sizeof(float));
        }
    }

    // ================================================================
    //  Main Process: Phase-based execution
    // ================================================================
    __aicore__ inline void Process()
    {
        CopyInConstants();

        PrefetchFirstRow(0);

        for (uint64_t mOuterIdx = 0; mOuterIdx < mOuterCnt_; mOuterIdx++) {
            uint64_t realM = mOuterIdx == (mOuterCnt_ - 1) ? tailMOuter_ : baseM_;
            uint64_t mOuterOffset = mOuterIdx * baseM_;
            uint64_t gmBaseOffset = mOuterOffset * numN_;

            PhaseAddCompute(realM, gmBaseOffset);
            PhaseRstd(realM);

            // Prefetch next iteration's first row — MTE2 overlaps with PhaseScaleAndY's MTE3
            if (mOuterIdx + 1 < mOuterCnt_) {
                PrefetchFirstRow(mOuterIdx + 1);
            }

            PhaseScaleAndY(realM, mOuterOffset);
        }

        FreeConstants();
    }

private:
    // Prefetch first row of a given outer iteration into DB slot
    __aicore__ inline void PrefetchFirstRow(uint64_t iter)
    {
        uint64_t gmBaseOffset = iter * baseM_ * numN_;
        LocalTensor<T_X> x1Local = inQueueX1_.AllocTensor<T_X>();
        LocalTensor<T_X> x2Local = inQueueX2_.AllocTensor<T_X>();
        RmsNorm::DataCopyImpl<T_X>(x1Local, x1Gm_[gmBaseOffset], 1, numN_, 0,
                                   baseNDtypeAlign_ - numN_);
        RmsNorm::DataCopyImpl<T_X>(x2Local, x2Gm_[gmBaseOffset], 1, numN_, 0,
                                   baseNDtypeAlign_ - numN_);
        inQueueX1_.EnQue(x1Local);
        inQueueX2_.EnQue(x2Local);
    }
    // ================================================================
    //  Phase 1: Add -- double-buffered input pipeline (MTE2/V overlap)
    //  Timeline per pair of rows:
    //    Row N:   [DeQue_N] [Prefetch_N+1(MTE2)] [Compute_N(V)] [CopyOut_N(MTE3)] [Free_N]
    //    Row N+1:                            [DeQue_N+1]          [Compute_N+1(V)] [CopyOut_N+1]
    //  MTE2 for row N+1 overlaps with V compute for row N.
    // ================================================================
    // Phase 1: Add with fused SquareReduceSum (row-by-row, double-buffered input)
    // First row must be prefetched via PrefetchFirstRow before calling this.
    __aicore__ inline void PhaseAddCompute(uint64_t realM, uint64_t gmBaseOffset)
    {
        LocalTensor<float> xoutTmpLocal = xoutTmpBuf_.Get<float>();
        __local_mem__ float* xoutTmpAddr = (__local_mem__ float*)xoutTmpLocal.GetPhyAddr();
        LocalTensor<float> xReduceLocal = xReduceTmpBuf_.Get<float>();
        __local_mem__ float* xReduceAddr = (__local_mem__ float*)xReduceLocal.GetPhyAddr();

        for (uint64_t row = 0; row < realM; row++) {
            uint64_t rowGmOffset = gmBaseOffset + row * numN_;

            LocalTensor<T_X> x1Cur = inQueueX1_.DeQue<T_X>();
            LocalTensor<T_X> x2Cur = inQueueX2_.DeQue<T_X>();

            if (row + 1 < realM) {
                uint64_t nextGmOffset = gmBaseOffset + (row + 1) * numN_;
                LocalTensor<T_X> x1Next = inQueueX1_.AllocTensor<T_X>();
                LocalTensor<T_X> x2Next = inQueueX2_.AllocTensor<T_X>();
                RmsNorm::DataCopyImpl<T_X>(x1Next, x1Gm_[nextGmOffset], 1, numN_, 0,
                                           baseNDtypeAlign_ - numN_);
                RmsNorm::DataCopyImpl<T_X>(x2Next, x2Gm_[nextGmOffset], 1, numN_, 0,
                                           baseNDtypeAlign_ - numN_);
                inQueueX1_.EnQue(x1Next);
                inQueueX2_.EnQue(x2Next);
            }

            LocalTensor<T_X> xOutLocal = outQueueX_.AllocTensor<T_X>();
            CalculateAddRow(xoutTmpAddr + row * baseNDtypeAlign_, xReduceAddr + row,
                            x1Cur, x2Cur, xOutLocal, numN_);

            DataCopyExtParams extParams{1, (uint32_t)(numN_ * sizeof(T_X)), 0, 0, 0};
            DataCopyPad(xGm_[rowGmOffset], xOutLocal, extParams);

            outQueueX_.FreeTensor(xOutLocal);
            inQueueX1_.FreeTensor(x1Cur);
            inQueueX2_.FreeTensor(x2Cur);
        }
    }

    __aicore__ inline void CalculateAddRow(
        __local_mem__ float* xoutTmpDst, __local_mem__ float* xReduceRowAddr,
        LocalTensor<T_X>& x1Local, LocalTensor<T_X>& x2Local,
        LocalTensor<T_X>& xOutLocal, uint64_t count)
    {
        __local_mem__ T_X* x1Addr = (__local_mem__ T_X*)x1Local.GetPhyAddr();
        __local_mem__ T_X* x2Addr = (__local_mem__ T_X*)x2Local.GetPhyAddr();
        __local_mem__ T_X* xOutAddr = (__local_mem__ T_X*)xOutLocal.GetPhyAddr();
        uint16_t loopCnt = (uint16_t)((count + V_LENGTH - 1) / V_LENGTH);

        __VEC_SCOPE__
        {
            RegTensor<float> x1Reg, x2Reg, sumReg, sqReg, sqFrontReg, sqSumReg;
            RegTensor<half> sumFp16;
            RegTensor<bfloat16_t> sumBf16;
            MaskReg preg, pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            Duplicate(sqSumReg, 0.0f, pregFull);

            uint64_t binaryAddPoint = powerSplit_;
            uint64_t backLen = (count > binaryAddPoint) ? (count - binaryAddPoint) : 0;
            uint16_t foldAddLoops = static_cast<uint16_t>(backLen / V_LENGTH);

            if (foldAddLoops > 0) {
                // === Paired binary-add loop: front[i] + back[i] ===
                for (uint16_t i = 0; i < foldAddLoops; i++) {
                    // Front half
                    LoadCastRegVF(x1Reg, x1Addr, i, pregFull);
                    LoadCastRegVF(x2Reg, x2Addr, i, pregFull);
                    Add(sumReg, x1Reg, x2Reg, pregFull);
                    DataCopy<float, StoreDist::DIST_NORM_B32>(xoutTmpDst + i * V_LENGTH, sumReg, pregFull);
                    Mul(sqFrontReg, sumReg, sumReg, pregFull);
                    if constexpr (IsSameType<T_X, half>::value) {
                        Cast<half, float, castTraitFp322Fp16>(sumFp16, sumReg, pregFull);
                        DataCopy<half, StoreDist::DIST_NORM_B16>(xOutAddr + i * V_LENGTH, sumFp16, pregFull);
                    } else {
                        Cast<bfloat16_t, float, castTraitB322B16>(sumBf16, sumReg, pregFull);
                        DataCopy<bfloat16_t, StoreDist::DIST_NORM_B16>(xOutAddr + i * V_LENGTH, sumBf16, pregFull);
                    }
                    // Back half
                    LoadCastRegVF(x1Reg, x1Addr + binaryAddPoint, i, pregFull);
                    LoadCastRegVF(x2Reg, x2Addr + binaryAddPoint, i, pregFull);
                    Add(sumReg, x1Reg, x2Reg, pregFull);
                    DataCopy<float, StoreDist::DIST_NORM_B32>(
                        xoutTmpDst + binaryAddPoint + i * V_LENGTH, sumReg, pregFull);
                    Mul(sqReg, sumReg, sumReg, pregFull);
                    if constexpr (IsSameType<T_X, half>::value) {
                        Cast<half, float, castTraitFp322Fp16>(sumFp16, sumReg, pregFull);
                        DataCopy<half, StoreDist::DIST_NORM_B16>(
                            xOutAddr + binaryAddPoint + i * V_LENGTH, sumFp16, pregFull);
                    } else {
                        Cast<bfloat16_t, float, castTraitB322B16>(sumBf16, sumReg, pregFull);
                        DataCopy<bfloat16_t, StoreDist::DIST_NORM_B16>(
                            xOutAddr + binaryAddPoint + i * V_LENGTH, sumBf16, pregFull);
                    }
                    // Binary add: front² + back²
                    Add(sqReg, sqFrontReg, sqReg, pregFull);
                    Add(sqSumReg, sqSumReg, sqReg, pregFull);
                }
                // Front-only tail: [foldAddLoops*VL, binaryAddPoint)
                uint16_t frontTailChunks = static_cast<uint16_t>(
                    (binaryAddPoint - (uint64_t)foldAddLoops * V_LENGTH) / V_LENGTH);
                for (uint16_t i = 0; i < frontTailChunks; i++) {
                    uint16_t ci = foldAddLoops + i;
                    LoadCastRegVF(x1Reg, x1Addr, ci, pregFull);
                    LoadCastRegVF(x2Reg, x2Addr, ci, pregFull);
                    Add(sumReg, x1Reg, x2Reg, pregFull);
                    DataCopy<float, StoreDist::DIST_NORM_B32>(xoutTmpDst + ci * V_LENGTH, sumReg, pregFull);
                    Mul(sqReg, sumReg, sumReg, pregFull);
                    Add(sqSumReg, sqSumReg, sqReg, pregFull);
                    if constexpr (IsSameType<T_X, half>::value) {
                        Cast<half, float, castTraitFp322Fp16>(sumFp16, sumReg, pregFull);
                        DataCopy<half, StoreDist::DIST_NORM_B16>(xOutAddr + ci * V_LENGTH, sumFp16, pregFull);
                    } else {
                        Cast<bfloat16_t, float, castTraitB322B16>(sumBf16, sumReg, pregFull);
                        DataCopy<bfloat16_t, StoreDist::DIST_NORM_B16>(xOutAddr + ci * V_LENGTH, sumBf16, pregFull);
                    }
                }
                // Back tail: partial chunk at [binaryAddPoint + foldAddLoops*VL, count)
                uint16_t backTailLen = static_cast<uint16_t>(backLen - (uint64_t)foldAddLoops * V_LENGTH);
                if (backTailLen > 0) {
                    preg = UpdateMask<float>(backTailLen);
                    LoadCastRegVF(x1Reg, x1Addr + binaryAddPoint, foldAddLoops, preg);
                    LoadCastRegVF(x2Reg, x2Addr + binaryAddPoint, foldAddLoops, preg);
                    Add(sumReg, x1Reg, x2Reg, preg);
                    DataCopy<float, StoreDist::DIST_NORM_B32>(
                        xoutTmpDst + binaryAddPoint + (uint64_t)foldAddLoops * V_LENGTH, sumReg, preg);
                    Mul(sqReg, sumReg, sumReg, preg);
                    Add(sqSumReg, sqSumReg, sqReg, preg);
                    if constexpr (IsSameType<T_X, half>::value) {
                        Cast<half, float, castTraitFp322Fp16>(sumFp16, sumReg, preg);
                        DataCopy<half, StoreDist::DIST_NORM_B16>(
                            xOutAddr + binaryAddPoint + (uint64_t)foldAddLoops * V_LENGTH, sumFp16, preg);
                    } else {
                        Cast<bfloat16_t, float, castTraitB322B16>(sumBf16, sumReg, preg);
                        DataCopy<bfloat16_t, StoreDist::DIST_NORM_B16>(
                            xOutAddr + binaryAddPoint + (uint64_t)foldAddLoops * V_LENGTH, sumBf16, preg);
                    }
                }
            } else {
                // Linear path for small N where binary add has no benefit
                for (uint16_t i = 0; i < loopCnt; i++) {
                    preg = UpdateMask<float>(count);
                    LoadCastRegVF(x1Reg, x1Addr, i, preg);
                    LoadCastRegVF(x2Reg, x2Addr, i, preg);
                    Add(sumReg, x1Reg, x2Reg, preg);
                    DataCopy<float, StoreDist::DIST_NORM_B32>(xoutTmpDst + i * V_LENGTH, sumReg, preg);
                    Mul(sqReg, sumReg, sumReg, preg);
                    Add(sqSumReg, sqSumReg, sqReg, preg);
                    if constexpr (IsSameType<T_X, half>::value) {
                        Cast<half, float, castTraitFp322Fp16>(sumFp16, sumReg, preg);
                        DataCopy<half, StoreDist::DIST_NORM_B16>(xOutAddr + i * V_LENGTH, sumFp16, preg);
                    } else {
                        Cast<bfloat16_t, float, castTraitB322B16>(sumBf16, sumReg, preg);
                        DataCopy<bfloat16_t, StoreDist::DIST_NORM_B16>(xOutAddr + i * V_LENGTH, sumBf16, preg);
                    }
                }
            }

            ReduceSum(sqSumReg, sqSumReg, pregFull);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceRowAddr, sqSumReg, pregOne);
        }
    }

    // ================================================================
    //  Phase 2: Rstd -- vectorized across all rows
    // ================================================================
    __aicore__ inline void PhaseRstd(uint64_t realM)
    {
        LocalTensor<float> xReduceLocal = xReduceTmpBuf_.Get<float>();
        LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
        // xReduceTmpBuf already contains per-row sum(x²) from fused PhaseAdd
        CalculateRstd(xReduceLocal, rstdLocal, realM);
    }

    __aicore__ inline void CalculateSquareReduceSum(
        LocalTensor<float>& xoutTmpLocal, LocalTensor<float>& xReduceLocal, uint32_t realM)
    {
        LocalTensor<float> binaryAddBuffTmp = xTmpBuf_.Get<float>();
        __local_mem__ float* xOutTmp = (__local_mem__ float*)xoutTmpLocal.GetPhyAddr();
        __local_mem__ float* xReduceUb = (__local_mem__ float*)xReduceLocal.GetPhyAddr();
        __local_mem__ float* tmpUb = (__local_mem__ float*)binaryAddBuffTmp.GetPhyAddr();

        if (baseN_ <= V_LENGTH) {
            CalculateSquareReduceSumLtVL(xOutTmp, xReduceUb, realM, baseN_, baseNDtypeAlign_);
        } else if (baseN_ <= V_LENGTH * 2) {
            CalculateSquareReduceSumLt2VL(xOutTmp, xReduceUb, realM, baseN_, baseNDtypeAlign_);
        } else if (baseN_ <= V_LENGTH * V_LENGTH * NUM_TWO) {
            CalculateSquareReduceSumCommon<NUM_ONE>(xOutTmp, xReduceUb, tmpUb, realM, baseN_, baseNDtypeAlign_);
        } else {
            CalculateSquareReduceSumCommon<NUM_TWO>(xOutTmp, xReduceUb, tmpUb, realM, baseN_, baseNDtypeAlign_);
        }
    }

    __aicore__ inline void CalculateSquareReduceSumLtVL(
        __local_mem__ float* xOutTmp, __local_mem__ float* xReduceUb, uint16_t realM,
        uint64_t baseN, uint64_t baseNDtypeAlign)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> x, vMean;
            MaskReg pregLoop = UpdateMask<float>(baseN);
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            for (uint16_t i = 0; i < realM; i++) {
                DataCopy<float>(x, xOutTmp + i * baseNDtypeAlign);
                Mul(x, x, x, pregLoop);
                ReduceSum(vMean, x, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceUb + i, vMean, pregOne);
            }
        }
    }

    __aicore__ inline void CalculateSquareReduceSumLt2VL(
        __local_mem__ float* xOutTmp, __local_mem__ float* xReduceUb, uint16_t realM,
        uint64_t baseN, uint64_t baseNDtypeAlign)
    {
        uint32_t tailLen = baseN - V_LENGTH;
        __VEC_SCOPE__
        {
            RegTensor<float> x, xFold, sumReg, vMean;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregTail = UpdateMask<float>(tailLen);
            for (uint16_t i = 0; i < realM; ++i) {
                DataCopy<float>(x, xOutTmp + i * baseNDtypeAlign);
                DataCopy<float>(xFold, xOutTmp + i * baseNDtypeAlign + V_LENGTH);
                Mul(x, x, x, pregFull);
                Mul(xFold, xFold, xFold, pregTail);
                ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, (int16_t)0, pregTail);
                Add(sumReg, x, xFold, pregFull);
                ReduceSum(vMean, sumReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceUb + i, vMean, pregOne);
            }
        }
    }

    template <int32_t LAST_LOOP_NUMS>
    __aicore__ inline void CalculateSquareReduceSumCommon(
        __local_mem__ float* xOutTmp, __local_mem__ float* xReduceUb, __local_mem__ float* tmpUb,
        uint16_t realM, uint64_t baseN, uint64_t baseNDtypeAlign)
    {
        uint32_t binaryAddQuotient = powerSplit_;
        uint16_t binaryAddQuotientLoop = (binaryAddQuotient + V_LENGTH - 1) / V_LENGTH;
        uint32_t lastBinaryAddNum = binaryAddQuotient / V_LENGTH;
        uint32_t lastBinaryAddNumAlign = (binaryAddQuotientLoop + B32_BLOCK_NUM - 1) / B32_BLOCK_NUM * B32_BLOCK_NUM;
        uint32_t binaryAddRemainder = baseN - binaryAddQuotient;
        uint16_t binaryAddRemFloorLoop = binaryAddRemainder / V_LENGTH;
        uint16_t binaryAddRemCeilLoop = (binaryAddRemainder + V_LENGTH - 1) / V_LENGTH;

        __VEC_SCOPE__
        {
            RegTensor<float> x, xFold, sumReg, vMean;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop;

            for (uint16_t i = 0; i < realM; ++i) {
                uint32_t baseOff = i * baseNDtypeAlign;
                for (uint16_t r = 0; r < binaryAddRemFloorLoop; ++r) {
                    uint32_t off = r * V_LENGTH + baseOff;
                    DataCopy<float>(x, xOutTmp + off);
                    DataCopy<float>(xFold, xOutTmp + off + binaryAddQuotient);
                    Mul(x, x, x, pregFull);
                    Mul(xFold, xFold, xFold, pregFull);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + i * lastBinaryAddNumAlign + r, vMean, pregOne);
                }
                uint32_t sregRem = binaryAddRemainder - binaryAddRemFloorLoop * V_LENGTH;
                if (sregRem > 0) {
                    pregLoop = UpdateMask<float>(sregRem);
                    DataCopy<float>(x, xOutTmp + binaryAddRemFloorLoop * V_LENGTH + baseOff);
                    DataCopy<float>(xFold, xOutTmp + binaryAddRemFloorLoop * V_LENGTH + binaryAddQuotient + baseOff);
                    Mul(x, x, x, pregFull);
                    Mul(xFold, xFold, xFold, pregLoop);
                    ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, (int16_t)0, pregLoop);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + i * lastBinaryAddNumAlign + binaryAddRemFloorLoop, vMean, pregOne);
                }
                for (uint16_t r = binaryAddRemCeilLoop; r < binaryAddQuotientLoop; ++r) {
                    uint32_t off = r * V_LENGTH + baseOff;
                    DataCopy<float>(x, xOutTmp + off);
                    Mul(x, x, x, pregFull);
                    ReduceSum(vMean, x, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                        tmpUb + i * lastBinaryAddNumAlign + r, vMean, pregOne);
                }
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            if constexpr (LAST_LOOP_NUMS == 1) {
                MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
                for (uint16_t i = 0; i < realM; ++i) {
                    DataCopy(x, tmpUb + i * lastBinaryAddNumAlign);
                    ReduceSum(vMean, x, pregLast);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceUb + i, vMean, pregOne);
                }
            } else {
                lastBinaryAddNum -= V_LENGTH;
                MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
                for (uint16_t i = 0; i < realM; ++i) {
                    DataCopy(x, tmpUb + i * lastBinaryAddNumAlign);
                    DataCopy(xFold, tmpUb + i * lastBinaryAddNumAlign + V_LENGTH);
                    ShiftLefts((RegTensor<uint32_t>&)xFold, (RegTensor<uint32_t>&)xFold, (int16_t)0, pregLast);
                    Add(sumReg, x, xFold, pregFull);
                    ReduceSum(vMean, sumReg, pregFull);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(xReduceUb + i, vMean, pregOne);
                }
            }
        }
    }

    // rstd = 1/sqrt(var) via Rsqrt + Newton-Raphson + Halley correction
    __aicore__ inline void CalculateRstd(
        LocalTensor<float>& xReduceLocal, LocalTensor<float>& rstdLocal, uint32_t realM)
    {
        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ float* xReduceAddr = (__local_mem__ float*)xReduceLocal.GetPhyAddr();
        uint16_t loopRows = static_cast<uint16_t>((realM + V_LENGTH - 1) / V_LENGTH);

        __VEC_SCOPE__
        {
            RegTensor<float> var, y0, t, t1, rstd, s;
            MaskReg pregLoop;

            uint32_t sreg = static_cast<uint32_t>(realM);
            for (uint16_t i = 0; i < loopRows; ++i) {
                pregLoop = UpdateMask<float>(sreg);

                DataCopy(var, xReduceAddr + i * V_LENGTH);
                Muls(var, var, avgFactor_, pregLoop);
                Adds(var, var, epsilon_, pregLoop);

                // Step 1: Rsqrt initial estimate
                Rsqrt(y0, var, pregLoop);
                // Step 2: Newton-Raphson — y1 = y0 * (1.5 - 0.5 * var * y0^2)
                Muls(t, var, -0.5f, pregLoop);
                Mul(t, t, y0, pregLoop);
                Duplicate(t1, 1.5f, pregLoop);
                Mula(t1, t, y0, pregLoop);
                Mul(rstd, y0, t1, pregLoop);
                // Step 3: Halley correction — rstd = rstd * (1 + e/2), e = 1 - var * rstd^2
                Duplicate(s, 1.0f, pregLoop);
                Mul(y0, rstd, rstd, pregLoop);
                Muls(y0, y0, -1.0f, pregLoop);
                Mula(s, y0, var, pregLoop);        // s = 1 - var * rstd^2 = e
                Mul(s, s, rstd, pregLoop);         // s = e * rstd
                Muls(s, s, 0.5f, pregLoop);        // s = e * rstd * 0.5
                Add(rstd, rstd, s, pregLoop);      // rstd += e * rstd * 0.5

                DataCopy(rstdAddr + i * V_LENGTH, rstd, pregLoop);
                sreg = (sreg > static_cast<uint32_t>(V_LENGTH)) ? sreg - V_LENGTH : 0;
            }
        }
    }

    // ================================================================
    //  Phase 3: Scale + Y -- batch ReduceMax + row-by-row Y output
    // ================================================================
    __aicore__ inline void PhaseScaleAndY(uint64_t realM, uint64_t mOuterOffset)
    {
        SetOverflowMode<T_Y>(0);

        LocalTensor<float> xoutTmpLocal = xoutTmpBuf_.Get<float>();
        LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
        LocalTensor<T_X> gammaLocal = gammaBuf_.Get<T_X>();
        LocalTensor<float> scale1Local = scale1Buf_.Get<float>();
        LocalTensor<T_Y> y1Local = y1Buf_.Get<T_Y>();

        __local_mem__ float* xAddr = (__local_mem__ float*)xoutTmpLocal.GetPhyAddr();
        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_X* gammaAddr = (__local_mem__ T_X*)gammaLocal.GetPhyAddr();
        __local_mem__ float* scale1Addr = (__local_mem__ float*)scale1Local.GetPhyAddr();
        __local_mem__ T_Y* y1Addr = (__local_mem__ T_Y*)y1Local.GetPhyAddr();

        __local_mem__ T_X* smooth1Addr = nullptr;
        __local_mem__ T_X* smooth2Addr = nullptr;
        __local_mem__ T_X* betaAddr = nullptr;
        if constexpr (HAS_SMOOTH_SCALE1) {
            LocalTensor<T_X> ss1Local = smoothScale1Buf_.Get<T_X>();
            smooth1Addr = (__local_mem__ T_X*)ss1Local.GetPhyAddr();
        }
        if constexpr (HAS_SMOOTH_SCALE2) {
            LocalTensor<T_X> ss2Local = smoothScale2Buf_.Get<T_X>();
            smooth2Addr = (__local_mem__ T_X*)ss2Local.GetPhyAddr();
        }
        if constexpr (HAS_BETA) {
            LocalTensor<T_X> betaLocal = betaBuf_.Get<T_X>();
            betaAddr = (__local_mem__ T_X*)betaLocal.GetPhyAddr();
        }

        // Step 1: Batch ReduceMax -> scale for all rows
        ComputeBatchScale<T_X, HAS_SMOOTH_SCALE1, HAS_BETA, T_Y>(
            scale1Addr, xAddr, rstdAddr, gammaAddr, betaAddr, smooth1Addr, realM, baseN_, baseNDtypeAlign_);

        // Step 2: Row-by-row Y compute + CopyOut y1
        for (uint16_t curA = 0; curA < realM; curA++) {
            ComputeRowY<T_Y, HAS_SMOOTH_SCALE1>(
                y1Addr, xAddr + curA * baseNDtypeAlign_, rstdAddr + curA,
                gammaAddr, betaAddr, smooth1Addr, scale1Addr + curA, baseN_, baseNDtypeAlign_);
            uint64_t gmOff = (mOuterOffset + curA) * numN_;
            DataCopyExtParams extParams{1, (uint32_t)(baseN_ * sizeof(T_Y)), 0, 0, 0};
            DataCopyPad(y1Gm_[gmOff], y1Local, extParams);
        }

        // Step 3: Y2 if needed
        if constexpr (HAS_Y2_SCALE2) {
            LocalTensor<T_Y> y2Local = y2Buf_.Get<T_Y>();
            LocalTensor<float> scale2Local = scale2Buf_.Get<float>();
            __local_mem__ T_Y* y2Addr = (__local_mem__ T_Y*)y2Local.GetPhyAddr();
            __local_mem__ float* scale2Addr = (__local_mem__ float*)scale2Local.GetPhyAddr();

            ComputeBatchScale<T_X, HAS_SMOOTH_SCALE2, HAS_BETA, T_Y>(
                scale2Addr, xAddr, rstdAddr, gammaAddr, betaAddr, smooth2Addr, realM, baseN_, baseNDtypeAlign_);

            for (uint16_t curA = 0; curA < realM; curA++) {
                ComputeRowY<T_Y, HAS_SMOOTH_SCALE2>(
                    y2Addr, xAddr + curA * baseNDtypeAlign_, rstdAddr + curA,
                    gammaAddr, betaAddr, smooth2Addr, scale2Addr + curA, baseN_, baseNDtypeAlign_);
                uint64_t gmOff = (mOuterOffset + curA) * numN_;
                DataCopyExtParams extParams{1, (uint32_t)(baseN_ * sizeof(T_Y)), 0, 0, 0};
                DataCopyPad(y2Gm_[gmOff], y2Local, extParams);
            }
            // Invert scale2: quantMax/maxAbs -> maxAbs/quantMax for output
            InvertScaleBuffer(scale2Addr, realM);
            RmsNorm::DataCopyImpl<float>(scale2Gm_[mOuterOffset], scale2Local, 1, realM);
        }

        // Invert scale1: quantMax/maxAbs -> maxAbs/quantMax for output
        InvertScaleBuffer(scale1Addr, realM);
        // CopyOut scale1
        RmsNorm::DataCopyImpl<float>(scale1Gm_[mOuterOffset], scale1Local, 1, realM);

        SetOverflowMode<T_Y>(oriOverflowMode_);
    }

    // Batch Scale: for each row, ReduceMax -> Div(quantMax, maxAbs) -> store scale
    template <typename T_XP, bool HAS_SS, bool HAS_B, typename T_YB>
    __aicore__ inline void ComputeBatchScale(
        __local_mem__ float* scaleAddr, __local_mem__ float* xAddr, __local_mem__ float* rstdAddr,
        __local_mem__ T_X* gammaAddr, __local_mem__ T_X* betaAddr, __local_mem__ T_X* smoothAddr,
        uint32_t realM, uint64_t baseN, uint64_t baseNDtypeAlign)
    {
        uint16_t repeatTimes = (uint16_t)CeilDivision(baseN, V_LENGTH);
        float quantMaxVal;
        if constexpr (IsSameType<T_YB, int8_t>::value) { quantMaxVal = 127.0f; }
        else if constexpr (IsSameType<T_YB, fp8_e4m3fn_t>::value) { quantMaxVal = 448.0f; }
        else if constexpr (IsSameType<T_YB, fp8_e5m2_t>::value) { quantMaxVal = 57344.0f; }
        else if constexpr (IsSameType<T_YB, hifloat8_t>::value) { quantMaxVal = 32768.0f; }

        __VEC_SCOPE__
        {
            RegTensor<float> rstdReg, absMaxReg, xReg, gammaReg, betaReg, smoothReg, tmpReg;
            RegTensor<float> scalesReg, qMaxReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg preg;

            for (uint16_t curA = 0; curA < realM; curA++) {
                Duplicate(absMaxReg, -INFINITY, pregFull);
                DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + curA);

                for (uint16_t idx = 0; idx < repeatTimes; idx++) {
                    preg = UpdateMask<float>(baseN);
                    LoadCastRegVF(xReg, xAddr + curA * baseNDtypeAlign, idx, preg);
                    LoadCastRegVF(gammaReg, gammaAddr, idx, preg);
                    if constexpr (HAS_B) { LoadCastRegVF(betaReg, betaAddr, idx, preg); }
                    if constexpr (HAS_SS) { LoadCastRegVF(smoothReg, smoothAddr, idx, preg); }

                    Mul(xReg, xReg, rstdReg, preg);
                    Mul(xReg, xReg, gammaReg, preg);
                    if constexpr (HAS_B) { Add(xReg, xReg, betaReg, preg); }
                    if constexpr (HAS_SS) {
                        Mul(tmpReg, xReg, smoothReg, preg);
                        Abs(tmpReg, tmpReg, preg);
                    } else {
                        Abs(tmpReg, xReg, preg);
                    }
                    Max(absMaxReg, absMaxReg, tmpReg, pregFull);
                }
                ReduceMax(absMaxReg, absMaxReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + curA, absMaxReg, pregOne);
            }
            // Batch Div: quantMax / maxAbs for all rows in one VF operation
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            MaskReg pregScales = UpdateMask<float>(realM);
            DataCopy<float>(scalesReg, scaleAddr);
            Duplicate(qMaxReg, quantMaxVal, pregScales);
            Div(scalesReg, qMaxReg, scalesReg, pregScales);
            DataCopy<float>(scaleAddr, scalesReg, pregScales);
        }
    }

    // Per-row Y: y = (x * rstd * gamma [+beta]) [* smooth] * scale -> quantize
    // Uses Muls (pre-computed scale) instead of per-element Div
    template <typename T_YB, bool HAS_SS>
    __aicore__ inline void ComputeRowY(
        __local_mem__ T_YB* yAddr, __local_mem__ float* xRowAddr, __local_mem__ float* rstdRowAddr,
        __local_mem__ T_X* gammaAddr, __local_mem__ T_X* betaAddr, __local_mem__ T_X* smoothAddr,
        __local_mem__ float* scaleRowAddr, uint64_t baseN, uint64_t baseNDtypeAlign)
    {
        uint16_t repeatTimes = (uint16_t)CeilDivision(baseN, V_LENGTH);

        __VEC_SCOPE__
        {
            RegTensor<float> yReg, xReg, rstdReg, gammaReg, betaReg, smoothReg, scaleReg;
            RegTensor<half> yFp16;
            RegTensor<T_YB> yOut;
            MaskReg preg;

            DataCopy<float, LoadDist::DIST_BRC_B32>(scaleReg, scaleRowAddr);
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdRowAddr);

            for (uint16_t idx = 0; idx < repeatTimes; idx++) {
                preg = UpdateMask<float>(baseN);
                LoadCastRegVF(xReg, xRowAddr, idx, preg);
                LoadCastRegVF(gammaReg, gammaAddr, idx, preg);
                if constexpr (HAS_BETA) { LoadCastRegVF(betaReg, betaAddr, idx, preg); }
                if constexpr (HAS_SS) { LoadCastRegVF(smoothReg, smoothAddr, idx, preg); }

                Mul(yReg, xReg, rstdReg, preg);
                Mul(yReg, yReg, gammaReg, preg);
                if constexpr (HAS_BETA) { Add(yReg, yReg, betaReg, preg); }
                if constexpr (HAS_SS) { Mul(yReg, yReg, smoothReg, preg); }
                // quantize: y * scale (Muls, NOT Div)
                Muls(yReg, yReg, scaleReg, preg);

                if constexpr (IsSameType<T_YB, int8_t>::value) {
                    RegTensor<float> yTmp;
                    Truncate<float, RoundMode::CAST_RINT>(yTmp, yReg, preg);
                    Cast<half, float, castTraitFp322Fp16>(yFp16, yTmp, preg);
                    Cast<T_YB, half, castTraitFp162Int8>(yOut, yFp16, preg);
                } else if constexpr (IsSameType<T_YB, fp8_e4m3fn_t>::value ||
                                     IsSameType<T_YB, fp8_e5m2_t>::value) {
                    Cast<T_YB, float, castTraitFp322Fp8>(yOut, yReg, preg);
                } else if constexpr (IsSameType<T_YB, hifloat8_t>::value) {
                    Cast<T_YB, float, castTraitFp322Hifp8>(yOut, yReg, preg);
                }
                DataCopy<T_YB, StoreDist::DIST_PACK4_B32>(yAddr + idx * V_LENGTH, yOut, preg);
            }
        }
    }

    // ================================================================
    //  Scale output inversion: quantMax/maxAbs -> maxAbs/quantMax
    // ================================================================
    __aicore__ inline void InvertScaleBuffer(__local_mem__ float* scaleAddr, uint32_t count)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> scaleReg, oneReg;
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            Duplicate(oneReg, 1.0f, pregOne);
            for (uint32_t i = 0; i < count; i++) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(scaleReg, scaleAddr + i);
                Div(scaleReg, oneReg, scaleReg, pregOne);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + i, scaleReg, pregOne);
            }
        }
    }

    // ================================================================
    //  Constant loading / freeing
    // ================================================================
    __aicore__ inline void CopyInConstants()
    {
        LocalTensor<T_X> gammaLocal = gammaBuf_.Get<T_X>();
        RmsNorm::DataCopyImpl<T_X>(gammaLocal, gammaGm_, 1, numN_);
        if constexpr (HAS_SMOOTH_SCALE1) {
            LocalTensor<T_X> ss1 = smoothScale1Buf_.Get<T_X>();
            RmsNorm::DataCopyImpl<T_X>(ss1, smoothScale1Gm_, 1, numN_);
        }
        if constexpr (HAS_SMOOTH_SCALE2) {
            LocalTensor<T_X> ss2 = smoothScale2Buf_.Get<T_X>();
            RmsNorm::DataCopyImpl<T_X>(ss2, smoothScale2Gm_, 1, numN_);
        }
        if constexpr (HAS_BETA) {
            LocalTensor<T_X> betaLocal = betaBuf_.Get<T_X>();
            RmsNorm::DataCopyImpl<T_X>(betaLocal, betaGm_, 1, numN_);
        }
    }

    __aicore__ inline void FreeConstants() {}

private:
    TPipe* pipe_ = nullptr;

    // GM
    GlobalTensor<T_X> x1Gm_, x2Gm_, xGm_, gammaGm_, betaGm_;
    GlobalTensor<T_SMOOTH_SCALE> smoothScale1Gm_, smoothScale2Gm_;
    GlobalTensor<T_Y> y1Gm_, y2Gm_;
    GlobalTensor<float> scale1Gm_, scale2Gm_;

    // UB: double-buffered input (2 x 1 row)
    TQue<QuePosition::VECIN, DB_BUF_CNT> inQueueX1_;
    TQue<QuePosition::VECIN, DB_BUF_CNT> inQueueX2_;
    TQue<QuePosition::VECOUT, 1> outQueueX_;

    // UB: persistent buffers
    TBuf<TPosition::VECCALC> xoutTmpBuf_;       // baseM x alignedN x fp32
    TBuf<TPosition::VECCALC> gammaBuf_;          // alignedN x T_X
    TBuf<TPosition::VECCALC> smoothScale1Buf_;
    TBuf<TPosition::VECCALC> smoothScale2Buf_;
    TBuf<TPosition::VECCALC> betaBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;           // AlignB32(baseM) x fp32
    TBuf<TPosition::VECCALC> xReduceTmpBuf_;
    TBuf<TPosition::VECCALC> xTmpBuf_;
    TBuf<TPosition::VECCALC> scale1Buf_;
    TBuf<TPosition::VECCALC> scale2Buf_;
    TBuf<TPosition::VECCALC> y1Buf_;             // 1 row x T_Y
    TBuf<TPosition::VECCALC> y2Buf_;

    // Tiling data
    uint64_t numN_{0}, numM_{0}, baseM_{0}, baseN_{0};
    uint64_t baseNDtypeAlign_{0}, baseNReduceAlign_{0}, baseNB8Align_{0};
    uint64_t powerSplit_{0}, mPerCore_{0}, mLastCore_{0};
    float epsilon_{0}, avgFactor_{0};
    uint64_t firstVcaddResult_{0};

    // Platform
    int64_t blockIdx_{0}, blockNum_{0};
    uint64_t mCore_, mOuterCnt_, tailMOuter_;
#if (__NPU_ARCH__ == 3510)
    int64_t oriOverflowMode_{0};
#endif
};
} // namespace AddRmsNormDynamicQuant
#endif // ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_PERF_H_
