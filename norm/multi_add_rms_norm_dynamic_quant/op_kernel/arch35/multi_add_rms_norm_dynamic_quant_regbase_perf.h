/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file multi_add_rms_norm_dynamic_quant_regbase_perf.h
 * \brief
 */
#ifndef MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_PERF_H_
#define MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_PERF_H_

#include "multi_add_rms_norm_dynamic_quant_regbase_common.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace MultiAddRmsNormDynamicQuant {
using NormCommon::NormCommonRegbase::LoadRegForDtype;
using NormCommon::NormCommonRegbase::StoreRegForDtype;

template <typename T_X, typename T_Y>
class KernelMultiAddRmsNormDynamicQuantRegbasePerf {
    using T_SMOOTH_SCALE = T_X;

public:
    __aicore__ inline KernelMultiAddRmsNormDynamicQuantRegbasePerf(TPipe* pipe) { pipe_ = pipe; }

    // 相对参照:去 beta 输入(multi_add 无 beta,hasBeta_ 恒 false);增 y 输出(RmsNorm 结果);x1 为 TensorList。
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR smooathScale1, GM_ADDR smooathScale2,
                                GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y, GM_ADDR scale1, GM_ADDR scale2,
                                const MultiAddRmsNormDynamicQuantRegbaseTilingData* tilingData)
    {
        InitTiling(numM_, numN_, baseM_, baseN_, baseNDtypeAlign_, baseNReduceAlign_, powerSplit_, mPerCore_,
                   mLastCore_, epsilon_, avgFactor_, tilingData);
        hasSmoothScale1_ = tilingData->hasSmoothScale1;
        hasSmoothScale2_ = tilingData->hasSmoothScale2;
        hasBeta_ = false; // multi_add 无 beta
        hasY2Scale2_ = hasSmoothScale2_;
        x1Num_ = tilingData->x1Num; // multi-add TensorList 长度(1~5)

        oriOverflowMode_ = GetOverflowMode<T_Y>();
        blockNum_ = GetBlockNum();
        blockIdx_ = GetBlockIdx();

        CalBlockTail();
        InitBuffer(x1, x2, gamma, smooathScale1, smooathScale2, y1, y2, x, y, scale1, scale2);
    }

    __aicore__ inline void CalBlockTail()
    {
        mCore_ = blockIdx_ == (blockNum_ - 1) ? mLastCore_ : mPerCore_;
        mOuterCnt_ = CeilDiv(mCore_, baseM_);
        tailMOuter_ = mCore_ - (mOuterCnt_ - 1) * baseM_;
        baseNB8Align_ = CeilAlign(baseN_, B8_BLOCK_NUM);
        baseNB32Align_ = CeilAlign(baseN_, B32_BLOCK_NUM);
    }

    __aicore__ inline void InitBuffer(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR smooathScale1,
                                      GM_ADDR smooathScale2, GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR y,
                                      GM_ADDR scale1, GM_ADDR scale2)
    {
        uint64_t gmOffset = blockIdx_ * mPerCore_ * numN_;
        uint64_t gmLen = mCore_ * numN_;
        uint64_t scalesGmOffset = blockIdx_ * mPerCore_;
        // x1 为 TensorList:逐个 tensor 取地址(参照 ascend910b kernel GetTensorAddr<T>(i, x1))
        for (uint32_t i = 0; i < x1Num_; ++i) {
            x1GmList_[i].SetGlobalBuffer(GetTensorAddr<T_X>(i, x1) + gmOffset, gmLen);
        }
        x2Gm_.SetGlobalBuffer((__gm__ T_X*)x2 + gmOffset, gmLen);
        gammaGm_.SetGlobalBuffer((__gm__ T_X*)gamma, numN_);
        y1Gm_.SetGlobalBuffer((__gm__ T_Y*)y1 + gmOffset, gmLen);
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + gmOffset, gmLen);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y + gmOffset, gmLen); // 增:y 输出(RmsNorm 结果)
        scale1Gm_.SetGlobalBuffer((__gm__ float*)scale1 + scalesGmOffset, mCore_);
        InitOptionalGmBuffers<T_X, T_Y, T_SMOOTH_SCALE>(smoothScale1Gm_, smoothScale2Gm_, y2Gm_, scale2Gm_, betaGm_,
                                                        smooathScale1, smooathScale2, y2, scale2, nullptr, gmOffset,
                                                        gmLen, scalesGmOffset, mCore_, numN_, hasSmoothScale1_,
                                                        hasSmoothScale2_, hasY2Scale2_, hasBeta_);

        InitUBBuffer();
    }

    __aicore__ inline void InitUBBuffer()
    {
        uint64_t ubFactorQuant = CeilAlign(numN_, BLOCK_SIZE / sizeof(T_SMOOTH_SCALE));
        uint64_t ubFactorRstd = CeilAlign(baseM_, B32_BLOCK_NUM);
        uint64_t firstVcaddResult = baseM_ * (((powerSplit_ + V_LENGTH - 1) / V_LENGTH + B32_BLOCK_NUM - 1) /
                                              B32_BLOCK_NUM * B32_BLOCK_NUM);
        pipe_->InitBuffer(inQueueX1_, 1, baseM_ * baseNDtypeAlign_ * sizeof(T_X));
        pipe_->InitBuffer(inQueueX2_, 1, baseM_ * baseNDtypeAlign_ * sizeof(T_X));
        pipe_->InitBuffer(outQueueX_, 1, baseM_ * baseNDtypeAlign_ * sizeof(T_X));
        pipe_->InitBuffer(outQueueY_, DOUBLE_BUFFER, baseM_ * baseNDtypeAlign_ * sizeof(T_X)); // 增:y(RmsNorm 结果)输出
        pipe_->InitBuffer(x1AccBuf_,
                          baseM_ * baseNDtypeAlign_ * sizeof(float)); // 增:multi-add Σx1 累加缓冲(fp32,对齐A2)
        pipe_->InitBuffer(inQueueGamma_, 1, baseNDtypeAlign_ * sizeof(T_X));
        pipe_->InitBuffer(outQueueY1_, DOUBLE_BUFFER, baseM_ * baseNB8Align_ * sizeof(T_Y));
        pipe_->InitBuffer(outQueueScale1_, DOUBLE_BUFFER, ubFactorRstd * sizeof(float));

        pipe_->InitBuffer(xOutTmpBuf_, baseM_ * baseNDtypeAlign_ * sizeof(float));
        // 微 N 平面路径的 inp 暂存按 dtype 对齐步长(N≤8 且 fp16/bf16 时 B32 对齐(8) < dtype 对齐(16))
        pipe_->InitBuffer(y1TmpBuf_, baseM_ * (baseNB32Align_ > baseNDtypeAlign_ ? baseNB32Align_
                                                                                 : baseNDtypeAlign_) *
                                             sizeof(float));
        // γ/ss 平铺暂存: 恒定一个向量寄存器宽的独立缓冲, 与行平面区无重叠、与行数无关
        // (尾批 realM 再小也始终存在), 读写恰为一个寄存器界内, 无越界无残留
        pipe_->InitBuffer(tileScratchBuf_, static_cast<uint64_t>(V_LENGTH) * sizeof(float));
        pipe_->InitBuffer(denBrcBuf_, ubFactorRstd * sizeof(float));
        pipe_->InitBuffer(preBrcBuf_, ubFactorRstd * sizeof(float));

        pipe_->InitBuffer(rstdBuf_, ubFactorRstd * sizeof(float));
        pipe_->InitBuffer(xReduceTmpBuf_, ubFactorRstd * sizeof(float));
        pipe_->InitBuffer(xTmpBuf_, firstVcaddResult * sizeof(float));
        if (hasSmoothScale1_) {
            pipe_->InitBuffer(inQueueSmoothScale1_, 1, ubFactorQuant * sizeof(T_SMOOTH_SCALE));
        }
        if (hasSmoothScale2_) {
            pipe_->InitBuffer(inQueueSmoothScale2_, 1, ubFactorQuant * sizeof(T_SMOOTH_SCALE));
        }
        if (hasY2Scale2_) {
            pipe_->InitBuffer(outQueueY2_, DOUBLE_BUFFER, baseM_ * baseNB8Align_ * sizeof(T_Y));
            pipe_->InitBuffer(outQueueScale2_, DOUBLE_BUFFER, ubFactorRstd * sizeof(float));
        }
        if (hasBeta_) {
            pipe_->InitBuffer(inQueueBeta_, 1, baseNDtypeAlign_ * sizeof(T_X));
        }
    }
    __aicore__ inline void Process()
    {
        if (!hasY2Scale2_) {
            // ss2 缺省: y2/s2 占位输出写 0 定值(修复 deterministic FAIL), 详见 common.h
            WritePlaceholderY2Scale2(y2Gm_, scale2Gm_);
        }
        // 微 N=2 平面化(4 行/寄存器, _026 家族): 精度+det 已验证全过, 但实测 469us 慢于
        // legacy 的 444us(逐组广播重建与逐行量化挤压是主要开销), 暂关闭保留代码备后续优化。
        if (false && numN_ == 2 && !hasY2Scale2_) {
            ProcessFlatN2();
            return;
        }
        // 微 N 平面化路径: 再次停用(2026-11-17 正式清理)。该分支自 v23 起从未通过任何
        // 精度验证(_015/_010 dump: y 全零, 已排除规约实现×3 与 NaN 归一化极性; 标记实验
        // 证实分支确实在执行), 坑在更深处未定位。主路径为 v22.6 6/6 + v25 57/57 双验证
        // 唯一真值基准。平面化重启需先在 sim/单测环境证明与主路径逐位一致再上设备。
        if (false && numN_ <= static_cast<uint64_t>(V_LENGTH) &&
            static_cast<uint64_t>(V_LENGTH) % static_cast<uint64_t>(baseNDtypeAlign_) == 0) {
            ProcessFlatRows();
            return;
        }
        CopyInParamToQueue(inQueueGamma_, gammaGm_, numN_);
        CopyInDynamicQuantCommon(inQueueSmoothScale1_, inQueueSmoothScale2_, smoothScale1Gm_, smoothScale2Gm_, numN_,
                                 hasSmoothScale1_, hasSmoothScale2_);
        LocalTensor<T_X> gammaLocal = inQueueGamma_.DeQue<T_X>();
        LocalTensor<T_SMOOTH_SCALE> smoothScale1Local;
        LocalTensor<T_SMOOTH_SCALE> smoothScale2Local;
        LocalTensor<T_X> betaLocal;
        PrepareOptionalParamLocals(inQueueSmoothScale1_, inQueueSmoothScale2_, inQueueBeta_, betaGm_, smoothScale1Local,
                                   smoothScale2Local, betaLocal, numN_, hasSmoothScale1_, hasSmoothScale2_, hasBeta_);

        // 微 N(一行装进一个向量寄存器, repeatTimes==1): 走行标量批量化分支, 省掉逐行冗余发射。
        const bool microN = (baseN_ <= static_cast<uint64_t>(V_LENGTH));

        for (uint64_t mOuterIdx = 0; mOuterIdx < mOuterCnt_; mOuterIdx++) {
            uint64_t realM = mOuterIdx == (mOuterCnt_ - 1) ? tailMOuter_ : baseM_;
            uint64_t mOuterOffset = mOuterIdx * baseM_;
            uint64_t gmOffset = mOuterOffset * baseN_;
            LocalTensor<float> scale1Local = outQueueScale1_.AllocTensor<float>();
            LocalTensor<float> scale2Local;
            if (hasY2Scale2_) {
                scale2Local = outQueueScale2_.AllocTensor<float>();
            }
            // 1.multi-add:CopyInXMutiMoveAlign 已按 A2 顺序累加出 x=(x1[0]+x2)+x1[1..](fp32)
            CopyInXMutiMoveAlign(gmOffset, realM);
            LocalTensor<float> xLocal1 = x1AccBuf_.Get<float>(); // x(fp32)
            LocalTensor<T_X> xOutLocal = outQueueX_.AllocTensor<T_X>();
            LocalTensor<float> xOutTmpLocal = xOutTmpBuf_.Get<float>();
            CalculateXAdd(xLocal1, xOutLocal, xOutTmpLocal, realM);
            outQueueX_.EnQue<T_X>(xOutLocal);
            CopyOutX(gmOffset, realM);

            // 2.二分累加计算SquareReduceSum、Rstd
            LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
            LocalTensor<float> xReduceLocal = xReduceTmpBuf_.Get<float>();
            NormCommon::NormCommonRegbase::CalculateSquareReduceSum<float>(
                xOutTmpLocal, xReduceLocal, xReduceTmpBuf_, static_cast<uint16_t>(realM),
                static_cast<uint32_t>(baseNDtypeAlign_), static_cast<uint32_t>(baseN_),
                static_cast<uint32_t>(powerSplit_), static_cast<uint32_t>(B32_BLOCK_NUM));
            ComputeRstdPerf(xReduceLocal, rstdLocal, static_cast<uint32_t>(realM));

            // y(RmsNorm 结果,量化前)= xOut * rstd * gamma,逐行(batch realM)计算并写回
            LocalTensor<T_X> yLocal = outQueueY_.AllocTensor<T_X>();
            if (!microN) {
                ComputeYOutBatch(yLocal, xOutTmpLocal, rstdLocal, gammaLocal, realM);
                outQueueY_.EnQue<T_X>(yLocal);
                CopyOutYRms(gmOffset, realM);
            } // microN: y 由下面 scale 第一轮顺手写出(共用 x*rstd*gamma)

            LocalTensor<T_Y> y1Local = outQueueY1_.AllocTensor<T_Y>();
            LocalTensor<float> y1TmpLocal = y1TmpBuf_.Get<float>();
            LocalTensor<T_Y> y2Local;
            if (hasY2Scale2_) {
                y2Local = outQueueY2_.AllocTensor<T_Y>();
            }
            SetOverflowMode<T_Y>(0);
            if (microN) {
                // 微 N: 行标量链批量化 + 行间恒定参数提升(与逐行版逐位等价)
                LocalTensor<float> preLocal = preBrcBuf_.Get<float>();
                LocalTensor<float> denLocal = denBrcBuf_.Get<float>();
                DispatchMutlScaleMicroN<true, T_X, T_SMOOTH_SCALE, T_Y>(
                    scale1Local, xOutTmpLocal, rstdLocal, gammaLocal, betaLocal, smoothScale1Local, y1TmpLocal, baseN_,
                    realM, baseN_, baseNDtypeAlign_, hasSmoothScale1_, hasBeta_, yLocal);
                outQueueY_.EnQue<T_X>(yLocal);
                CopyOutYRms(gmOffset, realM);
                PipeBarrier<PIPE_V>();
                PrepQuantRowScalarMicroN<T_Y>(scale1Local, preLocal, denLocal, realM);
                PipeBarrier<PIPE_V>();
                ComputeMutlYMicroN<T_Y>(y1Local, preLocal, denLocal, y1TmpLocal, baseN_, realM);
                if (hasSmoothScale2_) {
                    PipeBarrier<PIPE_V>();
                    DispatchMutlScaleMicroN<false, T_X, T_SMOOTH_SCALE, T_Y>(
                        scale2Local, xOutTmpLocal, rstdLocal, gammaLocal, betaLocal, smoothScale2Local, y1TmpLocal,
                        baseN_, realM, baseN_, baseNDtypeAlign_, hasSmoothScale2_, hasBeta_, yLocal);
                    PipeBarrier<PIPE_V>();
                    PrepQuantRowScalarMicroN<T_Y>(scale2Local, preLocal, denLocal, realM);
                    PipeBarrier<PIPE_V>();
                    ComputeMutlYMicroN<T_Y>(y2Local, preLocal, denLocal, y1TmpLocal, baseN_, realM);
                }
            } else {
                DispatchMutlScale<T_X, T_SMOOTH_SCALE, T_Y>(scale1Local, xOutTmpLocal, rstdLocal, gammaLocal, betaLocal,
                                                            smoothScale1Local, y1TmpLocal, baseN_, realM, baseN_,
                                                            baseNDtypeAlign_, hasSmoothScale1_, hasBeta_);
                PipeBarrier<PIPE_V>();
                ComputeMutlY<T_Y>(y1Local, scale1Local, y1TmpLocal, baseN_, realM);
                if (hasSmoothScale2_) {
                    DispatchMutlScale<T_X, T_SMOOTH_SCALE, T_Y>(scale2Local, xOutTmpLocal, rstdLocal, gammaLocal,
                                                                betaLocal, smoothScale2Local, y1TmpLocal, baseN_,
                                                                realM, baseN_, baseNDtypeAlign_, hasSmoothScale2_,
                                                                hasBeta_);
                    PipeBarrier<PIPE_V>();
                    ComputeMutlY<T_Y>(y2Local, scale2Local, y1TmpLocal, baseN_, realM);
                }
            }
            SetOverflowMode<T_Y>(oriOverflowMode_);

            outQueueY1_.EnQue<T_Y>(y1Local);
            if (hasY2Scale2_) {
                outQueueY2_.EnQue<T_Y>(y2Local);
            }
            CopyOutY(gmOffset, realM);

            outQueueScale1_.EnQue<float>(scale1Local);
            if (hasY2Scale2_) {
                outQueueScale2_.EnQue<float>(scale2Local);
            }
            CopyOutScale(scale1Gm_, outQueueScale1_, mOuterOffset, realM);
            if (hasY2Scale2_) {
                CopyOutScale(scale2Gm_, outQueueScale2_, mOuterOffset, realM);
            }
        }
        inQueueGamma_.FreeTensor(gammaLocal);
        if (hasSmoothScale1_) {
            inQueueSmoothScale1_.FreeTensor(smoothScale1Local);
        }
        if (hasSmoothScale2_) {
            inQueueSmoothScale2_.FreeTensor(smoothScale2Local);
        }
        if (hasBeta_) {
            inQueueBeta_.FreeTensor(betaLocal);
        }
    }

private:
    // multi-add:批 realM 行,逐个 CopyIn x1[i](经 inQueueX1_ 完成 MTE2→V 同步)并累加到 x1AccBuf_,得 Σx1;x2 单独 CopyIn。
    __aicore__ inline void CopyInXMutiMoveAlign(uint64_t gmOffset, uint32_t realM)
    {
        DataCopyExtParams extParams{
            static_cast<uint16_t>(realM),                // blockCount
            static_cast<uint32_t>(baseN_ * sizeof(T_X)), // blockLen
            static_cast<uint32_t>(0),                    // srcStride
            static_cast<uint32_t>(0),                    // dstStride
            0                                            // rsv
        };
        DataCopyPadExtParams<T_X> padParams{
            false,                   // isPad
            static_cast<uint8_t>(0), // leftPadding
            static_cast<uint8_t>(0), // rightPadding
            static_cast<T_X>(0.0)    // paddingValue
        };
        // 对齐 ascend910b(canndev normal/single_row_kernel):Σx1 全程 fp32 累加(逐个 Cast fp32 再 Add),
        // 避免 fp16 累加丢精度。acc=fp32(x1AccBuf_ 改 sizeof(float));cast 临时复用 CopyIn 期空闲的 xOutTmpBuf_(fp32)。
        // 累加次序必须与 ascend910b 一致:先 x1[0]+x2, 再逐个加 x1[1..]
        // (canndev normal_kernel CopyInX1X2AndAddX1X2「1.将x1的第一个tensor和x2相加 2.将x1剩余的相加」)。
        // fp32 加法不满足结合律, 写成 (Σx1)+x2 会在相消点产生 1~2 个 ULP 的偏差。
        LocalTensor<float> acc = x1AccBuf_.Get<float>();
        LocalTensor<float> accTmp = xOutTmpBuf_.Get<float>();
        uint32_t accCount = realM * baseNDtypeAlign_;
        LocalTensor<T_X> xLocal2 = inQueueX2_.AllocTensor<T_X>();
        DataCopyPad(xLocal2, x2Gm_[gmOffset], extParams, padParams);
        inQueueX2_.EnQue(xLocal2);
        for (uint32_t i = 0; i < x1Num_; ++i) {
            LocalTensor<T_X> x1Local = inQueueX1_.AllocTensor<T_X>();
            DataCopyPad(x1Local, x1GmList_[i][gmOffset], extParams, padParams);
            inQueueX1_.EnQue(x1Local);
            LocalTensor<T_X> x1In = inQueueX1_.DeQue<T_X>();
            if (i == 0) {
                Cast(acc, x1In, RoundMode::CAST_NONE, accCount); // acc = x1[0] (fp32)
                PipeBarrier<PIPE_V>();
                inQueueX1_.FreeTensor(x1In);
                LocalTensor<T_X> x2In = inQueueX2_.DeQue<T_X>();
                Cast(accTmp, x2In, RoundMode::CAST_NONE, accCount);
                PipeBarrier<PIPE_V>();
                Add(acc, acc, accTmp, accCount); // acc = x1[0] + x2
                PipeBarrier<PIPE_V>();
                inQueueX2_.FreeTensor(x2In);
                continue;
            }
            Cast(accTmp, x1In, RoundMode::CAST_NONE, accCount);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, accTmp, accCount); // acc += x1[i] (fp32)
            PipeBarrier<PIPE_V>();
            inQueueX1_.FreeTensor(x1In);
        }
    }

    __aicore__ inline void CopyOutX(uint64_t offset, uint32_t realM)
    {
        LocalTensor<T_X> xLocal = outQueueX_.DeQue<T_X>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(realM),                // blockCount
            static_cast<uint32_t>(baseN_ * sizeof(T_X)), // blockLen
            static_cast<uint32_t>(0),                    // srcStride
            static_cast<uint32_t>(0),                    // dstStride
            0                                            // rsv
        };
        DataCopyPad(xGm_[offset], xLocal, copyParams);
        outQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOutY(uint64_t offset, uint32_t realM)
    {
        LocalTensor<T_Y> y1Local = outQueueY1_.DeQue<T_Y>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(realM),                // blockCount
            static_cast<uint32_t>(baseN_ * sizeof(T_Y)), // blockLen
            static_cast<uint32_t>(0),                    // srcStride
            static_cast<uint32_t>(0),                    // dstStride
            0                                            // rsv
        };
        DataCopyPad(y1Gm_[offset], y1Local, copyParams);
        outQueueY1_.FreeTensor(y1Local);
        if (hasY2Scale2_) {
            LocalTensor<T_Y> y2Local = outQueueY2_.DeQue<T_Y>();
            DataCopyPad(y2Gm_[offset], y2Local, copyParams);
            outQueueY2_.FreeTensor(y2Local);
        }
    }

    // 增:y(RmsNorm 结果,量化前,dtype T_X)批 realM 行写回 yGm_。
    __aicore__ inline void CopyOutYRms(uint64_t offset, uint32_t realM)
    {
        LocalTensor<T_X> yLocal = outQueueY_.DeQue<T_X>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(realM),                // blockCount
            static_cast<uint32_t>(baseN_ * sizeof(T_X)), // blockLen
            static_cast<uint32_t>(0),                    // srcStride
            static_cast<uint32_t>(0),                    // dstStride
            0                                            // rsv
        };
        DataCopyPad(yGm_[offset], yLocal, copyParams);
        outQueueY_.FreeTensor(yLocal);
    }

    // 增:逐行(batch realM)调用共享 ComputeYOut,y = xOut * rstd * gamma。
    // xOutTmpLocal 为 fp32 的 xOut(=Σx1+x2),每行占 baseNDtypeAlign_;rstd 每行一个标量。
    // 微 N(numN_ ≤ V_LENGTH)巨 M 平面批量化:逐行版每行发 ~35 条向量指令(行内仅 N 个有效
    // lane), msprof 实测 vec 流水 96% 打满 —— 瓶颈是"按行数 × 每行固定条数"的向量发射量。
    // 本路径把行维折叠进向量道:
    //   · Σx² 与行 max 用 Pattern Reduce(AR) 一次出全部行和/行 max(padding 由 DataCopyPad
    //     天然置零, 全行参与安全);
    //   · 行标量链(rstd/量化分母/scale)按 V 行/指令批量化;
    //   · 仅剩 x⊙rstd 与量化除两次 per-row BRC 广播(≈2 ops/行 + 平面项)。
    // 结合序与逐行版逐位一致: t=x·rstd 先行(次正规/DAZ 补偿链不动), γ/smooth 行内乘,
    // 量化公式与 ComputeMutlY 相同(PRE_SCALE 守卫、零行分母换 1、scale=row_max/qmax 还原)。
    // NaN 归一化: inf×0=NaN 的 payload bit 在 NPU 逐次不同 → det FAIL。
    // 统一替 0(golden 的 NaN 同被 atol 覆盖, 精度不受影响)。
    template <typename T>
    __aicore__ inline void NormalizeNaN(LocalTensor<T>& tensor, uint32_t count)
    {
        __local_mem__ T* addr = (__ubuf__ T*)tensor.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> vF, zeroF;
            MaskReg mFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg cmpN;
            Duplicate(zeroF, static_cast<float>(0.0), mFull);
            uint32_t off = 0;
            while (off < count) {
                uint32_t sreg = count - off;
                if (sreg > static_cast<uint32_t>(V_LENGTH)) {
                    sreg = static_cast<uint32_t>(V_LENGTH);
                }
                MaskReg mChunk = UpdateMask<float>(sreg);
                NormCommon::LoadCastRegVF(vF, addr, static_cast<uint16_t>(off / V_LENGTH), mChunk);
                // NaN 判定用 NE 自比较(NaN≠NaN 为真); 不能用默认 EQ —— 那会把比较极性
                // 反转成"正常值(==自身)为真 → Select 取 0", 全场有限值被抹零(v26 dump
                // 实证 y 70560/70560 行全零的真因之一)。
                Compare<float, CMPMODE::NE>(cmpN, vF, vF, mChunk);
                Select(vF, vF, zeroF, cmpN);
                StoreRegForDtype<T>(addr, vF, mChunk, off);
                off += static_cast<uint32_t>(V_LENGTH);
            }
        }
    }

    // v25: 全 legacy 逐行链, 与 legacy Process() 逐字同构(含 SetOverflowMode/
    // ComputeYOutBatch/DispatchMutlScale/ComputeMutlY). 域守卫 N≤V 进此分支。
    // 消除一切 Flat* 自造序列; 性能恢复走逐段回收 + seed 门禁。
    __aicore__ inline void ProcessFlatRows()
    {
        CopyInParamToQueue(inQueueGamma_, gammaGm_, numN_);
        CopyInDynamicQuantCommon(inQueueSmoothScale1_, inQueueSmoothScale2_, smoothScale1Gm_, smoothScale2Gm_,
                                 numN_, hasSmoothScale1_, hasSmoothScale2_);
        LocalTensor<T_X> gammaLocal = inQueueGamma_.DeQue<T_X>();
        LocalTensor<T_SMOOTH_SCALE> smoothScale1Local;
        LocalTensor<T_SMOOTH_SCALE> smoothScale2Local;
        LocalTensor<T_X> betaLocal;
        PrepareOptionalParamLocals(inQueueSmoothScale1_, inQueueSmoothScale2_, inQueueBeta_, betaGm_,
                                   smoothScale1Local, smoothScale2Local, betaLocal, numN_, hasSmoothScale1_,
                                   hasSmoothScale2_, hasBeta_);

        for (uint64_t mOuterIdx = 0; mOuterIdx < mOuterCnt_; mOuterIdx++) {
            uint64_t realM = mOuterIdx == (mOuterCnt_ - 1) ? tailMOuter_ : baseM_;
            uint64_t mOuterOffset = mOuterIdx * baseM_;
            uint64_t gmOffset = mOuterOffset * baseN_;
            LocalTensor<float> scale1Local = outQueueScale1_.AllocTensor<float>();
            LocalTensor<float> scale2Local;
            if (hasY2Scale2_) {
                scale2Local = outQueueScale2_.AllocTensor<float>();
            }
            CopyInXMutiMoveAlign(gmOffset, realM);
            LocalTensor<float> xLocal1 = x1AccBuf_.Get<float>();
            LocalTensor<T_X> xOutLocal = outQueueX_.AllocTensor<T_X>();
            LocalTensor<float> xOutTmpLocal = xOutTmpBuf_.Get<float>();
            CalculateXAdd(xLocal1, xOutLocal, xOutTmpLocal, realM);
            outQueueX_.EnQue<T_X>(xOutLocal);
            CopyOutX(gmOffset, realM);

            LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
            LocalTensor<float> xReduceLocal = xReduceTmpBuf_.Get<float>();
            // Σx² → rstd: 与主路径(legacy, v22.6 6/6 + v25 57/57 双验证)逐字同款的
            // 限定名调用。注: ProcessFlatRows 自身从未被任何已验证版本执行过(v22.6
            // 禁用平面化走主路径), 平面分支的一切实现以主路径为唯一真值基准。
            NormCommon::NormCommonRegbase::CalculateSquareReduceSum<float>(
                xOutTmpLocal, xReduceLocal, xReduceTmpBuf_, static_cast<uint16_t>(realM),
                static_cast<uint32_t>(baseNDtypeAlign_), static_cast<uint32_t>(baseN_),
                static_cast<uint32_t>(powerSplit_), static_cast<uint32_t>(B32_BLOCK_NUM));
            NormCommon::ComputeRstdNewtonRaphson<true, true>(xReduceLocal, rstdLocal, realM, epsilon_, avgFactor_,
                                                             V_LENGTH);

            LocalTensor<T_X> yLocal = outQueueY_.AllocTensor<T_X>();
            ComputeYOutBatch(yLocal, xOutTmpLocal, rstdLocal, gammaLocal, realM);
            // NaN 归一化(y): inf×0=NaN 的 payload bit 逐次不同 → det FAIL; 统一替 0
            NormalizeNaN(yLocal, static_cast<uint32_t>(realM * baseNDtypeAlign_));
            outQueueY_.EnQue<T_X>(yLocal);
            CopyOutYRms(gmOffset, realM);

            LocalTensor<T_Y> y1Local = outQueueY1_.AllocTensor<T_Y>();
            LocalTensor<float> y1TmpLocal = y1TmpBuf_.Get<float>();
            LocalTensor<T_Y> y2Local;
            if (hasY2Scale2_) {
                y2Local = outQueueY2_.AllocTensor<T_Y>();
            }
            SetOverflowMode<T_Y>(0);
            DispatchMutlScale<T_X, T_SMOOTH_SCALE, T_Y>(scale1Local, xOutTmpLocal, rstdLocal, gammaLocal, betaLocal,
                                                        smoothScale1Local, y1TmpLocal, baseN_, realM, baseN_,
                                                        baseNDtypeAlign_, hasSmoothScale1_, hasBeta_);
            PipeBarrier<PIPE_V>();
            ComputeMutlY<T_Y>(y1Local, scale1Local, y1TmpLocal, baseN_, realM);
            if (hasSmoothScale2_) {
                DispatchMutlScale<T_X, T_SMOOTH_SCALE, T_Y>(scale2Local, xOutTmpLocal, rstdLocal, gammaLocal, betaLocal,
                                                            smoothScale2Local, y1TmpLocal, baseN_, realM, baseN_,
                                                            baseNDtypeAlign_, hasSmoothScale2_, hasBeta_);
                PipeBarrier<PIPE_V>();
                ComputeMutlY<T_Y>(y2Local, scale2Local, y1TmpLocal, baseN_, realM);
            }
            SetOverflowMode<T_Y>(oriOverflowMode_);
            // scale NaN 归一化: Max(NaN,-INF) 的 NaN 行为不确定 → 统一替 0
            NormalizeNaN<float>(scale1Local, static_cast<uint32_t>(realM));
            if (hasSmoothScale2_) {
                NormalizeNaN<float>(scale2Local, static_cast<uint32_t>(realM));
            }

            outQueueY1_.EnQue<T_Y>(y1Local);
            if (hasY2Scale2_) {
                outQueueY2_.EnQue<T_Y>(y2Local);
            }
            CopyOutY(gmOffset, realM);
            outQueueScale1_.EnQue<float>(scale1Local);
            if (hasY2Scale2_) {
                outQueueScale2_.EnQue<float>(scale2Local);
            }
            CopyOutScale(scale1Gm_, outQueueScale1_, mOuterOffset, realM);
            if (hasY2Scale2_) {
                CopyOutScale(scale2Gm_, outQueueScale2_, mOuterOffset, realM);
            }
        }
        inQueueGamma_.FreeTensor(gammaLocal);
        if (hasSmoothScale1_) {
            inQueueSmoothScale1_.FreeTensor(smoothScale1Local);
        }
        if (hasSmoothScale2_) {
            inQueueSmoothScale2_.FreeTensor(smoothScale2Local);
        }
    }

    // ===================== 微 N=2 平面化(4 行/64-lane 寄存器, _026 家族) =====================
    // 域: numN_==2 且 ss2 缺省。行布局沿用 legacy 的 16-步长填充(零拷贝侧改动, 落盘掩码恰及
    // 有效行)。逐位语义锚定 legacy 逐行链:
    //   Σx²  = fl(x0²+x1²): N=2 单加, 与 legacy ReduceSum(2 lane 树+零填充) 同值(与次序无关);
    //   rstd = 复用 ComputeRstdNewtonRaphson(未改, 同输入同输出);
    //   y/inp: 逐元素同指令序(x*rstd→*γ→*ss), γ/ss 平铺按输入位确定 → 与 legacy 逐位一致;
    //   row_max = max|inp|: 精确可交换, 与折叠序无关; 量化/scale 的 Div 按值确定(同输入同输出);
    //   scale 写回 = 同一 Div; 零行/次正规 pre 守卫与 legacy 同式同序。
    // 原语: Squeeze(组首压实) + 4BRC/后缀 Select 组内广播 —— 无 VAG, 无 lane 移位, 无 Gather。
    __aicore__ inline void ProcessFlatN2()
    {
        CopyInParamToQueue(inQueueGamma_, gammaGm_, numN_);
        CopyInDynamicQuantCommon(inQueueSmoothScale1_, inQueueSmoothScale2_, smoothScale1Gm_, smoothScale2Gm_,
                                 numN_, hasSmoothScale1_, hasSmoothScale2_);
        LocalTensor<T_X> gammaLocal = inQueueGamma_.DeQue<T_X>();
        LocalTensor<T_SMOOTH_SCALE> smoothScale1Local;
        LocalTensor<T_SMOOTH_SCALE> smoothScale2Local;
        LocalTensor<T_X> betaLocal;
        PrepareOptionalParamLocals(inQueueSmoothScale1_, inQueueSmoothScale2_, inQueueBeta_, betaGm_,
                                   smoothScale1Local, smoothScale2Local, betaLocal, numN_, hasSmoothScale1_,
                                   hasSmoothScale2_, hasBeta_);

        for (uint64_t mOuterIdx = 0; mOuterIdx < mOuterCnt_; mOuterIdx++) {
            uint64_t realM = mOuterIdx == (mOuterCnt_ - 1) ? tailMOuter_ : baseM_;
            uint64_t mOuterOffset = mOuterIdx * baseM_;
            uint64_t gmOffset = mOuterOffset * baseN_;
            // 1. x 累加/输出(与主路径同一调用, 逐位一致)
            CopyInXMutiMoveAlign(gmOffset, realM);
            LocalTensor<float> xLocal1 = x1AccBuf_.Get<float>();
            LocalTensor<T_X> xOutLocal = outQueueX_.AllocTensor<T_X>();
            LocalTensor<float> xOutTmpLocal = xOutTmpBuf_.Get<float>();
            CalculateXAdd(xLocal1, xOutLocal, xOutTmpLocal, realM);
            outQueueX_.EnQue<T_X>(xOutLocal);
            CopyOutX(gmOffset, realM);

            // 2. Σx² 平面化(4 行/reg) + rstd 平铺(与主路径同一调用)
            LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
            LocalTensor<float> xReduceLocal = xReduceTmpBuf_.Get<float>();
            FlatN2SumSq(xOutTmpLocal, xReduceLocal, static_cast<uint32_t>(realM));
            NormCommon::ComputeRstdNewtonRaphson<true, true>(xReduceLocal, rstdLocal, realM, epsilon_, avgFactor_,
                                                             V_LENGTH);

            // 3. y = x*rstd*γ 平面 + inp = y32*ss 平面(合并一趟)
            LocalTensor<T_X> yLocal = outQueueY_.AllocTensor<T_X>();
            LocalTensor<float> inpLocal = y1TmpBuf_.Get<float>();
            FlatN2YInp(yLocal, inpLocal, xOutTmpLocal, rstdLocal, gammaLocal, smoothScale1Local,
                       static_cast<uint32_t>(realM));
            outQueueY_.EnQue<T_X>(yLocal);
            CopyOutYRms(gmOffset, realM);

            // 4. row_max 平面(精确 max 成对折叠)
            LocalTensor<T_Y> y1Local = outQueueY1_.AllocTensor<T_Y>();
            LocalTensor<float> scale1Local = outQueueScale1_.AllocTensor<float>();
            SetOverflowMode<T_Y>(0);
            FlatN2RowMax(scale1Local, inpLocal, static_cast<uint32_t>(realM));
            // 5. den 批量链 + 量化 + scale 写回(与主路径同式)
            FlatN2Quant(y1Local, scale1Local, inpLocal, static_cast<uint32_t>(realM));
            SetOverflowMode<T_Y>(oriOverflowMode_);

            outQueueY1_.EnQue<T_Y>(y1Local);
            CopyOutY(gmOffset, realM);
            outQueueScale1_.EnQue<float>(scale1Local);
            CopyOutScale(scale1Gm_, outQueueScale1_, mOuterOffset, realM);
        }
        inQueueGamma_.FreeTensor(gammaLocal);
        if (hasSmoothScale1_) {
            inQueueSmoothScale1_.FreeTensor(smoothScale1Local);
        }
    }

    // Σx² 平面化: 对和经 +1 错位载入(sq[i]+sq[i+1], 组首 lane 即 fl(x0²+x1²)), Squeeze 压实。
    __aicore__ inline void FlatN2SumSq(LocalTensor<float>& xLocal, LocalTensor<float>& sumLocal, uint32_t rows)
    {
        __local_mem__ float* xAddr = (__ubuf__ float*)xLocal.GetPhyAddr();
        __local_mem__ float* sumAddr = (__ubuf__ float*)sumLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<int32_t> idxI;
            Arange(idxI, static_cast<int32_t>(0));
            RegTensor<uint32_t>& idxReg = (RegTensor<uint32_t>&)idxI;
            RegTensor<uint32_t> c15Reg, modReg;
            MaskReg mAll = CreateMask<float, MaskPattern::ALL>();
            Duplicate(c15Reg, static_cast<uint32_t>(15), mAll);
            And(modReg, idxReg, c15Reg, mAll);
            MaskReg mGrpStart, mGrpOdd;
            Compares<uint32_t, CMPMODE::EQ>(mGrpStart, modReg, 0U, mAll);
            Compares<uint32_t, CMPMODE::EQ>(mGrpOdd, modReg, 1U, mAll);
            RegTensor<float> aReg, bReg, packReg, oddReg, vReg;
            MaskReg mOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg mLane1, mLane2, mLane3;
            Compares<uint32_t, CMPMODE::EQ>(mLane1, idxReg, 1U, mAll);
            Compares<uint32_t, CMPMODE::EQ>(mLane2, idxReg, 2U, mAll);
            Compares<uint32_t, CMPMODE::EQ>(mLane3, idxReg, 3U, mAll);
            uint16_t groups = static_cast<uint16_t>((rows + 3) / 4);
            for (uint16_t g = 0; g < groups; ++g) {
                uint32_t rowCnt = (g * 4 + 4 <= rows) ? 4 : (rows - g * 4);
                DataCopy<float>(aReg, xAddr + g * V_LENGTH);
                Mul(aReg, aReg, aReg, mAll);
                // 普通载入须 32B 对齐(实测 +1 元素错位载入 VEC_ERROR 340) —— 改用 Squeeze 取奇组首
                Squeeze(packReg, aReg, mGrpStart); // [x0²,x2²,x4²,x6²] (各行 elem0 平方)
                Squeeze(oddReg, aReg, mGrpOdd);    // [x1²,x3²,x5²,x7²] (各行 elem1 平方)
                Add(packReg, packReg, oddReg, mAll); // = fl(x0²+x1²)(与 legacy ReduceSum 同值)
                // 4 连续 float 落盘: 普通 16B 对齐存储(340)与 StoreUnAlign 全量存(341)均实证
                // 违规, 用证明安全的 Squeeze 提 lane0 + FIRST_ELEMENT 逐元素存(legacy 同型)。
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sumAddr + g * 4 + 0, packReg, mOne);
                if (rowCnt > 1) {
                    Squeeze(vReg, packReg, mLane1);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sumAddr + g * 4 + 1, vReg, mOne);
                }
                if (rowCnt > 2) {
                    Squeeze(vReg, packReg, mLane2);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sumAddr + g * 4 + 2, vReg, mOne);
                }
                if (rowCnt > 3) {
                    Squeeze(vReg, packReg, mLane3);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sumAddr + g * 4 + 3, vReg, mOne);
                }
            }
        }
    }

    // y = x*rstd*γ(T_X 输出) + inp = y32*ss 平面化(一趟): rstd 组内广播 = 4 BRC + 3 后缀 Select。
    // γ/ss 平铺寄存器(BuildParamTiled, padding 恒 0 → 积 0, 含垃圾 padding 也只会落在不取的 lane)。
    template <typename T_SS>
    __aicore__ inline void FlatN2YInp(LocalTensor<T_X>& yLocal, LocalTensor<float>& inpLocal,
                                      LocalTensor<float>& xLocal, LocalTensor<float>& rstdLocal,
                                      LocalTensor<T_X>& gammaLocal, LocalTensor<T_SS>& ssLocal, uint32_t rows)
    {
        __local_mem__ float* xAddr = (__ubuf__ float*)xLocal.GetPhyAddr();
        __local_mem__ float* rAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_X* gAddr = (__ubuf__ T_X*)gammaLocal.GetPhyAddr();
        __local_mem__ T_SS* ssAddr = (__ubuf__ T_SS*)ssLocal.GetPhyAddr();
        __local_mem__ float* iAddr = (__ubuf__ float*)inpLocal.GetPhyAddr();
        __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<int32_t> idxI;
            Arange(idxI, static_cast<int32_t>(0));
            RegTensor<uint32_t>& idxReg = (RegTensor<uint32_t>&)idxI;
            MaskReg mAll = CreateMask<float, MaskPattern::ALL>();
            MaskReg mGE16, mGE32, mGE48;
            Compares<uint32_t, CMPMODE::GE>(mGE16, idxReg, 16U, mAll);
            Compares<uint32_t, CMPMODE::GE>(mGE32, idxReg, 32U, mAll);
            Compares<uint32_t, CMPMODE::GE>(mGE48, idxReg, 48U, mAll);
            // γ/ss 平铺(内联展开, 禁用 BuildParamTiled): 其自带 __VEC_SCOPE__ 与调用方作用域
            // 嵌套时内层寄存器写入不生效(实证: v23 历史 "y 全零" 与本轮同款故障的同型根因)。
            // 暂存写→读之间补 VEC_STORE→VEC_LOAD 屏障。
            RegTensor<float> gTiled, ssTiled, pReg;
            __local_mem__ float* tileScratch = (__ubuf__ float*)tileScratchBuf_.Get<float>().GetPhyAddr();
            // tileScratchBuf_ 仅 V_LENGTH 浮点: γ/ss 两轮串行复用, 每轮写后屏障再读
            {
                uint32_t sregN = static_cast<uint32_t>(numN_);
                MaskReg mN = UpdateMask<float>(sregN);
                NormCommon::LoadCastRegVF(pReg, gAddr, 0, mN);
                for (uint16_t tg = 0; tg < (uint16_t)(V_LENGTH / baseNDtypeAlign_); ++tg) {
                    DataCopy<float, StoreDist::DIST_NORM_B32>(tileScratch + tg * baseNDtypeAlign_, pReg, mN);
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                DataCopy<float>(gTiled, tileScratch);
                if (hasSmoothScale1_) {
                    NormCommon::LoadCastRegVF(pReg, ssAddr, 0, mN);
                    for (uint16_t tg = 0; tg < (uint16_t)(V_LENGTH / baseNDtypeAlign_); ++tg) {
                        DataCopy<float, StoreDist::DIST_NORM_B32>(tileScratch + tg * baseNDtypeAlign_, pReg, mN);
                    }
                    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                    DataCopy<float>(ssTiled, tileScratch);
                }
            }
            RegTensor<float> xReg, b0, b1, b2, b3, brc;
            uint16_t groups = static_cast<uint16_t>((rows + 3) / 4);
            for (uint16_t g = 0; g < groups; ++g) {
                uint32_t rowCnt = (g * 4 + 4 <= rows) ? 4 : (rows - g * 4);
                uint32_t sregLanes = rowCnt * baseNDtypeAlign_;
                MaskReg mLanes = UpdateMask<float>(sregLanes);
                DataCopy<float, LoadDist::DIST_BRC_B32>(b0, rAddr + g * 4 + 0);
                DataCopy<float, LoadDist::DIST_BRC_B32>(b1, rAddr + g * 4 + 1);
                DataCopy<float, LoadDist::DIST_BRC_B32>(b2, rAddr + g * 4 + 2);
                DataCopy<float, LoadDist::DIST_BRC_B32>(b3, rAddr + g * 4 + 3);
                Select(brc, b1, b0, mGE16);
                Select(brc, b2, brc, mGE32);
                Select(brc, b3, brc, mGE48); // brc = [r0×16|r1×16|r2×16|r3×16]
                DataCopy<float>(xReg, xAddr + g * V_LENGTH);
                Mul(xReg, xReg, brc, mAll);
                Mul(xReg, xReg, gTiled, mAll); // y32 = (x*rstd)*γ(与 legacy 同序)
                StoreRegForDtype<T_X>(yAddr, xReg, mLanes, g * V_LENGTH);
                if (hasSmoothScale1_) {
                    Mul(xReg, xReg, ssTiled, mAll); // inp = y32*ss(与 legacy 同序)
                }
                DataCopy<float, StoreDist::DIST_NORM_B32>(iAddr + g * V_LENGTH, xReg, mLanes);
            }
        }
    }

    // row_max = max|inp|(精确): +1 错位载入成对 Max, Squeeze 压实 → scaleLocal(存 row_max, 与
    // legacy 同语义: 存的是正规 row_max 而非 scale, 次正规 DAZ 由量化阶段的 pre 守卫处理)。
    __aicore__ inline void FlatN2RowMax(LocalTensor<float>& scaleLocal, LocalTensor<float>& inpLocal, uint32_t rows)
    {
        __local_mem__ float* iAddr = (__ubuf__ float*)inpLocal.GetPhyAddr();
        __local_mem__ float* sAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<int32_t> idxI;
            Arange(idxI, static_cast<int32_t>(0));
            RegTensor<uint32_t>& idxReg = (RegTensor<uint32_t>&)idxI;
            RegTensor<uint32_t> c15Reg, modReg;
            MaskReg mAll = CreateMask<float, MaskPattern::ALL>();
            Duplicate(c15Reg, static_cast<uint32_t>(15), mAll);
            And(modReg, idxReg, c15Reg, mAll);
            MaskReg mGrpStart, mGrpOdd;
            Compares<uint32_t, CMPMODE::EQ>(mGrpStart, modReg, 0U, mAll);
            Compares<uint32_t, CMPMODE::EQ>(mGrpOdd, modReg, 1U, mAll);
            RegTensor<float> aReg, packReg, oddReg, vReg;
            MaskReg mOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg mLane1, mLane2, mLane3;
            Compares<uint32_t, CMPMODE::EQ>(mLane1, idxReg, 1U, mAll);
            Compares<uint32_t, CMPMODE::EQ>(mLane2, idxReg, 2U, mAll);
            Compares<uint32_t, CMPMODE::EQ>(mLane3, idxReg, 3U, mAll);
            uint16_t groups = static_cast<uint16_t>((rows + 3) / 4);
            for (uint16_t g = 0; g < groups; ++g) {
                uint32_t rowCnt = (g * 4 + 4 <= rows) ? 4 : (rows - g * 4);
                DataCopy<float>(aReg, iAddr + g * V_LENGTH);
                Abs(aReg, aReg, mAll);
                Squeeze(packReg, aReg, mGrpStart);
                Squeeze(oddReg, aReg, mGrpOdd);
                Max(packReg, packReg, oddReg, mAll); // = max(|i0|,|i1|) = row_max(精确)
                // packReg 的 4 个值已连续于 lane0..3, 按有效行数截取(rowCnt)
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sAddr + g * 4 + 0, packReg, mOne);
                if (rowCnt > 1) {
                    Squeeze(vReg, packReg, mLane1);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sAddr + g * 4 + 1, vReg, mOne);
                }
                if (rowCnt > 2) {
                    Squeeze(vReg, packReg, mLane2);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sAddr + g * 4 + 2, vReg, mOne);
                }
                if (rowCnt > 3) {
                    Squeeze(vReg, packReg, mLane3);
                    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sAddr + g * 4 + 3, vReg, mOne);
                }
            }
        }
    }

    // 量化 + scale 写回: den 批量链(64 行/批, 与 B1 同形态, 与 legacy 逐行版同指令同输入),
    // 逐组量化(denBr/preBr 组内广播 + 逐元素链), scale = row_max/quantMax 同一 Div 批量写回。
    __aicore__ inline void FlatN2Quant(LocalTensor<T_Y>& yLocal, LocalTensor<float>& scaleLocal,
                                       LocalTensor<float>& inpLocal, uint32_t rows)
    {
        __local_mem__ float* iAddr = (__ubuf__ float*)inpLocal.GetPhyAddr();
        __local_mem__ float* sAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
        __local_mem__ T_Y* yAddr = (__ubuf__ T_Y*)yLocal.GetPhyAddr();
        constexpr float SUBNORM_GUARD = 1.0e-30f;
        constexpr float PRE_SCALE = 1208925819614629174706176.0f; // 2^80
        float quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_INT8;
        if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E4M3FN;
        } else if constexpr (IsSameType<T_Y, fp8_e5m2_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E5M2;
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_HIFP8;
        }
        __VEC_SCOPE__
        {
            MaskReg mAll = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> preReg, rmScaled, denReg, bigReg, oneReg, qmaxReg, rmReg, inpReg;
            RegTensor<half> yRegFp16;
            RegTensor<float> yRegFp32, yRegFp32Tmp, qRow;
            RegTensor<T_Y> yReg, yRow;
            MaskReg isSmall, isZero, mRows;
            Duplicate(bigReg, PRE_SCALE, mAll);
            Duplicate(oneReg, static_cast<float>(1.0), mAll);
            Duplicate(qmaxReg, quantMaxV, mAll);
            __local_mem__ float* preAddr = (__ubuf__ float*)preBrcBuf_.Get<float>().GetPhyAddr();
            __local_mem__ float* denAddr = (__ubuf__ float*)denBrcBuf_.Get<float>().GetPhyAddr();
            uint16_t rowBase = 0;
            while (rowBase < rows) {
                uint32_t chunk = rows - rowBase;
                if (chunk > static_cast<uint32_t>(V_LENGTH)) {
                    chunk = V_LENGTH;
                }
                uint32_t sregRows = chunk;
                mRows = UpdateMask<float>(sregRows);
                DataCopy<float>(rmReg, sAddr + rowBase); // row_max
                CompareScalar<float, CMPMODE::LT>(isSmall, rmReg, SUBNORM_GUARD, mRows);
                Select(preReg, bigReg, oneReg, isSmall);
                DataCopy<float, StoreDist::DIST_NORM_B32>(preAddr + rowBase, preReg, mRows);
                Mul(rmScaled, rmReg, preReg, mRows);
                Div(rmScaled, rmScaled, qmaxReg, mRows); // den 候选(与 legacy 同一 Div 同输入)
                CompareScalar<float, CMPMODE::EQ>(isZero, rmScaled, static_cast<float>(0.0), mRows);
                Select(denReg, oneReg, rmScaled, isZero);
                DataCopy<float, StoreDist::DIST_NORM_B32>(denAddr + rowBase, denReg, mRows);
                Div(rmReg, rmReg, qmaxReg, mRows); // scale 写回(同一 Div 同输入)
                DataCopy<float, StoreDist::DIST_NORM_B32>(sAddr + rowBase, rmReg, mRows);
                rowBase += chunk;
            }
            // den/pre 落 UB 后被回读: VEC_STORE→VEC_LOAD 屏障
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

            // 逐组量化: denBr/preBr 组内广播(4BRC+3Sel), 逐元素与 legacy 同序(inp*pre/den),
            // 逐行 Squeeze 提出 2 个 int8 到 lane0 后 PACK 存(与 legacy 存储形态一致)。
            RegTensor<int32_t> idxI;
            Arange(idxI, static_cast<int32_t>(0));
            RegTensor<uint32_t>& idxReg = (RegTensor<uint32_t>&)idxI;
            RegTensor<uint32_t> shReg, modReg, cReg, c48Reg;
            Duplicate(c48Reg, static_cast<uint32_t>(48), mAll);
            And(shReg, idxReg, c48Reg, mAll); // lane & 48 = (lane/16)*16
            Duplicate(cReg, static_cast<uint32_t>(15), mAll);
            And(modReg, idxReg, cReg, mAll);
            MaskReg mGE16, mGE32, mGE48, mR0, mR1, mR2, mR3, mLo2;
            Compares<uint32_t, CMPMODE::GE>(mGE16, idxReg, 16U, mAll);
            Compares<uint32_t, CMPMODE::GE>(mGE32, idxReg, 32U, mAll);
            Compares<uint32_t, CMPMODE::GE>(mGE48, idxReg, 48U, mAll);
            Compares<uint32_t, CMPMODE::LT>(mLo2, modReg, 2U, mAll); // (lane&15) < 2
            MaskReg tMask;
            // shReg = lane & 48 ∈ {0,16,32,48}: 行组号须与 16/32/48 比较(曾误写 1/2/3
            // 致 mR1..3 全空, 组内行 1..3 的 y1 恒 0 —— _026 diff 实证)
            Compares<uint32_t, CMPMODE::EQ>(tMask, shReg, 0U, mAll);
            And(mR0, tMask, mLo2, mAll);
            Compares<uint32_t, CMPMODE::EQ>(tMask, shReg, 16U, mAll);
            And(mR1, tMask, mLo2, mAll);
            Compares<uint32_t, CMPMODE::EQ>(tMask, shReg, 32U, mAll);
            And(mR2, tMask, mLo2, mAll);
            Compares<uint32_t, CMPMODE::EQ>(tMask, shReg, 48U, mAll);
            And(mR3, tMask, mLo2, mAll);
            RegTensor<float> b0, b1, b2, b3, denBr, preBr;
            MaskReg mN2;
            uint32_t sregN2 = 2;
            mN2 = UpdateMask<float>(sregN2);
            uint16_t groups = static_cast<uint16_t>((rows + 3) / 4);
            for (uint16_t g = 0; g < groups; ++g) {
                uint32_t rowCnt = (g * 4 + 4 <= rows) ? 4 : (rows - g * 4);
                DataCopy<float, LoadDist::DIST_BRC_B32>(b0, denAddr + g * 4 + 0);
                DataCopy<float, LoadDist::DIST_BRC_B32>(b1, denAddr + g * 4 + 1);
                DataCopy<float, LoadDist::DIST_BRC_B32>(b2, denAddr + g * 4 + 2);
                DataCopy<float, LoadDist::DIST_BRC_B32>(b3, denAddr + g * 4 + 3);
                Select(denBr, b1, b0, mGE16);
                Select(denBr, b2, denBr, mGE32);
                Select(denBr, b3, denBr, mGE48);
                DataCopy<float, LoadDist::DIST_BRC_B32>(b0, preAddr + g * 4 + 0);
                DataCopy<float, LoadDist::DIST_BRC_B32>(b1, preAddr + g * 4 + 1);
                DataCopy<float, LoadDist::DIST_BRC_B32>(b2, preAddr + g * 4 + 2);
                DataCopy<float, LoadDist::DIST_BRC_B32>(b3, preAddr + g * 4 + 3);
                Select(preBr, b1, b0, mGE16);
                Select(preBr, b2, preBr, mGE32);
                Select(preBr, b3, preBr, mGE48);
                DataCopy<float>(inpReg, iAddr + g * V_LENGTH);
                Mul(inpReg, inpReg, preBr, mAll);
                Div(inpReg, inpReg, denBr, mAll);
                // 逐行量化: fp32 域 Squeeze 提本行 2 值到 lane0(该原语已验证), 再做全部
                // cast 与 PACK 存 —— 与 legacy 逐行形态逐字同构(逐位一致)。int8 域
                // Squeeze 提取实证有缺陷(奇数 lane 恒 0), 已弃用。
                for (uint16_t r = 0; r < (uint16_t)rowCnt; ++r) {
                    MaskReg mRow;
                    if (r == 0) {
                        mRow = mR0;
                    } else if (r == 1) {
                        mRow = mR1;
                    } else if (r == 2) {
                        mRow = mR2;
                    } else {
                        mRow = mR3;
                    }
                    Squeeze(yRegFp32Tmp, inpReg, mRow);
                    if constexpr (IsSameType<T_Y, int8_t>::value) {
                        Truncate<float, RoundMode::CAST_RINT>(qRow, yRegFp32Tmp, mN2);
                        Muls(yRegFp32Tmp, qRow, static_cast<float>(1.0), mN2);
                        Cast<half, float, castTraitFp322Fp16>(yRegFp16, yRegFp32Tmp, mN2);
                        Cast<T_Y, half, castTraitFp162Int8>(yRow, yRegFp16, mN2);
                    } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value ||
                                         IsSameType<T_Y, fp8_e5m2_t>::value) {
                        Cast<T_Y, float, castTraitFp322Fp8>(yRow, yRegFp32Tmp, mN2);
                    } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
                        Cast<T_Y, float, castTraitFp322Hifp8>(yRow, yRegFp32Tmp, mN2);
                    }
                    DataCopy<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + (g * 4 + r) * baseNB8Align_, yRow, mN2);
                }
                (void)yReg;
            }
        }
    }

    // γ/ss 按行步长 stride 周期平铺进一个向量寄存器: 平面 lane l 乘参数[l%stride],
    // 参数 padding lane([N, stride)) 恒为 0 —— 与行数据的 DataCopyPad 补零对齐,
    // t⊙γ/ss 的 padding 积为 0, AR 行 max/Σx² 全行参与安全。
    // 暂存区由 ProcessFlatRows 起始整区清零一次, 此处仅逐组重写 [0, N) 参数:
    // [N, stride) 洞恒为 0, 参数尾部垃圾(载入无掩码时)因 mN 存储永不落地 —— 无残留无越界。
    template <typename T_P>
    __aicore__ inline void BuildParamTiled(RegTensor<float>& tiled, __local_mem__ T_P* srcAddr, uint32_t stride)
    {
        __local_mem__ float* scratch = (__ubuf__ float*)tileScratchBuf_.Get<float>().GetPhyAddr();
        __VEC_SCOPE__
        {
            uint32_t sregN = static_cast<uint32_t>(numN_); // UpdateMask 需 lvalue(运行时读)
            MaskReg mN = UpdateMask<float>(sregN);
            RegTensor<float> pReg;
            NormCommon::LoadCastRegVF(pReg, srcAddr, 0, mN); // [0,N)=参数
            for (uint16_t g = 0; g < static_cast<uint16_t>(V_LENGTH / stride); ++g) {
                DataCopy<float, StoreDist::DIST_NORM_B32>(scratch + g * stride, pReg, mN);
            }
            DataCopy(tiled, scratch);
        }
    }

    // dst = src ⊙ rstd[r](行广播): 每行一次 BRC 载入 + 一条平面 Mul; 载入全宽(尾部垃圾由
    // 掩码 Mul 清零), 存储按 stride 精确掩码 —— 每行恰好触达 [r*stride, (r+1)*stride), 无越界
    __aicore__ inline void FlatMulRowBroadcast(LocalTensor<float>& dst, LocalTensor<float>& src,
                                               LocalTensor<float>& rstd, uint32_t rows, uint32_t stride)
    {
        __local_mem__ float* dAddr = (__ubuf__ float*)dst.GetPhyAddr();
        __local_mem__ float* sAddr = (__ubuf__ float*)src.GetPhyAddr();
        __local_mem__ float* rAddr = (__ubuf__ float*)rstd.GetPhyAddr();
        __VEC_SCOPE__
        {
            // 掩码标量源须为局部量(与 sregN 同型): 直接以函数参数喂 UpdateMask 会触发后端
            // "VAG's non-zero args must be hoisted" 编译错(实测二分定位)
            uint32_t sregStride = stride;
            MaskReg mStride = UpdateMask<float>(sregStride);
            RegTensor<float> rReg, vReg;
            for (uint16_t r = 0; r < static_cast<uint16_t>(rows); ++r) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(rReg, rAddr + r);
                DataCopy<float>(vReg, sAddr + r * stride);
                Mul(vReg, vReg, rReg, mStride);
                DataCopy<float, StoreDist::DIST_NORM_B32>(dAddr + r * stride, vReg, mStride);
            }
        }
    }

    // y = t⊙γ(输出 T_X) 同时 inp = y⊙ss1(无 ss 时 inp=y)平面落盘; γ/ss 平铺寄存器常驻,
    // 平面 chunk 掩码恰到 [offset, total) —— 载入尾部垃圾由首个掩码 Mul 清零, 存储精确有界。
    __aicore__ inline void FlatYAndInp(LocalTensor<T_X>& yLocal, LocalTensor<float>& t,
                                       LocalTensor<float>& inp, LocalTensor<T_X>& gammaLocal,
                                       LocalTensor<T_SMOOTH_SCALE>& ssLocal, uint32_t rows, uint32_t stride)
    {
        __local_mem__ float* tAddr = (__ubuf__ float*)t.GetPhyAddr();
        __local_mem__ float* iAddr = (__ubuf__ float*)inp.GetPhyAddr();
        __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        __local_mem__ T_X* gAddr = (__ubuf__ T_X*)gammaLocal.GetPhyAddr();
        __local_mem__ T_SMOOTH_SCALE* ssAddr = (__ubuf__ T_SMOOTH_SCALE*)ssLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> vReg, gTiled, ssTiled;
            BuildParamTiled<T_X>(gTiled, gAddr, stride);
            if (hasSmoothScale1_) {
                BuildParamTiled<T_SMOOTH_SCALE>(ssTiled, ssAddr, stride);
            }
            uint32_t total = rows * stride;
            uint32_t offset = 0;
            while (offset < total) {
                uint32_t sreg = total - offset;
                MaskReg mChunk = UpdateMask<float>(sreg);
                DataCopy(vReg, tAddr + offset);
                Mul(vReg, vReg, gTiled, mChunk);
                StoreRegForDtype<T_X>(yAddr, vReg, mChunk, offset);
                if (hasSmoothScale1_) {
                    Mul(vReg, vReg, ssTiled, mChunk);
                }
                DataCopy<float, StoreDist::DIST_NORM_B32>(iAddr + offset, vReg, mChunk);
                offset += V_LENGTH;
            }
        }
    }

    // inp2 = t⊙γ⊙ss2 平面重排(γ/ss2 平铺寄存器常驻): 与 FlatYAndInp 同构的纯平面循环,
    // 存储掩码恰到 [offset, total) —— 按行 V 宽读写会越过行平面界并覆盖自身后继行, 不再采用
    __aicore__ inline void FlatInp2FromT(LocalTensor<float>& inp2, LocalTensor<float>& t,
                                         LocalTensor<T_X>& gammaLocal, LocalTensor<T_SMOOTH_SCALE>& ssLocal,
                                         uint32_t rows, uint32_t stride)
    {
        __local_mem__ float* tAddr = (__ubuf__ float*)t.GetPhyAddr();
        __local_mem__ float* iAddr = (__ubuf__ float*)inp2.GetPhyAddr();
        __local_mem__ T_X* gAddr = (__ubuf__ T_X*)gammaLocal.GetPhyAddr();
        __local_mem__ T_SMOOTH_SCALE* ssAddr = (__ubuf__ T_SMOOTH_SCALE*)ssLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> vReg, gTiled, ssTiled;
            BuildParamTiled<T_X>(gTiled, gAddr, stride);
            BuildParamTiled<T_SMOOTH_SCALE>(ssTiled, ssAddr, stride);
            uint32_t total = rows * stride;
            uint32_t offset = 0;
            while (offset < total) {
                uint32_t sreg = total - offset;
                MaskReg mChunk = UpdateMask<float>(sreg);
                DataCopy(vReg, tAddr + offset);
                Mul(vReg, vReg, gTiled, mChunk);
                Mul(vReg, vReg, ssTiled, mChunk);
                DataCopy<float, StoreDist::DIST_NORM_B32>(iAddr + offset, vReg, mChunk);
                offset += V_LENGTH;
            }
        }
    }

    // 平面重建 inp = cast(y)⊙ssTiled(无 ss 即 y): AR(reuse) 消耗了 inp, y(T_X) 仍在。
    // ssTiled 同法平铺; y 的 padding lane 为 0, ⊙后仍 0。
    __aicore__ inline void RebuildInpFlat(LocalTensor<float>& inp, LocalTensor<T_X>& yLocal,
                                          LocalTensor<T_SMOOTH_SCALE>& ssLocal, uint32_t rows, uint32_t stride)
    {
        __local_mem__ float* iAddr = (__ubuf__ float*)inp.GetPhyAddr();
        __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        __local_mem__ T_SMOOTH_SCALE* ssAddr = (__ubuf__ T_SMOOTH_SCALE*)ssLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> vReg, ssTiled;
            if (hasSmoothScale1_) {
                BuildParamTiled<T_SMOOTH_SCALE>(ssTiled, ssAddr, stride);
            }
            uint32_t total = rows * stride;
            uint32_t offset = 0;
            while (offset < total) {
                uint32_t sreg = total - offset;
                MaskReg mChunk = UpdateMask<float>(sreg);
                NormCommon::LoadCastRegVF(vReg, yAddr, static_cast<uint16_t>(offset / V_LENGTH), mChunk);
                if (hasSmoothScale1_) {
                    Mul(vReg, vReg, ssTiled, mChunk);
                }
                DataCopy<float, StoreDist::DIST_NORM_B32>(iAddr + offset, vReg, mChunk);
                offset += V_LENGTH;
            }
        }
    }

    // 量化(与 ComputeMutlY 同式): 分母链按 V 行/指令批量(次正规 PRE 守卫/零行换 1),
    // 再逐行 BRC 分母 + 平面 Div + int8 三级 cast; scale 还原为 row_max/qmax 亦批量。
    __aicore__ inline void FlatQuantY(LocalTensor<T_Y>& yLocal, LocalTensor<float>& inp,
                                      LocalTensor<float>& scaleLocal, uint32_t rows, uint32_t stride)
    {
        __local_mem__ float* iAddr = (__ubuf__ float*)inp.GetPhyAddr();
        __local_mem__ float* sAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
        __local_mem__ T_Y* yAddr = (__ubuf__ T_Y*)yLocal.GetPhyAddr();
        constexpr float SUBNORM_GUARD = 1.0e-30f;
        constexpr float PRE_SCALE = 1208925819614629174706176.0f; // 2^80
        float quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_INT8;
        if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E4M3FN;
        } else if constexpr (IsSameType<T_Y, fp8_e5m2_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E5M2;
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_HIFP8;
        }
        __VEC_SCOPE__
        {
            MaskReg mFull = CreateMask<float, MaskPattern::ALL>();
            // 量化链与 ComputeMutlY 同源: 全链恰 N lane 掩码, 存储恰 N 个 T_Y 元素
            // (全宽寄存器存储会越过行步长 baseNB8Align_, 末行写出张量界砸邻接缓冲)
            uint32_t sregN = static_cast<uint32_t>(numN_); // UpdateMask 需 lvalue(运行时读)
            MaskReg mN = UpdateMask<float>(sregN);
            RegTensor<float> vReg, denReg, preReg, rmScaled, bigReg, oneReg, qmaxReg, yTmpF;
            RegTensor<half> yH;
            RegTensor<T_Y> y8;
            Duplicate(bigReg, PRE_SCALE, mFull);
            Duplicate(oneReg, static_cast<float>(1.0), mFull);
            Duplicate(qmaxReg, quantMaxV, mFull);
            uint16_t rowIdx = 0;
            RegTensor<float> rmReg;
            __local_mem__ float* preAddr = (__ubuf__ float*)preBrcBuf_.Get<float>().GetPhyAddr();
            __local_mem__ float* denAddr = (__ubuf__ float*)denBrcBuf_.Get<float>().GetPhyAddr();
            while (rowIdx < static_cast<uint16_t>(rows)) {
                uint16_t chunk = (static_cast<uint16_t>(rows) - rowIdx < static_cast<uint16_t>(V_LENGTH))
                                     ? static_cast<uint16_t>(rows) - rowIdx
                                     : static_cast<uint16_t>(V_LENGTH);
                uint32_t sregRows = chunk;
                MaskReg mRows = UpdateMask<float>(sregRows);
                DataCopy(rmReg, sAddr + rowIdx); // row_max(V 行)
                MaskReg isSmall, isZero;
                CompareScalar<float, CMPMODE::LT>(isSmall, rmReg, SUBNORM_GUARD, mRows);
                Select(preReg, bigReg, oneReg, isSmall); // pre = row_max < guard ? 2^80 : 1.0
                DataCopy<float, StoreDist::DIST_NORM_B32>(preAddr + rowIdx, preReg, mRows);
                Mul(rmScaled, rmReg, preReg, mRows);
                Div(rmScaled, rmScaled, qmaxReg, mRows);
                CompareScalar<float, CMPMODE::EQ>(isZero, rmScaled, static_cast<float>(0.0), mRows);
                Select(denReg, oneReg, rmScaled, isZero);
                DataCopy<float, StoreDist::DIST_NORM_B32>(denAddr + rowIdx, denReg, mRows);
                rowIdx += chunk;
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(rows); ++r) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(denReg, denAddr + r);
                DataCopy<float, LoadDist::DIST_BRC_B32>(preReg, preAddr + r);
                DataCopy<float>(vReg, iAddr + r * stride);
                Mul(vReg, vReg, preReg, mN);
                Div(vReg, vReg, denReg, mN);
                if constexpr (IsSameType<T_Y, int8_t>::value) {
                    Truncate<float, RoundMode::CAST_RINT>(yTmpF, vReg, mN);
                    Cast<half, float, castTraitFp322Fp16>(yH, yTmpF, mN);
                    Cast<T_Y, half, castTraitFp162Int8>(y8, yH, mN);
                } else {
                    Cast<T_Y, float, castTraitFp322Fp8>(y8, vReg, mN);
                }
                DataCopy<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + r * baseNB8Align_, y8, mN);
            }
        }
    }

    // scale = row_max / quantMax: 逐行 BRC + 单 lane Div + FIRST_ELEMENT 存(与 legacy
    // ComputeMutlY 行尾写回逐字同构)。v23b 分块就地 Div 实测把 scale 写乱(_026 99.9% 行
    // 错、y1 却逐位正确 —— 腐烂隔离在分块写回段), 弃用一切分块掩码写回。
    __aicore__ inline void FlatScaleDivide(LocalTensor<float>& scaleLocal, uint32_t rows)
    {
        __local_mem__ float* sAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
        float quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_INT8;
        if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E4M3FN;
        } else if constexpr (IsSameType<T_Y, fp8_e5m2_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E5M2;
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_HIFP8;
        }
        __VEC_SCOPE__
        {
            MaskReg mFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg mOne = CreateMask<float, MaskPattern::VL1>();
            RegTensor<float> sReg, qReg;
            Duplicate(qReg, quantMaxV, mFull);
            for (uint16_t r = 0; r < static_cast<uint16_t>(rows); ++r) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(sReg, sAddr + r);
                Div(sReg, sReg, qReg, mOne);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(sAddr + r, sReg, mOne);
            }
        }
    }
    __aicore__ inline void ComputeYOutBatch(LocalTensor<T_X>& yLocal, LocalTensor<float>& xOutTmpLocal,
                                            LocalTensor<float>& rstdLocal, LocalTensor<T_X>& gammaLocal, uint32_t realM)
    {
        for (uint32_t curA = 0; curA < realM; ++curA) {
            LocalTensor<T_X> ySub = yLocal[curA * baseNDtypeAlign_];
            LocalTensor<float> xSub = xOutTmpLocal[curA * baseNDtypeAlign_];
            ComputeYOut<T_X, T_X>(ySub, xSub, rstdLocal, gammaLocal, curA, static_cast<uint32_t>(baseN_));
        }
    }

    // x 已在 CopyInXMutiMoveAlign 内按 A2 顺序累加完成(fp32), 此处只做窄化输出与 fp32 留存。
    __aicore__ inline void CalculateXAdd(LocalTensor<float>& xLocal1, LocalTensor<T_X>& xOutLocal,
                                         LocalTensor<float>& xOutTmpLocal, uint32_t realM)
    {
        __local_mem__ float* x1InUb = (__local_mem__ float*)xLocal1.GetPhyAddr(); // x 已是 fp32
        __local_mem__ T_X* xOutInUb = (__local_mem__ T_X*)xOutLocal.GetPhyAddr();
        __local_mem__ float* xOutTmp = (__local_mem__ float*)xOutTmpLocal.GetPhyAddr();

        uint32_t sreg = realM * baseNDtypeAlign_;
        uint16_t loopCount = (sreg + V_LENGTH - 1) / V_LENGTH;

        __VEC_SCOPE__
        {
            RegTensor<float> xSum;
            MaskReg pregLoop;
            for (uint16_t i = 0; i < loopCount; ++i) {
                uint32_t offset = i * V_LENGTH;
                pregLoop = UpdateMask<float>(sreg);
                LoadRegForDtype<float>(x1InUb, xSum, pregLoop, offset); // x fp32 直接 load
                StoreRegForDtype<T_X>(xOutInUb, xSum, pregLoop, offset);
                DataCopy<float, StoreDist::DIST_NORM_B32>(xOutTmp + offset, xSum, pregLoop);
            }
        }
    }

    template <typename T_XPF32, typename T_GAMMA, typename T_SMOOTHSCALE = float, bool HAS_SMOOTH_SCALE = true,
              bool HAS_BETA = false, typename T_YB8>
    __aicore__ inline void ComputeMutlScale(LocalTensor<float>& scaleLocal, LocalTensor<T_XPF32>& xLocal,
                                            LocalTensor<float>& rstdLocal, LocalTensor<T_GAMMA>& gammaLocal,
                                            LocalTensor<T_GAMMA>& betaLocal,
                                            LocalTensor<T_SMOOTHSCALE>& smoothScaleLocal, LocalTensor<float>& yTmpLocal,
                                            uint32_t calCount, uint32_t realM, uint64_t baseN, uint64_t baseNDtypeAlign)
    {
        uint16_t repeatTimes = (uint16_t)CeilDivision(calCount, V_LENGTH);
        uint16_t curAloops = static_cast<uint16_t>(realM);
        __local_mem__ T_XPF32* xAddr = (__ubuf__ T_XPF32*)xLocal.GetPhyAddr();
        __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaAddr = (__ubuf__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* betaAddr;
        if constexpr (HAS_BETA) {
            betaAddr = (__ubuf__ T_GAMMA*)betaLocal.GetPhyAddr();
        }
        __local_mem__ T_SMOOTHSCALE* smoothScaleAddr;
        if constexpr (HAS_SMOOTH_SCALE) {
            smoothScaleAddr = (__ubuf__ T_SMOOTHSCALE*)smoothScaleLocal.GetPhyAddr();
        }
        __local_mem__ float* scaleAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
        __local_mem__ float* yTmpAddr = (__ubuf__ float*)yTmpLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            // VF0. Calc scale
            RegTensor<float> rstdReg, scaleReg;
            RegTensor<float> xRegFp32, yRegFp32, gammaRegFp32, betaRegFp32, smoothScaleRegFp32;
            MaskReg maskRegFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg maskReg;

            for (uint16_t curA = 0; curA < curAloops; curA++) {
                Duplicate(scaleReg, static_cast<float>(-INFINITY), maskRegFull); // Abs before reducemax, scaleReg >= 0
                DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + static_cast<uint32_t>(curA));
                uint32_t sregElewiseNum = calCount;
                for (uint16_t idx = 0; idx < (uint16_t)repeatTimes; idx++) {
                    maskReg = UpdateMask<float>(sregElewiseNum);
                    NormCommon::LoadCastRegVF(xRegFp32, xAddr + curA * baseNDtypeAlign, idx, maskReg);
                    NormCommon::LoadCastRegVF(gammaRegFp32, gammaAddr, idx, maskReg);
                    if constexpr (HAS_BETA) {
                        NormCommon::LoadCastRegVF(betaRegFp32, betaAddr, idx, maskReg);
                    }
                    if constexpr (HAS_SMOOTH_SCALE) {
                        NormCommon::LoadCastRegVF(smoothScaleRegFp32, smoothScaleAddr, idx, maskReg);
                    }
                    Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
                    Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
                    if constexpr (HAS_BETA) {
                        Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
                    }
                    if constexpr (HAS_SMOOTH_SCALE) {
                        // 物化 inp = y*smooth_scale(与 A2 的 ScaleTensor 同形态)。不走"只存 y、
                        // 由 ComputeMutlY 合成 k=(ss*qmax)/row_max"的尺度不变写法: k 是该写法
                        // 自造的中间量, row_max 落次正规区而 ss 为正常量级时会越过 fp32 上限
                        // 变 inf, 输出整体饱和(实测 ss~0.5、row_max~2e-38 -> k~3.2e39)。
                        // inp/scale 恒不溢出(|inp| <= row_max), 次正规分母的 DAZ 由 pre 同乘化解。
                        Mul(yRegFp32, xRegFp32, smoothScaleRegFp32, maskReg);
                        DataCopy<float>(yTmpAddr + curA * baseNB32Align_ + idx * V_LENGTH, yRegFp32, maskReg);
                        Abs(yRegFp32, yRegFp32, maskReg);               // VF abs is zeroing mode
                        // 累加必须用全掩码: Reg 掩码运算是 ZEROING 合并模式, 掩码外的目的 lane
                        // 会被【清零】而非保留。尾轮掩码只剩 N%64 条时, 用 maskReg 会把累加器
                        // lane[tail,64) 全清掉, row_max 退化成"只看下标 ≡0 (mod 64) 的元素"
                        // (_027 dump 实证 250/250 行命中点都是 64 的倍数, scale 偏小至 0.29 倍,
                        //  |y1|=127 饱和点 263→15484)。Abs 已把掩码外 lane 置 0, 而 |inp|>=0,
                        // 故全掩码取 max 不会引入伪最大值 —— 与 common.h ComputeReduceMax 同形。
                        Max(scaleReg, scaleReg, yRegFp32, maskRegFull);
                    } else {
                        DataCopy<float>(yTmpAddr + curA * baseNB32Align_ + idx * V_LENGTH, xRegFp32, maskReg);
                        Abs(yRegFp32, xRegFp32, maskReg);               // VF abs is zeroing mode
                        Max(scaleReg, scaleReg, yRegFp32, maskRegFull); // 同上: 全掩码累加
                    }
                }
                // 规约前必须用 UpdateMask 把元素计数器重新装满 64: vcmax 在 counter 模式下
                // 按硬件元素计数器决定规约宽度, 传入的 MaskReg 不起作用(实测: 把这里的
                // maskReg 换成 CreateMask<ALL> 产出逐字节不变)。内层循环最后一轮已把计数器
                // 耗到 N%64, N=705 时只剩 1 → 规约只覆盖 lane0, row_max 退化成"只看下标
                // ≡0 (mod 64) 的 12 个元素"(_027 dump 实证: 250/250 行的 row_max 命中点
                // 都是 64 的整数倍), scale 偏小至 0.29 倍 → |y1|=127 饱和点 263→15484。
                // 仅 N≤64 或 N%64==0 时计数器余量恰好等于有效 lane 数, 故此前未暴露。
                ReduceMax(scaleReg, scaleReg, maskRegFull);
                // 存入 UB 的是 row_max(正规数)而非 row_max/127(可能次正规)。
                // 矢量单元对次正规做 DAZ, 次正规值一旦落 UB, 重新加载时即被刷成 0,
                // 导致后续 Div 退化为除零、量化输出饱和。量化真实除数 scale=max/127
                // 在 ComputeMutlY 内由 max 还原后写回, GM 输出语义不变。
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + curA, scaleReg, maskRegOne);
            }
        }
    }

    template <typename T_YB8>
    __aicore__ inline void ComputeMutlY(LocalTensor<T_YB8>& yLocal, LocalTensor<float>& scaleLocal,
                                        LocalTensor<float>& yTmpLocal, uint32_t calCount, uint32_t realM)
    {
        uint16_t repeatTimes = (uint16_t)CeilDivision(calCount, V_LENGTH);
        uint16_t curAloops = static_cast<uint16_t>(realM);

        __local_mem__ T_YB8* yAddr = (__ubuf__ T_YB8*)yLocal.GetPhyAddr();
        __local_mem__ float* scaleAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
        __local_mem__ float* yTmpAddr = (__ubuf__ float*)yTmpLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            // VF1. Calc y
            RegTensor<float> yRegFp32, yRegFp32Tmp, scaleReg;
            RegTensor<half> yRegFp16;
            RegTensor<T_YB8> yReg;
            MaskReg maskReg;
            // row_max 落 fp32 次正规区时, 矢量 Div 的分母会被 DAZ 当 0 -> 商 inf -> 输出整体饱和。
            // 用 PRE_SCALE(2 的幂, 精确)把分子分母**同时**搬正: (inp*PRE)/((row_max*PRE)/qmax)。
            // 分子恒不溢出 —— |inp| <= row_max, 故与分母同界。
            constexpr float SUBNORM_GUARD = 1.0e-30f;
            constexpr float PRE_SCALE = 1208925819614629174706176.0f; // 2^80
            float quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_INT8;
            if constexpr (IsSameType<T_YB8, fp8_e4m3fn_t>::value) {
                quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E4M3FN;
            } else if constexpr (IsSameType<T_YB8, fp8_e5m2_t>::value) {
                quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E5M2;
            } else if constexpr (IsSameType<T_YB8, hifloat8_t>::value) {
                quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_HIFP8;
            }
            RegTensor<float> preReg, rmScaled, denReg, bigReg, oneReg, qmaxReg;
            MaskReg maskRegAll = CreateMask<float, MaskPattern::ALL>();
            MaskReg maskRegOneY = CreateMask<float, MaskPattern::VL1>();
            Duplicate(bigReg, PRE_SCALE, maskRegAll);
            Duplicate(oneReg, static_cast<float>(1.0), maskRegAll);
            Duplicate(qmaxReg, quantMaxV, maskRegAll);
            for (uint16_t curA = 0; curA < curAloops; curA++) {
                uint32_t sregElewiseNum = calCount;
                DataCopy<float, LoadDist::DIST_BRC_B32>(scaleReg, scaleAddr + curA); // 此处为 row_max
                MaskReg isSmall;
                CompareScalar<float, CMPMODE::LT>(isSmall, scaleReg, SUBNORM_GUARD, maskRegAll);
                Select(preReg, bigReg, oneReg, isSmall); // isSmall 真取 PRE_SCALE, 否则 1.0
                Mul(rmScaled, scaleReg, preReg, maskRegAll);
                // 分母 = (row_max*PRE)/qmax = scale*PRE
                Div(rmScaled, rmScaled, qmaxReg, maskRegAll);
                // 次正规 scale 的舍入语义(与 PrepQuantRowScalarMicroN 同款, 详见该处注释):
                // 规格用 fl32(row_max/127) 作除数, 次正规区网格为 2^-149; PRE_SCALE 域内为 2^-69。
                {
                    constexpr float GRID_UP = 590295810358705651712.0f;       // 2^69
                    constexpr float GRID_DN = 1.6940658945086007e-21f;        // 2^-69
                    constexpr float SUBNORM_DEN_LIM = 1.4210854715202004e-14f; // 2^-46 = 2^-126*2^80
                    MaskReg isSubDen;
                    CompareScalar<float, CMPMODE::LT>(isSubDen, rmScaled, SUBNORM_DEN_LIM, maskRegAll);
                    And(isSubDen, isSubDen, isSmall, maskRegAll);
                    RegTensor<float> gridReg;
                    Muls(gridReg, rmScaled, GRID_UP, maskRegAll);
                    Truncate<float, RoundMode::CAST_RINT>(gridReg, gridReg, maskRegAll);
                    Muls(gridReg, gridReg, GRID_DN, maskRegAll);
                    Select(rmScaled, gridReg, rmScaled, isSubDen);
                }
                // 零守卫判据必须是"整行 inp 恒为 0"(row_max==0), 不是"den==0": row_max>0 但 scale
                // 被次正规网格舍成 0 时, 规格是 inp/0=±inf -> 饱和到 ±127/-128(_335 实证 11531
                // 行 dev=0 而 golden=-128); row_max==0 时规格是 0/0=NaN -> int8 取 0, 仍用 den=1。
                MaskReg isZeroRow;
                CompareScalar<float, CMPMODE::EQ>(isZeroRow, scaleReg, static_cast<float>(0.0), maskRegAll);
                Select(denReg, oneReg, rmScaled, isZeroRow);
                for (uint16_t idx = 0; idx < (uint16_t)repeatTimes; idx++) {
                    maskReg = UpdateMask<float>(sregElewiseNum);
                    DataCopy<float>(yRegFp32, yTmpAddr + curA * baseNB32Align_ + idx * V_LENGTH);
                    Mul(yRegFp32, yRegFp32, preReg, maskReg);
                    Div(yRegFp32, yRegFp32, denReg, maskReg);
                    if constexpr (IsSameType<T_YB8, int8_t>::value) {
                        Truncate<float, RoundMode::CAST_RINT>(yRegFp32Tmp, yRegFp32, maskReg);
                        Cast<half, float, castTraitFp322Fp16>(yRegFp16, yRegFp32Tmp, maskReg);
                        Cast<T_YB8, half, castTraitFp162Int8>(yReg, yRegFp16, maskReg);
                    } else if constexpr (IsSameType<T_YB8, fp8_e4m3fn_t>::value ||
                                         IsSameType<T_YB8, fp8_e5m2_t>::value) {
                        Cast<T_YB8, float, castTraitFp322Fp8>(yReg, yRegFp32, maskReg);
                    } else if constexpr (IsSameType<T_YB8, hifloat8_t>::value) {
                        Cast<T_YB8, float, castTraitFp322Hifp8>(yReg, yRegFp32, maskReg);
                    }
                    DataCopy<T_YB8, StoreDist::DIST_PACK4_B32>(yAddr + curA * baseNB8Align_ + idx * V_LENGTH, yReg,
                                                               maskReg);
                }
                // 还原真实 scale = row_max/quantMax 写回 UB。取 Div 形态 —— 与上面的分母同一个值,
                // 也与算法公式 scale = row_max(abs(inp))/127 字面一致。
                Div(scaleReg, scaleReg, qmaxReg, maskRegOneY);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + curA, scaleReg, maskRegOneY);
            }
        }
    }

    // ---- 微 N(baseN<=V_LENGTH)专用三件套 ----
    // 动机: 逐行链每行发射一条全宽向量指令, N=2 时 64 条 lane 只有 2 条有效, 实测 _026
    // vec 发射占 95%(420/441us)。这里把"行标量"运算从逐行搬到一次 64 行, 元素级运算仍逐行。
    // 指令序与 legacy 逐行版逐字对应(同输入同次序), 故逐位等价, 不触动精度判据。

    // rstd(本地版, 替代 NormCommon::ComputeRstdNewtonRaphson): 指令序与库版逐字相同,
    // 只多了巨 var 的 2 的幂预缩放 —— 库版算式为 r = 1/var; y = sqrt(r), 中间量 1/var 在
    // var > ~8.5e37 时落入 fp32 次正规区被向量单元 DAZ 冲成 0 -> rstd = 0 -> y 整行为 0,
    // 而 rstd = 1/sqrt(var) 本身完全可表示(_520 实证: var=1.53e38 正解 8.08e-20, 设备给 0;
    // 428 条错行的 var 全部落在 [8.6e37, 1.69e38], 恰是 1/var 次正规的窗口)。
    // 做法: var' = var*2^-60 后调同一个 Reg 级函数, 再把结果乘回 2^-30(两次缩放都是 2 的幂,
    // 精确无额外舍入)。未超限的行走 Select 原值并乘 1.0, 逐位与库版一致。
    __aicore__ inline void ComputeRstdPerf(LocalTensor<float>& ssLocal, LocalTensor<float>& rstdLocal, uint32_t rows)
    {
        constexpr float HUGE_VAR_LIM = 8.5e37f;
        constexpr float DN60 = 8.673617379884035e-19f; // 2^-60
        constexpr float DN30 = 9.313225746154785e-10f; // 2^-30
        __local_mem__ float* src = (__ubuf__ float*)ssLocal.GetPhyAddr();
        __local_mem__ float* dst = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        uint16_t loopCount = static_cast<uint16_t>((rows + V_LENGTH - 1) / V_LENGTH);
        uint32_t sregRows = rows;
        float avg = avgFactor_;
        float eps = epsilon_;

        __VEC_SCOPE__
        {
            RegTensor<float> var, rstd, varScaled, corrReg, oneReg, dn30Reg;
            MaskReg mAll = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregLoop, isHuge;
            Duplicate(oneReg, static_cast<float>(1.0), mAll);
            Duplicate(dn30Reg, DN30, mAll);
            for (uint16_t i = 0; i < loopCount; ++i) {
                pregLoop = UpdateMask<float>(sregRows);
                DataCopy<float>(var, src + i * V_LENGTH);
                Muls(var, var, avg, pregLoop);
                Adds(var, var, eps, pregLoop);
                CompareScalar<float, CMPMODE::GT>(isHuge, var, HUGE_VAR_LIM, mAll);
                Select(corrReg, dn30Reg, oneReg, isHuge);
                Muls(varScaled, var, DN60, mAll);
                Select(var, varScaled, var, isHuge);
                NormCommon::ComputeRstdNewtonRaphsonReg<true>(var, rstd, pregLoop, static_cast<float>(0.0));
                Mul(rstd, rstd, corrReg, pregLoop);
                DataCopy<float>(dst + i * V_LENGTH, rstd, pregLoop);
            }
        }
    }

    // 行标量链批量化: row_max -> (preBrc, denBrc) + scaleLocal 原地换成最终 scale。
    // 对应 legacy ComputeMutlY 内每行那 9 条(BRC/Compare×2/Select×2/Mul/Div×2/存)。
    template <typename T_YB8>
    __aicore__ inline void PrepQuantRowScalarMicroN(LocalTensor<float>& scaleLocal, LocalTensor<float>& preLocal,
                                                    LocalTensor<float>& denLocal, uint32_t realM)
    {
        constexpr float SUBNORM_GUARD = 1.0e-30f;
        constexpr float PRE_SCALE = 1208925819614629174706176.0f; // 2^80
        float quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_INT8;
        if constexpr (IsSameType<T_YB8, fp8_e4m3fn_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E4M3FN;
        } else if constexpr (IsSameType<T_YB8, fp8_e5m2_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_FP8E5M2;
        } else if constexpr (IsSameType<T_YB8, hifloat8_t>::value) {
            quantMaxV = static_cast<float>(1.0) / DIV_FACTOR_HIFP8;
        }
        __local_mem__ float* scaleAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
        __local_mem__ float* preAddr = (__ubuf__ float*)preLocal.GetPhyAddr();
        __local_mem__ float* denAddr = (__ubuf__ float*)denLocal.GetPhyAddr();
        uint16_t loopCount = static_cast<uint16_t>((realM + V_LENGTH - 1) / V_LENGTH);
        uint32_t sregRows = realM;

        __VEC_SCOPE__
        {
            RegTensor<float> rmReg, preReg, denReg, rmScaled, bigReg, oneReg, qmaxReg;
            MaskReg maskRegAll = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregLoop;
            Duplicate(bigReg, PRE_SCALE, maskRegAll);
            Duplicate(oneReg, static_cast<float>(1.0), maskRegAll);
            Duplicate(qmaxReg, quantMaxV, maskRegAll);
            for (uint16_t i = 0; i < loopCount; ++i) {
                pregLoop = UpdateMask<float>(sregRows);
                DataCopy<float>(rmReg, scaleAddr + i * V_LENGTH); // row_max(逐行紧排)
                MaskReg isSmall;
                CompareScalar<float, CMPMODE::LT>(isSmall, rmReg, SUBNORM_GUARD, maskRegAll);
                Select(preReg, bigReg, oneReg, isSmall);
                Mul(rmScaled, rmReg, preReg, maskRegAll);
                Div(rmScaled, rmScaled, qmaxReg, maskRegAll);
                // 真 scale 落 fp32 次正规区时, 规格(golden: scale=fl32(row_max/127), 再 inp/scale)
                // 会把 scale 舍到次正规网格 2^-149 的整数倍 —— 次正规只剩 1~3 位有效精度。
                // 本内核用 PRE_SCALE 把分子分母同搬正规域(防 DAZ 除零), 结果精度"过高", 反而
                // 与规格不符(_276 实证: 设备 y1=90 / golden=79, 复算证实 golden==fl32 舍入版 100%)。
                // 故此处把 den 量化到同一网格: pre=2^80 域内网格为 2^-149*2^80 = 2^-69。
                // 仅在"pre 已施加(row_max<SUBNORM_GUARD) 且 den < 2^-126*2^80 = 2^-46"时生效,
                // 正规 scale 不受影响(Div 本身已是正确舍入, 且 2 的幂缩放无双舍入)。
                {
                    constexpr float GRID_UP = 590295810358705651712.0f;    // 2^69
                    constexpr float GRID_DN = 1.6940658945086007e-21f;     // 2^-69
                    constexpr float SUBNORM_DEN_LIM = 1.4210854715202004e-14f; // 2^-46
                    MaskReg isSubDen;
                    CompareScalar<float, CMPMODE::LT>(isSubDen, rmScaled, SUBNORM_DEN_LIM, maskRegAll);
                    And(isSubDen, isSubDen, isSmall, maskRegAll); // 仅 pre=2^80 的行
                    RegTensor<float> gridReg;
                    Muls(gridReg, rmScaled, GRID_UP, maskRegAll);
                    Truncate<float, RoundMode::CAST_RINT>(gridReg, gridReg, maskRegAll);
                    Muls(gridReg, gridReg, GRID_DN, maskRegAll);
                    Select(rmScaled, gridReg, rmScaled, isSubDen);
                }
                // 零守卫判据必须是"整行 inp 恒为 0"(row_max==0), 不是"den==0": row_max>0 但 scale
                // 被次正规网格舍成 0 时, 规格是 inp/0=±inf -> 饱和到 ±127/-128(_335 实证 11531
                // 行 dev=0 而 golden=-128); row_max==0 时规格是 0/0=NaN -> int8 取 0, 仍用 den=1。
                MaskReg isZeroRow;
                CompareScalar<float, CMPMODE::EQ>(isZeroRow, rmReg, static_cast<float>(0.0), maskRegAll);
                Select(denReg, oneReg, rmScaled, isZeroRow);
                DataCopy<float>(preAddr + i * V_LENGTH, preReg, pregLoop);
                DataCopy<float>(denAddr + i * V_LENGTH, denReg, pregLoop);
                Div(rmReg, rmReg, qmaxReg, maskRegAll); // 最终 scale = row_max/qmax
                DataCopy<float>(scaleAddr + i * V_LENGTH, rmReg, pregLoop);
            }
        }
    }

    // 微 N 逐行量化: 行标量已批量算好, 每行只剩元素级 7 条 + 2 条 BRC。
    template <typename T_YB8>
    __aicore__ inline void ComputeMutlYMicroN(LocalTensor<T_YB8>& yLocal, LocalTensor<float>& preLocal,
                                              LocalTensor<float>& denLocal, LocalTensor<float>& yTmpLocal,
                                              uint32_t calCount, uint32_t realM)
    {
        __local_mem__ T_YB8* yAddr = (__ubuf__ T_YB8*)yLocal.GetPhyAddr();
        __local_mem__ float* preAddr = (__ubuf__ float*)preLocal.GetPhyAddr();
        __local_mem__ float* denAddr = (__ubuf__ float*)denLocal.GetPhyAddr();
        __local_mem__ float* yTmpAddr = (__ubuf__ float*)yTmpLocal.GetPhyAddr();
        uint16_t rowLoops = static_cast<uint16_t>(realM);

        __VEC_SCOPE__
        {
            RegTensor<float> yRegFp32, yRegFp32Tmp, preReg, denReg;
            RegTensor<half> yRegFp16;
            RegTensor<T_YB8> yReg;
            MaskReg maskReg;
            for (uint16_t curA = 0; curA < rowLoops; curA++) {
                uint32_t sregElewiseNum = calCount;
                maskReg = UpdateMask<float>(sregElewiseNum);
                DataCopy<float, LoadDist::DIST_BRC_B32>(preReg, preAddr + curA);
                DataCopy<float, LoadDist::DIST_BRC_B32>(denReg, denAddr + curA);
                DataCopy<float>(yRegFp32, yTmpAddr + curA * baseNB32Align_);
                Mul(yRegFp32, yRegFp32, preReg, maskReg);
                Div(yRegFp32, yRegFp32, denReg, maskReg);
                if constexpr (IsSameType<T_YB8, int8_t>::value) {
                    Truncate<float, RoundMode::CAST_RINT>(yRegFp32Tmp, yRegFp32, maskReg);
                    Cast<half, float, castTraitFp322Fp16>(yRegFp16, yRegFp32Tmp, maskReg);
                    Cast<T_YB8, half, castTraitFp162Int8>(yReg, yRegFp16, maskReg);
                } else if constexpr (IsSameType<T_YB8, fp8_e4m3fn_t>::value ||
                                     IsSameType<T_YB8, fp8_e5m2_t>::value) {
                    Cast<T_YB8, float, castTraitFp322Fp8>(yReg, yRegFp32, maskReg);
                } else if constexpr (IsSameType<T_YB8, hifloat8_t>::value) {
                    Cast<T_YB8, float, castTraitFp322Hifp8>(yReg, yRegFp32, maskReg);
                }
                DataCopy<T_YB8, StoreDist::DIST_PACK4_B32>(yAddr + curA * baseNB8Align_, yReg, maskReg);
            }
        }
    }

    // 微 N 的 scale 计算: γ/β/ss 三个参数在行间恒定, 提到行循环外只载一次;
    // repeatTimes==1 时 Duplicate(-INF)+Max 的跨段累积是冗余的, 直接 ReduceMax(同一组 N 个值, 取值相同)。
    // WRITE_Y=true 时顺手把 y(RmsNorm 结果, 量化前)写出 —— y 与 scale 两条链本来都要算
    // x*rstd*gamma, legacy 各算一遍(ComputeYOut + ComputeMutlScale)。合并后只算一次,
    // 存 y 的位置在 beta 相加之前, 与 ComputeYOut 的语义完全一致(逐位同值)。
    template <typename T_XPF32, typename T_GAMMA, typename T_SMOOTHSCALE = float, bool HAS_SMOOTH_SCALE = true,
              bool HAS_BETA = false, bool WRITE_Y = false, typename T_YB8>
    __aicore__ inline void ComputeMutlScaleMicroN(LocalTensor<float>& scaleLocal, LocalTensor<T_XPF32>& xLocal,
                                                  LocalTensor<float>& rstdLocal, LocalTensor<T_GAMMA>& gammaLocal,
                                                  LocalTensor<T_GAMMA>& betaLocal,
                                                  LocalTensor<T_SMOOTHSCALE>& smoothScaleLocal,
                                                  LocalTensor<float>& yTmpLocal, uint32_t calCount, uint32_t realM,
                                                  uint64_t baseN, uint64_t baseNDtypeAlign,
                                                  LocalTensor<T_GAMMA>& yRmsLocal)
    {
        __local_mem__ T_XPF32* xAddr = (__ubuf__ T_XPF32*)xLocal.GetPhyAddr();
        __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaAddr = (__ubuf__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* betaAddr;
        if constexpr (HAS_BETA) {
            betaAddr = (__ubuf__ T_GAMMA*)betaLocal.GetPhyAddr();
        }
        __local_mem__ T_SMOOTHSCALE* smoothScaleAddr;
        if constexpr (HAS_SMOOTH_SCALE) {
            smoothScaleAddr = (__ubuf__ T_SMOOTHSCALE*)smoothScaleLocal.GetPhyAddr();
        }
        __local_mem__ float* scaleAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
        __local_mem__ float* yTmpAddr = (__ubuf__ float*)yTmpLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* yRmsAddr;
        if constexpr (WRITE_Y) {
            yRmsAddr = (__ubuf__ T_GAMMA*)yRmsLocal.GetPhyAddr();
        }
        uint16_t rowLoops = static_cast<uint16_t>(realM);
        uint32_t sregHoist = calCount;

        __VEC_SCOPE__
        {
            RegTensor<float> rstdReg, scaleReg;
            RegTensor<float> xRegFp32, yRegFp32, gammaRegFp32, betaRegFp32, smoothScaleRegFp32;
            MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg maskReg = UpdateMask<float>(sregHoist);
            // 行间恒定参数: 提到行循环外(legacy 版每行重载+重 cast)
            NormCommon::LoadCastRegVF(gammaRegFp32, gammaAddr, 0, maskReg);
            if constexpr (HAS_BETA) {
                NormCommon::LoadCastRegVF(betaRegFp32, betaAddr, 0, maskReg);
            }
            if constexpr (HAS_SMOOTH_SCALE) {
                NormCommon::LoadCastRegVF(smoothScaleRegFp32, smoothScaleAddr, 0, maskReg);
            }
            for (uint16_t curA = 0; curA < rowLoops; curA++) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + static_cast<uint32_t>(curA));
                NormCommon::LoadCastRegVF(xRegFp32, xAddr + curA * baseNDtypeAlign, 0, maskReg);
                Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
                Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
                if constexpr (WRITE_Y) {
                    // 与 ComputeYOut 同一位置(beta 之前)、同一值 -> 逐位一致
                    StoreRegForDtype<T_GAMMA>(yRmsAddr, xRegFp32, maskReg,
                                              static_cast<uint32_t>(curA * baseNDtypeAlign));
                }
                if constexpr (HAS_BETA) {
                    Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
                }
                if constexpr (HAS_SMOOTH_SCALE) {
                    Mul(yRegFp32, xRegFp32, smoothScaleRegFp32, maskReg);
                    DataCopy<float>(yTmpAddr + curA * baseNB32Align_, yRegFp32, maskReg);
                    Abs(yRegFp32, yRegFp32, maskReg);
                } else {
                    DataCopy<float>(yTmpAddr + curA * baseNB32Align_, xRegFp32, maskReg);
                    Abs(yRegFp32, xRegFp32, maskReg);
                }
                ReduceMax(scaleReg, yRegFp32, maskReg);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + curA, scaleReg, maskRegOne);
            }
        }
    }

    template <bool WRITE_Y, typename T_GAMMA, typename T_SMOOTHSCALE, typename T_YB8>
    __aicore__ inline void DispatchMutlScaleMicroN(LocalTensor<float>& scaleLocal, LocalTensor<float>& xLocal,
                                                   LocalTensor<float>& rstdLocal, LocalTensor<T_GAMMA>& gammaLocal,
                                                   LocalTensor<T_GAMMA>& betaLocal,
                                                   LocalTensor<T_SMOOTHSCALE>& smoothScaleLocal,
                                                   LocalTensor<float>& yTmpLocal, uint32_t calCount, uint32_t realM,
                                                   uint64_t baseN, uint64_t baseNDtypeAlign, bool hasSmoothScale,
                                                   bool hasBeta, LocalTensor<T_GAMMA>& yRmsLocal)
    {
        if (hasSmoothScale) {
            if (hasBeta) {
                ComputeMutlScaleMicroN<float, T_GAMMA, T_SMOOTHSCALE, true, true, WRITE_Y, T_YB8>(
                    scaleLocal, xLocal, rstdLocal, gammaLocal, betaLocal, smoothScaleLocal, yTmpLocal, calCount, realM,
                    baseN, baseNDtypeAlign, yRmsLocal);
            } else {
                ComputeMutlScaleMicroN<float, T_GAMMA, T_SMOOTHSCALE, true, false, WRITE_Y, T_YB8>(
                    scaleLocal, xLocal, rstdLocal, gammaLocal, betaLocal, smoothScaleLocal, yTmpLocal, calCount, realM,
                    baseN, baseNDtypeAlign, yRmsLocal);
            }
        } else {
            if (hasBeta) {
                ComputeMutlScaleMicroN<float, T_GAMMA, T_SMOOTHSCALE, false, true, WRITE_Y, T_YB8>(
                    scaleLocal, xLocal, rstdLocal, gammaLocal, betaLocal, smoothScaleLocal, yTmpLocal, calCount, realM,
                    baseN, baseNDtypeAlign, yRmsLocal);
            } else {
                ComputeMutlScaleMicroN<float, T_GAMMA, T_SMOOTHSCALE, false, false, WRITE_Y, T_YB8>(
                    scaleLocal, xLocal, rstdLocal, gammaLocal, betaLocal, smoothScaleLocal, yTmpLocal, calCount, realM,
                    baseN, baseNDtypeAlign, yRmsLocal);
            }
        }
    }

    template <typename T_GAMMA, typename T_SMOOTHSCALE, typename T_YB8>
    __aicore__ inline void DispatchMutlScale(LocalTensor<float>& scaleLocal, LocalTensor<float>& xLocal,
                                             LocalTensor<float>& rstdLocal, LocalTensor<T_GAMMA>& gammaLocal,
                                             LocalTensor<T_GAMMA>& betaLocal,
                                             LocalTensor<T_SMOOTHSCALE>& smoothScaleLocal,
                                             LocalTensor<float>& yTmpLocal, uint32_t calCount, uint32_t realM,
                                             uint64_t baseN, uint64_t baseNDtypeAlign, bool hasSmoothScale,
                                             bool hasBeta)
    {
        if (hasSmoothScale) {
            if (hasBeta) {
                ComputeMutlScale<float, T_GAMMA, T_SMOOTHSCALE, true, true, T_YB8>(
                    scaleLocal, xLocal, rstdLocal, gammaLocal, betaLocal, smoothScaleLocal, yTmpLocal, calCount, realM,
                    baseN, baseNDtypeAlign);
            } else {
                ComputeMutlScale<float, T_GAMMA, T_SMOOTHSCALE, true, false, T_YB8>(
                    scaleLocal, xLocal, rstdLocal, gammaLocal, betaLocal, smoothScaleLocal, yTmpLocal, calCount, realM,
                    baseN, baseNDtypeAlign);
            }
        } else {
            if (hasBeta) {
                ComputeMutlScale<float, T_GAMMA, T_SMOOTHSCALE, false, true, T_YB8>(
                    scaleLocal, xLocal, rstdLocal, gammaLocal, betaLocal, smoothScaleLocal, yTmpLocal, calCount, realM,
                    baseN, baseNDtypeAlign);
            } else {
                ComputeMutlScale<float, T_GAMMA, T_SMOOTHSCALE, false, false, T_YB8>(
                    scaleLocal, xLocal, rstdLocal, gammaLocal, betaLocal, smoothScaleLocal, yTmpLocal, calCount, realM,
                    baseN, baseNDtypeAlign);
            }
        }
    }

private:
    TPipe* pipe_ = nullptr;
    // GM Buffer
    static constexpr uint32_t MAX_X1_NUM = 5; // x1 TensorList 最大长度(0~4 个 Add → 1~5 个 tensor)
    GlobalTensor<T_X> x1GmList_[MAX_X1_NUM];  // multi-add:x1 列表各 tensor
    GlobalTensor<T_X> x2Gm_;
    GlobalTensor<T_X> gammaGm_;
    GlobalTensor<T_X> betaGm_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_; // 增:y 输出(RmsNorm 结果)
    GlobalTensor<T_SMOOTH_SCALE> smoothScale1Gm_;
    GlobalTensor<T_SMOOTH_SCALE> smoothScale2Gm_;
    GlobalTensor<T_Y> y1Gm_;
    GlobalTensor<T_Y> y2Gm_;
    GlobalTensor<float> scale1Gm_;
    GlobalTensor<float> scale2Gm_;
    // UB Buffer
    TQue<QuePosition::VECIN, 1> inQueueX1_;
    TQue<QuePosition::VECIN, 1> inQueueX2_;
    TQue<QuePosition::VECIN, 1> inQueueGamma_;
    TQue<QuePosition::VECIN, 1> inQueueBeta_;
    TQue<QuePosition::VECIN, 1> inQueueSmoothScale1_;
    TQue<QuePosition::VECIN, 1> inQueueSmoothScale2_;
    TQue<QuePosition::VECOUT, 1> outQueueY1_;
    TQue<QuePosition::VECOUT, 1> outQueueY2_;
    TQue<QuePosition::VECOUT, 1> outQueueY_; // 增:y(RmsNorm 结果)输出
    TQue<QuePosition::VECOUT, 1> outQueueX_;
    TQue<QuePosition::VECOUT, 1> outQueueScale1_;
    TQue<QuePosition::VECOUT, 1> outQueueScale2_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> y1TmpBuf_;
    TBuf<TPosition::VECCALC> tileScratchBuf_; // γ/ss 平铺构建暂存(恰一个向量寄存器宽)
    TBuf<TPosition::VECCALC> xOutTmpBuf_;
    TBuf<TPosition::VECCALC> xReduceTmpBuf_;
    TBuf<TPosition::VECCALC> xTmpBuf_;
    TBuf<TPosition::VECCALC> x1AccBuf_; // 增:multi-add Σx1 累加缓冲
    TBuf<TPosition::VECCALC> denBrcBuf_; // 增:微 N 平面路径量化分母(行批量暂存)
    TBuf<TPosition::VECCALC> preBrcBuf_; // 增:微 N 平面路径次正规守卫因子(行批量暂存)

    // Tiling data
    uint64_t numN_{0};
    uint64_t numM_{0};
    uint64_t baseM_{0};
    uint64_t baseN_{0};
    uint64_t baseNDtypeAlign_{0};
    uint64_t baseNReduceAlign_{0};
    uint64_t baseNB32Align_{0};
    uint64_t powerSplit_{0};
    uint64_t mPerCore_{0};
    uint64_t mLastCore_{0};
    float epsilon_{0};
    float avgFactor_{0};
    uint32_t x1Num_{1}; // multi-add TensorList 长度(1~5)
    bool hasSmoothScale1_{false};
    bool hasSmoothScale2_{false};
    bool hasBeta_{false};
    bool hasY2Scale2_{false};
    // Platform
    int64_t blockIdx_{0};
    int64_t blockNum_{0};
    int64_t oriOverflowMode_{0};
    uint64_t mCore_;
    uint64_t mOuterCnt_;
    uint64_t tailMOuter_;
    uint64_t baseNB8Align_;
    // Other
};
} // namespace MultiAddRmsNormDynamicQuant
#endif // MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_PERF_H_
