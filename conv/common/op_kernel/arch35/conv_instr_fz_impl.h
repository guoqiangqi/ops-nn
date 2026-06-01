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
 * \file conv_instr_fz_impl.h
 * \brief LoadBL1FZTools for FRACTAL_Z / FRACTAL_Z_C04 / FRACTAL_Z_3D weight formats
 */

#ifndef CONV_INSTR_FZ_IMPL_H
#define CONV_INSTR_FZ_IMPL_H

#include "conv_config.h"
#include "conv_util.h"

namespace ConvFunc {
using namespace AscendC;
using namespace conv;

template <class Intf>
class LoadBL1FZTools {
public:
    __aicore__ inline LoadBL1FZTools() {}

    __aicore__ inline void SetParams(Intf *self)
    {
        self_ = self;
        maxNBL1Iter_ = self->ctx.maxNBL1Iter;
        maxKBL1Iter_ = self->ctx.maxKBL1Iter;
        orgCoAlignN0 = AlignB(self_->ctx.convTilingData->convApiTiling.orgCo, BLOCK_L0_N);
        if constexpr (Intf::groupOptNZFlag) {
            self->ctx.coPerGroup =
                self->ctx.convTilingData->convApiTiling.orgCo / self->ctx.convTilingData->convApiTiling.groups;
            self->ctx.coOpt = self->ctx.coPerGroup * self->ctx.convTilingData->convApiTiling.enlarge;
            orgCoAlignN0 = AlignB(self->ctx.coOpt, BLOCK_L0_N);
        } else {
            orgCoAlignN0 = AlignB(self_->ctx.convTilingData->convApiTiling.orgCo, BLOCK_L0_N);
        }
    }

    __aicore__ inline void LoadBL1()
    {
        LoadBL1(self_->ctx.kBL1Iter, self_->ctx.nBL1Iter);
    }

    __aicore__ inline void LoadBL1(uint64_t kBL1Iter, uint64_t nBL1Iter)
    {
        if constexpr (Intf::hasNL1IterFlag) {
            self_->ctx.currentNBL1 = nBL1Iter == maxNBL1Iter_ ?
                                     self_->ctx.nBL1Tail : self_->ctx.convTilingData->convApiTiling.nBL1;
        }
        uint64_t currentKBL1 = self_->ctx.convTilingData->convApiTiling.kBL1;
        if constexpr (!Intf::c04Flag) {
            currentKBL1 = kBL1Iter == maxKBL1Iter_ ?
                          self_->ctx.kBL1AlignK0Tail : self_->ctx.convTilingData->convApiTiling.kBL1;
        }

        if constexpr (Intf::formatWeight == ConvFormat::FRACTAL_Z_3D) {
            LoadBL1FZ3D(kBL1Iter, nBL1Iter, currentKBL1);
        } else {
            LoadBL1FZLegacy(kBL1Iter, nBL1Iter, currentKBL1);
        }
    }

private:
    // FZ3D: layout is [c1, Kd, Kh, Kw, n1, n0, k0].
    // Each kBL1Iter covers numC1Groups = bL1Cin/k0 c1-groups × bL1Dk D-slices × KH*KW positions.
    // Within a single c1-group, bL1Dk * KH*KW dc1hw rows are contiguous in FZ3D memory.
    // Different c1-groups are separated by KD*KH*KW rows, so we loop over c1-groups
    // and issue one DataCopyPad per group -- matching the NCDHW bL1Dk loop pattern.
    __aicore__ inline void LoadBL1FZ3D(uint64_t kBL1Iter, uint64_t nBL1Iter, uint64_t currentKBL1)
    {
        uint64_t bL1CinLoadNum = self_->ctx.bL1CinLoadNum;
        uint64_t bL1Dk        = self_->ctx.bL1Dk;
        uint64_t bL1Cin       = self_->ctx.bL1Cin;
        uint64_t cinIdx;
        uint64_t dkIdx;
        if (bL1CinLoadNum == 1) {
            cinIdx = 0;
            dkIdx  = kBL1Iter * bL1Dk;
        } else {
            cinIdx = (kBL1Iter % bL1CinLoadNum) * bL1Cin;
            dkIdx  = (kBL1Iter / bL1CinLoadNum) * bL1Dk;
        }
        uint64_t c1Start     = cinIdx / Intf::k0;
        uint64_t numC1Groups = bL1Cin / Intf::k0;
        uint64_t khkw   = self_->ctx.convTilingData->convApiTiling.kernelHxkernelW;
        uint64_t khkwkd = self_->ctx.convTilingData->convApiTiling.kernelHxkernelWxkernelD;
        // currentBL1Dk: tail-aware bL1Dk (same tail logic as NCDHW LoadBL1Tools)
        uint64_t currentBL1Dk = (bL1CinLoadNum == 1 && kBL1Iter == maxKBL1Iter_) ?
                                 self_->ctx.bL1DkTail : bL1Dk;
        uint64_t nBL1GmBase  = nBL1Iter * self_->ctx.convTilingData->convApiTiling.nBL1 * Intf::k0;
        // One c1-group occupies currentBL1Dk*KH*KW contiguous dc1hw rows in FZ3D memory.
        uint64_t rowsPerGroup = currentBL1Dk * khkw;
        // BL1 element step per c1-group (NZ rows written = same rowsPerGroup).
        uint64_t bl1Step = rowsPerGroup * self_->ctx.convTilingData->convApiTiling.nBL1 * Intf::k0;

        DataCopyPadExtParams<typename Intf::WeightT> padParams;
        DataCopyExtParams dataCopyParams;

        for (uint64_t g = 0; g < numC1Groups; g++) {
            uint64_t c1        = c1Start + g;
            uint64_t dc1hwStart = c1 * khkwkd + dkIdx * khkw;
            uint64_t gmOffset  = dc1hwStart * orgCoAlignN0 * Intf::k0 + nBL1GmBase;
            uint64_t bl1Pos    = g * bl1Step;

            if (orgCoAlignN0 == self_->ctx.currentNBL1) {
                dataCopyParams.blockCount = 1;
                dataCopyParams.blockLen   = self_->ctx.currentNBL1 * rowsPerGroup * Intf::k0;
                dataCopyParams.srcStride  = 0;
            } else {
                dataCopyParams.blockCount = rowsPerGroup;
                dataCopyParams.blockLen   = self_->ctx.currentNBL1 * C0_SIZE;
                dataCopyParams.srcStride  = (orgCoAlignN0 - self_->ctx.currentNBL1) * C0_SIZE;
                dataCopyParams.dstStride  = self_->ctx.convTilingData->convApiTiling.nBL1 - self_->ctx.currentNBL1;
            }
            ASC_OP_LOGD("[LoadBL1FZ3D] kIter=%llu nIter=%llu g=%llu c1=%llu dkIdx=%llu "
                        "dc1hwStart=%llu gmOffset=%llu bl1Pos=%llu blockLen=%llu\n",
                        kBL1Iter, nBL1Iter, g, c1, dkIdx, dc1hwStart, gmOffset, bl1Pos,
                        dataCopyParams.blockLen);
            DataCopyPad<typename Intf::WeightT>(self_->ctx.bl1[bl1Pos], self_->ctx.bgm[gmOffset],
                                                dataCopyParams, padParams);
        }
    }

    // Legacy path for FRACTAL_Z and FRACTAL_Z_C04: simple linear stride works because
    // their kBL1 rows are contiguous in memory (no KD dimension to interleave c1 groups).
    __aicore__ inline void LoadBL1FZLegacy(uint64_t kBL1Iter, uint64_t nBL1Iter, uint64_t currentKBL1)
    {
        uint64_t bL1GmOffset = kBL1Iter * self_->ctx.convTilingData->convApiTiling.kBL1 * orgCoAlignN0;
        if constexpr (Intf::hasNL1IterFlag) {
            bL1GmOffset += nBL1Iter * self_->ctx.convTilingData->convApiTiling.nBL1 * Intf::k0;
        }
        DataCopyPadExtParams<typename Intf::WeightT> padParams;
        DataCopyExtParams dataCopyParams;
        if (orgCoAlignN0 == self_->ctx.currentNBL1) {
            dataCopyParams.blockCount = 1;
            dataCopyParams.blockLen = self_->ctx.currentNBL1 * currentKBL1 * Intf::sizeOfWeight;
            dataCopyParams.srcStride = 0;
            ASC_OP_LOGD("[LoadBL1FZ] kIter=%llu nIter=%llu maxK=%llu maxN=%llu orgCoAlignN0=%u "
                        "bL1GmOffset=%llu currentKBL1=%llu kBL1AlignK0Tail=%llu currentNBL1=%llu "
                        "blockCount=1 blockLen=%llu srcStride=0\n",
                        kBL1Iter, nBL1Iter, maxKBL1Iter_, maxNBL1Iter_, orgCoAlignN0,
                        bL1GmOffset, currentKBL1, self_->ctx.kBL1AlignK0Tail, self_->ctx.currentNBL1,
                        dataCopyParams.blockLen);
        } else {
            dataCopyParams.blockCount = CeilDiv(currentKBL1, Intf::k0);
            dataCopyParams.blockLen = self_->ctx.currentNBL1 * C0_SIZE;
            dataCopyParams.srcStride = (orgCoAlignN0 - self_->ctx.currentNBL1) * C0_SIZE;
            dataCopyParams.dstStride = self_->ctx.convTilingData->convApiTiling.nBL1 - self_->ctx.currentNBL1;
            ASC_OP_LOGD("[LoadBL1FZ] kIter=%llu nIter=%llu maxK=%llu maxN=%llu orgCoAlignN0=%u "
                        "bL1GmOffset=%llu currentKBL1=%llu kBL1AlignK0Tail=%llu currentNBL1=%llu "
                        "blockCount=%u blockLen=%llu srcStride=%llu dstStride=%llu\n",
                        kBL1Iter, nBL1Iter, maxKBL1Iter_, maxNBL1Iter_, orgCoAlignN0,
                        bL1GmOffset, currentKBL1, self_->ctx.kBL1AlignK0Tail, self_->ctx.currentNBL1,
                        dataCopyParams.blockCount, dataCopyParams.blockLen,
                        dataCopyParams.srcStride, dataCopyParams.dstStride);
        }
        DataCopyPad<typename Intf::WeightT>(self_->ctx.bl1, self_->ctx.bgm[bL1GmOffset], dataCopyParams, padParams);
    }

    Intf *self_ = nullptr;
    uint64_t maxNBL1Iter_ = UINT64_MAX;
    uint64_t maxKBL1Iter_ = UINT64_MAX;
    uint32_t orgCoAlignN0 = 0;
};

} // namespace ConvFunc

#endif // CONV_INSTR_FZ_IMPL_H
