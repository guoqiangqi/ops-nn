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
 * \file conv_bp_sub_func_store_l0c_kernelsplit.h
 * \brief L0C store: quant params, fixpipe, kernel split inner/HW and interleave
 */

#ifndef CONV3D_BP_SUB_FUNC_STORE_L0C_KERNELSPLIT_H
#define CONV3D_BP_SUB_FUNC_STORE_L0C_KERNELSPLIT_H

#include "conv_bp_math_util.h"
#include "conv_bp_sync.h"
#include "../../../../inc/macro.h"

using AscendC::DivCeil;
using AscendC::Fixpipe;
using AscendC::FixpipeParamsC310;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;

namespace Convolution3DBackpropFunc {
constexpr FixpipeConfig CFG_COLUMN_MAJOR_UB = {CO2Layout::COLUMN_MAJOR, true};

template <class Intf, CO2Layout layout = CO2Layout::COLUMN_MAJOR>
__aicore__ inline void SetQuantInt32ToHalf(Intf* self, FixpipeParamsC310<layout>& fixPipeParams)
{
    if constexpr (Intf::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        if (self->ctx.tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
            fixPipeParams.quantPre = QuantMode_t::VDEQF16; // int32 -> fp16 tensor quant
        } else {
            fixPipeParams.quantPre = QuantMode_t::DEQF16; // int32 -> fp16 scalar quant
            fixPipeParams.deqScalar = self->ctx.scaleGlobal_.GetValue(0);
        }
    } else {
        fixPipeParams.quantPre = QuantMode_t::DEQF16; // int32 -> fp16 scalar quant
        fixPipeParams.deqScalar = DQ_SCALAR_QF_ONE;
    }
}

template <class Intf, CO2Layout layout = CO2Layout::COLUMN_MAJOR>
__aicore__ inline void SetQuantInt8(Intf* self, FixpipeParamsC310<layout>& fixPipeParams)
{
    if constexpr (Intf::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
        if (self->ctx.tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
            fixPipeParams.quantPre = QuantMode_t::VREQ8;
        } else {
            fixPipeParams.quantPre = QuantMode_t::REQ8;
            fixPipeParams.deqScalar = self->ctx.scaleGlobal_.GetValue(0);
        }
    } else {
        fixPipeParams.quantPre = QuantMode_t::REQ8;
        fixPipeParams.deqScalar = DQ_SCALAR_QF_ONE;
    }
}

template <class Intf, CO2Layout layout = CO2Layout::COLUMN_MAJOR>
__aicore__ inline void SetFixPipeQuantVal(Intf* self, FixpipeParamsC310<layout>& fixPipeParams)
{
#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
    if constexpr (std::is_same<typename Intf::SrcAT, half>::value && std::is_same<typename Intf::SrcBT, half>::value) {
        fixPipeParams.fixShiftVal = SHIFT_VALUE_LEN - static_cast<uint8_t>(self->ctx.tiling_->fixedShiftVal);
    }
#endif
    if constexpr (std::is_same<typename Intf::DstT, bfloat16_t>::value) {
        fixPipeParams.quantPre = QuantMode_t::F322BF16;
    } else if constexpr ((std::is_same<typename Intf::L0cT, int32_t>::value) &&
                         (std::is_same<typename Intf::DstT, half>::value)) {
        SetQuantInt32ToHalf<Intf, layout>(self, fixPipeParams);
    } else if constexpr (std::is_same<typename Intf::DstT, half>::value) {
        fixPipeParams.quantPre = QuantMode_t::F322F16;
    } else if constexpr (std::is_same<typename Intf::DstT, hifloat8_t>::value) {
        fixPipeParams.quantPre = QuantMode_t::QF322HIF8_PRE; // Half to Away Round
        fixPipeParams.deqScalar = DQ_SCALAR_ONE;
    } else if constexpr (std::is_same<typename Intf::DstT, fp8_e4m3fn_t>::value) {
        fixPipeParams.quantPre = QuantMode_t::QF322FP8_PRE;
        fixPipeParams.deqScalar = DQ_SCALAR_ONE;
    } else if constexpr (std::is_same<typename Intf::DstT, int8_t>::value) {
        SetQuantInt8<Intf, layout>(self, fixPipeParams);
    }
}

template <class Intf>
__aicore__ inline void CalcCutInWIndex(Intf* self, const uint32_t crossBlockNum)
{
    uint32_t doubleBaseUseM = self->ctx.baseUseM_ << crossBlockNum;
    uint32_t wiUsed = AlignUp(self->ctx.tiling_->wi,
                              self->ctx.tiling_->strideW); // 奇数场景当前tiling限制wi<512，对其之后不会溢出
    uint32_t mSize = self->ctx.curMIdx_ * (self->ctx.tiling_->baseM << crossBlockNum);
    uint32_t curWiPos = wiUsed - (mSize % wiUsed); // 上一轮baseM搬完后一行Wi还剩下未处理的长度
    if (curWiPos > doubleBaseUseM || curWiPos == wiUsed) {
        // 未处理的长度大于baseUseM 或 等于整行wi，即上一次搬运不涉及尾块
        // 则无需处理首块
        self->ctx.headWi_ = 0;
    } else {
        self->ctx.headWi_ = curWiPos;
    }
    uint32_t leftBaseUseM = doubleBaseUseM - self->ctx.headWi_;
    self->ctx.midHi_ = leftBaseUseM / wiUsed;
    self->ctx.tailWi_ = leftBaseUseM - self->ctx.midHi_ * wiUsed;
}

template <class Intf>
__aicore__ inline void LoadL0c2GMFixPipe(Intf* self, const int64_t srcOffset, const int64_t dstOffset,
                                         const GlobalTensor<typename Intf::DstT>& output,
                                         const LocalTensor<typename Intf::L0cT>& useC1Buf,
                                         FixpipeParamsC310<CO2Layout::COLUMN_MAJOR>& fixPipeParams)
{
    if (Intf::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT &&
        self->ctx.tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
        uint64_t scaleAddr = self->ctx.curNIdx_ * self->ctx.tiling_->baseN;
        Fixpipe<typename Intf::DstT, typename Intf::L0cT, CFG_COLUMN_MAJOR>(
            output[dstOffset], useC1Buf[srcOffset], self->ctx.scaleL1Buf_[scaleAddr], fixPipeParams);
    } else {
        Fixpipe<typename Intf::DstT, typename Intf::L0cT, CFG_COLUMN_MAJOR>(output[dstOffset], useC1Buf[srcOffset],
                                                                            fixPipeParams);
    }
}

template <class Intf>
__aicore__ inline void LoadL0c2UbFixPipe(Intf* self, const int64_t srcOffset, const int64_t dstOffset,
                                         const LocalTensor<typename Intf::DstT>& vecOutBuf,
                                         const LocalTensor<typename Intf::L0cT>& useC1Buf,
                                         FixpipeParamsC310<CO2Layout::COLUMN_MAJOR>& fixPipeParams)
{
    if (Intf::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT &&
        self->ctx.tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
        uint64_t scaleAddr = self->ctx.curNIdx_ * self->ctx.tiling_->baseN;
        Fixpipe<typename Intf::DstT, typename Intf::L0cT, CFG_COLUMN_MAJOR_UB>(
            vecOutBuf[dstOffset], useC1Buf[srcOffset], self->ctx.scaleL1Buf_[scaleAddr], fixPipeParams);
    } else {
        Fixpipe<typename Intf::DstT, typename Intf::L0cT, CFG_COLUMN_MAJOR_UB>(vecOutBuf[dstOffset],
                                                                               useC1Buf[srcOffset], fixPipeParams);
    }
}

template <class Intf>
__aicore__ inline void LoadL0c2GMForKernelSplitInner(Intf* self,
                                                     const LocalTensor<typename Intf::L0cT>& useC1Buf,
                                                     FixpipeParamsC310<CO2Layout::COLUMN_MAJOR>& fixPipeParams,
                                                     const uint32_t crossBlockNum)
{
    uint32_t align32Byte = 4; // 4: b16 需要对齐到16，2的4次方
    if constexpr (std::is_same<typename Intf::DstT, hifloat8_t>::value ||
                  std::is_same<typename Intf::DstT, fp8_e4m3fn_t>::value ||
                  std::is_same<typename Intf::DstT, int8_t>::value) {
        align32Byte = 5; // 5: b8 需要对齐到32，2的5次方
    }

    uint32_t hi = DivCeil(self->ctx.tiling_->baseM, self->ctx.splitWi_);
    uint64_t hwAlign = static_cast<uint64_t>(AlignUpByDtype(self->ctx.splitWi_, align32Byte)) * hi *
                       self->ctx.tiling_->baseN;
    uint32_t srcWi = (self->ctx.baseUseM_ < self->ctx.splitWi_) ? self->ctx.baseUseM_ : self->ctx.splitWi_;
    uint32_t realHeadWi = (self->ctx.headWi_ >> crossBlockNum);
    uint32_t realTailWi = (self->ctx.tailWi_ >> crossBlockNum);
    uint32_t alignMidWi = AlignUpByDtype(srcWi, align32Byte);
    uint64_t hwSize = AlignUpByDtype(realHeadWi, align32Byte) + static_cast<uint64_t>(self->ctx.midHi_) * alignMidWi +
                      AlignUpByDtype(realTailWi, align32Byte);
    // 将每个kernel拆分的小块L0C的结果暂存在UB上，直到有完整一个W的数据
    uint64_t wsDstOffset = hwSize * self->ctx.baseUseN_ * self->ctx.rearrangeWIndex_ +
                           GetAicBlockIdx() * (hwAlign << crossBlockNum);
    uint64_t srcOffset = 0;

    // loop2_dst_stride, element, c
    fixPipeParams.dstStride = hwSize; // dst N stride, loop2_dst_stride (unit: element)
    // fixpipe->ub 需要分首块，中间块，尾块分别对齐到16，然后再搬到ub
    if (self->ctx.headWi_ != 0) { // 需要首块
        uint32_t alignHeadWi = AlignUpByDtype(realHeadWi, align32Byte);
        fixPipeParams.params.dnNum = 1;             // not use
        fixPipeParams.params.srcNzMatrixStride = 0; // loop3_src_stride
        fixPipeParams.params.dstDnMatrixStride = 0; // loop3_dst_stride

        fixPipeParams.mSize = realHeadWi; // M: 首块的长度, 真实的headwi
        LoadL0c2GMFixPipe(self, srcOffset, wsDstOffset, self->ctx.l0cOutWorkspace_, useC1Buf, fixPipeParams);
        // BLOCK_CUBE: MMAD一次计算为16*16, fixpipe搬到ub的时候取L0c的数据应该固定c0为16，不能随数据类型变化
        srcOffset += realHeadWi << 4; // headWi_/2是一个子kernel首块w的长度
        wsDstOffset += alignHeadWi;
    }

    if (self->ctx.midHi_ != 0) {                             // 需要中间块
        fixPipeParams.params.dnNum = self->ctx.midHi_;       // 循环中间块的行数
        fixPipeParams.params.srcNzMatrixStride = srcWi;      // loop3_src_stride
        fixPipeParams.params.dstDnMatrixStride = alignMidWi; // loop3_dst_stride

        fixPipeParams.mSize = srcWi; // M: 中间块一行的长度, 真实的midwi
        LoadL0c2GMFixPipe(self, srcOffset, wsDstOffset, self->ctx.l0cOutWorkspace_, useC1Buf, fixPipeParams);
        // BLOCK_CUBE: MMAD一次计算为16*16, fixpipe搬到ub的时候取L0c的数据应该固定c0为16，不能随数据类型变化
        srcOffset += self->ctx.midHi_ * srcWi << 4; // srcWi是一个子kernel中间块w的长度
        wsDstOffset += static_cast<int64_t>(self->ctx.midHi_) * alignMidWi;
    }

    if (self->ctx.tailWi_ != 0) {                   // 需要尾块
        fixPipeParams.params.dnNum = 1;             // not use
        fixPipeParams.params.srcNzMatrixStride = 0; // loop3_src_stride
        fixPipeParams.params.dstDnMatrixStride = 0; // loop3_dst_stride

        fixPipeParams.mSize = realTailWi; // M: 尾块的长度, 真实的tailwi
        LoadL0c2GMFixPipe(self, srcOffset, wsDstOffset, self->ctx.l0cOutWorkspace_, useC1Buf, fixPipeParams);
    }
}

template <class Intf>
__aicore__ inline void LoadL0c2UbForKernelSplitInner(Intf* self,
                                                     const LocalTensor<typename Intf::L0cT>& useC1Buf,
                                                     FixpipeParamsC310<CO2Layout::COLUMN_MAJOR>& fixPipeParams,
                                                     const uint32_t crossBlockNum)
{
    self->ctx.vecOutBuf_ = self->ctx.vecBuf_.template Get<typename Intf::DstT>();
    uint32_t align32Byte = 4; // 4: b16 需要对齐到16，2的4次方
    if constexpr (std::is_same<typename Intf::DstT, hifloat8_t>::value ||
                  std::is_same<typename Intf::DstT, fp8_e4m3fn_t>::value ||
                  std::is_same<typename Intf::DstT, int8_t>::value) {
        align32Byte = 5; // 5: b8 需要对齐到32，2的5次方
    }

    uint64_t srcWi = (self->ctx.baseUseM_ < self->ctx.splitWi_) ? self->ctx.baseUseM_ : self->ctx.splitWi_;
    uint32_t realHeadWi = (self->ctx.headWi_ >> crossBlockNum);
    uint32_t realTailWi = (self->ctx.tailWi_ >> crossBlockNum);
    uint32_t alignMidWi = AlignUpByDtype(srcWi, align32Byte);
    int64_t hwSize = AlignUpByDtype(realHeadWi, align32Byte) + self->ctx.midHi_ * alignMidWi +
                     AlignUpByDtype(realTailWi, align32Byte);
    // 将每个kernel拆分的小块L0C的结果暂存在UB上，直到有完整一个W的数据
    int64_t ubDstOffset = hwSize * self->ctx.baseUseN_ * self->ctx.rearrangeWIndex_;
    int64_t srcOffset = 0;

    // loop2_dst_stride, element, c
    fixPipeParams.dstStride = hwSize; // dst N stride, loop2_dst_stride (unit: element)
    // fixpipe->ub 需要分首块，中间块，尾块分别对齐到16，然后再搬到ub
    if (self->ctx.headWi_ != 0) { // 需要首块
        uint32_t alignHeadWi = AlignUpByDtype(realHeadWi, align32Byte);
        fixPipeParams.params.dnNum = 1;             // not use
        fixPipeParams.params.srcNzMatrixStride = 0; // loop3_src_stride
        fixPipeParams.params.dstDnMatrixStride = 0; // loop3_dst_stride

        fixPipeParams.mSize = alignHeadWi; // M: 首块的长度
        LoadL0c2UbFixPipe(self, srcOffset, ubDstOffset, self->ctx.vecOutBuf_, useC1Buf, fixPipeParams);
        // BLOCK_CUBE: MMAD一次计算为16*16, fixpipe搬到ub的时候取L0c的数据应该固定c0为16，不能随数据类型变化
        srcOffset += realHeadWi << 4; // headWi_/2是一个子kernel首块w的长度
        ubDstOffset += alignHeadWi;
    }

    if (self->ctx.midHi_ != 0) {                             // 需要中间块
        fixPipeParams.params.dnNum = self->ctx.midHi_;       // 循环中间块的行数
        fixPipeParams.params.srcNzMatrixStride = srcWi;      // loop3_src_stride
        fixPipeParams.params.dstDnMatrixStride = alignMidWi; // loop3_dst_stride

        fixPipeParams.mSize = alignMidWi; // M: 中间块一行的长度
        LoadL0c2UbFixPipe(self, srcOffset, ubDstOffset, self->ctx.vecOutBuf_, useC1Buf, fixPipeParams);
        // BLOCK_CUBE: MMAD一次计算为16*16, fixpipe搬到ub的时候取L0c的数据应该固定c0为16，不能随数据类型变化
        srcOffset += self->ctx.midHi_ * srcWi << 4; // srcWi是一个子kernel中间块w的长度
        ubDstOffset += self->ctx.midHi_ * alignMidWi;
    }

    if (self->ctx.tailWi_ != 0) {                   // 需要尾块
        fixPipeParams.params.dnNum = 1;             // not use
        fixPipeParams.params.srcNzMatrixStride = 0; // loop3_src_stride
        fixPipeParams.params.dstDnMatrixStride = 0; // loop3_dst_stride

        fixPipeParams.mSize = AlignUpByDtype(realTailWi, align32Byte); // M: 尾块的长度
        LoadL0c2UbFixPipe(self, srcOffset, ubDstOffset, self->ctx.vecOutBuf_, useC1Buf, fixPipeParams);
    }
}

// kernel拆分后, 输出到Ub上进行重排
template <class Intf>
__aicore__ inline void LoadL0c2OutForKernelSplitHW(Intf* self, const LocalTensor<typename Intf::L0cT>& useC1Buf)
{
    if (GetSubBlockIdx() > 0) {
        return;
    }
    constexpr uint32_t crossBlockNum = 1; // 1: two corss blocks shift bit is 1, use to *2 and /2
    CalcCutInWIndex<Intf>(self, crossBlockNum);

    FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fixPipeParams;
    SetFixPipeQuantVal<Intf>(self, fixPipeParams);
    fixPipeParams.params.srcNzC0Stride = 1;    // src M stride, loop0_src_stride (unit: 32B)
    fixPipeParams.nSize = self->ctx.baseUseN_; // N: cin
    fixPipeParams.reluEn = self->ctx.tiling_->enRelu;
#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
    fixPipeParams.preReluMode = static_cast<ReluMode>(self->ctx.tiling_->enRelu);
#endif
    // loop1_src_stride, c0_size, cin1
    fixPipeParams.srcStride = AlignUp16(self->ctx.baseUseM_); // src N stride, loop1_src_stride (unit: 32B)
    // 由于tiling切M的时候是hi*wi一个整体对齐到32B进行切分，可能无法保证切到一个完整的wi，而ub指令又有对齐要求，所以需要分块对齐搬运
    if (self->ctx.kSUseWorkSpace_) {
        LoadL0c2GMForKernelSplitInner<Intf>(self, useC1Buf, fixPipeParams, crossBlockNum);
    } else {
        LoadL0c2UbForKernelSplitInner<Intf>(self, useC1Buf, fixPipeParams, crossBlockNum);
    }
}

template <class Intf>
__aicore__ inline void SetDataCopyPadLoopInfo(Intf* self, int64_t hwSize, const uint32_t curUseN,
                                             const uint32_t crossBlockNum)
{
    LoopModeParams loopParams;
    loopParams.loop2Size = 1; // not use loop2Size
    loopParams.loop2SrcStride = 0;
    loopParams.loop2DstStride = 0;
    loopParams.loop1Size = curUseN;
    loopParams.loop1SrcStride = (hwSize << crossBlockNum) * sizeof(typename Intf::DstT);
    loopParams.loop1DstStride = self->ctx.diHiWi_ * sizeof(typename Intf::DstT);
    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
}

template <class Intf>
__aicore__ inline void DataCopyUbToGmForKernelSplit(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                    int64_t srcOffset, int64_t dstOffset,
                                                    const uint32_t crossBlockNum)
{
    uint32_t wiUsed = AlignUp(self->ctx.tiling_->wi, self->ctx.tiling_->strideW);
    uint32_t align32Byte = 4; // 4: b16 需要对齐到16，2的4次方
    if constexpr (std::is_same<typename Intf::DstT, hifloat8_t>::value ||
                  std::is_same<typename Intf::DstT, fp8_e4m3fn_t>::value ||
                  std::is_same<typename Intf::DstT, int8_t>::value) {
        align32Byte = 5; // 5: b8 需要对齐到32，2的5次方
    }
    DataCopyExtParams ub2GmParams;
    ub2GmParams.srcStride = 0;
    if (self->ctx.headWi_ != 0) { // 需要首块
        uint32_t realHeadWi = self->ctx.headWi_;
        // 奇数场景下，首块的最后一个不搬
        if (self->ctx.rearrangeWIndex_ == 1 && (self->ctx.tiling_->wi & 0x1) == 1) {
            realHeadWi -= 1;
        }
        ub2GmParams.blockLen = realHeadWi * sizeof(typename Intf::DstT);
        ub2GmParams.blockCount = 1;
        ub2GmParams.dstStride = 0;
        DataCopyPad(output[dstOffset], self->ctx.vecOutBuf_[srcOffset], ub2GmParams);
        srcOffset += (AlignUpByDtype(self->ctx.headWi_ >> crossBlockNum, align32Byte) << crossBlockNum);
        dstOffset += (realHeadWi + self->ctx.tiling_->wi);
    }

    if (self->ctx.midHi_ != 0) { // 需要中间块
        uint32_t srcWi = (self->ctx.baseUseM_ < self->ctx.splitWi_) ? self->ctx.baseUseM_ : self->ctx.splitWi_;
        uint32_t alignWi = AlignUpByDtype(srcWi, align32Byte);
        ub2GmParams.srcStride = ((alignWi << crossBlockNum) - wiUsed) * sizeof(typename Intf::DstT) >>
                                ONE_BLK_SHIFT_SIZE; // 32Bytes one datablock
        ub2GmParams.blockLen = self->ctx.tiling_->wi * sizeof(typename Intf::DstT);
        ub2GmParams.blockCount = self->ctx.midHi_;
        ub2GmParams.dstStride = self->ctx.tiling_->wi * sizeof(typename Intf::DstT);
        DataCopyPad(output[dstOffset], self->ctx.vecOutBuf_[srcOffset], ub2GmParams);
        srcOffset += (alignWi * self->ctx.midHi_ << crossBlockNum);
        dstOffset += (self->ctx.tiling_->wi * self->ctx.midHi_ << crossBlockNum);
    }

    if (self->ctx.tailWi_ != 0) { // 需要尾块
        ub2GmParams.blockLen = self->ctx.tailWi_ * sizeof(typename Intf::DstT);
        ub2GmParams.blockCount = 1;
        ub2GmParams.dstStride = 0;
        DataCopyPad(output[dstOffset], self->ctx.vecOutBuf_[srcOffset], ub2GmParams);
    }
}

template <class Intf>
__aicore__ inline void LoadUbToGmForKernelSplit(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                const uint32_t curUseN, const int64_t hwSize,
                                                const int64_t dstNOffset, const uint32_t crossBlockNum)
{
    uint32_t wiUsed = AlignUp(self->ctx.tiling_->wi, self->ctx.tiling_->strideW);
    uint32_t mSize = self->ctx.curMIdx_ * self->ctx.tiling_->baseM << crossBlockNum;
    uint32_t hiUsed = mSize / wiUsed;
    uint32_t mUseSize = hiUsed * self->ctx.tiling_->wi + mSize - hiUsed * wiUsed;
    uint32_t curSkipMSize = (mSize / wiUsed) * self->ctx.tiling_->wi; // GM上隔行需要空开的数量
    uint64_t dstOffset = static_cast<uint64_t>(self->ctx.curNIdx_) * self->ctx.tiling_->baseN *
                             self->ctx.diHiWi_ + // cin offset
                         static_cast<uint64_t>(self->ctx.curDinIdx_) *
                             self->ctx.hiWi_ + // di offset, remove useless data
                         mUseSize +
                         curSkipMSize + // hi&wi offset
                         self->ctx.rearrangeHIndex_ * self->ctx.tiling_->wi + dstNOffset;

    SetDataCopyPadLoopInfo(self, hwSize, curUseN, crossBlockNum);
    int64_t dataLen = curUseN * hwSize;
    int64_t srcOffset = (static_cast<uint64_t>(dataLen) << crossBlockNum);
    DataCopyUbToGmForKernelSplit(self, output, srcOffset, dstOffset, crossBlockNum);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
}

template <class ReDstT>
__simd_vf__ inline void InterleaveKernelSplitNormal(__ubuf__ ReDstT* src0Ptr, __ubuf__ ReDstT* src1Ptr,
                                                    __ubuf__ ReDstT* dst0Ptr, __ubuf__ ReDstT* dst1Ptr, uint32_t vfLen,
                                                    uint32_t doubleVfLen, uint16_t repeatTimes)
{
    AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<ReDstT, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::RegTensor<ReDstT> src0;
    AscendC::Reg::RegTensor<ReDstT> src1;
    AscendC::Reg::RegTensor<ReDstT> dst0;
    AscendC::Reg::RegTensor<ReDstT> dst1;
    for (uint16_t i = 0; i < repeatTimes; i++) {
        AscendC::Reg::LoadAlign(src0, src0Ptr + i * vfLen);
        AscendC::Reg::LoadAlign(src1, src1Ptr + i * vfLen);
        // Interleave指令不支持hif8，需要伪装成uint8
        AscendC::Reg::Interleave(dst0, dst1, src0, src1);
        AscendC::Reg::StoreAlign(dst0Ptr + i * doubleVfLen, dst0, preg);
        AscendC::Reg::StoreAlign(dst1Ptr + i * doubleVfLen, dst1, preg);
    }
}

template <class ReDstT>
__simd_vf__ inline void InterleaveKernelSplit1x1(__ubuf__ ReDstT* src0Ptr, __ubuf__ ReDstT* dst0Ptr,
                                                 __ubuf__ ReDstT* dst1Ptr, uint32_t vfLen, uint32_t doubleVfLen,
                                                 uint16_t repeatTimes)
{
    AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<ReDstT, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::RegTensor<ReDstT> src0;
    AscendC::Reg::RegTensor<ReDstT> src1;
    AscendC::Reg::RegTensor<ReDstT> dst0;
    AscendC::Reg::RegTensor<ReDstT> dst1;
    ReDstT scalarValue = 0;
    for (uint16_t i = 0; i < repeatTimes; i++) {
        AscendC::Reg::LoadAlign(src0, src0Ptr + i * vfLen);
        AscendC::Reg::Duplicate(src1, scalarValue);
        AscendC::Reg::Interleave(dst0, dst1, src0, src1);
        AscendC::Reg::StoreAlign(dst0Ptr + i * doubleVfLen, dst0, preg);
        AscendC::Reg::StoreAlign(dst1Ptr + i * doubleVfLen, dst1, preg);
    }
}

template <class Intf, class ReDstT>
__aicore__ inline void InterleaveUbOutForKernelSplit(Intf* self, int64_t dataLen, const uint32_t crossBlockNum)
{
    uint32_t vfLen = platform::GetVRegSize() / sizeof(ReDstT);
    uint32_t doubleVfLen = (vfLen << crossBlockNum);
    uint16_t repeatTimes = (dataLen + vfLen - 1) / vfLen;
    uint64_t twoBlockLen = (dataLen << crossBlockNum);
    bool kernelFlag1 = (self->ctx.tiling_->wk == 1 && self->ctx.tiling_->hk == 1);
    auto src0Ptr = (__ubuf__ ReDstT*)self->ctx.vecOutBuf_[0].GetPhyAddr();
    auto src1Ptr = (__ubuf__ ReDstT*)self->ctx.vecOutBuf_[dataLen].GetPhyAddr();
    auto dst0Ptr = (__ubuf__ ReDstT*)self->ctx.vecOutBuf_[twoBlockLen].GetPhyAddr();
    auto dst1Ptr = (__ubuf__ ReDstT*)self->ctx.vecOutBuf_[twoBlockLen + vfLen].GetPhyAddr();

    // 取两个kernel拆分的切块(CHW)使用interleave进行交叉排布
    if (likely(!kernelFlag1)) {
        InterleaveKernelSplitNormal<ReDstT>(src0Ptr, src1Ptr, dst0Ptr, dst1Ptr, vfLen, doubleVfLen, repeatTimes);
    } else {
        // kernel = 1*1场景下需要对第二个Reg清零
        InterleaveKernelSplit1x1<ReDstT>(src0Ptr, dst0Ptr, dst1Ptr, vfLen, doubleVfLen, repeatTimes);
    }
}


} // namespace Convolution3DBackpropFunc

#endif
