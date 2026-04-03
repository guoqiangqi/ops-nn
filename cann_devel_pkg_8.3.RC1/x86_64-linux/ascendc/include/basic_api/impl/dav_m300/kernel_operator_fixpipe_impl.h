/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_operator_fixpipe_impl.h
 * \brief
 */
#ifndef ASCENDC_MODULE_OPERATOR_FIXPIPE_IMPL_H
#define ASCENDC_MODULE_OPERATOR_FIXPIPE_IMPL_H

#include "kernel_operator_set_spr_impl.h"

namespace AscendC {
/* **************************************************************************************************
 * SPR                                             *
 * ************************************************************************************************* */
template <typename T>
__aicore__ inline void SetFixPipeConfigImpl(const LocalTensor<T> &reluPre, const LocalTensor<T> &quantPre,
    bool isUnitFlag = false)
{
    uint64_t config = 0;
    config = config | ((uint64_t)reluPre.GetPhyAddr() >> 6);         // align with 64bit, FPC[7:0], ReluPreAddr
    config = config | (((uint64_t)quantPre.GetPhyAddr() >> 7) << 8); // align with 128bit, FPC[15:8], QuantPreAddr.
    config = config | (static_cast<uint64_t>(isUnitFlag) << 63);                  // FPC[63], UnitFlag.
    set_fpc(config);
}

template <typename T, bool setRelu = false>
__aicore__ inline void SetFixPipeConfigImpl(const LocalTensor<T> &preTensor, bool isUnitFlag = false)
{
    uint64_t config = 0;
    if constexpr (setRelu) {
        config = config | ((uint64_t)preTensor.GetPhyAddr() >> 6); // align with 64bit, FPC[7:0], ReluPreAddr.
    } else {
        config =
            config | (((uint64_t)preTensor.GetPhyAddr() >> 7) << 8); // align with 128bit, FPC[15:8], QuantPreAddr.
    }
    config = config | (static_cast<uint64_t>(isUnitFlag) << 63); // FPC[63], UnitFlag.
    set_fpc(config);
}

__aicore__ inline void SetFixpipeNz2ndFlagImpl(uint16_t ndNum, uint16_t srcNdStride, uint16_t dstNdStride)
{
    // ND_PARA[63:32], dst nd stride in unit of element
    // ND_PARA[31:16], src nd stride in uint of C0_SIZE
    // ND_PARA[15:0], nd number.
    uint64_t config = (static_cast<uint64_t>(dstNdStride) << 32) | (static_cast<uint64_t>(srcNdStride) << 16) |
                        (static_cast<uint64_t>(ndNum));
    set_loop3_para(config);
}

__aicore__ inline void SetFixpipePreQuantFlagImpl(uint64_t config)
{
    set_quant_pre(config);
}

/* **************************************************************************************************
 * Fixpipe                                             *
 * ************************************************************************************************* */

// tiling params
struct FixpipeTiling {
    uint16_t nIterNum = 0;
    uint16_t nSize = 0;
    bool isDb = false;
    uint16_t tailNSize = 0;
};

// fixpipe tiling calculating
__aicore__ inline FixpipeTiling GenFixpipeTiling(uint16_t n)
{
    FixpipeTiling tiling;
    // deqTensor/reluTensor in FB valid num is 256
    uint16_t maxDeqNums = 256;
    if (n <= maxDeqNums) {
        tiling.nIterNum = 1;
        tiling.nSize = n;
        tiling.isDb = false;
        tiling.tailNSize = 0;
    } else {
        tiling.isDb = true;
        uint16_t dbMaxDeqNums = maxDeqNums / 2;
        tiling.nIterNum = n / dbMaxDeqNums;
        tiling.nSize = dbMaxDeqNums;
        tiling.tailNSize = n % dbMaxDeqNums;
    }
    return tiling;
}

template <typename SrcT> struct FixpipeInfoParams {
    __aicore__ inline FixpipeInfoParams() {}

    __aicore__ inline FixpipeInfoParams(const FixpipeParams<SrcT>& intriParams, const uint8_t dstByteSize)
    {
        dstTypeSize = dstByteSize;
        srcTypeSize = B32_BYTE_SIZE;
        howo = (intriParams.burstLen * ONE_BLK_SIZE / srcTypeSize) / BLOCK_CUBE;
        roundHowo = DivCeil(howo, BLOCK_CUBE) * BLOCK_CUBE;
        fracLen = BLOCK_CUBE;
        c0 = fracLen;

        // for 310B
        // burst is defined as consective ceil(M/16) 16X16 fractals,
        // and burst length is defined as M*16*sizeof(dataType)
        n = intriParams.cburstNum * BLOCK_CUBE;
        m = howo;

        // original src_stride unit is 256 elements, it's the gap
        // new src_busrt_gap unit is C0_size, for example, src dtype is b32, gap unit is 16*4, it's the stride
        srcStride = intriParams.srcStride * BLOCK_CUBE + roundHowo;

        // original dst_stride unit is 32B, it's the gap, new dst_stride it's the stride
        // note: input burst_len is calculated by src dtype, if src dtype is different with dst dtype, need to
        // re-caculate burst_len for dst
        if (intriParams.nz2ndParams.nz2ndEn) {
            // If NZ2ND is enabled, it is the dst_D value in unit of element. Loop2_dst_stride
            dstStride = intriParams.dstStride;
            // If NZ2ND is enabled, n size could be unaligned
            ASCENDC_ASSERT((intriParams.nz2ndParams.originalNSize != 0), {
                KERNEL_LOG(KERNEL_ERROR, "If NZ2ND is enabled, originalNSize should be set.");
            });
            n = intriParams.nz2ndParams.originalNSize;
        } else {
            // If NZ2ND is disabled, it is the destination stride between the start addresses of different bursts in
            // unit of element, Loop1_dst_stride
            dstStride = (intriParams.dstStride + intriParams.burstLen * dstTypeSize / srcTypeSize) *
                ONE_BLK_SIZE / dstTypeSize;
        }

        sid = 0;
        quantPre = intriParams.quantParams.quantPre;
        reluEn = intriParams.reluEn;
        nz2ndEn = intriParams.nz2ndParams.nz2ndEn;
        ndNum = intriParams.nz2ndParams.ndNum;
        srcNdStride = intriParams.nz2ndParams.srcNdStride;
        dstNdStride = intriParams.nz2ndParams.dstNdStride;

        // quant
        if (intriParams.quantParams.quantPre == QuantMode_t::DEQF16 ||
            intriParams.quantParams.quantPre == QuantMode_t::QF322B8_PRE ||
            intriParams.quantParams.quantPre == QuantMode_t::REQ8) {
            deqScalar = intriParams.quantParams.deqScalar;
        }

        unitFlag = intriParams.unitFlag;
    }

    // basic params
    uint8_t dstTypeSize = 0;
    uint8_t srcTypeSize = 0;
    uint16_t howo = 0;
    uint16_t roundHowo = 0;
    uint8_t fracLen = 0;
    uint8_t c0 = 0;
    uint16_t n = 0;
    uint16_t m = 0;
    uint16_t srcStride = 0;
    uint32_t dstStride = 0;
    uint16_t burstLen = 0;
    uint8_t sid = 0;
    bool channelSplit = false;
    uint8_t unitFlag = 0;

    // quant param
    QuantMode_t quantPre = QuantMode_t::NoQuant;
    __cbuf__ uint64_t* cbufWorkspace;
    uint16_t deqTensorSize;
    uint64_t deqScalar = 0;
    // relu param
    bool reluEn = false;
    // nz2nd param
    bool nz2ndEn = false;
    uint16_t ndNum = 1;
    uint16_t srcNdStride = 0;
    uint16_t dstNdStride = 0;
    // fixpipe tiling
    FixpipeTiling tiling;
};

template <typename DstT, typename SrcT>
__aicore__ inline void FixpipeL0C2L1Impl(__cbuf__ DstT* dst, __cc__ SrcT* src, FixpipeInfoParams<SrcT>& fixpipeInfo)
{
    if (fixpipeInfo.nz2ndEn) {
        uint64_t ndPara = static_cast<uint64_t>(fixpipeInfo.dstNdStride) << 32; // ND_PARA[47:32]
        ndPara |= static_cast<uint64_t>(fixpipeInfo.srcNdStride) << 16;         // ND_PARA[31:16]
        ndPara |= static_cast<uint64_t>(fixpipeInfo.ndNum);                     // ND_PARA[15:0]
        SetNdParaImpl(ndPara);
    }

    /*
    make code for vector quant mode:
    1. generate tiling
    2. copy deq tensor from gm to fb0 (gm -> l1 -> fb0)
    3. code gen: move data from l0c to l1
    */
    if (fixpipeInfo.quantPre == QuantMode_t::VDEQF16 || fixpipeInfo.quantPre == QuantMode_t::VQF322B8_PRE ||
        fixpipeInfo.quantPre == QuantMode_t::VREQ8) {
        fixpipeInfo.tiling = GenFixpipeTiling(fixpipeInfo.n);
        for (uint16_t i = 0; i < fixpipeInfo.tiling.nIterNum; ++i) {
            FixpipeL0C2L1ImplN(dst, src, fixpipeInfo, fixpipeInfo.tiling.nSize, i);
        }
        // deal with the tail, it also need copy deq/relu tensor from L1 to fb0
        if (fixpipeInfo.tiling.tailNSize > 0) {
            FixpipeL0C2L1ImplN(dst, src, fixpipeInfo, fixpipeInfo.tiling.tailNSize, fixpipeInfo.tiling.nIterNum);
        }
        return;
    }
    /*
    make code for scalar quant mode:
    1. copy deq scalar float immediate
    2. code gen: move data from l0c to l1
    */
    if (fixpipeInfo.quantPre == QuantMode_t::DEQF16 || fixpipeInfo.quantPre == QuantMode_t::QF322B8_PRE ||
        fixpipeInfo.quantPre == QuantMode_t::REQ8) {
        // deq factor of uint64 bits describe: bits[31:13] is deq value of fp32,
        SetQuantPreImpl(fixpipeInfo.deqScalar);
    }
    PipeBarrier<PIPE_FIX>();
    // LOC -> L1
    FixpipeL0cToL1(dst, src, fixpipeInfo, fixpipeInfo.n);
}

template <typename DstT, typename SrcT>
__aicore__ inline void FixpipeL0C2GMImpl(__gm__ DstT* dst, __cc__ SrcT* src, FixpipeInfoParams<SrcT>& fixpipeInfo)
{
    if (fixpipeInfo.nz2ndEn) {
        uint64_t ndPara = static_cast<uint64_t>(fixpipeInfo.dstNdStride) << 32; // ND_PARA[47:32]
        ndPara |= static_cast<uint64_t>(fixpipeInfo.srcNdStride) << 16;         // ND_PARA[31:16]
        ndPara |= static_cast<uint64_t>(fixpipeInfo.ndNum);                     // ND_PARA[15:0]
        SetNdParaImpl(ndPara);
    }
    /*
    make code for vector quant mode:
    1. generate tiling
    2. copy deq tensor from gm to fb0 (gm -> l1 -> fb0)
    3. code gen: move data from l0c to gm
    */
    if (fixpipeInfo.quantPre == QuantMode_t::VDEQF16 || fixpipeInfo.quantPre == QuantMode_t::VQF322B8_PRE ||
        fixpipeInfo.quantPre == QuantMode_t::VREQ8) {
        fixpipeInfo.tiling = GenFixpipeTiling(fixpipeInfo.n);
        for (uint16_t i = 0; i < fixpipeInfo.tiling.nIterNum; ++i) {
            FixpipeL0C2GMImplN(dst, src, fixpipeInfo, fixpipeInfo.tiling.nSize, i);
        }
        // deal with the tail, it also need copy deq/relu tensor from L1 to fb0
        if (fixpipeInfo.tiling.tailNSize > 0) {
            FixpipeL0C2GMImplN(dst, src, fixpipeInfo, fixpipeInfo.tiling.tailNSize, fixpipeInfo.tiling.nIterNum);
        }
        return;
    }

    /*
    make code for scalar quant mode:
    1. copy deq scalar float immediate
    2. code gen: move data from l0c to gm
    */
    if (fixpipeInfo.quantPre == QuantMode_t::DEQF16 || fixpipeInfo.quantPre == QuantMode_t::QF322B8_PRE ||
        fixpipeInfo.quantPre == QuantMode_t::REQ8) {
        SetQuantPreImpl(fixpipeInfo.deqScalar);
    }
    PipeBarrier<PIPE_FIX>();
    // LOC -> GM
    FixpipeL0cToOut(dst, src, fixpipeInfo, fixpipeInfo.n);
}

template <typename DstT, typename SrcT>
__aicore__ inline void FixpipeL0C2UBImpl(__ubuf__ DstT* dst, __cc__ SrcT* src, FixpipeInfoParams<SrcT>& fixpipeInfo)
{
    if (fixpipeInfo.nz2ndEn) {
        uint64_t ndPara = static_cast<uint64_t>(fixpipeInfo.dstNdStride) << 32; // ND_PARA[47:32]
        ndPara |= static_cast<uint64_t>(fixpipeInfo.srcNdStride) << 16;         // ND_PARA[31:16]
        ndPara |= static_cast<uint64_t>(fixpipeInfo.ndNum);                     // ND_PARA[15:0]
        SetNdParaImpl(ndPara);
    }

    /*
    make code for vector quant mode:
    1. generate tiling
    2. copy deq tensor from gm to fb0 (gm -> l1 -> fb0)
    3. code gen: move data from l0c to gm
    */
    if (fixpipeInfo.quantPre == QuantMode_t::VDEQF16 || fixpipeInfo.quantPre == QuantMode_t::VQF322B8_PRE ||
        fixpipeInfo.quantPre == QuantMode_t::VREQ8) {
        fixpipeInfo.tiling = GenFixpipeTiling(fixpipeInfo.n);
        for (uint16_t i = 0; i < fixpipeInfo.tiling.nIterNum; ++i) {
            FixpipeL0C2UBImplN(dst, src, fixpipeInfo, fixpipeInfo.tiling.nSize, i);
        }
        // deal with the tail, it also need copy deq/relu tensor from L1 to fb0
        if (fixpipeInfo.tiling.tailNSize > 0) {
            FixpipeL0C2UBImplN(dst, src, fixpipeInfo, fixpipeInfo.tiling.tailNSize, fixpipeInfo.tiling.nIterNum);
        }
        return;
    }

    /*
    make code for scalar quant mode:
    1. copy deq scalar float immediate
    2. code gen: move data from l0c to gm
    */
    if (fixpipeInfo.quantPre == QuantMode_t::DEQF16 || fixpipeInfo.quantPre == QuantMode_t::QF322B8_PRE ||
        fixpipeInfo.quantPre == QuantMode_t::REQ8) {
        SetQuantPreImpl(fixpipeInfo.deqScalar);
    }
    pipe_barrier(PIPE_FIX);
    // LOC -> UB
    FixpipeL0cToUb(dst, src, fixpipeInfo, fixpipeInfo.n);
}

template <typename DstT, typename SrcT>
__aicore__ inline void FixpipeL0C2L1ImplN(__cbuf__ DstT* dst, __cc__ SrcT* src,
    const FixpipeInfoParams<SrcT>& fixpipeInfo, uint16_t calNSize, uint16_t nIterIndex)
{
    // mov deq tensor from L1 to FB
    CopyDeqTensorToFbuf(fixpipeInfo, calNSize, nIterIndex);
    PipeBarrier<PIPE_FIX>();
    // L0C->L1
    FixpipeL0cToL1(dst, src, fixpipeInfo, calNSize, nIterIndex);
}

template <typename DstT, typename SrcT>
__aicore__ inline void FixpipeL0C2GMImplN(__gm__ DstT* dst, __cc__ SrcT* src,
    const FixpipeInfoParams<SrcT>& fixpipeInfo, uint16_t calNSize, uint16_t nIterIndex)
{
    // mov deq tensor from L1 to FB
    CopyDeqTensorToFbuf(fixpipeInfo, calNSize, nIterIndex);
    PipeBarrier<PIPE_FIX>();
    // L0C->GM
    FixpipeL0cToOut(dst, src, fixpipeInfo, calNSize, nIterIndex);
}

template <typename DstT, typename SrcT>
__aicore__ inline void FixpipeL0C2UBImplN(__ubuf__ DstT* dst, __cc__ SrcT* src,
    const FixpipeInfoParams<SrcT>& fixpipeInfo, uint16_t calNSize, uint16_t nIterIndex)
{
    // mov deq tensor from L1 to FB
    CopyDeqTensorToFbuf(fixpipeInfo, calNSize, nIterIndex);
    PipeBarrier<PIPE_FIX>();
    // L0C->UB
    FixpipeL0cToUb(dst, src, fixpipeInfo, calNSize, nIterIndex);
}

// contains loop info and cal n size for each loop
// move data L0C->L1
template <typename DstT, typename SrcT>
__aicore__ inline void FixpipeL0cToL1(__cbuf__ DstT* dst, __cc__ SrcT* src,
    const FixpipeInfoParams<SrcT>& fixpipeInfo, uint16_t calNSize, uint16_t nIterIndex = 0)
{
    uint16_t cburstNum = fixpipeInfo.tiling.nSize / 16;
    uint32_t srcOffset = cburstNum * nIterIndex * fixpipeInfo.srcStride * fixpipeInfo.c0;
    uint32_t dstOffset = 0;
    if (fixpipeInfo.nz2ndEn) {
        dstOffset = nIterIndex * fixpipeInfo.tiling.nSize;
    } else {
        dstOffset = cburstNum * nIterIndex * fixpipeInfo.dstStride * 32 / sizeof(DstT);
    }

    // LOC -> L1 only n direction need tiling, m no need tiling
    // 310b soc, dst_stride in unit of 32B, input dst_stride in unit of 32B.
    switch (fixpipeInfo.quantPre) {
        case QuantMode_t::NoQuant:
            return copy_matrix_cc_to_cbuf((__cbuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::NoQuant, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::F322F16:
            return copy_matrix_cc_to_cbuf((__cbuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::F322F16, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::F322BF16:
            return copy_matrix_cc_to_cbuf((__cbuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::F322BF16, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::DEQF16:
            return copy_matrix_cc_to_cbuf((__cbuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::DEQF16, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::VDEQF16:
            return copy_matrix_cc_to_cbuf((__cbuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::VDEQF16, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::QF322B8_PRE:
            return copy_matrix_cc_to_cbuf((__cbuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::QF322B8_PRE, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::VQF322B8_PRE:
            return copy_matrix_cc_to_cbuf((__cbuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::VQF322B8_PRE, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::REQ8:
            return copy_matrix_cc_to_cbuf((__cbuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::REQ8, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::VREQ8:
            return copy_matrix_cc_to_cbuf((__cbuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::VREQ8, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        default:
            ASCENDC_ASSERT(false, {
                KERNEL_LOG(KERNEL_ERROR, "Instruction fixpipe doesn't support with the input quantize mode");
            });
    }
}

template <typename SrcT>
__aicore__ inline uint64_t GetGMLen(const FixpipeInfoParams<SrcT>& fixpipeInfo,
                                    const uint16_t& calNSize, const uint16_t& dstEleSize)
{
    constexpr uint16_t dstStrideUnit = 32;
    constexpr uint16_t fractalNsize = 16;
    uint64_t cburstNum = calNSize / fractalNsize;
    uint64_t gmLen = (cburstNum - 1) * fixpipeInfo.dstStride * dstStrideUnit +
                     fixpipeInfo.m * fractalNsize * dstEleSize;
    if (fixpipeInfo.nz2ndEn) {
        // dstStride is dst_D
        gmLen = (static_cast<uint64_t>(fixpipeInfo.ndNum) - 1) * dstEleSize * fixpipeInfo.dstNdStride +
                (fixpipeInfo.m - 1) * fixpipeInfo.dstStride * dstEleSize +
                cburstNum * fractalNsize * dstEleSize;
    }
    return gmLen;
}

// contains loop info and cal n size for each loop
// move data L0C->GM
template <typename DstT, typename SrcT>
__aicore__ inline void FixpipeL0cToOut(__gm__ DstT* dst, __cc__ SrcT* src,
    const FixpipeInfoParams<SrcT>& fixpipeInfo, uint16_t calNSize, uint16_t nIterIndex = 0)
{
    uint16_t cburstNum = fixpipeInfo.tiling.nSize / 16;
    uint32_t srcOffset = cburstNum * nIterIndex * fixpipeInfo.srcStride * fixpipeInfo.c0;
    uint32_t dstOffset = 0;
    if (fixpipeInfo.nz2ndEn) {
        dstOffset = nIterIndex * fixpipeInfo.tiling.nSize;
    } else {
        dstOffset = cburstNum * nIterIndex * fixpipeInfo.dstStride * 32 / sizeof(DstT);
    }
    // LOC -> GM only n direction need tiling, m no need tiling
    // 310b soc, dst_stride in unit of 32B, input dst_stride in unit of 32B.
    switch (fixpipeInfo.quantPre) {
        case QuantMode_t::NoQuant:
            return copy_matrix_cc_to_gm((__gm__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::NoQuant, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::F322F16:
            return copy_matrix_cc_to_gm((__gm__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::F322F16, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::F322BF16:
            return copy_matrix_cc_to_gm((__gm__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::F322BF16, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::DEQF16:
            return copy_matrix_cc_to_gm((__gm__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::DEQF16, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::VDEQF16:
            return copy_matrix_cc_to_gm((__gm__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::VDEQF16, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::QF322B8_PRE:
            return copy_matrix_cc_to_gm((__gm__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::QF322B8_PRE, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::VQF322B8_PRE:
            return copy_matrix_cc_to_gm((__gm__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::VQF322B8_PRE, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::REQ8:
            return copy_matrix_cc_to_gm((__gm__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::REQ8, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::VREQ8:
            return copy_matrix_cc_to_gm((__gm__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::VREQ8, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        default:
            ASCENDC_ASSERT(false, {
                KERNEL_LOG(KERNEL_ERROR, "Instruction fixpipe doesn't support with the input quantize mode");
            });
    }
}

// contains loop info and cal n size for each loop
// move data L0C->UB
template <typename DstT, typename SrcT>
__aicore__ inline void FixpipeL0cToUb(__ubuf__ DstT* dst, __cc__ SrcT* src,
    const FixpipeInfoParams<SrcT>& fixpipeInfo, uint16_t calNSize, uint16_t nIterIndex = 0)
{
    uint16_t cburstNum = fixpipeInfo.tiling.nSize / 16;
    uint32_t srcOffset = cburstNum * nIterIndex * fixpipeInfo.srcStride * fixpipeInfo.c0;
    uint32_t dstOffset = 0;
    if (fixpipeInfo.nz2ndEn) {
        dstOffset = nIterIndex * fixpipeInfo.tiling.nSize;
    } else {
        dstOffset = cburstNum * nIterIndex * fixpipeInfo.dstStride * 32 / sizeof(DstT);
    }
    // LOC -> GM only n direction need tiling, m no need tiling
    // 310b soc, dst_stride in unit of 32B, input dst_stride in unit of 32B.
    switch (fixpipeInfo.quantPre) {
        case QuantMode_t::NoQuant:
            return copy_matrix_cc_to_ub((__ubuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::NoQuant, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::F322F16:
            return copy_matrix_cc_to_ub((__ubuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::F322F16, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::F322BF16:
            return copy_matrix_cc_to_ub((__ubuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::F322BF16, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::DEQF16:
            return copy_matrix_cc_to_ub((__ubuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::DEQF16, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::VDEQF16:
            return copy_matrix_cc_to_ub((__ubuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::VDEQF16, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::QF322B8_PRE:
            return copy_matrix_cc_to_ub((__ubuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::QF322B8_PRE, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::VQF322B8_PRE:
            return copy_matrix_cc_to_ub((__ubuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::VQF322B8_PRE, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::REQ8:
            return copy_matrix_cc_to_ub((__ubuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::REQ8, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        case QuantMode_t::VREQ8:
            return copy_matrix_cc_to_ub((__ubuf__ DstT*)(dst + dstOffset), (__cc__ SrcT*)(src + srcOffset),
                fixpipeInfo.sid, calNSize, fixpipeInfo.m, fixpipeInfo.dstStride, fixpipeInfo.srcStride,
                0, fixpipeInfo.unitFlag, QuantMode_t::VREQ8, static_cast<uint8_t>(fixpipeInfo.reluEn),
                fixpipeInfo.channelSplit, fixpipeInfo.nz2ndEn, false);
        default:
            ASCENDC_ASSERT(false, {
                KERNEL_LOG(KERNEL_ERROR, "Instruction fixpipe doesn't support with the input quantize mode");
            });
    }
}

template <typename SrcT>
__aicore__ inline void CopyDeqTensorToFbuf(const FixpipeInfoParams<SrcT>& fixpipeInfo, uint16_t calNSize,
    uint16_t nIterIndex)
{
    uint16_t deqDataSize = DivCeil(calNSize * sizeof(uint64_t), 128) * 128;
    __fbuf__ uint64_t* deqTensorTempBuf =
        AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, deqDataSize / sizeof(uint64_t));
    uint32_t deqValueOffset = nIterIndex * fixpipeInfo.tiling.nSize;
    // L1 -> FB
    uint16_t fbufBurstLen = deqDataSize / 128; // copy from cbuf to fbuf, burst_len unit is 128Bytes
    copy_cbuf_to_fbuf(deqTensorTempBuf, fixpipeInfo.cbufWorkspace + deqValueOffset, 1, fbufBurstLen, 0, 0);
    // FPC of fixpipe buffer for Quant_PRE is FPC[15:8], unit is 128Bytes
    uint64_t deqTensorAddr = ((uint64_t)deqTensorTempBuf >> static_cast<uint64_t>(7)) << 8;
    set_fpc(deqTensorAddr);
    AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(deqTensorTempBuf);
}
// L0C->L1
template <typename DstT, typename SrcT, typename ParamT = PrimT<SrcT>,
    typename std::enable_if<IsSameType<PrimT<SrcT>, ParamT>::value, bool>::type = true>
__aicore__ inline void Fixpipe(const LocalTensor<DstT>& dstLocal, const LocalTensor<SrcT>& srcLocal,
    const FixpipeParams<ParamT>& intriParams)
{
    FixpipeInfoParams<PrimT<SrcT>> fixpipeInfo(intriParams, sizeof(PrimT<DstT>));
    const Hardware dstHWPos = GetPhyType((TPosition)dstLocal.GetPosition());
    if (dstHWPos == Hardware::UB) {
        FixpipeL0C2UBImpl((__ubuf__ PrimT<DstT>*)dstLocal.GetPhyAddr(),
            (__cc__ PrimT<SrcT>*)srcLocal.GetPhyAddr(), fixpipeInfo);
    } else {
        FixpipeL0C2L1Impl((__cbuf__ PrimT<DstT>*)dstLocal.GetPhyAddr(),
            (__cc__ PrimT<SrcT>*)srcLocal.GetPhyAddr(), fixpipeInfo);
    }
}
// L0C->L1 deq tensor quant
template <typename DstT, typename SrcT, typename BufT, typename ParamT = PrimT<SrcT>,
    typename std::enable_if<IsSameType<PrimT<SrcT>, ParamT>::value, bool>::type = true>
__aicore__ inline void Fixpipe(const LocalTensor<DstT>& dstLocal, const LocalTensor<SrcT>& srcLocal,
    const LocalTensor<BufT>& cbufWorkspace, const FixpipeParams<ParamT>& intriParams)
{
    FixpipeInfoParams<PrimT<SrcT>> fixpipeInfo(intriParams, sizeof(PrimT<DstT>));
    fixpipeInfo.cbufWorkspace = (__cbuf__ uint64_t*)cbufWorkspace.GetPhyAddr();
    const Hardware dstHWPos = GetPhyType((TPosition)dstLocal.GetPosition());
    if (dstHWPos == Hardware::UB) {
        FixpipeL0C2UBImpl((__ubuf__ PrimT<DstT>*)dstLocal.GetPhyAddr(),
            (__cc__ PrimT<SrcT>*)srcLocal.GetPhyAddr(), fixpipeInfo);
    } else {
        FixpipeL0C2L1Impl((__cbuf__ PrimT<DstT>*)dstLocal.GetPhyAddr(),
            (__cc__ PrimT<SrcT>*)srcLocal.GetPhyAddr(), fixpipeInfo);
    }
}

// L0C->GM
template <typename DstT, typename SrcT, typename ParamT = PrimT<SrcT>,
    typename std::enable_if<IsSameType<PrimT<SrcT>, ParamT>::value, bool>::type = true>
__aicore__ inline void Fixpipe(const GlobalTensor<DstT>& dstGlobal, const LocalTensor<SrcT>& srcLocal,
    const FixpipeParams<ParamT>& intriParams)
{
#ifdef ASCENDC_CPU_DEBUG
    bool isUsedProcessLock = false;
    if (g_isAtomic == true) {
        ProcessLock::GetProcessLock()->Write();
        isUsedProcessLock = true;
    }
#endif // ASCENDC_CPU_DEBUG
    FixpipeInfoParams<PrimT<SrcT>> fixpipeInfo(intriParams, sizeof(PrimT<DstT>));

    FixpipeL0C2GMImpl((__gm__ PrimT<DstT>*)dstGlobal.GetPhyAddr(),
        (__cc__ PrimT<SrcT>*)srcLocal.GetPhyAddr(), fixpipeInfo);
#ifdef ASCENDC_CPU_DEBUG
    if (isUsedProcessLock == true) {
        isUsedProcessLock = false;
        ProcessLock::GetProcessLock()->Unlock();
    }
#endif // ASCENDC_CPU_DEBUG
}

// L0C->GM deq tensor quant
template <typename DstT, typename SrcT, typename BufT, typename ParamT = PrimT<SrcT>,
    typename std::enable_if<IsSameType<PrimT<SrcT>, ParamT>::value, bool>::type = true>
__aicore__ inline void Fixpipe(const GlobalTensor<DstT> &dstGlobal, const LocalTensor<SrcT> &srcLocal,
    const LocalTensor<BufT> &cbufWorkspace, const FixpipeParams<ParamT> &intriParams)
{
    FixpipeInfoParams<PrimT<SrcT>> fixpipeInfo(intriParams, sizeof(PrimT<DstT>));
    fixpipeInfo.cbufWorkspace = (__cbuf__ uint64_t *)cbufWorkspace.GetPhyAddr();
    FixpipeL0C2GMImpl(
        (__gm__ PrimT<DstT> *)dstGlobal.GetPhyAddr(), (__cc__ PrimT<SrcT> *)srcLocal.GetPhyAddr(), fixpipeInfo);
}
} // namespace AscendC
#endif // ASCENDC_MODULE_OPERATOR_FIXPIPE_IMPL_H
