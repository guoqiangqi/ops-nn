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
 * \file conv2d_demo.h
 * \brief Minimal AscendC conv2d kernel: fmap/weight are fully loaded into L1 once (dn2nz),
 *        then im2col L1->L0A (LoadData3D) / L1->L0B (LoadData2D) per K tile, Mmad accumulates
 *        over K tiles, and Fixpipe moves L0C back to GM (nz2dn). Cores are bound on the batch axis.
 *        Demo shape constraints: cin == nL0(16), cout == 16, hout*wout % 16 == 0, batch <= 32.
 */

#ifndef IMPL_ASCENDC_CONV2D_DEMO_H
#define IMPL_ASCENDC_CONV2D_DEMO_H

#include "kernel_operator.h"
#include "conv2d_demo_tiling_data.h"
#include "../../common/arch35/conv_util.h"

using namespace AscendC;
const static uint64_t L0A_SIZE = 65536;
const static uint64_t L0B_SIZE = 65536;
const static uint64_t L0C_SIZE = 262144;

template<class TypeT>
static __aicore__ inline void CopyFmapIn(const TConv2DDemoTiling* conv2dApiTiling, const Conv2DDemoRunInfo* conv2dRunInfo,
                                         LocalTensor<TypeT> &al1,  GlobalTensor<TypeT> &fmapGm, uint64_t offset)
{
    Dn2NzParams intriParams;
    intriParams.dnNum = 1;
    intriParams.nValue = conv2dRunInfo->hin * conv2dRunInfo->win;
    intriParams.dValue = conv2dRunInfo->cin;
    intriParams.srcDValue = conv2dRunInfo->hin * conv2dRunInfo->win;
    intriParams.dstNzC0Stride = conv2dRunInfo->hin * conv2dRunInfo->win;
    intriParams.dstNzNStride = 1;
    DataCopy<TypeT>(al1, fmapGm[offset], intriParams);

    uint8_t padList[4];
    padList[0] = static_cast<uint8_t>(conv2dApiTiling->padLeft);
    padList[1] = static_cast<uint8_t>(conv2dApiTiling->padRight);
    padList[2] = static_cast<uint8_t>(conv2dApiTiling->padTop);
    padList[3] = static_cast<uint8_t>(conv2dApiTiling->padBottom);
    Load3DSetPaddingCal(0);
    Load3DSetFMatrixCal(conv2dRunInfo->hin, conv2dRunInfo->win, padList);

    LoadDataRepeatParamWithStride repeatParams = {0, 1, 0, static_cast<uint16_t>(conv2dApiTiling->hoL0 / 16)};
    SetLoadDataRepeatWithStride(repeatParams);
}

template<class TypeT>
static __aicore__ inline void CopyWeightIn(const TConv2DDemoTiling* conv2dApiTiling, const Conv2DDemoRunInfo* conv2dRunInfo,
    LocalTensor<TypeT> &bl1, GlobalTensor<TypeT> &filterGm)
{
    Dn2NzParams intriParams2;
    intriParams2.dnNum = conv2dRunInfo->cout;
    intriParams2.nValue = conv2dRunInfo->kh * conv2dRunInfo->kw;
    intriParams2.dValue = conv2dRunInfo->cin;
    intriParams2.srcDnMatrixStride = conv2dRunInfo->kh * conv2dRunInfo->kw * conv2dRunInfo->cin;
    intriParams2.srcDValue = conv2dRunInfo->kh * conv2dRunInfo->kw;
    intriParams2.dstNzC0Stride = conv2dRunInfo->kh * conv2dRunInfo->kw * conv2dRunInfo->cout;
    intriParams2.dstNzNStride = conv2dRunInfo->cout;
    intriParams2.dstNzMatrixStride = 32 / sizeof(TypeT);
    DataCopy<TypeT>(bl1, filterGm, intriParams2);
}

template<class FmapTypeT, class WeightTypeT>
static __aicore__ inline void Compute(const TConv2DDemoTiling* conv2dApiTiling, const Conv2DDemoRunInfo* conv2dRunInfo,
    LocalTensor<FmapTypeT> &al1, LocalTensor<FmapTypeT> &al0, LocalTensor<WeightTypeT> &bl1, LocalTensor<WeightTypeT> &bl0,
        LocalTensor<float> &cl0, uint64_t iterK, bool ifFirst, bool ifTail, event_t &eventID)
{
    // 3. load fmap to al0
    WaitFlag<HardEvent::M_MTE1>(eventID);
    uint64_t posK = iterK * conv2dApiTiling->kL0;
    LoadData3DParamsV2<FmapTypeT> loadData3Dv2Params;
    // the data is fully loaded into L1, so this is the channel size in the origin shape.
    loadData3Dv2Params.channelSize = conv2dRunInfo->cin;
    loadData3Dv2Params.strideW = conv2dApiTiling->strideW;
    loadData3Dv2Params.strideH = conv2dApiTiling->strideH;
    loadData3Dv2Params.filterW = conv2dRunInfo->kw;
    loadData3Dv2Params.filterH = conv2dRunInfo->kh;
    loadData3Dv2Params.dilationFilterW = conv2dApiTiling->dilationW;
    loadData3Dv2Params.dilationFilterH = conv2dApiTiling->dilationH;
    // mExtension is the m tile size (hoL0 = hout*wout), kExtension is the k tile size (kL0).
    loadData3Dv2Params.mExtension = conv2dApiTiling->hoL0;
    loadData3Dv2Params.mStartPt = 0;
    loadData3Dv2Params.kExtension = conv2dApiTiling->kL0;
    loadData3Dv2Params.kStartPt = posK;
    LoadData<FmapTypeT, conv::CONV_LOAD3DV2_DEFAULT_CONFIG>(al0, al1, loadData3Dv2Params);
    // 4. load weight to bl0
    LoadData2DParamsV2 loadData2dParams;
    loadData2dParams.mStartPosition = 0;
    loadData2dParams.mStep = conv2dApiTiling->nL0 / 16;
    loadData2dParams.srcStride = conv2dApiTiling->nL0 / 16;
    loadData2dParams.dstStride = conv2dApiTiling->nL0 / 16;
    uint64_t k0 = (32 / sizeof(WeightTypeT));
    loadData2dParams.kStartPosition = posK / k0;
    loadData2dParams.kStep = conv2dApiTiling->kL0 / k0;
    LoadData<WeightTypeT>(bl0, bl1, loadData2dParams);
    SetFlag<HardEvent::MTE1_M>(eventID);
    WaitFlag<HardEvent::MTE1_M>(eventID);
    // 5. mmad, accumulate over K tiles (cmatrixInitVal only on the first tile)
    MmadParams mmadParams;
    mmadParams.m = conv2dApiTiling->hoL0;
    mmadParams.n = conv2dApiTiling->nL0;
    mmadParams.k = conv2dApiTiling->kL0;
    mmadParams.cmatrixInitVal = ifFirst;
    mmadParams.cmatrixSource = false;
    mmadParams.unitFlag = 3;
    Mmad<float, FmapTypeT, WeightTypeT>(cl0, al0, bl0, mmadParams);
    SetFlag<HardEvent::M_MTE1>(eventID);
}

template<class TypeT>
static __aicore__ inline void CopyOut(const TConv2DDemoTiling* conv2dApiTiling, const Conv2DDemoRunInfo* conv2dRunInfo,
GlobalTensor<TypeT> &outputGm, uint64_t offset, LocalTensor<float> &cl0)
{
    // arch35 uses FixpipeParamsArch3510 (the C310 struct is a legacy alias with different semantics)
    FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fixParams;
#if defined(__DAV_35_FAMILY__)
    fixParams.fixShiftVal = FIX_SHIFT_VAL_LEN_A16W16; // A16W16 fp16 mmad: unscale the fixed-point L0C result
#endif
    fixParams.nSize = conv2dApiTiling->nL0;
    fixParams.mSize = conv2dApiTiling->hoL0;
    fixParams.srcStride = conv2dApiTiling->hoL0;
    fixParams.dstStride = conv2dRunInfo->hout * conv2dRunInfo->wout;
    fixParams.params.dnNum = 1;
    fixParams.params.srcNzMatrixStride = conv2dApiTiling->nL0 * conv2dApiTiling->hoL0 / 16;
    fixParams.params.dstDnMatrixStride = conv2dRunInfo->hout * conv2dRunInfo->wout;
    fixParams.params.srcNzC0Stride = 1;
    fixParams.quantPre = QuantMode_t::F322F16;
    fixParams.unitFlag = 3;
    Fixpipe<TypeT, float, CFG_COLUMN_MAJOR>(outputGm[offset], cl0, fixParams);
}

__aicore__ inline void Conv2dDefaultTiling(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y, const Conv2DDemoTilingData* tilingData)
{
    const TConv2DDemoTiling* conv2dApiTiling = &(tilingData->conv2dApiDemoTiling);
    const Conv2DDemoRunInfo* conv2dRunInfo = &(tilingData->conv2dDemoRunInfo);

    // The current case only binds cores on the batch axis, not on the m-axis or n-axis.
    uint32_t blockIdx = get_block_idx() % 32;
    // idle cores (no batch left for them) must not touch GM
    if (blockIdx * conv2dApiTiling->singleCoreBatch >= conv2dRunInfo->batch) {
        return;
    }

    // init global tensor for store x, filter, y
    // MIX_AIC_1_2 kernels compile the body twice (AIC + AIV flavors); cube intrinsics
    // are AIC-only, so guard the compute body like the repo's conv kernels do.
    if ASCEND_IS_AIC_CONV {
    #if defined(DTYPE_X) && defined(DTYPE_FILTER) && defined(DTYPE_Y)
        using FmapT = DTYPE_X;
        using WeightT = DTYPE_FILTER;
        using OutputT = DTYPE_Y;

        GlobalTensor<FmapT> fmapGm;
        GlobalTensor<WeightT> filterGm;
        GlobalTensor<OutputT> outputGm;

        uint64_t singleCoreBatch = conv2dApiTiling->singleCoreBatch;
        uint64_t hout = conv2dRunInfo->hout;
        uint64_t wout = conv2dRunInfo->wout;
        // We need to split the batch across cores, so each core needs to calculate the offset address for the batch.
        // First, we will calculate the number of elements in the input and output for a single batch.
        uint64_t onebatchFmapSize = conv2dRunInfo->hin * conv2dRunInfo->win * conv2dRunInfo->cin;
        uint64_t onebatchOutputSize = hout * wout * conv2dRunInfo->cout;
        // Next, we calculate the offsets on the kernel, which are the offsets for fmap and output respectively.
        // As a hint, blockIdx is the index of the kernel, ranging from 0 to 31.
        fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x + blockIdx * singleCoreBatch * onebatchFmapSize * sizeof(FmapT)));
        filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(y + blockIdx * singleCoreBatch * onebatchOutputSize * sizeof(OutputT)));

        // define que for l1 l0C
        TPipe pipe;
        TQue<QuePosition::A1, 1> queueAL1; // AL1
        TQue<QuePosition::B1, 1> queueBL1; // BL1

        // define buffer for l0
        TBuf<TPosition::A2> al0Buf;
        TBuf<TPosition::B2> bl0Buf;
        TBuf<TPosition::CO1> l0cBuf;

        // define tensor for l1, l0
        LocalTensor<FmapT> al1;
        LocalTensor<WeightT> bl1;
        // In general, ping-pong streaming is enabled on L0A, so a large tensor is allocated and then divided into two parts.
        LocalTensor<FmapT> wholeAl0Tensor;
        LocalTensor<FmapT> al0;
        // In general, ping-pong streaming is enabled on L0B, so a large tensor is allocated and then divided into two parts.
        LocalTensor<WeightT> wholeBl0Tensor;
        LocalTensor<WeightT> bl0;
        // In general, ping-pong tiling is not performed on L0C. Therefore, you should apply for a large tensor and then divide it into one block.
        LocalTensor<float> wholeCl0Tensor;
        LocalTensor<float> cl0;

        // We need to allocate space for the tensors of L1, L0, and BT; this is a feature.
        uint64_t bL1SpaceSize = conv2dApiTiling->nL0 * conv2dApiTiling->kBL1;
        // amount of data transferred to Fmap on L1 in one operation
        uint64_t aL1SpaceSize = conv2dRunInfo->hin * conv2dRunInfo->win * conv2dRunInfo->cin * sizeof(FmapT);

        pipe.InitBuffer(queueAL1, 1, aL1SpaceSize);
        pipe.InitBuffer(queueBL1, 1, bL1SpaceSize * sizeof(WeightT));
        pipe.InitBuffer(al0Buf, L0A_SIZE);
        pipe.InitBuffer(bl0Buf, L0B_SIZE);
        pipe.InitBuffer(l0cBuf, L0C_SIZE);

        al0 = al0Buf.template Get<FmapT>();
        bl0 = bl0Buf.template Get<WeightT>();
        wholeCl0Tensor = l0cBuf.template Get<float>();
        cl0 = wholeCl0Tensor;

        /* both fmap and weight are loaded into L1 once, then into L0, followed by matmul, and finally out to GM */

        // 1. load fmap to al1
        al1 = queueAL1.template AllocTensor<FmapT>();
        CopyFmapIn<FmapT>(conv2dApiTiling, conv2dRunInfo, al1, fmapGm, 0);
        queueAL1.EnQue(al1);
        al1 = queueAL1.template DeQue<FmapT>();
        // 2. load weight to bl1
        bl1 = queueBL1.template AllocTensor<WeightT>();
        CopyWeightIn<WeightT>(conv2dApiTiling, conv2dRunInfo, bl1, filterGm);
        event_t eventID = static_cast<event_t>(0);
        // 2.5 iterate all K tiles (kh*kw*cin split by kL0), Mmad accumulates into L0C
        SetFlag<HardEvent::M_MTE1>(eventID); // release MTE1 before the first Compute wait
        uint64_t kTotal = conv2dRunInfo->kh * conv2dRunInfo->kw * conv2dRunInfo->cin;
        uint64_t kIters = (kTotal + conv2dApiTiling->kL0 - 1) / conv2dApiTiling->kL0;
        for (uint64_t iterK = 0; iterK < kIters; ++iterK) {
            Compute(conv2dApiTiling, conv2dRunInfo, al1, al0, bl1, bl0, cl0, iterK, iterK == 0, iterK == kIters - 1, eventID);
        }
        // After the reduction in the K direction is completed, MTE2 needs to be notified that
        // it can proceed with the next round of data transfer.
        queueAL1.FreeTensor(al1);
        queueBL1.FreeTensor(bl1);
        // 6. fixpipe
        SetFlag<HardEvent::M_FIX>(eventID);
        WaitFlag<HardEvent::M_FIX>(eventID);
        CopyOut<OutputT>(conv2dApiTiling, conv2dRunInfo, outputGm, 0, cl0);
        // 7. free event
        queueAL1.FreeAllEvent();
        queueBL1.FreeAllEvent();
        #endif
    }
}
#endif // IMPL_ASCENDC_CONV2D_DEMO_H
