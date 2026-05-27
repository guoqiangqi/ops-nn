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
 * \file median_custom.h
 * \brief Add算子Kernel实现，实现向量逐元素相加操作 z = x + y
 */
#ifndef MEDIAN_CUSTOM_H
#define MEDIAN_CUSTOM_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "median_custom_tiling_data.h"
#include "median_custom_tiling_key.h"

namespace NsMedianCustom {

using namespace AscendC;

constexpr uint32_t MP = 2048; constexpr float MNEG = -3.0e38f;

template <typename T>
class MedianCustom {
public:
    __aicore__ inline MedianCustom(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const MedianCustomTilingData* t)
    { batch_=t->batch; L_=t->redLen; mid_=t->mid; gin.SetGlobalBuffer((__gm__ T*)x); gv.SetGlobalBuffer((__gm__ T*)y); gi.SetGlobalBuffer((__gm__ int32_t*)z);
      pipe.InitBuffer(b, MP*6*sizeof(float)); pipe.InitBuffer(bin,MP*sizeof(float)); pipe.InitBuffer(bo,1024*sizeof(float)); pipe.InitBuffer(boi,1024*sizeof(int32_t)); }
    __aicore__ inline void Process()
    { LocalTensor<float> sc=b.Get<float>(); LocalTensor<int32_t> ixi=sc[MP].ReinterpretCast<int32_t>(); LocalTensor<uint32_t> ix=sc[MP].ReinterpretCast<uint32_t>();
      LocalTensor<float> pa=sc[MP*2], pb=sc[MP*4]; LocalTensor<float> vf=bo.Get<float>(); LocalTensor<int32_t> io=boi.Get<int32_t>(); LocalTensor<float> tin=bin.Get<float>();
      uint32_t bid=GetBlockIdx(),bn=GetBlockNum(); uint32_t per=(batch_+bn-1)/bn,s=bid*per,e=s+per; if(e>(uint32_t)batch_)e=batch_; if(s>=(uint32_t)batch_)return;
      uint32_t Pad=(L_<=128)?128:(L_<=512)?512:2048,gr=Pad/32,L=L_,mid=mid_;
      for(uint32_t r=s;r<e;++r){ Duplicate<float>(sc,MNEG,Pad); CreateVecIndex(ixi,(int32_t)0,Pad); PipeBarrier<PIPE_V>();
        DataCopyExtParams cp{1,L*4,0,0,0}; DataCopyPadExtParams<float> dp{false,0,0,0}; DataCopyPad(tin,gin[(uint64_t)r*L],cp,dp);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Muls<float>(sc,tin,-1.0f,L); PipeBarrier<PIPE_V>();
        for(uint32_t g=0;g<gr;g+=255){uint32_t rp=gr-g;if(rp>255)rp=255;Sort32<float>(pa[g*64],sc[g*32],ix[g*32],rp);} PipeBarrier<PIPE_V>();
        LocalTensor<float> sr=pa,ds=pb; uint32_t sg=gr,sl=32; while(sg>1){uint32_t ns=sg/4; for(uint32_t i=0;i<ns;++i){MrgSortSrcList<float> l;uint32_t o=i*4*sl*2;l.src1=sr[o];l.src2=sr[o+sl*2];l.src3=sr[o+sl*4];l.src4=sr[o+sl*6];MrgSort4Info p;for(int k=0;k<4;k++)p.elementLengths[k]=sl;p.ifExhaustedSuspension=false;p.validBit=15;p.repeatTimes=1;MrgSort<float>(ds[o],l,p);}sl*=4;sg=ns;LocalTensor<float> t=sr;sr=ds;ds=t;PipeBarrier<PIPE_V>();}
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0); uint32_t pos=mid;
        vf.SetValue(r-s,-sr[pos*2].GetValue(0)); io.SetValue(r-s,(int32_t)sr[pos*2+1].ReinterpretCast<uint32_t>().GetValue(0)); }
      uint32_t cnt=e-s; SetFlag<HardEvent::S_MTE3>(EVENT_ID0);WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
      DataCopyExtParams c1{1,cnt*4,0,0,0};DataCopyPad(gv[s],vf,c1);DataCopyExtParams c2{1,cnt*4,0,0,0};DataCopyPad(gi[s],io,c2); }
private: TPipe pipe; TBuf<TPosition::VECCALC> b,bin,bo,boi; GlobalTensor<T> gin,gv; GlobalTensor<int32_t> gi; int64_t batch_=0,L_=0,mid_=0;
};

} // namespace NsMedianCustom
#endif // MEDIAN_CUSTOM_H
