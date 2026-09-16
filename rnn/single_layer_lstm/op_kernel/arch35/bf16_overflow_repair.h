/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/* Experimental overflow repair: fixed-round raw BF16 MMAD prepass.
 * Correctness baseline, NOT a performance-ready dispatcher. No case IDs.
 * Run after phase A's boundary and before CubeLoop initializes resident L1.
 */
#ifndef SINGLE_LAYER_LSTM_BF16_OVERFLOW_REPAIR_H
#define SINGLE_LAYER_LSTM_BF16_OVERFLOW_REPAIR_H
#include "kernel_operator.h"
#include "sync_helper.h"
#include "onchip_budget.h"
#include "overflow_guard_math.h"

namespace SingleLayerLstmOverflow {
constexpr uint32_t TILE = 16;
constexpr uint32_t LOGICAL_TILE_K = 32;
constexpr uint32_t A_UB = 0, B_UB = 512, C_UB = 1024;
constexpr uint32_t A_L1 = 0, B_L1 = 512;
constexpr uint32_t UB_BYTES = 2048, L1_BYTES = 1024;
static_assert(UB_BYTES<=SingleLayerLstmCube::CAP_UB,"repair UB budget overflow");
static_assert(L1_BYTES<=SingleLayerLstmCube::CAP_L1,"repair L1 budget overflow");
static_assert(512<=SingleLayerLstmCube::CAP_L0A && 512<=SingleLayerLstmCube::CAP_L0B,
              "repair operand L0 budget overflow");
static_assert(1024<=SingleLayerLstmCube::CAP_L0C,"repair accumulator L0 budget overflow");
constexpr AscendC::FixpipeConfig REPAIR_ROW_UB = {AscendC::CO2Layout::ROW_MAJOR, true};
template <typename T> struct IsBf16 { static constexpr bool value=false; };
template <> struct IsBf16<bfloat16_t> { static constexpr bool value=true; };

/* Explicit finite/bit-exact checks precede every float -> BF16 bit extraction.
 * A false row/column is packed with safe zeros and its result is never installed.
 * No rounded Cast, clamping, or replacement of genuine nonfinite source values.
 */
union FloatBits { float f; uint32_t u; };
__aicore__ inline uint32_t Bits(float f) { FloatBits x; x.f=f; return x.u; }
__aicore__ inline float FromBf16Bits(uint16_t v) { FloatBits x; x.u=uint32_t(v)<<16; return x.f; }
__aicore__ inline bool Finite(float f) { return (Bits(f)&0x7f800000U)!=0x7f800000U; }
__aicore__ inline bool ExactFinite(float f) { return Finite(f) && !(Bits(f)&0xffffU); }

struct Args {
    AscendC::GlobalTensor<float> x, w, bias, igates, hCache, hValid, guard;
    AscendC::GlobalTensor<uint16_t> h0Bits;
    uint32_t batch, inputPitch, hiddenPitch, steps, logicalI, logicalH;
    uint32_t rowBase, rows;
    uint32_t cluster, clusters;
};

__aicore__ inline uint32_t GroupSize(uint32_t pos, uint32_t logicalK)
{
    const uint32_t rem=logicalK%LOGICAL_TILE_K;
    const uint32_t residue=rem ? rem : LOGICAL_TILE_K;
    const uint32_t stop=pos<residue ? residue : logicalK;
    return stop-pos<8 ? stop-pos : 8;
}

__aicore__ inline float ReadA(const Args& a, bool recurrent, uint32_t t, uint32_t row, uint32_t k)
{
    if (recurrent) return FromBf16Bits(a.h0Bits.GetValue(row*a.hiddenPitch+k));
    return a.x.GetValue((t*a.batch+row)*a.inputPitch+k);
}
__aicore__ inline float ReadB(const Args& a, bool recurrent, uint32_t k, uint32_t col)
{
    return a.w.GetValue(((recurrent ? a.inputPitch : 0)+k)*(4*a.hiddenPitch)+col);
}

/* One AIC; always paired with TWO AIVs, including an idle second AIV.
 * One round per logical group of <=8 values. Only the final round drains C.
 * L1/L0 are scratch here; no persistent recurrence state has been loaded yet.
 */
__aicore__ inline void CubeProjection(uint32_t logicalK)
{
    AscendC::LocalTensor<bfloat16_t> a1(AscendC::TPosition::A1,A_L1,256);
    AscendC::LocalTensor<bfloat16_t> b1(AscendC::TPosition::B1,B_L1,256);
    AscendC::LocalTensor<bfloat16_t> a2(AscendC::TPosition::A2,0,256);
    AscendC::LocalTensor<bfloat16_t> b2(AscendC::TPosition::B2,0,256);
    AscendC::LocalTensor<float> cc(AscendC::TPosition::CO1,0,256);
    AscendC::LocalTensor<float> out(AscendC::TPosition::VECOUT,C_UB,256);
    for (uint32_t pos=0;pos<logicalK;) {
        const uint32_t count=GroupSize(pos,logicalK);
        SingleLayerLstmSync::CubeWaitVec();
        AscendC::LoadData2DParamsV2 la;
        la.mStep=1; la.kStep=1; la.srcStride=1; la.dstStride=1;
        AscendC::LoadData(a2,a1,la);
        AscendC::LoadData2DParams lb;
        lb.startIndex=0; lb.repeatTimes=1; lb.srcStride=1;
        lb.dstGap=0; lb.ifTranspose=true;
        AscendC::LoadData(b2,b1,lb);
        SingleLayerLstmSync::WaitMte1ToM();
        AscendC::MmadParams mp;
        mp.m=16; mp.n=16; mp.k=16;
        mp.cmatrixSource=false; mp.cmatrixInitVal=(pos==0);
        AscendC::Mmad(cc,a2,b2,mp);
        SingleLayerLstmSync::WaitMToFix();
        if (pos+count==logicalK) {
            AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp;
            fp.nSize=16; fp.mSize=16; fp.srcStride=16; fp.dstStride=16;
            fp.dualDstCtl=0; fp.subBlockId=false;
            AscendC::Fixpipe<float,float,REPAIR_ROW_UB>(out,cc,fp);
        }
        // Also orders the previous MMAD's L0 reads before next group's reload.
        AscendC::PipeBarrier<PIPE_ALL>();
        SingleLayerLstmSync::CubeSignalVec();
        pos+=count;
    }
}

__aicore__ inline void VectorProjection(const Args& a, bool recurrent, uint32_t t,
                                        uint32_t r0, uint32_t c0)
{
    const bool owner=AscendC::GetSubBlockIdx()==0;
    const uint32_t k=recurrent ? a.logicalH : a.logicalI;
    const uint32_t pitch=4*a.hiddenPitch;
    bool rowOk[16], colOk[16];
    AscendC::LocalTensor<uint16_t> au(AscendC::TPosition::VECCALC,A_UB,256);
    AscendC::LocalTensor<uint16_t> bu(AscendC::TPosition::VECCALC,B_UB,256);
    AscendC::LocalTensor<bfloat16_t> a1(AscendC::TPosition::A1,A_L1,256);
    AscendC::LocalTensor<bfloat16_t> b1(AscendC::TPosition::B1,B_L1,256);
    AscendC::LocalTensor<float> out(AscendC::TPosition::VECOUT,C_UB,256);
    // Reuse A/B packing storage only AFTER the final MMAD has consumed it.
    AscendC::LocalTensor<float> publish(AscendC::TPosition::VECCALC,A_UB,256);
    if (owner) {
        for (uint32_t r=0;r<16;++r) {
            rowOk[r]=(r0+r<a.rowBase+a.rows);
            if (rowOk[r]) for (uint32_t j=0;j<k;++j)
                if (!ExactFinite(ReadA(a,recurrent,t,r0+r,j))) rowOk[r]=false;
        }
        for (uint32_t c=0;c<16;++c) {
            const uint32_t col=c0+c;
            colOk[c]=(col<pitch && col%a.hiddenPitch<a.logicalH);
            if (colOk[c] && !recurrent && !Finite(a.bias.GetValue(col))) colOk[c]=false;
            if (colOk[c]) for (uint32_t j=0;j<k;++j)
                if (!ExactFinite(ReadB(a,recurrent,j,col))) colOk[c]=false;
        }
    }
    for (uint32_t pos=0;pos<k;) {
        const uint32_t count=GroupSize(pos,k);
        if (owner) {
            for (uint32_t i=0;i<256;++i) { au.SetValue(i,0); bu.SetValue(i,0); }
            for (uint32_t r=0;r<16;++r) if (rowOk[r])
                for (uint32_t j=0;j<count;++j)
                    au.SetValue(r*16+j,uint16_t(Bits(ReadA(a,recurrent,t,r0+r,pos+j))>>16));
            for (uint32_t j=0;j<count;++j)
                for (uint32_t c=0;c<16;++c) if (colOk[c])
                    bu.SetValue(j*16+c,uint16_t(Bits(ReadB(a,recurrent,pos+j,c0+c))>>16));
            SingleLayerLstmSync::PipeWait<AscendC::HardEvent::S_MTE3>();
            AscendC::DataCopy(a1,au.template ReinterpretCast<bfloat16_t>(),256);
            AscendC::DataCopy(b1,bu.template ReinterpretCast<bfloat16_t>(),256);
        }
        // Both AIVs set, the AIC consumes exactly once. No local-data branch.
        SingleLayerLstmSync::VecSignalCube();
        SingleLayerLstmSync::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();
        pos+=count;
    }
    if (owner) {
        for (uint32_t r=0;r<16 && r0+r<a.rowBase+a.rows;++r) {
            for (uint32_t c=0;c<16 && c0+c<pitch;++c) {
                const uint32_t col=c0+c;
                const bool eligible=rowOk[r] && colOk[c];
                if (recurrent) {
                    const uint32_t dst=(r0+r)*pitch+col;
                    (void)dst;
                    publish.SetValue(r*16+c,eligible ? 1.0f : 0.0f);
                } else {
                    const uint32_t dst=(t*a.batch+r0+r)*pitch+col;
                    const float old=a.igates.GetValue(dst);
                    publish.SetValue(r*16+c,eligible && !Finite(old)
                        ? out.GetValue(r*16+c)+a.bias.GetValue(col) : old);
                }
            }
        }
        SingleLayerLstmSync::PipeWait<AscendC::HardEvent::S_MTE3>();
        const uint32_t cols=pitch-c0<16 ? pitch-c0 : 16;
        AscendC::DataCopyExtParams cp(1,cols*sizeof(float),0,0,0);
        for (uint32_t r=0;r<16 && r0+r<a.rowBase+a.rows;++r) {
            if (recurrent) {
                const uint32_t dst=(r0+r)*pitch+c0;
                AscendC::DataCopyPad(a.hCache[dst],out[r*16],cp);
                AscendC::DataCopyPad(a.hValid[dst],publish[r*16],cp);
            } else {
                const uint32_t dst=(t*a.batch+r0+r)*pitch+c0;
                AscendC::DataCopyPad(a.igates[dst],publish[r*16],cp);
            }
        }
        SingleLayerLstmSync::PipeWait<AscendC::HardEvent::MTE3_S>();
    }
}

/* Guard scratch is phase-local and lies within the same 2 KB UB reservation.
 * WholeReduceMax count/stride form is also used by the arch35 RMSNorm kernel.
 * Nonfinite inputs are replaced by a finite sentinel BEFORE max, so max's NaN
 * propagation policy cannot accidentally certify a row/matrix as safe.
 */
constexpr uint32_t GUARD_PUB_UB=1184;
__aicore__ inline float GuardLoadedMaximum()
{
    AscendC::LocalTensor<float> src(AscendC::TPosition::VECCALC,0,64);
    AscendC::LocalTensor<float> ab(AscendC::TPosition::VECCALC,256,64);
    AscendC::LocalTensor<float> bad(AscendC::TPosition::VECCALC,512,64);
    AscendC::LocalTensor<float> dst(AscendC::TPosition::VECCALC,768,64);
    AscendC::LocalTensor<uint8_t> mask(AscendC::TPosition::VECCALC,1024,32);
    AscendC::Abs(ab,src,64);
    AscendC::Duplicate(bad,3.40282347e+38F,64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compares(mask,ab,3.40282347e+38F,AscendC::CMPMODE::LT,64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(ab,mask,ab,bad,AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceMax(dst,ab,64,1,8,1,8);
    SingleLayerLstmSync::PipeWait<AscendC::HardEvent::V_S>();
    return dst.GetValue(0);
}
__aicore__ inline float GuardFloatChunk(AscendC::GlobalTensor<float> src,uint32_t n)
{
    AscendC::LocalTensor<float> ub(AscendC::TPosition::VECCALC,0,64);
    AscendC::Duplicate(ub,0.0f,64);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyExtParams cp(1,n*sizeof(float),0,0,0);
    AscendC::DataCopyPadExtParams<float> pad(true,0,0,0);
    AscendC::DataCopyPad(ub,src,cp,pad);
    AscendC::PipeBarrier<PIPE_ALL>();
    return GuardLoadedMaximum();
}
__aicore__ inline float GuardH0Chunk(AscendC::GlobalTensor<uint16_t> src,uint32_t n)
{
    AscendC::LocalTensor<float> ub(AscendC::TPosition::VECCALC,0,64);
    AscendC::LocalTensor<uint16_t> raw(AscendC::TPosition::VECCALC,1056,64);
    AscendC::Duplicate(ub,0.0f,64);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyExtParams cp(1,n*sizeof(uint16_t),0,0,0);
    AscendC::DataCopyPadExtParams<uint16_t> pad(true,0,0,0);
    AscendC::DataCopyPad(raw,src,cp,pad);
    AscendC::PipeBarrier<PIPE_ALL>();
    // Exact widening of the declared BF16 initial state, never an FP32 narrowing.
    AscendC::Cast(ub,raw.template ReinterpretCast<bfloat16_t>(),AscendC::RoundMode::CAST_NONE,n);
    AscendC::PipeBarrier<PIPE_ALL>();
    return GuardLoadedMaximum();
}
__aicore__ inline void GuardPublish(AscendC::GlobalTensor<float> dst,float a,float b)
{
    AscendC::LocalTensor<float> pub(AscendC::TPosition::VECCALC,GUARD_PUB_UB,8);
    for (uint32_t i=0;i<8;++i) pub.SetValue(i,0.0f);
    pub.SetValue(0,a); pub.SetValue(1,b);
    SingleLayerLstmSync::PipeWait<AscendC::HardEvent::S_MTE3>();
    AscendC::DataCopy(dst,pub,8);
    SingleLayerLstmSync::PipeWait<AscendC::HardEvent::MTE3_S>();
}
/* Called ONCE per launch by every BF16 AIV, after the existing widening barrier
 * and before its existing initial signal to AIC. One distributed vector scan of
 * recurrent weights, not a matrix scan per row block. Padding is included in the
 * conservative bound because the original FP32 projection uses physical H.
 */
__aicore__ inline void GuardWeights(const Args& a)
{
    const uint32_t worker=a.cluster*2+AscendC::GetSubBlockIdx();
    const uint32_t workers=a.clusters*2;
    const uint32_t total=a.hiddenPitch*(4*a.hiddenPitch);
    const uint32_t base=a.inputPitch*(4*a.hiddenPitch);
    float maxW=0.0f;
    for (uint64_t off=static_cast<uint64_t>(worker)*64;off<total;off+=static_cast<uint64_t>(workers)*64) {
        const uint32_t n=total-off<64 ? static_cast<uint32_t>(total-off) : 64;
        const float v=GuardFloatChunk(a.w[base+off],n);
        if (v>maxW) maxW=v;
    }
    GuardPublish(a.guard[worker*GUARD_RECORD_FLOATS],maxW,0.0f);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCacheCleanAndInvalid<float,AscendC::CacheLine::ENTIRE_DATA_CACHE>(a.guard);
    AscendC::SyncAll<true>();
    AscendC::PipeBarrier<PIPE_ALL>();
}
__aicore__ inline uint32_t GuardDecisionOffset(const Args& a)
{
    return (2*GUARD_MAX_CLUSTERS+a.cluster)*GUARD_RECORD_FLOATS;
}
__aicore__ inline void GuardClearValidity(const Args& a)
{
    AscendC::LocalTensor<float> zero(AscendC::TPosition::VECCALC,0,64);
    AscendC::Duplicate(zero,0.0f,64);
    SingleLayerLstmSync::WaitVToMte3();
    const uint32_t start=a.rowBase*(4*a.hiddenPitch);
    const uint32_t count=a.rows*(4*a.hiddenPitch);
    for (uint32_t off=0;off<count;off+=64) {
        const uint32_t n=count-off<64 ? count-off : 64;
        AscendC::DataCopyExtParams cp(1,n*sizeof(float),0,0,0);
        AscendC::DataCopyPad(a.hValid[start+off],zero,cp);
    }
    SingleLayerLstmSync::PipeWait<AscendC::HardEvent::MTE3_S>();
}
/* Coarse per-row-block decision; O(T*rows*H + rows*H + worker-count), never
 * O(weight-size) per block. Input source here is the completed igates result,
 * not an estimate of its arithmetic. FLT_MAX is a conservative false positive.
 */
__aicore__ inline void GuardPrepare(const Args& a)
{
    if (AscendC::GetSubBlockIdx()!=0) return;
    bool needX=false;
    const uint32_t rowElems=a.rows*(4*a.hiddenPitch);
    for (uint32_t t=0;a.logicalI>0 && t<a.steps && !needX;++t) {
        const uint32_t base=(t*a.batch+a.rowBase)*(4*a.hiddenPitch);
        for (uint32_t off=0;off<rowElems && !needX;off+=64) {
            const uint32_t n=rowElems-off<64 ? rowElems-off : 64;
            needX=Bits(GuardFloatChunk(a.igates[base+off],n))>=GUARD_SENTINEL_BITS;
        }
    }
    float maxA=0.0f,maxW=0.0f;
    const uint32_t hCount=a.rows*a.hiddenPitch;
    for (uint32_t off=0;off<hCount;off+=64) {
        const uint32_t n=hCount-off<64 ? hCount-off : 64;
        const float v=GuardH0Chunk(a.h0Bits[a.rowBase*a.hiddenPitch+off],n);
        if (v>maxA) maxA=v;
    }
    AscendC::DataCacheCleanAndInvalid<float,AscendC::CacheLine::ENTIRE_DATA_CACHE>(a.guard);
    for (uint32_t worker=0;worker<2*a.clusters;++worker) {
        const float v=a.guard.GetValue(worker*GUARD_RECORD_FLOATS);
        if (v>maxW) maxW=v;
    }
    const bool needH=!NoOverflow(Bits(maxA),Bits(maxW),a.hiddenPitch);
    if (!needH) GuardClearValidity(a);
    GuardPublish(a.guard[GuardDecisionOffset(a)],needX ? 1.0f : 0.0f,needH ? 1.0f : 0.0f);
}
__aicore__ inline void GuardReadDecision(const Args& a,bool& needX,bool& needH)
{
    AscendC::DataCacheCleanAndInvalid<float,AscendC::CacheLine::ENTIRE_DATA_CACHE>(a.guard);
    const uint32_t off=GuardDecisionOffset(a);
    needX=a.guard.GetValue(off)==1.0f;
    needH=a.guard.GetValue(off+1)==1.0f;
}

__aicore__ inline void CubeRepair(const Args& a)
{
    bool needX=false,needH=false;
    SingleLayerLstmSync::CubeWaitVec();
    GuardReadDecision(a,needX,needH);
    SingleLayerLstmSync::CubeSignalVec();
    for (uint32_t t=0;needX && a.logicalI>0 && t<a.steps;++t)
        for (uint32_t r=a.rowBase;r<a.rowBase+a.rows;r+=16)
            for (uint32_t c=0;c<4*a.hiddenPitch;c+=16) CubeProjection(a.logicalI);
    for (uint32_t r=a.rowBase;needH && r<a.rowBase+a.rows;r+=16)
        for (uint32_t c=0;c<4*a.hiddenPitch;c+=16) CubeProjection(a.logicalH);
    // All MTE3 GM writes published before CubeLoop touches reused L1/UB.
    SingleLayerLstmSync::CubeWaitVec();
    SingleLayerLstmSync::CubeSignalVec();
}
__aicore__ inline void VectorRepair(const Args& a)
{
    AscendC::DataCacheCleanAndInvalid<float,AscendC::CacheLine::ENTIRE_DATA_CACHE>(a.igates);
    GuardPrepare(a);
    SingleLayerLstmSync::VecSignalCube();
    SingleLayerLstmSync::VecWaitCube();
    AscendC::PipeBarrier<PIPE_ALL>();
    bool needX=false,needH=false;
    GuardReadDecision(a,needX,needH);
    for (uint32_t t=0;needX && a.logicalI>0 && t<a.steps;++t)
        for (uint32_t r=a.rowBase;r<a.rowBase+a.rows;r+=16)
            for (uint32_t c=0;c<4*a.hiddenPitch;c+=16) VectorProjection(a,false,t,r,c);
    for (uint32_t r=a.rowBase;needH && r<a.rowBase+a.rows;r+=16)
        for (uint32_t c=0;c<4*a.hiddenPitch;c+=16) VectorProjection(a,true,0,r,c);
    AscendC::DataCacheCleanAndInvalid<float,AscendC::CacheLine::ENTIRE_DATA_CACHE>(a.igates);
    AscendC::DataCacheCleanAndInvalid<float,AscendC::CacheLine::ENTIRE_DATA_CACHE>(a.hCache);
    AscendC::DataCacheCleanAndInvalid<float,AscendC::CacheLine::ENTIRE_DATA_CACHE>(a.hValid);
    SingleLayerLstmSync::VecSignalCube();
    SingleLayerLstmSync::VecWaitCube();
    AscendC::PipeBarrier<PIPE_ALL>();
}

/* Called only at t==0, after the original FP32 h0W projection is complete and
 * before adding input gates. valid distinguishes genuine source NaN/Inf from
 * a legitimate native overflow/NaN result. Finite original cells are untouched.
 */
__aicore__ inline void ReplaceInitial(const AscendC::LocalTensor<float>& gate,
                                      AscendC::GlobalTensor<float> cache,
                                      AscendC::GlobalTensor<float> valid,
                                      uint32_t rowBase,uint32_t rows,uint32_t nOff,
                                      uint32_t cols,uint32_t gateIndex,uint32_t hiddenPitch)
{
    AscendC::PipeBarrier<PIPE_ALL>();
    SingleLayerLstmSync::PipeWait<AscendC::HardEvent::V_S>();
    AscendC::DataCacheCleanAndInvalid<float,AscendC::CacheLine::ENTIRE_DATA_CACHE>(cache);
    AscendC::DataCacheCleanAndInvalid<float,AscendC::CacheLine::ENTIRE_DATA_CACHE>(valid);
    for (uint32_t r=0;r<rows;++r) for (uint32_t c=0;c<cols;++c) {
        const uint32_t dst=r*cols+c;
        const uint32_t src=(rowBase+r)*(4*hiddenPitch)+gateIndex*hiddenPitch+nOff+c;
        if (!Finite(gate.GetValue(dst)) && valid.GetValue(src)==1.0f)
            gate.SetValue(dst,cache.GetValue(src));
    }
    SingleLayerLstmSync::PipeWait<AscendC::HardEvent::S_V>();
}
} // namespace SingleLayerLstmOverflow
#endif
