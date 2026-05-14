/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_NORMAL_H_
#define SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_NORMAL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sync_batch_norm_gather_stats_with_counts_tiling_data.h"

using namespace AscendC;

namespace {

constexpr int32_t kBufNum2 = 2;
constexpr int32_t kBufNum1 = 1;
constexpr int32_t kConst1 = 1;
constexpr int32_t kConst2 = 2;
constexpr int32_t kConst4 = 4;
constexpr int32_t kConst63 = 63;
constexpr uint32_t kRepF32 = 64;
constexpr uint32_t kRepF32U = 64U;
constexpr int32_t kRepF32I = 64;

static constexpr Reg::CastTrait kCastTraitF32 = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE
};

} // anonymous namespace

// ====================================================================
// Device-side utility helpers
// ====================================================================
__aicore__ inline uint64_t FindNearestPower2(uint64_t value)
{
    if (value == 0) { return 0; }
    if (value <= kConst2) { return kConst1; }
    if (value <= kConst4) { return kConst2; }
    const uint64_t num = value - kConst1;
    const uint64_t pow = kConst63 - ScalarCountLeadingZero(num);
    return (static_cast<uint64_t>(1) << pow);
}

__aicore__ inline uint64_t CalLog2(uint64_t value)
{
    uint64_t res = 0;
    while (value > 1) { value >>= 1; res++; }
    return res;
}

__aicore__ inline uint64_t GetCacheID(const int64_t idx)
{
    return ScalarGetCountOfValue<kConst1>(idx ^ (idx + kConst1)) - kConst1;
}

// ====================================================================
// VF functions (standalone __simd_vf__)
// ====================================================================

template <typename D_T, bool kNeedCast>
__simd_vf__ inline void VFVarAllSquareEps(
    __ubuf__ D_T* invPtr, __ubuf__ float* tmpPtr,
    uint32_t totalElems, float eps)
{
    uint32_t rem = totalElems;
    uint16_t rpt = static_cast<uint16_t>((rem + kRepF32U - 1U) / kRepF32U);
    for (uint16_t i = 0; i < rpt; ++i) {
        int32_t off = static_cast<int32_t>(i) * kRepF32I;
        auto mask = Reg::UpdateMask<float>(rem);
        Reg::RegTensor<float> val, one;
        if constexpr (kNeedCast) {
            Reg::RegTensor<D_T> t;
            Reg::DataCopy<D_T, Reg::LoadDist::DIST_UNPACK_B16>(t, invPtr + off);
            Reg::Cast<float, D_T, kCastTraitF32>(val, t, mask);
        } else {
            Reg::DataCopy(val, reinterpret_cast<__ubuf__ float*>(invPtr) + off);
        }
        Reg::Duplicate(one, 1.0f);
        Reg::Div(val, one, val, mask);
        Reg::Mul(val, val, val, mask);
        Reg::Adds(val, val, -eps, mask);
        Reg::DataCopy(tmpPtr + off, val, mask);
    }
}

template <typename D_T, bool kNeedCast>
__simd_vf__ inline void VFMeanVarSum(
    __ubuf__ D_T* mPtr, __ubuf__ D_T* bPtr,
    __ubuf__ float* tmpPtr, uint32_t totalElems)
{
    uint32_t rem = totalElems;
    uint16_t rpt = static_cast<uint16_t>((rem + kRepF32U - 1U) / kRepF32U);
    for (uint16_t i = 0; i < rpt; ++i) {
        int32_t off = static_cast<int32_t>(i) * kRepF32I;
        auto mask = Reg::UpdateMask<float>(rem);
        Reg::RegTensor<float> mReg, bReg, acc;
        if constexpr (kNeedCast) {
            Reg::RegTensor<D_T> tm, tb;
            Reg::DataCopy<D_T, Reg::LoadDist::DIST_UNPACK_B16>(tm, mPtr + off);
            Reg::DataCopy<D_T, Reg::LoadDist::DIST_UNPACK_B16>(tb, bPtr + off);
            Reg::Cast<float, D_T, kCastTraitF32>(mReg, tm, mask);
            Reg::Cast<float, D_T, kCastTraitF32>(bReg, tb, mask);
        } else {
            Reg::DataCopy(mReg, reinterpret_cast<__ubuf__ float*>(mPtr) + off);
            Reg::DataCopy(bReg, reinterpret_cast<__ubuf__ float*>(bPtr) + off);
        }
        Reg::Sub(mReg, mReg, bReg, mask);
        Reg::Mul(mReg, mReg, mReg, mask);
        Reg::DataCopy(acc, tmpPtr + off);
        Reg::Add(acc, acc, mReg, mask);
        Reg::DataCopy(tmpPtr + off, acc, mask);
    }
}

template <typename D_T, bool kNeedCast>
__simd_vf__ inline void VFMeanVarCount(
    __ubuf__ D_T* cntPtr, __ubuf__ float* tmpPtr, uint32_t totalElems)
{
    uint32_t rem = totalElems;
    uint16_t rpt = static_cast<uint16_t>((rem + kRepF32U - 1U) / kRepF32U);
    for (uint16_t i = 0; i < rpt; ++i) {
        int32_t off = static_cast<int32_t>(i) * kRepF32I;
        auto mask = Reg::UpdateMask<float>(rem);
        Reg::RegTensor<float> cReg, acc;
        if constexpr (kNeedCast) {
            Reg::RegTensor<D_T> t;
            Reg::DataCopy<D_T, Reg::LoadDist::DIST_UNPACK_B16>(t, cntPtr + off);
            Reg::Cast<float, D_T, kCastTraitF32>(cReg, t, mask);
        } else {
            Reg::DataCopy(cReg, reinterpret_cast<__ubuf__ float*>(cntPtr) + off);
        }
        Reg::DataCopy(acc, tmpPtr + off);
        Reg::Mul(acc, acc, cReg, mask);
        Reg::DataCopy(tmpPtr + off, acc, mask);
    }
}

__simd_vf__ inline void VFAddTmp(
    __ubuf__ float* dst, __ubuf__ float* src, uint32_t totalElems)
{
    uint32_t rem = totalElems;
    uint16_t rpt = static_cast<uint16_t>((rem + kRepF32U - 1U) / kRepF32U);
    for (uint16_t i = 0; i < rpt; ++i) {
        int32_t off = static_cast<int32_t>(i) * kRepF32I;
        auto mask = Reg::UpdateMask<float>(rem);
        Reg::RegTensor<float> a, b;
        Reg::DataCopy(a, dst + off);
        Reg::DataCopy(b, src + off);
        Reg::Add(a, a, b, mask);
        Reg::DataCopy(dst + off, a, mask);
    }
}

__simd_vf__ inline void VFUpdateCache(
    __ubuf__ float* src, __ubuf__ float* cache,
    int32_t dimAlign, uint16_t cacheID)
{
    uint32_t rem = static_cast<uint32_t>(dimAlign);
    uint16_t rpt = static_cast<uint16_t>((rem + kRepF32U - 1U) / kRepF32U);
    for (uint16_t i = 0; i < rpt; ++i) {
        int32_t off = static_cast<int32_t>(i) * kRepF32I;
        auto mask = Reg::UpdateMask<float>(rem);
        Reg::RegTensor<float> aReg, bReg;
        Reg::DataCopy(aReg, src + off);
        for (uint16_t j = 0; j < cacheID; ++j) {
            int32_t cOff = off + static_cast<int32_t>(j) * dimAlign;
            Reg::DataCopy(bReg, cache + cOff);
            Reg::Add(aReg, aReg, bReg, mask);
        }
        int32_t dstOff = off + static_cast<int32_t>(cacheID) * dimAlign;
        Reg::DataCopy(cache + dstOff, aReg, mask);
    }
}

// Post-reduce: compute invert_std and also prepare var_sum / (count_sum-1) for running_var
// outBuf: invert_std
// tmpBuf[0:a]: var_sum_count (var_sum / count_sum)
template <typename D_T, bool kNeedCast>
__simd_vf__ inline void VFPostReduceInvertStd(
    __ubuf__ float* cacheRoot, __ubuf__ D_T* csPtr,
    __ubuf__ float* outBuf, __ubuf__ float* vsCountBuf,
    uint32_t totalElems, float eps)
{
    uint32_t rem = totalElems;
    uint16_t rpt = static_cast<uint16_t>((rem + kRepF32U - 1U) / kRepF32U);
    for (uint16_t i = 0; i < rpt; ++i) {
        int32_t off = static_cast<int32_t>(i) * kRepF32I;
        auto mask = Reg::UpdateMask<float>(rem);
        Reg::RegTensor<float> varSum, csF32, oneReg;

        Reg::DataCopy(varSum, cacheRoot + off);

        if constexpr (kNeedCast) {
            Reg::RegTensor<D_T> t;
            Reg::DataCopy<D_T, Reg::LoadDist::DIST_UNPACK_B16>(t, csPtr + off);
            Reg::Cast<float, D_T, kCastTraitF32>(csF32, t, mask);
        } else {
            Reg::DataCopy(csF32, reinterpret_cast<__ubuf__ float*>(csPtr) + off);
        }

        // var_sum_count = var_sum / count_sum
        Reg::Div(varSum, varSum, csF32, mask);
        Reg::DataCopy(vsCountBuf + off, varSum, mask);

        // invert_std = 1 / sqrt(var_sum_count + eps)
        Reg::Adds(varSum, varSum, eps, mask);
        Reg::Sqrt(varSum, varSum, mask);
        Reg::Duplicate(oneReg, 1.0f);
        Reg::Div(varSum, oneReg, varSum, mask);
        Reg::DataCopy(outBuf + off, varSum, mask);
    }
}

// Post-reduce: running_var_update = (1-m)*rv + m * var_sum / (count_sum - 1)
// vsCountBuf: var_sum / count_sum (per-channel, f32)
// csPtr: count_sum (per-channel, dtype)
// rvPtr: running_var (per-channel, dtype)
// Formula: running_var_new = (1-m)*rv + m * (var_sum/count_sum) * count_sum/(count_sum-1)
//                          = (1-m)*rv + m * (var_sum/count_sum) / (1 - 1/count_sum)
template <typename D_T, bool kNeedCast>
__simd_vf__ inline void VFPostReduceRunningVar(
    __ubuf__ float* vsCountPtr, __ubuf__ D_T* csPtr,
    __ubuf__ D_T* rvPtr, __ubuf__ float* outPtr,
    uint32_t totalElems, float mom)
{
    float oneM = 1.0f - mom;
    uint32_t rem = totalElems;
    uint16_t rpt = static_cast<uint16_t>((rem + kRepF32U - 1U) / kRepF32U);
    for (uint16_t i = 0; i < rpt; ++i) {
        int32_t off = static_cast<int32_t>(i) * kRepF32I;
        auto mask = Reg::UpdateMask<float>(rem);
        Reg::RegTensor<float> vsF32, csF32, rvF32;

        Reg::DataCopy(vsF32, vsCountPtr + off);

        if constexpr (kNeedCast) {
            Reg::RegTensor<D_T> t;
            Reg::DataCopy<D_T, Reg::LoadDist::DIST_UNPACK_B16>(t, csPtr + off);
            Reg::Cast<float, D_T, kCastTraitF32>(csF32, t, mask);
        } else {
            Reg::DataCopy(csF32, reinterpret_cast<__ubuf__ float*>(csPtr) + off);
        }

        // unbiased = vsF32 * csF32 / (csF32 - 1)
        Reg::Mul(vsF32, vsF32, csF32, mask);
        Reg::RegTensor<float> denom;
        Reg::Duplicate(denom, 1.0f);
        Reg::Sub(denom, csF32, denom, mask);
        Reg::Div(vsF32, vsF32, denom, mask);

        if constexpr (kNeedCast) {
            Reg::RegTensor<D_T> t;
            Reg::DataCopy<D_T, Reg::LoadDist::DIST_UNPACK_B16>(t, rvPtr + off);
            Reg::Cast<float, D_T, kCastTraitF32>(rvF32, t, mask);
        } else {
            Reg::DataCopy(rvF32, reinterpret_cast<__ubuf__ float*>(rvPtr) + off);
        }

        Reg::Muls(rvF32, rvF32, oneM, mask);
        Reg::Muls(vsF32, vsF32, mom, mask);
        Reg::Add(rvF32, rvF32, vsF32, mask);
        Reg::DataCopy(outPtr + off, rvF32, mask);
    }
}

// ====================================================================
// Main kernel class
// ====================================================================
template <typename D_T, bool isRA>
class SyncBatchNormGatherStatsWithCountsNormal {
public:
    using ComputeT = float;
    static constexpr bool kNeedCast = !(std::is_same_v<D_T, ComputeT>);
    using TilingData = SyncBatchNormGatherStatsWithCountsTilingData;

    __aicore__ inline SyncBatchNormGatherStatsWithCountsNormal() {}
    __aicore__ inline void Init(
        GM_ADDR meanAll, GM_ADDR invStdAll, GM_ADDR countAll, GM_ADDR meanBc,
        GM_ADDR countSum, GM_ADDR runningVar,
        GM_ADDR invertStd, GM_ADDR runningVarUpdate,
        const TilingData* td);
    __aicore__ inline void Process();

private:
    __aicore__ inline int64_t PreReduceGmOff(int64_t ri, int64_t ai) const
    {
        return ri * td_->rUbFactor * td_->a +
            blockIdx_ * td_->aBlkFactor + ai * td_->aUbFactor;
    }
    __aicore__ inline int64_t PostReduceGmOff(int64_t ai) const
    {
        return blockIdx_ * td_->aBlkFactor + ai * td_->aUbFactor;
    }

    const TilingData* td_;

    TPipe pipe_;
    TQue<QuePosition::VECIN, kBufNum2> inQue1_;   // inv_std_all (DB) / count_all
    TQue<QuePosition::VECIN, kBufNum1> inQue2_;    // mean_all
    TQue<QuePosition::VECIN, kBufNum1> inQue3_;    // mean_broadcast
    TQue<QuePosition::VECOUT, kBufNum1> outQue1_;  // invert_std
    TQue<QuePosition::VECOUT, kBufNum1> outQue2_;  // running_var_update
    TQue<QuePosition::VECIN, kBufNum1> tmpQue_;    // tmp buf (2 slots)
    TQue<QuePosition::VECIN, kBufNum1> cacheQue_;  // cache buf

    GlobalTensor<D_T> gmMeanAll_, gmInvStdAll_, gmCountAll_, gmMeanBc_;
    GlobalTensor<D_T> gmCountSum_, gmRunningVar_;
    GlobalTensor<D_T> gmInvertStd_, gmRunningVarUpdate_;

    int64_t blockIdx_;
    int64_t aCnt_;
    int64_t f32PerSlot_;
};

// ====================================================================
// Init
// ====================================================================
template <typename D_T, bool isRA>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<D_T, isRA>::Init(
    GM_ADDR meanAll, GM_ADDR invStdAll, GM_ADDR countAll, GM_ADDR meanBc,
    GM_ADDR countSum, GM_ADDR runningVar,
    GM_ADDR invertStd, GM_ADDR runningVarUpdate,
    const TilingData* td)
{
    td_ = td;
    blockIdx_ = GetBlockIdx();

    if (blockIdx_ * td_->aBlkFactor < td_->a) {
        aCnt_ = td_->a - blockIdx_ * td_->aBlkFactor;
        if (aCnt_ > td_->aBlkFactor) { aCnt_ = td_->aBlkFactor; }
    } else {
        aCnt_ = 0;
    }
    f32PerSlot_ = td_->tmpBufUbSize / static_cast<int64_t>(sizeof(float));

    int64_t fullSize = td_->r * td_->a;
    gmMeanAll_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(meanAll), fullSize);
    gmInvStdAll_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(invStdAll), fullSize);
    gmCountAll_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(countAll), fullSize);
    gmMeanBc_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(meanBc), fullSize);
    gmCountSum_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(countSum), td_->a);
    gmRunningVar_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(runningVar), td_->a);
    gmInvertStd_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(invertStd), td_->a);
    gmRunningVarUpdate_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(runningVarUpdate), td_->a);

    pipe_.InitBuffer(inQue1_, kBufNum2, static_cast<uint32_t>(td_->preReduceUbSize));
    pipe_.InitBuffer(inQue2_, kBufNum1, static_cast<uint32_t>(td_->preReduceUbSize));
    pipe_.InitBuffer(inQue3_, kBufNum1, static_cast<uint32_t>(td_->preReduceUbSize));
    pipe_.InitBuffer(outQue1_, kBufNum1, static_cast<uint32_t>(td_->postReduceUbSize));
    pipe_.InitBuffer(outQue2_, kBufNum1, static_cast<uint32_t>(td_->postReduceUbSize));
    pipe_.InitBuffer(tmpQue_, kBufNum1, static_cast<uint32_t>(td_->tmpBufUbSize * kBufNum2));
    pipe_.InitBuffer(cacheQue_, kBufNum1, static_cast<uint32_t>(td_->cacheBufUbSize));
}

// ====================================================================
// Process
// ====================================================================
template <typename D_T, bool isRA>
__aicore__ inline void SyncBatchNormGatherStatsWithCountsNormal<D_T, isRA>::Process()
{
    if (aCnt_ <= 0) return;

    int64_t aLoopCnt = (aCnt_ + td_->aUbFactor - 1) / td_->aUbFactor;
    int64_t rLoopCnt = (td_->r + td_->rUbFactor - 1) / td_->rUbFactor;
    uint64_t bisectionPos64 = FindNearestPower2(static_cast<uint64_t>(rLoopCnt));
    int64_t bisectionPos = static_cast<int64_t>(bisectionPos64);
    int64_t bisectionTail = rLoopCnt - bisectionPos;
    float eps = td_->epsilon;
    float mom = td_->momentum;

    LocalTensor<float> tmpBuf = tmpQue_.AllocTensor<float>();
    LocalTensor<float> cacheBuf = cacheQue_.AllocTensor<float>();
    __ubuf__ float* tmpBase = reinterpret_cast<__ubuf__ float*>(tmpBuf.GetPhyAddr());
    __ubuf__ float* cacheBase = reinterpret_cast<__ubuf__ float*>(cacheBuf.GetPhyAddr());

    for (int64_t ai = 0; ai < aLoopCnt; ++ai) {
        int64_t aCntCur = (ai == aLoopCnt - 1)
            ? (aCnt_ - ai * td_->aUbFactor) : td_->aUbFactor;
        int64_t aUFA = td_->aUbFactorAlign;
        int64_t gmAiOff = ai; // logical A offset for GM

        // Phase A: head + tail pair
        for (int64_t ri = 0; ri < bisectionTail; ++ri) {
            int64_t rCntCur = td_->rUbFactor;
            if (ri == rLoopCnt - 1 && td_->r % td_->rUbFactor != 0) {
                rCntCur = td_->r - ri * td_->rUbFactor;
            }

            // -- Head (tmpSlot 0) --
            {
                LocalTensor<D_T> invLocal = inQue1_.AllocTensor<D_T>();
                DataCopyParams cp;
                cp.blockCount = static_cast<uint16_t>(rCntCur);
                cp.blockLen = static_cast<uint16_t>(aCntCur * static_cast<int64_t>(sizeof(D_T)));
                cp.srcStride = 0; cp.dstStride = 0;
                DataCopyPad(invLocal, gmInvStdAll_[PreReduceGmOff(ri, gmAiOff)], cp, {false, 0, 0, 0});
                inQue1_.EnQue(invLocal);
                invLocal = inQue1_.DeQue<D_T>();
                asc_vf_call<VFVarAllSquareEps<D_T, kNeedCast>>(
                    reinterpret_cast<__ubuf__ D_T*>(invLocal.GetPhyAddr()),
                    tmpBase, static_cast<uint32_t>(rCntCur) * static_cast<uint32_t>(aUFA), eps);
                inQue1_.FreeTensor(invLocal);

                LocalTensor<D_T> mLocal = inQue2_.AllocTensor<D_T>();
                LocalTensor<D_T> bLocal = inQue3_.AllocTensor<D_T>();
                DataCopyPad(mLocal, gmMeanAll_[PreReduceGmOff(ri, gmAiOff)], cp, {false, 0, 0, 0});
                DataCopyPad(bLocal, gmMeanBc_[PreReduceGmOff(ri, gmAiOff)], cp, {false, 0, 0, 0});
                inQue2_.EnQue(mLocal); inQue3_.EnQue(bLocal);
                mLocal = inQue2_.DeQue<D_T>(); bLocal = inQue3_.DeQue<D_T>();
                asc_vf_call<VFMeanVarSum<D_T, kNeedCast>>(
                    reinterpret_cast<__ubuf__ D_T*>(mLocal.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ D_T*>(bLocal.GetPhyAddr()),
                    tmpBase, static_cast<uint32_t>(rCntCur) * static_cast<uint32_t>(aUFA));
                inQue2_.FreeTensor(mLocal); inQue3_.FreeTensor(bLocal);

                LocalTensor<D_T> cLocal = inQue1_.AllocTensor<D_T>();
                DataCopyPad(cLocal, gmCountAll_[PreReduceGmOff(ri, gmAiOff)], cp, {false, 0, 0, 0});
                inQue1_.EnQue(cLocal);
                cLocal = inQue1_.DeQue<D_T>();
                asc_vf_call<VFMeanVarCount<D_T, kNeedCast>>(
                    reinterpret_cast<__ubuf__ D_T*>(cLocal.GetPhyAddr()),
                    tmpBase, static_cast<uint32_t>(rCntCur) * static_cast<uint32_t>(aUFA));
                inQue1_.FreeTensor(cLocal);
            }

            // -- Tail (tmpSlot 1) --
            int64_t riTail = ri + bisectionPos;
            int64_t rCntTail = td_->rUbFactor;
            if (riTail >= rLoopCnt) { rCntTail = 0; }
            else if (riTail == rLoopCnt - 1 && td_->r % td_->rUbFactor != 0) {
                rCntTail = td_->r - riTail * td_->rUbFactor;
            }
            {
                LocalTensor<D_T> invLocal = inQue1_.AllocTensor<D_T>();
                DataCopyParams cp;
                cp.blockCount = static_cast<uint16_t>(rCntTail);
                cp.blockLen = static_cast<uint16_t>(aCntCur * static_cast<int64_t>(sizeof(D_T)));
                cp.srcStride = 0; cp.dstStride = 0;
                DataCopyPad(invLocal, gmInvStdAll_[PreReduceGmOff(riTail, gmAiOff)], cp, {false, 0, 0, 0});
                inQue1_.EnQue(invLocal);
                invLocal = inQue1_.DeQue<D_T>();
                asc_vf_call<VFVarAllSquareEps<D_T, kNeedCast>>(
                    reinterpret_cast<__ubuf__ D_T*>(invLocal.GetPhyAddr()),
                    tmpBase + f32PerSlot_,
                    static_cast<uint32_t>(rCntTail) * static_cast<uint32_t>(aUFA), eps);
                inQue1_.FreeTensor(invLocal);

                LocalTensor<D_T> mLocal = inQue2_.AllocTensor<D_T>();
                LocalTensor<D_T> bLocal = inQue3_.AllocTensor<D_T>();
                DataCopyPad(mLocal, gmMeanAll_[PreReduceGmOff(riTail, gmAiOff)], cp, {false, 0, 0, 0});
                DataCopyPad(bLocal, gmMeanBc_[PreReduceGmOff(riTail, gmAiOff)], cp, {false, 0, 0, 0});
                inQue2_.EnQue(mLocal); inQue3_.EnQue(bLocal);
                mLocal = inQue2_.DeQue<D_T>(); bLocal = inQue3_.DeQue<D_T>();
                asc_vf_call<VFMeanVarSum<D_T, kNeedCast>>(
                    reinterpret_cast<__ubuf__ D_T*>(mLocal.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ D_T*>(bLocal.GetPhyAddr()),
                    tmpBase + f32PerSlot_,
                    static_cast<uint32_t>(rCntTail) * static_cast<uint32_t>(aUFA));
                inQue2_.FreeTensor(mLocal); inQue3_.FreeTensor(bLocal);

                LocalTensor<D_T> cLocal = inQue1_.AllocTensor<D_T>();
                DataCopyPad(cLocal, gmCountAll_[PreReduceGmOff(riTail, gmAiOff)], cp, {false, 0, 0, 0});
                inQue1_.EnQue(cLocal);
                cLocal = inQue1_.DeQue<D_T>();
                asc_vf_call<VFMeanVarCount<D_T, kNeedCast>>(
                    reinterpret_cast<__ubuf__ D_T*>(cLocal.GetPhyAddr()),
                    tmpBase + f32PerSlot_,
                    static_cast<uint32_t>(rCntTail) * static_cast<uint32_t>(aUFA));
                inQue1_.FreeTensor(cLocal);
            }

            // Merge + ReduceSum + UpdateCache
            {
                uint32_t mergeElems = static_cast<uint32_t>(rCntCur) * static_cast<uint32_t>(aUFA);
                asc_vf_call<VFAddTmp>(tmpBase, tmpBase + f32PerSlot_, mergeElems);

                LocalTensor<float> src = tmpBuf;
                LocalTensor<float> dst = tmpBuf[f32PerSlot_];
                uint32_t shape[] = {
                    static_cast<uint32_t>(rCntCur),
                    static_cast<uint32_t>(aUFA)};
                ReduceSum<ComputeT, Pattern::Reduce::RA, true>(dst, src, shape, true);

                int64_t cacheID = static_cast<int64_t>(GetCacheID(ri));
                asc_vf_call<VFUpdateCache>(
                    tmpBase + f32PerSlot_, cacheBase,
                    static_cast<int32_t>(aUFA), static_cast<uint16_t>(cacheID));
            }
        }

        // Phase B: independent
        for (int64_t ri = bisectionTail; ri < bisectionPos; ++ri) {
            int64_t rCntCur = td_->rUbFactor;
            if (ri == rLoopCnt - 1 && td_->r % td_->rUbFactor != 0) {
                rCntCur = td_->r - ri * td_->rUbFactor;
            }

            {
                LocalTensor<D_T> invLocal = inQue1_.AllocTensor<D_T>();
                DataCopyParams cp;
                cp.blockCount = static_cast<uint16_t>(rCntCur);
                cp.blockLen = static_cast<uint16_t>(aCntCur * static_cast<int64_t>(sizeof(D_T)));
                cp.srcStride = 0; cp.dstStride = 0;
                DataCopyPad(invLocal, gmInvStdAll_[PreReduceGmOff(ri, gmAiOff)], cp, {false, 0, 0, 0});
                inQue1_.EnQue(invLocal);
                invLocal = inQue1_.DeQue<D_T>();
                asc_vf_call<VFVarAllSquareEps<D_T, kNeedCast>>(
                    reinterpret_cast<__ubuf__ D_T*>(invLocal.GetPhyAddr()),
                    tmpBase, static_cast<uint32_t>(rCntCur) * static_cast<uint32_t>(aUFA), eps);
                inQue1_.FreeTensor(invLocal);

                LocalTensor<D_T> mLocal = inQue2_.AllocTensor<D_T>();
                LocalTensor<D_T> bLocal = inQue3_.AllocTensor<D_T>();
                DataCopyPad(mLocal, gmMeanAll_[PreReduceGmOff(ri, gmAiOff)], cp, {false, 0, 0, 0});
                DataCopyPad(bLocal, gmMeanBc_[PreReduceGmOff(ri, gmAiOff)], cp, {false, 0, 0, 0});
                inQue2_.EnQue(mLocal); inQue3_.EnQue(bLocal);
                mLocal = inQue2_.DeQue<D_T>(); bLocal = inQue3_.DeQue<D_T>();
                asc_vf_call<VFMeanVarSum<D_T, kNeedCast>>(
                    reinterpret_cast<__ubuf__ D_T*>(mLocal.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ D_T*>(bLocal.GetPhyAddr()),
                    tmpBase, static_cast<uint32_t>(rCntCur) * static_cast<uint32_t>(aUFA));
                inQue2_.FreeTensor(mLocal); inQue3_.FreeTensor(bLocal);

                LocalTensor<D_T> cLocal = inQue1_.AllocTensor<D_T>();
                DataCopyPad(cLocal, gmCountAll_[PreReduceGmOff(ri, gmAiOff)], cp, {false, 0, 0, 0});
                inQue1_.EnQue(cLocal);
                cLocal = inQue1_.DeQue<D_T>();
                asc_vf_call<VFMeanVarCount<D_T, kNeedCast>>(
                    reinterpret_cast<__ubuf__ D_T*>(cLocal.GetPhyAddr()),
                    tmpBase, static_cast<uint32_t>(rCntCur) * static_cast<uint32_t>(aUFA));
                inQue1_.FreeTensor(cLocal);
            }

            // ReduceSum + UpdateCache
            {
                LocalTensor<float> src = tmpBuf;
                LocalTensor<float> dst = tmpBuf[f32PerSlot_];
                uint32_t shape[] = {
                    static_cast<uint32_t>(rCntCur),
                    static_cast<uint32_t>(aUFA)};
                ReduceSum<ComputeT, Pattern::Reduce::RA, true>(dst, src, shape, true);

                int64_t cacheID = static_cast<int64_t>(GetCacheID(ri));
                asc_vf_call<VFUpdateCache>(
                    tmpBase + f32PerSlot_, cacheBase,
                    static_cast<int32_t>(aUFA), static_cast<uint16_t>(cacheID));
            }
        }

        // ============================================================
        // Post-reduce: compute outputs
        // ============================================================
        int64_t treeDepth = static_cast<int64_t>(CalLog2(bisectionPos64)) + 1;
        int64_t cacheRootOff = (treeDepth - 1) * td_->aUbFactorAlign;
        int64_t gmPostOff = PostReduceGmOff(ai);
        int64_t postBytes = aCntCur * static_cast<int64_t>(sizeof(D_T));

        // Load count_sum (via inQue2_)
        LocalTensor<D_T> csLocal = inQue2_.AllocTensor<D_T>();
        {
            DataCopyParams cp;
            cp.blockCount = 1;
            cp.blockLen = static_cast<uint16_t>(postBytes);
            cp.srcStride = 0; cp.dstStride = 0;
            DataCopyPad(csLocal, gmCountSum_[gmPostOff], cp, {false, 0, 0, 0});
        }
        inQue2_.EnQue(csLocal);
        csLocal = inQue2_.DeQue<D_T>();

        // Compute invert_std + save var_sum_count to tmpBuf
        LocalTensor<D_T> outInvLocal = outQue1_.AllocTensor<D_T>();
        {
            asc_vf_call<VFPostReduceInvertStd<D_T, kNeedCast>>(
                cacheBase + cacheRootOff,
                reinterpret_cast<__ubuf__ D_T*>(csLocal.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(outInvLocal.GetPhyAddr()),
                tmpBase,
                static_cast<uint32_t>(aCntCur), eps);
        }

        // Load running_var (via inQue3_)
        LocalTensor<D_T> rvLocal = inQue3_.AllocTensor<D_T>();
        {
            DataCopyParams cp;
            cp.blockCount = 1;
            cp.blockLen = static_cast<uint16_t>(postBytes);
            cp.srcStride = 0; cp.dstStride = 0;
            DataCopyPad(rvLocal, gmRunningVar_[gmPostOff], cp, {false, 0, 0, 0});
        }
        inQue3_.EnQue(rvLocal);
        rvLocal = inQue3_.DeQue<D_T>();

        // Compute running_var_update
        LocalTensor<D_T> outRVLocal = outQue2_.AllocTensor<D_T>();
        {
            asc_vf_call<VFPostReduceRunningVar<D_T, kNeedCast>>(
                tmpBase,
                reinterpret_cast<__ubuf__ D_T*>(csLocal.GetPhyAddr()),
                reinterpret_cast<__ubuf__ D_T*>(rvLocal.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(outRVLocal.GetPhyAddr()),
                static_cast<uint32_t>(aCntCur), mom);
        }

        inQue3_.FreeTensor(rvLocal);
        inQue2_.FreeTensor(csLocal);

        // Copy out
        outQue1_.EnQue(outInvLocal);
        outQue2_.EnQue(outRVLocal);
        {
            LocalTensor<D_T> oi = outQue1_.DeQue<D_T>();
            DataCopyParams cp;
            cp.blockCount = 1;
            cp.blockLen = static_cast<uint16_t>(postBytes);
            cp.srcStride = 0; cp.dstStride = 0;
            DataCopyPad(gmInvertStd_[gmPostOff], oi, cp);
            outQue1_.FreeTensor(oi);
        }
        {
            LocalTensor<D_T> orv = outQue2_.DeQue<D_T>();
            DataCopyParams cp;
            cp.blockCount = 1;
            cp.blockLen = static_cast<uint16_t>(postBytes);
            cp.srcStride = 0; cp.dstStride = 0;
            DataCopyPad(gmRunningVarUpdate_[gmPostOff], orv, cp);
            outQue2_.FreeTensor(orv);
        }
    }

    tmpQue_.FreeTensor(tmpBuf);
    cacheQue_.FreeTensor(cacheBuf);
}

#endif // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_NORMAL_H_
