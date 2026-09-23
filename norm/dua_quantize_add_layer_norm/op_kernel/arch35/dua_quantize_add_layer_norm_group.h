/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dua_quantize_add_layer_norm_group.h
 * \brief Group branch kernel: A x R 2D multi-core split with two-phase cross-core merge
 */
#ifndef DUA_QUANTIZE_ADD_LAYER_NORM_GROUP_H_
#define DUA_QUANTIZE_ADD_LAYER_NORM_GROUP_H_

#include "kernel_operator.h"
#include "dua_quantize_add_layer_norm_tiling_data.h"
#include "dua_quantize_add_layer_norm_base.h"   // 复用同 namespace 的 VF impl / CastTrait / 常量 / CeilAlign

namespace NsDuaQuantizeAddLayerNorm {

using namespace AscendC;

// 本地 CeilDiv；CeilAlign 复用 base.h
__aicore__ inline int64_t CeilDiv(int64_t v, int64_t d) { return (d <= 0) ? v : ((v + d - 1) / d); }

// ─────────────────────────── Kernel 类───────────────────────────
template <typename D_T, bool IS_MUL_MODE>
class DuaQuantizeAddLayerNormGroupKernel {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta, GM_ADDR bias,
                                GM_ADDR scales1, GM_ADDR scales2, GM_ADDR zp1, GM_ADDR zp2,
                                GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR workspace,
                                const DuaQuantizeAddLayerNormTilingData* td);
    __aicore__ inline void ProcessGroup();

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> preReduceResult_;    // preBufSize（r1P2/r2P2 复用 RA 搬入）
    TBuf<TPosition::VECCALC> preReduceResultTail_;
    TBuf<TPosition::VECCALC> cacheBuf_;           // 16KB
    TBuf<TPosition::VECCALC> ubMu_;               // redBufSize（r9：MTE2 自 ws_mean 载入）
    TBuf<TPosition::VECCALC> ubRstd_;             // redBufSize（r9：MTE2 自 ws_rstd 载入）
    TBuf<TPosition::VECCALC> ubPrePool_[3];
    TBuf<TPosition::VECCALC> ubPostPool_[6];
    GlobalTensor<float> wsGm_;                    // 三 region：(rGroupCnt+2)×aTotal fp32
    GlobalTensor<D_T> x1Gm_, x2Gm_, gammaGm_, betaGm_, biasGm_, scales1Gm_, scales2Gm_, zp1Gm_, zp2Gm_, xGm_;
    GlobalTensor<int8_t> y1Gm_, y2Gm_;
    const DuaQuantizeAddLayerNormTilingData* td_ = nullptr;
    int64_t rGroupCnt_ = 0;
    int64_t aTotal_ = 0;
    int64_t wsMeanOff_ = 0;   // region2 偏移（现算）
    int64_t wsRstdOff_ = 0;
    bool hasZp1_ = false;
    bool hasZp2_ = false;
    bool isTailR_ = false;
    // 四类
    int32_t evMTE2toV_ = 0;
    int32_t evVtoMTE2_ = 0;
    int32_t evVtoMTE3_ = 0;
    int32_t evMTE3toV_ = 0;

    __aicore__ inline void Phase1Process();       // r1P1
    __aicore__ inline void MergeMuToWs();         // r1P2
    __aicore__ inline void Phase2VarProcess();    // r2P1（⚠ pad 陷阱）
    __aicore__ inline void MergeRstdToWs();       // r2P2
    __aicore__ inline void PostProcess();         // post
    __aicore__ inline int64_t UnravelALoop(int64_t aLoopIdx, int64_t aIdx[MAX_PATTERN_RANK],
                                           int64_t& aSplitChunkIdx);
    __aicore__ inline int64_t UnravelRLoop(int64_t rLoopIdx, int64_t rOuterIdx[MAX_PATTERN_RANK],
                                           int64_t& rChunk, int64_t& rLen);
    __aicore__ inline uint64_t FindNearestPower2(uint64_t n);
    __aicore__ inline uint16_t GetCacheID(int64_t i);
    __aicore__ inline int64_t CalLog2(uint64_t v);
    // ── 搬运/归约/缓存/清零 段内辅助（复用 base 布局契约）──
    __aicore__ inline void DoCopyInMainG(int64_t gmOff, int64_t aLen, int64_t rLen,
                                         GlobalTensor<D_T>& srcGm, TBuf<TPosition::VECCALC>& dst);
    __aicore__ inline void DoCopyInParamG(int64_t rOff, int64_t aLen, int64_t rLen,
                                          GlobalTensor<D_T>& paramGm, TBuf<TPosition::VECCALC>& dst);
    template <typename ET>
    __aicore__ inline void DoCopyOutMainG(const LocalTensor<ET>& src, GlobalTensor<ET> dstGm,
                                          int64_t aLen, int64_t rLen);
    __aicore__ inline void ReduceIntoG(LocalTensor<float> dstT, TBuf<TPosition::VECCALC>& srcBuf, int64_t laneA);
    __aicore__ inline void DoCachingG(uint16_t cacheID, int64_t laneA, int64_t levelStride);
    __aicore__ inline void ClearPadG(__ubuf__ float* base, int64_t rLen);
    __aicore__ inline void ClearBurstPadG(__ubuf__ float* base, int64_t rLen);
};

// ─────────────────────────── Init ───────────────────────────
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::Init(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta, GM_ADDR bias,
    GM_ADDR scales1, GM_ADDR scales2, GM_ADDR zp1, GM_ADDR zp2,
    GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR workspace,
    const DuaQuantizeAddLayerNormTilingData* td)
{
    td_ = td;
    rGroupCnt_ = td_->rGroupCnt;
    aTotal_ = td_->aDim;
    wsMeanOff_ = rGroupCnt_ * aTotal_;              // region2 mean 偏移
    wsRstdOff_ = (rGroupCnt_ + 1) * aTotal_;        // region2 rstd 偏移
    hasZp1_ = (td_->hasZp1 != 0);
    hasZp2_ = (td_->hasZp2 != 0);
    isTailR_ = (td_->axisNum % 2 == 0);

    x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(x1));
    x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(x2));
    gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(gamma));
    betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(beta));
    biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(bias));
    scales1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(scales1));
    scales2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(scales2));
    if (hasZp1_) zp1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(zp1));
    if (hasZp2_) zp2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(zp2));
    y1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y1));
    y2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y2));
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(x));
    wsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));   // 三 region 基址

    pipe_.InitBuffer(preReduceResult_, td_->preBufSize);
    pipe_.InitBuffer(preReduceResultTail_, td_->preBufSize);
    pipe_.InitBuffer(cacheBuf_, td_->cacheBufUbSize);
    pipe_.InitBuffer(ubMu_, td_->redBufSize);
    pipe_.InitBuffer(ubRstd_, td_->redBufSize);
    for (int32_t k = 0; k < 3; k++) pipe_.InitBuffer(ubPrePool_[k], td_->preBufSize);
    for (int32_t k = 0; k < 6; k++) pipe_.InitBuffer(ubPostPool_[k], td_->postBufSize);

    evMTE2toV_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    evVtoMTE2_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    evVtoMTE3_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    evMTE3toV_ = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    // SetScheduleMode(1) 由 host 落
}

// ─────────────────────────── ProcessGroup（五段 + 4×SyncAll）─────────────
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::ProcessGroup()
{
    Phase1Process();     // r1P1：A×W 2D 满核 → ws_psum
    SyncAll();           // S55 B1
    MergeMuToWs();       // r1P2：A 切 merge → ws_mean
    SyncAll();           // S56 B2
    Phase2VarProcess();  // r2P1：A×W 2D 满核 → ws_pvar
    SyncAll();           // S57 B3
    MergeRstdToWs();     // r2P2：A 切 merge → ws_rstd
    SyncAll();           // S58 B4
    PostProcess();       // post：A×W 2D 满核 → 三输出
}

// ─────────────────────────── 索引解码 ───────────────────────────
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline int64_t DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::UnravelALoop(
    int64_t aLoopIdx, int64_t aIdx[MAX_PATTERN_RANK], int64_t& aSplitChunkIdx)
{
    aSplitChunkIdx = aLoopIdx % td_->aSplitChunkCnt;
    int64_t rest = aLoopIdx / td_->aSplitChunkCnt;
    int64_t gmOff = aSplitChunkIdx * td_->aUbFactor * td_->axisStride[td_->aSplitIdx];
    for (int32_t k = td_->aSplitIdx - 2; k >= 0; k -= 2) {
        aIdx[k] = rest % td_->axisShape[k];
        rest /= td_->axisShape[k];
        gmOff += aIdx[k] * td_->axisStride[k];
    }
    return gmOff;
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline int64_t DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::UnravelRLoop(
    int64_t rLoopIdx, int64_t rOuterIdx[MAX_PATTERN_RANK], int64_t& rChunk, int64_t& rLen)
{
    const int64_t rChunkCnt = CeilDiv(td_->axisShape[td_->rSplitIdx], td_->rUbFactor);
    rChunk = rLoopIdx % rChunkCnt;
    int64_t rest = rLoopIdx / rChunkCnt;
    int64_t gmOff = rChunk * td_->rUbFactor * td_->axisStride[td_->rSplitIdx];
    for (int32_t k = td_->rSplitIdx - 2; k >= 1; k -= 2) {
        rOuterIdx[k] = rest % td_->axisShape[k];
        rest /= td_->axisShape[k];
        gmOff += rOuterIdx[k] * td_->axisStride[k];
    }
    const int64_t tail = td_->axisShape[td_->rSplitIdx] - rChunk * td_->rUbFactor;
    rLen = (tail < td_->rUbFactor) ? tail : td_->rUbFactor;      // tail-R validLen
    return gmOff;
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline uint64_t DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::FindNearestPower2(uint64_t n)
{
    if (n <= 2) {
        return 1;                           // 严格小于 n 的最大 2 幂
    }
    uint64_t p = 1;
    while (p * 2 < n) {
        p *= 2;
    }
    return p;
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline uint16_t DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::GetCacheID(int64_t i)
{
    return static_cast<uint16_t>(__builtin_popcountll(static_cast<unsigned long long>(i ^ (i + 1))) - 1);
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline int64_t DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::CalLog2(uint64_t v)
{
    return static_cast<int64_t>(63 - __builtin_clzll(v));
}

// VF7 变体（group r2P1）：preRes 已含 x_f32（且 pad 列已清零）→ xc=x_f32−mu(BRC) → xc²（就地）。
// 与 base 的 VF7CenterImpl 区别：不重算 x_f32（group r2P1 先 VF1 算 x_f32、清 pad，再调本 VF）
// 保证 pad 列在减 μ 前为 0、平方后为 μ²？——不：pad 列 x_f32=0，(0−μ)²=μ² 会污染。
// 故本 VF 对 pad 列用 rLen 掩码：仅 valid 列 [0,rLen) 做 xc²，pad 列写 0（避免 μ² 污染部分方差）。
// 前置约定：调用前 preRes 的 pad 列已由 ClearPadG 清零；本 VF 仅对 valid 列 [0,validR) 计算 xc² 并写回
// pad 列用 validInLane 掩码跳过写（保持 ClearPadG 写入的 0），从而避免 (0−μ)²=μ² 污染部分方差。
// mu 回扩循环契约（同 base）：外层每轮一行、行索引=轮号、行内按 kRepF32 分块。
// 布局分派走模板参数 IS_TAIL_R（VF 内禁运行时 if/else，vf-programming-rules ）。
// 本 VF 另含 valid 列语义：仅写行内 valid 列 [0,validR)，pad 列保持 ClearPadG 写入的 0。
// 为免运行期分支，pad/越界块改用零 mask（mask=0 时 StoreAlign 不写），而非 continue。
template <typename D_T, bool IS_TAIL_R>
__simd_vf__ inline void VF7SqFromXfImpl(__ubuf__ float* xf, __ubuf__ float* mu, __ubuf__ float* out,
                                        uint16_t rowCnt, uint32_t rowW, uint32_t validR)
{
    AscendC::Reg::RegTensor<float> vXF, vMu, vRes;
    AscendC::Reg::MaskReg mask;
    const uint16_t rowRep = static_cast<uint16_t>((rowW + kRepF32 - 1) / kRepF32);
    for (uint16_t r = 0; r < rowCnt; ++r) {
        int32_t rowOff = static_cast<int32_t>(r) * static_cast<int32_t>(rowW);
        if constexpr (IS_TAIL_R) {
            // 行索引 = 轮号 r：整行共用，标量广播与按行广播在此无条件等价
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(vMu, mu + r);
        }
        for (uint16_t j = 0; j < rowRep; ++j) {
            const uint32_t colInRow = static_cast<uint32_t>(j) * kRepF32;   // 行内列起点（每行重算）
            int32_t off = rowOff + static_cast<int32_t>(colInRow);
            // 本 lane 内 valid 元素数：pad 列 → 0（零 mask，不写，保留 ClearPadG 的 0）
            const uint32_t laneCnt    = (rowW   - colInRow < kRepF32) ? (rowW   - colInRow) : kRepF32;
            const uint32_t validInLane = (colInRow < validR)
                ? ((validR - colInRow < kRepF32) ? (validR - colInRow) : kRepF32) : 0;
            uint32_t maskCnt = (validInLane < laneCnt) ? validInLane : laneCnt;   // 可为 0
            mask = AscendC::Reg::UpdateMask<float>(maskCnt);   // 显式计数（本 VF 专用，非行内递减链）
            if constexpr (!IS_TAIL_R) {
                AscendC::Reg::LoadAlign(vMu, mu + off);       // A 在内：mu 沿 off 连续
            }
            AscendC::Reg::LoadAlign(vXF, xf + off);
            AscendC::Reg::Sub(vRes, vXF, vMu, mask);         // xc = x_f32 − mu（仅 valid lane）
            AscendC::Reg::Mul(vRes, vRes, vRes, mask);        // xc²
            AscendC::Reg::StoreAlign(out + off, vRes, mask);  // 仅写 valid 列，pad 列保持 0
        }
    }
}

// ─────────────── 五段函数体实现（r1P1/r2P1/post 为 A×W 2D 满核段，r1P2/r2P2 为 A 切 merge 轻段）───────────────

// ── 2D 满核段 R 方向大小组分配（；rGroupCnt 组，禁 CeilDiv 截断防空组）──
// 返回本核(rChunkIdx)在 R 方向的 [rStart, rStart+rCount)；越界返回 rCount=0（4b 防御早退）。
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void GroupRRange(int64_t rOuter, int64_t rGroupCnt, int64_t rChunkIdx,
                                   int64_t& rStart, int64_t& rCount)
{
    const int64_t rSmall = (rGroupCnt > 0) ? (rOuter / rGroupCnt) : rOuter;
    const int64_t rBig   = (rGroupCnt > 0) ? (rOuter % rGroupCnt) : 0;
    const int64_t rBigLoop = rSmall + (rBig > 0 ? 1 : 0);
    if (rChunkIdx < rBig) {
        rStart = rChunkIdx * rBigLoop;
        rCount = rBigLoop;
    } else {
        rStart = rBig * rBigLoop + (rChunkIdx - rBig) * rSmall;
        rCount = rSmall;
    }
    if (rStart >= rOuter) rCount = 0;               // 4b：防御早退（理论不可达）
    else if (rStart + rCount > rOuter) rCount = rOuter - rStart;
}

// ── 段内辅助定义（主数据 2D 转置装入 / [W] 参数 NDDMA A 广播 / 三输出写回 / ReduceSum / DoCaching / pad清零）──
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::DoCopyInMainG(
    int64_t gmOff, int64_t aLen, int64_t rLen, GlobalTensor<D_T>& srcGm, TBuf<TPosition::VECCALC>& dst)
{
    const int64_t dtBytes = static_cast<int64_t>(sizeof(D_T));
    DataCopyExtParams ext{};
    ext.blockCount = static_cast<uint16_t>(aLen);
    ext.blockLen   = static_cast<uint32_t>(rLen * dtBytes);
    ext.srcStride  = static_cast<uint32_t>((td_->rDim - rLen) * dtBytes);
    const int64_t rowBytes  = td_->rUbFactorAlign * dtBytes;
    const int64_t copyBytes = CeilAlign(rLen * dtBytes, static_cast<int64_t>(kBlockBytes));
    ext.dstStride  = static_cast<uint32_t>((rowBytes - copyBytes) / static_cast<int64_t>(kBlockBytes));
    ext.rsv = 0;
    DataCopyPadExtParams<D_T> pad{false, 0, 0, 0};
    DataCopyPad(dst.Get<D_T>(), srcGm[gmOff], ext, pad);
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::DoCopyInParamG(
    int64_t rOff, int64_t aLen, int64_t rLen, GlobalTensor<D_T>& paramGm, TBuf<TPosition::VECCALC>& dst)
{
    NdDmaLoopInfo<2> loopInfo{
        {1, 0},
        {1, static_cast<uint32_t>(td_->rUbFactorAlign)},
        {static_cast<uint32_t>(rLen), static_cast<uint32_t>(aLen)},
        {0, 0}, {0, 0}};
    NdDmaParams<D_T, 2> params{loopInfo, 0};
    NdDmaDci();
    DataCopy<D_T, 2>(dst.Get<D_T>(), paramGm[rOff], params);
}

template <typename D_T, bool IS_MUL_MODE>
template <typename ET>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::DoCopyOutMainG(
    const LocalTensor<ET>& src, GlobalTensor<ET> dstGm, int64_t aLen, int64_t rLen)
{
    const int64_t etBytes = static_cast<int64_t>(sizeof(ET));
    DataCopyExtParams out{};
    out.blockCount = static_cast<uint16_t>(aLen);
    out.blockLen   = static_cast<uint32_t>(rLen * etBytes);
    const int64_t rowBytes  = td_->rUbFactorAlign * static_cast<int64_t>(sizeof(D_T));
    const int64_t copyBytes = CeilAlign(rLen * etBytes, static_cast<int64_t>(kBlockBytes));
    out.srcStride  = static_cast<uint32_t>((rowBytes - copyBytes) / static_cast<int64_t>(kBlockBytes));
    out.dstStride  = static_cast<uint32_t>((td_->rDim - rLen) * etBytes);
    out.rsv = 0;
    DataCopyPad(dstGm[0], src, out);
}

// ReduceSum 到调用方指定的 UB 目标：
// dst 由调用方传入带槽偏移的 LocalTensor（cache[GetCacheID(i)] 或 tail scratch）。
// 若统一落 cache[0]，二分树除 cid==0 外会读到陈旧值。
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::ReduceIntoG(
    LocalTensor<float> dstT, TBuf<TPosition::VECCALC>& srcBuf, int64_t laneA)
{
    const uint32_t rowF32 = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
    if (isTailR_) {
        uint32_t srcShape[2] = {static_cast<uint32_t>(laneA), rowF32};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
            dstT, srcBuf.Get<float>(), preReduceResultTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
    } else {
        uint32_t srcShape[2] = {rowF32, static_cast<uint32_t>(laneA)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
            dstT, srcBuf.Get<float>(), preReduceResultTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
    }
}

template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::DoCachingG(
    uint16_t cacheID, int64_t laneA, int64_t levelStride)
{
    const uint32_t laneN = static_cast<uint32_t>(laneA);
    const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride);
    const uint16_t repeatTime = static_cast<uint16_t>((laneN + kRepF32U - 1) / kRepF32U);
    __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
    asc_vf_call<DoCachingVfImpl>(cachePtr, laneN, static_cast<uint32_t>(levelStride), levelOff, repeatTime, cacheID);
}

// VF2 ExtensionPad 清零（partial chunk）——按 isTailR_ 分形态（与 base 一致）。
// tail-R：逐 A entry 清行尾 [CeilAlign(rLen), rUbFactorAlign)；tail-A：线性清 [rLen, rUbFactor)×cell。
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::ClearPadG(
    __ubuf__ float* base, int64_t rLen)
{
    // 门控同 base：按区间判空（tiling Step 2d 抬高
    // rUbFactorAlign ≥32 后，[rLen, rUbFactorAlign) 成为非空 pad 区，漏清污染 mu/rstd）。
    if (rLen >= td_->rUbFactorAlign) return;
    if (isTailR_) {
        const uint32_t aBundleEntries = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
        const uint32_t innerRPA   = static_cast<uint32_t>(td_->innerRProdAlign);
        const uint32_t rLenInner  = static_cast<uint32_t>(rLen) * innerRPA;
        const uint32_t extStart   = (rLenInner + kBlockF32 - 1) / kBlockF32 * kBlockF32;
        const uint32_t aStride    = static_cast<uint32_t>(td_->rUbFactorAlign) * innerRPA;
        if (extStart >= aStride) return;
        const uint32_t extLanes = aStride - extStart;
        const uint32_t repPerA  = (extLanes + kRepF32 - 1) / kRepF32;
        asc_vf_call<ClearChunkExtTailRVfImpl>(base, extStart, aStride, extLanes,
                                              static_cast<uint16_t>(aBundleEntries),
                                              static_cast<uint16_t>(repPerA));
    } else {
        const uint32_t cellElems = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign
                                                         * td_->innerRProdAlign);
        const uint32_t startElem = static_cast<uint32_t>(rLen) * cellElems;
        const uint32_t totalClear = (static_cast<uint32_t>(td_->rUbFactor) - static_cast<uint32_t>(rLen)) * cellElems;
        if (totalClear == 0) return;
        const uint32_t repCount = (totalClear + kRepF32 - 1) / kRepF32;
        asc_vf_call<ClearChunkExtTailAVfImpl>(base, startElem, totalClear, static_cast<uint16_t>(repCount));
    }
}

// VF3 InnerBurstTailPad 清零——group 侧同样需要 burst 尾块 pad 清零。
// 仅 tail-R 且 validR 非 block 对齐时触发（与 base 同判据）。
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::ClearBurstPadG(
    __ubuf__ float* base, int64_t rLen)
{
    if (!isTailR_) return;
    const uint32_t bsInput = static_cast<uint32_t>(kBlockBytes) / static_cast<uint32_t>(sizeof(D_T));
    const uint32_t validR  = static_cast<uint32_t>(rLen);
    if (bsInput == 0 || validR % bsInput == 0) return;
    const uint32_t rowStride  = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
    const uint32_t rowCnt     = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
    const uint32_t padEndInRow = ((validR + bsInput - 1) / bsInput) * bsInput;
    const uint32_t partialBlockIdx = validR / kBlockF32;
    const uint32_t partialStartInBlock = validR % kBlockF32;
    const uint32_t padEnd = padEndInRow - partialBlockIdx * kBlockF32;
    asc_vf_call<ClearInnerBurstTailPadVfImpl>(base, static_cast<uint16_t>(rowCnt),
                                              static_cast<int32_t>(rowStride),
                                              static_cast<int32_t>(partialBlockIdx * kBlockF32),
                                              padEnd, partialStartInBlock);
}

// ─────────────────────────── r1P1 Phase1Process───────────────────────────
// A×W 2D 满核：partial Σ(x1+x2+bias) 二分树 → ws_psum（region1 [rGroupCnt, aTotal]）。
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::Phase1Process()
{
    const int64_t blockIdx = GetBlockIdx();
    const int64_t rChunkCnt = CeilDiv(td_->axisShape[td_->rSplitIdx], td_->rUbFactor);   // 总 R chunk 数
    const int64_t aOuter    = td_->aSplitChunkCnt;                                        // A 方向 tile 数
    if (blockIdx >= aOuter * rGroupCnt_) return;                                          // 4b 防御早退
    const int64_t aChunkIdx = blockIdx % aOuter;
    const int64_t rGroupIdx = blockIdx / aOuter;

    int64_t rStart;
    int64_t rCount;
    GroupRRange<D_T, IS_MUL_MODE>(rChunkCnt, rGroupCnt_, rGroupIdx, rStart, rCount);
    if (rCount <= 0) return;

    const int64_t a0   = aChunkIdx * td_->aUbFactor;
    const int64_t aLen = min(td_->aUbFactor, aTotal_ - a0);
    const int64_t laneA = td_->aUbFactor * td_->innerAProdAlign;
    const int64_t levelStride = CeilAlign(laneA, static_cast<int64_t>(kBlockF32));
    const uint32_t total = static_cast<uint32_t>(laneA * td_->rUbFactorAlign * td_->innerRProdAlign);
    const uint16_t rep   = static_cast<uint16_t>((total + kRepF32U - 1) / kRepF32U);
    const int64_t bisectionPos  = static_cast<int64_t>(FindNearestPower2(static_cast<uint64_t>(rCount)));
    const int64_t bisectionTail = rCount - bisectionPos;

    __ubuf__ D_T* t1 = reinterpret_cast<__ubuf__ D_T*>(ubPrePool_[0].Get<D_T>().GetPhyAddr());
    __ubuf__ D_T* t2 = reinterpret_cast<__ubuf__ D_T*>(ubPrePool_[1].Get<D_T>().GetPhyAddr());
    __ubuf__ D_T* tb = reinterpret_cast<__ubuf__ D_T*>(ubPrePool_[2].Get<D_T>().GetPhyAddr());
    __ubuf__ float* preRes = reinterpret_cast<__ubuf__ float*>(preReduceResult_.Get<float>().GetPhyAddr());
    __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
    const uint16_t repA = static_cast<uint16_t>((laneA + kRepF32U - 1) / kRepF32U);

    for (int64_t i = 0; i < bisectionPos; ++i) {
        const int64_t rIdxMain = rStart + i;
        const int64_t rOffMain = rIdxMain * td_->rUbFactor;
        const int64_t rLenMain = min(td_->rUbFactor, td_->axisShape[td_->rSplitIdx] - rOffMain);
        const int64_t gmMain = a0 * td_->rDim + rOffMain;
        DoCopyInMainG(gmMain, aLen, rLenMain, x1Gm_, ubPrePool_[0]);
        DoCopyInMainG(gmMain, aLen, rLenMain, x2Gm_, ubPrePool_[1]);
        DoCopyInParamG(rOffMain, aLen, rLenMain, biasGm_, ubPrePool_[2]);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
        asc_vf_call<VF1PreImpl<D_T>>(t1, t2, tb, preRes, total, rep);
        ClearPadG(preRes, rLenMain);
        ClearBurstPadG(preRes, rLenMain);   // VF3

        const uint16_t cacheID = GetCacheID(i);
        const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride);
        ReduceIntoG(cacheBuf_.Get<float>()[levelOff], preReduceResult_, laneA);

        if (i < bisectionTail) {                     // Phase A 尾块配对
            const int64_t rIdxT = rStart + i + bisectionPos;
            const int64_t rOffT = rIdxT * td_->rUbFactor;
            const int64_t rLenT = min(td_->rUbFactor, td_->axisShape[td_->rSplitIdx] - rOffT);
            const int64_t gmT = a0 * td_->rDim + rOffT;
            DoCopyInMainG(gmT, aLen, rLenT, x1Gm_, ubPrePool_[0]);
            DoCopyInMainG(gmT, aLen, rLenT, x2Gm_, ubPrePool_[1]);
            DoCopyInParamG(rOffT, aLen, rLenT, biasGm_, ubPrePool_[2]);
            SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
            asc_vf_call<VF1PreImpl<D_T>>(t1, t2, tb, preRes, total, rep);
            ClearPadG(preRes, rLenT);
            ClearBurstPadG(preRes, rLenT);   // VF3
            __ubuf__ float* tailPtr = reinterpret_cast<__ubuf__ float*>(ubRstd_.Get<float>().GetPhyAddr());
            ReduceIntoG(ubRstd_.Get<float>(), preReduceResult_, laneA);
            asc_vf_call<AccumIntoImpl>(cachePtr + levelOff, tailPtr, static_cast<uint32_t>(laneA), repA);
        }
        DoCachingG(cacheID, laneA, levelStride);
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2_); WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
    }
    // 树根 → ws_psum[rGroupIdx, a0..a0+aLen)（region1 1D dense valid）
    const int32_t rootOff = static_cast<int32_t>(CalLog2(static_cast<uint64_t>(bisectionPos))) *
                            static_cast<int32_t>(levelStride);
    SetFlag<HardEvent::V_MTE3>(evVtoMTE3_); WaitFlag<HardEvent::V_MTE3>(evVtoMTE3_);
    DataCopyExtParams o{}; o.blockCount = 1; o.blockLen = static_cast<uint32_t>(aLen * sizeof(float));
    o.srcStride = 0; o.dstStride = 0; o.rsv = 0;
    DataCopyPad(wsGm_[rGroupIdx * aTotal_ + a0], cacheBuf_.Get<float>()[rootOff], o);
    SetFlag<HardEvent::MTE3_V>(evMTE3toV_); WaitFlag<HardEvent::MTE3_V>(evMTE3toV_);
}

// ─────────────────────────── r1P2 MergeMuToWs───────────────────────────
// A 切 merge：ws_psum(RA, blockCount=rGroupCnt) → ReduceSum(RA) → VF6 mu=×invRTotal → ws_mean(region2)。
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::MergeMuToWs()
{
    const int64_t blockIdx = GetBlockIdx();
    const int64_t preInElems = td_->preBufSize / static_cast<int64_t>(sizeof(float));
    const int64_t bsF32 = kBlockBytes / static_cast<int64_t>(sizeof(float));
    int64_t aUbP2 = (rGroupCnt_ > 0) ? (preInElems / rGroupCnt_) : preInElems;
    if (aUbP2 >= bsF32) aUbP2 = (aUbP2 / bsF32) * bsF32;
    aUbP2 = min(aUbP2, aTotal_);
    if (aUbP2 <= 0) aUbP2 = bsF32;
    const int64_t aChunkCntP2 = CeilDiv(aTotal_, aUbP2);
    const int64_t usedCore = td_->usedCoreNum > 0 ? td_->usedCoreNum : 1;
    // 大小核 A 切分区间
    const int64_t small = aChunkCntP2 / usedCore;
    const int64_t big = aChunkCntP2 % usedCore;
    int64_t aStart;
    int64_t aEnd;
    if (blockIdx < big) {
        aStart = blockIdx * (small + 1);
        aEnd = aStart + (small + 1);
    } else {
        aStart = big * (small + 1) + (blockIdx - big) * small;
        aEnd = aStart + small;
    }

    __ubuf__ float* preRes = reinterpret_cast<__ubuf__ float*>(preReduceResult_.Get<float>().GetPhyAddr());
    __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
    __ubuf__ float* mu = reinterpret_cast<__ubuf__ float*>(ubMu_.Get<float>().GetPhyAddr());

    for (int64_t ac = aStart; ac < aEnd; ++ac) {
        const int64_t aOff = ac * aUbP2;
        const int64_t aLen = min(aUbP2, aTotal_ - aOff);
        if (aLen <= 0) break;
        const int64_t aLenUb = CeilAlign(aLen, bsF32);
        // CopyIn ws_psum RA：blockCount=rGroupCnt，每行 aLen 个 fp32，行距 aTotal（region1）
        DataCopyExtParams e{}; e.blockCount = static_cast<uint16_t>(rGroupCnt_);
        e.blockLen = static_cast<uint32_t>(aLen * sizeof(float));
        e.srcStride = static_cast<uint32_t>((aTotal_ - aLen) * sizeof(float));
        e.dstStride = static_cast<uint32_t>((aLenUb - aLen) * sizeof(float) / kBlockBytes);
        e.rsv = 0;
        DataCopyPadExtParams<float> p{false, 0, 0, 0};
        DataCopyPad(preReduceResult_.Get<float>(), wsGm_[aOff], e, p);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
        // ReduceSum RA：src[rGroupCnt, aLenUb] → dst[aLenUb]（cache[0]）
        uint32_t srcShape[2] = {static_cast<uint32_t>(rGroupCnt_), static_cast<uint32_t>(aLenUb)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
            cacheBuf_.Get<float>(), preReduceResult_.Get<float>(),
            preReduceResultTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2_); WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
        const uint16_t repA = static_cast<uint16_t>((aLenUb + kRepF32U - 1) / kRepF32U);
        asc_vf_call<VF6MuImpl>(cachePtr, mu, td_->invRTotal, static_cast<uint32_t>(aLenUb), repA);   // mu=Σ×1/W
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3_); WaitFlag<HardEvent::V_MTE3>(evVtoMTE3_);
        DataCopyExtParams o{}; o.blockCount = 1; o.blockLen = static_cast<uint32_t>(aLen * sizeof(float));
        o.srcStride = 0; o.dstStride = 0; o.rsv = 0;
        DataCopyPad(wsGm_[wsMeanOff_ + aOff], ubMu_.Get<float>(), o);
        SetFlag<HardEvent::MTE3_V>(evMTE3toV_); WaitFlag<HardEvent::MTE3_V>(evMTE3toV_);
    }
}

// ─────────────────────────── r2P1 Phase2VarProcess（，⚠ pad 陷阱）───────────────────────────
// A×W 2D 满核：载 ws_mean→ubMu；重读重算 x_f32 → xc=x_f32−mu → 清pad → 平方 → 二分树 → ws_pvar(region1 别名)。
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::Phase2VarProcess()
{
    const int64_t blockIdx = GetBlockIdx();
    const int64_t rChunkCnt = CeilDiv(td_->axisShape[td_->rSplitIdx], td_->rUbFactor);
    const int64_t aOuter = td_->aSplitChunkCnt;
    if (blockIdx >= aOuter * rGroupCnt_) return;
    const int64_t aChunkIdx = blockIdx % aOuter;
    const int64_t rGroupIdx = blockIdx / aOuter;
    int64_t rStart;
    int64_t rCount;
    GroupRRange<D_T, IS_MUL_MODE>(rChunkCnt, rGroupCnt_, rGroupIdx, rStart, rCount);
    if (rCount <= 0) return;

    const int64_t a0   = aChunkIdx * td_->aUbFactor;
    const int64_t aLen = min(td_->aUbFactor, aTotal_ - a0);
    const int64_t laneA = td_->aUbFactor * td_->innerAProdAlign;
    const int64_t levelStride = CeilAlign(laneA, static_cast<int64_t>(kBlockF32));
    const uint32_t total = static_cast<uint32_t>(laneA * td_->rUbFactorAlign * td_->innerRProdAlign);
    const uint16_t rep   = static_cast<uint16_t>((total + kRepF32U - 1) / kRepF32U);
    const uint32_t rowF32 = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
    const int64_t bisectionPos  = static_cast<int64_t>(FindNearestPower2(static_cast<uint64_t>(rCount)));
    const int64_t bisectionTail = rCount - bisectionPos;

    // 载 ws_mean[a0..) → ubMu
    DataCopyExtParams em{}; em.blockCount = 1; em.blockLen = static_cast<uint32_t>(aLen * sizeof(float));
    em.srcStride = 0; em.dstStride = 0; em.rsv = 0;
    DataCopyPadExtParams<float> pm{false, 0, 0, 0};
    DataCopyPad(ubMu_.Get<float>(), wsGm_[wsMeanOff_ + a0], em, pm);
    SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);

    __ubuf__ D_T* t1 = reinterpret_cast<__ubuf__ D_T*>(ubPrePool_[0].Get<D_T>().GetPhyAddr());
    __ubuf__ D_T* t2 = reinterpret_cast<__ubuf__ D_T*>(ubPrePool_[1].Get<D_T>().GetPhyAddr());
    __ubuf__ D_T* tb = reinterpret_cast<__ubuf__ D_T*>(ubPrePool_[2].Get<D_T>().GetPhyAddr());
    __ubuf__ float* preRes = reinterpret_cast<__ubuf__ float*>(preReduceResult_.Get<float>().GetPhyAddr());
    __ubuf__ float* mu = reinterpret_cast<__ubuf__ float*>(ubMu_.Get<float>().GetPhyAddr());
    __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
    const uint16_t repA = static_cast<uint16_t>((laneA + kRepF32U - 1) / kRepF32U);

    for (int64_t i = 0; i < bisectionPos; ++i) {
        const int64_t rOffMain = (rStart + i) * td_->rUbFactor;
        const int64_t rLenMain = min(td_->rUbFactor, td_->axisShape[td_->rSplitIdx] - rOffMain);
        const int64_t gmMain = a0 * td_->rDim + rOffMain;
        DoCopyInMainG(gmMain, aLen, rLenMain, x1Gm_, ubPrePool_[0]);
        DoCopyInMainG(gmMain, aLen, rLenMain, x2Gm_, ubPrePool_[1]);
        DoCopyInParamG(rOffMain, aLen, rLenMain, biasGm_, ubPrePool_[2]);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
        // pad 次序：pad 列必须先清零再做 (x−μ)²——否则 (0−μ)²=μ² 会污染归约。
        // 故本段先算 x_f32(VF1) → 清 pad → 再用 VF7 的"减 μ 后立即平方"一体式。
        asc_vf_call<VF1PreImpl<D_T>>(t1, t2, tb, preRes, total, rep);        // x_f32 → preRes
        ClearPadG(preRes, rLenMain);                                         // 清 x_f32 pad 列（须先于减 μ 平方）
        ClearBurstPadG(preRes, rLenMain);                                    // VF3
        // mu 回扩契约：外层每轮一行、行索引 = 轮号；布局分派走模板参数（VF 内禁运行时 if/else）
        if (isTailR_) {
            asc_vf_call<VF7SqFromXfImpl<D_T, true>>(preRes, mu, preRes,
                static_cast<uint16_t>(laneA), rowF32, static_cast<uint32_t>(rLenMain));
        } else {
            asc_vf_call<VF7SqFromXfImpl<D_T, false>>(preRes, mu, preRes,
                static_cast<uint16_t>(1), static_cast<uint32_t>(laneA), static_cast<uint32_t>(rLenMain));
        }
        const uint16_t cacheID = GetCacheID(i);
        const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride);
        ReduceIntoG(cacheBuf_.Get<float>()[levelOff], preReduceResult_, laneA);
        if (i < bisectionTail) {
            const int64_t rOffT = (rStart + i + bisectionPos) * td_->rUbFactor;
            const int64_t rLenT = min(td_->rUbFactor, td_->axisShape[td_->rSplitIdx] - rOffT);
            const int64_t gmT = a0 * td_->rDim + rOffT;
            DoCopyInMainG(gmT, aLen, rLenT, x1Gm_, ubPrePool_[0]);
            DoCopyInMainG(gmT, aLen, rLenT, x2Gm_, ubPrePool_[1]);
            DoCopyInParamG(rOffT, aLen, rLenT, biasGm_, ubPrePool_[2]);
            SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
            asc_vf_call<VF1PreImpl<D_T>>(t1, t2, tb, preRes, total, rep);
            ClearPadG(preRes, rLenT);
            ClearBurstPadG(preRes, rLenT);   // VF3
            if (isTailR_) {
                asc_vf_call<VF7SqFromXfImpl<D_T, true>>(preRes, mu, preRes,
                    static_cast<uint16_t>(laneA), rowF32, static_cast<uint32_t>(rLenT));
            } else {
                asc_vf_call<VF7SqFromXfImpl<D_T, false>>(preRes, mu, preRes,
                    static_cast<uint16_t>(1), static_cast<uint32_t>(laneA), static_cast<uint32_t>(rLenT));
            }
            __ubuf__ float* tailPtr = reinterpret_cast<__ubuf__ float*>(ubRstd_.Get<float>().GetPhyAddr());
            ReduceIntoG(ubRstd_.Get<float>(), preReduceResult_, laneA);
            asc_vf_call<AccumIntoImpl>(cachePtr + levelOff, tailPtr, static_cast<uint32_t>(laneA), repA);
        }
        DoCachingG(cacheID, laneA, levelStride);
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2_); WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
    }
    const int32_t rootOff = static_cast<int32_t>(CalLog2(static_cast<uint64_t>(bisectionPos))) *
                            static_cast<int32_t>(levelStride);
    SetFlag<HardEvent::V_MTE3>(evVtoMTE3_); WaitFlag<HardEvent::V_MTE3>(evVtoMTE3_);
    DataCopyExtParams o{}; o.blockCount = 1; o.blockLen = static_cast<uint32_t>(aLen * sizeof(float));
    o.srcStride = 0; o.dstStride = 0; o.rsv = 0;
    DataCopyPad(wsGm_[rGroupIdx * aTotal_ + a0], cacheBuf_.Get<float>()[rootOff], o);   // ws_pvar（region1 别名）
    SetFlag<HardEvent::MTE3_V>(evMTE3toV_); WaitFlag<HardEvent::MTE3_V>(evMTE3toV_);
}

// ─────────────────────────── r2P2 MergeRstdToWs───────────────────────────
// A 切 merge：ws_pvar(RA) → ReduceSum(RA) → VF8 rstd=rsqrt(Σ/W+ε) → ws_rstd(region2)。
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::MergeRstdToWs()
{
    const int64_t blockIdx = GetBlockIdx();
    const int64_t preInElems = td_->preBufSize / static_cast<int64_t>(sizeof(float));
    const int64_t bsF32 = kBlockBytes / static_cast<int64_t>(sizeof(float));
    int64_t aUbP2 = (rGroupCnt_ > 0) ? (preInElems / rGroupCnt_) : preInElems;
    if (aUbP2 >= bsF32) aUbP2 = (aUbP2 / bsF32) * bsF32;
    aUbP2 = min(aUbP2, aTotal_);
    if (aUbP2 <= 0) aUbP2 = bsF32;
    const int64_t aChunkCntP2 = CeilDiv(aTotal_, aUbP2);
    const int64_t usedCore = td_->usedCoreNum > 0 ? td_->usedCoreNum : 1;
    const int64_t small = aChunkCntP2 / usedCore;
    const int64_t big = aChunkCntP2 % usedCore;
    int64_t aStart;
    int64_t aEnd;
    if (blockIdx < big) {
        aStart = blockIdx * (small + 1);
        aEnd = aStart + (small + 1);
    } else {
        aStart = big * (small + 1) + (blockIdx - big) * small;
        aEnd = aStart + small;
    }

    __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
    __ubuf__ float* rstd = reinterpret_cast<__ubuf__ float*>(ubRstd_.Get<float>().GetPhyAddr());

    for (int64_t ac = aStart; ac < aEnd; ++ac) {
        const int64_t aOff = ac * aUbP2;
        const int64_t aLen = min(aUbP2, aTotal_ - aOff);
        if (aLen <= 0) break;
        const int64_t aLenUb = CeilAlign(aLen, bsF32);
        DataCopyExtParams e{}; e.blockCount = static_cast<uint16_t>(rGroupCnt_);
        e.blockLen = static_cast<uint32_t>(aLen * sizeof(float));
        e.srcStride = static_cast<uint32_t>((aTotal_ - aLen) * sizeof(float));
        e.dstStride = static_cast<uint32_t>((aLenUb - aLen) * sizeof(float) / kBlockBytes);
        e.rsv = 0;
        DataCopyPadExtParams<float> p{false, 0, 0, 0};
        DataCopyPad(preReduceResult_.Get<float>(), wsGm_[aOff], e, p);   // ws_pvar（region1 别名读）
        SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
        uint32_t srcShape[2] = {static_cast<uint32_t>(rGroupCnt_), static_cast<uint32_t>(aLenUb)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
            cacheBuf_.Get<float>(), preReduceResult_.Get<float>(),
            preReduceResultTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2_); WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
        const uint16_t repA = static_cast<uint16_t>((aLenUb + kRepF32U - 1) / kRepF32U);
        asc_vf_call<VF8RstdImpl>(cachePtr, rstd, td_->invRTotal, td_->epsilon,
                                 static_cast<uint32_t>(aLenUb), repA);       // rstd=rsqrt(Σ/W+ε)
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3_); WaitFlag<HardEvent::V_MTE3>(evVtoMTE3_);
        DataCopyExtParams o{}; o.blockCount = 1; o.blockLen = static_cast<uint32_t>(aLen * sizeof(float));
        o.srcStride = 0; o.dstStride = 0; o.rsv = 0;
        DataCopyPad(wsGm_[wsRstdOff_ + aOff], ubRstd_.Get<float>(), o);
        SetFlag<HardEvent::MTE3_V>(evMTE3toV_); WaitFlag<HardEvent::MTE3_V>(evMTE3toV_);
    }
}

// ─────────────────────────── post PostProcess───────────────────────────
// A×W 2D 满核：载 ws_mean/ws_rstd → 重读重算 x_f32 → 归一化 → 双路量化 → y1/y2/x。
template <typename D_T, bool IS_MUL_MODE>
__aicore__ inline void DuaQuantizeAddLayerNormGroupKernel<D_T, IS_MUL_MODE>::PostProcess()
{
    const int64_t blockIdx = GetBlockIdx();
    const int64_t rChunkCnt = CeilDiv(td_->axisShape[td_->rSplitIdx], td_->rUbFactor);
    const int64_t aOuter = td_->aSplitChunkCnt;
    if (blockIdx >= aOuter * rGroupCnt_) return;
    const int64_t aChunkIdx = blockIdx % aOuter;
    const int64_t rGroupIdx = blockIdx / aOuter;
    int64_t rStart;
    int64_t rCount;
    GroupRRange<D_T, IS_MUL_MODE>(rChunkCnt, rGroupCnt_, rGroupIdx, rStart, rCount);
    if (rCount <= 0) return;

    const int64_t a0   = aChunkIdx * td_->aUbFactor;
    const int64_t aLen = min(td_->aUbFactor, aTotal_ - a0);
    const uint32_t total = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign
                                                 * td_->rUbFactorAlign * td_->innerRProdAlign);
    const uint16_t rep = static_cast<uint16_t>((total + kRepF32U - 1) / kRepF32U);
    const uint32_t rowF32 = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
    const uint32_t laneA  = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);  // mu/rstd 行数

    // 载 ws_mean/ws_rstd → ubMu/ubRstd
    DataCopyExtParams em{}; em.blockCount = 1; em.blockLen = static_cast<uint32_t>(aLen * sizeof(float));
    em.srcStride = 0; em.dstStride = 0; em.rsv = 0;
    DataCopyPadExtParams<float> pm{false, 0, 0, 0};
    DataCopyPad(ubMu_.Get<float>(),   wsGm_[wsMeanOff_ + a0], em, pm);
    DataCopyPad(ubRstd_.Get<float>(), wsGm_[wsRstdOff_ + a0], em, pm);
    SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);

    __ubuf__ D_T*   i1 = reinterpret_cast<__ubuf__ D_T*>(ubPostPool_[0].Get<D_T>().GetPhyAddr());
    __ubuf__ D_T*   i2 = reinterpret_cast<__ubuf__ D_T*>(ubPostPool_[1].Get<D_T>().GetPhyAddr());
    __ubuf__ D_T*   i3 = reinterpret_cast<__ubuf__ D_T*>(ubPostPool_[2].Get<D_T>().GetPhyAddr());
    __ubuf__ float* o4 = reinterpret_cast<__ubuf__ float*>(ubPostPool_[3].Get<float>().GetPhyAddr());
    __ubuf__ float* o5 = reinterpret_cast<__ubuf__ float*>(ubPostPool_[4].Get<float>().GetPhyAddr());
    __ubuf__ float* o6 = reinterpret_cast<__ubuf__ float*>(ubPostPool_[5].Get<float>().GetPhyAddr());
    __ubuf__ float* mu   = reinterpret_cast<__ubuf__ float*>(ubMu_.Get<float>().GetPhyAddr());
    __ubuf__ float* rstd = reinterpret_cast<__ubuf__ float*>(ubRstd_.Get<float>().GetPhyAddr());

    for (int64_t i = 0; i < rCount; ++i) {
        const int64_t rOff = (rStart + i) * td_->rUbFactor;
        const int64_t rLen = min(td_->rUbFactor, td_->axisShape[td_->rSplitIdx] - rOff);
        const int64_t gm = a0 * td_->rDim + rOff;
        // 段首 WAR（V→MTE2）：本段首次覆写 ubPostPool_[0..2] 前，必须等上一段的 V 读完成
        // （规则：段间覆写前恒发 Set。）
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2_); WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
        // VF9：重读重算 x_f32(O4) + x_out(O6)
        DoCopyInMainG(gm, aLen, rLen, x1Gm_, ubPostPool_[0]);
        DoCopyInMainG(gm, aLen, rLen, x2Gm_, ubPostPool_[1]);
        DoCopyInParamG(rOff, aLen, rLen, biasGm_, ubPostPool_[2]);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
        __ubuf__ D_T* xo = reinterpret_cast<__ubuf__ D_T*>(ubPostPool_[5].Get<D_T>().GetPhyAddr());
        asc_vf_call<VF9RecomputeImpl<D_T>>(i1, i2, i3, o4, xo, total, rep);
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3_); WaitFlag<HardEvent::V_MTE3>(evVtoMTE3_);
        DoCopyOutMainG(ubPostPool_[5].Get<D_T>(), xGm_[gm], aLen, rLen);
        SetFlag<HardEvent::MTE3_V>(evMTE3toV_); WaitFlag<HardEvent::MTE3_V>(evMTE3toV_);
        // post 池 WAR V_MTE2：VF9 已消费槽 0/1/2，覆写前释放
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2_); WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
        // VF10：归一化 norm_out(O5)
        DoCopyInParamG(rOff, aLen, rLen, gammaGm_, ubPostPool_[0]);
        DoCopyInParamG(rOff, aLen, rLen, betaGm_,  ubPostPool_[1]);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
        // mu/rstd 回扩契约：外层每轮一行、行索引 = 轮号；布局分派走模板参数
        if (isTailR_) {
            asc_vf_call<VF10PostNormImpl<D_T, true>>(o4, mu, rstd, i1, i2, o5,
                static_cast<uint16_t>(laneA), rowF32);
        } else {
            asc_vf_call<VF10PostNormImpl<D_T, false>>(o4, mu, rstd, i1, i2, o5,
                static_cast<uint16_t>(1), laneA);
        }
        // VF10 已消费槽 0/1，覆写前释放
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2_); WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
        // 量化路 1
        DoCopyInParamG(rOff, aLen, rLen, scales1Gm_, ubPostPool_[0]);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
        asc_vf_call<VFQuantScaleImpl<D_T, IS_MUL_MODE>>(o5, i1, o6, total, rep);
        __ubuf__ int8_t* y1 = reinterpret_cast<__ubuf__ int8_t*>(ubPostPool_[3].Get<int8_t>().GetPhyAddr());
        if (hasZp1_) {
            // VFQuantScale 已消费槽 0，覆写槽 1 前释放
            SetFlag<HardEvent::V_MTE2>(evVtoMTE2_); WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
            DoCopyInParamG(rOff, aLen, rLen, zp1Gm_, ubPostPool_[1]);
            SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
            asc_vf_call<VFQuantSatZpImpl<D_T, true>>(o6, i2, y1, total, rep);
        } else {
            asc_vf_call<VFQuantSatZpImpl<D_T, false>>(o6, i2, y1, total, rep);
        }
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3_); WaitFlag<HardEvent::V_MTE3>(evVtoMTE3_);
        DoCopyOutMainG(ubPostPool_[3].Get<int8_t>(), y1Gm_[gm], aLen, rLen);
        SetFlag<HardEvent::MTE3_V>(evMTE3toV_); WaitFlag<HardEvent::MTE3_V>(evMTE3toV_);
        // VF12 已消费 o5/i2，量化路 2 覆写槽 0 前释放
        SetFlag<HardEvent::V_MTE2>(evVtoMTE2_); WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
        // 量化路 2
        DoCopyInParamG(rOff, aLen, rLen, scales2Gm_, ubPostPool_[0]);
        SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
        asc_vf_call<VFQuantScaleImpl<D_T, IS_MUL_MODE>>(o5, i1, o6, total, rep);
        __ubuf__ int8_t* y2 = reinterpret_cast<__ubuf__ int8_t*>(ubPostPool_[3].Get<int8_t>().GetPhyAddr());
        if (hasZp2_) {
            // VF13 已消费槽 0，覆写槽 1 前释放
            SetFlag<HardEvent::V_MTE2>(evVtoMTE2_); WaitFlag<HardEvent::V_MTE2>(evVtoMTE2_);
            DoCopyInParamG(rOff, aLen, rLen, zp2Gm_, ubPostPool_[1]);
            SetFlag<HardEvent::MTE2_V>(evMTE2toV_); WaitFlag<HardEvent::MTE2_V>(evMTE2toV_);
            asc_vf_call<VFQuantSatZpImpl<D_T, true>>(o6, i2, y2, total, rep);
        } else {
            asc_vf_call<VFQuantSatZpImpl<D_T, false>>(o6, i2, y2, total, rep);
        }
        SetFlag<HardEvent::V_MTE3>(evVtoMTE3_); WaitFlag<HardEvent::V_MTE3>(evVtoMTE3_);
        DoCopyOutMainG(ubPostPool_[3].Get<int8_t>(), y2Gm_[gm], aLen, rLen);
        SetFlag<HardEvent::MTE3_V>(evMTE3toV_); WaitFlag<HardEvent::MTE3_V>(evMTE3toV_);
    }
}

} // namespace NsDuaQuantizeAddLayerNorm

#endif // DUA_QUANTIZE_ADD_LAYER_NORM_GROUP_H_
