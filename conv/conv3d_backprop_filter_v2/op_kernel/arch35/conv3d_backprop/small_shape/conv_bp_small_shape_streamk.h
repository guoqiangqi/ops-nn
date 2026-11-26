/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_small_shape_streamk.h
 * \brief 小shape核间切K泛化模板串联类（TPL_SMALL_SHAPE_STREAMK_DET）：
 *        totalCnt<=16且coreStreamK!=2（>=3，host准入），blockDim=coreStreamK*totalCnt。
 *        coreStreamK个cube核按BATCHDOUT/HWOUT策略各算同一tile的一部分（cube侧复用
 *        small_shape精简LoadIn/MmadCompute，减小头开销与scalar），块尾fixpipe顺序写
 *        workspace独占段（段基址=block_idx*CUBE_WORKSPACE）；coreStreamK个配对AIV组合
 *        dw_引擎，复用streamK模板kernel侧DeterministicReduceKInUb二叉树确定性归约后
 *        顺序写y。独立于TPL_SMALL_SHAPE/kSplit2Core路径（不共享可变状态，仅复用
 *        small_shape的free函数与SmallShapeCtx）。
 * 块索引映射（与streamK SetDeterAddCore4StreamK布局一致）：
 *   blockIdx = block_idx / coreStreamK；kCoreIdx = block_idx % coreStreamK；
 *   段索引 = kCoreIdx + blockIdx*coreStreamK = block_idx（cube独占段无写冲突）
 *   coreStreamK由tilingData推导（TConv3DDwTiling无该字段，host侧DoStreamkBy*Dim
 *   保证互逆）：HWOUT=Ceil(ho*wo, singleCoreK)；BATCHDOUT=Ceil(batch*dout, singleCoreBatchDout)
 * AIC/AIV同步原语与ClearWorkspace照抄conv3d_dw_v2_basic_block_arch35.h CalcIterate
 * （双向同步修改）；AIV侧dw_状态驱动序列与streamK AIV分支逐调用等价（见ProcessAiv）。
 */

#ifndef CONV_BP_SMALL_SHAPE_STREAMK_H
#define CONV_BP_SMALL_SHAPE_STREAMK_H

#include "conv_bp_small_shape.h"
#include "conv_bp_small_shape_store.h"
#include "../../conv3d_backprop_filter_v2/conv3d_bp_filter.h"
#include "../../conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_data.h"

namespace BpSmallShape {

// dw_引擎钉死类型（REV1-S1）：NCDHW/非groupEnlarge/非isSplitKernelHW（与small_shape准入一致，
// 不随分发头模板参漂移）
template <typename SrcT>
struct SmallShapeStreamkDwTypes {
    using XDwType = ConvolutionBackprop::ConvType<TPosition::GM, ConvolutionBackprop::CubeFormat::NCDHW, SrcT>;
    using FsDwType = ConvolutionBackprop::ConvType<TPosition::GM, ConvolutionBackprop::CubeFormat::ND, int32_t>;
    using DedyDwType = ConvolutionBackprop::ConvType<TPosition::GM, ConvolutionBackprop::CubeFormat::NCDHW, SrcT>;
    using YDwType = ConvolutionBackprop::ConvType<TPosition::GM, ConvolutionBackprop::CubeFormat::NCDHW, float>;
    constexpr static ConvolutionBackprop::Conv3ddwConfig kDetCfg = {false, false};
};

template <typename SrcT>
class ConvBackpropFilterSmallShapeStreamK {
    using DwEngine = ConvolutionBackprop::Conv3DBackpropFilter<
        typename SmallShapeStreamkDwTypes<SrcT>::XDwType, typename SmallShapeStreamkDwTypes<SrcT>::FsDwType,
        typename SmallShapeStreamkDwTypes<SrcT>::DedyDwType, typename SmallShapeStreamkDwTypes<SrcT>::YDwType,
        SmallShapeStreamkDwTypes<SrcT>::kDetCfg>;

public:
    __aicore__ inline void Init(const SmallShapeConfig& cfg, GM_ADDR fmap, GM_ADDR dy, GM_ADDR y, GM_ADDR workspace,
                                const conv_bp_v2_kernel::TConv3DDwTiling* dwTiling)
    {
        fmapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(fmap));
        dyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(dy));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        wsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        dwTiling_ = dwTiling;
        DeriveBlock(cfg);
        // 释放向预置（End对称消费）：各在用L1集/L0半区初始可写（未用者不预置不消费）——
        // 仅AIC消费；AIV不触碰（L1/L0事件在AIV核上下文无效，AIV只走dw_引擎路径）
        if ASCEND_IS_AIC {
            SetFlag<HardEvent::MTE1_MTE2>(0);
            if (l1Db_ > 1) {
                SetFlag<HardEvent::MTE1_MTE2>(1);
            }
            SetFlag<HardEvent::M_MTE1>(0);
            if (l0Db_ > 1) {
                SetFlag<HardEvent::M_MTE1>(1);
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (block_idx >= ctx_.cfg.coreNum) {
            return;
        }
        if ASCEND_IS_AIV {
            ProcessAiv();
        } else {
            ProcessAic();
        }
    }

    __aicore__ inline void End()
    {
        // AIC对称消费残留Set（防污染同核后续kernel）；AIV的dw_资源由dw_.End()对称
        if ASCEND_IS_AIC {
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            if (l1Db_ > 1) {
                WaitFlag<HardEvent::MTE1_MTE2>(1);
            }
            WaitFlag<HardEvent::M_MTE1>(0);
            if (l0Db_ > 1) {
                WaitFlag<HardEvent::M_MTE1>(1);
            }
        }
    }

private:
    // AIV侧：清workspace独占段→通知cube→归约（dw_状态驱动序列与streamK CalcIterate的AIV
    // 分支逐调用等价：ClearWorkspace→VecNotifyCube→Iterate→VecWaitCube→DeterministicReduceKInUb）
    __aicore__ inline void ProcessAiv()
    {
        // dw_.Init仅AIV调用：InitTque的AIC分支（a1/b1队列L1布局）不执行，仅申请vecBuf_（UB）
        // ——AIC侧不触碰dw_（未初始化亦不访问，见ProcessAic）
        dw_.Init(dwTiling_);
        // SetSingleShape参数映射CalcSingleShape同语义（REV1-R1）：mLen/nLen=块内M/N实际、
        // kLenTotal=本核K段（HWOUT截断/BATCHDOUT全量）、ciSlice=块内cin实际、bdLenTotal=本核bd段
        dw_.SetSingleShape(ctx_.mLen, ctx_.nLen, ctx_.kLenTotal, ctx_.ciSlice, ctx_.bdLenTotal);
        dw_.SetDeterministicCoreInfo(coreStreamK_, kCoreIdx_, blockIdx_ * coreStreamK_, false);
        ClearWorkspace();
        VecNotifyCube();
        dw_.Iterate(); // 推进curMIdx_/curNIdx_（Compute内部AIV早退，无cube指令副作用）
        VecWaitCube();
        dw_.DeterministicReduceKInUb(yGm_[ctx_.yBase], wsGm_);
        dw_.End();
    }

    // AIC侧：等AIV清段→small_shape精简计算→块尾fixpipe顺序写workspace独占段→通知AIV
    __aicore__ inline void ProcessAic()
    {
        CubeWaitVector();
        // 切K退化场景防御（本核K段或bd段为0；段非空证明下不可达，保留时保持AIV事件配对）
        if (ctx_.kLenTotal == 0 || ctx_.bdLenTotal == 0) {
            CubeNotifyVector();
            return;
        }
        bool isFirstMmad = true;
        uint32_t l1Seq = 0; // L1集游标：批粒度递增，保证集严格交替
        uint32_t l0Seq = 0; // L0半区游标：子块粒度递增，保证半区严格交替
        const uint32_t kEnd = ctx_.kOffset + ctx_.kLenTotal; // 本核K区间终点
        for (uint32_t bd = ctx_.bdStart; bd < ctx_.bdStart + ctx_.bdLenTotal; bd++) {
            const uint32_t bIdx = bd / ctx_.cfg.dout;
            const uint32_t oIdx = bd - bIdx * ctx_.cfg.dout;
            const uint64_t dyRound = (static_cast<uint64_t>(bIdx) * ctx_.cfg.cout + mIdx_ * ctx_.cfg.baseM) *
                                         ctx_.dhwO +
                                     oIdx * ctx_.howo;
            const uint64_t fmapRound = (static_cast<uint64_t>(bIdx) * ctx_.cfg.cin + nIdx_ * ciBase_) * ctx_.dhwI +
                                       (oIdx + dkIdx_) * ctx_.hwI;
            for (uint32_t bStart = ctx_.kOffset; bStart < kEnd;) {
                uint32_t bKLen = BatchKLen(ctx_.residencyK, bStart, kEnd);
                if (ctx_.residencyK % ctx_.cfg.wo != 0 && bStart % ctx_.cfg.wo != 0) {
                    const uint32_t rowTail = ctx_.cfg.wo - bStart % ctx_.cfg.wo;
                    bKLen = (bKLen < rowTail) ? bKLen : rowTail;
                }
                const uint32_t nChunk = CeilDivU64(bKLen, ctx_.cfg.baseK);
                const uint32_t l1Set = l1Seq & l1DbMask_;
                l1Seq++;
                BindL1Set(l1Set);
                WaitFlag<HardEvent::MTE1_MTE2>(l1Set); // 集空闲（双缓冲时等2批前MTE1读毕）
                LoadIn<SrcT>(ctx_, dyRound, fmapRound, bStart, bKLen);
                SetFlag<HardEvent::MTE2_MTE1>(l1Set);
                WaitFlag<HardEvent::MTE2_MTE1>(l1Set); // 批数据就绪（整批一次）
                for (uint32_t j = 0; j < nChunk; j++) {
                    const uint32_t l0pp = l0Seq & l0DbMask_;
                    l0Seq++;
                    BindL0Half(l0pp);
                    WaitFlag<HardEvent::M_MTE1>(l0pp); // 半区空闲（等2子块前Mmad完成）
                    MmadCompute<SrcT>(ctx_, bStart, bKLen, j, nChunk, l0pp, l1Set, isFirstMmad);
                }
                bStart += bKLen;
            }
        }
        // 块尾单次搬出到workspace独占段（M_FIX保证末个Mmad落L0C后才fixpipe）
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        StoreOutToWorkspace<SrcT>(ctx_, wsGm_[block_idx * ConvolutionBackpropFunc::CUBE_WORKSPACE]);
        CubeNotifyVector();
        End();
    }

    // 清本核workspace独占段（照抄Conv3dDw::ClearWorkspace，源：conv3d_backprop_filter_v2.h:305，
    // 双向同步修改；3510 CV1:2由vector_0执行）
    __aicore__ inline void ClearWorkspace()
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        if (GetSubBlockIdx() > 0) {
            return;
        }
#endif
        event_t eventIdMte3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);

        int32_t clearSize = ctx_.cfg.baseM * ctx_.cfg.baseN;
        LocalTensor<float> tempBuf = dw_.ctx.vecBuf_.template Get<float>();
        Duplicate(tempBuf, 0.0f, clearSize);
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = CeilDivU64(static_cast<uint64_t>(clearSize) * sizeof(float),
                                    static_cast<uint32_t>(ONE_BLOCK_SIZE));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopy(wsGm_[block_idx * ConvolutionBackpropFunc::CUBE_WORKSPACE], tempBuf, copyParams);
        event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
    }

    // 以下四个同步原语照抄conv3d_dw_v2_basic_block_arch35.h:412-442（双向同步修改）
    __aicore__ inline void CubeNotifyVector()
    {
#ifndef __CCE_KT_TEST__
        CrossCoreSetFlag<SYNC_MODE0, PIPE_FIX>(SYNC_AIC_ONLY_ALL_DET_FLAG);
        CrossCoreWaitFlag(SYNC_AIC_ONLY_ALL_DET_FLAG);
        CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_AIC_AIV_DET_FLAG);
#endif
    }

    __aicore__ inline void VecWaitCube()
    {
#ifndef __CCE_KT_TEST__
        CrossCoreWaitFlag<SYNC_MODE2, PIPE_MTE2>(SYNC_AIC_AIV_DET_FLAG);
#endif
    }

    __aicore__ inline void CubeWaitVector()
    {
#ifndef __CCE_KT_TEST__
        CrossCoreWaitFlag<SYNC_MODE2, PIPE_FIX>(SYNC_AIV_AIC_DET_FLAG);
#endif
    }

    static __aicore__ inline void VecNotifyCube()
    {
#ifndef __CCE_KT_TEST__
        CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL_DET_FLAG);
        CrossCoreWaitFlag(SYNC_AIV_ONLY_ALL_DET_FLAG);
        CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_AIC_AIV_DET_FLAG);
#endif
    }

    __aicore__ inline void DeriveBlock(const SmallShapeConfig& cfg)
    {
        ctx_.cfg = cfg;
        ctx_.hwK = cfg.hk * cfg.wk;
        ctx_.dhwK = cfg.dk * ctx_.hwK;
        ctx_.howo = cfg.ho * cfg.wo;
        ctx_.dhwO = cfg.dout * ctx_.howo;
        ctx_.dhwI = cfg.di * cfg.hi * cfg.wi;
        ctx_.hwI = cfg.hi * cfg.wi;
        ctx_.kIter = CeilDivU64(ctx_.howo, cfg.baseK);

        // 核间切K泛化：coreStreamK由tilingData推导（与host DoStreamkBy*Dim互逆）；
        // 核j（kCoreIdx=block_idx%coreStreamK）的K区间[kOffset,+kLenTotal)、bd区间[bdStart,+bdLenTotal)
        const uint32_t batchDout = cfg.batch * cfg.dout;
        coreStreamK_ = (cfg.streamkType == SS_STREAMK_HWOUT) ? CeilDivU64(ctx_.howo, cfg.singleCoreK)
                                                             : CeilDivU64(batchDout, cfg.singleCoreBatchDout);
        kCoreIdx_ = block_idx % coreStreamK_;
        if (cfg.streamkType == SS_STREAMK_HWOUT) {
            // HWout：核j算K段[j*singleCoreK, +singleCoreK)（wo对齐），尾核截断到howo；batchDout全量
            const uint64_t kOff = static_cast<uint64_t>(kCoreIdx_) * cfg.singleCoreK;
            ctx_.kOffset = static_cast<uint32_t>(kOff);
            uint64_t kLen = 0;
            if (ctx_.howo > kOff) {
                kLen = ctx_.howo - kOff;
                kLen = (kLen < cfg.singleCoreK) ? kLen : cfg.singleCoreK;
            }
            ctx_.kLenTotal = static_cast<uint32_t>(kLen);
            ctx_.bdStart = 0;
            ctx_.bdLenTotal = batchDout;
        } else { // SS_STREAMK_BATCHDOUT
            // BatchDout：核j算bd段[j*singleCoreBatchDout, +singleCoreBatchDout)，尾核截断到bd；K全量
            const uint64_t bdStart = static_cast<uint64_t>(kCoreIdx_) * cfg.singleCoreBatchDout;
            ctx_.bdStart = static_cast<uint32_t>(bdStart);
            uint64_t bdLen = 0;
            if (batchDout > bdStart) {
                bdLen = batchDout - bdStart;
                bdLen = (bdLen < cfg.singleCoreBatchDout) ? bdLen : cfg.singleCoreBatchDout;
            }
            ctx_.bdLenTotal = static_cast<uint32_t>(bdLen);
            ctx_.kOffset = 0;
            ctx_.kLenTotal = ctx_.howo;
        }

        // 驻留批K长上界：min(stepKa,stepKb)块×baseK，clamp至[baseK, min(SS_BATCH_K_MAX,howo)]
        uint32_t sK = (cfg.stepKa < cfg.stepKb) ? cfg.stepKa : cfg.stepKb;
        sK = (sK < 1) ? 1 : sK;
        uint32_t residencyK = sK * cfg.baseK;
        uint32_t gcdWo16 = SS_C0;
        while (cfg.wo % gcdWo16 != 0) {
            gcdWo16 >>= 1;
        }
        const uint32_t lcmWo16 = cfg.wo / gcdWo16 * SS_C0;
        if (residencyK >= lcmWo16) {
            residencyK = residencyK / lcmWo16 * lcmWo16;
        }
        const uint32_t residencyCap = (ctx_.howo < SS_BATCH_K_MAX) ? ctx_.howo : SS_BATCH_K_MAX;
        residencyK = (residencyK > residencyCap) ? residencyCap : residencyK;
        ctx_.residencyK = residencyK;

        // 本核基本块索引与段长（尾核取尾值；baseN为hk*wk*16整倍保证nLen恒为hwK整倍）；
        // coreStreamK个核共享一个基本块（blockIdx=block_idx/coreStreamK）
        const uint64_t nTotal = static_cast<uint64_t>(cfg.cin) * ctx_.hwK;
        const uint32_t nCnt = CeilDivU64(nTotal, cfg.baseN);
        const uint32_t mCnt = CeilDivU64(cfg.cout, cfg.baseM);
        blockIdx_ = block_idx / coreStreamK_;
        dkIdx_ = static_cast<uint32_t>(blockIdx_ % cfg.dk);
        nIdx_ = static_cast<uint32_t>((blockIdx_ / cfg.dk) % nCnt);
        mIdx_ = static_cast<uint32_t>(blockIdx_ / (static_cast<uint64_t>(nCnt) * cfg.dk));
        ctx_.mLen = (mIdx_ == mCnt - 1) ? (cfg.cout - (mCnt - 1) * cfg.baseM) : cfg.baseM;
        ctx_.nLen = static_cast<uint32_t>((nIdx_ == nCnt - 1) ? (nTotal - (nCnt - 1) * cfg.baseN) : cfg.baseN);
        ctx_.ciSlice = ctx_.nLen / ctx_.hwK;
        ciBase_ = cfg.baseN / ctx_.hwK; // cin均匀核间步长（=singleCoreCin）

        // y NCDHW块基址：[co][ci][dk][hk][wk]（与CalcBlockOffsetC的NCDHW group=1形式一致，
        // AIV侧DeterministicReduceKInUb的output基址）
        ctx_.yBase = (static_cast<uint64_t>(mIdx_) * cfg.baseM * cfg.cin + static_cast<uint64_t>(nIdx_) * ciBase_) *
                         ctx_.dhwK +
                     static_cast<uint64_t>(dkIdx_) * ctx_.hwK;

        ctx_.dyGm = dyGm_;
        ctx_.fmapGm = fmapGm_;
        ctx_.yGm = yGm_;
        // L1缓冲集布局：集s=B区[s*setStride, +bMax)+A区[+bMax, +aMax)。按驻留批上界取足迹
        aMaxBytes_ = CeilDivU64(ctx_.mLen, SS_C0) * SS_C0 * CeilDivU64(residencyK, SS_C0) * SS_C0 *
                     static_cast<uint32_t>(sizeof(SrcT));
        const uint32_t bRowsMax = CeilDivU64(residencyK, cfg.wo);
        const uint32_t bRows = (bRowsMax - 1) * cfg.strideH + cfg.hk;
        bMaxBytes_ = bRows * cfg.wi * CeilDivU64(ctx_.ciSlice, SS_C0) * SS_C0 * static_cast<uint32_t>(sizeof(SrcT));
        l1Db_ = ClampDb(cfg.al1Pbuffer, cfg.bl1Pbuffer);
        l0Db_ = ClampDb(cfg.al0Pbuffer, cfg.bl0Pbuffer);
        l1DbMask_ = l1Db_ - 1;
        l0DbMask_ = l0Db_ - 1;
        setStride_ = bMaxBytes_ + aMaxBytes_;
        BindL1Set(0);
        BindL0Half(0);
        // L0C单视图按cl0Pbuffer分半（单子块全量累加无乒乓对象；块足迹≤L0C/cl0Pbuffer由dbL0C约束保证）
        const uint32_t cl0Db = (cfg.cl0Pbuffer > 1) ? SS_MAX_DB : 1;
        ctx_.l0c = LocalTensor<float>(TPosition::CO1, 0, TOTAL_L0C_SIZE / cl0Db / sizeof(float));
    }

    // A/B同批装载同批消费，缓冲深度取两者pbuffer的min并收敛到[1,2]
    static __aicore__ inline uint32_t ClampDb(uint32_t dbA, uint32_t dbB)
    {
        uint32_t db = (dbA < dbB) ? dbA : dbB;
        return (db < 1) ? 1 : ((db > SS_MAX_DB) ? SS_MAX_DB : db);
    }

    __aicore__ inline void BindL1Set(uint32_t set)
    {
        const uint32_t base = set * setStride_;
        ctx_.l1b = LocalTensor<SrcT>(TPosition::A1, base, bMaxBytes_ / sizeof(SrcT));
        ctx_.l1a = LocalTensor<SrcT>(TPosition::A1, base + bMaxBytes_, aMaxBytes_ / sizeof(SrcT));
    }

    __aicore__ inline void BindL0Half(uint32_t half)
    {
        const uint32_t l0aBytes = TOTAL_L0A_SIZE / l0Db_;
        const uint32_t l0bBytes = TOTAL_L0B_SIZE / l0Db_;
        ctx_.l0a = LocalTensor<SrcT>(TPosition::A2, half * l0aBytes, l0aBytes / sizeof(SrcT));
        ctx_.l0b = LocalTensor<SrcT>(TPosition::B2, half * l0bBytes, l0bBytes / sizeof(SrcT));
    }

    // 同步flag常量（照抄conv3d_dw_v2_basic_block_arch35.h:86-91）
    static constexpr uint64_t SYNC_MODE0 = 0;
    static constexpr uint64_t SYNC_MODE2 = 2;
    static constexpr uint16_t SYNC_AIV_ONLY_ALL_DET_FLAG = 2;
    static constexpr uint16_t SYNC_AIC_ONLY_ALL_DET_FLAG = 4;
    static constexpr uint16_t SYNC_AIV_AIC_DET_FLAG = 6;
    static constexpr uint16_t SYNC_AIC_AIV_DET_FLAG = 8;

    SmallShapeCtx<SrcT> ctx_ = {};
    DwEngine dw_;
    GlobalTensor<SrcT> fmapGm_;
    GlobalTensor<SrcT> dyGm_;
    GlobalTensor<float> yGm_;
    GlobalTensor<float> wsGm_;
    const conv_bp_v2_kernel::TConv3DDwTiling* dwTiling_ = nullptr;
    uint32_t coreStreamK_ = 2;
    uint32_t kCoreIdx_ = 0; // 切分轴核序号（BATCHDOUT下为bd段序、HWOUT下为K段序）
    uint32_t blockIdx_ = 0; // 共享基本块序号（block_idx/coreStreamK）
    uint32_t mIdx_ = 0;
    uint32_t nIdx_ = 0;
    uint32_t dkIdx_ = 0;
    uint32_t ciBase_ = 1;
    uint32_t l1Db_ = 1; // L1缓冲集深度（min(al1Pbuffer,bl1Pbuffer)）
    uint32_t l0Db_ = 1; // L0A/L0B半区深度（min(al0Pbuffer,bl0Pbuffer)）
    uint32_t l1DbMask_ = 0;
    uint32_t l0DbMask_ = 0;
    uint32_t aMaxBytes_ = 0;
    uint32_t bMaxBytes_ = 0;
    uint32_t setStride_ = 0;
};

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_STREAMK_H
