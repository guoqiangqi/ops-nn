/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_small_shape.h
 * \brief 小shape模板串联类：每核单基本块（blockDim=N*totalCnt，N为切核数），
 *        外层batch*dout轮（A/B源步进）× 驻留批轮（一次装载min(stepKa,stepKb)个baseK分块）
 *        × 批内子块（L1→L0+Mmad逐子块），块尾StoreOut(L0C→GM)一次。
 *        多块驻留批装载（对照通用kal1_/kbl1_装载）：MTE2命令数÷驻留深度、B侧批窗口摊薄
 *        块间(hk-1)窗尾重复搬运；A1/B1批布局与通用路径同构，批内子块偏移照抄通用kbIdx公式。
 *        核间切K（kSplit2Core）按有效分核数N=CalStreamkCoreNum泛化（host的DoStreamkBy*
 *        已将coreStreamK收敛为N，blockDim=usedCoreNum=N*totalCnt，block_idx=N*blockIdx+kCoreIdx）：
 *          BATCHDOUT：核j算bd段[j*singleCoreBatchDout, +len)，K(howo)全量
 *          HWOUT：核j算K段[j*singleCoreK, +len)（wo对齐——批首wo对齐准入对切分后K区间同样成立）
 *        块尾汇出双路径（保证逐位确定）：
 *          N<=2：各核fixpipe直接到y随路(atomic)累加（N=2两加数对零基可交换、N=1单写，均逐位确定）
 *          N>=3：各核fixpipe紧凑落盘workspace本核slot → AIV ReduceOut按固定slot顺序归约出y
 *                （主模板streamk尾轮确定性机制的小shape化，见store/reduce模块）
 * 缓冲与事件（按tiling pbuffer开关，自管理无dw_依赖）：
 *   L1缓冲集：深度l1Db=min(al1Pbuffer,bl1Pbuffer)（A/B同批装载同批消费，取min；
 *     集布局=B区[bMax)+A区[aMax)连续，按驻留批上界取足迹；tiling的L1校验按
 *     dbL1A*AL1+dbL1B*BL1预算，sK<=min(stepKa,stepKb)下批足迹≤预算，min深度下集足迹
 *     恒不超界）。事件对MTE2_MTE1/MTE1_MTE2按集索引0/1：批粒度乒乓，双缓冲时
 *     MTE2(批+1)仅等2批前MTE1读毕，形成MTE2/MTE1/M三级流水
 *   L0A/L0B：深度l0Db=min(al0Pbuffer,bl0Pbuffer)半区乒乓，事件对M_MTE1/MTE1_M按半区索引0/1，
 *     子块级乒乓：MTE1(子块j+1)与M(子块j)重叠；半区占用=单子块(≤baseK)，
 *     由GetBaseK的L0半区约束保证不越界
 *   L0C：单子块全量累加+块尾单次搬出，无乒乓对象；视图按cl0Pbuffer分半
 *     （块足迹≤L0C/cl0Pbuffer由tiling dbL0C约束保证）。M_FIX=id0单次同步（末个Mmad→fixpipe）
 *   End：对称消费Init预置与末轮残留Set（各在用集/半区+未用者Init预置），防flag污染同核后续kernel
 * 基本块索引（group=1，与通用路径CalBasicBlock展开一致）：
 *   dkIdx = blockIdx % dk；nIdx = (blockIdx/dk) % nCnt；mIdx = blockIdx/(nCnt*dk)
 *   A/B/y块基址：NCDHW偏移（mIdx*baseM/nIdx*ciBase*均匀步长 + dkIdx），ciBase=baseN/hk/wk
 */

#ifndef CONV_BP_SMALL_SHAPE_H
#define CONV_BP_SMALL_SHAPE_H

#include "conv_bp_small_shape_config.h"
#include "conv_bp_small_shape_load.h"
#include "conv_bp_small_shape_compute.h"
#include "conv_bp_small_shape_store.h"
#include "conv_bp_small_shape_reduce.h"

namespace BpSmallShape {

// kSplit2Core：小shape核间切K模式（host复用DoStreamKTiling结果准入：streamkType=BATCHDOUT/HWOUT，
// 有效分核数N=CalStreamkCoreNum>=2，blockDim=usedCoreNum=N*totalCnt）。N个cube核
// （block_idx/N为共享基本块、block_idx%N为切分轴核序号kCoreIdx）按tiling的BATCHDOUT/HWOUT策略
// 各算同一tile的一部分（BATCHDOUT：核j算bd段[j*singleCoreBatchDout, +len)，K(howo)全量；
// HWOUT：核j算K段[j*singleCoreK, +len)，wo对齐，batchDout全量）。
// 块尾汇出：N<=2直接fixpipe到同一y区域随路(atomic)累加（依赖入口清零，无vector核间累加）；
// N>=3各核fixpipe到workspace本核slot（无atomic），AIV按固定slot顺序归约出y（逐位确定，
// 见ReduceOut）——无跨核flag屏障以外的核间同步
template <typename SrcT, bool kSplit2Core = false>
class ConvBackpropFilterSmallShape {
public:
    __aicore__ inline void Init(const SmallShapeConfig& cfg, GM_ADDR fmap, GM_ADDR dy, GM_ADDR y, GM_ADDR ws)
    {
        fmapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(fmap));
        dyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(dy));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        if (ws != nullptr) {
            wsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws));
        }
        DeriveBlock(cfg);
        // 释放向预置（End对称消费）：各在用L1集/L0半区初始可写（未用者不预置不消费）
        SetFlag<HardEvent::MTE1_MTE2>(0);
        if (l1Db_ > 1) {
            SetFlag<HardEvent::MTE1_MTE2>(1);
        }
        SetFlag<HardEvent::M_MTE1>(0);
        if (l0Db_ > 1) {
            SetFlag<HardEvent::M_MTE1>(1);
        }
    }

    // AIV入口（仅kSplit2Core且N>=SS_DET_WS_CORE_MIN时由wrapper调用）：
    // 纯量派生+y/ws绑定——无L1/L0视图与AIC事件预置（AIV不触碰Cube事件对）
    __aicore__ inline void InitAiv(const SmallShapeConfig& cfg, GM_ADDR y, GM_ADDR ws)
    {
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        wsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws));
        DeriveCommon(cfg);
    }

    __aicore__ inline void Process()
    {
        // blockDim=N*totalCnt（切K）/totalCnt（不切K）<= coreNum=硬件核数；防御保留
        if (block_idx >= ctx_.cfg.coreNum) {
            return;
        }
        const bool isWsOut = kSplit2Core && (ctx_.kSplitCoreNum >= SS_DET_WS_CORE_MIN);
        // 切K退化场景（本核K段或bd段为0，如BATCHDOUT/HWOUT尾核截断）：无计算无落盘。
        // ws模式下仍须参与跨核flag纪律（flag4全AIC栅栏+flag8通知），防AIV侧Wait悬空
        if (ctx_.kLenTotal == 0 || ctx_.bdLenTotal == 0) {
            NotifyReduceDone();
            return;
        }
        bool isFirstMmad = true;
        uint32_t l1Seq = 0; // L1集游标：批粒度递增，保证集严格交替
        uint32_t l0Seq = 0; // L0半区游标：子块粒度递增，保证半区严格交替
        const uint32_t kEnd = ctx_.kOffset + ctx_.kLenTotal; // 本核K区间终点（不切时=howo）
        // 批级标量外提（每批/每轮不变项，消除逐批重复派生）：resMis=驻留批长是否wo对齐；
        // dyOff0/fmapOff0为本核m/n/dk块在dedy/fmap上的固定偏移（逐轮仅bIdx/oIdx分量变化）
        const uint32_t resMis = ctx_.residencyK % ctx_.cfg.wo;
        const uint64_t dyOff0 = static_cast<uint64_t>(mIdx_) * ctx_.cfg.baseM * ctx_.dhwO;
        const uint64_t fmapOff0 = static_cast<uint64_t>(nIdx_) * ciBase_ * ctx_.dhwI +
                                   static_cast<uint64_t>(dkIdx_) * ctx_.hwI;
        for (uint32_t bd = ctx_.bdStart; bd < ctx_.bdStart + ctx_.bdLenTotal; bd++) {
            const uint32_t bIdx = bd / ctx_.cfg.dout;
            const uint32_t oIdx = bd - bIdx * ctx_.cfg.dout;
            // 本轮A/B源基址：dedy[batch][cout段][dout]、fmap[batch][cin段][din=oIdx+dkIdx]
            // （D向pad=0/stride=1准入下 dinIdx=oIdx+dkIdx∈[0,di) 恒有效，无须有效性判断）
            const uint64_t dyRound =
                static_cast<uint64_t>(bIdx) * ctx_.cfg.cout * ctx_.dhwO + dyOff0 + oIdx * ctx_.howo;
            const uint64_t fmapRound =
                static_cast<uint64_t>(bIdx) * ctx_.cfg.cin * ctx_.dhwI + fmapOff0 + oIdx * ctx_.hwI;
            // 驻留批循环：每批一次GM→L1装载（min(stepKa,stepKb)个baseK分块），尾批收缩；
            // 切K(HWOUT)时批首从kOffset起、批界收敛到本核K区间终点（kOffset为wo对齐）。
            // 角落场景（residencyK非wo对齐，即sK*baseK<LCM(wo,16)且wo∤sK*baseK）：
            // 仅漂移批（bStart非行首）钳位到当前行尾——批覆盖行数恒1，B侧L1预算恒安全
            // （1≤GetHiCal下界hoCal）；行首对齐批放行全长（行数≤ceil(residencyK/wo)≤hoCal，
            // bRows公式已覆盖），批序列在[全长批,行尾批]间交替，MTE2命令数仅为简单全钳位的~1/2
            for (uint32_t bStart = ctx_.kOffset; bStart < kEnd;) {
                uint32_t bKLen = BatchKLen(ctx_.residencyK, bStart, kEnd);
                ctx_.bStartW = bStart % ctx_.cfg.wo;
                if (resMis != 0 && ctx_.bStartW != 0) {
                    const uint32_t rowTail = ctx_.cfg.wo - ctx_.bStartW;
                    bKLen = (bKLen < rowTail) ? bKLen : rowTail;
                }
                // 批级派生一次（LoadIn/MmadCompute经ctx共享，替代原模块内各算一遍）：
                // B侧窗口参数bh + load3d批级字段（l1H/顶部钳位）+ load2d/A1批Kpad步长
                ctx_.srcHo = bStart / ctx_.cfg.wo;
                ctx_.hoRows = (ctx_.bStartW + bKLen - 1) / ctx_.cfg.wo + 1;
                ctx_.bh = CalBHWindow(ctx_.cfg, ctx_.srcHo, ctx_.hoRows);
                ctx_.load2d.srcStride = CeilDivU64(bKLen, SS_C0); // 源内K行距=批Kpad/16
                ctx_.load3d.l1H = static_cast<uint16_t>(ctx_.bh.loadRows);
                ctx_.load3d.padList[2] = static_cast<uint8_t>(ctx_.bh.padUpClamp);
                const uint32_t nChunk = CeilDivU64(bKLen, ctx_.cfg.baseK);
                const uint32_t l1Set = l1Seq & l1DbMask_;
                l1Seq++;
                BindL1Set(l1Set);
                WaitFlag<HardEvent::MTE1_MTE2>(l1Set); // 集空闲（双缓冲时等2批前MTE1读毕）
                LoadIn<SrcT>(ctx_, dyRound, fmapRound, bStart, bKLen);
                SetFlag<HardEvent::MTE2_MTE1>(l1Set);
                WaitFlag<HardEvent::MTE2_MTE1>(l1Set); // 批数据就绪（整批一次）

                // 批内子块循环：L1→L0装载+Mmad逐子块，L0半区子块级乒乓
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

        // 块尾单次搬出（M_FIX保证末个Mmad落L0C后才fixpipe；D向无跳过逻辑下，
        // 通过kLenTotal/bdLenTotal守卫即必有至少一次Mmad，L0C恒已初始化）
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        if (isWsOut) {
            // N>=3确定性路径：L0C部分和紧凑落盘本核slot，flag4全AIC栅栏+flag8通知AIV归约
            StoreOutWs<SrcT>(ctx_);
            NotifyReduceDone();
        } else {
            // N<=2：atomic直出（N=2两加数可交换/N=1单写，逐位确定），依赖入口清零
            StoreOut<SrcT>(ctx_);
        }
    }

    __aicore__ inline void End()
    {
        // 消费残留Set：末轮各在用集/半区释放 + 未用者Init预置，防污染同核后续kernel
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        if (l1Db_ > 1) {
            WaitFlag<HardEvent::MTE1_MTE2>(1);
        }
        WaitFlag<HardEvent::M_MTE1>(0);
        if (l0Db_ > 1) {
            WaitFlag<HardEvent::M_MTE1>(1);
        }
    }

    // AIV确定性归约入口（wrapper在AIV侧调用，见ReduceOut）
    __aicore__ inline void ReduceProcess()
    {
        ReduceOut<SrcT>(ctx_);
    }

private:
    // AIC落盘完成通知（ws模式）：flag4全AIC栅栏（PIPE_FIX保证Set晚于本核fixpipe完成，
    // 全部AIC过栅栏即全部slot就绪）→ flag8 MODE2定向通知AIV；非ws模式空操作
    __aicore__ inline void NotifyReduceDone()
    {
        if (kSplit2Core && (ctx_.kSplitCoreNum >= SS_DET_WS_CORE_MIN)) {
            CrossCoreSetFlag<SS_DET_SYNC_MODE0, PIPE_FIX>(SS_DET_AIC_BARRIER_FLAG);
            CrossCoreWaitFlag(SS_DET_AIC_BARRIER_FLAG);
            CrossCoreSetFlag<SS_DET_SYNC_MODE2, PIPE_FIX>(SS_DET_AIC_NOTIFY_FLAG);
        }
    }

    // 纯量派生（AIC/AIV共用）：量纲/切K分核与段界/驻留批上界/基本块索引/y基址
    __aicore__ inline void DeriveCommon(const SmallShapeConfig& cfg)
    {
        ctx_.cfg = cfg;
        ctx_.hwK = cfg.hk * cfg.wk;
        ctx_.dhwK = cfg.dk * ctx_.hwK;
        ctx_.howo = cfg.ho * cfg.wo;
        ctx_.dhwO = cfg.dout * ctx_.howo;
        ctx_.dhwI = cfg.di * cfg.hi * cfg.wi;
        ctx_.hwI = cfg.hi * cfg.wi;
        ctx_.yGm = yGm_;
        ctx_.wsGm = wsGm_;

        // 核间切K：N-way分核（host的DoStreamkBy*已将coreStreamK收敛为N；blockDim=N*totalCnt，
        // block_idx=N*blockIdx+kCoreIdx）。核j（kCoreIdx=block_idx%N）的K/bd区间：
        //   BATCHDOUT：bd段[j*singleCoreBatchDout, +len)（=Ceil(bd/N)），K(howo)全量
        //   HWOUT：K段[j*singleCoreK, +len)（singleCoreK=Ceil(ho/N)*wo，wo对齐），bd全量
        const uint32_t batchDout = cfg.batch * cfg.dout;
        if constexpr (kSplit2Core) {
            ctx_.kSplitCoreNum = CalStreamkCoreNum(cfg.streamkType, cfg.batch, cfg.dout, cfg.ho, cfg.wo,
                                                   cfg.singleCoreBatchDout, cfg.singleCoreK);
            const uint32_t coreSplitNum = ctx_.kSplitCoreNum;
            kCoreIdx_ = block_idx % coreSplitNum;
            if (cfg.streamkType == SS_STREAMK_HWOUT) {
                // HWout：核j算K段[j*singleCoreK, +singleCoreK)（wo对齐），尾核截断到howo；bd全量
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
                // BatchDout：核j算bd段[j*singleCoreBatchDout, +singleCoreBatchDout)，尾核截断到bd；
                // K(howo)全量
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
        } else {
            ctx_.kSplitCoreNum = 0;
            ctx_.kOffset = 0;
            ctx_.kLenTotal = ctx_.howo;
            ctx_.bdStart = 0;
            ctx_.bdLenTotal = batchDout;
        }

        // 驻留批K长上界：min(stepKa,stepKb)块×baseK（A/B同批装载同批消费取min；
        // sK<=min(stepKa,stepKb)保证批足迹≤AL1/BL1预算），clamp至[baseK, min(SS_BATCH_K_MAX,howo)]
        // （uint16防御；howo<批长上界时收敛为howo单批，足迹不超过实批）
        uint32_t sK = (cfg.stepKa < cfg.stepKb) ? cfg.stepKa : cfg.stepKb;
        sK = (sK < 1) ? 1 : sK;
        uint32_t residencyK = sK * cfg.baseK;
        // LCM(wo,16)向下钳位（sK*baseK>=LCM时）：批首恒wo对齐（消除walk/patch漂移项）且16对齐
        // （A侧布局证明aMax=mLen16×Ceil(residencyK,16)*16无pad、≤stepKa*baseK*baseM=AL1预算；
        // wo倍数但非16倍数将引入pad越预算）；钳位只缩小批足迹，L1/L0校验结论自动保持。
        // sK*baseK<LCM时保持原值（角落场景，批循环内按行尾钳位）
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
        // 切K时N核共享一个基本块（block_idx/N），切分轴核序号=block_idx%N（见上方kCoreIdx_派生）
        const uint64_t nTotal = static_cast<uint64_t>(cfg.cin) * ctx_.hwK;
        const uint32_t nCnt = CeilDivU64(nTotal, cfg.baseN);
        const uint32_t mCnt = CeilDivU64(cfg.cout, cfg.baseM);
        const uint64_t blockIdx = kSplit2Core ? (block_idx / ctx_.kSplitCoreNum) : block_idx;
        dkIdx_ = static_cast<uint32_t>(blockIdx % cfg.dk);
        nIdx_ = static_cast<uint32_t>((blockIdx / cfg.dk) % nCnt);
        mIdx_ = static_cast<uint32_t>(blockIdx / (static_cast<uint64_t>(nCnt) * cfg.dk));
        ctx_.mLen = (mIdx_ == mCnt - 1) ? (cfg.cout - (mCnt - 1) * cfg.baseM) : cfg.baseM;
        ctx_.nLen = static_cast<uint32_t>((nIdx_ == nCnt - 1) ? (nTotal - (nCnt - 1) * cfg.baseN) : cfg.baseN);
        ctx_.ciSlice = ctx_.nLen / ctx_.hwK;
        ciBase_ = cfg.baseN / ctx_.hwK; // cin均匀核间步长（=singleCoreCin）

        // y NCDHW块基址：[co][ci][dk][hk][wk]
        ctx_.yBase = (static_cast<uint64_t>(mIdx_) * cfg.baseM * cfg.cin + static_cast<uint64_t>(nIdx_) * ciBase_) *
                         ctx_.dhwK +
                     static_cast<uint64_t>(dkIdx_) * ctx_.hwK;
    }

    // AIC专属派生（Init调用）：GM视图 + L1/L0足迹与绑定 + L0C视图
    __aicore__ inline void DeriveBlock(const SmallShapeConfig& cfg)
    {
        DeriveCommon(cfg);
        ctx_.dyGm = dyGm_;
        ctx_.fmapGm = fmapGm_;
        // L1缓冲集布局：集s=B区[s*setStride, +bMax)+A区[+bMax, +aMax)。按驻留批上界取足迹
        // （批足迹=Ceil(mLen,16)*16×Ceil(residencyK,16)*16 / 批窗口行×wi×ci16，sK<=min(stepKa,stepKb)
        // 下≤tiling的AL1/BL1预算，min深度下集足迹恒不超界；实际批bKLen≤residencyK，集布局恒定）
        aMaxBytes_ = CeilDivU64(ctx_.mLen, SS_C0) * SS_C0 * CeilDivU64(ctx_.residencyK, SS_C0) * SS_C0 *
                     static_cast<uint32_t>(sizeof(SrcT));
        // B侧H向输入行跨度按strideH折算（与host GetHiCal预算公式一致，L1足迹受tiling stride感知校验约束）：
        // 批最大输出行数=Ceil(residencyK,wo)，行跨度=(行数-1)*strideH+hk（钳位装载只减不增）
        const uint32_t bRowsMax = CeilDivU64(ctx_.residencyK, cfg.wo);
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

        // shape级标量缓存（见SmallShapeCtx字段注释）：DeriveBlock一次初始化，模块内仅patch
        // 逐批/逐子块变化字段，消除每批CalBHWindow×2、每子块参数结构体重建与重复Ceil除法
        ctx_.mLen16 = CeilDivU64(ctx_.mLen, SS_C0) * SS_C0;
        ctx_.ciSlice16 = CeilDivU64(ctx_.ciSlice, SS_C0) * SS_C0;
        ctx_.nExt = ctx_.ciSlice16 * ctx_.hwK;
        ctx_.mmadM = (ctx_.mLen == 1) ? SS_C0 : ctx_.mLen;
        ctx_.smallMmad =
            (static_cast<uint64_t>(ctx_.mmadM) * ctx_.nExt < SS_MMAD_BARRIER_THRESHOLD) ? 1U : 0U;
        ctx_.load2d = {};
        ctx_.load2d.mStartPosition = 0;
        ctx_.load2d.kStartPosition = 0;
        ctx_.load2d.kStep = ctx_.mLen16 / SS_C0; // M的m0组数
        ctx_.load2d.dstStride = ctx_.load2d.kStep; // dst侧M组步进
        ctx_.load2d.ifTranspose = 1;
        ctx_.load3d = {};
        ctx_.load3d.l1W = static_cast<uint16_t>(cfg.wi);
        ctx_.load3d.padList[0] = static_cast<uint8_t>(cfg.padL);
        ctx_.load3d.padList[1] = static_cast<uint8_t>(cfg.padR);
        ctx_.load3d.padList[3] = SS_PAD_BOTTOM_COMPAT;
        ctx_.load3d.channelSize = CeilDivU64(ctx_.nLen, ctx_.hwK * SS_C0) * SS_C0;
        ctx_.load3d.kExtension = ctx_.nExt; // N轴结构范围（3510约束）
        ctx_.load3d.kStartPt = 0;
        ctx_.load3d.strideW = static_cast<uint8_t>(cfg.strideW);
        ctx_.load3d.strideH = static_cast<uint8_t>(cfg.strideH);
        ctx_.load3d.filterW = static_cast<uint8_t>(cfg.wk);
        ctx_.load3d.filterH = static_cast<uint8_t>(cfg.hk);
        ctx_.load3d.dilationFilterW = 1;
        ctx_.load3d.dilationFilterH = 1;
        ctx_.load3d.filterSizeW = false;
        ctx_.load3d.filterSizeH = false;
        ctx_.load3d.enTranspose = false;
        ctx_.load3d.fMatrixCtrl = false;
        ctx_.load3dRepeat = {0, 1, 0, static_cast<uint16_t>(CeilDivU64(ctx_.nExt, SS_C0))};
        ctx_.mmad = {};
        ctx_.mmad.m = ctx_.mmadM;
        ctx_.mmad.n = ctx_.nExt;
        ctx_.mmad.unitFlag = 0;
        ctx_.mmad.kDirectionAlign = 0;
        ctx_.mmad.cmatrixSource = 0;
        ctx_.aNz = {};
        ctx_.aNz.dnNum = 1;
        ctx_.aNz.dValue = ctx_.mLen;
        ctx_.aNz.srcDValue = ctx_.dhwO;
        ctx_.aNz.dstNzNStride = 1;
        ctx_.aNz.dstNzMatrixStride = 1;
        ctx_.bNz = {};
        ctx_.bNz.dnNum = 1;
        ctx_.bNz.dValue = ctx_.ciSlice;
        ctx_.bNz.srcDValue = ctx_.dhwI;
        ctx_.bNz.srcDnMatrixStride = ctx_.hwI;
        ctx_.bNz.dstNzNStride = 1;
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

    SmallShapeCtx<SrcT> ctx_ = {};
    GlobalTensor<SrcT> fmapGm_;
    GlobalTensor<SrcT> dyGm_;
    GlobalTensor<float> yGm_;
    GlobalTensor<float> wsGm_;
    uint32_t mIdx_ = 0;
    uint32_t nIdx_ = 0;
    uint32_t dkIdx_ = 0;
    uint32_t kCoreIdx_ = 0; // 核间切K时的切分轴核序号（block_idx%N：BATCHDOUT下为bd段序、HWOUT下为K段序）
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

#endif // CONV_BP_SMALL_SHAPE_H
