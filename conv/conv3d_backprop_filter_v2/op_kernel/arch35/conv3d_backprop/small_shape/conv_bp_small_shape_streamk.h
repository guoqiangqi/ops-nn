/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and
 * conditions of CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_small_shape_streamk.h
 * \brief 小shape核间切K泛化模板串联类（TPL_SMALL_SHAPE_STREAMK_DET，REV6）：
 *        totalCnt<=core_num/2且coreStreamK!=2（>=3，host准入），blockDim=coreStreamK*totalCnt。
 *        [REV6] AIC侧改用small_shape自管装载/计算通路（用户A5板验证REV5收益0.5~4%后
 *        显式定向重开R4-1路线）：LoadIn驻留批装载（MTE2命令数÷驻留深度）×MmadCompute
 *        批内子块循环（L1→L0+Mmad，L0C全量累加）×块尾StoreOutToWorkspace顺序写
 *        workspace独占段——消除dw_引擎头开销与scalar（InitParams/SetSingleShape/
 *        UpdateMNIdx一次折叠链、TQue alloc/deque/free、per-k状态机与preload判定层）；
 *        AIV侧保留组合dw_引擎的DeterministicReduceKInUb二叉树确定性核间累加
 *        （调用序列与REV3/REV5逐字一致，核间累加方式不变）。
 * 块索引映射（与streamK SetDeterAddCore4StreamK布局一致）：
 *   blockIdx = block_idx / coreStreamK；kCoreIdx = block_idx % coreStreamK；
 *   段索引 = kCoreIdx + blockIdx*coreStreamK = block_idx（cube独占段无写冲突）
 *   coreStreamK由tilingData推导（TConv3DDwTiling无该字段，host侧DoStreamkBy*Dim
 *   保证互逆）：HWOUT=Ceil(ho*wo, singleCoreK)；BATCHDOUT=Ceil(batch*dout, singleCoreBatchDout)
 * 同步时序照抄streamK CalcIterate单迭代双向配对（与conv3d_dw_v2_basic_block_arch35.h
 * 的CubeWaitVector/VecNotifyCube/CubeNotifyVector/VecWaitCube逐字一致，含R3-M1的PIPE_MTE3 wait）：
 *   AIV清零独占段→VecNotify→AIC CubeWait等清理→自管流水计算+StoreOutToWorkspace→
 *   CubeNotify(PIPE_FIX序)→AIV VecWait等写入→DeterministicReduceKInUb归约→End
 * workspace契约（StoreOutToWorkspace与AIV读侧GetCutShape+VecAddFunc严格配对，store.h
 * 双向同步MovOutL0cForDeterministicRefactor）：
 *   baseUseM=mLen；baseUseN=ShiftCeilM0(ciSlice)*16*hwK的dw_派生态（REV1-D1：禁止
 *   用裸nLen=ciSlice*hwK，会与读侧16对齐量错位）；Mmad按n=nLen真实列计算，L0C的
 *   [nLen,baseUseN)pad列为陈旧值（引擎版为Mmad垃圾列，AIV侧isNTail/tailNSize截断
 *   均不落y，行为等价）
 * [真机死锁根因与修复（958B TTK首case，已上板验证解除）]
 * 本模板先后两次真机全网格挂死，表现为AIC停在CubeNotifyVector、AIV停在
 * DeterministicReduceKInUb。注意CubeWaitVector/VecWaitCube均为管道排队wait、不阻塞标量，
 * 标量首个阻塞点恒为CubeNotifyVector的CrossCoreWaitFlag(4)与BarrierVector的
 * CrossCoreWaitFlag(0)，故printf卡点无法区分根因，须按管道事件链定位。根因两处独立：
 * #1 VecNotifyCube的AIV→AIC通知误用SYNC_AIC_AIV_DET_FLAG(8, AIC→AIV方向)，而CubeWaitVector
 *    等待SYNC_AIV_AIC_DET_FLAG(6)——flag 6永无人set，AIC FIX管道在[wait flag6]阻塞，计算/
 *    fixpipe/flag4均不执行。引擎验证版为AIV_AIC(6)，已对齐。自REV1拷贝引入（v2.2死锁根因）。
 * #2 AIC侧不调用dw_.Init（REV6硬化①），但dw_仍为本类成员默认构造，其ctx.pipe_的TPipe::Init
 *    在AIC上预置SetFlag<M_MTE1>(0/1/2)（TQue释放向预置，此处无TQue消费）；本类Init()又以
 *    ID 0/1预置同一硬件flag——同一flag未被wait即再次set，真机set_flag拒收并阻塞M管道
 *    （"already has same set_flag"），Mmad后的Set<M_MTE1>/Set<M_FIX>不执行，MTE1/FIX管道连锁
 *    阻塞，fixpipe与flag4不发出。修复：L0半区乒乓事件ID统一偏移SS_L0_EVT_BASE(3)，物理半区
 *    索引不变，MmadCompute按入参l0pp取ID无需改动。key=3模板无dw_成员，不存在该冲突。
 * 两处修复后真机958B TTK通过；CPU仿真回归用例见tests/ut/op_kernel/arch35。
 */

#ifndef CONV_BP_SMALL_SHAPE_STREAMK_H
#define CONV_BP_SMALL_SHAPE_STREAMK_H

#include "conv_bp_small_shape.h"
#include "conv_bp_small_shape_store.h"
#include "../../conv3d_backprop_filter_v2/conv3d_bp_filter.h"
#include "../../conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_data.h"
#include "../impl/conv_bp_sub_func_deterministic_def.h"

namespace BpSmallShape {

// dw_引擎钉死类型：NCDHW/非groupEnlarge/非isSplitKernelHW（与small_shape准入一致，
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
        // [REV6硬化①] dw_.Init仅AIV：AIV侧申请vecBuf_（ClearWorkspace/归约依赖）；
        // AIC侧改走自管L1集/L0半区通路（raw LocalTensor视图），不InitBuffer引擎
        // a1/b1/l0c/l0a/l0b队列——避免TPipe队列绑定与raw视图的L1/CO1布局重叠
        if ASCEND_IS_AIV {
            dw_.Init(dwTiling_);
        }
        // 释放向预置（End对称消费）：各在用L1集/L0半区初始可写（未用者不预置不消费）——
        // 仅AIC消费；AIV不触碰（L1/L0事件在AIV核上下文无效，AIV只走dw_引擎路径）
        if ASCEND_IS_AIC {
            SetFlag<HardEvent::MTE1_MTE2>(0);
            if (l1Db_ > 1) {
                SetFlag<HardEvent::MTE1_MTE2>(1);
            }
            // L0半区事件ID从SS_L0_EVT_BASE起：dw_成员默认构造的TPipe已在AIC预置
            // M_MTE1(0/1/2)且本侧无TQue消费，复用0/1会对同一flag重复set（见文件头根因#2）
            SetFlag<HardEvent::M_MTE1>(SS_L0_EVT_BASE + 0);
            if (l0Db_ > 1) {
                SetFlag<HardEvent::M_MTE1>(SS_L0_EVT_BASE + 1);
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
        // AIC对称消费残留Set，防污染同核后续kernel；AIV的dw_资源由ProcessAiv内dw_.End()消费
        if ASCEND_IS_AIC {
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            if (l1Db_ > 1) {
                WaitFlag<HardEvent::MTE1_MTE2>(1);
            }
            WaitFlag<HardEvent::M_MTE1>(SS_L0_EVT_BASE + 0);
            if (l0Db_ > 1) {
                WaitFlag<HardEvent::M_MTE1>(SS_L0_EVT_BASE + 1);
            }
        }
    }

private:
    // AIV侧：dw_引擎确定性归约（调用序列与REV3/REV5逐字一致——核间累加方式不变）：
    // SetSingleShape→SetDeterministicCoreInfo→ClearWorkspace→VecNotifyCube→Iterate→
    // VecWaitCube→DeterministicReduceKInUb→End（dw_.Init已前置至入口AIV分支）。
    // Iterate推进curMIdx_/curNIdx_并经Compute::call置baseUseM_/baseUseN_（ComputeNormal
    // 内AIV早退，无cube指令副作用），GetCutShape依赖齐备
    __aicore__ inline void ProcessAiv()
    {
        dw_.SetSingleShape(ctx_.mLen, ctx_.nLen, ctx_.kLenTotal, ctx_.ciSlice, ctx_.bdLenTotal);
        dw_.SetDeterministicCoreInfo(coreStreamK_, kCoreIdx_, blockIdx_ * coreStreamK_, false);
        ClearWorkspace();
        VecNotifyCube();
        dw_.Iterate();
        VecWaitCube();
        dw_.DeterministicReduceKInUb(yGm_[ctx_.yBase], wsGm_);
        dw_.End();
    }

    // AIC侧：等AIV清段→small_shape自管流水（外层batch*dout轮×驻留批×批内子块）→
    // 块尾fixpipe顺序写workspace独占段→通知AIV。A/B源基址含E10-②契约全分量：
    //   dyRound=batch/dout/mIdx段（K分量由LoadIn内+bStart承担，bStart自kOffset起，
    //   等价引擎基址的hoIdx*wo分量）；fmapRound=batch/nIdx段/din=oIdx+dkIdx（H窗由
    //   CalBHWindow按批首srcHo派生，首批=max(0,kOffset/wo*strideH-padU)与引擎
    //   hiStartIdx_同式）
    __aicore__ inline void ProcessAic()
    {
        CubeWaitVector();
        // 切K退化场景防御（段非空由host DoStreamkBy*Dim的Ceil性质保证不可达；保留时
        // 维持与AIV的事件配对并消费Init预置flag——v2.2此处缺End消费直接return，多轮
        // 调用残留Set为R4-1排查候选，REV6补齐=硬化②）
        if (ctx_.kLenTotal == 0 || ctx_.bdLenTotal == 0) {
            CubeNotifyVector();
            End();
            return;
        }
        bool isFirstMmad = true;
        uint32_t l1Seq = 0; // L1集游标：批粒度递增，保证集严格交替
        uint32_t l0Seq = 0; // L0半区游标：子块粒度递增，保证半区严格交替
        const uint32_t kEnd = ctx_.kOffset + ctx_.kLenTotal; // 本核K区间终点
        for (uint32_t bd = ctx_.bdStart; bd < ctx_.bdStart + ctx_.bdLenTotal; bd++) {
            const uint32_t bIdx = bd / ctx_.cfg.dout;
            const uint32_t oIdx = bd - bIdx * ctx_.cfg.dout;
            // 本轮A/B源基址：dedy[batch][cout段][dout]、fmap[batch][cin段][din=oIdx+dkIdx]
            // （D向pad=0/stride=1准入下 dinIdx=oIdx+dkIdx∈[0,di) 恒有效，无须有效性判断）
            const uint64_t dyRound = (static_cast<uint64_t>(bIdx) * ctx_.cfg.cout + mIdx_ * ctx_.cfg.baseM) *
                                         ctx_.dhwO +
                                     oIdx * ctx_.howo;
            const uint64_t fmapRound = (static_cast<uint64_t>(bIdx) * ctx_.cfg.cin + nIdx_ * ciBase_) * ctx_.dhwI +
                                       (oIdx + dkIdx_) * ctx_.hwI;
            // 驻留批循环：每批一次GM→L1装载（min(stepKa,stepKb)个baseK分块），尾批收缩；
            // 切K(HWOUT)时批首从kOffset起、批界收敛到本核K区间终点（kOffset为wo对齐）。
            // 角落场景（residencyK非wo对齐，即sK*baseK<LCM(wo,16)且wo∤sK*baseK）：
            // 仅漂移批（bStart非行首）钳位到当前行尾——批覆盖行数恒1，B侧L1预算恒安全
            // （1≤GetHiCal下界hoCal）；行首对齐批放行全长（行数≤ceil(residencyK/wo)≤hoCal，
            // bRows公式已覆盖），批序列在[全长批,行尾批]间交替，MTE2命令数仅为简单全钳位的~1/2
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

                // 批内子块循环：L1→L0装载+Mmad逐子块，L0半区子块级乒乓
                for (uint32_t j = 0; j < nChunk; j++) {
                    const uint32_t l0Half = l0Seq & l0DbMask_;     // 物理半区索引0/1
                    const uint32_t l0pp = l0Half + SS_L0_EVT_BASE; // 事件ID（避开TPipe占用的0/1/2）
                    l0Seq++;
                    BindL0Half(l0Half);
                    WaitFlag<HardEvent::M_MTE1>(l0pp); // 半区空闲（等2子块前Mmad完成）
                    MmadCompute<SrcT>(ctx_, bStart, bKLen, j, nChunk, l0pp, l1Set, isFirstMmad);
                }
                bStart += bKLen;
            }
        }
        // 块尾单次搬出到workspace独占段（M_FIX保证末个Mmad落L0C后才fixpipe；D向无跳过
        // 逻辑下，通过kLenTotal/bdLenTotal守卫即必有至少一次Mmad，L0C恒已初始化）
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
#if defined(__CCE_KT_TEST__)
        // CPU UT：tikicpulib向量模型对Duplicate广播寄存器不支持，改用主机内存清零；真机路径不变
        float* ub = reinterpret_cast<float*>(tempBuf.GetPhyAddr());
        for (int32_t i = 0; i < clearSize; i++) {
            ub[i] = 0.0f;
        }
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
#else
        Duplicate(tempBuf, 0.0f, clearSize);
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
#endif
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

    // 以下四个同步原语与conv3d_dw_v2_basic_block_arch35.h逐字一致。
    // UT_ENABLE_CROSS_CORE_SYNC：kernel CPU UT（__CCE_KT_TEST__）下保留跨核flag，经tikicpulib
    // 的ffts计数器模拟，用于死锁回归（tests/ut/op_kernel/arch35）；默认CPU UT仍编译为空
    __aicore__ inline void CubeNotifyVector()
    {
#if !defined(__CCE_KT_TEST__) || defined(UT_ENABLE_CROSS_CORE_SYNC)
        CrossCoreSetFlag<SYNC_MODE0, PIPE_FIX>(SYNC_AIC_ONLY_ALL_DET_FLAG);
        CrossCoreWaitFlag(SYNC_AIC_ONLY_ALL_DET_FLAG);
        CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_AIC_AIV_DET_FLAG);
#endif
    }

    __aicore__ inline void VecWaitCube()
    {
#if !defined(__CCE_KT_TEST__) || defined(UT_ENABLE_CROSS_CORE_SYNC)
        CrossCoreWaitFlag<SYNC_MODE2, PIPE_MTE2>(SYNC_AIC_AIV_DET_FLAG);
#endif
    }

    __aicore__ inline void CubeWaitVector()
    {
#if !defined(__CCE_KT_TEST__) || defined(UT_ENABLE_CROSS_CORE_SYNC)
        CrossCoreWaitFlag<SYNC_MODE2, PIPE_FIX>(SYNC_AIV_AIC_DET_FLAG);
#endif
    }

    // 同步时序照抄引擎版conv3d_dw_v2_basic_block_arch35.h:435-442（flag2 wait为PIPE_MTE3，
    // 与引擎版逐字一致；R3-M1记录的A7系PIPE_S死锁与3510无关，此处不偏离引擎验证态）
    static __aicore__ inline void VecNotifyCube()
    {
#if !defined(__CCE_KT_TEST__) || defined(UT_ENABLE_CROSS_CORE_SYNC)
        CrossCoreSetFlag<SYNC_MODE0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL_DET_FLAG);
        CrossCoreWaitFlag<SYNC_MODE0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL_DET_FLAG);

        // AIV→AIC方向通知，须与CubeWaitVector等待的flag配对（见文件头根因#1）
        CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_AIV_AIC_DET_FLAG);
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
        coreStreamK_ = (cfg.streamkType == SS_STREAMK_HWOUT) ? CeilDivU64(ctx_.howo, cfg.singleCoreK) :
                                                               CeilDivU64(batchDout, cfg.singleCoreBatchDout);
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
        // （批足迹=Ceil(mLen,16)*16×Ceil(residencyK,16)*16 / 批窗口行×wi×ci16，sK<=min(stepKa,stepKb)
        // 下≤tiling的AL1/BL1预算，min深度下集足迹恒不超界；实际批bKLen≤residencyK，集布局恒定）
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
    // L0半区乒乓事件ID基址：M_MTE1/MTE1_M的ID 0/1/2被dw_.ctx.pipe_的TPipe::Init预置占用
    // （见文件头根因#2），自管理链路从3起用，每半区一个
    static constexpr uint32_t SS_L0_EVT_BASE = 3;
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
