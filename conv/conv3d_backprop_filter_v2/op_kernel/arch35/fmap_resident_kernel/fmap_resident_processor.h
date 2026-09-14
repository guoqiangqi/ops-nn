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
 * \file fmap_resident_processor.h
 * \brief 三钩子实现体（common.h Cfg 委托至此）：
 *   FrInitTque  —— L1 三区布局（B1 驻留 2-slice @0 → A1 窗口单槽；C3 新契约与 host 容量门同式两份）
 *   FrCompute   —— ComputeNormal 场景化 + 方案 2'「窗口=轮」：窗口级连续 k 流水——一次窗口轮内
 *                  串行完成窗口内全部 bd 的 per-bd Mmad 连续片（A1 槽位 L0A 装载 + L0B 驻留平面
 *                  装载 + Mmad 至同一 L0C 累加器），ComputeLoop 调用边界与 k=0-only 分支消除
 *                  （**R20 双域分派**：短路域 kIter==1=kiter_body 保留态热路径[4 参版逐字，单链
 *                  18 条+n=288 单 macro+k 级令牌原序]；乒乓域 kIter≥2=(a') 合并窗+交叉令牌[R17]）；
 *                  A1 窗口批量装载（FrLoadA1Window，方案 2）+ 驻留平面选择（cacheB1BufPing_ 逐 bd）
 *   FrIterateAll —— tile-chunk 循环 + 驻留租约 + 逐 dk 段 Compute/GetTensorC 直出
 *   变更口径（MOD_DESIGN_b1fullload，M5，白名单仍仅本文件）：
 *                  ① B 侧合并窗装载（(a') N-sub K-merge，HK-1）：mExt=全窗/dstStride=subN/n0/
 *                  双 sub 分居两半区 + 偏移视图消费（srcL0bOffset_=2k×kFracStride）；
 *                  ② L0B 覆写许可=bd 级交叉双令牌（M_MTE1 域 AllocEventID 动态分配，dk 段粒度
 *                  RAII，HK-2/HK-6）——L0B 半区 **bd 级翻转绑定**（sub0→half(bd&1)/sub1→
 *                  half((bd&1)^1)，2-deep 交叉并行载体），L0A 半区由 k 级 flag（id 0/1）驱动，
 *                  两套令牌节奏解耦禁混用（P-24 前提⑩⑪ R17 版，坑账本 R-P1/R-P2）；
 *                  ③ mmad_.n/srcL0bOffset_/dstL0cOffset_ 逐 sub 显式设置、bd 尾 restore（HK-3）；
 *                  ④ sync-check 静态配对不覆盖许可语义层——改动同步节拍前必读
 *                  MOD_DESIGN_b1fullload §M4.4-HR-3 交叉令牌 trace 与坑账本 R-P1；
 *                  ⑤ R10 双链首口径：mmad0/mmad1 分别携带 isFirstMmad/isFirstMmadSub1 快照——
 *                  sub0/sub1 为两条独立 L0C 累加链，各自链首=(bd0,k0)；
 *                  ⑥ R20 双域分支：perBdKIter==1 短路域（kiter_body 保留态路径——case2 结构保证
 *                  回带）/perBdKIter≥2 乒乓域（(a') 收益域）；tok 四段门控乒乓域专属，短路域零接触
 */
#ifndef FMAP_RESIDENT_PROCESSOR_H
#define FMAP_RESIDENT_PROCESSOR_H

#include "fmap_resident_tile_ops.h"
#include "../conv3d_backprop/impl/conv_bp_filter_sub_func.h"

namespace ConvolutionBackprop {
namespace FmapResident {

constexpr uint32_t L1_ALIGN_32 = 32;

// ---------------- Init 钩子实现：L1 布局（C3，与 host CheckCapacity 同式） ----------------
// 布局（A1 前置——引擎 InitTque 硬件惯例：A1 必须位于 L1 前部 bank 区，B1 驻留区放后）：
//   [A1 ping][A1 pong][b1Ping_ 清零通道][B1 驻留区 2×groupSliceBytes(raw)]
// al1Pbuffer=2（A1 流式乒乓）：引擎 LoadToA1 按 (curMKL1Idx+kaStepIdx+1)&1 交替 ping/pong，
// End() 亦触碰 a1Pong_——两侧都必须 InitBuffer（实测教训：漏配 pong = AllocTensor 于未初始化
// TQue → 野地址，P-12）
template <class Intf>
__aicore__ inline void FrInitTque(Intf* self)
{
    auto& ctx = self->ctx;
    auto& frCtx = self->ctx.frCtx;
    const auto* t = ctx.tiling_;

    if ASCEND_IS_AIV {
        // AIV 分支对齐引擎默认 InitTque（3510）：vecBuf_ InitBuffer 使 pipe_ 底层资源就绪——
        // 缺失时 AIV 侧 End()->FreeAllEvent() 触碰未初始化 TQue → aivec trap（实测教训）
        ctx.pipe_.InitBuffer(ctx.vecBuf_, AscendC::TOTAL_UB_SIZE);
        return;
    }
    if ASCEND_IS_AIC {
        frCtx.planeElems = ctx.hwI_ * FR_RES_CIN;
        frCtx.groupSlice = static_cast<uint64_t>(t->batch) * t->di * frCtx.planeElems;
        // 方案 2：A1 槽位元素数 = ⌈hwO/k0⌉×k0 行 × baseM 行宽（单 bd 槽；与 host al1Bound =
        // batchExtent×dout×slotRows×RES_M 同式两份 C4——al1Bound×4 = 窗口字节数，槽位步长×窗口 bd 数）
        const uint64_t slotRows = (ctx.hwO_ + t->k0 - 1) / t->k0 * t->k0;
        frCtx.a1SlotElems = slotRows * t->baseM;

        // a1Bytes = al1Bound×4：host al1Bound=batchExtent×dout×slotRows×RES_M（方案 2 A1 窗口）自动跟随，
        // 单槽 al1Pbuffer=1（pong 不 InitBuffer，引擎 End 按 al1Pbuffer 条件跳过）——此处零改动
        const uint32_t a1Bytes = static_cast<uint32_t>(ctx.tiling_->al1Bound * sizeof(typename Intf::SrcT));
        const uint32_t a1BytesAligned = (a1Bytes + L1_ALIGN_32 - 1) / L1_ALIGN_32 * L1_ALIGN_32;
        // 清零通道（ClearBaseMNL0C 全 pad dk 段零填充路径 + End FreeAllEvent 兼容）：[baseN×k0] fp32
        const uint32_t b1ClearBytes = static_cast<uint32_t>(ctx.tiling_->baseN * ctx.tiling_->k0 *
                                                            sizeof(typename Intf::SrcT));
        const uint32_t b1ClearAligned = (b1ClearBytes + L1_ALIGN_32 - 1) / L1_ALIGN_32 * L1_ALIGN_32;

        uint32_t offset = 0;
        ctx.pipe_.InitBuffer(ctx.a1Ping_, Std::make_tuple(offset, a1BytesAligned)); // A1 ping @ L1 头部
        offset += a1BytesAligned;
        if (ctx.tiling_->al1Pbuffer > 1) {
            ctx.pipe_.InitBuffer(ctx.a1Pong_, Std::make_tuple(offset, a1BytesAligned)); // A1 pong 紧随
            offset += a1BytesAligned;
        }
        ctx.pipe_.InitBuffer(ctx.b1Ping_, Std::make_tuple(offset, b1ClearAligned));
        offset += b1ClearAligned;
        // B1 驻留区（TQue 显式地址 + AllocTensor 单次持久租约——设计偏差声明：raw LocalTensor
        // [dx SmallKernel 先例]设备侧合法，但 CPU mock 模型内存不合法[load3d padUp 窗口读注册
        // 区外 SIGSEGV，2026-09-10 实测]；TQue 载体设备语义等价[引擎 a1Ping_ 同款]，双槽位）
        const uint64_t residentElems = frCtx.groupSlice * 2;
        const uint32_t residentBytes = static_cast<uint32_t>(residentElems * sizeof(typename Intf::SrcT));
        ctx.pipe_.InitBuffer(frCtx.residentQue_, Std::make_tuple(offset, residentBytes));
        frCtx.residentBuf = frCtx.residentQue_.template AllocTensor<typename Intf::SrcT>();

        const uint32_t cMatrixByteSize = ctx.baseMN_ * sizeof(typename Intf::L0cT);
        ctx.pipe_.InitBuffer(ctx.l0cPing_, 1, cMatrixByteSize);
        ctx.pipe_.InitBuffer(ctx.l0cPong_, 1, cMatrixByteSize); // cl0Pbuffer=2：dk 段间 Fixpipe/Mmad 重叠
        ctx.pipe_.InitBuffer(ctx.l0aBuf_, TOTAL_L0A_SIZE);
        ctx.pipe_.InitBuffer(ctx.l0bBuf_, TOTAL_L0B_SIZE);
    }
}

// ---------------- B 链装载双版并存（MOD_DESIGN_b1fullload HK-1/R23，LAYOUT 注记——检视注意区分） ----------------
// 4 参版 FrLoadBChunkFmapResident(self, l0b, baseUseK, k) = kiter_body 保留态 :114-176 逐字恢复
//   （git 保留态零 diff 可验证——同名重载，R23/D-3 裁决）：chunk 分段装载，短路域（kIter==1）专用；
//   恒等式②直读 tiling_->hi/padUp，不依赖 fr 域永久未初始化的 bL1HiCopyLen*/bL1PadUp*[BLK-3 根因消除]
// 5 参版（下）= (a') window 合并装载，乒乓域（kIter>=2）专用
template <class Intf>
__aicore__ inline void FrLoadBChunkFmapResident(Intf* self, LocalTensor<typename Intf::SrcT>& l0b,
                                                uint32_t baseUseK, uint64_t k)
{
    // l0b 半区选择（与引擎 func_common.h:300-305 同式）
    constexpr uint32_t l0bPingPongAddr = TOTAL_L0B_SIZE / 2 / sizeof(typename Intf::SrcT);
    l0b = self->ctx.l0bBuf_.template Get<typename Intf::SrcT>();
    if (self->ctx.l0aPingPongFlag_) {
        l0b = l0b[l0bPingPongAddr];
    }
    // 恒等式①：mStartPt ≡ k×baseK
    self->ctx.load3d_.mStartPt = static_cast<uint16_t>(k * self->ctx.tiling_->baseK);
    // 恒等式②：B 窗口参数（原 processor.h:178-181 padUp 危险语义注释原样迁移至此）：
    // 驻留平面为整 fmap din 平面 [hi][wi][32cin]（ResidentLoadGroup 装载粒度），load3d 窗口须覆盖
    // 全平面行且 padUp=fmap H 向前 pad（streamK CalB1HiCopyParams 同语义：全 K 窗 b1SrcHiGm=-padUp<0
    // → padUp=padUp/l1H=hi）——padUp=0 会使窗口行错位一格，边界窗读到 NZ 分形未写尾部
    // （nValue=36 非整分形，n=36..47 未初始化）→ L0B 垃圾
    self->ctx.load3d_.l1H = static_cast<uint16_t>(self->ctx.tiling_->hi);
    self->ctx.load3d_.padList[2] = self->ctx.tiling_->padUp;
    // 恒等式-预置沿用：mExtension 与 LoadL12L0b:168 同式；kExtension/channelSize 已由
    // CalcParamsL12L0b 于 FrCompute:123 预置，不在此设
    self->ctx.load3d_.mExtension = baseUseK;
    // 恒等式③：kStartPt 起点恒 0
    self->ctx.load3d_.kStartPt = 0;
    // 恒等式⑤：repeatStride=hwK_（singleCoreCin=32>8 恒真分支）；dstStride 的 ShiftCeilM0 ceil 除
    // 为唯一保留的除/模类操作（HK-1 条目 6，同式不改）；每 kiter 恰 1 次配置（频率与现状同频）
    uint16_t repeatStride = static_cast<uint16_t>(self->ctx.hwK_);
    uint8_t repeatTime = 2;    // 引擎 DOUBLE（conv_bp_sub_func_deterministic_common.h:31）
    uint8_t repeatMode = 1;    // K方向repeat
    uint16_t dstStride = static_cast<uint16_t>(ShiftCeilM0(self->ctx.baseUseN_, self->ctx.tiling_->n0));
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
    LoadDataRepeatParamWithStride repeatParam = {repeatStride, repeatTime, repeatMode, dstStride};
    SetLoadDataRepeatWithStride(repeatParam);
#else
    LoadDataRepeatParam repeatParam = {repeatStride, repeatTime, repeatMode, dstStride};
    SetLoadDataRepeat(repeatParam);
#endif
    // 恒等式④：18 循环计数器化——模判定值无关恒真：(i+1)·cs≡0 (mod hwK·cs) ⟺ (i+1)≡0 (mod hwK)
    // ⟺ ++bcnt==hwK_（P-24 前提④，cs≠0、hwK≥1 为域保证）；fr 真实序列（cs=8、hwK_=9、dstStride=18，
    // case1/case2 全域同构）：装载 src 偏移 {0,8,…,64}∪{144,152,…,208}（步进 8），环内跳变 2 次——
    // i=8: 72→144、i=17: 216→288 终态且末次跳变不产生装载；baseBlock=128 元素（=n0×k0，512B，与引擎
    // load_l1_to_l0.h:145 constexpr 同源，非跨面契约），l0b[i*128] 常量步进地址。
    // 净效果：除/模类 23 条删 22 留 1（SUG-2 精算），18 条 load3d 背靠背发射（发射串行链消除）
    uint32_t bcnt = 0;
    for (uint16_t i = 0; i < dstStride; i++) {
        // 每次k方向的dst地址跳512B
        constexpr uint32_t baseBlock = 128; // self->ctx.tiling_->n0 * self->ctx.tiling_->k0
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
        LoadDataWithStride(l0b[i * baseBlock], self->ctx.cacheB1BufPing_, self->ctx.load3d_);
#else
        LoadData(l0b[i * baseBlock], self->ctx.cacheB1BufPing_, self->ctx.load3d_);
#endif
        // 每次k方向上src跳一个cin0（步进源=tiling_->channelSize，与引擎 :152 同源；P-25 禁 load3d_.channelSize）
        self->ctx.load3d_.kStartPt += self->ctx.tiling_->channelSize;
        if (++bcnt == self->ctx.hwK_) {
            // 跳过已经repeat的数据（与引擎 :157 同式同源）
            self->ctx.load3d_.kStartPt += (self->ctx.hwK_ * self->ctx.tiling_->channelSize);
            bcnt = 0;
        }
    }
    // 无 DeQue/无 Free：isLoad2L1B/isFreeBL1 fr 恒 false（:129-130）；驻留租约窗口级，
    // b1PingPongFlag=true 恒定取 Ping 侧（:195 现状实参——cacheB1BufPing_）
}

// ---------------- B 链合并窗装载（MOD_DESIGN_b1fullload HK-1，承 kiter_body HK-1 扩展）：(a') N-sub K-merge ----------------
// 行为 = 每 bd 全 K 窗按 N=288 拆 2×144 列 sub，每 sub 单次合并装载（mExt=winK 全窗行数、
// dstStride=subN/n0=9、双 sub 分居 L0B 两半区各 23,040B≤32KB）；恒等式机制（kiter_body 版）承袭：
//   恒等式① mStartPt ≡ 0（窗基点——分段窗口基点 k×baseK 的并集 = 单窗 0 起 winK 行）
//   恒等式② l1H=hi / padList[2]=padUp（驻留平面整平面窗口语义，padUp 危险注释保留于函数体）
//   恒等式③ kStartPt 起点=kStartPtBase（sub0=0 / sub1=hkwk16=hwK_×n0——现状序列后半起点在飞值）
//   恒等式④ 9 循环计数器化（值无关恒真，P-24 前提④）——两 sub 合计 = 现状 18 条 src 序列逐点相等
//   恒等式⑤ repeatStride=hwK_（singleCoreCin=32>8 恒真分支，P-24 前提⑤）
// ⚠ P-25 同名异义：kStartPt 步进/跳变一律用 tiling_->channelSize（fr=8，引擎 load_l1_to_l0.h:152/
//   :155/:157 同源——P-24⑦）；禁混 load3d_.channelSize（fractal 参数，fr=32）；dstStride 18→9 属
//   load3d 参数族变更（P-25 关联预警）；sub1 起点 144 必须以 hwK_×n0 表达（P-23 纪律）。
// ⚠ P-24 复用前提⑧~⑪（M4-R17 版）：⑧ baseN/2 对 n0 整除（域定义 hk=wk=3 ∧ FR_RES_CIN=32）；
//   ⑨ L0C n-slice-major（large kernel 先例）；⑩ L0B 覆写许可=bd 级交叉双令牌（M_MTE1 域
//   AllocEventID 动态分配，tokSub 按装载子配对交叉释放，单值串行 1:1，HK-2/HK-6）；⑪ L0B 半区
//   **bd 级翻转绑定**（halfSel=bd&1 派生，sub0→half(bd&1)/sub1→half((bd&1)^1)，禁窗内局部索引）
//   + L0A 半区由 k 级 flag 驱动——两套令牌节奏解耦禁混用。fr 域扩展复用前逐条重验，否则静默数值错
//   （P-23 同族）。
template <class Intf>
__aicore__ inline void FrLoadBChunkFmapResident(Intf* self, LocalTensor<typename Intf::SrcT>& l0b,
                                                uint32_t mExt, uint32_t kStartPtBase, uint8_t halfSel)
{
    // 半区选择（(a') M4-R17：显式参数 halfSel **bd 级翻转式**——装载 sub0 传 bd&1、sub1 传 (bd&1)^1
    // （bd=:257 全局 batchDout 序号，跨窗连续），相邻 bd 异半区=2-deep 交叉并行载体；P-24 前提⑪：
    // 与 L0A k 级 flag 彻底解耦，禁回混读取；跨 dk 段重置无害（设计 SUG-6 三重论证））
    constexpr uint32_t l0bPingPongAddr = TOTAL_L0B_SIZE / 2 / sizeof(typename Intf::SrcT);
    l0b = self->ctx.l0bBuf_.template Get<typename Intf::SrcT>();
    if (halfSel) {
        l0b = l0b[l0bPingPongAddr];
    }
    // 恒等式①（(a') 修订）：mStartPt ≡ 0（窗基点）——合并窗覆盖全 K 行，窗口起点恒平面首行
    // （kiter_body 分段窗口基点 k×baseK 的三段并集 = 单窗 0 起 winK 行，装载行集逐行相等）
    self->ctx.load3d_.mStartPt = 0;
    // 恒等式②：B 窗口参数（原 processor.h:178-181 padUp 危险语义注释原样迁移至此）：
    // 驻留平面为整 fmap din 平面 [hi][wi][32cin]（ResidentLoadGroup 装载粒度），load3d 窗口须覆盖
    // 全平面行且 padUp=fmap H 向前 pad（streamK CalB1HiCopyParams 同语义：全 K 窗 b1SrcHiGm=-padUp<0
    // → padUp=padUp/l1H=hi）——padUp=0 会使窗口行错位一格，边界窗读到 NZ 分形未写尾部
    // （nValue=36 非整分形，n=36..47 未初始化）→ L0B 垃圾
    self->ctx.load3d_.l1H = static_cast<uint16_t>(self->ctx.tiling_->hi);
    self->ctx.load3d_.padList[2] = self->ctx.tiling_->padUp;
    // 恒等式-预置沿用（(a') 参数化）：mExtension=mExt=全 K 窗行数 winK（LoadL12L0b:168 同式
    // `mExtension=baseUseK` 的取值泛化，必证②证据链）；kExtension/channelSize 已由 CalcParamsL12L0b
    // 于 FrCompute:208 预置，不在此设
    self->ctx.load3d_.mExtension = mExt;
    // 恒等式③（(a') 参数化）：kStartPt 起点=kStartPtBase——sub0=0（恒等式③现值）、
    // sub1=hkwk16=hwK_×n0（现状 18 条序列第二段起点，load_l1_to_l0.h:123 同式在飞值非新值）
    self->ctx.load3d_.kStartPt = kStartPtBase;
    // 恒等式⑤：repeatStride=hwK_（singleCoreCin=32>8 恒真分支）；dstStride 的 ShiftCeilM0 ceil 除
    // 为唯一保留的除/模类操作，同式同源——实参从 N 全宽换为 sub 宽（(a') dstStride 18→9，P-25 参数族）
    const uint32_t subN = self->ctx.baseUseN_ / 2; // sub 列宽 144（HK-4 派生式；P-24 前提⑧ baseN/2 对 n0 整除）
    uint16_t repeatStride = static_cast<uint16_t>(self->ctx.hwK_);
    uint8_t repeatTime = 2;    // 引擎 DOUBLE（conv_bp_sub_func_deterministic_common.h:31）
    uint8_t repeatMode = 1;    // K方向repeat
    uint16_t dstStride = static_cast<uint16_t>(ShiftCeilM0(subN, self->ctx.tiling_->n0));
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
    LoadDataRepeatParamWithStride repeatParam = {repeatStride, repeatTime, repeatMode, dstStride};
    SetLoadDataRepeatWithStride(repeatParam);
#else
    LoadDataRepeatParam repeatParam = {repeatStride, repeatTime, repeatMode, dstStride};
    SetLoadDataRepeat(repeatParam);
#endif
    // 恒等式④（(a') 计数器结构不变）：9 循环计数器化——模判定值无关恒真：(i+1)·cs≡0 (mod hwK·cs)
    // ⟺ ++bcnt==hwK_（P-24 前提④）；sub 真实序列（cs=8、hwK_=9、dstStride=9）：sub0 装载 src 偏移
    // {0,8,…,64}、sub1={144,152,…,208}（kStartPtBase 起步+步进 8；环内跳变 1 次 i=8 跳 +72，末次
    // 跳变不产生装载）——两 sub 合计 = 现状 18 条序列逐点相等（kiter_body HK-1-4）；baseBlock=128
    // 元素（=n0×k0，512B，与引擎 load_l1_to_l0.h:145 constexpr 同源），l0b[i*128] 常量步进地址；
    // dst 侧 ⌈mExt/k0⌉=5 层×9 nb 指令自动展开（k-frac-major，必证①，R6 引擎注释模型）。
    // 净效果：每 bd load3d 54→18 条（−67%，feasibility §1.2），字节面零变化
    uint32_t bcnt = 0;
    for (uint16_t i = 0; i < dstStride; i++) {
        // 每次k方向的dst地址跳512B
        constexpr uint32_t baseBlock = 128; // self->ctx.tiling_->n0 * self->ctx.tiling_->k0
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
        LoadDataWithStride(l0b[i * baseBlock], self->ctx.cacheB1BufPing_, self->ctx.load3d_);
#else
        LoadData(l0b[i * baseBlock], self->ctx.cacheB1BufPing_, self->ctx.load3d_);
#endif
        // 每次k方向上src跳一个cin0（步进源=tiling_->channelSize，与引擎 :152 同源；P-25 禁 load3d_.channelSize）
        self->ctx.load3d_.kStartPt += self->ctx.tiling_->channelSize;
        if (++bcnt == self->ctx.hwK_) {
            // 跳过已经repeat的数据（与引擎 :157 同式同源）
            self->ctx.load3d_.kStartPt += (self->ctx.hwK_ * self->ctx.tiling_->channelSize);
            bcnt = 0;
        }
    }
    // 无 DeQue/无 Free：isLoad2L1B/isFreeBL1 fr 恒 false（:129-130）；驻留租约窗口级，
    // b1PingPongFlag=true 恒定取 Ping 侧（:195 现状实参——cacheB1BufPing_）
}

// ---------------- Compute 钩子实现：batchDout 循环 + 驻留平面选择 + 引擎 ComputeLoop ----------------
template <class Intf>
__aicore__ inline void FrCompute(Intf* self, ConvolutionBackpropFunc::Out2L1ScalarParams& out2L1Params)
{
    if ASCEND_IS_AIV {
        return; // VecRole=None 早退（AIC 侧零跨核 Wait → 安全前提 2.1 §7.1）
    }
    auto& ctx = self->ctx;
    auto& frCtx = ctx.frCtx;
    const auto* t = ctx.tiling_;
    LocalTensor<typename Intf::SrcT> l0a;
    LocalTensor<typename Intf::SrcT> l0b;     // 短路域单视图（kiter_body 语义，R20）
    LocalTensor<typename Intf::SrcT> l0bSub0; // 乒乓域 half(bd&1) 视图（R17 翻转绑定，kIter≥2 专属）
    LocalTensor<typename Intf::SrcT> l0bSub1; // 乒乓域 half((bd&1)^1) 视图（R17 翻转绑定，kIter≥2 专属）
    LocalTensor<typename Intf::L0cT> l0c;

    // ---- ComputeInit 场景版（引擎 ComputeInit 的驻留改造：isSplitKernelHW 恒 false 不清 L0C） ----
    if (ctx.l0cPingPongFlag_) {
        l0c = ctx.l0cPing_.template AllocTensor<typename Intf::L0cT>();
    } else {
        l0c = ctx.l0cPong_.template AllocTensor<typename Intf::L0cT>();
    }
    // 引擎 Compute::call 入场语义（conv_bp_func_arch35.h:117-121 逐字对齐）：baseUseM_/baseUseN_
    // 逐 tile 现算。GetTensorC 在 Compute 返回后消费 baseUseM_（Fixpipe dnNum/srcStride）——
    // 若不设或 save/restore 恢复成 InitParams 的 0，Fixpipe dnNum=0/srcStride=0 退化 →
    // L0C→GM 野写（P-12 真根因；本场景 M/N 均单块恒满：baseUseM_=tailM_=64[方案 0 FR_RES_M]/
    // baseUseN_=tailN_=288）
    ctx.baseUseM_ = (ctx.curMIdx_ + 1 == ctx.mIter_) ? ctx.tailM_ : ctx.tiling_->baseM;
    ctx.baseUseN_ = ((ctx.curNIdx_ + 1) % ctx.cinHkWkLoop_ == 0) ? ctx.tailN_ : ctx.tiling_->baseN;
    const uint32_t baseUseMBak = ctx.baseUseM_;
    ConvolutionBackpropFunc::CalcParamsL12L0a<Intf>(self);
    ConvolutionBackpropFunc::CalcParamsL12L0b<Intf>(self);
    ConvolutionBackpropFunc::CalcParamsMmad<Intf>(self);

    // ---- 场景参数（引擎 CalOut2L1ScalarParams 的 B 侧分支在 isLoad2L1B=false 下不执行，此处等值补齐） ----
    out2L1Params.isLoad2L1A = false; // 方案 2：A1 由窗口层场景侧装载（FrLoadA1Window TQue 同步），
    out2L1Params.isFreeAL1 = false;  // 引擎 A1 GM 路径整窗关闭（DeQue/Free 均不触发）
    out2L1Params.isLoad2L1B = false; // B1 驻留：GM→L1 路径不触发，ExecuteMTE1L0b 不 DeQue/不 Free
    out2L1Params.isFreeBL1 = false;
    out2L1Params.isLastMAL1 = (ctx.mIter_ - 1) == ctx.curMIdx_;
    if constexpr (Intf::Config::cType::format == ConvolutionBackprop::CubeFormat::NCDHW) {
        out2L1Params.out2A1SrcAddr = static_cast<uint64_t>(ctx.curMIdx_) * ctx.tiling_->baseM *
                                     ctx.tiling_->dout * ctx.hwO_;
    } else {
        out2L1Params.out2A1SrcAddr = static_cast<uint64_t>(ctx.curMIdx_) * ctx.tiling_->baseM;
    }
    int32_t woIterateTimes = 1;
    ConvolutionBackpropFunc::calculateWoIterTimes<Intf>(self, woIterateTimes, ctx.tiling_->splitWo);
    ConvolutionBackpropFunc::updateSingleShapeWoI<Intf>(self, out2L1Params, 1, 0, ctx.tiling_->splitWo);
    const uint64_t singleShapeHi = ctx.singleShapeHo_ * ctx.tiling_->strideH + ctx.strideKernelDilationH;
    out2L1Params.singleShapeHi = ctx.tiling_->hi > singleShapeHi ? singleShapeHi : ctx.tiling_->hi;
    ctx.bL1cin1CopyLen = ctx.singleShapeCin_; // = 32（与引擎 CalOut2B1Params 在本折叠下的结果等值）

    // ---- 方案 2'（「窗口=轮」，LOG 4.3B 第 5 轮契约）：窗口级连续 k 流水（R20 双域分派版）----
    //      一次窗口轮内串行完成窗口内全部 bd 的 L0B/L0A 装载 + Mmad（per-bd Mmad 连续片，风险①方案 a）：
    //      ComputeLoop 调用边界/前置分支（k=0-only LoadToA1/B1 门控 + bookkeeping + UpdateIdx）全部消除，
    //      k-iter 本体：短路域（kIter==1）=kiter_body 保留态热路径；乒乓域（kIter≥2）= (a') N-sub
    //      K-merge 合并窗重构（MOD_DESIGN_b1fullload HK-1/HK-2，R17 乒乓绑定）——MTE1/Mmad 流水跨 bd 连续，
    //      窗口级固定开销（A1 TQue alloc/EnQue/DeQue/Free 已窗口化 +本轮消除的 per-bd 轮壳）收敛到窗级。
    //      轮数：ComputeLoop 轮 648/324 → 27/54（case2 24×/case1 6×）；Mmad 指令数不变。
    //      HR-2：Mmad 序 = bd 递增（pad bd 跳过）× k 递增——与方案 0/2 逐指令一致，天然确定性保持（③）。
    bool isFirstMmad = true;
    const uint64_t totalBd = ctx.singleShapeBatch_;   // batch×dout（SetSingleShape 不变）
    const uint64_t winBd = t->singleCoreBatch;        // 窗口 bd 数 = batchExtent×dout（host 同字段）
    const uint32_t perBdKIter = static_cast<uint32_t>(ctx.kIter_); // 每 bd k 迭代数 = ⌈ho×wo/baseK⌉（不变）
    const uint64_t batchDoutEnd = ctx.batchDoutStartIdx_ + totalBd;
    const uint64_t groupBase = static_cast<uint64_t>(frCtx.curGroupSlot) * frCtx.groupSlice;
    // LoadToA1 bookkeeping 等值接管（引擎 k=0-only 路径消除后场景侧一次性现算，per-tile-dk 常量）：
    //   alignedL1UseKa = ⌈(singleShapeHo_×wo)/k0⌉×k0（kaStepIdx=0 tail 公式，=A1 槽位行数）
    //   alignedL1UseM = ⌈(isLastMAL1? tailM_: baseM)/m0⌉×m0（本场景恒 64）；Pong 侧同值（flag 恒 Ping）
    ctx.alignedL1UseKaPing_ = ShiftCeilChannelSize<Intf>(ctx.singleShapeHo_ * t->wo, t->k0) * t->k0;
    ctx.alignedL1UseKaPong_ = ctx.alignedL1UseKaPing_;
    const uint64_t l1UseM = out2L1Params.isLastMAL1 ? ctx.tailM_ : ctx.tiling_->baseM;
    ctx.alignedL1UseMPing_ = ShiftCeilM0(l1UseM, t->m0) * t->m0;
    ctx.alignedL1UseMPong_ = ctx.alignedL1UseMPing_;
    // (a') 派生常量（HK-4：首用处 inline 派生，运行时值 kernel 私有、host 不消费——C4 不触发；
    // R9 补注：bd 级事件 id 不入常量区——AllocEventID 动态分配[FrCompute 入口]，常量区禁
    // hard-code 事件 id[P-28 防再遇①：H1 根因即 hard-code id 撞运行期保留号]）
    const uint32_t subN = ctx.baseUseN_ / 2; // sub 列宽 144（P-24 前提⑧：baseN/2 对 n0=16 整除）
    const uint32_t subNB = subN / t->n0; // 每 sub 的 n0-block 数 9
    const uint32_t kFracStride = subNB * 128; // 合并窗一个 k-frac 层的元素跨度 1152（128=n0×k0 引擎同源）
    const uint32_t subL0cStride = ctx.baseUseM_ * subN; // L0C 内 sub1 的 N 区偏移 9216（n-slice-major，必证④，
                                                        // 先例 large_kernel_func.h:130-131 slice×baseM×n0 同构）
    const uint32_t winK = static_cast<uint32_t>(ctx.singleShapeHo_ * t->wo); // 全 K 窗实动行数（=ΣbaseUseK，36|9）
    const uint32_t sub1Start = static_cast<uint32_t>(ctx.hwK_) * t->n0; // sub1 装载 kStartPt 起点 hkwk16=144
                                                                       // （P-23/P-25：以 hwK_×n0 表达禁魔数）
    // ---- (a') R9+R17+R20：dk 段粒度动态事件（局部 TEventID，零 ctx 字段/零白名单扩大）——tok 四段
    //      门控 perBdKIter>=2（乒乓域专属，短路域零接触=零 Alloc/零 Set/零 Wait/零 Release——归因②
    //      令牌 op 消除）；P-28 纪律①：核内新增事件一律 AllocEventID 池取号，禁 hard-code 数字 id
    //      （H1 根因=hard-code id 撞 CANN 模板 TQue 内部自动同步/runtime 同域保留 id——池取号结构性
    //      排除）；M→MTE1 方向在飞先例 wino_mmad.h:321-322。tokSub_x = sub_x 目标半区的写许可
    //      （R17 按装载子配对交叉释放）；回收 API 实名 ReleaseEventID（设计伪码 FreeEventID 的对称
    //      形态，kernel_tpipe.h:475-476 编译门核实）
    TEventID tokSub0 = 0;
    TEventID tokSub1 = 0;
    if (perBdKIter >= 2) { // kIter 运行期常量 ⇒ 分支判定全核一致（R20 互斥完备：==1 ⇔ 短路 / ≥2 ⇔ 乒乓）
        tokSub0 = ctx.pipe_.template AllocEventID<HardEvent::M_MTE1>();
        tokSub1 = ctx.pipe_.template AllocEventID<HardEvent::M_MTE1>();
        // 预置 Set（Alloc 后紧邻——wino_mmad.h:41-42 逐字先例）：乒乓域 bd 0 首装载许可
        SetFlag<HardEvent::M_MTE1>(tokSub0);
        SetFlag<HardEvent::M_MTE1>(tokSub1);
    }
    for (uint64_t winStart = ctx.batchDoutStartIdx_; winStart < batchDoutEnd; winStart += winBd) {
        const uint32_t winLen = static_cast<uint32_t>(winStart + winBd <= batchDoutEnd ? winBd :
                                                                                        batchDoutEnd - winStart);
        // ③⑤ A1 窗口装载（分段 Nd2Nz + TQue 同步；pad bd 段跳过；bd 基址直算无累计漂移）
        LocalTensor<typename Intf::SrcT> winBuf = FmapResident::FrLoadA1Window<Intf>(self, winStart, winLen);
        for (uint64_t bd = winStart; bd < winStart + winLen; bd++) {
            // 驻留平面选择（load3d 无 D 轴参数的根因对策：D 轴选择落在 L1 源平面偏移；pad bd 跳过
            // ——与方案 0 UpdateSrcAddrBaseOnBatchDoutIdx 的整 bd skip 判定逐项等价，dkStartIdx_=dkIdx）
            FrPlaneAddr addr;
            if (!FmapResident::CalcPlaneAddr(addr, t, bd, ctx.dkStartIdx_, groupBase, frCtx.planeElems)) {
                continue;
            }
            ctx.cacheB1BufPing_ = frCtx.residentBuf[static_cast<int64_t>(addr.planeOff)];
            // A1 槽位视图（窗口内 bd_local 槽；槽内布局 = 引擎单 bd A1 逐字节同构 → L0A 装载零改动）
            ctx.cacheA1BufPing_ = winBuf[static_cast<int64_t>(bd - winStart) *
                                         static_cast<int64_t>(frCtx.a1SlotElems)];
            // k-iter 本体（R20 双域分派，MOD_DESIGN_b1fullload HK-2/§M4.0）：
            //   短路域（kIter==1，case2）=kiter_body 保留态热路径——4 参 FrLoadBChunkFmapResident
            //   逐字（恒等式②直读 tiling，不依赖 fr 域未初始化 bL1* 字段[BLK-3 根因消除]）；halfSel=
            //   flag 派生=kiter_body 2-deep 原生形态；单 macro n=288+单 MTE1_M+k 级令牌原序；
            //   dstStride=18 全宽单链（R24：kIter==1 域无拆分收益⇒单链最优）；
            //   乒乓域（kIter≥2，case1）=(a') 全套——Wait(k 级) → A 装载前移（R12）→ k=0 门内 B 双窗
            //   装载（装载序 sub1 先=许可序，R17 纪律②）→ 双 mmad（isFirstMmad/isFirstMmadSub1 双链
            //   首快照，R10）→ 末迭代交叉释放 Set(tokSub1)@mmad0 后/Set(tokSub0)@mmad1 后 + k 级
            //   Set/翻转（L0A 专用）；2-deep 交叉并行（R17 结构保证）；
            //   ⚠ 防误接（R24 SUG-6 升级）：bL1HiCopyLen*/bL1PadUp* 两域均不消费（4 参/5 参版均直读
            //   tiling）⇒ 永久未初始化+全域禁消费——禁向 fr 路径误接；⚠ 令牌语义层见 §M4.4-HR-3
            //   分域 trace + R-P1（sync-check 静态配对不覆盖许可语义）
            if (perBdKIter == 1) {
                // ---- R20+R23 短路域（case2/kIter==1 单 chunk）：kiter_body 热路径（4 参版保留态
                //      :280 逐字调用）；k=0=last（kIter=1 ⇒ 单迭代，case2 tailK=9=winK[恒等性 R24]）----
                ctx.baseUseK_ = ctx.tailK_;
                WaitFlag<HardEvent::M_MTE1>(ctx.l0aPingPongFlag_ & 1);
                FmapResident::FrLoadBChunkFmapResident<Intf>(self, l0b, ctx.baseUseK_, 0);
                ConvolutionBackpropFunc::ExecuteMTE1L0a<Intf>(self, out2L1Params, l0a, true, false, true, true, 0);
                ConvolutionBackpropFunc::ExecuteMmad<Intf>(self, l0a, l0b, l0c, isFirstMmad); // 单 mmad [64,288,k=tailK]
                SetFlag<HardEvent::M_MTE1>(ctx.l0aPingPongFlag_);
                ctx.l0aPingPongFlag_ ^= ctx.useL0PingPong_;
            } else {
                // ---- 乒乓域（kIter≥2：case1 kIter=3/中间域 kIter=2）——R17 全套（attempt3 原样）----
                for (uint32_t k = 0; k < perBdKIter; ++k) {
                    const bool isLastKIter = (k + 1 == perBdKIter);
                    ctx.baseUseK_ = isLastKIter ? ctx.tailK_ : t->baseK; // mmad_.k 与 A 侧行数源
                    WaitFlag<HardEvent::M_MTE1>(ctx.l0aPingPongFlag_ & 1); // k 级令牌 id 0/1（R1 后角色=L0A 覆写许可专用）
                    ConvolutionBackpropFunc::ExecuteMTE1L0a<Intf>(self, out2L1Params, l0a, true, false,
                                                                  isLastKIter, isLastKIter, k); // R12 前移：load2d 先于 B 装载
                    if (k == 0) {
                        // B 双窗装载（§M4.0 定稿：每 bd 恰一次；许可=bd 级 tok 对——段首预置 Set 覆盖 bd 0）
                        // R17 装载序 sub1 先（=许可序：tokSub1 许可=mmad0(g−1) 完成早于 tokSub0=mmad1(g−1)，
                        // 稳态周期 481 vs 541ns/bd 结构性差 60ns[case2]，非可选优化——R17 附加纪律②）
                        WaitFlag<HardEvent::M_MTE1>(tokSub1); // half((bd&1)^1) 释放证据 ← Set(tokSub1)@mmad0(g−1,last)
                        FmapResident::FrLoadBChunkFmapResident<Intf>(self, l0bSub1, winK, sub1Start, /*halfSel=*/(bd & 1) ^ 1);
                        WaitFlag<HardEvent::M_MTE1>(tokSub0); // half(bd&1) 释放证据 ← Set(tokSub0)@mmad1(g−1,last)
                        FmapResident::FrLoadBChunkFmapResident<Intf>(self, l0bSub0, winK, 0, /*halfSel=*/bd & 1);
                    }
                    bool isFirstMmadSub1 = isFirstMmad; // R10 链首快照：sub0/sub1 为两条独立 L0C 累加链
                                                        // （ExecuteMmad 按 ref 清零 func_common.h:370——
                                                        // sub1 链首必须取 sub0 消费前的值，否则 bd0,k0
                                                        // sub1 退化 add 模式累加 L0C 未初始化值）
                    ctx.mmad_.n = subN;                    // 乒乓域专属覆写（短路域保持 CalcParamsMmad 288 默认）
                    ctx.srcL0bOffset_ = 2*k * kFracStride; // sub0 k 组视图（必证①：k-frac-major 层 2k/2k+1）
                    ctx.dstL0cOffset_ = 0;                 // sub0 写 L0C N 区前半（=现状恒 0）
                    ConvolutionBackpropFunc::ExecuteMmad<Intf>(self, l0a, l0bSub0, l0c, isFirstMmad); // MTE1_M 第 1 对
                    if (isLastKIter) {
                        // R17 交叉释放①：mmad0 读 half(bd&1) 完成 → 释放给 sub1(g+1)（写 half((g+1)&1^1)=half(bd&1)）
                        SetFlag<HardEvent::M_MTE1>(tokSub1);
                    }
                    ctx.srcL0bOffset_ = 2*k * kFracStride; // sub1 同层视图（l0bSub1 绑定 half((bd&1)^1) 基址）
                    ctx.dstL0cOffset_ = subL0cStride;      // sub1 写 L0C N 区后半（n-slice-major，必证④）
                    ConvolutionBackpropFunc::ExecuteMmad<Intf>(self, l0a, l0bSub1, l0c, isFirstMmadSub1); // R10 传快照
                    if (isLastKIter) {
                        // R17 交叉释放②：mmad1 读 half((bd&1)^1) 完成 → 释放给 sub0(g+1)（写 half((g+1)&1)=half((bd&1)^1)）
                        SetFlag<HardEvent::M_MTE1>(tokSub0);
                    }
                    SetFlag<HardEvent::M_MTE1>(ctx.l0aPingPongFlag_);
                    ctx.l0aPingPongFlag_ ^= ctx.useL0PingPong_;
                }
                // (a') HK-3：bd 尾 ctx offset restore（乒乓域专属——R20 要点④：短路域不设置，恒 0
                // 初始化态 kiter_body 语义；save/restore 先例 large_kernel_func.h:122/:174；mmad_.n 无需
                // 恢复：CalcParamsMmad 于每 Compute 开头 :208 重设 288，逐 dk 段天然复位）
                ctx.srcL0bOffset_ = 0;
                ctx.dstL0cOffset_ = 0;
            }
        }
        ctx.a1Ping_.FreeTensor(winBuf); // 窗口租约释放（单槽 depth-1：下一窗口 Alloc 前必须 Free）
    }
    // ---- (a') R15+R20：段尾排空+Release（**乒乓域专属门控**——短路域零接触：kIter==1 域 tok
    //      从未 Alloc/从未 Set ⇒ 无 pending 无需排空，池无占用无需归还）逐 id 对账表（乒乓域）：
    //      段首预置 +1 → 每实算 bd [Wait+Set] 净 0 → 末实算 bd 后 +1（pending）→ 排空 −1 →
    //      Release 时刻净 0（任何池语义下干净归还）----
    if (perBdKIter >= 2) {
        WaitFlag<HardEvent::M_MTE1>(tokSub0);
        WaitFlag<HardEvent::M_MTE1>(tokSub1);
        // 回收 API 实名 ReleaseEventID（设计伪码 FreeEventID 的对称形态，kernel_tpipe.h:475-476 编译门核实）
        ctx.pipe_.template ReleaseEventID<HardEvent::M_MTE1>(tokSub0);
        ctx.pipe_.template ReleaseEventID<HardEvent::M_MTE1>(tokSub1);
    }
    if (isFirstMmad) {
        // 全 dk 段全 pad：零填充（y 该 dk 段必须为 0 而非脏数据；b1Ping_/a1Ping_ 清零通道已 InitBuffer）
        ConvolutionBackpropFunc::ClearBaseMNL0C<Intf>(self, l0c);
    }
    ctx.baseUseM_ = baseUseMBak;
    if (ctx.l0cPingPongFlag_) {
        ctx.l0cPing_.EnQue(l0c);
    } else {
        ctx.l0cPong_.EnQue(l0c);
    }
}

// ---------------- IterateAll 钩子实现：tile-chunk 循环 + 驻留租约 + 逐 dk 段直出 ----------------
template <class Intf>
__aicore__ inline void FrIterateAll(Intf* self, const GlobalTensor<typename Intf::DstT>& output, uint8_t enAtomic)
{
    if ASCEND_IS_AIV {
        return;
    }
    auto& ctx = self->ctx;
    auto& frCtx = ctx.frCtx;
    const auto* t = ctx.tiling_;

    if (!FmapResident::DecodeChunk(frCtx, t, block_idx)) {
        return; // 超用核/余核（dw End 无跨核 Wait，直接返回安全——MNStreamK :57-60 先例）
    }
    enAtomic = 0; // 全覆写直出（每元素恰一核一写，HR-2 证据 4/HR-5）
    // dedy 基线锚定（真根因#3 修复）：SetOutBackprop 覆写 ctx.outBackPropGlobal_——逐 tile 平移
    // 必须从本基线出发（原实现 ctx.outBackPropGlobal_[m×…] 在已平移张量上累加 → 累计漂移 →
    // batch 步进叠加后 A 侧 GM 越界；块内首 tile 前的 ctx 值即 Init 传入的原始张量）
    frCtx.dedyBase = ctx.outBackPropGlobal_;

    for (uint64_t tt = frCtx.tileStart; tt < frCtx.tileEnd; tt++) {
        const FrTileDesc tile = FmapResident::DecodeTile(tt, frCtx.mCnt);
        // 驻留租约：组切换时装载新槽位（chunk 内组号单调 → 至多一次；首组装 slot 0）
        if (static_cast<int32_t>(tile.g) != frCtx.curGroup) {
            const int32_t slot = (frCtx.curGroupSlot == -1) ? 0 : (frCtx.curGroupSlot == 0 ? 1 : 0);
            FmapResident::ResidentLoadGroup<Intf>(self, ctx, tile.g, slot);
        }
        ctx.curMIdx_ = 0; // tile M=64=baseM 单块（mIter_=1）；tile.m 项经 y/dedy 基址注入
        ctx.curNIdx_ = 0; // N=288=baseN 单段；g/dk 项经 y 基址注入
        // dedy tile.m 段切片（NCDHW cout 段）：A1 装载地址经张量平移携带 m 项（FR_RES_M=64，方案 0），
        // out2A1SrcAddr 保持相对 0（真根因#3：平移基线化——从 frCtx.dedyBase 出发而非
        // ctx.outBackPropGlobal_ 自身）
        self->SetOutBackprop(frCtx.dedyBase[static_cast<int64_t>(tile.m * FR_RES_M * t->dout *
                                                                 t->ho * t->wo)]);
        // 段形状（引擎语义对齐 streamK 单基本块）：M=64（FR_RES_M）；N=32cin×hkwk=288（单 dk 段宽）；
        // K=ho×wo（单 batchDout 窗口）；batch=batch×dout（K 全载：FrCompute 内全 batchDout 循环）
        self->SetSingleShape(FR_RES_M, static_cast<uint64_t>(FR_RES_CIN) * t->hk * t->wk,
                             static_cast<uint64_t>(t->ho) * t->wo, FR_RES_CIN,
                             static_cast<uint64_t>(t->batch) * t->dout);
        // y 段基址（S6 offsetC tile 项）：m×64×cin×dkhkwk + g×(32×dkhkwk)；dk 项逐段累加
        const uint64_t dkhkwk = static_cast<uint64_t>(t->dk) * t->hk * t->wk;
        int64_t dstBase = static_cast<int64_t>(tile.m * FR_RES_M * t->cin * dkhkwk +
                                               tile.g * (FR_RES_CIN * dkhkwk));
        for (uint32_t dkIdx = 0; dkIdx < t->dk; ++dkIdx) { // dk 外层循环（逐段直出）
            self->SetStartIdx(0, 0, static_cast<int32_t>(dkIdx)); // batchDout 起点=0，dkStartIdx_=本段
            ConvolutionBackpropFunc::Out2L1ScalarParams params;
            self->Compute(params); // → FrCompute（K 全载单链累加至 L0C [32,288]）
            // 直出：引擎 GetTensorC（nSize=32 真实值 [HR-5]；Fixpipe 内部偏移项 curMIdx_/curNIdx_ 均为 0）
            self->GetTensorC(output[dstBase + static_cast<int64_t>(dkIdx * t->hk * t->wk)], enAtomic);
        }
        ctx.isFirstIter_ = true;
    }
}

} // namespace FmapResident
} // namespace ConvolutionBackprop

#endif // FMAP_RESIDENT_PROCESSOR_H
