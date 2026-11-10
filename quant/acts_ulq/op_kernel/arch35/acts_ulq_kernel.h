/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#ifndef ACTS_ULQ_KERNEL_H_
#define ACTS_ULQ_KERNEL_H_

#include "kernel_operator.h"
#include "acts_ulq_tiling_struct.h"

// ============================================================
// ActsULQ kernel —— elewise 一维切分实现(按一维连续布局切分:
// 每核 blockFormer 基块 + ubFormer 元素 UB 段)
//
// 预期调用形态(acts_ulq.cpp 入口按此形态自洽):
//   GET_TILING_DATA_WITH_STRUCT(ActsUlqTilingData, td, tiling);
//   ActsUlqKernel<DTYPE_X, DTYPE_CLAMP_MIN_MASK> kernel;
//   kernel.Init(x, clamp_min, clamp_max, y, clamp_min_mask, clamp_max_mask,
//               x_clamped_loss, &td);
//   kernel.Process();
// (RANK 模板分叉取消;acts_ulq_struct.h 的 ASCENDC_TPL 声明已随本形态删除)
//
// tiling 契约(ActsUlqTilingData):
//   - blockIdx ∈ [0, blockNum): 本核处理 GM flat 区间
//     [blockIdx*blockFormer, blockIdx*blockFormer + 本核元素数);
//   - 非 last block 元素数 = blockFormer;last block = dim0-(blockNum-1)*blockFormer;
//   - 本核数据切 ubFormer 元素段,共 loopNum 次 UB 循环: tailNum>0 时末段
//     count=tailNum;tailNum==0 时无尾段,所有 loopNum 段均为 ubFormer;
//   - 首块用 ubLoopOfFormerBlock/ubTailOfFormerBlock,
//     尾块用 ubLoopOfTailBlock/ubTailOfTailBlock;
//   - 对外 GM 偏移 flat 直算(offset = coreStart + i*ubFormer,无坐标逆映射)。
// ============================================================

// ============================================================
// VF 函数声明
// ============================================================

// S1: ori_clip_min = min(clamp_min, 0.0) [fixed_min=false]
template <typename T>
__simd_vf__ inline void MinsVF(__ubuf__ T* dstAddr, T scalar, uint32_t count, uint32_t oneRepeatSize,
                               uint16_t repeatTimes);

// S2: ori_clip_max = max(clamp_max, 255*eps)
template <typename T>
__simd_vf__ inline void MaxsVF(__ubuf__ T* dstAddr, T scalar, uint32_t count, uint32_t oneRepeatSize,
                               uint16_t repeatTimes);

// S3: scale = (ori_clip_max - ori_clip_min) * inv_step
template <typename T>
__simd_vf__ inline void ScaleVF(__ubuf__ T* dstAddr, __ubuf__ T* srcMinAddr, __ubuf__ T* srcMaxAddr, T invStep,
                                uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// S4-S6: offset/clip_min/clip_max
template <typename T>
__simd_vf__ inline void ClipBoundsVF(__ubuf__ T* clipMinAddr, __ubuf__ T* clipMaxAddr, __ubuf__ T* oriClipMinAddr,
                                     __ubuf__ T* scaleAddr, T step, uint32_t count, uint32_t oneRepeatSize,
                                     uint16_t repeatTimes);

// VF_Cc: S12b→S12c→S12d loss_m
template <typename T>
__simd_vf__ inline void LossMVF(__ubuf__ T* dstAddr, __ubuf__ T* oriClipMinAddr, __ubuf__ T* scaleAddr, T invStep,
                                uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// VF_Ca: S7a→S7b clamped_x = min(max(data, clip_min), clip_max)
template <typename T>
__simd_vf__ inline void ClampVF(__ubuf__ T* dstAddr, __ubuf__ T* dataAddr, __ubuf__ T* clipMinAddr,
                                __ubuf__ T* clipMaxAddr, uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes);

// S8: clamp_min_mask = (data >= clip_min) ? 1.0 : 0.0
template <typename T>
__simd_vf__ inline void MaskMinVF(__ubuf__ T* dstAddr, __ubuf__ T* dataAddr, __ubuf__ T* clipMinAddr, uint32_t count,
                                  uint32_t oneRepeatSize, uint16_t repeatTimes);

// S9: clamp_max_mask = (data <= clip_max) ? 1.0 : 0.0
template <typename T>
__simd_vf__ inline void MaskMaxVF(__ubuf__ T* dstAddr, __ubuf__ T* dataAddr, __ubuf__ T* clipMaxAddr, uint32_t count,
                                  uint32_t oneRepeatSize, uint16_t repeatTimes);

// VF_Cb: S10→S11→S12a quant
template <typename T>
__simd_vf__ inline void QuantVF(__ubuf__ T* roundXAddr, __ubuf__ T* clampedLossAddr, __ubuf__ T* clampedXAddr,
                                __ubuf__ T* scaleAddr, T invStep, uint32_t count, uint32_t oneRepeatSize,
                                uint16_t repeatTimes);

// VF_Cd: S13a→S13b select loss
template <typename T>
__simd_vf__ inline void SelectLossVF(__ubuf__ T* dstAddr, __ubuf__ T* clampMinMaskAddr, __ubuf__ T* clampMaxMaskAddr,
                                     __ubuf__ T* clampedLossAddr, __ubuf__ T* lossMAddr, uint32_t count,
                                     uint32_t oneRepeatSize, uint16_t repeatTimes);

// S14: output = round_x * scale
template <typename T>
__simd_vf__ inline void OutputVF(__ubuf__ T* dstAddr, __ubuf__ T* roundXAddr, __ubuf__ T* scaleAddr, uint32_t count,
                                 uint32_t oneRepeatSize, uint16_t repeatTimes);

// bool mask: fp32 1.0/0.0 → int8 1/0（经 int16/half 中转链，arch35 Reg::Cast 支持面内）
template <typename T>
__simd_vf__ inline void MaskToBoolVF(__ubuf__ int8_t* dstAddr, __ubuf__ T* srcAddr, uint32_t count,
                                     uint32_t oneRepeatSize, uint16_t repeatTimes);

// ============================================================
// Kernel 类: elewise 一维流水(标量链每核一次 + 主循环双缓冲 ping-pong)
// ============================================================

template <typename T, typename MaskT>
class ActsUlqKernel {
    static constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float);
    // DT_BOOL 在 kernel 侧映射为 1 字节 bool 类型，按位宽判别（bool/int8/uint8 同为 1 字节）
    static constexpr bool kMaskIsBool = (sizeof(MaskT) == 1);
    static constexpr float kEps = 1.192092896e-07f;
    static constexpr float kStep = 255.0f;
    static constexpr float kInvStep = 1.0f / 255.0f;

    AscendC::TPipe pipe_;
    const ActsUlqTilingData* td_ = nullptr;
    AscendC::GlobalTensor<T> gmX_, gmCMin_, gmCMax_, gmY_, gmMaskMin_, gmMaskMax_, gmLoss_;
    AscendC::GlobalTensor<int8_t> gmMaskMinBool_, gmMaskMaxBool_;
    // UB 缓冲布局（一维切分分配表）:
    // 0~3  标量链常量 sScale/sClipMin/sClipMax/sLossM(链期写一次,主循环只读,零同步负担)
    // 4    lossBuf: clamped_x → clamped_loss → x_clamped_loss(同缓冲逐段复用)
    // 5/6  maskMin/maskMax: fp32 mask 值(独立缓冲,不覆写 clip 常量)
    // 7/8  fPing/fPong: data → round_x → y(输入双缓冲 ping/pong)
    // 9/10 tMin/tMax: 标量链载体各 256B(链期;fp32 时兼作 clamp 两标量 CopyIn 落点)
    // 11   sInMin/sInMax: 各 32B,clamp 两标量 CopyIn 落点(仅 fp16 作 Cast 中转源;
    //      无偏移视图形态下拆两独立缓冲)
    // 12~  fp16 中转 hPing/hPong/hY/hLoss/hMin/hMax(2B 暂存,Cast 膨胀防覆写未读源);
    //      bool mask 落点 bMin8/bMax8(仅 kMaskIsBool)
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufScale_, bufClipMin_, bufClipMax_, bufLossM_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufLoss_, bufMaskMin_, bufMaskMax_, bufFPing_, bufFPong_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufTMin_, bufTMax_, bufSInMin_, bufSInMax_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufHPing_, bufHPong_, bufHY_, bufHLoss_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufHMin_, bufHMax_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufBMin8_, bufBMax8_;

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clampMin, GM_ADDR clampMax, GM_ADDR y, GM_ADDR clampMinMask,
                                GM_ADDR clampMaxMask, GM_ADDR xClampedLoss, const ActsUlqTilingData* td)
    {
        td_ = td;
        gmX_.SetGlobalBuffer((__gm__ T*)x);
        gmCMin_.SetGlobalBuffer((__gm__ T*)clampMin);
        gmCMax_.SetGlobalBuffer((__gm__ T*)clampMax);
        gmY_.SetGlobalBuffer((__gm__ T*)y);
        gmLoss_.SetGlobalBuffer((__gm__ T*)xClampedLoss);
        if constexpr (kMaskIsBool) {
            gmMaskMinBool_.SetGlobalBuffer((__gm__ int8_t*)clampMinMask);
            gmMaskMaxBool_.SetGlobalBuffer((__gm__ int8_t*)clampMaxMask);
        } else {
            gmMaskMin_.SetGlobalBuffer((__gm__ T*)clampMinMask);
            gmMaskMax_.SetGlobalBuffer((__gm__ T*)clampMaxMask);
        }

        const int64_t perBytes = td_->ubFormer * (int64_t)sizeof(float);
        pipe_.InitBuffer(bufScale_, perBytes);   // 0
        pipe_.InitBuffer(bufClipMin_, perBytes); // 1
        pipe_.InitBuffer(bufClipMax_, perBytes); // 2
        pipe_.InitBuffer(bufLossM_, perBytes);   // 3
        pipe_.InitBuffer(bufLoss_, perBytes);    // 4
        pipe_.InitBuffer(bufMaskMin_, perBytes); // 5
        pipe_.InitBuffer(bufMaskMax_, perBytes); // 6
        pipe_.InitBuffer(bufFPing_, perBytes);   // 7
        pipe_.InitBuffer(bufFPong_, perBytes);   // 8
        pipe_.InitBuffer(bufTMin_, 256);         // 9
        pipe_.InitBuffer(bufTMax_, 256);         // 10
        pipe_.InitBuffer(bufSInMin_, 32);        // 11a clamp_min 标量落点
        pipe_.InitBuffer(bufSInMax_, 32);        // 11b clamp_max 标量落点
        if constexpr (std::is_same_v<T, half>) {
            const int64_t halfBytes = td_->ubFormer * (int64_t)sizeof(half);
            pipe_.InitBuffer(bufHPing_, halfBytes);
            pipe_.InitBuffer(bufHPong_, halfBytes);
            pipe_.InitBuffer(bufHY_, halfBytes);
            pipe_.InitBuffer(bufHLoss_, halfBytes);
            if constexpr (!kMaskIsBool) {
                pipe_.InitBuffer(bufHMin_, halfBytes);
                pipe_.InitBuffer(bufHMax_, halfBytes);
            }
        }
        if constexpr (kMaskIsBool) {
            pipe_.InitBuffer(bufBMin8_, td_->ubFormer); // int8: 每元素 1 字节
            pipe_.InitBuffer(bufBMax8_, td_->ubFormer);
        }
    }

    __aicore__ inline void Process()
    {
        // 空/占位守卫(空切分形态): 零元素核早退,不触碰任何事件
        if (td_->dim0 == 0 || td_->blockNum <= 0 || td_->ubFormer <= 0) {
            return;
        }
        const int64_t blockIdx = (int64_t)AscendC::GetBlockIdx();
        if (blockIdx >= td_->blockNum) {
            return;
        }
        // 首/尾 block 形态: 首/尾 block 的 loopNum/tailNum 可能不同
        const bool isLastBlock = (blockIdx == td_->blockNum - 1);
        const int64_t loopNum = isLastBlock ? td_->ubLoopOfTailBlock : td_->ubLoopOfFormerBlock;
        const int64_t tailNum = isLastBlock ? td_->ubTailOfTailBlock : td_->ubTailOfFormerBlock;
        const int64_t coreStart = blockIdx * td_->blockFormer;
        if (loopNum <= 0) {
            return; // 本核无数据段
        }

        // 事件清单(同步对表): 标量链 MTE2_V/V_S + 双缓冲 MTE2_V×2 + 主循环 3 对
        int32_t evM2VScalar = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        int32_t evM2VPing = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        int32_t evM2VPong = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        const int32_t evM2V[2] = {evM2VPing, evM2VPong};
        int32_t evVtoMTE3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
        int32_t evMTE3toV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V));
        int32_t evMTE3toMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
        int32_t evVtoS = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S));

        // 每核一次: 标量链 S1~S6 预计算并广播常量
        ScalarChain(evM2VScalar, evVtoS);

        // 预装首段(MTE2 与标量链尾的 Duplicate 写不同缓冲,同 pipe/异 pipe 均无冲突)
        CopyInTile(coreStart, 0, (loopNum == 1 && tailNum != 0) ? tailNum : td_->ubFormer);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evM2V[0]);

        for (int64_t i = 0; i < loopNum; ++i) {
            const int64_t count = (i == loopNum - 1 && tailNum != 0) ? tailNum : td_->ubFormer;
            const int cur = static_cast<int>(i & 1);
            const int nxt = cur ^ 1;
            const int64_t gmOff = coreStart + i * td_->ubFormer;
            const uint32_t cnt = (uint32_t)count;
            const uint16_t rpt = (uint16_t)AscendC::CeilDivision(count, (int64_t)VL);

            // --- 预取下一段(MTE2 与本段 V 并发,ping-pong 隔离天然并发,无需事件) ---
            if (i + 1 < loopNum) {
                if (i >= 1) {
                    // WAR(in[nxt]): in[nxt] 现存段(i-1)的 y(f32 就地)/入暂存(fp16 Cast 源)
                    // 已被 MTE3(i-1) 读毕;MTE3(i-1) 完成蕴含 V(i-1) 完成(单事件双覆盖)
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
                }
                const int64_t nxtCount = (i + 1 == loopNum - 1 && tailNum != 0) ? tailNum : td_->ubFormer;
                CopyInTile(coreStart + (i + 1) * td_->ubFormer, nxt, nxtCount);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evM2V[nxt]);
            }

            // --- 本段计算(V 全链) ---
            // RAW(in[cur]): 本段 CopyIn 完成 → V 读/Cast
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evM2V[cur]);
            if (i > 0) {
                // WAR: lossBuf/maskMin/maskMax/出暂存已被 MTE3(i-1) 读毕
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);
            }

            auto fCur = (cur == 0) ? bufFPing_.Get<float>() : bufFPong_.Get<float>();
            auto sScale = bufScale_.Get<float>();
            auto sClipMin = bufClipMin_.Get<float>();
            auto sClipMax = bufClipMax_.Get<float>();
            auto sLossM = bufLossM_.Get<float>();
            auto lossBuf = bufLoss_.Get<float>();
            auto maskMin = bufMaskMin_.Get<float>();
            auto maskMax = bufMaskMax_.Get<float>();

            // fp16: half 入暂存 Cast 到 f32(2B→4B 膨胀,分离暂存防就地展开覆写未读源)
            if constexpr (std::is_same_v<T, half>) {
                auto hCur = (cur == 0) ? bufHPing_.Get<half>() : bufHPong_.Get<half>();
                AscendC::Cast<float, half>(fCur, hCur, AscendC::RoundMode::CAST_NONE, cnt);
            }

            // VF_Ca S7a→S7b: clamped_x → lossBuf
            asc_vf_call<ClampVF<float>>((__ubuf__ float*)lossBuf.GetPhyAddr(), (__ubuf__ float*)fCur.GetPhyAddr(),
                                        (__ubuf__ float*)sClipMin.GetPhyAddr(), (__ubuf__ float*)sClipMax.GetPhyAddr(),
                                        cnt, VL, rpt);
            // S8: clamp_min_mask(f32 值;独立缓冲,clip 常量不覆写)
            asc_vf_call<MaskMinVF<float>>((__ubuf__ float*)maskMin.GetPhyAddr(), (__ubuf__ float*)fCur.GetPhyAddr(),
                                          (__ubuf__ float*)sClipMin.GetPhyAddr(), cnt, VL, rpt);
            // S9: clamp_max_mask
            asc_vf_call<MaskMaxVF<float>>((__ubuf__ float*)maskMax.GetPhyAddr(), (__ubuf__ float*)fCur.GetPhyAddr(),
                                          (__ubuf__ float*)sClipMax.GetPhyAddr(), cnt, VL, rpt);
            // VF_Cb S10→S11→S12a: round_x→fCur(就地),clamped_loss→lossBuf
            asc_vf_call<QuantVF<float>>((__ubuf__ float*)fCur.GetPhyAddr(), (__ubuf__ float*)lossBuf.GetPhyAddr(),
                                        (__ubuf__ float*)lossBuf.GetPhyAddr(), (__ubuf__ float*)sScale.GetPhyAddr(),
                                        kInvStep, cnt, VL, rpt);
            // VF_Cd S13a→S13b: x_clamped_loss → lossBuf(就地)
            asc_vf_call<SelectLossVF<float>>(
                (__ubuf__ float*)lossBuf.GetPhyAddr(), (__ubuf__ float*)maskMin.GetPhyAddr(),
                (__ubuf__ float*)maskMax.GetPhyAddr(), (__ubuf__ float*)lossBuf.GetPhyAddr(),
                (__ubuf__ float*)sLossM.GetPhyAddr(), cnt, VL, rpt);
            // S14: y = round_x * scale → fCur(就地)
            asc_vf_call<OutputVF<float>>((__ubuf__ float*)fCur.GetPhyAddr(), (__ubuf__ float*)fCur.GetPhyAddr(),
                                         (__ubuf__ float*)sScale.GetPhyAddr(), cnt, VL, rpt);

            // bool mask 输出: fp32 mask → int8 0/1(三步 Cast 链 + DIST_PACK4_B32)
            if constexpr (kMaskIsBool) {
                asc_vf_call<MaskToBoolVF<float>>((__ubuf__ int8_t*)bufBMin8_.Get<int8_t>().GetPhyAddr(),
                                                 (__ubuf__ float*)maskMin.GetPhyAddr(), cnt, VL, rpt);
                asc_vf_call<MaskToBoolVF<float>>((__ubuf__ int8_t*)bufBMax8_.Get<int8_t>().GetPhyAddr(),
                                                 (__ubuf__ float*)maskMax.GetPhyAddr(), cnt, VL, rpt);
            }

            // fp16: 输出 Cast 到 half 暂存
            if constexpr (std::is_same_v<T, half>) {
                AscendC::Cast<half, float>(bufHY_.Get<half>(), fCur, AscendC::RoundMode::CAST_RINT, cnt);
                AscendC::Cast<half, float>(bufHLoss_.Get<half>(), lossBuf, AscendC::RoundMode::CAST_RINT, cnt);
                if constexpr (!kMaskIsBool) {
                    AscendC::Cast<half, float>(bufHMin_.Get<half>(), maskMin, AscendC::RoundMode::CAST_RINT, cnt);
                    AscendC::Cast<half, float>(bufHMax_.Get<half>(), maskMax, AscendC::RoundMode::CAST_RINT, cnt);
                }
            }

            // --- 搬出(MTE3 同 pipe 顺序执行;四输出同 gmOff,输出 shape ≡ x.shape 连续) ---
            // RAW: V 全链(含出 Cast)完成 → MTE3 读
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutAll(gmOff, cur, count);

            // 跨迭代反向同步(每对立即配对消费,尾迭代不悬挂 Set):
            // MTE3_V: 下段迭代(i+1)循环顶必 Wait(i+1>0 恒真),Set 门控 i+1<loopNum 恰好配对
            if (i + 1 < loopNum) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);
            }
            // MTE3_MTE2: 仅当下次迭代确会预取(i+1+1<loopNum)时 Set,与预取处 Wait 精确配对,
            // 防 loopNum==2 形态下次迭代无预取导致悬挂 Set
            if (i + 2 < loopNum) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            }
        }
    }

private:
    // 每核一次: clamp 两标量 CopyIn → S1~S6 标量链(count=1)→ lane0 读回 → 全幅广播。
    // 逐位等价: VF 逐 lane 无跨 lane 依赖,count=1 的 op 序/操作数与主循环任意 lane
    // 逐字相同(同一 VF 指令,含 Div PRECISION_0ULP/CAST_RINT),
    // GetValue/Duplicate 为比特搬运,下游全链逐位一致。
    __aicore__ inline void ScalarChain(int32_t evM2VScalar, int32_t evVtoS)
    {
        // 1) CopyIn clamp 两标量(各 sizeof(T) 字节): fp16 分落 sInMin/sInMax(32B 落点,
        //    作 Cast 中转源);fp32 直接落 tMin/tMax(256B 载体,lane0 即标量——链内 VF
        //    LoadAlign 以整 256B 物理读窗读源,32B 缓冲作 VF 源会越出缓冲读)
        AscendC::DataCopyExtParams ext;
        ext.blockCount = 1;
        ext.blockLen = sizeof(T);
        ext.srcStride = 0;
        ext.dstStride = 0;
        AscendC::DataCopyPadExtParams<T> padParams; // isPad=false 的线性搬运形态
        if constexpr (std::is_same_v<T, half>) {
            AscendC::DataCopyPad(bufSInMin_.Get<half>(), gmCMin_[0], ext, padParams);
            AscendC::DataCopyPad(bufSInMax_.Get<half>(), gmCMax_[0], ext, padParams);
        } else {
            AscendC::DataCopyPad(bufTMin_.Get<float>(), gmCMin_[0], ext, padParams);
            AscendC::DataCopyPad(bufTMax_.Get<float>(), gmCMax_[0], ext, padParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evM2VScalar);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evM2VScalar);

        // 2) 标量链载体统一为 tMin/tMax(256B): fp16 先 Cast 到 f32 载体(half→float
        //    逐位精确,CAST_NONE);fp32 已在 CopyIn 步直达载体
        AscendC::LocalTensor<float> tMin = bufTMin_.Get<float>();
        AscendC::LocalTensor<float> tMax = bufTMax_.Get<float>();
        if constexpr (std::is_same_v<T, half>) {
            AscendC::Cast<float, half>(tMin, bufSInMin_.Get<half>(), AscendC::RoundMode::CAST_NONE, 1);
            AscendC::Cast<float, half>(tMax, bufSInMax_.Get<half>(), AscendC::RoundMode::CAST_NONE, 1);
        }

        auto sScale = bufScale_.Get<float>();
        auto sClipMin = bufClipMin_.Get<float>();
        auto sClipMax = bufClipMax_.Get<float>();
        auto sLossM = bufLossM_.Get<float>();

        // S1: ori_clip_min = min(clamp_min, 0.0)
        if (td_->fixedMin != 0) {
            AscendC::Duplicate(tMin, 0.0f, 1); // ori_clip_min = 0
        } else {
            asc_vf_call<MinsVF<float>>((__ubuf__ float*)tMin.GetPhyAddr(), 0.0f, 1, VL, 1);
        }

        // S2: ori_clip_max = max(clamp_max, 255*eps)
        // Use ordinary kernel-side Duplicate + Max (vector-vector) to avoid
        // hardware vmaxs scalar encoding issues with very small values on dav_3510.
        // sLossM 链期作临时载体,LossMVF 稍后覆写。
        AscendC::Duplicate(sLossM, kStep * kEps, 1);
        AscendC::Max(tMax, tMax, sLossM, 1);

        // S3: scale = (ori_clip_max - ori_clip_min) * inv_step
        asc_vf_call<ScaleVF<float>>((__ubuf__ float*)sScale.GetPhyAddr(), (__ubuf__ float*)tMin.GetPhyAddr(),
                                    (__ubuf__ float*)tMax.GetPhyAddr(), kInvStep, 1, VL, 1);

        // S4~S6: offset/clip_min/clip_max(Div PRECISION_0ULP)
        asc_vf_call<ClipBoundsVF<float>>((__ubuf__ float*)sClipMin.GetPhyAddr(), (__ubuf__ float*)sClipMax.GetPhyAddr(),
                                         (__ubuf__ float*)tMin.GetPhyAddr(), (__ubuf__ float*)sScale.GetPhyAddr(),
                                         kStep, 1, VL, 1);

        // S12b~d: loss_m = (round(ori_clip_min/scale) - ori_clip_min/scale) / step
        asc_vf_call<LossMVF<float>>((__ubuf__ float*)sLossM.GetPhyAddr(), (__ubuf__ float*)tMin.GetPhyAddr(),
                                    (__ubuf__ float*)sScale.GetPhyAddr(), kInvStep, 1, VL, 1);

        // 4) 广播: lane0 结果读回标量,再 Duplicate 全幅
        AscendC::SetFlag<AscendC::HardEvent::V_S>(evVtoS);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVtoS);
        const float vScale = sScale.GetValue(0);
        const float vClipMin = sClipMin.GetValue(0);
        const float vClipMax = sClipMax.GetValue(0);
        const float vLossM = sLossM.GetValue(0);
        AscendC::Duplicate(sScale, vScale, td_->ubFormer);
        AscendC::Duplicate(sClipMin, vClipMin, td_->ubFormer);
        AscendC::Duplicate(sClipMax, vClipMax, td_->ubFormer);
        AscendC::Duplicate(sLossM, vLossM, td_->ubFormer);
    }

    // CopyIn x 一段(MTE2, flat 线性): fp32 直落 f 缓冲;fp16 落 half 入暂存(主循环 Cast)
    __aicore__ inline void CopyInTile(int64_t gmOff, int slot, int64_t count)
    {
        AscendC::DataCopyExtParams ext;
        ext.blockCount = 1;
        ext.blockLen = count * (int64_t)sizeof(T); // 连续等 shape,字节级 blockLen
        ext.srcStride = 0;
        ext.dstStride = 0;
        AscendC::DataCopyPadExtParams<T> padParams; // isPad=false 的线性搬运形态
        if constexpr (std::is_same_v<T, half>) {
            if (slot == 0) {
                AscendC::DataCopyPad(bufHPing_.Get<half>(), gmX_[gmOff], ext, padParams);
            } else {
                AscendC::DataCopyPad(bufHPong_.Get<half>(), gmX_[gmOff], ext, padParams);
            }
        } else {
            if (slot == 0) {
                AscendC::DataCopyPad(bufFPing_.Get<float>(), gmX_[gmOff], ext, padParams);
            } else {
                AscendC::DataCopyPad(bufFPong_.Get<float>(), gmX_[gmOff], ext, padParams);
            }
        }
    }

    // CopyOut×4(MTE3): y/m1/m2/loss 同 gmOff dense flat,按 dtype/mask 形态选源缓冲
    __aicore__ inline void CopyOutAll(int64_t gmOff, int cur, int64_t count)
    {
        AscendC::DataCopyExtParams ext;
        ext.blockCount = 1;
        ext.srcStride = 0;
        ext.dstStride = 0;

        // y
        if constexpr (std::is_same_v<T, half>) {
            ext.blockLen = count * (int64_t)sizeof(half);
            AscendC::DataCopyPad(gmY_[gmOff], bufHY_.Get<half>(), ext);
        } else {
            ext.blockLen = count * (int64_t)sizeof(float);
            AscendC::DataCopyPad(gmY_[gmOff], (cur == 0) ? bufFPing_.Get<float>() : bufFPong_.Get<float>(), ext);
        }

        // clamp_min_mask / clamp_max_mask
        if constexpr (kMaskIsBool) {
            ext.blockLen = count * (int64_t)sizeof(int8_t);
            AscendC::DataCopyPad(gmMaskMinBool_[gmOff], bufBMin8_.Get<int8_t>(), ext);
            AscendC::DataCopyPad(gmMaskMaxBool_[gmOff], bufBMax8_.Get<int8_t>(), ext);
        } else if constexpr (std::is_same_v<T, half>) {
            ext.blockLen = count * (int64_t)sizeof(half);
            AscendC::DataCopyPad(gmMaskMin_[gmOff], bufHMin_.Get<half>(), ext);
            AscendC::DataCopyPad(gmMaskMax_[gmOff], bufHMax_.Get<half>(), ext);
        } else {
            ext.blockLen = count * (int64_t)sizeof(float);
            AscendC::DataCopyPad(gmMaskMin_[gmOff], bufMaskMin_.Get<float>(), ext);
            AscendC::DataCopyPad(gmMaskMax_[gmOff], bufMaskMax_.Get<float>(), ext);
        }

        // x_clamped_loss
        if constexpr (std::is_same_v<T, half>) {
            ext.blockLen = count * (int64_t)sizeof(half);
            AscendC::DataCopyPad(gmLoss_[gmOff], bufHLoss_.Get<half>(), ext);
        } else {
            ext.blockLen = count * (int64_t)sizeof(float);
            AscendC::DataCopyPad(gmLoss_[gmOff], bufLoss_.Get<float>(), ext);
        }
    }
};

// ============================================================
// VF 函数实现(原样复用,函数体零改)
// ============================================================

// S1: ori_clip_min = min(src, 0.0) in-place
template <typename T>
__simd_vf__ inline void MinsVF(__ubuf__ T* dstAddr, T scalar, uint32_t count, uint32_t oneRepeatSize,
                               uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg, dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(srcReg, dstAddr, aReg);
        AscendC::Reg::Mins<T>(dstReg, srcReg, scalar, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// S2: ori_clip_max = max(src, scalar) in-place
// NOTE: Use Duplicate + Max (vector-vector) instead of Maxs (vector-scalar)
// to avoid hardware vmaxs scalar encoding limitations on dav_3510 that cause
// very small scalar values (e.g. step*eps ≈ 3.04e-5) to be incorrectly applied.
template <typename T>
__simd_vf__ inline void MaxsVF(__ubuf__ T* dstAddr, T scalar, uint32_t count, uint32_t oneRepeatSize,
                               uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg, dstReg, scalarReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(srcReg, dstAddr, aReg);
        AscendC::Reg::Duplicate(scalarReg, scalar, mask);
        AscendC::Reg::Max<T>(dstReg, srcReg, scalarReg, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// S3: scale = (ori_clip_max - ori_clip_min) * inv_step
template <typename T>
__simd_vf__ inline void ScaleVF(__ubuf__ T* dstAddr, __ubuf__ T* srcMinAddr, __ubuf__ T* srcMaxAddr, T invStep,
                                uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> minReg, maxReg, diffReg, dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(minReg, srcMinAddr, aReg);
        AscendC::Reg::LoadAlign(maxReg, srcMaxAddr, aReg);
        AscendC::Reg::Sub<T>(diffReg, maxReg, minReg, mask);
        AscendC::Reg::Muls<T>(dstReg, diffReg, invStep, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// S4-S6: offset = round(ori_clip_min / scale), clip_min = scale * offset, clip_max = scale * (offset + step)
template <typename T>
__simd_vf__ inline void ClipBoundsVF(__ubuf__ T* clipMinAddr, __ubuf__ T* clipMaxAddr, __ubuf__ T* oriClipMinAddr,
                                     __ubuf__ T* scaleAddr, T step, uint32_t count, uint32_t oneRepeatSize,
                                     uint16_t repeatTimes)
{
    // 除法使用 0-ULP 精度模式（误差补偿式正确舍入）：raw_m/raw_x 的半整数平局值
    // 对默认 vdiv 的 1-2ulp 误差敏感，rint 方向会被翻转
    static constexpr AscendC::Reg::DivSpecificMode kDivPreciseMode = {AscendC::Reg::MaskMergeMode::ZEROING, false,
                                                                      AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};
    AscendC::Reg::RegTensor<T> minReg, scaleReg, divReg, roundReg, cmReg, cxReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(minReg, oriClipMinAddr, aReg);
        AscendC::Reg::LoadAlign(scaleReg, scaleAddr, aReg);
        // S4: offset = round(ori_clip_min / scale)
        AscendC::Reg::Div<float, &kDivPreciseMode>(divReg, minReg, scaleReg, mask);
        AscendC::Reg::Truncate<float, AscendC::RoundMode::CAST_RINT>(roundReg, divReg, mask);
        // S5: clip_min = scale * offset
        AscendC::Reg::Mul<T>(cmReg, scaleReg, roundReg, mask);
        AscendC::Reg::StoreAlign(clipMinAddr, cmReg, aReg, mask);
        // S6: clip_max = scale * (offset + step)
        AscendC::Reg::Adds<T>(cxReg, roundReg, step, mask);
        AscendC::Reg::Mul<T>(cxReg, scaleReg, cxReg, mask);
        AscendC::Reg::StoreAlign(clipMaxAddr, cxReg, aReg, mask);
    }
}

// VF_Cc: S12b→S12c→S12d loss_m = (round(ori_clip_min/scale) - ori_clip_min/scale) / step
template <typename T>
__simd_vf__ inline void LossMVF(__ubuf__ T* dstAddr, __ubuf__ T* oriClipMinAddr, __ubuf__ T* scaleAddr, T invStep,
                                uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    static constexpr AscendC::Reg::DivSpecificMode kDivPreciseMode = {AscendC::Reg::MaskMergeMode::ZEROING, false,
                                                                      AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};
    AscendC::Reg::RegTensor<T> minReg, scaleReg, divReg, roundReg, diffReg, dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(minReg, oriClipMinAddr, aReg);
        AscendC::Reg::LoadAlign(scaleReg, scaleAddr, aReg);
        // S12b: raw_m = ori_clip_min / scale
        AscendC::Reg::Div<float, &kDivPreciseMode>(divReg, minReg, scaleReg, mask);
        // S12c: round_m = round(raw_m)
        AscendC::Reg::Truncate<float, AscendC::RoundMode::CAST_RINT>(roundReg, divReg, mask);
        // S12d: loss_m = (round_m - raw_m) / step = (round_m - raw_m) * inv_step
        AscendC::Reg::Sub<T>(diffReg, roundReg, divReg, mask);
        AscendC::Reg::Muls<T>(dstReg, diffReg, invStep, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// VF_Ca: S7a→S7b clamped_x = min(max(data, clip_min), clip_max)
template <typename T>
__simd_vf__ inline void ClampVF(__ubuf__ T* dstAddr, __ubuf__ T* dataAddr, __ubuf__ T* clipMinAddr,
                                __ubuf__ T* clipMaxAddr, uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> dataReg, cmReg, cxReg, tmpReg, dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(dataReg, dataAddr, aReg);
        AscendC::Reg::LoadAlign(cmReg, clipMinAddr, aReg);
        AscendC::Reg::LoadAlign(cxReg, clipMaxAddr, aReg);
        AscendC::Reg::Max<T>(tmpReg, dataReg, cmReg, mask);
        AscendC::Reg::Min<T>(dstReg, tmpReg, cxReg, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// S8: clamp_min_mask = (data >= clip_min) ? 1.0 : 0.0
template <typename T>
__simd_vf__ inline void MaskMinVF(__ubuf__ T* dstAddr, __ubuf__ T* dataAddr, __ubuf__ T* clipMinAddr, uint32_t count,
                                  uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> dataReg, cmReg, dstReg;
    AscendC::Reg::RegTensor<T> oneReg, zeroReg;
    AscendC::Reg::MaskReg mask, cmpMask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(dataReg, dataAddr, aReg);
        AscendC::Reg::LoadAlign(cmReg, clipMinAddr, aReg);
        AscendC::Reg::Compare<T, AscendC::CMPMODE::GE>(cmpMask, dataReg, cmReg, mask);
        AscendC::Reg::Duplicate(oneReg, T(1.0));
        AscendC::Reg::Duplicate(zeroReg, T(0.0));
        AscendC::Reg::Select<T>(dstReg, oneReg, zeroReg, cmpMask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// S9: clamp_max_mask = (data <= clip_max) ? 1.0 : 0.0
template <typename T>
__simd_vf__ inline void MaskMaxVF(__ubuf__ T* dstAddr, __ubuf__ T* dataAddr, __ubuf__ T* clipMaxAddr, uint32_t count,
                                  uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> dataReg, cxReg, dstReg;
    AscendC::Reg::RegTensor<T> oneReg, zeroReg;
    AscendC::Reg::MaskReg mask, cmpMask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(dataReg, dataAddr, aReg);
        AscendC::Reg::LoadAlign(cxReg, clipMaxAddr, aReg);
        AscendC::Reg::Compare<T, AscendC::CMPMODE::LE>(cmpMask, dataReg, cxReg, mask);
        AscendC::Reg::Duplicate(oneReg, T(1.0));
        AscendC::Reg::Duplicate(zeroReg, T(0.0));
        AscendC::Reg::Select<T>(dstReg, oneReg, zeroReg, cmpMask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// VF_Cb: S10→S11→S12a
// raw_x = clamped_x / scale, round_x = round(raw_x), clamped_loss = (round_x - raw_x) * inv_step
template <typename T>
__simd_vf__ inline void QuantVF(__ubuf__ T* roundXAddr, __ubuf__ T* clampedLossAddr, __ubuf__ T* clampedXAddr,
                                __ubuf__ T* scaleAddr, T invStep, uint32_t count, uint32_t oneRepeatSize,
                                uint16_t repeatTimes)
{
    static constexpr AscendC::Reg::DivSpecificMode kDivPreciseMode = {AscendC::Reg::MaskMergeMode::ZEROING, false,
                                                                      AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};
    AscendC::Reg::RegTensor<T> cxReg, scaleReg, rawReg, roundReg, diffReg, lossReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(cxReg, clampedXAddr, aReg);
        AscendC::Reg::LoadAlign(scaleReg, scaleAddr, aReg);
        // S10: raw_x = clamped_x / scale
        AscendC::Reg::Div<float, &kDivPreciseMode>(rawReg, cxReg, scaleReg, mask);
        // S11: round_x = round(raw_x)
        AscendC::Reg::Truncate<float, AscendC::RoundMode::CAST_RINT>(roundReg, rawReg, mask);
        // Store round_x
        AscendC::Reg::StoreAlign(roundXAddr, roundReg, aReg, mask);
        // S12a: clamped_loss = (round_x - raw_x) * inv_step
        AscendC::Reg::Sub<T>(diffReg, roundReg, rawReg, mask);
        AscendC::Reg::Muls<T>(lossReg, diffReg, invStep, mask);
        AscendC::Reg::StoreAlign(clampedLossAddr, lossReg, aReg, mask);
    }
}

// VF_Cd: S13a→S13b
// x_clamped_loss = (clamp_min_mask > 0.5) ? clamped_loss : loss_m
// x_clamped_loss = (clamp_max_mask > 0.5) ? x_clamped_loss : loss_m
template <typename T>
__simd_vf__ inline void SelectLossVF(__ubuf__ T* dstAddr, __ubuf__ T* clampMinMaskAddr, __ubuf__ T* clampMaxMaskAddr,
                                     __ubuf__ T* clampedLossAddr, __ubuf__ T* lossMAddr, uint32_t count,
                                     uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> minMaskReg, maxMaskReg, clReg, lmReg, dstReg;
    AscendC::Reg::RegTensor<T> halfReg;
    AscendC::Reg::MaskReg mask, cmpMask1, cmpMask2;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(minMaskReg, clampMinMaskAddr, aReg);
        AscendC::Reg::LoadAlign(maxMaskReg, clampMaxMaskAddr, aReg);
        AscendC::Reg::LoadAlign(clReg, clampedLossAddr, aReg);
        AscendC::Reg::LoadAlign(lmReg, lossMAddr, aReg);
        // S13a: (clamp_min_mask > 0.5) ? clamped_loss : loss_m
        AscendC::Reg::Duplicate(halfReg, T(0.5));
        AscendC::Reg::Compare<T, AscendC::CMPMODE::GT>(cmpMask1, minMaskReg, halfReg, mask);
        AscendC::Reg::Select<T>(dstReg, clReg, lmReg, cmpMask1);
        // S13b: (clamp_max_mask > 0.5) ? x_clamped_loss : loss_m
        AscendC::Reg::Compare<T, AscendC::CMPMODE::GT>(cmpMask2, maxMaskReg, halfReg, mask);
        AscendC::Reg::Select<T>(dstReg, dstReg, lmReg, cmpMask2);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// S14: output = round_x * scale
template <typename T>
__simd_vf__ inline void OutputVF(__ubuf__ T* dstAddr, __ubuf__ T* roundXAddr, __ubuf__ T* scaleAddr, uint32_t count,
                                 uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> rxReg, scaleReg, dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(rxReg, roundXAddr, aReg);
        AscendC::Reg::LoadAlign(scaleReg, scaleAddr, aReg);
        AscendC::Reg::Mul<T>(dstReg, rxReg, scaleReg, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// bool mask: fp32 1.0/0.0 → int8 1/0，经 int16/half 中转三步链（arch35 vconv 支持面），
// StoreAlign PACK4_B32 将 32bit lane 中的 4 个 int8 压缩为连续字节
template <typename T>
__simd_vf__ inline void MaskToBoolVF(__ubuf__ int8_t* dstAddr, __ubuf__ T* srcAddr, uint32_t count,
                                     uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    static constexpr AscendC::Reg::CastTrait kFp32ToInt16 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};
    static constexpr AscendC::Reg::CastTrait kInt16ToHalf = {
        AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};
    static constexpr AscendC::Reg::CastTrait kHalfToInt8 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};
    AscendC::Reg::RegTensor<T> srcReg;
    AscendC::Reg::RegTensor<int16_t> int16Reg;
    AscendC::Reg::RegTensor<half> halfReg;
    AscendC::Reg::RegTensor<int8_t> dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(srcReg, srcAddr, aReg);
        AscendC::Reg::Cast<int16_t, T, kFp32ToInt16>(int16Reg, srcReg, mask);
        AscendC::Reg::Cast<half, int16_t, kInt16ToHalf>(halfReg, int16Reg, mask);
        AscendC::Reg::Cast<int8_t, half, kHalfToInt8>(dstReg, halfReg, mask);
        AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(dstAddr + i * oneRepeatSize, dstReg,
                                                                                  mask);
    }
}

#endif
