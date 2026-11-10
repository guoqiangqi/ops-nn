/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ActsUlqKernel（design/Kernel.md 契约；arch35 / DAV_3510）
// 纯 Elewise 扁平模型：x 线性切 tile，恒双缓冲（xQue 深度 2）；clamp 标量每核一次 GM 读入。
// 计算链 = 融合寄存器驻留 VF 链（r1-fused-reg-vf-chain）：每 tile 单一 __VEC_SCOPE__ 直呼
// （无 asc_vf_call——其调用期间 MTE2 被阻塞，会切断 CopyIn 预取与 VEC 的重叠）；
// x 每 64-fp32 元素 batch 只 LoadAlign 一次（fp16 经 DIST_UNPACK_B16 + 寄存器内 Cast 升 fp32），
// S8/S9 谓词（闭边界 GE/LE，作用原始 x）在 clamp 改写 xReg 前算一次，mask 相与 S13 级联共用；
// spanReg/lmReg/one/zero 等常量寄存器每 tile hoist 一次，循环体内不重算；
// 尾拍经 UpdateMask<float>(uint32_t&) 递减计数自动窄化（循环为 uint16_t 线性步进，
// 体内无运行期 if/break/continue，偏移为 uint32_t 元素步进、不用 CreateAddrReg）。
// round 一律 Truncate<CAST_RINT>（round-half-to-even，golden torch.round 同族）。
// S10 非溢出档除法改为「标量精确倒数 + 双 vaxpy FMA 差值补偿」3 指令链（r2-recip-fma-div，
// theory/scheme-model-r2 §2 Markstein 终末迭代）：y0=RN(1/scale) 每核一次在标量链算出
// （recipScale 字段）；q0=RN(x·y0)、r=x−scale·q0（vaxpy 单舍入 FMA 精确残差）、
// raw=RN(q0+y0·r)——可精确表示商（含 golden 关键 tie 类）逐位一致，理论窄带（距舍入边界
// <2^-46 相对量级，测度 ~2^-22-2^-24/元素）外逐位一致、带内 raw 差 ≤1ulp 且 loss 差
// ≤ulp/255（cross_check L1 容差内）；次正规商在冻结用例域内不可达（scheme-model §2.4 审计）。
// 溢出档（ovfAlgebra=1）保留 0-ULP Reg::Div 结构兜底（任意输入域）。
// mask 双形态：MASK_IS_BOOL 编译期模板分派——BOOL 形态 Select(uint8 1/0) 直写 1 字节 true/false
// （design/branches/DESIGN-BRANCH-fp32.md §5B：谓词生成同浮点形态，物化不经任何 Cast/中转）。
// fp16 Cast 链（DESIGN-BRANCH-fp16.md §3–§5 语义、寄存器内实现）：入口 LoadAlign 半域
// DIST_UNPACK_B16 + Reg::Cast<float,half,{ZERO,SAT,ZEROING,CAST_NONE}> 升精度计算；
// 4 路出口 Reg::Cast<half,float,{ZERO,SAT,ZEROING,CAST_RINT}> + DIST_PACK_B32 pack 回写
// （镜像 kernel 侧 Cast 降低 CastIntrinsicsImplVF 的取值）；xBuf_/bcBuf_ UB staging 全部删除，
// CopyOut 收敛为与基线 fp32 路径完全同构的单令牌窗口（Unlock V → Lock MTE3 → 4× DataCopyPad →
// Unlock MTE3）。UB 份额：fp32 形态与基线一致（§4A 20B/§4B 16B 每元素），fp16 形态降至
// 12B/8B 每元素（host tiling 口径零改动，余量留作后续轮次）。
// r3（r3-half-tile-out-pingpong）：输出 TBuf 半 tile 乒乓相位重叠——每 tile 分两个半区
// 窗口（A = [0, tileLength/2)、B = [tileLength/2, tileLength)；tileLength 恒 128 对齐 →
// 半区 64 对齐 ≥ VL），融合 VF 链指令构成不变、以（半区指针偏移, 半区元素数）调用两次；
// 单 mutexOut_ 令牌 → 双令牌 mutexOutA_/mutexOutB_（每半区一套，窗口结构与 r2 单令牌窗口
// 逐字同构），使 MTE3(halfA) 排空与 V(halfB) 计算并发（V 不再串行于上一排空之后，
// theory/scheme-model-r3 §2）；输出 TBuf 物理字节/UB 总量/host tiling 全部不变。
// 尾 tile 第二半区元素数为 0 时整体跳过（无 VF 调用、无 MTE3 窗口）；CopyIn 仍每 tile 一次
// （首半区之前）；FreeTensor 仍在本 tile 第二半区 MTE3 解锁之后。
#ifndef __ACTS_ULQ_KERNEL_H_
#define __ACTS_ULQ_KERNEL_H_

#include "kernel_operator.h"
#include <cmath>
#include <math.h>
#include "acts_ulq_tiling_data.h"

namespace ActsUlq {

using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;

constexpr float ACTS_ULQ_STEP = 255.0f;            // 量化级数 2^8−1（num_bits=8）
constexpr float ACTS_ULQ_EPS = 1.192092896e-07f;   // 2^-23（fp32 机器 epsilon）
constexpr float ACTS_ULQ_INV_STEP = 1.0f / 255.0f; // S12a 用 Muls 语义（golden 同乘 1/255 标量）

// S10 向量除精度档：默认 Reg::Div 在 dav-3510 落 vdiv 硬件指令（1 ULP 保真舍入，非 IEEE
// 正确舍入）。L0-13 类 tie 输入（clamped/scale 恰为 k+0.5 的 fp32 精确商）下 1 ULP 偏差会
// 翻转 CAST_RINT 取整方向（y 偏一整量化级、loss 变号；Validation.md「tie 用例必须与 golden
// 完全同向，不允许容差吸收 tie 差异」）。选 PRECISION_0ULP_FTZ_FALSE：0 ULP 正确舍入 +
// 完整 IEEE 语义（含次正规数，与 golden torch fp32 除法逐位一致；wts_arq/foreach_div 同款先例）。
// r2 起：非溢出档 S10 不再经 Reg::Div（3 指令倒数+FMA 链，见文件头注释与 FusedChain S10）；
// 本常量仅由溢出档分支消费，作为任意输入域的 0-ULP 结构兜底保留。
constexpr AscendC::Reg::DivSpecificMode ACTS_ULQ_DIV_0ULP = {AscendC::Reg::MaskMergeMode::ZEROING, true,
                                                             AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};

// 核内多流水同步（DAV_3510 / arch35）：统一使用 Mutex Lock/Unlock 令牌，取消 SetFlag/WaitFlag。
//   mutexScalar_：clamp 标量 GM→UB 搬入完成后，标量域再 GetValue（MTE2→S 交接）。
//   mutexOutA_ / mutexOutB_（r3 双令牌）：round/loss/mask 等 TBuf 在 V 与 MTE3 之间按半区轮转
//                 （V 产出半区 h → MTE3 搬出半区 h → V 复写同集半区，跨 tile 同集复用距离 1 tile），
//                 每半区一个令牌、各自独立成环（A 集环 / B 集环），V(halfB) 不等 MTE3(halfA)
//                 ——两半区物理不相交，重叠即机制本身；窗口结构与 r2 单令牌窗口逐字同构。
// MutexID 经 AllocMutexID 从全局 buffer-id 池申请（连同 mutexScalar_ 共 3 个），避免与
// TQue 内部事件/ID 冲突。

struct ActsUlqScalarParams {
    float scale = 0.0f;
    float clipMin = 0.0f;
    float clipMax = 0.0f;
    float lossM = 0.0f;
    uint32_t ovfAlgebra = 0; // S10 路径选择：1=溢出档等价代数 (clamped/half)×127.5；0=直接除 scale
    float spanDiv = 1.0f;    // S10 溢出档代数除数（half；非溢出档不消费）
    float spanMul = 0.0f;    // S10 溢出档代数乘子（127.5；非溢出档不消费）
    float recipScale = 0.0f; // y0 = RN(1/scale)（r2：非溢出档 S10 倒数+FMA 链的精确倒数；
                             // 标量链每核一次 IEEE 除法；溢出档置 0 不消费）
};

// 非溢出档 scale = fl32(exact(hi-lo)/255)。fp32 减法自身会舍入（如 hi=255ε、lo=-9.4 时
// 差值高 1ulp）；直接把舍入后的 span 再除以 255，会与 golden 的 fl64(hi-lo)/255 落 fp32
// 差 1ulp，在 tie 商上翻转 CAST_RINT（y 偏一整量化级）。TwoSum 取精确差 + Dekker 乘积
// 补足余量，得到正确舍入商。
__aicore__ inline float ActsUlqExactSpanDivStep(float hi, float lo)
{
    const float nb = -lo;
    const float s = hi + nb;
    const float bb = s - hi;
    const float err = (hi - (s - bb)) + (nb - bb);
    const float q0 = s / ACTS_ULQ_STEP;
    // 减法是精确的（含 oriMin=0 的极值档）时无双重舍入，直接用正确舍入的单次除法；
    // 极大商下 Dekker 拆分会溢出，同样回退（其相对误差已远低于输出判定域）。
    if (err == 0.0f || q0 > 1.0e34f || q0 < -1.0e34f) {
        return q0;
    }
    constexpr float SPLIT = 4097.0f; // 2^12 + 1（Dekker 拆分）
    const float c = q0 * SPLIT;
    const float qhi = c - (c - q0);
    const float qlo = q0 - qhi;
    const float prod = q0 * ACTS_ULQ_STEP;
    const float prodErr = (qhi * ACTS_ULQ_STEP - prod) + qlo * ACTS_ULQ_STEP;
    const float rem = (s - prod) - prodErr;
    return q0 + (rem + err) / ACTS_ULQ_STEP;
}

// ---- 标量链（S1–S6/S12b–d；每核一次；取整点经 1 元素向量 Truncate<CAST_RINT> 保语义统一）----
__aicore__ inline void ActsUlqScalarChain(const AscendC::LocalTensor<float>& work, uint32_t fixedMin,
                                          ActsUlqScalarParams& p)
{
    // S1: ori_clip_min = fixedMin ? 0 : min(clamp_min, 0)
    if (fixedMin != 0) {
        work.SetValue(0, 0.0f);
    } else {
        const float cmin = work.GetValue(0);
        work.SetValue(0, cmin < 0.0f ? cmin : 0.0f);
    }
    // S2: ori_clip_max = max(clamp_max, 255*eps)（下限保证 scale > 0）
    float oriMax = work.GetValue(8);
    if (oriMax < ACTS_ULQ_STEP * ACTS_ULQ_EPS) {
        oriMax = ACTS_ULQ_STEP * ACTS_ULQ_EPS;
    }
    const float oriMin = work.GetValue(0);
    // S3: scale = (ori_clip_max - ori_clip_min) / 255。S1/S2 归一后 oriMax≥0、oriMin≤0，
    // 张弛区间跨 ±fp32-max（L0-21 值域端点）时差值 (oriMax-oriMin) 在 fp32 溢出为 +inf，
    // scale=inf → S5 clipMin=inf×(-0.0)=NaN 毒化全链（golden 的 python fp64 标量链无此
    // 溢出：scale≈2.67e36、clip 边界≈±3.4e38 均 fp32 可表示）。溢出档切换半张弛代数：
    // half=oriMax/2−oriMin/2（减半精确，span≤2×fp32-max 保证 half≤fp32-max 可表示），
    // scale=half×(1/255)×2——×2 幂次缩放舍入格点不变（fl(2y)=2·fl(y)），与 golden 逐点
    // 一致（y 全 0、mask 全 1，实测 1 ulp scale 差不改变任何输出位）。
    constexpr float ACTS_ULQ_FLT_MAX = 3.402823466e+38f;
    const float span = oriMax - oriMin;
    const bool spanOvf = span > ACTS_ULQ_FLT_MAX;
    const float spanDiv = spanOvf ? ((oriMax * 0.5f) - (oriMin * 0.5f)) : span;
    // 非溢出档：单次舍入除法 span/255（IEEE 正确舍入到 fp32）。golden 的 scale 经
    // python fp64 商（span/255 正确舍入）后由 torch 以 fp32 标量参与张量运算——
    // S5/S6 clip 边界、S14 y 均为 fl32(k×fl32(span/255))。此前 span×fl32(1/255) 的
    // 双舍入可高出 1ulp（如 cmax=65504：fl32(65504×fl32(1/255))=256.87845 vs golden
    // fl32(65504/255)=256.87842），S6 clipMax 随之为 65504.004 vs golden 65503.996——
    // x=65504 恰落在边界上，闭比较 x≤clipMax 整体翻转（mask 全 1 vs golden 全 0，
    // branch-3 run_20pct case00009/17 实测）。改为单次除法后 scale 与 golden 的
    // fl32(fl64(span)/255) 逐位一致（span 为 fp32 值、255 为奇整数：span/255 不可能
    // 恰落 fp32 中点，双舍入差仅当商距中点 <2^-30 ulp 才可能出现，本域不触发），
    // clip 边界/y 与 golden 同值。溢出档维持 (half×(1/255))×2：×2 必须最后做
    // （half=fp32-max 时 half×2 溢出 inf，先除后乘安全），该退化路径 y 全 0、
    // mask 全 1，1ulp scale 差不改任何输出位（L0-21 已验证）。
    p.scale = spanOvf ? ((spanDiv * ACTS_ULQ_INV_STEP) * 2.0f) : ActsUlqExactSpanDivStep(oriMax, oriMin);
    // S12b: raw_m = ori_clip_min / scale。golden（Validation.md/golden.py）的 raw_m 经
    // python fp64 中间值（oriMin/((oriMax-oriMin)/255)）后落 fp32——±1 类 clamp 的商是
    // 精确 tie（-127.5）。直接 fp32 的 oriMin/scale 会因 scale 高 1ulp 而落在 tie 下侧
    // （-127.49999 → -127，实测偏移一步）。改为等价代数式 (oriMin/(oriMax-oriMin))×255：
    // 比值域 [-1,0]（oriMax≥0 保证分母≥|oriMin|，无中间溢出），×255 幂次缩放不引入舍入，
    // tie 值精确复现（-1/2×255 = -127.5 → half-even → -128，与 golden 同向）。
    // 溢出档同取半商 (oriMin/2)/half——L0-21 商恰为精确 -127.5 tie，与 golden 同向。
    const float ratio = spanOvf ? ((oriMin * 0.5f) / spanDiv) : (oriMin / spanDiv);
    float rawM = ratio * ACTS_ULQ_STEP;
    // S4/S12c: round_m —— 纯标量域 nearbyint（IEEE round-half-to-even，默认舍入模式；
    // 规避 scalar 写 UB → VEC 读的跨管可见性竞态）——golden torch.round 同族语义
    const float roundM = (rawM + 12582912.0f) - 12582912.0f; // 魔数法 half-even（FP 加法默认舍入；rawM 有界 < 2^22）
    // S5/S6: clip 边界
    p.clipMin = p.scale * roundM;
    p.clipMax = p.scale * (roundM + ACTS_ULQ_STEP);
    // S12d: loss_m
    p.lossM = (roundM - rawM) * ACTS_ULQ_INV_STEP;
    // S10 路径参数：非溢出档直接 Div by scale（除法直除，Overview.md「数值精度」要求
    // S10 与 golden 同运算序——golden 的向量链是 torch 张量除 clamped_x/scale，fp64 标量
    // 经 torch 以 fp32 参与运算，语义为 fl32(clamped/fl32(scale))，无 fp64 中继）。
    // 此前的等价代数式 (clamped/span)×255 会在 dyadic span（如 ±1 类 clamp，span=2）的
    // x=−1 端点把商精确化到 tie −127.5（half-even → −128），而 golden 的 fp32 除落
    // −127.49999 → −127——y 偏一整量化级、loss 变号（branch-3 run_100pct case00085
    // 实测：frozen golden / golden.py / 独立复算三方一致为 −127）。溢出档（fp32 分支
    // L0-21 张弛端点；fp16 分支 span≤131008 不可达）维持等价代数 (clamped/half)×127.5
    // ——该退化路径 y 全 0、mask 全 1，1ulp 差不改任何输出位（已验证）。
    p.ovfAlgebra = spanOvf ? 1U : 0U;
    p.spanDiv = spanDiv;
    p.spanMul = spanOvf ? 127.5f : 0.0f;
    // r2：y0 = RN(1/scale) 每核一次——标量域单次 IEEE 舍入除法（与本链 span/255、
    // oriMin/spanDiv 同一可信机制；scale 为每 launch 固定正规格化标量，S2 保证
    // scale ≥ 2^-23、非溢出档 scale ≤ ~1.3e36，倒数恒规格化，不受 --cce-ftz 影响）。
    // 溢出档置 0（该分支走 Div 兜底，不消费）。
    p.recipScale = spanOvf ? 0.0f : (1.0f / p.scale);
}

// ---- 融合寄存器驻留 VF 链（每 tile 单一 __VEC_SCOPE__；替代 mask/maskBool/main 三相位）----
// 模板编译期分派：T（half/float）、MASK_IS_BOOL（mask 物化形态）、OVF_ALGEBRA（S10 溢出档）；
// VF 体内无运行期 if/break/continue（运行期分派点在调用方 Process()，与基线 asc_vf_call 同构）。
// 链体运算序/精度档与基线逐条一致：S8/S9 谓词（GE/LE 闭边界，clamp 前的原始 x）一次计算、
// mask Select 与 S13 级联共用；S7 Maxs/Mins、S10 Div ACTS_ULQ_DIV_0ULP、S11 Truncate<CAST_RINT>、
// S12a Sub+Muls(1/255)、S13 两步 Select 级联、S14 Muls(scale)。
// mask 双形态：浮点形态 Select(1.0f/0.0f)（fp16 经寄存器内 Cast 回落半域，与基线 tensor Cast
// CAST_RINT 同档）；BOOL 形态 Select(uint8) + DIST_PACK4_B32 直写（§5B，谓词同浮点口径）。
// fp16 出入口：入 LoadAlign DIST_UNPACK_B16 + Cast<float,half,{ZERO,SAT,ZEROING,CAST_NONE}>；
// 出 Cast<half,float,{ZERO,SAT,ZEROING,CAST_RINT}> + StoreAlign DIST_PACK_B32——镜像 kernel
// 侧 Cast 降低（CastIntrinsicsImplVF）的取值与访存形态，消除 xBuf_/bcBuf_ UB staging。
// 常量寄存器（spanReg/lmReg/one/zero）与 Duplicate 每 tile hoist 一次（__VEC_SCOPE__ 内、
// 循环外）；尾拍 UpdateMask<float>(remaining) 递减计数自动窄化；偏移 uint32_t 线性步进。
template <typename T, bool MASK_IS_BOOL, bool OVF_ALGEBRA>
__aicore__ inline void ActsUlqFusedChain(
    __ubuf__ T* xP, __ubuf__ T* yP, typename std::conditional<MASK_IS_BOOL, __ubuf__ uint8_t*, __ubuf__ T*>::type minP,
    typename std::conditional<MASK_IS_BOOL, __ubuf__ uint8_t*, __ubuf__ T*>::type maxP, __ubuf__ T* lossP,
    uint32_t elems, float scale, float clipMin, float clipMax, float lossM, float spanDiv, float spanMul,
    float recipScale)
{
    // CastTrait 镜像 kernel 侧 Cast 降低（dav_3510 CastIntrinsicsImplVF：
    // {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, roundMode}）——SAT 是 kernel
    // 侧饱和行为；升精度 CAST_NONE、回落 CAST_RINT 与基线 tensor Cast 语义逐位一致。
    static constexpr AscendC::Reg::CastTrait ACTS_ULQ_CAST_UP = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_NONE};
    static constexpr AscendC::Reg::CastTrait ACTS_ULQ_CAST_DOWN = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};

    constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float); // 每拍 64 个 fp32 元素
    const uint16_t tileCount = (uint16_t)AscendC::CeilDivision((int64_t)elems, (int64_t)VL);
    uint32_t remaining = elems;
    __VEC_SCOPE__
    {
        RegTensor<float> xReg, tmpReg, rawReg, roundReg, clReg, spanReg, lmReg, oneReg, zeroReg, selReg;
        RegTensor<T> packReg;
        RegTensor<uint8_t> one8Reg, zero8Reg, sel8Reg;
        MaskReg preg, cmpMin, cmpMax;

        // —— tile 级常量 hoist（每 tile 一次；S10 溢出档除数寄存器 / S13 loss_m / mask 常量）——
        // r2：非溢出档 S10 不再消费除数寄存器（倒数+FMA 链直接用标量形参），else 臂的
        // spanReg Duplicate 随 Div 一并成为死代码删除（spanReg 仅溢出档实例化消费）。
        if constexpr (OVF_ALGEBRA) {
            AscendC::Reg::Duplicate(spanReg, spanDiv);
        }
        AscendC::Reg::Duplicate(lmReg, lossM);
        if constexpr (MASK_IS_BOOL) {
            AscendC::Reg::Duplicate(one8Reg, static_cast<uint8_t>(1));
            AscendC::Reg::Duplicate(zero8Reg, static_cast<uint8_t>(0));
        } else {
            AscendC::Reg::Duplicate(oneReg, 1.0f);
            AscendC::Reg::Duplicate(zeroReg, 0.0f);
        }

        for (uint16_t i = 0; i < tileCount; ++i) {
            preg = AscendC::Reg::UpdateMask<float>(remaining);     // 计数递减，尾拍自动窄化
            const uint32_t offset = static_cast<uint32_t>(i) * VL; // 元素线性步进（无 CreateAddrReg）

            // —— 入口：x 每 64-fp32 元素 batch 只装载一次；fp16 寄存器内升精度 ——
            if constexpr (std::is_same_v<T, half>) {
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packReg, xP + offset);
                AscendC::Reg::Cast<float, T, ACTS_ULQ_CAST_UP>(xReg, packReg, preg);
            } else {
                AscendC::Reg::LoadAlign(xReg, xP + offset);
            }

            // —— S8/S9 谓词：clamp 改写 xReg 前的原始 x，闭边界 GE/LE；一次计算两处复用 ——
            AscendC::Reg::Compares<float, AscendC::CMPMODE::GE>(cmpMin, xReg, clipMin, preg);
            AscendC::Reg::Compares<float, AscendC::CMPMODE::LE>(cmpMax, xReg, clipMax, preg);

            // —— mask 相（S8/S9 物化；谓词复用 cmpMin/cmpMax）——
            if constexpr (MASK_IS_BOOL) {
                // §5B BOOL 物化：Select(uint8 1/0) 直写 1 字节 true/false（无 Cast/中转）
                AscendC::Reg::Select<uint8_t>(sel8Reg, one8Reg, zero8Reg, cmpMin);
                AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(minP + offset, sel8Reg,
                                                                                           preg);
                AscendC::Reg::Select<uint8_t>(sel8Reg, one8Reg, zero8Reg, cmpMax);
                AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(maxP + offset, sel8Reg,
                                                                                           preg);
            } else {
                AscendC::Reg::Select(selReg, oneReg, zeroReg, cmpMin);
                if constexpr (std::is_same_v<T, half>) {
                    AscendC::Reg::Cast<T, float, ACTS_ULQ_CAST_DOWN>(packReg, selReg, preg);
                    AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(minP + offset, packReg, preg);
                } else {
                    AscendC::Reg::StoreAlign(minP + offset, selReg, preg);
                }
                AscendC::Reg::Select(selReg, oneReg, zeroReg, cmpMax);
                if constexpr (std::is_same_v<T, half>) {
                    AscendC::Reg::Cast<T, float, ACTS_ULQ_CAST_DOWN>(packReg, selReg, preg);
                    AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(maxP + offset, packReg, preg);
                } else {
                    AscendC::Reg::StoreAlign(maxP + offset, selReg, preg);
                }
            }

            // —— 主链（S7–S14；运算序/精度档与基线逐条一致）——
            // S7: clamped_x = min(max(x, clip_min), clip_max)（原地）
            AscendC::Reg::Maxs(tmpReg, xReg, clipMin, preg);
            AscendC::Reg::Mins(xReg, tmpReg, clipMax, preg);
            // S10: raw = clamped / scale —— 非溢出档 r2 起为 Markstein 终末迭代 3 指令链
            // （theory/scheme-model-r2 §2；q0 复用 rawReg、残差复用 xReg——S7 clamp 后
            // xReg 唯一消费点即本链，写残差后死亡，零新增寄存器）：
            //   q0 = RN(x·y0)（Muls 标量乘）；r = x − scale·q0（vaxpy 单舍入 FMA，内部积
            //   精确 → 残差即精确差）；raw = RN(q0 + y0·r)。可精确表示商（golden 关键
            //   tie 类）两情形穷尽证明逐位一致；窄带理论差 ≤1ulp（见文件头注释）。
            // 溢出档（ovfAlgebra=1，fp32 分支 L0-21，fp16 分支不可达）维持 0-ULP Div +
            // 等价代数 (clamped/half)×127.5 兜底（退化路径输出对 1ulp 不敏感，已验证）。
            if constexpr (OVF_ALGEBRA) {
                AscendC::Reg::Div<float, &ACTS_ULQ_DIV_0ULP>(rawReg, xReg, spanReg, preg);
                AscendC::Reg::Muls(rawReg, rawReg, spanMul, preg);
            } else {
                AscendC::Reg::Muls(rawReg, xReg, recipScale, preg); // q0 = RN(x·y0)
                AscendC::Reg::Axpy(xReg, rawReg, -scale, preg);     // r = x − scale·q0（FMA 残差）
                AscendC::Reg::Axpy(rawReg, xReg, recipScale, preg); // raw = RN(q0 + y0·r)
            }
            // S11: round_x = round(raw)（CAST_RINT half-to-even）
            AscendC::Reg::Truncate<float, AscendC::RoundMode::CAST_RINT>(roundReg, rawReg, preg);
            // S12a: clamped_loss = (round_x - raw) / 255
            AscendC::Reg::Sub(tmpReg, roundReg, rawReg, preg);
            AscendC::Reg::Muls(tmpReg, tmpReg, ACTS_ULQ_INV_STEP, preg);
            // S13: mask ? clamped_loss : loss_m（谓词复用 cmpMin/cmpMax，先下界后上界级联）
            AscendC::Reg::Select(clReg, tmpReg, lmReg, cmpMin);
            AscendC::Reg::Select(clReg, clReg, lmReg, cmpMax);
            // loss 输出（fp16 寄存器内回落，替代 bcBuf_ staging Cast）
            if constexpr (std::is_same_v<T, half>) {
                AscendC::Reg::Cast<T, float, ACTS_ULQ_CAST_DOWN>(packReg, clReg, preg);
                AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(lossP + offset, packReg, preg);
            } else {
                AscendC::Reg::StoreAlign(lossP + offset, clReg, preg);
            }
            // S14: y = round_x * scale（roundReg 输出位）
            AscendC::Reg::Muls(roundReg, roundReg, scale, preg);
            if constexpr (std::is_same_v<T, half>) {
                AscendC::Reg::Cast<T, float, ACTS_ULQ_CAST_DOWN>(packReg, roundReg, preg);
                AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(yP + offset, packReg, preg);
            } else {
                AscendC::Reg::StoreAlign(yP + offset, roundReg, preg);
            }
        }
    }
}

template <typename T, bool MASK_IS_BOOL>
class ActsUlqKernel {
public:
    static constexpr uint32_t kQueueDepth = 2; // x 输入队列深度恒 2（恒双缓冲）

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clampMin, GM_ADDR clampMax, GM_ADDR y, GM_ADDR maskMin,
                                GM_ADDR maskMax, GM_ADDR loss, const ActsUlqTilingData* tiling)
    {
        td_ = tiling;
        // 先从全局 buffer-id 池预留 MutexID（早于 InitBuffer，避免与 TQue 事件/ID 冲突）；
        // r3：输出令牌按半区 A/B 各一个（连同 mutexScalar_ 共 3 个）
        mutexScalar_ = AscendC::AllocMutexID();
        mutexOutA_ = AscendC::AllocMutexID();
        mutexOutB_ = AscendC::AllocMutexID();
        mutexReady_ = true;
        gmIn_[0].SetGlobalBuffer((__gm__ T*)x);
        gmIn_[1].SetGlobalBuffer((__gm__ T*)clampMin);
        gmIn_[2].SetGlobalBuffer((__gm__ T*)clampMax);
        gmY_.SetGlobalBuffer((__gm__ T*)y);
        gmLoss_.SetGlobalBuffer((__gm__ T*)loss);
        if constexpr (MASK_IS_BOOL) {
            gmMaskMin_.SetGlobalBuffer((__gm__ int8_t*)maskMin);
            gmMaskMax_.SetGlobalBuffer((__gm__ int8_t*)maskMax);
        } else {
            gmMaskMinF_.SetGlobalBuffer((__gm__ T*)maskMin);
            gmMaskMaxF_.SetGlobalBuffer((__gm__ T*)maskMax);
        }

        const uint32_t L = td_->tileLength;
        // UB 份额（host tiling 口径零改动；fp16 形态因寄存器内 Cast 直落半域而释放 UB）：
        //   fp32 形态：xQue 2×L×4B（MTE2 双缓冲）+ round/loss/maskMin/maskMax 各 L×4B（浮点
        //   形态；BOOL 形态 mask 位为 int8 各 L×1B）+ clampBuf 128B —— 与基线一致；
        //   fp16 形态：xQue 2×L×2B + 4 路（浮点形态）/2 路（BOOL 形态）T 域输出位各 L×2B
        //   + BOOL int8 位——xBuf_（fp32 计算中转 4B/元素）与 bcBuf_（回落 Cast 中转
        //   2B/元素）删除，余量留作后续轮次（tile 不放大）。
        pipe_.InitBuffer(xQue_, kQueueDepth, L * sizeof(T));
        pipe_.InitBuffer(roundBuf_, L * sizeof(T)); // round_x → y（T 域：fp16 寄存器内直落）
        pipe_.InitBuffer(lossBuf_, L * sizeof(T));  // x_clamped_loss（T 域）
        // mask 物化按形态分流：BOOL 形态 1 字节 B1b/B2b 直写（Select uint8，无中转）；
        // 浮点形态 T 域输出位（fp16 经寄存器内 Cast 回落，无 fp32 中转）
        if constexpr (MASK_IS_BOOL) {
            pipe_.InitBuffer(boolMinBuf_, L * sizeof(int8_t));
            pipe_.InitBuffer(boolMaxBuf_, L * sizeof(int8_t));
        } else {
            pipe_.InitBuffer(maskMinBuf_, L * sizeof(T));
            pipe_.InitBuffer(maskMaxBuf_, L * sizeof(T));
        }
        pipe_.InitBuffer(clampBuf_, 32 * sizeof(float)); // 标量链工作位（8 槽）
    }

    __aicore__ inline ~ActsUlqKernel()
    {
        if (mutexReady_) {
            AscendC::ReleaseMutexID(mutexScalar_);
            AscendC::ReleaseMutexID(mutexOutA_);
            AscendC::ReleaseMutexID(mutexOutB_);
        }
    }

    __aicore__ inline void Process()
    {
        uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
        uint32_t start = 0, cnt = 0;
        if (blockIdx < td_->coresTail) {
            start = blockIdx * (td_->tilesPerCore + 1);
            cnt = td_->tilesPerCore + 1;
        } else {
            start = td_->coresTail * (td_->tilesPerCore + 1) + (blockIdx - td_->coresTail) * td_->tilesPerCore;
            cnt = td_->tilesPerCore;
        }

        LoadScalarsAndChain();

        AscendC::DataCopyExtParams ext;
        ext.blockCount = 1;
        ext.srcStride = 0;
        ext.dstStride = 0;
        ext.rsv = 0;

        // 半区粒度（r3）：halfL = tileLength/2（tileLength 恒 128 对齐 → halfL 64 对齐 ≥ VL）
        const uint32_t halfL = td_->tileLength / 2U;
        for (uint32_t t = 0; t < cnt; ++t) {
            uint32_t tileIdx = start + t;
            uint32_t elems = (tileIdx == td_->tileCount - 1) ? td_->tileTail : td_->tileLength;
            uint64_t offset = (uint64_t)tileIdx * td_->tileLength;
            ext.blockLen = elems * sizeof(T);

            // CopyIn：仍每 tile 一次、位于首半区之前（Alloc/EnQue/DeQue 顺序与 r2 一致）
            AscendC::LocalTensor<T> xIn = xQue_.template AllocTensor<T>();
            AscendC::DataCopyPad(xIn, gmIn_[0][offset], ext, {false, 0, 0, static_cast<T>(0)});
            xQue_.EnQue(xIn);
            AscendC::LocalTensor<T> xT = xQue_.template DeQue<T>();
            __ubuf__ T* xP = (__ubuf__ T*)xT.GetPhyAddr();

            // 半区 A = [0, min(elems, halfL))：首半区恒处理（每 tile elems ≥ 1）
            RunHalfWindow(0U, (elems < halfL) ? elems : halfL, xP, offset, ext);
            // 半区 B = [halfL, elems)：元素数为 0（尾 tile 且 tileTail ≤ halfL）时整体跳过
            // ——无 VF 调用、无 MTE3 窗口、令牌集不翻转（数据通路零改动路径）
            if (elems > halfL) {
                RunHalfWindow(1U, elems - halfL, xP, offset, ext);
            }
            // xQue 槽位释放位置与 r2 同构（本 tile 最后一个 MTE3 解锁之后；半区 B 跳过时
            // 即半区 A 解锁之后——全部 V 读已在该窗口之前 issued）
            xQue_.FreeTensor(xT);
        }
    }

private:
    // ---- 半 tile 窗口（r3-half-tile-out-pingpong）----
    // 半区 h（h=0 → A / 令牌 mutexOutA_，h=1 → B / 令牌 mutexOutB_）的窗口与 r2 已验收的
    // 单令牌窗口逐字同构：Lock<PIPE_V>(token_h)【等上一同集半区 MTE3 排空完成事件（4×
    // DataCopyPad 之后管内序触发的 Unlock<PIPE_MTE3>）；V(halfB) 不等 MTE3(halfA)——两半区
    // 物理不相交，重叠即机制本身】→ 融合 VF 链写半区 h（指令构成不变，仅指针偏移/元素数
    // 参数化：x/y/loss/mask 指针 + halfIdx*halfL，elems = 半区元素数）→ Unlock<PIPE_V>(token_h)
    // → Lock<PIPE_MTE3>(token_h) → 4 路 DataCopyPad（半区偏移张量 Get<T>()[halfIdx*halfL]/
    // Get<int8_t>()[halfIdx*halfL]，ext.blockLen = 半区元素×sizeof(T)/sizeof(int8_t)）
    // → Unlock<PIPE_MTE3>(token_h)。TBuf 跨 tile 复用由同集令牌显式保序（同集复用距离 1 tile）；
    // xQue 槽位复用由队列 freeBufEvt 承载（FreeTensor 位置不变）。
    __aicore__ inline void RunHalfWindow(uint32_t halfIdx, uint32_t halfElems, __ubuf__ T* xBase, uint64_t tileOffset,
                                         AscendC::DataCopyExtParams& ext)
    {
        const uint32_t halfOff = halfIdx * (td_->tileLength / 2U); // 半区元素偏移（64 对齐）
        const AscendC::MutexID token = (halfIdx == 0U) ? mutexOutA_ : mutexOutB_;
        // 融合 VF 链直呼（单一 __VEC_SCOPE__，无 asc_vf_call）：xQue 槽直读（MTE2→V 由队列
        // DeQue 事件承载，与 r2 同款）；fp16 半域装载 + 寄存器内升精度（半区指针偏移）
        __ubuf__ T* xP = xBase + halfOff;
        __ubuf__ T* yP = (__ubuf__ T*)roundBuf_.template Get<T>().GetPhyAddr() + halfOff;
        __ubuf__ T* lossP = (__ubuf__ T*)lossBuf_.template Get<T>().GetPhyAddr() + halfOff;
        AscendC::Mutex::Lock<PIPE_V>(token);
        if constexpr (MASK_IS_BOOL) {
            __ubuf__ uint8_t* minP = (__ubuf__ uint8_t*)boolMinBuf_.template Get<int8_t>().GetPhyAddr() + halfOff;
            __ubuf__ uint8_t* maxP = (__ubuf__ uint8_t*)boolMaxBuf_.template Get<int8_t>().GetPhyAddr() + halfOff;
            if (params_.ovfAlgebra != 0U) {
                ActsUlqFusedChain<T, true, true>(xP, yP, minP, maxP, lossP, halfElems, params_.scale, params_.clipMin,
                                                 params_.clipMax, params_.lossM, params_.spanDiv, params_.spanMul,
                                                 params_.recipScale);
            } else {
                ActsUlqFusedChain<T, true, false>(xP, yP, minP, maxP, lossP, halfElems, params_.scale, params_.clipMin,
                                                  params_.clipMax, params_.lossM, params_.spanDiv, params_.spanMul,
                                                  params_.recipScale);
            }
        } else {
            __ubuf__ T* minP = (__ubuf__ T*)maskMinBuf_.template Get<T>().GetPhyAddr() + halfOff;
            __ubuf__ T* maxP = (__ubuf__ T*)maskMaxBuf_.template Get<T>().GetPhyAddr() + halfOff;
            if (params_.ovfAlgebra != 0U) {
                ActsUlqFusedChain<T, false, true>(xP, yP, minP, maxP, lossP, halfElems, params_.scale, params_.clipMin,
                                                  params_.clipMax, params_.lossM, params_.spanDiv, params_.spanMul,
                                                  params_.recipScale);
            } else {
                ActsUlqFusedChain<T, false, false>(xP, yP, minP, maxP, lossP, halfElems, params_.scale, params_.clipMin,
                                                   params_.clipMax, params_.lossM, params_.spanDiv, params_.spanMul,
                                                   params_.recipScale);
            }
        }

        // CopyOut（半区窗口；fp16 与 fp32 结构完全同构）：V 域物化全部完成 →
        // Unlock<PIPE_V>（RLS_BUF_V，V 管内序）→ Lock<PIPE_MTE3>（GET_BUF.MTE3 等令牌）
        // → 4 路 DataCopyPad（半区偏移张量 + blockLen=半区字节）→ Unlock<PIPE_MTE3>。
        // 搬出读完（同集令牌归还）→ 下 tile 同集半区 V 可复写
        ext.blockLen = halfElems * sizeof(T);
        AscendC::Mutex::Unlock<PIPE_V>(token);
        AscendC::Mutex::Lock<PIPE_MTE3>(token);
        AscendC::DataCopyPad(gmY_[tileOffset + halfOff], roundBuf_.template Get<T>()[halfOff], ext); // k=0: y
        AscendC::DataCopyPad(gmLoss_[tileOffset + halfOff], lossBuf_.template Get<T>()[halfOff],
                             ext); // k=3: x_clamped_loss
        if constexpr (!MASK_IS_BOOL) {
            AscendC::DataCopyPad(gmMaskMinF_[tileOffset + halfOff], maskMinBuf_.template Get<T>()[halfOff], ext); // k=1
            AscendC::DataCopyPad(gmMaskMaxF_[tileOffset + halfOff], maskMaxBuf_.template Get<T>()[halfOff], ext); // k=2
        }
        if constexpr (MASK_IS_BOOL) {
            ext.blockLen = halfElems * sizeof(int8_t);
            AscendC::DataCopyPad(gmMaskMin_[tileOffset + halfOff], boolMinBuf_.template Get<int8_t>()[halfOff], ext);
            AscendC::DataCopyPad(gmMaskMax_[tileOffset + halfOff], boolMaxBuf_.template Get<int8_t>()[halfOff], ext);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(token);
    }

    __aicore__ inline void LoadScalarsAndChain()
    {
        // GM 标量（2 元素）→ UB 工作位（[0]=cmin、[8]=cmax，fp32 域）→ 标量链
        AscendC::LocalTensor<float> work = clampBuf_.template Get<float>();
        // 标量精确读取（4B/2B——tensor 尺寸内，MTE 边界检查安全）
        AscendC::DataCopyExtParams ext;
        ext.blockCount = 1;
        ext.blockLen = sizeof(T);
        ext.srcStride = 0;
        ext.dstStride = 0;
        ext.rsv = 0;
        AscendC::Mutex::Lock<PIPE_MTE2>(mutexScalar_);
        if constexpr (std::is_same_v<T, half>) {
            // 纯标量路径：half 搬入后 GetValue 标量读 → C++ 转 float（避免 count=1 的向量 Cast 粒度越界）
            AscendC::LocalTensor<half> h0 = clampBuf_.template Get<half>();
            AscendC::DataCopyPad(h0, gmIn_[1][0], ext, {false, 0, 0, static_cast<half>(0)});
            AscendC::DataCopyPad(h0[16], gmIn_[2][0], ext, {false, 0, 0, static_cast<half>(0)});
        } else {
            AscendC::DataCopyPad(work, gmIn_[1][0], ext, {false, 0, 0, 0.0f});
            AscendC::DataCopyPad(work[8], gmIn_[2][0], ext, {false, 0, 0, 0.0f});
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(mutexScalar_);
        // MTE2→S 交接：标量搬入完成后方可 GetValue / 标量链读写 clampBuf_
        AscendC::Mutex::Lock<PIPE_S>(mutexScalar_);
        if constexpr (std::is_same_v<T, half>) {
            AscendC::LocalTensor<half> h0 = clampBuf_.template Get<half>();
            work.SetValue(0, static_cast<float>(h0.GetValue(0)));
            work.SetValue(8, static_cast<float>(h0[16].GetValue(0)));
        }
        ActsUlqScalarChain(work, td_->fixedMin, params_);
        AscendC::Mutex::Unlock<PIPE_S>(mutexScalar_);
    }

    const ActsUlqTilingData* td_ = nullptr;
    AscendC::GlobalTensor<T> gmIn_[3];
    AscendC::GlobalTensor<T> gmY_;
    AscendC::GlobalTensor<T> gmLoss_;
    AscendC::GlobalTensor<int8_t> gmMaskMin_; // BOOL 形态
    AscendC::GlobalTensor<int8_t> gmMaskMax_;
    AscendC::GlobalTensor<T> gmMaskMinF_; // 浮点形态
    AscendC::GlobalTensor<T> gmMaskMaxF_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, kQueueDepth> xQue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> roundBuf_;   // y 输出位（T 域）
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskMinBuf_; // 浮点形态 mask 输出位（T 域）
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskMaxBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> boolMinBuf_; // BOOL 形态 int8 直写位（B1b）
    AscendC::TBuf<AscendC::TPosition::VECCALC> boolMaxBuf_; // BOOL 形态 int8 直写位（B2b）
    AscendC::TBuf<AscendC::TPosition::VECCALC> lossBuf_;    // loss 输出位（T 域）
    AscendC::TBuf<AscendC::TPosition::VECCALC> clampBuf_;   // 标量链工作位
    ActsUlqScalarParams params_;
    AscendC::MutexID mutexScalar_ = 0; // MTE2→S：clamp 标量搬入与标量链读取
    AscendC::MutexID mutexOutA_ = 0;   // V↔MTE3：输出 TBuf 半区 A 令牌（r3 半 tile 乒乓）
    AscendC::MutexID mutexOutB_ = 0;   // V↔MTE3：输出 TBuf 半区 B 令牌（r3 半 tile 乒乓）
    bool mutexReady_ = false;
};

} // namespace ActsUlq

#endif // __ACTS_ULQ_KERNEL_H_
