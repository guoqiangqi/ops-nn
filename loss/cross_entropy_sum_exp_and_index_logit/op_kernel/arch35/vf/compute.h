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
 * \file compute.h
 * \brief A5 (ascend950) Vector Functions (__simd_vf__)
 */
#ifndef CROSS_ENTROPY_SUM_EXP_AND_INDEX_LOGIT_ARCH35_VF_COMPUTE_H_
#define CROSS_ENTROPY_SUM_EXP_AND_INDEX_LOGIT_ARCH35_VF_COMPUTE_H_

#include "kernel_operator.h"
#include "../cross_entropy_sum_exp_and_index_logit_common.h"

namespace CrossEntropySumExpAndIndexLogit {
using namespace AscendC;

// ===== VF1：mask/offset 计算（独立 VF，循环次数与 VF3 不等价，不融合）=====
// 0/1 常量由 VF 内 Duplicate 广播成 RegTensor（不占 UB，无需 zeroBuf/oneBuf）；
// LoadAlign 无 mask 按 256B 读 target（越界读相邻 UB 被 mask 掉，无害）；
// 比较极性取"在范围内"（t>=start && t<end，闭开区间 [vocabStart, vocabEnd)）：两条件非互斥，
// 用 MaskReg 版 And 求交集得 maskInRange；offset/mask 各一次 Select 即可
// （Select 语义：mask 位为 1 取 src0，为 0 取 src1，故交换 src0/src1 等价于 mask 取反，无需 Not）。
template <typename T>
__simd_vf__ inline void MaskOffsetVF(__ubuf__ int32_t* targetAddr, __ubuf__ int32_t* offsetAddr,
                                     __ubuf__ int32_t* maskAddr, int64_t vocabStart, int64_t vocabEnd, uint32_t curN,
                                     uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<int32_t> tgtReg;
    AscendC::Reg::RegTensor<int32_t> offReg;
    AscendC::Reg::RegTensor<int32_t> mskReg;
    AscendC::Reg::RegTensor<int32_t> zeroReg;
    AscendC::Reg::RegTensor<int32_t> oneReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::MaskReg maskGeStart;
    AscendC::Reg::MaskReg maskLtEnd;
    AscendC::Reg::MaskReg maskInRange;

    AscendC::Reg::Duplicate(zeroReg, static_cast<int32_t>(0));
    AscendC::Reg::Duplicate(oneReg, static_cast<int32_t>(1));

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = AscendC::Reg::UpdateMask<int32_t>(curN);
        AscendC::Reg::LoadAlign(tgtReg, targetAddr + i * (REPEAT_SIZE / sizeof(int32_t)));
        // t >= vocabStart（闭端）
        AscendC::Reg::Compares<int32_t, CMPMODE::GE>(maskGeStart, tgtReg, static_cast<int32_t>(vocabStart), mask);
        // t < vocabEnd（开端）
        AscendC::Reg::Compares<int32_t, CMPMODE::LT>(maskLtEnd, tgtReg, static_cast<int32_t>(vocabEnd), mask);
        // maskInRange = (t>=start) && (t<end)，等价于 !(t<start || t>=end)
        AscendC::Reg::And(maskInRange, maskGeStart, maskLtEnd, mask);
        AscendC::Reg::Adds(offReg, tgtReg, -static_cast<int32_t>(vocabStart), mask);
        // offset = inRange ? t - start : 0
        AscendC::Reg::Select(offReg, offReg, zeroReg, maskInRange);
        // mask_int = inRange ? 0 : 1（越界为 1，与 target_mask 语义一致）
        AscendC::Reg::Select(mskReg, zeroReg, oneReg, maskInRange);
        AscendC::Reg::StoreAlign(offsetAddr + i * (REPEAT_SIZE / sizeof(int32_t)), offReg, mask);
        AscendC::Reg::StoreAlign(maskAddr + i * (REPEAT_SIZE / sizeof(int32_t)), mskReg, mask);
    }
}

// ===== VF3：exp 计算（显式 for 循环逐 repeat），逐行调用（curN 恒传 1）=====
// BF16 输入先 Cast→FP32（显式 3 个模板参 T/U/CastTrait，S/V 由编译器推导），FP32 直通（Adds 直接以 inReg 为 src）；
// LoadAlign 无 mask 按 256B 读（越界读相邻 UB 被 mask 掉，无害），StoreAlign 带 mask 只写 curV 个元素。
template <typename T>
__simd_vf__ inline void ExpSumTileVF(__ubuf__ T* inAddr, __ubuf__ float* expOutAddr, float gmaxScalar, uint32_t curN,
                                     uint32_t curV, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<float> calcReg;
    AscendC::Reg::MaskReg mask;
    // 每 repeat 按 FP32 lane 数步进（REPEAT_SIZE=256B / 4B = 64）：
    //   FP32 用 LoadAlign 读 64 元素；BF16 用 DIST_UNPACK_B16 每 repeat 解包 64 个 BF16。
    uint32_t fp32Lane = REPEAT_SIZE / sizeof(float);

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(curV);
        if constexpr (std::is_same<T, float>::value) {
            AscendC::Reg::RegTensor<float> inReg;
            AscendC::Reg::LoadAlign(inReg, inAddr + i * fp32Lane);
            AscendC::Reg::Adds(calcReg, inReg, -gmaxScalar, mask);
        } else {
            AscendC::Reg::RegTensor<bfloat16_t> inRegB;
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inRegB, inAddr + i * fp32Lane);
            AscendC::Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32>(calcReg, inRegB, mask);
            AscendC::Reg::Adds(calcReg, calcReg, -gmaxScalar, mask);
        }
        AscendC::Reg::Exp(calcReg, calcReg, mask);
        AscendC::Reg::StoreAlign(expOutAddr + i * fp32Lane, calcReg, mask);
    }
}

// FUSED 单 repeat 体：Load→[Cast]→Sub(gmax)→Exp→StoreAlign + 规约首级（ReduceDataBlock→累加器）。
// P1：mask 由调用方按段传入（整段 allMask 复用，尾段 UpdateMask），体内不再逐 repeat 生成；
// P3：地址基址由调用方算好（i*const 模式匹配 AddrReg 一维寻址），fp32Lane 编译期常量化。
template <typename T>
__simd_callee__ inline void ExpSumOneRep(__ubuf__ T* inP, __ubuf__ float* outP,
                                         AscendC::Reg::RegTensor<float>& gmaxReg,
                                         AscendC::Reg::RegTensor<float>& calcReg,
                                         AscendC::Reg::RegTensor<float>& partReg,
                                         AscendC::Reg::RegTensor<float>& accReg, AscendC::Reg::MaskReg& mask)
{
    if constexpr (std::is_same<T, float>::value) {
        AscendC::Reg::RegTensor<float> inReg;
        AscendC::Reg::LoadAlign(inReg, inP);
        AscendC::Reg::Sub(calcReg, inReg, gmaxReg, mask);
    } else {
        AscendC::Reg::RegTensor<bfloat16_t> inRegB;
        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inRegB, inP);
        AscendC::Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32>(calcReg, inRegB, mask);
        AscendC::Reg::Sub(calcReg, calcReg, gmaxReg, mask);
    }
    AscendC::Reg::Exp(calcReg, calcReg, mask);
    AscendC::Reg::StoreAlign(outP, calcReg, mask);
    AscendC::Reg::ReduceDataBlock<AscendC::Reg::ReduceType::SUM>(partReg, calcReg, mask);
    AscendC::Reg::Add(accReg, accReg, partReg, mask);
}

// FUSED 行体：三段循环（P1 mask 分段 + P2 双链 2 展开解跨 repeat 串行依赖）：
//   ① half 段：每次迭代处理偶/奇两条 repeat（独立链 + rowAcc0/1 双累加器），恢复指令双发窗口；
//     地址 (2i)*L 与 (2i+1)*L = i*(2L)+L，满足 AddrReg 生成模式的 i*const+offset 形态；
//   ② oddFull 段：rtFull 为奇数时的余项（for(1) 模式替代 if，保 Hardware Loop）；
//   ③ hasTail 段：curV%64!=0 的尾 repeat（for(1) 模式，UpdateMask 尾 mask，垃圾 lane 不参与规约）。
// 注意：双累加器改变部分和分组（偶奇分组合并），FUSED 加法树与逐 repeat 串行累加存在 ULP 级差异
//   （FUSED 本身不承诺与 DEFAULT bit 一致，确定性顺序仍固定）。
template <typename T>
__simd_callee__ inline void ComputeExpSumRowFused(__ubuf__ T* rowInAddr, __ubuf__ float* rowOutAddr,
                                                  AscendC::Reg::RegTensor<float>& gmaxReg,
                                                  AscendC::Reg::RegTensor<float>& calc0,
                                                  AscendC::Reg::RegTensor<float>& calc1,
                                                  AscendC::Reg::RegTensor<float>& part0,
                                                  AscendC::Reg::RegTensor<float>& part1,
                                                  AscendC::Reg::RegTensor<float>& rowAcc0,
                                                  AscendC::Reg::RegTensor<float>& rowAcc1,
                                                  AscendC::Reg::MaskReg& mask, AscendC::Reg::MaskReg& allMask,
                                                  uint32_t curV)
{
    constexpr uint32_t lane = REPEAT_SIZE / sizeof(float); // P3：编译期常量（64），匹配 AddrReg 模式
    uint16_t rtFull = static_cast<uint16_t>(curV / lane);
    uint16_t half = static_cast<uint16_t>(rtFull >> 1);              // 步长 1 迭代 half 次，体内 2 展开
    uint16_t oddFull = static_cast<uint16_t>(rtFull & 1);            // for(1) 替代 if
    uint16_t hasTail = static_cast<uint16_t>((curV % lane) != 0 ? 1 : 0);
    uint32_t tailCnt = curV - static_cast<uint32_t>(rtFull) * lane;  // 0 < tailCnt < 64

    for (uint16_t i = 0; i < half; ++i) {
        ExpSumOneRep<T>(rowInAddr + (2 * i) * lane, rowOutAddr + (2 * i) * lane, gmaxReg, calc0, part0, rowAcc0,
                        allMask);
        ExpSumOneRep<T>(rowInAddr + (2 * i + 1) * lane, rowOutAddr + (2 * i + 1) * lane, gmaxReg, calc1, part1,
                        rowAcc1, allMask);
    }
    for (uint16_t i = 0; i < oddFull; ++i) {
        ExpSumOneRep<T>(rowInAddr + (2 * half) * lane, rowOutAddr + (2 * half) * lane, gmaxReg, calc0, part0,
                        rowAcc0, allMask);
    }
    for (uint16_t i = 0; i < hasTail; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(tailCnt);
        ExpSumOneRep<T>(rowInAddr + rtFull * lane, rowOutAddr + rtFull * lane, gmaxReg, calc0, part0, rowAcc0, mask);
    }
}

// ===== VF3-FUSED：整块 [curN, curV] 一次调用，P1+P2 融合形态（CE_SCH_MODE_FUSED 专用）=====
// P2 消逐行标量同步：gmax 从 UB 向量广播读（FP32：DIST_BRC_B32；BF16：DIST_BRC_B16 + VF 内 Cast），
//   Sub 向量减替代 Adds 标量减（数值 bit 等价），行循环收进 VF 内（两层 uint16 Hardware Loop）。
// P1 规约首级融合：Exp 后 Reg::ReduceDataBlock<SUM>（每 32B datablock 内 8 元素求和，结果在各 block lane0）
//   + Add 跨 repeat lane 对齐累加，行尾 Mul laneSel（[1,0×7]×8 常量：x*1 精确保持、垃圾位*0 清零，
//   规避 ReduceDataBlock 非 lane0 未定义位）后 StoreAlign 落 partialSum[row, 64]，
//   kernel 侧一条 WholeReduceSum(64) 收尾 —— 替代原三级 BlockReduceSum 链与 xout 全量 UB 读回。
// 注意：部分和加法树与 DEFAULT 路径不同（分组变化），sum_exp 不保证与 DEFAULT bit 一致（确定性保持）。
template <typename T>
__simd_vf__ inline void ExpSumTileFusedVF(__ubuf__ T* inAddr, __ubuf__ float* expOutAddr,
                                          __ubuf__ float* partialSumAddr, __ubuf__ T* gmaxAddr,
                                          __ubuf__ float* laneSelAddr, uint32_t curN, uint32_t curV,
                                          uint16_t repeatTimes)
{
    constexpr uint32_t fp32Lane = REPEAT_SIZE / sizeof(float); // P3：编译期常量
    (void)repeatTimes; // 行内三段循环按 curV 自算分段，参数保留以稳定 kernel 调用接口
    AscendC::Reg::RegTensor<float> calc0;
    AscendC::Reg::RegTensor<float> calc1;
    AscendC::Reg::RegTensor<float> part0;
    AscendC::Reg::RegTensor<float> part1;
    AscendC::Reg::RegTensor<float> rowAcc0; // P2：双累加器（偶/奇 repeat 分组，解串行依赖）
    AscendC::Reg::RegTensor<float> rowAcc1;
    AscendC::Reg::RegTensor<float> laneSelReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::MaskReg allMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();

    AscendC::Reg::LoadAlign(laneSelReg, laneSelAddr); // [1,0,...,0]×8（FP32 常量，行尾屏蔽用）
    AscendC::Reg::Duplicate(rowAcc0, static_cast<float>(0.0f));
    AscendC::Reg::Duplicate(rowAcc1, static_cast<float>(0.0f));

    for (uint16_t row = 0; row < static_cast<uint16_t>(curN); ++row) {
        // P2 消逐行标量同步：gmax 行值广播成整寄存器（LoadDist：单元素广播，对齐约束 4B/2B）
        if constexpr (std::is_same<T, float>::value) {
            AscendC::Reg::RegTensor<float> gmaxReg;
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gmaxReg, gmaxAddr + row);
            ComputeExpSumRowFused<T>(inAddr + row * curV, expOutAddr + row * curV, gmaxReg, calc0, calc1, part0,
                                     part1, rowAcc0, rowAcc1, mask, allMask, curV);
        } else {
            AscendC::Reg::RegTensor<bfloat16_t> gmaxRegB;
            AscendC::Reg::RegTensor<float> gmaxReg;
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B16>(gmaxRegB, gmaxAddr + row);
            AscendC::Reg::Cast<float, bfloat16_t, castTraitBf16ToFp32>(gmaxReg, gmaxRegB, allMask);
            ComputeExpSumRowFused<T>(inAddr + row * curV, expOutAddr + row * curV, gmaxReg, calc0, calc1, part0,
                                     part1, rowAcc0, rowAcc1, mask, allMask, curV);
        }
        // P1 行尾：合并双累加器 → Mul 屏蔽非 lane0 未定义位（x*1 精确、垃圾*0 清零）→ 落 partialSum[row, 64]
        AscendC::Reg::Add(rowAcc0, rowAcc0, rowAcc1, allMask);
        AscendC::Reg::Mul(rowAcc0, rowAcc0, laneSelReg, allMask);
        AscendC::Reg::StoreAlign(partialSumAddr + row * fp32Lane, rowAcc0, allMask);
        AscendC::Reg::Duplicate(rowAcc0, static_cast<float>(0.0f));
        AscendC::Reg::Duplicate(rowAcc1, static_cast<float>(0.0f));
    }
}

// ===== Kahan VF 化（P0，FUSED 专用）：跨 tile 补偿累加整链进寄存器 =====
// 原链：Sub/Add/Sub/Sub/Adds 5 条 Tensor API（每步 UB 中转）+ 4 次 PipeBarrier<PIPE_V> 排空流水。
// VF 化：3 次 LoadAlign 进寄存器，5 步纯 reg 依赖（寄存器内依赖无需 UB 屏障），acc 直接以 t 落盘
//   （消原 Adds(acc, tileSum, 0) 纯拷贝），comp 落盘。逐步操作数与运算顺序和原版完全相同 → 数值 bit 等价。
// 约束：LoadAlign 无 mask 按 256B 读 → acc/comp/tileSum buffer 需 AlignUp256 分配（kernel Init 联动）。
// curN ≤ rowBlockMax(≤40) ≤ 64 → 恒单 repeat，mask 仅 1 次 UpdateMask，无逐 repeat 开销。
__simd_vf__ inline void KahanAccumVF(__ubuf__ float* accAddr, __ubuf__ float* compAddr,
                                     __ubuf__ float* tileSumAddr, uint32_t curN, uint16_t repeatTimes)
{
    constexpr uint32_t fp32Lane = REPEAT_SIZE / sizeof(float); // P3：编译期常量
    AscendC::Reg::RegTensor<float> accReg;
    AscendC::Reg::RegTensor<float> compReg;
    AscendC::Reg::RegTensor<float> tsReg;
    AscendC::Reg::RegTensor<float> yReg;
    AscendC::Reg::RegTensor<float> tReg;
    AscendC::Reg::MaskReg mask;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(curN);
        AscendC::Reg::LoadAlign(accReg, accAddr + i * fp32Lane);
        AscendC::Reg::LoadAlign(compReg, compAddr + i * fp32Lane);
        AscendC::Reg::LoadAlign(tsReg, tileSumAddr + i * fp32Lane);
        AscendC::Reg::Sub(yReg, tsReg, compReg, mask);  // y = tileSum - comp（找回上轮丢失的低位）
        AscendC::Reg::Add(tReg, accReg, yReg, mask);    // t = acc + y
        AscendC::Reg::Sub(compReg, tReg, accReg, mask); // comp = t - acc（本轮实际吸收的高位）
        AscendC::Reg::Sub(compReg, compReg, yReg, mask);// comp = (t - acc) - y（新的丢失低位）
        AscendC::Reg::StoreAlign(accAddr + i * fp32Lane, tReg, mask);   // acc = t（消纯拷贝）
        AscendC::Reg::StoreAlign(compAddr + i * fp32Lane, compReg, mask);
    }
}

} // namespace CrossEntropySumExpAndIndexLogit

#endif // CROSS_ENTROPY_SUM_EXP_AND_INDEX_LOGIT_ARCH35_VF_COMPUTE_H_
