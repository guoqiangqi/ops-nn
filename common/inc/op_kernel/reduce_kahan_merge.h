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
 * \file reduce_kahan_merge.h
 * \brief 跨核规约的 partial 合并: 矢量(regbase)形态的 Kahan 补偿累加
 */

#ifndef OPS_BUILT_IN_OP_ASCENDC_REDUCE_KAHAN_MERGE_H_
#define OPS_BUILT_IN_OP_ASCENDC_REDUCE_KAHAN_MERGE_H_

#include "kernel_operator.h"

namespace ops {
using namespace AscendC;

/*!
 * \brief 把各核写在 workspace 里的 partial 合并成一个标量(Kahan 补偿累加)。
 *
 * 输入布局约定: 每核占 laneStride 个 float 的槽(首元素是该核的 partial, 其余为 0),
 * partials 的前 copiedElems 个元素由调用方 DataCopyPad 搬入, [copiedElems, partialUbElems)
 * 是补零区 —— 本函数负责把它清零, 不能依赖 UB 恰好干净: 矢量合并整轮读满 VL 条车道、
 * 收尾标量循环也按 laneStride 读满 VL/laneStride 条车道, 多出来的车道读到的是 UB 残留
 * (可能含 ±inf/NaN), 会被当作 partial 累加, 核数越少无效车道越多。清零放在搬入之后只清
 * 尾巴, 比"搬入前清整段"省一次 V->MTE2 同步、清零量也小(满核时长度为 0 直接跳过);
 * Duplicate 与其后的矢量循环同为 V 流水按序发射, 不需额外同步。
 *
 * 合并方式: 一次寄存器载入(VL 条车道)覆盖 VL/laneStride 个核, 车道并行做 Kahan,
 * 补偿项覆盖各车道自己的顺序步数; 补零车道加 0 既不改变和也不产生补偿量。收尾再对
 * VL/laneStride 条有效车道做一次标量 Kahan 补偿车道之间。
 * 不用无补偿的树形规约: 树形合并 n 个 partial 的误差 ~log2(n)*eps, 比 Kahan 的 ~2*eps 差。
 *
 * inf/nan: 补偿量 c = (t - sum) - y 在 t 为 ±inf 时算出 NaN, 会污染后续每一轮, 把本该是 inf
 * 的和变成 nan(单核不复现、多核必现)。用自比 Compare<EQ>(c, c) 找出非 NaN 车道, Select 把
 * NaN 车道的补偿量清零 —— **只清补偿量、不动 sum**, 所以单侧 inf 的和保持 inf, 而 inf-inf
 * 或输入本身含 nan 时仍如实得到 nan。
 *
 * \tparam VL 一次寄存器载入的 fp32 车道数
 * \tparam APPLY_PENDING_COMP 车道内累加结束时是否把尚未结清的补偿量并回车道和(即写回
 *         sum - comp 而不是 sum)。并回更接近精确和; 传 false 保持"只写回 sum"的既有数值行为。
 * \param partials 已搬入 partial 的 UB 张量, 长度至少 partialUbElems
 * \param partialUbElems partials 的整轮长度(host tiling 按真实核数算好: ceil(核数*stride/VL)*VL)
 * \param copiedElems 实际搬入的元素个数(usedCoreNum * laneStride)
 * \param laneStride 每核槽位跨步(float 个数)
 * \return 合并后的标量和
 */
template <uint32_t VL, bool APPLY_PENDING_COMP = false>
__aicore__ inline float MergeCorePartialsKahan(const LocalTensor<float>& partials, int32_t partialUbElems,
                                               int32_t copiedElems, int32_t laneStride)
{
    if (partialUbElems > copiedElems) {
        Duplicate(partials[copiedElems], 0.0f, partialUbElems - copiedElems);
    }

    const uint16_t mergeRounds = static_cast<uint16_t>(partialUbElems / static_cast<int32_t>(VL));
    __local_mem__ float* partialUb = (__local_mem__ float*)partials.GetPhyAddr();
    {
        AscendC::Reg::RegTensor<float> sumReg;
        AscendC::Reg::RegTensor<float> compReg;
        AscendC::Reg::RegTensor<float> zeroReg;
        AscendC::Reg::RegTensor<float> pReg;
        AscendC::Reg::RegTensor<float> kY;
        AscendC::Reg::RegTensor<float> kT;
        AscendC::Reg::RegTensor<float> kD;
        AscendC::Reg::MaskReg preg;
        AscendC::Reg::MaskReg finiteMask;
        uint32_t sreg = static_cast<uint32_t>(mergeRounds) * VL;
        __VEC_SCOPE__
        {
            preg = AscendC::Reg::UpdateMask<float>(sreg);
            AscendC::Reg::Duplicate(sumReg, 0.0f, preg);
            AscendC::Reg::Duplicate(compReg, 0.0f, preg);
            AscendC::Reg::Duplicate(zeroReg, 0.0f, preg);
            for (uint16_t r = 0; r < mergeRounds; ++r) {
                AscendC::Reg::DataCopy(pReg, partialUb + r * VL);
                AscendC::Reg::Sub(kY, pReg, compReg, preg); // y = p - comp
                AscendC::Reg::Add(kT, sumReg, kY, preg);    // t = sum + y
                AscendC::Reg::Sub(kD, kT, sumReg, preg);    // d = t - sum
                AscendC::Reg::Sub(compReg, kD, kY, preg);   // comp = d - y
                AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(finiteMask, compReg, compReg, preg);
                AscendC::Reg::Select(compReg, compReg, zeroReg, finiteMask); // NaN 车道 -> 0
                AscendC::Reg::Move(sumReg, kT, preg);
            }
            if constexpr (APPLY_PENDING_COMP) {
                AscendC::Reg::Sub(kT, sumReg, compReg, preg);
                AscendC::Reg::DataCopy(partialUb, kT, preg);
            } else {
                AscendC::Reg::DataCopy(partialUb, sumReg, preg);
            }
        }
    }

    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float total = 0.0f;
    float mergeComp = 0.0f;
    for (int32_t lane = 0; lane < static_cast<int32_t>(VL); lane += laneStride) {
        float y = partials.GetValue(lane) - mergeComp;
        float t = total + y;
        mergeComp = (t - total) - y;
        if (__isinf(t) || __isnan(t)) {
            mergeComp = 0.0f;
        }
        total = t;
    }
    return total;
}
} // namespace ops

#endif // OPS_BUILT_IN_OP_ASCENDC_REDUCE_KAHAN_MERGE_H_
