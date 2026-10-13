/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_mc62_vf.h
 * \brief 1952(mc62) A16W4 pergroup NZ 反量化 VF: (w + offset) * scale, FP16 域计算, 与 n_first A16W4 NZ 语义一致
 *
 * 与 n_first/basic_block_vf_nz.h 中 AntiQuantS8S4NzKnGroupVf 的差异:
 *  - 反量化结果保持 FP16(不再二次 Cast 到 S8), 数值顺序为 Cast(S4->F16) -> Add(offset) -> Mul(scale)
 *  - group 边界由调用侧切好段, 单次调用只处理同一个 group 内的连续 K 段, 段长为 64 的倍数
 *    (groupSize 候选 {128, 192, 256, 384, 512, 1024} 均为 64 的倍数, 因此任意 K 窗内逐段推进即可)
 */
#pragma once

#include "../n_first/basic_block_vf_nz.h"
#include "weight_quant_batch_matmul_v2_mc62_config.h"

namespace WeightQuantBatchMatmulV2::Arch35 {

template <typename xType, typename antiQuantScaleType>
struct Mc62Int4NzGroupVfParams {
    uint16_t loopN1;          // 本 VF 单元 N 向 n1 块数 (每块 C0=16 个 n)
    uint16_t loopInner;       // 本 K 段内 128 元素粒度的迭代次数, 每次迭代覆盖 8k x 16n
    uint32_t loopN1DstStride; // 输出侧相邻 n1 块间距, 单位元素(half)
    uint32_t innerDstStride;  // 输出侧相邻 128 元素块间距, 单位元素(half)
    uint32_t weightN1Stride;  // 输入侧相邻 n1 行间距, 单位 int4b_t(1B, 2 个 int4)
    __local_mem__ antiQuantScaleType* antiQuantScalePhyAddr; // 指向该 group 该 n 起点的 scale
    __local_mem__ xType* antiQuantOffsetPhyAddr;             // 指向该 group 该 n 起点的 offset
    __local_mem__ int4b_t* weightLowBitPhyAddr;              // 指向该 VF 单元 (n1起点, k起点) 的 W4 数据
    __local_mem__ xType* weightHighBitPhyAddr;               // 输出 W16 在 UB 中的起点
};

/**
 * @brief A16W4 pergroup NZ 反量化 VF, 处理同一 group 内的一段 K
 *        输入 W4 为 NZ 排布 (n1, k1, k0=16, n0=16), n1 行间按 weightN1Stride 跳读
 *        输出 W16 以 128 元素(8k x 16n)为一块, 按 innerDstStride 跳写(4 buffer 交错, 避免 bank 冲突)
 */
template <typename xType, typename antiQuantScaleType, bool hasAntiQuantOffset>
__aicore__ inline void Mc62AntiQuantInt4NzGroupVf(Mc62Int4NzGroupVfParams<xType, antiQuantScaleType>& params)
{
    RegTensor<antiQuantScaleType> antiQuantScaleVreg;
    RegTensor<xType> antiQuantOffsetVreg;
    RegTensor<int4x2_t> weightS4Vreg;
    RegTensor<xType> weightF16Vreg;
    Reg::MaskReg maskAll = Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();

    for (uint16_t loopN1Idx = 0; loopN1Idx < params.loopN1; loopN1Idx++) {
        // DIST_BLK: 读取一个 32B(16 个 half, 即 n0=16) 的 scale, 广播到 256B(128 个数, 即 8k x 16n)
        Reg::DataCopy<antiQuantScaleType, Reg::LoadDist::DIST_BLK>(antiQuantScaleVreg,
                                                                   params.antiQuantScalePhyAddr +
                                                                       loopN1Idx * BLOCK_CUBE);
        if constexpr (hasAntiQuantOffset) {
            Reg::DataCopy<xType, Reg::LoadDist::DIST_BLK>(antiQuantOffsetVreg,
                                                          params.antiQuantOffsetPhyAddr + loopN1Idx * BLOCK_CUBE);
        }
        for (uint16_t innerIdx = 0; innerIdx < params.loopInner; innerIdx++) {
            // DIST_UNPACK4_B8: 读取 64B(128 个 int4, 即 8k x 16n), 解包到 256B 寄存器
            Reg::DataCopy<int4x2_t, Reg::LoadDist::DIST_UNPACK4_B8>(
                weightS4Vreg, (__local_mem__ int4x2_t*)(params.weightLowBitPhyAddr +
                                                        loopN1Idx * params.weightN1Stride +
                                                        innerIdx * (VEC_MAX_ELEM_B16 >> 1)));
            Reg::Cast<xType, int4x2_t, CAST_S4_TO_F16_TRAIT>(weightF16Vreg, weightS4Vreg, maskAll);
            if constexpr (hasAntiQuantOffset) {
                Reg::Add(weightF16Vreg, weightF16Vreg, antiQuantOffsetVreg, maskAll);
            }
            Reg::Mul(weightF16Vreg, weightF16Vreg, antiQuantScaleVreg, maskAll);

            AddrReg weightF16PhyAddrReg = Reg::CreateAddrReg<xType>(loopN1Idx, params.loopN1DstStride, innerIdx,
                                                                    params.innerDstStride);
            Reg::DataCopy<xType, Reg::StoreDist::DIST_NORM_B16>(params.weightHighBitPhyAddr, weightF16Vreg,
                                                                weightF16PhyAddrReg, maskAll);
        }
    }
}
} // namespace WeightQuantBatchMatmulV2::Arch35
