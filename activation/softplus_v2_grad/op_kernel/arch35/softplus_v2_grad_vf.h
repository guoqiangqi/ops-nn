/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 *
 * SoftplusV2GradVF — 寄存器级 VF 计算函数 (共享头文件)
 * 被 OneDim 和 NDDMA 两个 kernel 类共同 include, 避免重复定义.
 *
 * 语义: dst = (beta*src0 > threshold) ? src1 : src1 * sigmoid(beta * src0)
 * Reg API (MicroAPI) 原样保留, 禁止降级为高层 API.
 */
#pragma once
#include "kernel_operator.h"

template <typename T>
__simd_vf__ inline void SoftplusV2GradVF(__ubuf__ T* dst, __ubuf__ T* src0, __ubuf__ T* src1, uint32_t count,
                                         uint32_t VL, uint16_t rep, float beta, float threshold)
{
    AscendC::Reg::RegTensor<T> src0Reg, src1Reg;
    AscendC::Reg::RegTensor<T> regT1, regT2, regT3, regT4, regT5, dstReg;
    AscendC::Reg::RegTensor<T> regThresh;
    AscendC::Reg::MaskReg padMask;
    AscendC::Reg::MaskReg cmpMask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < rep; i++) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, VL);
        padMask = AscendC::Reg::UpdateMask<T>(count);

        // --- Load: UB -> Reg ---
        AscendC::Reg::LoadAlign(src0Reg, src0, aReg); // 读 input_features
        AscendC::Reg::LoadAlign(src1Reg, src1, aReg); // 读 input_gradients

        // S1: Mul(beta, input_features) -> T1
        AscendC::Reg::Muls<T>(regT1, src0Reg, beta, padMask);
        // S2: Neg(T1) -> T2
        AscendC::Reg::Neg<T>(regT2, regT1, padMask);
        // S3: Exp(T2) -> T3
        AscendC::Reg::Exp<T>(regT3, regT2, padMask);
        // S4: Adds(T3, 1.0f) -> T4
        AscendC::Reg::Adds<T>(regT4, regT3, static_cast<T>(1.0f), padMask);
        // S5: Div(input_gradients, T4) -> T5
        AscendC::Reg::Div<T>(regT5, src1Reg, regT4, padMask);
        // S6: Sub(T1, T1) -> regZero (零寄存器)
        AscendC::Reg::Sub<T>(regT2, regT1, regT1, padMask);
        // S7: Adds(regZero, threshold) -> regThresh
        AscendC::Reg::Adds<T>(regThresh, regT2, threshold, padMask);
        // S8: Compare(T1, regThresh, GT) -> cmpMask
        AscendC::Reg::Compare<T, AscendC::CMPMODE::GT>(cmpMask, regT1, regThresh, padMask);
        // S9: Select(cmpMask, input_gradients, T5) -> dstReg
        AscendC::Reg::Select<T>(dstReg, src1Reg, regT5, cmpMask);
        // --- Store: Reg -> UB ---
        AscendC::Reg::StoreAlign(dst, dstReg, aReg, padMask);
    }
}
