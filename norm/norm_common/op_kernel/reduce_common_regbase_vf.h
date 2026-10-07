/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file reduce_common_regbase_vf.h
 * \brief SIMD VF bodies (__simd_vf__) for the reduce helpers of
 *        reduce_common_regbase.h / _part1.h / _part2.h.
 */

/* Internal implementation section of reduce_common_regbase.h. Include only from
 * reduce_common_regbase.h (inside namespace NormCommon), like _part1.h/_part2.h.
 * The __aicore__ entry wrappers in the host files keep their names and signatures
 * and launch these VF bodies via asc_vf_call.
 *
 * Naming: "<Entry>VF" is the VF body of entry "<Entry>"; "<Helper>Callee" is a
 * __simd_callee__ variant of an __aicore__ helper that is still called from non-VF
 * contexts in dependent operators (the __aicore__ originals are kept untouched). */

/**
 * @brief __simd_callee__ variant of ComputeRstdNewtonRaphsonReg (reduce_common_regbase_part1.h),
 *        whose __aicore__ original is kept for the non-VF callers in dependent operators.
 */
// ============================================================================
// Ascend960/950 架构融合指令辅助（__simd_callee__，VF 体内调用）
// #if 分支内容与各算子 master 侧原内联 SIMD 块逐字一致；950 路径语义零变化
// ============================================================================

// dst = src0 + src1（尾掩码场景 960 用 Add<MERGING> 直写，950 用 ZEROING+Move 两步）
__simd_callee__ inline void AddMergeReg(AscendC::Reg::RegTensor<float>& dst, AscendC::Reg::RegTensor<float>& src0,
                                        AscendC::Reg::RegTensor<float>& src1, AscendC::Reg::MaskReg& preg)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(dst, src0, src1, preg);
#else
    AscendC::Reg::RegTensor<float> tmpReg;
    AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(tmpReg, src0, src1, preg);
    AscendC::Reg::Move<float, AscendC::Reg::MaskMergeMode::MERGING>(dst, tmpReg, preg);
#endif
}

// 尾块归约：960 用 Add<MERGING>(acc, acc, src2, pregTail) 折叠后 Reduce；
// 950 用 accAdd 全量累加后 Reduce（acc/accAdd 分别为两架构的累加寄存器）
__simd_callee__ inline void AddMergeReduceReg(AscendC::Reg::RegTensor<float>& out, AscendC::Reg::RegTensor<float>& acc,
                                              AscendC::Reg::RegTensor<float>& accAdd,
                                              AscendC::Reg::RegTensor<float>& src2, AscendC::Reg::MaskReg& pregTail,
                                              AscendC::Reg::MaskReg& pregFull)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(acc, acc, src2, pregTail);
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(out, acc, pregFull);
#else
    AscendC::Reg::Add(accAdd, acc, src2, pregFull);
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(out, accAdd, pregFull);
#endif
}

// dst = dst - a * b（960 用 FusedMulSubDst 单指令；950 用 Neg(a)+MulAddDst，a 取负与 master 一致）
__simd_callee__ inline void FusedMulSubDstReg(AscendC::Reg::RegTensor<float>& dst, AscendC::Reg::RegTensor<float>& a,
                                              AscendC::Reg::RegTensor<float>& b, AscendC::Reg::MaskReg& preg)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::FusedMulSubDst(dst, a, b, preg);
#else
    AscendC::Reg::Neg(a, a, preg);
    AscendC::Reg::MulAddDst(dst, a, b, preg);
#endif
}

// dst = src1 + 尾掩码内的 src2（960 用 Add<MERGING>；950 用 ShiftLefts(0) 零扩展后全量 Add）
__simd_callee__ inline void ShlMergeAddReg(AscendC::Reg::RegTensor<float>& dst, AscendC::Reg::RegTensor<float>& src1,
                                           AscendC::Reg::RegTensor<float>& src2, AscendC::Reg::MaskReg& pregTail,
                                           AscendC::Reg::MaskReg& pregFull)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(dst, src1, src2, pregTail);
#else
    AscendC::Reg::RegTensor<float> shlReg;
    AscendC::Reg::ShiftLefts((AscendC::Reg::RegTensor<uint32_t>&)shlReg, (AscendC::Reg::RegTensor<uint32_t>&)src2,
                             static_cast<int16_t>(0), pregTail);
    AscendC::Reg::Add(dst, src1, shlReg, pregFull);
#endif
}

// 尾块折叠归约（norm_common 版）：960 Add<MERGING> 折叠 xReg 后 ReduceSum；
// 950 ShiftLefts(0) 原地零扩展 xFoldReg、sumReg 全量累加后 ReduceSum
__simd_callee__ inline void ShlMergeAddReduceReg(AscendC::Reg::RegTensor<float>& reduceReg,
                                                 AscendC::Reg::RegTensor<float>& xReg,
                                                 AscendC::Reg::RegTensor<float>& xFoldReg,
                                                 AscendC::Reg::RegTensor<float>& sumReg,
                                                 AscendC::Reg::MaskReg& pregTail, AscendC::Reg::MaskReg& pregFull)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(xReg, xReg, xFoldReg, pregTail);
    AscendC::Reg::ReduceSum(reduceReg, xReg, pregTail);
#else
    AscendC::Reg::ShiftLefts((AscendC::Reg::RegTensor<uint32_t>&)xFoldReg, (AscendC::Reg::RegTensor<uint32_t>&)xFoldReg,
                             static_cast<int16_t>(0), pregTail);
    AscendC::Reg::Add(sumReg, xReg, xFoldReg, pregFull);
    AscendC::Reg::ReduceSum(reduceReg, sumReg, pregFull);
#endif
}

// dst = dst * mulSrc + addSrc（960 用 MulDstAdd 单指令；950 用 Mul+Add 两步，即原公共路径）
__simd_callee__ inline void MulDstAddFusedReg(AscendC::Reg::RegTensor<float>& dst,
                                              AscendC::Reg::RegTensor<float>& mulSrc,
                                              AscendC::Reg::RegTensor<float>& addSrc, AscendC::Reg::MaskReg& preg)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::MulDstAdd<float, AscendC::Reg::MaskMergeMode::ZEROING>(dst, mulSrc, addSrc, preg);
#else
    AscendC::Reg::Mul(dst, dst, mulSrc, preg);
    AscendC::Reg::Add(dst, dst, addSrc, preg);
#endif
}

// dst = dst + srcA * srcB（960 用 MulAddDst<ZEROING> 单指令；950 用 Mul+Add 两步）
__simd_callee__ inline void MulAddDstFusedReg(AscendC::Reg::RegTensor<float>& dst, AscendC::Reg::RegTensor<float>& srcA,
                                              AscendC::Reg::RegTensor<float>& srcB, AscendC::Reg::MaskReg& preg)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::MulAddDst<float, AscendC::Reg::MaskMergeMode::ZEROING>(dst, srcA, srcB, preg);
#else
    AscendC::Reg::RegTensor<float> tmpReg;
    AscendC::Reg::Mul(tmpReg, srcA, srcB, preg);
    AscendC::Reg::Add(dst, dst, tmpReg, preg);
#endif
}

// dst = dst + src * scale（scale 为寄存器；960 用 Axpy 单指令；950 用 Muls+Add 两步）
__simd_callee__ inline void AxpyFusedReg(AscendC::Reg::RegTensor<float>& dst, AscendC::Reg::RegTensor<float>& src,
                                         float scale, AscendC::Reg::MaskReg& preg)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::Axpy(dst, src, scale, preg);
#else
    AscendC::Reg::RegTensor<float> tmpReg;
    AscendC::Reg::Muls(tmpReg, src, scale, preg);
    AscendC::Reg::Add(dst, dst, tmpReg, preg);
#endif
}

template <bool NEED_MAX = true>
__simd_callee__ inline void ComputeRstdNewtonRaphsonRegCallee(RegTensor<float>& var, RegTensor<float>& rstd,
                                                              MaskReg& preg, float epsilon)
{
    static constexpr float POS_INF = 3.40282366920938E+38;
    static constexpr float SCALAR1 = -0.5;
    static constexpr float SCALAR2 = 1.5;
    static constexpr float SCALAR3 = 0.5;
    static constexpr float SCALAR0 = -99.99;

    RegTensor<float> r;
    RegTensor<float> y;
    RegTensor<float> s;
    RegTensor<float> t;
    RegTensor<float> one;
    RegTensor<float> scalar1;
    RegTensor<float> t1;
    RegTensor<float> t3;
    RegTensor<float> t4;
    RegTensor<float> scalarInf;
    RegTensor<float> scalarZero;
    MaskReg cmpRegZero;
    MaskReg cmpRegInf;

    Duplicate(scalarInf, POS_INF, preg);
    Duplicate(scalarZero, float(0.0), preg);
    Duplicate(one, float(1.0), preg);
    Duplicate(scalar1, SCALAR3, preg);
    Duplicate(t1, SCALAR2, preg);
    Duplicate(s, float(1.0), preg);

    Adds(var, var, epsilon, preg);
    if constexpr (NEED_MAX) {
        Maxs(var, var, SCALAR0, preg);
    }
    Div(r, one, var, preg);
    Sqrt(y, r, preg);
    Muls(t, var, SCALAR1, preg);
    Mul(t, t, y, preg);
    Mula(t1, t, y, preg);
    Mul(rstd, y, t1, preg);
    Muls(t3, var, float(-1.0), preg);
    Mula(s, t3, r, preg);
    Muls(t4, rstd, float(-1.0), preg);
    Mula(r, t4, rstd, preg);
    Mula(s, var, r, preg);
    Mul(s, s, rstd, preg);
    Mula(rstd, s, scalar1, preg);
    CompareScalar(cmpRegZero, var, POS_INF, preg);
    Select(rstd, scalarZero, rstd, cmpRegZero);
    CompareScalar(cmpRegInf, var, float(0.0), preg);
    Select(rstd, scalarInf, rstd, cmpRegInf);
}

/**
 * @brief VF body of ReduceSumRstd (reduce_common_regbase.h).
 *        dstLocal = reduceSum((x1+x2)^2); see the wrapper there for the full contract.
 */
template <typename U, bool HAS_XOUT = false, bool HAS_XOUT_FP32 = false, bool IS_RSTD = false>
__simd_vf__ inline void ReduceSumRstdVF(__local_mem__ U* x1MainAddr, __local_mem__ U* x1TailAddr,
                                        __local_mem__ U* x1MasterAddr, __local_mem__ U* x2MainAddr,
                                        __local_mem__ U* x2TailAddr, __local_mem__ U* x2MasterAddr,
                                        __local_mem__ U* xOutMainAddr, __local_mem__ U* xOutTailAddr,
                                        __local_mem__ U* xOutMasterAddr, __local_mem__ float* xOutFp32MainAddr,
                                        __local_mem__ float* xOutFp32TailAddr, __local_mem__ float* xOutFp32MasterAddr,
                                        __local_mem__ float* workAddr, __local_mem__ float* dstAddr, uint32_t dstOffset,
                                        uint32_t remainSreg, uint16_t remainRepeats, uint32_t masterSreg,
                                        uint16_t masterRepeats, uint32_t mergeSreg, uint16_t mergeRepeats,
                                        uint32_t meanSreg, float avgFactor, float epsilon)
{
    RegTensor<float> mainA, mainB, tailA, tailB, vSum, vDupReg;
    RegTensor<U> x1MainA, x1MainB, x1TailA, x1TailB;
    RegTensor<U> x2MainA, x2MainB, x2TailA, x2TailB;
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;

    for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
        pregLoop = UpdateMask<float>(remainSreg);
        uint16_t offset = i * 2 * V_LENGTH;
        // 1. Copy in reg
        LoadTwoCloseRegVF(x1MainA, x1MainB, x1MainAddr, offset);
        LoadTwoCloseRegVF(x1TailA, x1TailB, x1TailAddr, offset);
        LoadTwoCloseRegVF(x2MainA, x2MainB, x2MainAddr, offset);
        LoadTwoCloseRegVF(x2TailA, x2TailB, x2TailAddr, offset);
        // 2. Cast add
        CastAddVF(mainA, x1MainA, x2MainA, pregLoop);
        CastAddVF(tailA, x1TailA, x2TailA, pregLoop);
        CastAddVF(mainB, x1MainB, x2MainB, pregLoop);
        CastAddVF(tailB, x1TailB, x2TailB, pregLoop);
        if constexpr (HAS_XOUT) {
            CastStoreTwoCloseRegVF(xOutMainAddr, mainA, mainB, offset, pregLoop);
            CastStoreTwoCloseRegVF(xOutTailAddr, tailA, tailB, offset, pregLoop);
        }
        if constexpr (HAS_XOUT_FP32) {
            CastStoreTwoCloseRegVF(xOutFp32MainAddr, mainA, mainB, offset, pregLoop);
            CastStoreTwoCloseRegVF(xOutFp32TailAddr, tailA, tailB, offset, pregLoop);
        }
        // 3. Cal x^2
        Mul(mainA, mainA, mainA, pregLoop);
        Mul(tailA, tailA, tailA, pregLoop);
        Mul(mainB, mainB, mainB, pregLoop);
        Mul(tailB, tailB, tailB, pregLoop);
        Add(mainA, mainA, tailA, pregLoop);
        Add(mainB, mainB, tailB, pregLoop);
        Add(mainA, mainA, mainB, pregLoop);
        ReduceSum(vSum, mainA, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vSum, pregMerge);
    }
    for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
        uint16_t offset = i * 2 * V_LENGTH;
        pregLoop = UpdateMask<float>(masterSreg);
        // 1. Copy in reg
        LoadTwoCloseRegVF(x1MainA, x1MainB, x1MasterAddr, offset);
        LoadTwoCloseRegVF(x2MainA, x2MainB, x2MasterAddr, offset);
        // 2. Cast add
        CastAddVF(mainA, x1MainA, x2MainA, pregLoop);
        CastAddVF(mainB, x1MainB, x2MainB, pregLoop);
        if constexpr (HAS_XOUT) {
            CastStoreTwoCloseRegVF(xOutMasterAddr, mainA, mainB, offset, pregLoop);
        }
        if constexpr (HAS_XOUT_FP32) {
            CastStoreTwoCloseRegVF(xOutFp32MasterAddr, mainA, mainB, offset, pregLoop);
        }
        // 3. Cal x^2
        Mul(mainA, mainA, mainA, pregLoop);
        Mul(mainB, mainB, mainB, pregLoop);
        Add(mainA, mainA, mainB, pregLoop);
        ReduceSum(vSum, mainA, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + remainRepeats + i, vSum, pregMerge);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
        pregLoop = UpdateMask<float>(mergeSreg);
        uint16_t offset = i * 2 * V_LENGTH;
        LoadTwoCloseRegVF(mainA, mainB, workAddr, offset);
        Add(mainA, mainA, mainB, pregLoop);
        ReduceSum(vSum, mainA, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vSum, pregMerge);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    pregLoop = UpdateMask<float>(meanSreg);
    DataCopy(mainA, workAddr);
    ReduceSum(vSum, mainA, pregLoop);
    if constexpr (IS_RSTD) {
        Muls(vSum, vSum, avgFactor, pregMerge);
        Adds(vSum, vSum, epsilon, pregMerge);
        Sqrt(vSum, vSum, pregMerge);
        Duplicate(vDupReg, float(1.0), pregMerge);
        Div(vSum, vDupReg, vSum, pregMerge);
    }
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + dstOffset, vSum, pregMerge);
}

/**
 * @brief VF body of ReduceSumRstdMulti (reduce_common_regbase_part1.h).
 *        dstLocal = reduceSum((x1+x2)^2) over multiple rows; see the wrapper there for the
 *        full contract. Row-dependent pointers/rstdOffset are advanced locally per row.
 */
template <typename U, bool HAS_XOUT = false, bool HAS_XOUT_FP32 = false, bool IS_RSTD = false>
__simd_vf__ inline void ReduceSumRstdMultiVF(__local_mem__ U* x1MainAddr, __local_mem__ U* x1TailAddr,
                                             __local_mem__ U* x1MasterAddr, __local_mem__ U* x2MainAddr,
                                             __local_mem__ U* x2TailAddr, __local_mem__ U* x2MasterAddr,
                                             __local_mem__ U* xOutMainAddr, __local_mem__ U* xOutTailAddr,
                                             __local_mem__ U* xOutMasterAddr, __local_mem__ float* xOutFp32MainAddr,
                                             __local_mem__ float* xOutFp32TailAddr,
                                             __local_mem__ float* xOutFp32MasterAddr, __local_mem__ float* workAddr,
                                             __local_mem__ float* rstdAddr, uint32_t rstdOffset, uint32_t count,
                                             uint32_t remainTile, uint16_t remainRepeats, uint32_t masterTile,
                                             uint16_t masterRepeats, uint32_t mergeTile, uint16_t mergeRepeats,
                                             uint32_t meanTile, uint32_t repeatTimes, float avgFactor, float epsilon)
{
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();

    for (uint16_t row = 0; row < (uint16_t)repeatTimes; row++) {
        uint32_t remainSreg = remainTile;
        uint32_t masterSreg = masterTile;
        uint32_t mergeSreg = mergeTile;
        uint32_t meanSreg = meanTile;
        RegTensor<U> x1MainA, x1MainB, x1TailA, x1TailB;
        RegTensor<U> x2MainA, x2MainB, x2TailA, x2TailB;
        RegTensor<float> mainA, mainB, tailA, tailB, vSum, vDupReg, rstdReg;
        MaskReg pregLoop;

        for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
            pregLoop = UpdateMask<float>(remainSreg);
            uint16_t offset = i * 2 * V_LENGTH;
            // 1. Copy in reg
            LoadTwoCloseRegVF(x1MainA, x1MainB, x1MainAddr, offset);
            LoadTwoCloseRegVF(x1TailA, x1TailB, x1TailAddr, offset);
            LoadTwoCloseRegVF(x2MainA, x2MainB, x2MainAddr, offset);
            LoadTwoCloseRegVF(x2TailA, x2TailB, x2TailAddr, offset);
            // 2. Cast add
            CastAddVF(mainA, x1MainA, x2MainA, pregLoop);
            CastAddVF(tailA, x1TailA, x2TailA, pregLoop);
            CastAddVF(mainB, x1MainB, x2MainB, pregLoop);
            CastAddVF(tailB, x1TailB, x2TailB, pregLoop);
            if constexpr (HAS_XOUT) {
                CastStoreTwoCloseRegVF(xOutMainAddr, mainA, mainB, offset, pregLoop);
                CastStoreTwoCloseRegVF(xOutTailAddr, tailA, tailB, offset, pregLoop);
            }
            if constexpr (HAS_XOUT_FP32) {
                CastStoreTwoCloseRegVF(xOutFp32MainAddr, mainA, mainB, offset, pregLoop);
                CastStoreTwoCloseRegVF(xOutFp32TailAddr, tailA, tailB, offset, pregLoop);
            }
            // 3. Cal x^2
            Mul(mainA, mainA, mainA, pregLoop);
            Mul(tailA, tailA, tailA, pregLoop);
            Mul(mainB, mainB, mainB, pregLoop);
            Mul(tailB, tailB, tailB, pregLoop);
            Add(mainA, mainA, tailA, pregLoop);
            Add(mainB, mainB, tailB, pregLoop);
            Add(mainA, mainA, mainB, pregLoop);
            ReduceSum(vSum, mainA, pregLoop);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vSum, pregMerge);
        }
        for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
            pregLoop = UpdateMask<float>(masterSreg);
            uint16_t offset = i * 2 * V_LENGTH;
            // 1. Copy in reg
            LoadTwoCloseRegVF(x1MainA, x1MainB, x1MasterAddr, offset);
            LoadTwoCloseRegVF(x2MainA, x2MainB, x2MasterAddr, offset);
            // 2. Cast add
            CastAddVF(mainA, x1MainA, x2MainA, pregLoop);
            CastAddVF(mainB, x1MainB, x2MainB, pregLoop);
            if constexpr (HAS_XOUT) {
                CastStoreTwoCloseRegVF(xOutMasterAddr, mainA, mainB, offset, pregLoop);
            }
            if constexpr (HAS_XOUT_FP32) {
                CastStoreTwoCloseRegVF(xOutFp32MasterAddr, mainA, mainB, offset, pregLoop);
            }
            // 3. Cal x^2
            Mul(mainA, mainA, mainA, pregLoop);
            Mul(mainB, mainB, mainB, pregLoop);
            Add(mainA, mainA, mainB, pregLoop);
            ReduceSum(vSum, mainA, pregLoop);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + remainRepeats + i, vSum, pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
            pregLoop = UpdateMask<float>(mergeSreg);
            uint16_t offset = i * 2 * V_LENGTH;
            LoadTwoCloseRegVF(mainA, mainB, workAddr, offset);
            Add(mainA, mainA, mainB, pregLoop);
            ReduceSum(vSum, mainA, pregLoop);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vSum, pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        pregLoop = UpdateMask<float>(meanSreg);
        DataCopy(mainA, workAddr);
        ReduceSum(vSum, mainA, pregLoop);
        if constexpr (IS_RSTD) {
            Muls(vSum, vSum, avgFactor, pregMerge);
            Adds(vSum, vSum, epsilon, pregMerge);
            Sqrt(vSum, vSum, pregMerge);
            Duplicate(vDupReg, float(1.0), pregMerge);
            Div(rstdReg, vDupReg, vSum, pregMerge);
        }
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr + rstdOffset, rstdReg, pregMerge);

        rstdOffset++;
        x1MainAddr += int64_t(count);
        x1TailAddr += int64_t(count);
        x1MasterAddr += int64_t(count);
        x2MainAddr += int64_t(count);
        x2TailAddr += int64_t(count);
        x2MasterAddr += int64_t(count);
        if constexpr (HAS_XOUT) {
            xOutMainAddr += int64_t(count);
            xOutTailAddr += int64_t(count);
            xOutMasterAddr += int64_t(count);
        }
        if constexpr (HAS_XOUT_FP32) {
            xOutFp32MainAddr += int64_t(count);
            xOutFp32TailAddr += int64_t(count);
            xOutFp32MasterAddr += int64_t(count);
        }
    }
}

/**
 * @brief VF body of ComputeRstdNewtonRaphson (pointer overload, reduce_common_regbase_part1.h).
 *        See the wrapper there for the full contract.
 */
template <bool NEED_MAX = true, bool NEED_AVG_FACTOR = false>
__simd_vf__ inline void ComputeRstdNewtonRaphsonVF(__local_mem__ float* src, __local_mem__ float* dst,
                                                   uint32_t rowCount, uint16_t loopRows, uint32_t vectorLen,
                                                   float epsilon, float avgFactor)
{
    RegTensor<float> var;
    RegTensor<float> rstd;
    MaskReg pregLoop;

    uint32_t sreg = rowCount;
    for (uint16_t i = 0; i < loopRows; ++i) {
        pregLoop = UpdateMask<float>(sreg);
        DataCopy(var, src + i * vectorLen);
        if constexpr (NEED_AVG_FACTOR) {
            Muls(var, var, avgFactor, pregLoop);
        }
        ComputeRstdNewtonRaphsonRegCallee<NEED_MAX>(var, rstd, pregLoop, epsilon);
        DataCopy(dst + i * vectorLen, rstd, pregLoop);
    }
}

/**
 * @brief VF body of LevelMergeRstd (reduce_common_regbase_part1.h).
 *        See the wrapper there for the full contract.
 */
template <bool IS_RSTD>
__simd_vf__ inline void LevelMergeRstdVF(__local_mem__ float* src1Addr, __local_mem__ float* src2Addr,
                                         __local_mem__ float* src3Addr, __local_mem__ float* src4Addr,
                                         __local_mem__ float* dstAddr, uint64_t offset, uint32_t sreg,
                                         uint16_t repeatTimes, float avgFactor, float epsilon)
{
    RegTensor<float> vRegA, vRegB, vRegC, vRegD, dstReg, vSum, vDupReg;
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        pregLoop = UpdateMask<float>(sreg);
        DataCopy(vRegA, src1Addr + i * V_LENGTH);
        DataCopy(vRegB, src2Addr + i * V_LENGTH);
        DataCopy(vRegC, src3Addr + i * V_LENGTH);
        DataCopy(vRegD, src4Addr + i * V_LENGTH);
        Add(vRegA, vRegA, vRegB, pregLoop);
        Add(vRegC, vRegC, vRegD, pregLoop);
        Add(dstReg, vRegA, vRegC, pregLoop);
        ReduceSum(vSum, dstReg, pregLoop);
        if constexpr (IS_RSTD) {
            Muls(vSum, vSum, avgFactor, pregMerge);
            Adds(vSum, vSum, epsilon, pregMerge);
            Sqrt(vSum, vSum, pregMerge);
            Duplicate(vDupReg, float(1.0), pregMerge);
            Div(vSum, vDupReg, vSum, pregMerge);
        }
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + offset, vSum, pregMerge);
    }
}

/**
 * @brief __simd_callee__ variant of LoadRegForDtype (reduce_common_regbase_part2.h),
 *        whose __aicore__ original is kept for the non-VF callers in dependent operators.
 */
template <typename T, LoadDist FLOAT_LOAD_DIST = LoadDist::DIST_NORM,
          LoadDist NON_FLOAT_LOAD_DIST = LoadDist::DIST_UNPACK_B16>
__simd_callee__ inline void LoadRegForDtypeCallee(__local_mem__ T* src, RegTensor<float>& dst, MaskReg& preg,
                                                  uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy<float, FLOAT_LOAD_DIST>(dst, src + offset);
    } else {
        RegTensor<T> srcReg;
        DataCopy<T, NON_FLOAT_LOAD_DIST>(srcReg, src + offset);
        Cast<float, T, castTraitB162B32>(dst, srcReg, preg);
    }
}

/**
 * @brief __simd_callee__ variant of StoreRegForDtype (reduce_common_regbase_part2.h),
 *        whose __aicore__ original is kept for the non-VF callers in dependent operators.
 */
template <typename T, StoreDist FLOAT_STORE_DIST = StoreDist::DIST_NORM,
          StoreDist NON_FLOAT_STORE_DIST = StoreDist::DIST_PACK_B32>
__simd_callee__ inline void StoreRegForDtypeCallee(__local_mem__ T* dst, RegTensor<float>& src, MaskReg& preg,
                                                   uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy<T, FLOAT_STORE_DIST>(dst + offset, src, preg);
    } else {
        RegTensor<T> dstReg;
        Cast<T, float, castTraitB322B16>(dstReg, src, preg);
        DataCopy<T, NON_FLOAT_STORE_DIST>(dst + offset, dstReg, preg);
    }
}

/**
 * @brief __simd_callee__ variant of LoadCastRegVF (reduce_common_regbase.h),
 *        whose __aicore__ original is kept for the non-VF callers in dependent operators.
 */
template <typename T>
__simd_callee__ inline void LoadCastRegVFCallee(RegTensor<float>& dstTensor, __local_mem__ T* srcAddr, uint16_t offset,
                                                MaskReg& pregLoop)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(dstTensor, srcAddr + offset * V_LENGTH);
    } else {
        RegTensor<T> loadTmp;
        DataCopy<T, LoadDist::DIST_UNPACK_B16>(loadTmp, srcAddr + offset * V_LENGTH);
        Cast<float, T, castTraitB162B32>(dstTensor, loadTmp, pregLoop);
    }
}

namespace NormCommonRegbase {

/**
 * @brief VF body of CalculateSquareReduceSumLessThanVL (reduce_common_regbase_part2.h).
 */
template <typename T>
__simd_vf__ inline void CalculateSquareReduceSumLessThanVLVF(__local_mem__ T* xPtr, __local_mem__ float* dstPtr,
                                                             uint16_t rows, uint32_t rowStride, uint32_t reduceNum)
{
    RegTensor<float> xReg;
    RegTensor<float> sumReg;
    MaskReg pregLoop = UpdateMask<float>(reduceNum);
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    for (uint16_t i = 0; i < rows; ++i) {
        LoadRegForDtypeCallee<T>(xPtr, xReg, pregLoop, static_cast<uint32_t>(i) * rowStride);
        Mul(xReg, xReg, xReg, pregLoop);
        ReduceSum(sumReg, xReg, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr + i, sumReg, pregOne);
    }
}

/**
 * @brief VF body of CalculateSquareReduceSumLessThanTwoVL (reduce_common_regbase_part2.h);
 *        tailLen is precomputed by the caller.
 */
template <typename T>
__simd_vf__ inline void CalculateSquareReduceSumLessThanTwoVLVF(__local_mem__ T* xPtr, __local_mem__ float* dstPtr,
                                                                uint16_t rows, uint32_t rowStride, uint32_t tailLen)
{
    RegTensor<float> xReg;
    RegTensor<float> xFoldReg;
    RegTensor<float> sumReg;
    RegTensor<float> reduceReg;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregTail = UpdateMask<float>(tailLen);
    for (uint16_t i = 0; i < rows; ++i) {
        uint32_t baseOffset = static_cast<uint32_t>(i) * rowStride;
        LoadRegForDtypeCallee<T>(xPtr, xReg, pregFull, baseOffset);
        LoadRegForDtypeCallee<T>(xPtr + V_LENGTH, xFoldReg, pregTail, baseOffset);
        Mul(xReg, xReg, xReg, pregFull);
        Mul(xFoldReg, xFoldReg, xFoldReg, pregTail);
        ShiftLefts((RegTensor<uint32_t>&)xFoldReg, (RegTensor<uint32_t>&)xFoldReg, static_cast<int16_t>(0), pregTail);
        Add(sumReg, xReg, xFoldReg, pregFull);
        ReduceSum(reduceReg, sumReg, pregFull);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr + i, reduceReg, pregOne);
    }
}

/**
 * @brief VF body of CalculateSquareReduceSumCommon (reduce_common_regbase_part2.h).
 *        See the wrapper there for the full contract; tail / tailCeilLoops /
 *        firstFlodWithOutAddLoops / lastNum are precomputed by the wrapper.
 */
template <typename T, int32_t LAST_LOOP_NUMS>
__simd_vf__ inline void CalculateSquareReduceSumCommonVF(__local_mem__ T* xPtr, __local_mem__ float* dstPtr,
                                                         __local_mem__ float* tmpPtr, uint16_t rows, uint32_t rowStride,
                                                         uint32_t foldPoint, uint32_t tmpStride, uint32_t tail,
                                                         uint16_t tailCeilLoops, uint16_t firstFlodWithOutAddLoops,
                                                         uint32_t lastNum)
{
    RegTensor<float> xReg;
    RegTensor<float> xFoldReg;
    RegTensor<float> sumReg;
    RegTensor<float> reduceReg;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;

    for (uint16_t i = 0; i < rows; ++i) {
        uint32_t baseOffset = static_cast<uint32_t>(i) * rowStride;
        uint32_t tmpOffset = static_cast<uint32_t>(i) * tmpStride;
        uint32_t sregTail = tail;
        for (uint16_t j = 0; j < tailCeilLoops; ++j) {
            pregLoop = UpdateMask<float>(sregTail);
            uint32_t offset = static_cast<uint32_t>(j) * V_LENGTH + baseOffset;
            LoadRegForDtypeCallee<T>(xPtr, xReg, pregFull, offset);
            Mul(xReg, xReg, xReg, pregFull);
            LoadRegForDtypeCallee<T>(xPtr + foldPoint, xFoldReg, pregFull, offset);
            Mul(xFoldReg, xFoldReg, xFoldReg, pregLoop);
            Add(sumReg, xReg, xFoldReg, pregFull);
            ReduceSum(reduceReg, sumReg, pregFull);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpPtr + tmpOffset + j, reduceReg, pregOne);
        }
        for (uint16_t j = 0; j < firstFlodWithOutAddLoops; ++j) {
            uint32_t offset = static_cast<uint32_t>(tailCeilLoops + j) * V_LENGTH + baseOffset;
            LoadRegForDtypeCallee<T>(xPtr, xReg, pregFull, offset);
            Mul(xReg, xReg, xReg, pregFull);
            ReduceSum(reduceReg, xReg, pregFull);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpPtr + tmpOffset + tailCeilLoops + j, reduceReg,
                                                               pregOne);
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    if constexpr (LAST_LOOP_NUMS == 1) {
        MaskReg pregLast = UpdateMask<float>(lastNum);
        for (uint16_t i = 0; i < rows; ++i) {
            DataCopy(xReg, tmpPtr + static_cast<uint32_t>(i) * tmpStride);
            ReduceSum(reduceReg, xReg, pregLast);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr + i, reduceReg, pregOne);
        }
    } else if constexpr (LAST_LOOP_NUMS == DICHOTOMY_ADD_COEFF) {
        lastNum -= V_LENGTH;
        MaskReg pregLast = UpdateMask<float>(lastNum);
        for (uint16_t i = 0; i < rows; ++i) {
            uint32_t tmpOffset = static_cast<uint32_t>(i) * tmpStride;
            DataCopy(xReg, tmpPtr + tmpOffset);
            DataCopy(xFoldReg, tmpPtr + tmpOffset + V_LENGTH);
            ShlMergeAddReduceReg(reduceReg, xReg, xFoldReg, sumReg, pregLast, pregFull);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr + i, reduceReg, pregOne);
        }
    }
}

/**
 * @brief VF body of CalculateReduceSumLessThanVL (reduce_common_regbase_part2.h).
 */
__simd_vf__ inline void CalculateReduceSumLessThanVLVF(__local_mem__ float* xPtr, __local_mem__ float* dstPtr,
                                                       uint32_t reduceNum)
{
    RegTensor<float> xReg;
    RegTensor<float> sumReg;
    MaskReg pregLoop = UpdateMask<float>(reduceNum);
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    DataCopy<float, LoadDist::DIST_NORM>(xReg, xPtr);
    ReduceSum(sumReg, xReg, pregLoop);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr, sumReg, pregOne);
}

/**
 * @brief VF body of CalculateReduceSumLessThanTwoVL (reduce_common_regbase_part2.h);
 *        tailLen is precomputed by the caller.
 */
__simd_vf__ inline void CalculateReduceSumLessThanTwoVLVF(__local_mem__ float* xPtr, __local_mem__ float* dstPtr,
                                                          uint32_t tailLen)
{
    RegTensor<float> xReg;
    RegTensor<float> xFoldReg;
    RegTensor<float> sumReg;
    RegTensor<float> reduceReg;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregTail = UpdateMask<float>(tailLen);
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    DataCopy<float, LoadDist::DIST_NORM>(xReg, xPtr);
    DataCopy<float, LoadDist::DIST_NORM>(xFoldReg, xPtr + V_LENGTH);
    ShiftLefts((RegTensor<uint32_t>&)xFoldReg, (RegTensor<uint32_t>&)xFoldReg, static_cast<int16_t>(0), pregTail);
    Add(sumReg, xReg, xFoldReg, pregFull);
    ReduceSum(reduceReg, sumReg, pregFull);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr, reduceReg, pregOne);
}

/**
 * @brief VF body of CalculateReduceSumCommon (reduce_common_regbase_part2.h).
 *        See the wrapper there for the full contract; foldLoops / lastNum / tail /
 *        tailCeilLoops / tailFullLoops are precomputed by the wrapper.
 */
template <int32_t LAST_LOOP_NUMS>
__simd_vf__ inline void CalculateReduceSumCommonVF(__local_mem__ float* xPtr, __local_mem__ float* dstPtr,
                                                   __local_mem__ float* tmpPtr, uint32_t foldPoint, uint16_t foldLoops,
                                                   uint32_t tail, uint16_t tailCeilLoops, uint16_t tailFullLoops,
                                                   uint32_t lastNum)
{
    RegTensor<float> xReg;
    RegTensor<float> xFoldReg;
    RegTensor<float> sumReg;
    RegTensor<float> reduceReg;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;

    for (uint16_t r = 0; r < tailFullLoops; ++r) {
        uint32_t offset = static_cast<uint32_t>(r) * V_LENGTH;
        DataCopy<float, LoadDist::DIST_NORM>(xReg, xPtr + offset);
        DataCopy<float, LoadDist::DIST_NORM>(xFoldReg, xPtr + foldPoint + offset);
        Add(sumReg, xReg, xFoldReg, pregFull);
        ReduceSum(reduceReg, sumReg, pregFull);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpPtr + r, reduceReg, pregOne);
    }
    uint32_t tailRemain = tail - static_cast<uint32_t>(tailFullLoops) * V_LENGTH;
    if (tailRemain != 0) {
        pregLoop = UpdateMask<float>(tailRemain);
        uint32_t offset = static_cast<uint32_t>(tailFullLoops) * V_LENGTH;
        DataCopy<float, LoadDist::DIST_NORM>(xReg, xPtr + offset);
        DataCopy<float, LoadDist::DIST_NORM>(xFoldReg, xPtr + foldPoint + offset);
        ShiftLefts((RegTensor<uint32_t>&)xFoldReg, (RegTensor<uint32_t>&)xFoldReg, static_cast<int16_t>(0), pregLoop);
        Add(sumReg, xReg, xFoldReg, pregFull);
        ReduceSum(reduceReg, sumReg, pregFull);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpPtr + tailFullLoops, reduceReg, pregOne);
    }
    // Fix the original local implementations' fixed-offset bug in the remaining reduce blocks.
    for (uint16_t r = 0; r < static_cast<uint16_t>(foldLoops - tailCeilLoops); ++r) {
        uint32_t offset = static_cast<uint32_t>(tailCeilLoops + r);
        DataCopy<float, LoadDist::DIST_NORM>(xReg, xPtr + offset * V_LENGTH);
        ReduceSum(reduceReg, xReg, pregFull);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpPtr + offset, reduceReg, pregOne);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    if constexpr (LAST_LOOP_NUMS == 1) {
        MaskReg pregLast = UpdateMask<float>(lastNum);
        DataCopy<float, LoadDist::DIST_NORM>(xReg, tmpPtr);
        ReduceSum(reduceReg, xReg, pregLast);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr, reduceReg, pregOne);
    } else if constexpr (LAST_LOOP_NUMS == DICHOTOMY_ADD_COEFF) {
        lastNum -= V_LENGTH;
        MaskReg pregLast = UpdateMask<float>(lastNum);
        DataCopy<float, LoadDist::DIST_NORM>(xReg, tmpPtr);
        DataCopy<float, LoadDist::DIST_NORM>(xFoldReg, tmpPtr + V_LENGTH);
        ShiftLefts((RegTensor<uint32_t>&)xFoldReg, (RegTensor<uint32_t>&)xFoldReg, static_cast<int16_t>(0), pregLast);
        Add(sumReg, xReg, xFoldReg, pregFull);
        ReduceSum(reduceReg, sumReg, pregFull);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr, reduceReg, pregOne);
    }
}

} // namespace NormCommonRegbase
