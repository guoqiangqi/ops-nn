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

/**
 * @brief VF body of ReduceSumRstdMulti (reduce_common_regbase_part1.h).
 *        dstLocal = reduceSum((x1+x2)^2) over multiple rows; see the wrapper there for the
 *        full contract. Row-dependent pointers/rstdOffset are advanced locally per row.
 */

/**
 * @brief VF body of ComputeRstdNewtonRaphson (pointer overload, reduce_common_regbase_part1.h).
 *        See the wrapper there for the full contract.
 */

/**
 * @brief VF body of LevelMergeRstd (reduce_common_regbase_part1.h).
 *        See the wrapper there for the full contract.
 */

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
 * @brief AddrReg-addressing variant of LoadRegForDtypeCallee (offset generated via CreateAddrReg<T>);
 *        dtype branches identical to the offset version above.
 */
template <typename T, LoadDist FLOAT_LOAD_DIST = LoadDist::DIST_NORM,
          LoadDist NON_FLOAT_LOAD_DIST = LoadDist::DIST_UNPACK_B16>
__simd_callee__ inline void LoadRegForDtypeAddrRegCallee(__local_mem__ T* src, RegTensor<float>& dst, MaskReg& preg,
                                                         AscendC::Reg::AddrReg& offset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy<float, FLOAT_LOAD_DIST>(dst, src, offset);
    } else {
        RegTensor<T> srcReg;
        DataCopy<T, NON_FLOAT_LOAD_DIST>(srcReg, src, offset);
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
 * @brief AddrReg-addressing variant of StoreRegForDtypeCallee (offset generated via CreateAddrReg<T>);
 *        dtype branches identical to the offset version above.
 */
template <typename T, StoreDist FLOAT_STORE_DIST = StoreDist::DIST_NORM,
          StoreDist NON_FLOAT_STORE_DIST = StoreDist::DIST_PACK_B32>
__simd_callee__ inline void StoreRegForDtypeAddrRegCallee(__local_mem__ T* dst, RegTensor<float>& src, MaskReg& preg,
                                                          AscendC::Reg::AddrReg& offset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy<T, FLOAT_STORE_DIST>(dst, src, offset, preg);
    } else {
        RegTensor<T> dstReg;
        Cast<T, float, castTraitB322B16>(dstReg, src, preg);
        DataCopy<T, NON_FLOAT_STORE_DIST>(dst, dstReg, offset, preg);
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

/**
 * @brief AddrReg-addressing variant of LoadCastRegVFCallee (offset generated via CreateAddrReg<T>,
 *        already scaled by V_LENGTH at the call site); dtype branches identical to the offset version above.
 */
template <typename T>
__simd_callee__ inline void LoadCastRegVFAddrRegCallee(RegTensor<float>& dstTensor, __local_mem__ T* srcAddr,
                                                       AscendC::Reg::AddrReg& offset, MaskReg& pregLoop)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(dstTensor, srcAddr, offset);
    } else {
        RegTensor<T> loadTmp;
        DataCopy<T, LoadDist::DIST_UNPACK_B16>(loadTmp, srcAddr, offset);
        Cast<float, T, castTraitB162B32>(dstTensor, loadTmp, pregLoop);
    }
}

namespace NormCommonRegbase {

/**
 * @brief VF body of CalculateSquareReduceSumLessThanVL (reduce_common_regbase_part2.h).
 */

/**
 * @brief VF body of CalculateSquareReduceSumLessThanTwoVL (reduce_common_regbase_part2.h);
 *        tailLen is precomputed by the caller.
 */

/**
 * @brief VF body of CalculateSquareReduceSumCommon (reduce_common_regbase_part2.h).
 *        See the wrapper there for the full contract; tail / tailCeilLoops /
 *        firstFlodWithOutAddLoops / lastNum are precomputed by the wrapper.
 */

/**
 * @brief VF body of CalculateReduceSumLessThanVL (reduce_common_regbase_part2.h).
 */

/**
 * @brief VF body of CalculateReduceSumLessThanTwoVL (reduce_common_regbase_part2.h);
 *        tailLen is precomputed by the caller.
 */

/**
 * @brief VF body of CalculateReduceSumCommon (reduce_common_regbase_part2.h).
 *        See the wrapper there for the full contract; foldLoops / lastNum / tail /
 *        tailCeilLoops / tailFullLoops are precomputed by the wrapper.
 */

} // namespace NormCommonRegbase
