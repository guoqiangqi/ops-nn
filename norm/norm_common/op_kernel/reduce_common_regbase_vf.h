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
// Ascend960/950 架构融合指令辅助（__simd_callee__，VF 体内调用）
// #if 分支内容与各算子 master 侧原内联 SIMD 块逐字一致；950 路径语义零变化

// dst = src0 + src1（尾掩码场景 960 用 Add<MERGING> 直写，950 用 ZEROING+Move 两步）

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
__simd_callee__ inline void LoadRegForDtypeCallee(__ubuf__ T* src, RegTensor<float>& dst, MaskReg& preg,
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
__simd_callee__ inline void LoadRegForDtypeAddrRegCallee(__ubuf__ T* src, RegTensor<float>& dst, MaskReg& preg,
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
__simd_callee__ inline void StoreRegForDtypeCallee(__ubuf__ T* dst, RegTensor<float>& src, MaskReg& preg,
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
__simd_callee__ inline void StoreRegForDtypeAddrRegCallee(__ubuf__ T* dst, RegTensor<float>& src, MaskReg& preg,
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
__simd_callee__ inline void LoadCastRegVFCallee(RegTensor<float>& dstTensor, __ubuf__ T* srcAddr, uint16_t offset,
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
__simd_callee__ inline void LoadCastRegVFAddrRegCallee(RegTensor<float>& dstTensor, __ubuf__ T* srcAddr,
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
using AscendC::Reg::Cast;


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
