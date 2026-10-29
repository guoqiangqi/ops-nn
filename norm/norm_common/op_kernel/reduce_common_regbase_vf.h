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
// ===== 方案甲资产（A/B/E 类，自 part1/part2/主文件迁移；原文件已回退 master 冻结版）=====

template <bool NEED_MAX = true, bool NEED_AVG_FACTOR = false>
__simd_vf__ inline void ComputeRstdNewtonRaphsonVF(__ubuf__ float* src, __ubuf__ float* dst, uint32_t rowCount,
                                                   uint16_t loopRows, uint32_t vectorLen, float epsilon,
                                                   float avgFactor)
{
    RegTensor<float> var;
    RegTensor<float> rstd;
    MaskReg pregLoop;

    uint32_t sreg = rowCount;
    for (uint16_t i = 0; i < loopRows; ++i) {
        pregLoop = UpdateMask<float>(sreg);
        AscendC::Reg::AddrReg rowOff = AscendC::Reg::CreateAddrReg<float>(i, vectorLen);
        DataCopy(var, src, rowOff);
        if constexpr (NEED_AVG_FACTOR) {
            Muls(var, var, avgFactor, pregLoop);
        }
        ComputeRstdNewtonRaphsonRegCallee<NEED_MAX>(var, rstd, pregLoop, epsilon);
        DataCopy(dst, rstd, rowOff, pregLoop);
    }
}

template <bool NEED_MAX = true, bool NEED_AVG_FACTOR = false>
__aicore__ inline void ComputeRstdNewtonRaphson(__ubuf__ float* src, __ubuf__ float* dst, uint32_t rowCount,
                                                float epsilon, float avgFactor = 1.0f, uint32_t vectorLen = V_LENGTH)
{
    uint16_t loopRows = static_cast<uint16_t>((rowCount + vectorLen - 1) / vectorLen);
    asc_vf_call<ComputeRstdNewtonRaphsonVF<NEED_MAX, NEED_AVG_FACTOR>>(src, dst, rowCount, loopRows, vectorLen, epsilon,
                                                                       avgFactor);
}

template <bool NEED_MAX = true, bool NEED_AVG_FACTOR = false>
__aicore__ inline void ComputeRstdNewtonRaphson(LocalTensor<float> srcLocal, LocalTensor<float> dstLocal,
                                                uint32_t rowCount, float epsilon, float avgFactor = 1.0f,
                                                uint32_t vectorLen = V_LENGTH)
{
    __ubuf__ float* src = (__ubuf__ float*)srcLocal.GetPhyAddr();
    __ubuf__ float* dst = (__ubuf__ float*)dstLocal.GetPhyAddr();
    ComputeRstdNewtonRaphson<NEED_MAX, NEED_AVG_FACTOR>(src, dst, rowCount, epsilon, avgFactor, vectorLen);
}

template <bool IS_RSTD>
__simd_vf__ inline void LevelMergeRstdVF(__ubuf__ float* src1Addr, __ubuf__ float* src2Addr, __ubuf__ float* src3Addr,
                                         __ubuf__ float* src4Addr, __ubuf__ float* dstAddr, uint64_t offset,
                                         uint32_t sreg, uint16_t repeatTimes, float avgFactor, float epsilon)
{
    RegTensor<float> vRegA, vRegB, vRegC, vRegD, dstReg, vSum, vDupReg;
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;
    __ubuf__ float* dstBase = dstAddr + offset;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        pregLoop = UpdateMask<float>(sreg);
        AscendC::Reg::AddrReg rowOff = AscendC::Reg::CreateAddrReg<float>(i, V_LENGTH);
        DataCopy(vRegA, src1Addr, rowOff);
        DataCopy(vRegB, src2Addr, rowOff);
        DataCopy(vRegC, src3Addr, rowOff);
        DataCopy(vRegD, src4Addr, rowOff);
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
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstBase, vSum, pregMerge);
    }
}

template <bool IS_RSTD>
__aicore__ inline void LevelMergeRstd(LocalTensor<float>& dstLocal, LocalTensor<float> srcLocal, uint64_t offset,
                                      uint32_t count, float avgFactor = 1.0f, float epsilon = 0.0f)
{
    uint64_t calCount = count / 4; // Div 4 for VF parallel execution.
    uint32_t sreg = (uint32_t)(calCount);
    uint16_t repeatTimes = CeilDivision(calCount, V_LENGTH);
    uint32_t meanTile = repeatTimes;

    __ubuf__ float* src1Addr = (__ubuf__ float*)srcLocal.GetPhyAddr() + 0 * calCount;
    __ubuf__ float* src2Addr = (__ubuf__ float*)srcLocal.GetPhyAddr() + 1 * calCount;
    __ubuf__ float* src3Addr = (__ubuf__ float*)srcLocal.GetPhyAddr() + 2 * calCount;
    __ubuf__ float* src4Addr = (__ubuf__ float*)srcLocal.GetPhyAddr() + 3 * calCount;
    __ubuf__ float* dstAddr = (__ubuf__ float*)dstLocal.GetPhyAddr();

    asc_vf_call<LevelMergeRstdVF<IS_RSTD>>(src1Addr, src2Addr, src3Addr, src4Addr, dstAddr, offset, sreg, repeatTimes,
                                           avgFactor, epsilon);
}

template <typename U, bool HAS_XOUT = false, bool HAS_XOUT_FP32 = false, bool IS_RSTD = false>
__simd_vf__ inline void ReduceSumRstdMultiVF(
    __ubuf__ U* x1MainAddr, __ubuf__ U* x1TailAddr, __ubuf__ U* x1MasterAddr, __ubuf__ U* x2MainAddr,
    __ubuf__ U* x2TailAddr, __ubuf__ U* x2MasterAddr, __ubuf__ U* xOutMainAddr, __ubuf__ U* xOutTailAddr,
    __ubuf__ U* xOutMasterAddr, __ubuf__ float* xOutFp32MainAddr, __ubuf__ float* xOutFp32TailAddr,
    __ubuf__ float* xOutFp32MasterAddr, __ubuf__ float* workAddr, __ubuf__ float* rstdAddr, uint32_t rstdOffset,
    uint32_t count, uint32_t remainTile, uint16_t remainRepeats, uint32_t masterTile, uint16_t masterRepeats,
    uint32_t mergeTile, uint16_t mergeRepeats, uint32_t meanTile, uint32_t repeatTimes, float avgFactor, float epsilon)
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
            AscendC::Reg::AddrReg pairOff = AscendC::Reg::CreateAddrReg<U>(i, static_cast<uint32_t>(2) * V_LENGTH);
            // 1. Copy in reg
            LoadTwoCloseRegAddrRegVF(x1MainA, x1MainB, x1MainAddr, pairOff);
            LoadTwoCloseRegAddrRegVF(x1TailA, x1TailB, x1TailAddr, pairOff);
            LoadTwoCloseRegAddrRegVF(x2MainA, x2MainB, x2MainAddr, pairOff);
            LoadTwoCloseRegAddrRegVF(x2TailA, x2TailB, x2TailAddr, pairOff);
            // 2. Cast add
            CastAddVF(mainA, x1MainA, x2MainA, pregLoop);
            CastAddVF(tailA, x1TailA, x2TailA, pregLoop);
            CastAddVF(mainB, x1MainB, x2MainB, pregLoop);
            CastAddVF(tailB, x1TailB, x2TailB, pregLoop);
            if constexpr (HAS_XOUT) {
                CastStoreTwoCloseRegAddrRegVF(xOutMainAddr, mainA, mainB, pairOff, pregLoop);
                CastStoreTwoCloseRegAddrRegVF(xOutTailAddr, tailA, tailB, pairOff, pregLoop);
            }
            if constexpr (HAS_XOUT_FP32) {
                CastStoreTwoCloseRegAddrRegVF(xOutFp32MainAddr, mainA, mainB, pairOff, pregLoop);
                CastStoreTwoCloseRegAddrRegVF(xOutFp32TailAddr, tailA, tailB, pairOff, pregLoop);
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
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr, vSum, AscendC::Reg::CreateAddrReg<float>(i, 1),
                                                               pregMerge);
        }
        for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
            pregLoop = UpdateMask<float>(masterSreg);
            AscendC::Reg::AddrReg pairOff = AscendC::Reg::CreateAddrReg<U>(i, static_cast<uint32_t>(2) * V_LENGTH);
            // 1. Copy in reg
            LoadTwoCloseRegAddrRegVF(x1MainA, x1MainB, x1MasterAddr, pairOff);
            LoadTwoCloseRegAddrRegVF(x2MainA, x2MainB, x2MasterAddr, pairOff);
            // 2. Cast add
            CastAddVF(mainA, x1MainA, x2MainA, pregLoop);
            CastAddVF(mainB, x1MainB, x2MainB, pregLoop);
            if constexpr (HAS_XOUT) {
                CastStoreTwoCloseRegAddrRegVF(xOutMasterAddr, mainA, mainB, pairOff, pregLoop);
            }
            if constexpr (HAS_XOUT_FP32) {
                CastStoreTwoCloseRegAddrRegVF(xOutFp32MasterAddr, mainA, mainB, pairOff, pregLoop);
            }
            // 3. Cal x^2
            Mul(mainA, mainA, mainA, pregLoop);
            Mul(mainB, mainB, mainB, pregLoop);
            Add(mainA, mainA, mainB, pregLoop);
            ReduceSum(vSum, mainA, pregLoop);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + remainRepeats, vSum,
                                                               AscendC::Reg::CreateAddrReg<float>(i, 1), pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
            pregLoop = UpdateMask<float>(mergeSreg);
            AscendC::Reg::AddrReg mergeOff = AscendC::Reg::CreateAddrReg<float>(i, static_cast<uint32_t>(2) * V_LENGTH);
            LoadTwoCloseRegAddrRegVF(mainA, mainB, workAddr, mergeOff);
            Add(mainA, mainA, mainB, pregLoop);
            ReduceSum(vSum, mainA, pregLoop);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr, vSum, AscendC::Reg::CreateAddrReg<float>(i, 1),
                                                               pregMerge);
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

template <typename U, bool HAS_XOUT = false, bool HAS_XOUT_FP32 = false, bool IS_RSTD = false>
__aicore__ inline void ReduceSumRstdMulti(LocalTensor<float>& rstdLocal, LocalTensor<U>& xOutLocal,
                                          LocalTensor<float>& xOutFp32Local, LocalTensor<U>& x1Local,
                                          LocalTensor<U>& x2Local, LocalTensor<float>& workLocal,
                                          uint32_t rstdOffsetStart, uint32_t count, uint32_t powerSplit,
                                          uint32_t repeatTimes, float avgFactor = 1.0f, float epsilon = 0.0f)
{
    uint32_t rstdOffset = rstdOffsetStart;
    uint32_t remainTile = count - powerSplit;
    uint16_t remainRepeats = remainTile / (2 * V_LENGTH);

    uint32_t masterTile = powerSplit - remainTile;
    uint16_t masterRepeats = masterTile / (2 * V_LENGTH);

    uint32_t mergeTile = powerSplit / (2 * V_LENGTH);
    uint16_t mergeRepeats = mergeTile / (2 * V_LENGTH);

    uint32_t meanTile = mergeRepeats == 0 ? mergeTile : mergeRepeats;

    __ubuf__ U* x1MainAddr = (__ubuf__ U*)x1Local.GetPhyAddr();
    __ubuf__ U* x1TailAddr = (__ubuf__ U*)x1Local.GetPhyAddr() + int64_t(powerSplit);
    __ubuf__ U* x1MasterAddr = (__ubuf__ U*)x1Local.GetPhyAddr() + int64_t(remainTile);
    __ubuf__ U* x2MainAddr = (__ubuf__ U*)x2Local.GetPhyAddr();
    __ubuf__ U* x2TailAddr = (__ubuf__ U*)x2Local.GetPhyAddr() + int64_t(powerSplit);
    __ubuf__ U* x2MasterAddr = (__ubuf__ U*)x2Local.GetPhyAddr() + int64_t(remainTile);
    __ubuf__ U *xOutMainAddr = nullptr, *xOutTailAddr = nullptr, *xOutMasterAddr = nullptr;
    if constexpr (HAS_XOUT) {
        xOutMainAddr = (__ubuf__ U*)xOutLocal.GetPhyAddr();
        xOutTailAddr = (__ubuf__ U*)xOutLocal.GetPhyAddr() + int64_t(powerSplit);
        xOutMasterAddr = (__ubuf__ U*)xOutLocal.GetPhyAddr() + int64_t(remainTile);
    }
    __ubuf__ float *xOutFp32MainAddr = nullptr, *xOutFp32TailAddr = nullptr, *xOutFp32MasterAddr = nullptr;
    if constexpr (HAS_XOUT_FP32) {
        xOutFp32MainAddr = (__ubuf__ float*)xOutFp32Local.GetPhyAddr();
        xOutFp32TailAddr = (__ubuf__ float*)xOutFp32Local.GetPhyAddr() + int64_t(powerSplit);
        xOutFp32MasterAddr = (__ubuf__ float*)xOutFp32Local.GetPhyAddr() + int64_t(remainTile);
    }
    __ubuf__ float* workAddr = (__ubuf__ float*)workLocal.GetPhyAddr();
    __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();

    asc_vf_call<ReduceSumRstdMultiVF<U, HAS_XOUT, HAS_XOUT_FP32, IS_RSTD>>(
        x1MainAddr, x1TailAddr, x1MasterAddr, x2MainAddr, x2TailAddr, x2MasterAddr, xOutMainAddr, xOutTailAddr,
        xOutMasterAddr, xOutFp32MainAddr, xOutFp32TailAddr, xOutFp32MasterAddr, workAddr, rstdAddr, rstdOffset, count,
        remainTile, remainRepeats, masterTile, masterRepeats, mergeTile, mergeRepeats, meanTile, repeatTimes, avgFactor,
        epsilon);
}

template <typename U, bool HAS_XOUT = false, bool HAS_XOUT_FP32 = false, bool IS_RSTD = false>
__simd_vf__ inline void ReduceSumRstdVF(__ubuf__ U* x1MainAddr, __ubuf__ U* x1TailAddr, __ubuf__ U* x1MasterAddr,
                                        __ubuf__ U* x2MainAddr, __ubuf__ U* x2TailAddr, __ubuf__ U* x2MasterAddr,
                                        __ubuf__ U* xOutMainAddr, __ubuf__ U* xOutTailAddr, __ubuf__ U* xOutMasterAddr,
                                        __ubuf__ float* xOutFp32MainAddr, __ubuf__ float* xOutFp32TailAddr,
                                        __ubuf__ float* xOutFp32MasterAddr, __ubuf__ float* workAddr,
                                        __ubuf__ float* dstAddr, uint32_t dstOffset, uint32_t remainSreg,
                                        uint16_t remainRepeats, uint32_t masterSreg, uint16_t masterRepeats,
                                        uint32_t mergeSreg, uint16_t mergeRepeats, uint32_t meanSreg, float avgFactor,
                                        float epsilon)
{
    RegTensor<float> mainA, mainB, tailA, tailB, vSum, vDupReg;
    RegTensor<U> x1MainA, x1MainB, x1TailA, x1TailB;
    RegTensor<U> x2MainA, x2MainB, x2TailA, x2TailB;
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;

    for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
        pregLoop = UpdateMask<float>(remainSreg);
        AscendC::Reg::AddrReg pairOff = AscendC::Reg::CreateAddrReg<U>(i, static_cast<uint32_t>(2) * V_LENGTH);
        // 1. Copy in reg
        LoadTwoCloseRegAddrRegVF(x1MainA, x1MainB, x1MainAddr, pairOff);
        LoadTwoCloseRegAddrRegVF(x1TailA, x1TailB, x1TailAddr, pairOff);
        LoadTwoCloseRegAddrRegVF(x2MainA, x2MainB, x2MainAddr, pairOff);
        LoadTwoCloseRegAddrRegVF(x2TailA, x2TailB, x2TailAddr, pairOff);
        // 2. Cast add
        CastAddVF(mainA, x1MainA, x2MainA, pregLoop);
        CastAddVF(tailA, x1TailA, x2TailA, pregLoop);
        CastAddVF(mainB, x1MainB, x2MainB, pregLoop);
        CastAddVF(tailB, x1TailB, x2TailB, pregLoop);
        if constexpr (HAS_XOUT) {
            CastStoreTwoCloseRegAddrRegVF(xOutMainAddr, mainA, mainB, pairOff, pregLoop);
            CastStoreTwoCloseRegAddrRegVF(xOutTailAddr, tailA, tailB, pairOff, pregLoop);
        }
        if constexpr (HAS_XOUT_FP32) {
            CastStoreTwoCloseRegAddrRegVF(xOutFp32MainAddr, mainA, mainB, pairOff, pregLoop);
            CastStoreTwoCloseRegAddrRegVF(xOutFp32TailAddr, tailA, tailB, pairOff, pregLoop);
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
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr, vSum, AscendC::Reg::CreateAddrReg<float>(i, 1),
                                                           pregMerge);
    }
    for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
        AscendC::Reg::AddrReg pairOff = AscendC::Reg::CreateAddrReg<U>(i, static_cast<uint32_t>(2) * V_LENGTH);
        pregLoop = UpdateMask<float>(masterSreg);
        // 1. Copy in reg
        LoadTwoCloseRegAddrRegVF(x1MainA, x1MainB, x1MasterAddr, pairOff);
        LoadTwoCloseRegAddrRegVF(x2MainA, x2MainB, x2MasterAddr, pairOff);
        // 2. Cast add
        CastAddVF(mainA, x1MainA, x2MainA, pregLoop);
        CastAddVF(mainB, x1MainB, x2MainB, pregLoop);
        if constexpr (HAS_XOUT) {
            CastStoreTwoCloseRegAddrRegVF(xOutMasterAddr, mainA, mainB, pairOff, pregLoop);
        }
        if constexpr (HAS_XOUT_FP32) {
            CastStoreTwoCloseRegAddrRegVF(xOutFp32MasterAddr, mainA, mainB, pairOff, pregLoop);
        }
        // 3. Cal x^2
        Mul(mainA, mainA, mainA, pregLoop);
        Mul(mainB, mainB, mainB, pregLoop);
        Add(mainA, mainA, mainB, pregLoop);
        ReduceSum(vSum, mainA, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + remainRepeats, vSum,
                                                           AscendC::Reg::CreateAddrReg<float>(i, 1), pregMerge);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
        pregLoop = UpdateMask<float>(mergeSreg);
        AscendC::Reg::AddrReg mergeOff = AscendC::Reg::CreateAddrReg<float>(i, static_cast<uint32_t>(2) * V_LENGTH);
        LoadTwoCloseRegAddrRegVF(mainA, mainB, workAddr, mergeOff);
        Add(mainA, mainA, mainB, pregLoop);
        ReduceSum(vSum, mainA, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr, vSum, AscendC::Reg::CreateAddrReg<float>(i, 1),
                                                           pregMerge);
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

template <typename U, bool HAS_XOUT = false, bool HAS_XOUT_FP32 = false, bool IS_RSTD = false>
__aicore__ inline void ReduceSumRstd(LocalTensor<float>& dstLocal, LocalTensor<U>& xOutLocal,
                                     LocalTensor<float>& xOutFp32Local, LocalTensor<U>& x1Local,
                                     LocalTensor<U>& x2Local, LocalTensor<float>& workLocal, uint32_t dstOffset,
                                     uint32_t count, uint32_t powerSplit, float avgFactor = 1.0f, float epsilon = 0.0f)
{
    uint32_t remainTile = count - powerSplit;
    uint32_t remainSreg = remainTile;
    uint16_t remainRepeats = remainTile / (2 * V_LENGTH);

    uint32_t masterTile = powerSplit - remainTile;
    uint32_t masterSreg = masterTile;
    uint16_t masterRepeats = masterTile / (2 * V_LENGTH);

    uint32_t mergeTile = powerSplit / (2 * V_LENGTH);
    uint32_t mergeSreg = mergeTile;
    uint16_t mergeRepeats = mergeTile / (2 * V_LENGTH);

    uint32_t meanTile = mergeRepeats == 0 ? mergeTile : mergeRepeats;
    uint32_t meanSreg = meanTile;

    __ubuf__ U* x1MainAddr = (__ubuf__ U*)x1Local.GetPhyAddr();
    __ubuf__ U* x1TailAddr = (__ubuf__ U*)x1Local.GetPhyAddr() + int64_t(powerSplit);
    __ubuf__ U* x1MasterAddr = (__ubuf__ U*)x1Local.GetPhyAddr() + int64_t(remainTile);
    __ubuf__ U* x2MainAddr = (__ubuf__ U*)x2Local.GetPhyAddr();
    __ubuf__ U* x2TailAddr = (__ubuf__ U*)x2Local.GetPhyAddr() + int64_t(powerSplit);
    __ubuf__ U* x2MasterAddr = (__ubuf__ U*)x2Local.GetPhyAddr() + int64_t(remainTile);
    __ubuf__ U* xOutMainAddr = nullptr;
    __ubuf__ U* xOutTailAddr = nullptr;
    __ubuf__ U* xOutMasterAddr = nullptr;
    if constexpr (HAS_XOUT) {
        xOutMainAddr = (__ubuf__ U*)xOutLocal.GetPhyAddr();
        xOutTailAddr = (__ubuf__ U*)xOutLocal.GetPhyAddr() + int64_t(powerSplit);
        xOutMasterAddr = (__ubuf__ U*)xOutLocal.GetPhyAddr() + int64_t(remainTile);
    }
    __ubuf__ float* xOutFp32MainAddr = nullptr;
    __ubuf__ float* xOutFp32TailAddr = nullptr;
    __ubuf__ float* xOutFp32MasterAddr = nullptr;
    if constexpr (HAS_XOUT_FP32) {
        xOutFp32MainAddr = (__ubuf__ float*)xOutFp32Local.GetPhyAddr();
        xOutFp32TailAddr = (__ubuf__ float*)xOutFp32Local.GetPhyAddr() + int64_t(powerSplit);
        xOutFp32MasterAddr = (__ubuf__ float*)xOutFp32Local.GetPhyAddr() + int64_t(remainTile);
    }
    __ubuf__ float* workAddr = (__ubuf__ float*)workLocal.GetPhyAddr();
    __ubuf__ float* dstAddr = (__ubuf__ float*)dstLocal.GetPhyAddr();

    asc_vf_call<ReduceSumRstdVF<U, HAS_XOUT, HAS_XOUT_FP32, IS_RSTD>>(
        x1MainAddr, x1TailAddr, x1MasterAddr, x2MainAddr, x2TailAddr, x2MasterAddr, xOutMainAddr, xOutTailAddr,
        xOutMasterAddr, xOutFp32MainAddr, xOutFp32TailAddr, xOutFp32MasterAddr, workAddr, dstAddr, dstOffset,
        remainSreg, remainRepeats, masterSreg, masterRepeats, mergeSreg, mergeRepeats, meanSreg, avgFactor, epsilon);
}

__aicore__ inline void NormalizeWithScaleBiasReg(RegTensor<float>& x, RegTensor<float>& scale, RegTensor<float>& bias,
                                                 RegTensor<float>& mean, RegTensor<float>& rstd, RegTensor<float>& y,
                                                 MaskReg& preg)
{
    Sub(x, x, mean, preg);
    Mul(x, x, scale, preg);
    Mul(x, x, rstd, preg);
    Add(y, x, bias, preg);
}

template <typename T>
__aicore__ inline void LoadTensorUnAlignForDtypeT(__ubuf__ T*& src, RegTensor<float>& dst,
                                                  AscendC::Reg::UnalignReg& uSrc, MaskReg& preg,
                                                  uint32_t postUpdateStride)
{
    if constexpr (IsSameType<T, float>::value) {
        AscendC::Reg::DataCopyUnAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(dst, uSrc, src,
                                                                                          postUpdateStride);
    } else {
        RegTensor<T> xB16;
        RegTensor<T> xB16Unpack;
        AscendC::Reg::DataCopyUnAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(xB16, uSrc, src,
                                                                                      postUpdateStride);
        UnPack((RegTensor<uint32_t>&)xB16Unpack, (RegTensor<uint16_t>&)xB16);
        Cast<float, T, castTraitB162B32>(dst, xB16Unpack, preg);
    }
}

template <typename T>
__aicore__ inline void StoreTensorUnAlignForDtypeT(__ubuf__ T*& dst, RegTensor<float>& src,
                                                   AscendC::Reg::UnalignReg& uDst, MaskReg& preg,
                                                   uint32_t postUpdateStride)
{
    if constexpr (IsSameType<T, float>::value) {
        AscendC::Reg::DataCopyUnAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(dst, src, uDst,
                                                                                          postUpdateStride);
    } else {
        RegTensor<T> xB16;
        RegTensor<T> xB16Pack;
        Cast<T, float, castTraitB322B16>(xB16, src, preg);
        Pack((RegTensor<uint16_t>&)xB16Pack, (RegTensor<uint32_t>&)xB16);
        AscendC::Reg::DataCopyUnAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(dst, xB16Pack, uDst,
                                                                                      postUpdateStride);
    }
}

template <typename T>
__aicore__ inline void LoadTensorUnAlignForDtypeT(__ubuf__ T* src, RegTensor<float>& dst, MaskReg& preg,
                                                  uint32_t postUpdateStride)
{
    AscendC::Reg::UnalignReg uSrc;
    __ubuf__ T* srcTmp = src;
    AscendC::Reg::DataCopyUnAlignPre(uSrc, srcTmp);
    LoadTensorUnAlignForDtypeT(srcTmp, dst, uSrc, preg, postUpdateStride);
}

template <typename T>
__aicore__ inline void StoreTensorUnAlignForDtypeT(__ubuf__ T* dst, RegTensor<float>& src, MaskReg& preg,
                                                   uint32_t postUpdateStride)
{
    AscendC::Reg::UnalignReg uDst;
    __ubuf__ T* dstTmp = dst;
    StoreTensorUnAlignForDtypeT(dstTmp, src, uDst, preg, postUpdateStride);
    AscendC::Reg::DataCopyUnAlignPost(dstTmp, uDst, 0);
}

template <typename T, LoadDist FLOAT_LOAD_DIST = LoadDist::DIST_NORM,
          LoadDist NON_FLOAT_LOAD_DIST = LoadDist::DIST_UNPACK_B16>
__aicore__ inline void LoadRegForDtype(__ubuf__ T* src, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy<float, FLOAT_LOAD_DIST>(dst, src + offset);
    } else {
        RegTensor<T> srcReg;
        DataCopy<T, NON_FLOAT_LOAD_DIST>(srcReg, src + offset);
        Cast<float, T, castTraitB162B32>(dst, srcReg, preg);
    }
}

template <typename T, StoreDist FLOAT_STORE_DIST = StoreDist::DIST_NORM,
          StoreDist NON_FLOAT_STORE_DIST = StoreDist::DIST_PACK_B32>
__aicore__ inline void StoreRegForDtype(__ubuf__ T* dst, RegTensor<float>& src, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy<T, FLOAT_STORE_DIST>(dst + offset, src, preg);
    } else {
        RegTensor<T> dstReg;
        Cast<T, float, castTraitB322B16>(dstReg, src, preg);
        DataCopy<T, NON_FLOAT_STORE_DIST>(dst + offset, dstReg, preg);
    }
}

template <typename T, int32_t LAST_LOOP_NUMS>
__simd_vf__ inline void CalculateSquareReduceSumCommonVF(__ubuf__ T* xPtr, __ubuf__ float* dstPtr,
                                                         __ubuf__ float* tmpPtr, uint16_t rows, uint32_t rowStride,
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
            __ubuf__ T* xBase = xPtr + baseOffset;
            AscendC::Reg::AddrReg colOff = AscendC::Reg::CreateAddrReg<T>(j, V_LENGTH);
            LoadRegForDtypeAddrRegCallee<T>(xBase, xReg, pregFull, colOff);
            Mul(xReg, xReg, xReg, pregFull);
            LoadRegForDtypeAddrRegCallee<T>(xBase + foldPoint, xFoldReg, pregFull, colOff);
            Mul(xFoldReg, xFoldReg, xFoldReg, pregLoop);
            Add(sumReg, xReg, xFoldReg, pregFull);
            ReduceSum(reduceReg, sumReg, pregFull);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpPtr + tmpOffset, reduceReg,
                                                               AscendC::Reg::CreateAddrReg<float>(j, 1), pregOne);
        }
        for (uint16_t j = 0; j < firstFlodWithOutAddLoops; ++j) {
            __ubuf__ T* xBase2 = xPtr + baseOffset + static_cast<uint32_t>(tailCeilLoops) * V_LENGTH;
            AscendC::Reg::AddrReg colOff2 = AscendC::Reg::CreateAddrReg<T>(j, V_LENGTH);
            LoadRegForDtypeAddrRegCallee<T>(xBase2, xReg, pregFull, colOff2);
            Mul(xReg, xReg, xReg, pregFull);
            ReduceSum(reduceReg, xReg, pregFull);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpPtr + tmpOffset + tailCeilLoops, reduceReg,
                                                               AscendC::Reg::CreateAddrReg<float>(j, 1), pregOne);
        }
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    if constexpr (LAST_LOOP_NUMS == 1) {
        MaskReg pregLast = UpdateMask<float>(lastNum);
        for (uint16_t i = 0; i < rows; ++i) {
            DataCopy(xReg, tmpPtr, AscendC::Reg::CreateAddrReg<float>(i, tmpStride));
            ReduceSum(reduceReg, xReg, pregLast);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr, reduceReg,
                                                               AscendC::Reg::CreateAddrReg<float>(i, 1), pregOne);
        }
    } else if constexpr (LAST_LOOP_NUMS == DICHOTOMY_ADD_COEFF) {
        lastNum -= V_LENGTH;
        MaskReg pregLast = UpdateMask<float>(lastNum);
        for (uint16_t i = 0; i < rows; ++i) {
            uint32_t tmpOffset = static_cast<uint32_t>(i) * tmpStride;
            DataCopy(xReg, tmpPtr + tmpOffset);
            DataCopy(xFoldReg, tmpPtr + tmpOffset + V_LENGTH);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(xReg, xReg, xFoldReg, pregLast);
            ReduceSum(reduceReg, xReg, pregLast);
#else
            ShiftLefts((AscendC::Reg::RegTensor<uint32_t>&)xFoldReg, (AscendC::Reg::RegTensor<uint32_t>&)xFoldReg,
                       static_cast<int16_t>(0), pregLast);
            Add(sumReg, xReg, xFoldReg, pregFull);
            ReduceSum(reduceReg, sumReg, pregFull);
#endif
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr, reduceReg,
                                                               AscendC::Reg::CreateAddrReg<float>(i, 1), pregOne);
        }
    }
}

template <typename T, int32_t LAST_LOOP_NUMS>
__aicore__ inline void CalculateSquareReduceSumCommon(__ubuf__ T* xPtr, __ubuf__ float* dstPtr, __ubuf__ float* tmpPtr,
                                                      uint16_t rows, uint32_t rowStride, uint32_t reduceNum,
                                                      uint32_t foldPoint, uint32_t tmpStride)
{
    uint16_t foldLoops = static_cast<uint16_t>((foldPoint + V_LENGTH - 1) / V_LENGTH);
    uint32_t lastNum = foldPoint / V_LENGTH;
    uint32_t tail = (reduceNum > foldPoint) ? reduceNum - foldPoint : 0;
    uint16_t tailCeilLoops = static_cast<uint16_t>((tail + V_LENGTH - 1) / V_LENGTH);
    uint16_t firstFlodWithOutAddLoops = static_cast<uint16_t>(foldLoops - tailCeilLoops);

    asc_vf_call<CalculateSquareReduceSumCommonVF<T, LAST_LOOP_NUMS>>(xPtr, dstPtr, tmpPtr, rows, rowStride, foldPoint,
                                                                     tmpStride, tail, tailCeilLoops,
                                                                     firstFlodWithOutAddLoops, lastNum);
}

template <typename U>
__simd_callee__ inline void LoadTwoCloseRegVF(RegTensor<U>& dstA, RegTensor<U>& dstB, __ubuf__ U* srcAddr,
                                              uint16_t offset)
{
    if constexpr (IsSameType<U, float>::value) {
        DataCopy(dstA, srcAddr + offset);
        DataCopy(dstB, srcAddr + offset + V_LENGTH);
    } else {
        DataCopy<U, LoadDist::DIST_UNPACK_B16>(dstA, srcAddr + offset);
        DataCopy<U, LoadDist::DIST_UNPACK_B16>(dstB, srcAddr + offset + V_LENGTH);
    }
}

template <typename U>
__simd_callee__ inline void LoadTwoCloseRegAddrRegVF(RegTensor<U>& dstA, RegTensor<U>& dstB, __ubuf__ U* srcAddr,
                                                     AscendC::Reg::AddrReg& offset)
{
    if constexpr (IsSameType<U, float>::value) {
        DataCopy(dstA, srcAddr, offset);
        DataCopy(dstB, srcAddr + V_LENGTH, offset);
    } else {
        DataCopy<U, LoadDist::DIST_UNPACK_B16>(dstA, srcAddr, offset);
        DataCopy<U, LoadDist::DIST_UNPACK_B16>(dstB, srcAddr + V_LENGTH, offset);
    }
}

template <typename U>
__simd_callee__ inline void CastAddVF(RegTensor<float>& dstReg, RegTensor<U>& src1Reg, RegTensor<U>& src2Reg,
                                      MaskReg& pregLoop)
{
    if constexpr (IsSameType<U, float>::value) {
        Add(dstReg, src1Reg, src2Reg, pregLoop);
    } else {
        RegTensor<float> src1RegFp32, src2RegFp32;
        Cast<float, U, castTraitB162B32>(src1RegFp32, src1Reg, pregLoop);
        Cast<float, U, castTraitB162B32>(src2RegFp32, src2Reg, pregLoop);
        Add(dstReg, src1RegFp32, src2RegFp32, pregLoop);
    }
}

template <typename T>
__simd_callee__ inline void CastStoreTwoCloseRegVF(__ubuf__ T* dstAddr, RegTensor<float>& srcA, RegTensor<float>& srcB,
                                                   uint16_t offset, MaskReg& pregLoop)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(dstAddr + offset, srcA, pregLoop);
        DataCopy(dstAddr + offset + V_LENGTH, srcB, pregLoop);
    } else {
        RegTensor<T> srcATmp, srcBTmp;
        Cast<T, float, castTraitB322B16>(srcATmp, srcA, pregLoop);
        Cast<T, float, castTraitB322B16>(srcBTmp, srcB, pregLoop);
        DataCopy<T, StoreDist::DIST_PACK_B32>(dstAddr + offset, srcATmp, pregLoop);
        DataCopy<T, StoreDist::DIST_PACK_B32>(dstAddr + offset + V_LENGTH, srcBTmp, pregLoop);
    }
}

template <typename T>
__simd_callee__ inline void CastStoreTwoCloseRegAddrRegVF(__ubuf__ T* dstAddr, RegTensor<float>& srcA,
                                                          RegTensor<float>& srcB, AscendC::Reg::AddrReg& offset,
                                                          MaskReg& pregLoop)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(dstAddr, srcA, offset, pregLoop);
        DataCopy(dstAddr + V_LENGTH, srcB, offset, pregLoop);
    } else {
        RegTensor<T> srcATmp, srcBTmp;
        Cast<T, float, castTraitB322B16>(srcATmp, srcA, pregLoop);
        Cast<T, float, castTraitB322B16>(srcBTmp, srcB, pregLoop);
        DataCopy<T, StoreDist::DIST_PACK_B32>(dstAddr, srcATmp, offset, pregLoop);
        DataCopy<T, StoreDist::DIST_PACK_B32>(dstAddr + V_LENGTH, srcBTmp, offset, pregLoop);
    }
}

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
