/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR
 * A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
 * the full text of the License.
 */

/* !
 * \file batch_norm_vf_common.h
 * \brief Shared SIMD VF helpers for batch_norm (Ascend 950, arch35).
 */

#ifndef BATCH_NORM_VF_COMMON_H_
#define BATCH_NORM_VF_COMMON_H_

#include "../../../norm_common/reduce_common_regbase.h"
#include "../batch_norm_base.h"
#include "kernel_operator.h"
namespace BatchNormOps {
using AscendC::Reg::Cast;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::UpdateMask;
using namespace AscendC;

// Row-offset constants used inside the welford / block-split VF bodies below.
// They mirror the class-scope constants of the host classes (class members
// shadow these inside host code; the
static constexpr uint32_t ROW_TWO_OFFSET = 2;
static constexpr uint32_t ROW_THREE_OFFSET = 3;
static constexpr uint32_t ROW_FOUR_OFFSET = 4;
static constexpr uint32_t ROW_FIVE_OFFSET = 5;
static constexpr uint32_t ROW_SIX_OFFSET = 6;
static constexpr uint32_t ROW_SEVEN_OFFSET = 7;

/* !
 * \brief UB 内二分累加（4 路一组）：对 2 的幂次行两两相加后串行累加。
 *
 * 被 BatchNormBlockSplitR / BatchNormRAWelford / BatchNormRARBlockSplitR 共用的
 * __simd_callee__ 自由函数，仅被 VF 体内调用。
 */
// USE_ADDR_REG=false(默认): 原始仿射寻址，无 aIndex 上下文的调用点保持不变。
// USE_ADDR_REG=true : 仅被 aIndex 循环包住的调用点启用（BlockSplitR/RAWelford
// Finalize、LastFinalizeVF）。
//                     本函数被调用者的 aIndex 循环包住，内层再有 i/j 两层 ⇒
//                     嵌套深度 3， （地址寄存器只能用循环索引变量，不能用算好的
//                     offset，需由调用方把 aIndex 与其步长传入）。
template <bool USE_ADDR_REG = false>
__simd_callee__ inline void BinaryAddVF(__ubuf__ float* binaryAddTmpAddr, uint32_t rLoopStride, uint16_t binaryAddKLoop,
                                        uint16_t binaryAddInnerLoop, uint16_t binaryAddLastLoop, MaskReg& pregLoop,
                                        uint32_t offset, RegTensor<float>& x1, RegTensor<float>& x2,
                                        RegTensor<float>& x3, RegTensor<float>& x4, uint16_t aIndex = 0,
                                        uint32_t aStride = 0)
{
    uint16_t curBinaryAddInnerLoop = binaryAddInnerLoop;
    for (uint16_t i = 0; i < binaryAddKLoop; i++) {
        curBinaryAddInnerLoop = curBinaryAddInnerLoop / ROW_FOUR_OFFSET;
        for (uint16_t j = 0; j < curBinaryAddInnerLoop; j++) {
            LoadAlign(x1, ((__ubuf__ float*)binaryAddTmpAddr +
                           static_cast<uint32_t>((j * ROW_FOUR_OFFSET) * rLoopStride + offset)));
            LoadAlign(x2, ((__ubuf__ float*)binaryAddTmpAddr +
                           static_cast<uint32_t>((j * ROW_FOUR_OFFSET + 1) * rLoopStride + offset)));
            Add(x1, x1, x2, pregLoop);
            LoadAlign(x3, ((__ubuf__ float*)binaryAddTmpAddr +
                           static_cast<uint32_t>((j * ROW_FOUR_OFFSET + ROW_TWO_OFFSET) * rLoopStride + offset)));
            LoadAlign(x4, ((__ubuf__ float*)binaryAddTmpAddr +
                           static_cast<uint32_t>((j * ROW_FOUR_OFFSET + ROW_THREE_OFFSET) * rLoopStride + offset)));
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            if constexpr (USE_ADDR_REG) {
                AscendC::Reg::AddrReg wrAddr = AscendC::Reg::CreateAddrReg<float>(aIndex, aStride, i, 0, j,
                                                                                  rLoopStride);
                AscendC::Reg::StoreAlign(((__ubuf__ float*)binaryAddTmpAddr), x1, wrAddr, pregLoop);
            } else {
                AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(j, rLoopStride);
                StoreAlign((__ubuf__ float*)binaryAddTmpAddr + offset, x1, arOff0, pregLoop);
            }
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    for (uint16_t i = 0; i < binaryAddLastLoop; i++) {
        LoadAlign(x1, ((__ubuf__ float*)binaryAddTmpAddr + offset));
        LoadAlign(x2, ((__ubuf__ float*)binaryAddTmpAddr + rLoopStride + offset));
        Add(x1, x1, x2, pregLoop);
        StoreAlign(((__ubuf__ float*)binaryAddTmpAddr + offset), x1, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
}

/* !
 * \brief 两行（带尾块计数）加权求和：dst = (dst*cnt1 + rem*cnt2) * n +
 * (nextRow*cnt3 + remNext*cnt4) * n。 被 BatchNormBlockSplitR /
 * BatchNormRAWelford 共用的 __simd_callee__ 自由函数，仅被 VF 体内调用。
 */
__simd_callee__ inline void TwoRowAddForMeanWithTail(RegTensor<float>& dst, __ubuf__ float* input,
                                                     __ubuf__ float* tCount, MaskReg& preg, uint32_t offset1,
                                                     uint32_t offset2, uint32_t offset3, uint32_t offset4,
                                                     uint32_t offset5, uint32_t offset6, uint32_t offset7,
                                                     uint32_t offset8, RegTensor<float>& rem, RegTensor<float>& nextRow,
                                                     RegTensor<float>& remNextRow, RegTensor<float>& dstCount,
                                                     RegTensor<float>& remCount, RegTensor<float>& nextRowCount,
                                                     RegTensor<float>& remNextRowCount, float n)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(input) + (offset2)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(dstCount, ((__ubuf__ float*)(tCount) + (offset5)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(remCount, ((__ubuf__ float*)(tCount) + (offset6)));
    Mul(dst, dst, dstCount, preg);
    Mul(rem, rem, remCount, preg);
    Muls(dst, dst, n, preg);
    Muls(rem, rem, n, preg);
    Add(dst, dst, rem, preg);
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset3)));
    LoadAlign(remNextRow, ((__ubuf__ float*)(input) + (offset4)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(nextRowCount, ((__ubuf__ float*)(tCount) + (offset7)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(remNextRowCount, ((__ubuf__ float*)(tCount) + (offset8)));
    Mul(nextRow, nextRow, nextRowCount, preg);
    Mul(remNextRow, remNextRow, remNextRowCount, preg);
    Muls(nextRow, nextRow, n, preg);
    Muls(remNextRow, remNextRow, n, preg);
    Add(nextRow, nextRow, remNextRow, preg);
    Add(dst, dst, nextRow, preg);
}

/* !
 * \brief 两行加权求和：dst = (dst + rem) * n（计数广播加载）。
 *        被 BatchNormBlockSplitR / BatchNormRAWelford 共用的 __simd_callee__
 * 自由函数。
 */
__simd_callee__ inline void TwoRowAddForMean(RegTensor<float>& dst, __ubuf__ float* input, __ubuf__ float* tCount,
                                             MaskReg& preg, uint32_t offset1, uint32_t offset2, uint32_t offset5,
                                             uint32_t offset6, RegTensor<float>& rem, RegTensor<float>& dstCount,
                                             RegTensor<float>& remCount, float n)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(input) + (offset2)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(dstCount, ((__ubuf__ float*)(tCount) + (offset5)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(remCount, ((__ubuf__ float*)(tCount) + (offset6)));
    Mul(dst, dst, dstCount, preg);
    Mul(rem, rem, remCount, preg);
    Muls(dst, dst, n, preg);
    Muls(rem, rem, n, preg);
    Add(dst, dst, rem, preg);
}

/* !
 * \brief 方差两行（带尾块计数）合并：((mean-cnt)^2*cnt + M2) * n 两份相加。
 *        被 BatchNormBlockSplitR / BatchNormRAWelford 共用的 __simd_callee__
 * 自由函数。
 */
__simd_callee__ inline void TwoRowAddForVarWithTail(
    RegTensor<float>& dst, __ubuf__ float* tmpMean, __ubuf__ float* tmpM2, __ubuf__ float* tCount, MaskReg& preg,
    uint32_t offset1, uint32_t offset2, uint32_t offset3, uint32_t offset4, uint32_t offset5, uint32_t offset6,
    uint32_t offset7, uint32_t offset8, RegTensor<float>& mean, RegTensor<float>& rem, RegTensor<float>& nextRow,
    RegTensor<float>& remNextRow, RegTensor<float>& dstCount, RegTensor<float>& remCount,
    RegTensor<float>& nextRowCount, RegTensor<float>& remNextRowCount, RegTensor<float>& dstM2, RegTensor<float>& remM2,
    RegTensor<float>& nextRowM2, RegTensor<float>& remNextRowM2, float n)
{
    LoadAlign(dst, ((__ubuf__ float*)(tmpMean) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(tmpMean) + (offset2)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(dstCount, ((__ubuf__ float*)(tCount) + (offset5)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(remCount, ((__ubuf__ float*)(tCount) + (offset6)));
    Sub(dst, dst, mean, preg);
    Mul(dst, dst, dst, preg);
    Sub(rem, rem, mean, preg);
    Mul(rem, rem, rem, preg);
    Mul(dst, dst, dstCount, preg);
    Mul(rem, rem, remCount, preg);
    LoadAlign(dstM2, ((__ubuf__ float*)(tmpM2) + (offset1)));
    LoadAlign(remM2, ((__ubuf__ float*)(tmpM2) + (offset2)));
    Add(dst, dstM2, dst, preg);
    Muls(dst, dst, n, preg);
    Add(rem, remM2, rem, preg);
    Muls(rem, rem, n, preg);
    Add(dst, dst, rem, preg);

    LoadAlign(nextRow, ((__ubuf__ float*)(tmpMean) + (offset3)));
    LoadAlign(remNextRow, ((__ubuf__ float*)(tmpMean) + (offset4)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(nextRowCount, ((__ubuf__ float*)(tCount) + (offset7)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(remNextRowCount, ((__ubuf__ float*)(tCount) + (offset8)));
    Sub(nextRow, nextRow, mean, preg);
    Mul(nextRow, nextRow, nextRow, preg);
    Sub(remNextRow, remNextRow, mean, preg);
    Mul(remNextRow, remNextRow, remNextRow, preg);
    Mul(nextRow, nextRow, nextRowCount, preg);
    Mul(remNextRow, remNextRow, remNextRowCount, preg);
    LoadAlign(nextRowM2, ((__ubuf__ float*)(tmpM2) + (offset3)));
    LoadAlign(remNextRowM2, ((__ubuf__ float*)(tmpM2) + (offset4)));
    Add(nextRow, nextRowM2, nextRow, preg);
    Muls(nextRow, nextRow, n, preg);
    Add(remNextRow, remNextRowM2, remNextRow, preg);
    Muls(remNextRow, remNextRow, n, preg);
    Add(nextRow, nextRow, remNextRow, preg);

    Add(dst, dst, nextRow, preg);
}

/* !
 * \brief 方差两行合并：((mean-cnt)^2 + M2) * n 两行相加。
 *        被 BatchNormBlockSplitR / BatchNormRAWelford 共用的 __simd_callee__
 * 自由函数。
 */
__simd_callee__ inline void TwoRowAddForVar(RegTensor<float>& dst, __ubuf__ float* tmpMean, __ubuf__ float* tmpM2,
                                            __ubuf__ float* tCount, MaskReg& preg, uint32_t offset1, uint32_t offset2,
                                            uint32_t offset5, uint32_t offset6, RegTensor<float>& mean,
                                            RegTensor<float>& rem, RegTensor<float>& dstCount,
                                            RegTensor<float>& remCount, RegTensor<float>& dstM2,
                                            RegTensor<float>& remM2, float n)
{
    LoadAlign(dst, ((__ubuf__ float*)(tmpMean) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(tmpMean) + (offset2)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(dstCount, ((__ubuf__ float*)(tCount) + (offset5)));
    LoadAlign<float, LoadDist::DIST_BRC_B32>(remCount, ((__ubuf__ float*)(tCount) + (offset6)));
    Sub(dst, dst, mean, preg);
    Mul(dst, dst, dst, preg);
    Sub(rem, rem, mean, preg);
    Mul(rem, rem, rem, preg);
    Mul(dst, dst, dstCount, preg);
    Mul(rem, rem, remCount, preg);
    LoadAlign(dstM2, ((__ubuf__ float*)(tmpM2) + (offset1)));
    LoadAlign(remM2, ((__ubuf__ float*)(tmpM2) + (offset2)));
    Add(dst, dstM2, dst, preg);
    Muls(dst, dst, n, preg);
    Add(rem, remM2, rem, preg);
    Muls(rem, rem, n, preg);
    Add(dst, dst, rem, preg);
}

/* !
 * \brief Gather 加载 scale/offset 参数并转 fp32（按 paramOffset 索引 Gather）。
 *        原 BatchNormInferLastChannelSmallA / BatchNormInferSmallAB1
 * 中完全相同的成员 helper（T_SRC
 * 为类模板参数，移出后变为函数模板），调用点全部位于 VF 体内。
 */
template <typename T_SRC>
__simd_callee__ inline void GatherParamForDtypeT(__ubuf__ T_SRC* src, RegTensor<float>& dst,
                                                 RegTensor<uint32_t>& paramOffset, MaskReg& preg, uint32_t calcLen)
{
    if constexpr (IsSameType<T_SRC, float>::value) {
        AscendC::Reg::Gather(dst, (__ubuf__ float*)src, paramOffset, preg);
    } else {
        MaskReg pregSrc = AscendC::Reg::UpdateMask<T_SRC>(calcLen);
        RegTensor<uint16_t> paramOffsetB16;
        RegTensor<T_SRC> srcB16;
        RegTensor<T_SRC> srcB16Unpack;
        AscendC::Reg::Pack(paramOffsetB16, paramOffset);
        AscendC::Reg::Gather(srcB16, ((__ubuf__ T_SRC*)src), paramOffsetB16, pregSrc);
        AscendC::Reg::UnPack((RegTensor<uint32_t>&)srcB16Unpack, (RegTensor<uint16_t>&)srcB16);
        AscendC::Reg::Cast<float, T_SRC, castTraitB162B32>(dst, srcB16Unpack, preg);
    }
}

/* !
 * \brief Gather 加载 running mean/var 参数并转 fp32。
 *        被 BatchNormInferLastChannelSmallA / BatchNormInferSmallAB1 共用的
 * __simd_callee__ 函数模板。
 */
template <typename T_RUNNING_MEAN>
__simd_callee__ inline void GatherRunningParamForDtypeT(__ubuf__ T_RUNNING_MEAN* src, RegTensor<float>& dst,
                                                        RegTensor<uint32_t>& paramOffset, MaskReg& preg,
                                                        uint32_t calcLen)
{
    if constexpr (IsSameType<T_RUNNING_MEAN, float>::value) {
        AscendC::Reg::Gather(dst, (__ubuf__ float*)src, paramOffset, preg);
    } else {
        MaskReg pregSrc = AscendC::Reg::UpdateMask<T_RUNNING_MEAN>(calcLen);
        RegTensor<uint16_t> paramOffsetB16;
        RegTensor<T_RUNNING_MEAN> srcB16;
        RegTensor<T_RUNNING_MEAN> srcB16Unpack;
        AscendC::Reg::Pack(paramOffsetB16, paramOffset);
        AscendC::Reg::Gather(srcB16, ((__ubuf__ T_RUNNING_MEAN*)src), paramOffsetB16, pregSrc);
        AscendC::Reg::UnPack((RegTensor<uint32_t>&)srcB16Unpack, (RegTensor<uint16_t>&)srcB16);
        AscendC::Reg::Cast<float, T_RUNNING_MEAN, castTraitB162B32>(dst, srcB16Unpack, preg);
    }
}

/* !
 * \brief 本仓私有 __simd_callee__
 * 变体：NormCommon::DichotomyAdd（reduce_common_regbase.h）
 *        的等价副本（V_LENGTH / DICHOTOMY_ADD_COEFF 以 NormCommon::
 * 限定引用）。 原版为 __aicore__，仅供非 VF 上下文调用；norm_common
 * 为共享文件， 在算子内建 Callee 变体供 VF 体内调用。
 */
__simd_callee__ inline void DichotomyAddCallee(RegTensor<float>& dstReg, __ubuf__ float* src, uint16_t outerLoop,
                                               uint16_t innerLoop, uint32_t lastNum)
{
    RegTensor<float> tmpReg1;
    RegTensor<float> tmpReg2;
    RegTensor<float> tmpReg3;
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t k = 0; k < outerLoop; k++) {
        innerLoop = innerLoop / NormCommon::DICHOTOMY_ADD_COEFF;
        for (uint16_t i = 0; i < innerLoop; i++) {
            DataCopy(tmpReg1, src + i * NormCommon::V_LENGTH);
            DataCopy(tmpReg2, src + (i + innerLoop) * NormCommon::V_LENGTH);
            Add(tmpReg3, tmpReg1, tmpReg2, pregMain);
            DataCopy(src + i * NormCommon::V_LENGTH, tmpReg3, pregMain);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    uint32_t sreg0 = lastNum;
    MaskReg pregLoop = UpdateMask<float>(sreg0);
    DataCopy(tmpReg3, src);
    ReduceSum(dstReg, tmpReg3, pregLoop);
}

/* !
 * \brief 本仓私有 __simd_callee__ 变体：NormCommon::NormCommonRegbase::LoadTensorUnAlignForDtypeT
 * 引用重载 （reduce_common_regbase_part1.h）的等价副本，供 VF 体内调用。
 */
template <typename T>
__simd_callee__ inline void LoadTensorUnAlignForDtypeTCallee(__ubuf__ T*& src, RegTensor<float>& dst,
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

/* !
 * \brief 本仓私有 __simd_callee__ 变体：NormCommon::NormCommonRegbase::LoadTensorUnAlignForDtypeT
 * 指针重载 （reduce_common_regbase_part1.h）的等价副本，供 VF 体内调用。
 */
template <typename T>
__simd_callee__ inline void LoadTensorUnAlignForDtypeTCallee(__ubuf__ T* src, RegTensor<float>& dst, MaskReg& preg,
                                                             uint32_t postUpdateStride)
{
    AscendC::Reg::UnalignReg uSrc;
    __ubuf__ T* srcTmp = src;
    AscendC::Reg::DataCopyUnAlignPre(uSrc, srcTmp);
    LoadTensorUnAlignForDtypeTCallee(srcTmp, dst, uSrc, preg, postUpdateStride);
}

/* !
 * \brief 本仓私有 __simd_callee__ 变体：NormCommon::NormCommonRegbase::StoreTensorUnAlignForDtypeT
 * 引用重载 （reduce_common_regbase_part1.h）的等价副本，供 VF 体内调用。
 */
template <typename T>
__simd_callee__ inline void StoreTensorUnAlignForDtypeTCallee(__ubuf__ T*& dst, RegTensor<float>& src,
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

/* !
 * \brief 本仓私有 __simd_callee__ 变体：NormCommon::NormCommonRegbase::StoreTensorUnAlignForDtypeT
 * 指针重载 （reduce_common_regbase_part1.h）的等价副本，供 VF 体内调用。
 */
template <typename T>
__simd_callee__ inline void StoreTensorUnAlignForDtypeTCallee(__ubuf__ T* dst, RegTensor<float>& src, MaskReg& preg,
                                                              uint32_t postUpdateStride)
{
    AscendC::Reg::UnalignReg uDst;
    __ubuf__ T* dstTmp = dst;
    StoreTensorUnAlignForDtypeTCallee(dstTmp, src, uDst, preg, postUpdateStride);
    AscendC::Reg::DataCopyUnAlignPost(dstTmp, uDst, 0);
}

/* !
 * \brief 本仓私有 __simd_callee__ 变体：NormCommon::NormCommonRegbase::NormalizeWithScaleBiasReg
 *        （reduce_common_regbase_part1.h）的等价副本，供 VF 体内调用。
 *        NOTE: x 被原地覆写（x = (x - mean) * scale * rstd）；仅 y
 * 是下游可用结果。
 */
__simd_callee__ inline void NormalizeWithScaleBiasRegCallee(RegTensor<float>& x, RegTensor<float>& scale,
                                                            RegTensor<float>& bias, RegTensor<float>& mean,
                                                            RegTensor<float>& rstd, RegTensor<float>& y, MaskReg& preg)
{
    Sub(x, x, mean, preg);
    Mul(x, x, scale, preg);
    Mul(x, x, rstd, preg);
    Add(y, x, bias, preg);
}

/* !
 * \brief VF body of BatchNormBlockSplitR::MeanM2TensorInit /
 *        BatchNormRARBlockSplitR::MeanM2TensorInit（两处原实现完全相同）。
 *        mean/m2 tensor 清零初始化。
 */
__simd_vf__ inline void MeanM2TensorInitVF(__ubuf__ float* meanTensorAddr, __ubuf__ float* m2TensorAddr, uint32_t len,
                                           uint16_t loopCount)
{
    RegTensor<float> tmpMean;
    RegTensor<float> tmpM2;
    MaskReg mask0 = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    Duplicate(tmpMean, 0.0, mask0);
    Duplicate(tmpM2, 0.0, mask0);
    MaskReg mask1;
    uint32_t sreg0 = len;
    for (uint16_t i = 0; i < loopCount; i++) {
        mask1 = AscendC::Reg::UpdateMask<float>(sreg0);
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(meanTensorAddr, tmpMean, arOff1, mask1);
        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(m2TensorAddr, tmpM2, arOff2, mask1);
    }
}

/* !
 * \brief VF body of BatchNormBlockSplitR::LastFinalize /
 *        BatchNormRARBlockSplitR::LastFinalize（两处实现内容相同，仅声明顺序不同）。
 *        跨核 mean/var 最终归并：尾块按 count 加权折回 + 二分累加。
 */
__simd_vf__ inline void LastFinalizeVF(__ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
                                       __ubuf__ float* tmpCountLocal, __ubuf__ float* batchMeanTensorAddr,
                                       __ubuf__ float* batchRstdTensorAddr, __ubuf__ float* tmpUbAddr,
                                       uint16_t aLoopCount, uint32_t rLoopStride, uint16_t remainderLoopCount,
                                       uint16_t quotientLoopCount, uint32_t remainderOffset, uint32_t baseLineOffset,
                                       uint32_t remainderCountOffset, uint16_t binaryAddInnerLoop,
                                       uint16_t binaryAddKLoop, uint16_t binaryAddLastLoop, float scaleCorrection,
                                       float numScale, uint32_t currentA)
{
    RegTensor<float> quot;
    RegTensor<float> rem;
    RegTensor<float> quotCount;
    RegTensor<float> oriQuotMean;
    RegTensor<float> remCount;
    RegTensor<float> oriRemMean;
    RegTensor<float> resVar;
    RegTensor<float> resMean;

    uint32_t sreg0 = currentA;
    MaskReg pregLoop;
    for (uint16_t aIndex = 0; aIndex < aLoopCount; aIndex++) {
        uint32_t aLoopOffset = aIndex * VL_FP32;
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        // 尾块部分按行加至前面
        for (uint16_t i = 0; i < remainderLoopCount; i++) {
            uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
            uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
            uint32_t quotCountOffset = i;
            uint32_t remCountOffset = i + remainderCountOffset;
            LoadAlign(quot, ((__ubuf__ float*)(tmpMeanLocal) + (quotOffset)));
            LoadAlign(rem, ((__ubuf__ float*)(tmpMeanLocal) + (remOffset)));
            LoadAlign<float, LoadDist::DIST_BRC_B32>(quotCount, ((__ubuf__ float*)(tmpCountLocal) + quotCountOffset));
            LoadAlign<float, LoadDist::DIST_BRC_B32>(remCount, ((__ubuf__ float*)(tmpCountLocal) + remCountOffset));
            Mul(quot, quot, quotCount, pregLoop);
            Mul(rem, rem, remCount, pregLoop);
            Muls(quot, quot, numScale, pregLoop);
            Muls(rem, rem, numScale, pregLoop);
            Add(quot, quot, rem, pregLoop);
            AscendC::Reg::AddrReg binAddr = AscendC::Reg::CreateAddrReg<float>(aIndex, VL_FP32, i, rLoopStride);
            AscendC::Reg::StoreAlign(tmpUbAddr, quot, binAddr, pregLoop);
        }
        // 整块部分除已经叠加了尾块的，需要乘count和scale
        for (uint16_t i = 0; i < quotientLoopCount; i++) {
            uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
            uint32_t baseCountOffset = remainderLoopCount + i;
            LoadAlign(quot, ((__ubuf__ float*)(tmpMeanLocal) + (baseOffset)));
            LoadAlign<float, LoadDist::DIST_BRC_B32>(quotCount, ((__ubuf__ float*)(tmpCountLocal) + baseCountOffset));
            Mul(quot, quot, quotCount, pregLoop);
            Muls(quot, quot, numScale, pregLoop);
            StoreAlign((tmpUbAddr + static_cast<uint32_t>((remainderLoopCount + i) * rLoopStride + aLoopOffset)), quot,
                       pregLoop);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        // 最后对2的幂次行 二分累加
        BinaryAddVF<true>(tmpUbAddr, rLoopStride, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop, pregLoop,
                          aLoopOffset, quot, rem, quotCount, remCount, aIndex, VL_FP32);
        LoadAlign(resMean, (tmpUbAddr + aLoopOffset));
        Muls(resMean, resMean, scaleCorrection, pregLoop);
        StoreAlign((batchMeanTensorAddr + aLoopOffset), resMean, pregLoop);
        for (uint16_t i = 0; i < remainderLoopCount; i++) {
            uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
            uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
            uint32_t quotCountOffset = i;
            uint32_t remCountOffset = i + remainderCountOffset;
            LoadAlign(quot, ((__ubuf__ float*)(tmpVarLocal) + (quotOffset)));
            LoadAlign(rem, ((__ubuf__ float*)(tmpVarLocal) + (remOffset)));
            LoadAlign(oriQuotMean, ((__ubuf__ float*)(tmpMeanLocal) + (quotOffset)));
            LoadAlign(oriRemMean, ((__ubuf__ float*)(tmpMeanLocal) + (remOffset)));
            LoadAlign<float, LoadDist::DIST_BRC_B32>(quotCount, ((__ubuf__ float*)(tmpCountLocal) + quotCountOffset));
            LoadAlign<float, LoadDist::DIST_BRC_B32>(remCount, ((__ubuf__ float*)(tmpCountLocal) + remCountOffset));
            Sub(oriQuotMean, oriQuotMean, resMean, pregLoop);
            Sub(oriRemMean, oriRemMean, resMean, pregLoop);
            Mul(oriQuotMean, oriQuotMean, oriQuotMean, pregLoop);
            Mul(oriRemMean, oriRemMean, oriRemMean, pregLoop);
            Mul(oriQuotMean, oriQuotMean, quotCount, pregLoop);
            Mul(oriRemMean, oriRemMean, remCount, pregLoop);
            Mul(quot, quot, quotCount, pregLoop);
            Mul(rem, rem, remCount, pregLoop);
            Add(quot, quot, oriQuotMean, pregLoop);
            Add(rem, rem, oriRemMean, pregLoop);
            Muls(quot, quot, numScale, pregLoop);
            Muls(rem, rem, numScale, pregLoop);
            Add(quot, quot, rem, pregLoop);
            AscendC::Reg::AddrReg binAddr = AscendC::Reg::CreateAddrReg<float>(aIndex, VL_FP32, i, rLoopStride);
            AscendC::Reg::StoreAlign(tmpUbAddr, quot, binAddr, pregLoop);
        }
        for (uint16_t i = 0; i < quotientLoopCount; i++) {
            uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
            uint32_t baseCountOffset = remainderLoopCount + i;
            LoadAlign(quot, ((__ubuf__ float*)(tmpVarLocal) + (baseOffset)));
            LoadAlign(oriQuotMean, ((__ubuf__ float*)(tmpMeanLocal) + (baseOffset)));
            LoadAlign<float, LoadDist::DIST_BRC_B32>(quotCount, ((__ubuf__ float*)(tmpCountLocal) + baseCountOffset));
            Sub(oriQuotMean, oriQuotMean, resMean, pregLoop);
            Mul(oriQuotMean, oriQuotMean, oriQuotMean, pregLoop);
            Mul(oriQuotMean, oriQuotMean, quotCount, pregLoop);
            Mul(quot, quot, quotCount, pregLoop);
            Add(quot, quot, oriQuotMean, pregLoop);
            Muls(quot, quot, numScale, pregLoop);
            StoreAlign((tmpUbAddr + static_cast<uint32_t>((remainderLoopCount + i) * rLoopStride + aLoopOffset)), quot,
                       pregLoop);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        // 最后对2的幂次行 二分累加
        BinaryAddVF<true>(tmpUbAddr, rLoopStride, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop, pregLoop,
                          aLoopOffset, quot, rem, quotCount, remCount, aIndex, VL_FP32);
        LoadAlign(resVar, (tmpUbAddr + aLoopOffset));
        Muls(resVar, resVar, scaleCorrection, pregLoop);
        StoreAlign((batchRstdTensorAddr + aLoopOffset), resVar, pregLoop);
    }
}

/* !
 * \brief VF body of BatchNormBlockSplitR::CalculateRunningMeanVar /
 *        BatchNormRARBlockSplitR::CalculateRunningMeanVar（两处原实现完全相同）。
 *        running mean/var 动量更新（不含 rstd 计算）。
 */
template <typename T2>
__simd_vf__ inline void RunningMeanVarMomentumVF(__ubuf__ T2* runningMeanInUbAddr, __ubuf__ T2* runningVarInUbAddr,
                                                 __ubuf__ T2* runningMeanOutUbAddr, __ubuf__ T2* runningVarOutUbAddr,
                                                 __ubuf__ float* batchMeanTensorAddr,
                                                 __ubuf__ float* batchRstdTensorTensorAddr, uint16_t aLoop,
                                                 float besselCorrection, float m, float oneSubM,
                                                 bool vfUseRunningMeanVar, uint32_t currentA)
{
    RegTensor<float> mean;
    RegTensor<float> var;
    RegTensor<float> runningMean;
    RegTensor<float> saveMean;
    RegTensor<float> runningVar;
    RegTensor<float> saveVar;
    MaskReg pregLoop;
    uint32_t sreg2 = currentA;
    for (uint16_t k = 0; k < aLoop; k++) {
        pregLoop = UpdateMask<float>(sreg2);
        // running var
        AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign(var, batchRstdTensorTensorAddr, arOff3);
        Muls(saveVar, var, besselCorrection, pregLoop);
        Muls(saveVar, saveVar, m, pregLoop);
        if (vfUseRunningMeanVar) {
            LoadTensorForDtypeT<T2>(runningVar, runningVarInUbAddr, pregLoop, static_cast<uint32_t>(k * VL_FP32));
            Muls(runningVar, runningVar, oneSubM, pregLoop);
            Add(saveVar, saveVar, runningVar, pregLoop);
        }

        StoreTensorForDtypeT<T2>(runningVarOutUbAddr, saveVar, pregLoop, static_cast<uint32_t>(k * VL_FP32));

        // running mean
        AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign(mean, batchMeanTensorAddr, arOff4);
        Muls(saveMean, mean, m, pregLoop);
        if (vfUseRunningMeanVar) {
            LoadTensorForDtypeT<T2>(runningMean, runningMeanInUbAddr, pregLoop, static_cast<uint32_t>(k * VL_FP32));
            Muls(runningMean, runningMean, oneSubM, pregLoop);
            Add(saveMean, saveMean, runningMean, pregLoop);
        }

        StoreTensorForDtypeT<T2>(runningMeanOutUbAddr, saveMean, pregLoop, static_cast<uint32_t>(k * VL_FP32));
    }
}

/* !
 * \brief VF body of BatchNormFullReduce::CalculateRuningMeanVarVF /
 *        BatchNormRAFullReduce::CalculateRuningMeanVarVF（两处原实现完全相同，
 *        仅一处空行差异）。running mean/var 动量更新 + rstd 就地牛顿迭代。
 */
template <typename T2>
__simd_vf__ inline void RunningMeanVarRstdVF(__ubuf__ float* batchMeanInUb, __ubuf__ float* batchRstdInUb,
                                             __ubuf__ T2* runningMeanInUbAddr, __ubuf__ T2* runningVarInUbAddr,
                                             __ubuf__ T2* runningMeanOutUbAddr, __ubuf__ T2* runningVarOutUbAddr,
                                             uint16_t aLoop, float besselCorrection, float m, float oneSubM,
                                             bool vfUseRunningMeanVar, float epsilon, uint16_t currentANum)
{
    RegTensor<float> mean;
    RegTensor<float> var;

    RegTensor<float> one;

    RegTensor<float> runningMean;
    RegTensor<float> saveMean;
    RegTensor<float> runningVar;
    RegTensor<float> saveVar;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();

    RegTensor<float> r;
    RegTensor<float> y;
    RegTensor<float> s;
    RegTensor<float> t;
    RegTensor<float> scalar1;
    RegTensor<float> scalarInf;
    RegTensor<float> scalarZero;
    RegTensor<float> t1;
    RegTensor<float> t3;
    RegTensor<float> t4;
    RegTensor<float> rstd;

    MaskReg cmpRegZero;
    MaskReg cmpRegInf;
    MaskReg pregLoop;

    Duplicate(one, 1.0, pregMain);
    uint32_t sreg2 = currentANum;
    for (uint16_t k = 0; k < aLoop; k++) {
        pregLoop = UpdateMask<float>(sreg2);
        Duplicate(scalar1, float(0.5), pregLoop);
        Duplicate(scalarInf, POS_INF, pregLoop);
        Duplicate(scalarZero, float(0.0), pregLoop);
        Duplicate(t1, float(1.5), pregLoop);
        Duplicate(s, float(1.0), pregLoop);
        // running var
        AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign(var, batchRstdInUb, arOff5);
        Muls(saveVar, var, besselCorrection, pregLoop);
        Muls(saveVar, saveVar, m, pregLoop);
        if (vfUseRunningMeanVar) {
            LoadTensorForDtypeT<T2>(runningVar, runningVarInUbAddr, pregLoop, static_cast<uint32_t>(k * VL_FP32));
            Muls(runningVar, runningVar, oneSubM, pregLoop);
            Add(saveVar, saveVar, runningVar, pregLoop);
        }
        StoreTensorForDtypeT<T2>(runningVarOutUbAddr, saveVar, pregLoop, static_cast<uint32_t>(k * VL_FP32));

        // rstd
        Adds(var, var, epsilon, pregLoop);
        Div(r, one, var, pregLoop);
        Sqrt(y, r, pregLoop);
        Muls(t, var, float(-0.5), pregLoop);
        Mul(t, t, y, pregLoop);                // -0.5 * x * y
        Mula(t1, t, y, pregLoop);              // 1.5 + (-0.5 * x * y) * y
        Mul(rstd, y, t1, pregLoop);            // y = y * (1.5 - 0.5 * x * y)
        Muls(t3, var, float(-1.0), pregLoop);  // -1 * x
        Mula(s, t3, r, pregLoop);              // 1 + (-1) * x * r
        Muls(t4, rstd, float(-1.0), pregLoop); // (-1) * y
        Mula(r, t4, rstd, pregLoop);           // r + (-1) * y * y
        Mula(s, var, r, pregLoop);             // s + x * t
        Mul(s, s, rstd, pregLoop);             // e * y
        Mula(rstd, s, scalar1, pregLoop);      // y + y * e * 0.5
        Compares(cmpRegZero, var, POS_INF, pregLoop);
        Select(rstd, scalarZero, rstd, cmpRegZero);
        Compares(cmpRegInf, var, float(0.0), pregLoop);
        Select(rstd, scalarInf, rstd, cmpRegInf);
        AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
        StoreAlign(batchRstdInUb, rstd, arOff6, pregLoop);

        // running mean
        AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign(mean, batchMeanInUb, arOff7);
        Muls(saveMean, mean, m, pregLoop);
        if (vfUseRunningMeanVar) {
            LoadTensorForDtypeT<T2>(runningMean, runningMeanInUbAddr, pregLoop, static_cast<uint32_t>(k * VL_FP32));
            Muls(runningMean, runningMean, oneSubM, pregLoop);
            Add(saveMean, saveMean, runningMean, pregLoop);
        }

        StoreTensorForDtypeT<T2>(runningMeanOutUbAddr, saveMean, pregLoop, static_cast<uint32_t>(k * VL_FP32));
    }
}

} // namespace BatchNormOps
#endif // BATCH_NORM_VF_COMMON_H_
