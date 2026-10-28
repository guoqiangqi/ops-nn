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
 * \file bucketize_v2_common.h
 * \brief
 */
#ifndef BUCKETIZE_V2_COMMON_H
#define BUCKETIZE_V2_COMMON_H

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_vec_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "op_kernel/platform_util.h"

namespace BucketizeV2 {
using namespace AscendC;

constexpr int32_t ONCE_STORE_REG_NUM = 2;

constexpr static Reg::CastTrait CAST_TRAIT_INT8_TO_INT16 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                            Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <typename T>
__aicore__ inline void CopyGmToUb(LocalTensor<T> xLocal, GlobalTensor<T> xGm, int64_t offset, uint32_t nBurst,
                                  uint32_t copyLen)
{
    DataCopyPadExtParams<T> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen * sizeof(T);
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;
    DataCopyPad(xLocal, xGm[offset], dataCoptExtParams, dataCopyPadExtParams);
}

template <typename T>
__aicore__ inline void CopyUbToGm(GlobalTensor<T> xGm, LocalTensor<T> xLocal, int64_t offset, uint32_t nBurst,
                                  uint32_t copyLen)
{
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen * sizeof(T);
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;
    DataCopyPad(xGm[offset], xLocal, dataCoptExtParams);
}

template <typename TARGET_T, typename ORG_T>
__simd_callee__ inline void StoreTensor(__ubuf__ ORG_T* dstAddr, Reg::RegTensor<ORG_T>& orgReg, Reg::MaskReg preg)
{
    if constexpr (sizeof(ORG_T) == sizeof(int32_t)) {
        if constexpr (sizeof(TARGET_T) == sizeof(int32_t)) {
            Reg::StoreAlign(dstAddr, orgReg, preg);
        } else {
            Reg::RegTensor<ORG_T> zeroReg;
            Reg::Duplicate(zeroReg, static_cast<ORG_T>(0));
            Reg::StoreAlign<ORG_T, Reg::StoreDist::DIST_INTLV_B32>(dstAddr, orgReg, zeroReg, preg);
        }
    } else {
        if constexpr (sizeof(TARGET_T) == sizeof(int32_t)) {
            Reg::RegTensor<ORG_T> zeroReg;
            Reg::Duplicate(zeroReg, static_cast<ORG_T>(0));
            Reg::StoreAlign<ORG_T, Reg::StoreDist::DIST_INTLV_B16>(dstAddr, orgReg, zeroReg, preg);
        } else {
            constexpr int16_t stride = ONCE_STORE_REG_NUM * AscendC::VECTOR_REG_WIDTH / sizeof(ORG_T);
            Reg::RegTensor<ORG_T> zeroReg;
            Reg::RegTensor<ORG_T> tmpReg;
            Reg::Duplicate(zeroReg, static_cast<ORG_T>(0));
            Reg::Interleave(orgReg, tmpReg, orgReg, zeroReg);
            Reg::StoreAlign<ORG_T, Reg::StoreDist::DIST_INTLV_B16>(dstAddr, orgReg, zeroReg, preg);
            Reg::StoreAlign<ORG_T, Reg::StoreDist::DIST_INTLV_B16>(dstAddr + stride, tmpReg, zeroReg, preg);
        }
    }
}

template <typename ORG_T, typename REG_T>
__simd_callee__ inline void LoadTensor(REG_T& dstReg, __ubuf__ ORG_T* srcAddr, Reg::MaskReg preg)
{
    if constexpr (std::is_same_v<ORG_T, uint8_t>) {
        Reg::LoadAlign<ORG_T, Reg::LoadDist::DIST_UNPACK_B8>((Reg::RegTensor<uint8_t>&)dstReg, srcAddr);
    } else if constexpr (std::is_same_v<ORG_T, int8_t>) {
        Reg::LoadAlign<ORG_T, Reg::LoadDist::DIST_UNPACK_B8>((Reg::RegTensor<int8_t>&)dstReg, srcAddr);
        Reg::Cast<int16_t, int8_t, CAST_TRAIT_INT8_TO_INT16>(dstReg, (Reg::RegTensor<int8_t>&)dstReg, preg);
    } else {
        Reg::LoadAlign(dstReg, srcAddr);
    }
}

template <typename ORG_T, typename REG_T, typename INDICES_REG_T>
__simd_callee__ inline void LoadMidValue(REG_T& midValueReg, __ubuf__ ORG_T* srcPtr, INDICES_REG_T midIndicesReg,
                                         Reg::MaskReg preg)
{
    if constexpr (std::is_same_v<ORG_T, uint8_t>) {
        Reg::Gather((Reg::RegTensor<int16_t>&)midValueReg, srcPtr, midIndicesReg, preg);
    } else if constexpr (std::is_same_v<ORG_T, int8_t>) {
        Reg::Gather((Reg::RegTensor<int16_t>&)midValueReg, srcPtr, midIndicesReg, preg);
        Reg::Cast<int16_t, int8_t, CAST_TRAIT_INT8_TO_INT16>(midValueReg, (Reg::RegTensor<int8_t>&)midValueReg, preg);
    } else {
        Reg::Gather(midValueReg, srcPtr, midIndicesReg, preg);
    }
}

template <typename X_T, typename B_T, typename Y_T, typename INDICES_T, typename SHIFT_T, typename COMPUTE_T,
          typename RegT, bool RIGHT>
__simd_vf__ inline void BinaryQueryVF(__ubuf__ X_T* xPtr, __ubuf__ B_T* boundPtr, __ubuf__ INDICES_T* yPtr,
                                      uint32_t dataLen, uint16_t repeatNum, uint16_t onRepeatSize,
                                      uint32_t dstRepeatStride, uint16_t maxIter, uint32_t boundLength)
{
    RegT xReg;
    Reg::RegTensor<INDICES_T> leftReg;
    Reg::RegTensor<INDICES_T> rightReg;
    Reg::RegTensor<INDICES_T> subReg;
    Reg::RegTensor<INDICES_T> tmpReg;
    Reg::RegTensor<INDICES_T> midIndicesReg;
    Reg::RegTensor<INDICES_T> midOneReg;
    Reg::RegTensor<SHIFT_T> shiftReg;

    RegT midValueReg;
    uint32_t count = dataLen;
    Reg::Duplicate(shiftReg, static_cast<SHIFT_T>(1));
    for (uint16_t i = 0; i < repeatNum; i++) {
        Reg::MaskReg maskReg = Reg::UpdateMask<INDICES_T>(count);
        LoadTensor<X_T, RegT>(xReg, xPtr + i * onRepeatSize, maskReg);
        Reg::Duplicate(leftReg, static_cast<INDICES_T>(0));
        Reg::Duplicate(rightReg, static_cast<INDICES_T>(boundLength));
        Reg::MaskReg pReg = maskReg;
        Reg::MaskReg cmpMaskReg;
        for (uint16_t j = 0; j < maxIter; j++) {
            Reg::Compare<INDICES_T, CMPMODE::NE>(pReg, leftReg, rightReg, pReg);
            Reg::Sub(subReg, rightReg, leftReg, pReg);
            Reg::ShiftRight(tmpReg, subReg, shiftReg, pReg);
            Reg::Add(midIndicesReg, leftReg, tmpReg, pReg);
            LoadMidValue<B_T, RegT, Reg::RegTensor<INDICES_T>>(midValueReg, boundPtr, midIndicesReg, pReg);
            if constexpr (RIGHT) {
                Reg::Compare<COMPUTE_T, CMPMODE::GT>(cmpMaskReg, midValueReg, xReg, pReg);
            } else {
                Reg::Compare<COMPUTE_T, CMPMODE::GE>(cmpMaskReg, midValueReg, xReg, pReg);
            }
            Reg::Not(cmpMaskReg, cmpMaskReg, pReg);
            Reg::Adds(midOneReg, midIndicesReg, 1, pReg);
            Reg::Select(leftReg, midOneReg, leftReg, cmpMaskReg);
            Reg::Select(rightReg, rightReg, midIndicesReg, cmpMaskReg);
        }
        StoreTensor<Y_T, INDICES_T>(yPtr + i * dstRepeatStride, leftReg, maskReg);
    }
}

// dav_5162：bf16 的 static_cast<float> 会被后端降级为 bf16 直接比较（i64 setcc），
// union 位转换绕过（bf16 位模式左移16位即 float 位模式）
__aicore__ inline float Bf16BitsToFloatC(uint16_t bits)
{
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = static_cast<uint32_t>(bits) << 16;
    return cvt.f;
}

// dav_5162：i64 setcc 后端不支持，64 位比较用双 32 位分段软件模拟：
// 高 32 位须按有符号比较（承载 int64 符号位，负数高位 0xFFFFFFFF 按无符号比恒大，
// 正负混合时方向会反转）；高位相等再比低 32 位，低 32 位须按无符号比较（借位语义），
// 将符号位翻转后用有符号比较等价实现——全程仅依赖 i32 有符号 setcc/相等/异或
__aicore__ inline bool MvGtC(int64_t a, int64_t b)
{
    const int32_t ah = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(a) >> 32));
    const int32_t bh = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(b) >> 32));
    const int32_t al = static_cast<int32_t>(static_cast<uint32_t>(a) ^ 0x80000000u);
    const int32_t bl = static_cast<int32_t>(static_cast<uint32_t>(b) ^ 0x80000000u);
    return (ah > bh) || (ah == bh && al > bl);
}

__aicore__ inline bool MvGeC(int64_t a, int64_t b)
{
    return !MvGtC(b, a);
}

// dav_5162：标量浮点比较对 ±inf 异常，浮点输入先按位判别 ±inf（纯整型位比较，
// 不经浮点比较链路）：返回 1(+inf) / -1(-inf) / 0(非 inf)
template <typename T>
__aicore__ inline int8_t InfSignC(const T& value)
{
    if constexpr (sizeof(T) == 4) {
        const uint32_t bits = *reinterpret_cast<const uint32_t*>(&value);
        if ((bits & 0x7FFFFFFFu) == 0x7F800000u) {
            return (bits & 0x80000000u) != 0 ? -1 : 1;
        }
    } else if constexpr (sizeof(T) == 2) {
        const uint16_t bits = *reinterpret_cast<const uint16_t*>(&value);
        constexpr uint16_t infBits = std::is_same_v<T, bfloat16_t> ? 0x7F80u : 0x7C00u;
        if ((bits & 0x7FFFu) == infBits) {
            return (bits & 0x8000u) != 0 ? -1 : 1;
        }
    }
    return 0;
}

template <typename X_T, typename B_T, typename Y_T, bool RIGHT>
__aicore__ inline void BinaryQuery(LocalTensor<X_T>& xLocal, LocalTensor<B_T>& boundLocal, LocalTensor<Y_T>& yLocal,
                                   uint32_t dataLen, uint16_t maxIter, uint32_t boundLength)
{
    using INDICES_T = typename std::conditional<sizeof(B_T) == 1 || sizeof(B_T) == sizeof(int16_t), uint16_t,
                                                uint32_t>::type;
    using SHIFT_T = typename std::conditional<sizeof(INDICES_T) == sizeof(int16_t), int16_t, int32_t>::type;
    using COMPUTE_T = typename std::conditional<
        std::is_same<B_T, uint8_t>::value, uint16_t,
        typename std::conditional<std::is_same<B_T, int8_t>::value, int16_t, B_T>::type>::type;
    using RegT = typename std::conditional<sizeof(COMPUTE_T) == sizeof(int64_t),
                                           Reg::RegTensor<COMPUTE_T, Reg::RegTraitNumTwo>,
                                           Reg::RegTensor<COMPUTE_T>>::type;
    __ubuf__ X_T* xPtr = (__ubuf__ X_T*)xLocal.GetPhyAddr();
    __ubuf__ B_T* boundPtr = (__ubuf__ B_T*)boundLocal.GetPhyAddr();
    __ubuf__ INDICES_T* yPtr = (__ubuf__ INDICES_T*)yLocal.GetPhyAddr();
    constexpr uint16_t onRepeatSize = GetVecLen() / sizeof(INDICES_T);
    uint16_t repeatNum = CeilDivision(dataLen, onRepeatSize);
    constexpr uint16_t dstRepeatStride = sizeof(Y_T) / sizeof(INDICES_T) * onRepeatSize;
#if (__NPU_ARCH__ == 5162)
    // dav_5162 (Ascend5162A)：向量版 BinaryQueryVF 依赖 StoreTensor 的 Reg::Interleave
    //（b64 interleaved store 路径，该架构未定义，编译不过），改为标量二分查找循环，
    // 语义与 InnerBinaryQuery 一致；按 Y_T 元素宽度写出，天然正确
    (void)repeatNum;
    (void)onRepeatSize;
    (void)dstRepeatStride;
    __ubuf__ Y_T* yOut = (__ubuf__ Y_T*)yLocal.GetPhyAddr();
    // bfloat16_t/half 的标量比较在 AICore 不允许（precision operation 编译限制），
    // 浮点窄类型经 float 中转比较（5162 后端 i64 setcc 限制）；
    // 同 InnerBinaryQuery 分支：fp_cast / 浮点(含混合)float中转 / int64 软件模拟 / 整型 int32 中转
    constexpr bool NEED_FP_CAST = (sizeof(B_T) <= 2 && !std::is_integral<B_T>::value) ||
                                  (sizeof(X_T) <= 2 && !std::is_integral<X_T>::value);
    constexpr bool HAS_FLOAT = !std::is_integral<B_T>::value || !std::is_integral<X_T>::value;
    for (uint32_t idx = 0; idx < dataLen; idx++) {
        X_T curValue = xPtr[idx];
        // ±inf 短路：浮点输入为 ±inf 时直接出桶（有限边界下 +inf→boundLength / -inf→0，
        // 与 right 取值无关），规避 5162 标量浮点比较对 ±inf 的异常结果
        if constexpr (!std::is_integral<X_T>::value) {
            const int8_t infSign = InfSignC(curValue);
            if (infSign > 0) {
                yOut[idx] = static_cast<Y_T>(boundLength);
                continue;
            }
            if (infSign < 0) {
                yOut[idx] = static_cast<Y_T>(0);
                continue;
            }
        }
        INDICES_T left = 0;
        INDICES_T right = static_cast<INDICES_T>(boundLength);
        for (uint16_t iter = 0; iter < maxIter; iter++) {
            if (left >= right) {
                break;
            }
            INDICES_T mid = left + ((right - left) >> 1);
            B_T midValue = boundPtr[mid];
            bool cond;
            if constexpr (NEED_FP_CAST) {
                // 窄浮点(bf16/half)：经 float 中转比较（5162 后端 i64 setcc 限制）
                float mv;
                float cv;
                if constexpr (std::is_same_v<B_T, bfloat16_t>) {
                    mv = Bf16BitsToFloatC(*reinterpret_cast<const uint16_t*>(&midValue));
                } else {
                    mv = static_cast<float>(midValue);
                }
                if constexpr (std::is_same_v<X_T, bfloat16_t>) {
                    cv = Bf16BitsToFloatC(*reinterpret_cast<const uint16_t*>(&curValue));
                } else {
                    cv = static_cast<float>(curValue);
                }
                if constexpr (RIGHT) {
                    cond = !(mv > cv);
                } else {
                    cond = !(mv >= cv);
                }
            } else if constexpr (HAS_FLOAT) {
                // fp32 或整型/浮点混合：统一显式经 float 中转后比较；
                // 混合类型直接比较会被 5162 后端降级（浮点侧截断为整型）导致精度错误，
                // 双方显式转 float 与 C++ 常规算术转换语义一致
                const float mv = static_cast<float>(midValue);
                const float cv = static_cast<float>(curValue);
                if constexpr (RIGHT) {
                    cond = !(mv > cv);
                } else {
                    cond = !(mv >= cv);
                }
            } else if constexpr (sizeof(B_T) == 8 || sizeof(X_T) == 8) {
                // 64位整型：i64 setcc 后端不支持，双32位软件模拟64位比较
                if constexpr (RIGHT) {
                    cond = !MvGtC(static_cast<int64_t>(midValue), static_cast<int64_t>(curValue));
                } else {
                    cond = !MvGeC(static_cast<int64_t>(midValue), static_cast<int64_t>(curValue));
                }
            } else {
                // 8/16/32位整型：统一经 int32 中转后比较（无损）
                const int32_t mv = static_cast<int32_t>(midValue);
                const int32_t cv = static_cast<int32_t>(curValue);
                if constexpr (RIGHT) {
                    cond = !(mv > cv);
                } else {
                    cond = !(mv >= cv);
                }
            }
            left = cond ? static_cast<INDICES_T>(mid + 1) : left;
            right = cond ? right : mid;
        }
        yOut[idx] = static_cast<Y_T>(left);
    }
#else
    asc_vf_call<BinaryQueryVF<X_T, B_T, Y_T, INDICES_T, SHIFT_T, COMPUTE_T, RegT, RIGHT>>(
        xPtr, boundPtr, yPtr, dataLen, repeatNum, onRepeatSize, dstRepeatStride, maxIter, boundLength);
#endif
}

} // namespace BucketizeV2
#endif // BUCKETIZE_V2_COMMON_H
