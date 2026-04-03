/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_operator_dump_tensor_intf_impl.h
 * \brief
 */
#ifndef ASCENDC_MODULE_OPERATOR_DUMP_TENSOR_INTERFACE_IMPL_H
#define ASCENDC_MODULE_OPERATOR_DUMP_TENSOR_INTERFACE_IMPL_H
#include "kernel_tensor.h"

#if __NPU_ARCH__ == 1001
#include "dav_c100/kernel_operator_dump_tensor_impl.h"
#elif __NPU_ARCH__ == 2002
#include "dav_m200/kernel_operator_dump_tensor_impl.h"
#elif __NPU_ARCH__ == 2201
#include "dav_c220/kernel_operator_dump_tensor_impl.h"
#elif __NPU_ARCH__ == 3002
#include "dav_m300/kernel_operator_dump_tensor_impl.h"
#elif defined(__DAV_C310__) || defined(__DAV_310R6__)
#include "dav_c310/kernel_operator_dump_tensor_impl.h"
#elif (__NPU_ARCH__ == 5102)
#include "dav_m510/kernel_operator_dump_tensor_impl.h"
#elif (__NPU_ARCH__ == 2103)
#include "dav_l210/kernel_operator_dump_tensor_impl.h"
#elif (__NPU_ARCH__ == 3003)
#include "dav_l300/kernel_operator_dump_tensor_impl.h"
#elif (__NPU_ARCH__ == 3103)
#include "dav_l310/kernel_operator_dump_tensor_impl.h"
#elif (__NPU_ARCH__ == 3113)
#include "dav_l311/kernel_operator_dump_tensor_impl.h"
#elif (__NPU_ARCH__ == 5101)
#include "dav_l510/kernel_operator_dump_tensor_impl.h"
#endif

#ifdef ASCENDC_CPU_DEBUG
#include <cstdio>
#include <utility>
#endif

namespace AscendC {
template <typename T>
__aicore__ inline void DumpTensor(const LocalTensor<T> &tensor, uint32_t desc, uint32_t dumpSize)
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2103) || (__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3113) || \
    (__NPU_ARCH__ == 3103) || (__NPU_ARCH__ == 5101))
#else
    ASCENDC_ASSERT((false), {KERNEL_LOG(KERNEL_ERROR, "DumpTensor is not supported in cpu mode.");});
#endif
#ifdef ASCENDC_DUMP
    DumpTensorLocal2GMImpl(tensor, desc, dumpSize);
#endif
    return;
}
template <typename T>
__aicore__ inline void DumpTensor(const GlobalTensor<T>& tensor, uint32_t desc, uint32_t dumpSize)
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2103) || (__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3113) || \
    (__NPU_ARCH__ == 3103) || (__NPU_ARCH__ == 5101))
#else
    ASCENDC_ASSERT((false), {KERNEL_LOG(KERNEL_ERROR, "DumpTensor is not supported in cpu mode.");});
#endif
#ifdef ASCENDC_DUMP
    DumpTensorGM2GMImpl(tensor, desc, dumpSize);
#endif
    return;
}
template <typename T>
__aicore__ inline void DumpTensor(const GlobalTensor<T>& tensor, uint32_t desc, uint32_t dumpSize, const ShapeInfo& shapeInfo)
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2103) || (__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3113) || \
    (__NPU_ARCH__ == 3103) || (__NPU_ARCH__ == 5101))
#else
    ASCENDC_ASSERT((false), {KERNEL_LOG(KERNEL_ERROR, "DumpTensor is not supported in cpu mode.");});
#endif
#ifdef ASCENDC_DUMP
    DumpShapeImpl(shapeInfo);
    DumpTensorGM2GMImpl(tensor, desc, dumpSize);
#endif
    return;
}
template <typename T>
__aicore__ inline void DumpTensor(const LocalTensor<T>& tensor, uint32_t desc, uint32_t dumpSize, const ShapeInfo& shapeInfo)
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2103) || (__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3113) || \
    (__NPU_ARCH__ == 3103) || (__NPU_ARCH__ == 5101))
#else
    ASCENDC_ASSERT((false), {KERNEL_LOG(KERNEL_ERROR, "DumpTensor is not supported in cpu mode.");});
#endif
#ifdef ASCENDC_DUMP
    DumpShapeImpl(shapeInfo);
    DumpTensorLocal2GMImpl(tensor, desc, dumpSize);
#endif
    return;
}

template <typename T>
__aicore__ inline void DumpAccChkPoint(const LocalTensor<T> &tensor, uint32_t index, uint32_t countOff, uint32_t dumpSize)
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2103) || (__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3113) || \
    (__NPU_ARCH__ == 3103) || (__NPU_ARCH__ == 5101))
#else
    ASCENDC_ASSERT((false), {KERNEL_LOG(KERNEL_ERROR, "DumpAccChkPoint is not supported in cpu mode.");});
#endif
#if defined(ASCENDC_DUMP) || defined(ASCENDC_ACC_DUMP)
    if (countOff > tensor.GetSize()) {
        ASCENDC_ASSERT((false),
            { KERNEL_LOG(KERNEL_ERROR, "tensor offset [%d] exceeds limit [%d]",
                        countOff, tensor.GetSize()); });
        return;
    }
    LocalTensor<T> tmpTensor = tensor[countOff];
    DumpTensorLocal2GMImpl(tmpTensor, index, dumpSize);
#endif
    return;
}
template <typename T>
__aicore__ inline void DumpAccChkPoint(const GlobalTensor<T> &tensor, uint32_t index, uint32_t countOff, uint32_t dumpSize)
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2103) || (__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3113) || \
    (__NPU_ARCH__ == 3103) || (__NPU_ARCH__ == 5101))
#else
    ASCENDC_ASSERT((false), {KERNEL_LOG(KERNEL_ERROR, "DumpAccChkPoint is not supported in cpu mode.");});
#endif
#if defined(ASCENDC_DUMP) || defined(ASCENDC_ACC_DUMP)
    if (countOff > tensor.GetSize()) {
        ASCENDC_ASSERT((false),
            { KERNEL_LOG(KERNEL_ERROR, "tensor offset [%d] exceeds limit [%d]",
                        countOff, tensor.GetSize()); });
        return;
    }
    GlobalTensor<T> tmpTensor = tensor[countOff];
    DumpTensorGM2GMImpl(tmpTensor, index, dumpSize);
#endif
    return;
}

#ifdef __NPU_DEVICE__
template <class... Args>
__aicore__ inline void PRINTF(__gm__ const char* fmt, Args&&... args)
{
#ifdef ASCENDC_DUMP
    PrintfImpl(DumpType::DUMP_SCALAR, fmt, args...);
#endif
}
template <class... Args>
__aicore__ inline void printf(__gm__ const char* fmt, Args&&... args)
{
#ifdef ASCENDC_DUMP
    PrintfImpl(DumpType::DUMP_SCALAR, fmt, args...);
#endif
}

#else

#ifdef ASCENDC_CPU_DEBUG
using ::printf;

template<typename... Args>
inline auto PRINTF(Args&&... args) -> decltype(printf(std::forward<Args>(args)...))
{
#ifdef ASCENDC_DUMP
    return printf(std::forward<Args>(args)...);
#else
    return 0;
#endif
}

#ifdef __NPU_HOST__
template <class... Args>
inline void PRINTF(const char* fmt, Args&&... args)
{
#ifdef ASCENDC_DUMP
    PrintfImpl(DumpType::DUMP_SCALAR, fmt, args...);
#endif
}
#endif //__NPU_HOST__

#else
template <class... Args>
__aicore__ inline void PRINTF(__gm__ const char* fmt, Args&&... args)
{
#ifdef ASCENDC_DUMP
    PrintfImpl(DumpType::DUMP_SCALAR, fmt, args...);
#endif
}

template <class... Args>
__aicore__ inline void printf(__gm__ const char* fmt, Args&&... args)
{
#ifdef ASCENDC_DUMP
    PrintfImpl(DumpType::DUMP_SCALAR, fmt, args...);
#endif
}
#endif // ASCENDC_CPU_DEBUG
#endif // __NPU_DEVICE__

template <class... Args>
__aicore__ inline void AssertImpl(__gm__ const char* fmt, Args&&... args)
{
#ifdef ASCENDC_DUMP
#ifdef ASCENDC_DUMP_ASSERT_ONLY
    if (g_dumpAddrAssertOnlyReserved == nullptr) {
        InitDump(g_mixFlagAssertOnlyReserved, ONE_CORE_DUMP_SIZE);
    } else {
        InitDump(g_mixFlagAssertOnlyReserved, g_dumpAddrAssertOnlyReserved, ONE_CORE_DUMP_SIZE);
    }
#endif
    PrintfImpl(DumpType::DUMP_ASSERT, fmt, args...);
#else
    return;
#endif
}

// for auto open ASCENDC_DUMP macros
#ifdef __CHECK_FEATURE_AT_PRECOMPILE
#if !defined(__NPU_HOST__) && !defined(__NPU_DEVICE__)
#define DumpTensor(...)            \
    do {                           \
        ENABLE_PRINTF();           \
        ENABLE_PRINTF_DUMP_SIZE(); \
    } while (0)

#define DumpAccChkPoint(...)       \
    do {                           \
        ENABLE_PRINTF();           \
        ENABLE_PRINTF_DUMP_SIZE(); \
    } while (0)

#define printf(...)                \
    do {                           \
        ENABLE_PRINTF();           \
        ENABLE_PRINTF_DUMP_SIZE(); \
    } while (0)

#define PRINTF(...)                \
    do {                           \
        ENABLE_PRINTF();           \
        ENABLE_PRINTF_DUMP_SIZE(); \
    } while (0)
#endif
#endif


__aicore__ inline void PrintTimeStamp(uint32_t descId)
{
#ifdef ASCENDC_TIME_STAMP_ON  // 打点开关宏
    DumpTimeStampImpl(descId);
#endif
}


}  // namespace AscendC
#endif  // END OF ASCENDC_MODULE_OPERATOR_DUMP_TENSOR_INTERFACE_IMPL_H

