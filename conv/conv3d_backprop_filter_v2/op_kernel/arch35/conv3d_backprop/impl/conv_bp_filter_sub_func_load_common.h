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
 * \file conv_bp_filter_sub_func_load_common.h
 * \brief Common definitions for conv3d backprop filter load functions
 */

#ifndef CONV3D_BP_FILTER_SUB_FUNC_LOAD_COMMON_H
#define CONV3D_BP_FILTER_SUB_FUNC_LOAD_COMMON_H

namespace ConvolutionBackpropFunc {

using AscendC::Dn2NzParams;
using AscendC::Nd2NzParams;

struct Out2L1ScalarParams {
    // to L1A
    bool isLoad2L1A{false};
    bool isLastMAL1{false};
    bool isFreeAL1{false};
    uint64_t out2A1SrcAddr{0};

    // to L1B
    bool isLoad2L1B{false};
    bool isFreeBL1{false};
    uint64_t out2B1SrcAddr{0};
    uint32_t singleShapeHi{0};
    uint32_t singleShapeWi{0};
};

struct B1HiCopyParams {
    uint32_t b1SrcHi{0};
    uint32_t hiCopyLen{0};
    uint32_t padUp{0};
    uint32_t hiUpValidOffset{0};
};

struct A1L1Params {
    uint64_t alignedL1UseKa{0};
    uint64_t alignedL1UseM{0};
};

// A6(9201/9202) GM→L1 MTE2 PreAllocation：4 参重载仅 A6 有函数体（非 A6 平台编译通过但
// 函数体为空、搬运不发生，不可裸调），故非 A6 编译期回退 3 参；preAllocFlag 为 host 侧
// tiling 开关（IsSocVersion960 置位），预读与 L1 半区背压同步链（Alloc/EnQue 的
// MTE1_MTE2/MTE2_MTE1 事件）兼容（ASW/DLoad 同构）
template <typename T>
__aicore__ inline void DataCopyGm2L1PreAlloc(const AscendC::LocalTensor<T>& dst,
                                              const AscendC::GlobalTensor<T>& src, const Dn2NzParams& params,
                                              bool preAllocFlag)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::DataCopy(dst, src, params, preAllocFlag);
#else
    AscendC::DataCopy(dst, src, params);
#endif
}

template <typename T>
__aicore__ inline void DataCopyGm2L1PreAlloc(const AscendC::LocalTensor<T>& dst,
                                              const AscendC::GlobalTensor<T>& src, const Nd2NzParams& params,
                                              bool preAllocFlag)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::DataCopy(dst, src, params, preAllocFlag);
#else
    AscendC::DataCopy(dst, src, params);
#endif
}

template <typename T>
__aicore__ inline void DataCopyGm2L1PreAlloc(const AscendC::LocalTensor<T>& dst,
                                              const AscendC::GlobalTensor<T>& src, uint32_t calCount,
                                              bool preAllocFlag)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::DataCopy(dst, src, calCount, preAllocFlag);
#else
    AscendC::DataCopy(dst, src, calCount);
#endif
}

__aicore__ inline uint64_t Ceil(uint64_t a, uint32_t b)
{
    if (b == 0) {
        // 处理除数为0的情况，直接返回a
        return a;
    }

    return (a + b - 1) / b;
}

template <class Intf>
__aicore__ inline void InitZeroValue(Intf* self, const LocalTensor<typename Intf::SrcT>& buf)
{
    uint32_t len = buf.GetSize() * sizeof(typename Intf::SrcT);
    constexpr int32_t SHIFT_BITS_5 = 5;

    AscendC::InitConstValueParams<typename Intf::SrcT> initConstValueParams;
    initConstValueParams.repeatTimes = 1;
    initConstValueParams.blockNum = len >> SHIFT_BITS_5; // 除以blockSize
    initConstValueParams.dstGap = 0;
    initConstValueParams.initValue = (typename Intf::SrcT)(0);
    Fill(buf, initConstValueParams);

    PipeBarrier<PIPE_MTE2>();
}

} // namespace ConvolutionBackpropFunc

#endif
