/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_bp_config_base.h
 * \brief
 */

#ifndef CONV3D_BP_CONFIG_ADVANCE_H
#define CONV3D_BP_CONFIG_ADVANCE_H

#include "conv3d_bp_util.h"

using namespace AscendC;

namespace Convolution3DBackprop {

enum class CubeFormat : uint8_t {
    NDC1HWC0,
    NDHWC,
    NCDHW,
    DHWCN,
    FRACTALZ_3D,
    ND,
    UNSUPPORT,
};

template <typename T>
struct GetDstType {
    using Type = T;
};

template <>
struct GetDstType<float> {
    using Type = float;
};

template <>
struct GetDstType<half> {
    using Type = float;
};

template <>
struct GetDstType<int8_t> {
    using Type = int32_t;
};

template <>
struct GetDstType<hifloat8_t> {
    using Type = float;
};

template <>
struct GetDstType<fp8_e4m3fn_t> {
    using Type = float;
};

template <>
struct GetDstType<bfloat16_t> {
    using Type = float;
};

// ConvType，定义卷积输入输出对象的属性
template <TPosition POSITION, CubeFormat FORMAT, typename T>
struct ConvType {
    constexpr static TPosition pos = POSITION;    // Convolution输入或输出时的scope
    constexpr static CubeFormat format = FORMAT;  // Convolution输入或者输出的format
    using Type = T;                               // Convolution输入或输出的数据类型
};

enum class B2Condition : uint8_t {
    NO_TRANSPOSE_NO_REVERSE = 0,
    TRANSPOSE_AND_REVERSE,
    REVERSE_ONLY,
    TRANSPOSE_ONLY
};

enum class GroupMode : uint8_t {
    GROUP_MODE_ORIGIN = 0,
    GROUP_MODE_ENLARGE,
};

enum class KernelSplitMode : uint8_t {
    NO_SPLIT_KERNEL = 0,
    SPLIT_KERNEL_HW,
    SPLIT_KERNEL_H
};

enum class B1Condition : uint8_t {
    LOAD_ORIGIN = 0,
    LOAD_NO_HK,
    LOAD_NO_HWK
};

struct Conv3dConfig {
    B2Condition loadB2Condition = B2Condition::TRANSPOSE_AND_REVERSE;
    KernelSplitMode kernelSplitMode = KernelSplitMode::NO_SPLIT_KERNEL;
    GroupMode groupMode = GroupMode::GROUP_MODE_ORIGIN;
    B1Condition loadB1Condition = B1Condition::LOAD_ORIGIN;
    bool enableC04Flag = false;
};

// 该函数提供默认的模板参数，完成最基本的算子功能场景，尽量泛化
__aicore__ constexpr Conv3dConfig GetDefaultConfig()
{
    return {
        .loadB2Condition = B2Condition::TRANSPOSE_AND_REVERSE,
        .kernelSplitMode = KernelSplitMode::NO_SPLIT_KERNEL,
        .groupMode = GroupMode::GROUP_MODE_ORIGIN,
        .loadB1Condition = B1Condition::LOAD_ORIGIN,
        .enableC04Flag = false,
    };
}

constexpr Conv3dConfig CONV3D_CFG_DEFAULT = GetDefaultConfig();

// 打包字段，内部实现的上下文，包含了用户构造的ConvBpParam
template <class A, class B, class C, class D, class E>
struct ConvBpContext {
    using xType = A;
    using cType = C;
    using dType = D;
    using eType = E;
    using SrcT = typename A::Type;
    using SrcAT = typename A::Type;
    using SrcBT = typename C::Type;
    using DstT = typename D::Type;
    using BiasT = typename E::Type;
    using L0cT = typename GetDstType<SrcT>::Type;

    constexpr static auto formatA = A::format;
    constexpr static auto formatB = B::format;
    constexpr static auto formatC = C::format;
    constexpr static auto formatD = D::format;
    constexpr static auto formatE = E::format;

    constexpr static auto posA = A::pos;
    constexpr static auto posB = B::pos;
    constexpr static auto posC = C::pos;
    constexpr static auto posD = D::pos;
    constexpr static auto posE = E::pos;

    using ContextData = struct _ {
        __aicore__ inline _() {}
    };
};
}  // namespace Convolution3DBackprop
#endif
