/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file kernel_micro_datatype_impl.h
 * \brief
 */
#ifndef ASCENDC_MODULE_MICRO_DATATYPE_IMPL_H
#define ASCENDC_MODULE_MICRO_DATATYPE_IMPL_H

#include "kernel_utils.h"

namespace AscendC {
namespace MicroAPI {
template <typename T> struct TypeGet;

template <> struct TypeGet<complex32> {
    // only for passing compilation, T is actually ineffective here
    using T = vector_u32;
};

template <> struct TypeGet<complex64> {
    // only for passing compilation, T is actually ineffective here
    using T = vector_u64;
};

template <> struct TypeGet<uint64_t> {
    using T = vector_u64;
};
template <> struct TypeGet<int64_t> {
    using T = vector_s64;
};
template <> struct TypeGet<uint32_t> {
    using T = vector_u32;
};
template <> struct TypeGet<int32_t> {
    using T = vector_s32;
};
template <> struct TypeGet<float> {
    using T = vector_f32;
};
template <> struct TypeGet<uint16_t> {
    using T = vector_u16;
};
template <> struct TypeGet<half> {
    using T = vector_f16;
};
template <> struct TypeGet<bfloat16_t> {
    using T = vector_bf16;
};
template <> struct TypeGet<int16_t> {
    using T = vector_s16;
};
template <> struct TypeGet<uint8_t> {
    using T = vector_u8;
};
template <> struct TypeGet<int8_t> {
    using T = vector_s8;
};

template <> struct TypeGet<hifloat8_t> {
    using T = vector_hif8;
};

template <> struct TypeGet<fp8_e4m3fn_t> {
    using T = vector_f8e4m3;
};

template <> struct TypeGet<fp8_e5m2_t> {
    using T = vector_f8e5m2;
};

template <> struct TypeGet<fp4x2_e2m1_t> {
    using T = vector_f4e2m1x2;
};

template <> struct TypeGet<fp4x2_e1m2_t> {
    using T = vector_f4e1m2x2;
};

template <> struct TypeGet<int4x2_t> {
    using T = vector_s4x2;
};

template <> struct TypeGet<bool> {
    using T = vector_s8;
};
} // namespace MicroAPI
} // namespace AscendC
#endif // ASCENDC_MODULE_MICRO_DATATYPE_IMPL_H
