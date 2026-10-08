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
 * \file dec_enc_fused_kernel_tiling_def.h
 * \brief kernel UT 里 GET_TILING_DATA 的实现
 *
 * cmake/ut.cmake 的 AddOpTestCase 在这个文件存在时会**强制包含它并跳过"从 tiling .so
 * 生成一份头"那条路**。真实构建里 GET_TILING_DATA 由 CANN 的那套机制提供，UT 构建里
 * 没有，所以这里得自己给一个 —— 只给结构体不给宏，编译会报
 * "GET_TILING_DATA was not declared in this scope"。
 *
 * **结构体不在这里重新定义**，直接用 kernel 自己那份 device 镜像。同仓 fused_conv2d
 * 的对应文件是手抄的，这里不手抄：手抄等于让仓里存三份同样的字段表（host 的
 * TILING_DATA_DEF、device 的 struct、UT 的手抄件），而任意两份飘了都不会报错，只会让
 * UT 和真 kernel 对同一段字节有不同的解释 —— UT 于是可能"通过"一个在板上必然错的
 * 布局。引用一份就不可能飘。
 */

#ifndef DEC_ENC_FUSED_KERNEL_TILING_DEF_H
#define DEC_ENC_FUSED_KERNEL_TILING_DEF_H

#include <cstdint>

#include "securec.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#include "arch35/dec_enc_fused_kernel_struct.h"

inline void InitTilingData(uint8_t* tiling, DecEncFusedKernelTilingData* constData)
{
    if (constData != nullptr && tiling != nullptr) {
        memcpy_s(constData, sizeof(DecEncFusedKernelTilingData), tiling, sizeof(DecEncFusedKernelTilingData));
    }
}

#define GET_TILING_DATA(tilingData, tilingArg) \
    DecEncFusedKernelTilingData tilingData;    \
    InitTilingData(tilingArg, &tilingData)

#endif // DEC_ENC_FUSED_KERNEL_TILING_DEF_H
