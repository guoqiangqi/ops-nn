/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_rot_quant.cpp
 * \brief ConvRotQuant算子Kernel实现文件
 */

#include "kernel_operator.h"
#include "conv_rot_quant.h"

using namespace AscendC;
using namespace ConvRotQuantOpt;

/*========================================
 * Kernel链接宏
 *========================================*/

#ifdef __CCE_KT_TEST__
#define KERNEL_LINKAGE static
#else
#define KERNEL_LINKAGE extern "C"
#endif

/*========================================
 * Kernel入口函数
 *========================================*/

/**
 * \brief ConvRotQuant算子的Kernel入口函数
 *
 * @param x        输入x的Global Memory地址 [M, K], 类型为BF16
 * @param rot      输入rot的Global Memory地址 [K, N], 类型为BF16
 * @param y        输出y的Global Memory地址 [M, N], 类型为INT4或INT8
 * @param scale    输出scale的Global Memory地址 [M], 类型为FLOAT
 * @param workSpace 用户workspace地址
 * @param tiling   Tiling数据地址
 */
KERNEL_LINKAGE __global__ __aicore__ void conv_rot_quant(
    GM_ADDR x,
    GM_ADDR rot,
    GM_ADDR y,
    GM_ADDR scale,
    GM_ADDR workSpace,
    GM_ADDR tiling)
{
    // 参数有效性检查
    if (x == nullptr || rot == nullptr || y == nullptr || scale == nullptr) {
        return;
    }

    // 获取用户workspace
    GM_ADDR userWorkspace = GetUserWorkspace(workSpace);
    if (userWorkspace == nullptr) {
        return;
    }

    // 解析Tiling数据
    GET_TILING_DATA(tilingData, tiling);

    // dstType: 0=BF16 -> INT8, 1=BF16 -> INT4
    if (tilingData.dstType == 0) {
        // BF16 -> INT8
        ConvRotQuant<bfloat16_t, int8_t> op;
        op.Init(&tilingData);
        op.SetTensor(x, rot, y, scale);
        op.Process();
    } else {
        // BF16 -> INT4
        ConvRotQuant<bfloat16_t, int4b_t> op;
        op.Init(&tilingData);
        op.SetTensor(x, rot, y, scale);
        op.Process();
    }
}