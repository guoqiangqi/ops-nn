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
 * \file group_norm_grad_tiling_common.h
 * \brief group_norm_grad 各 tiling 模板公共静态件（模板收敛公共头）
 * 已上提四件：FindNearestPower2（CalBasicBlockLoopCnt的依赖件）、CalBasicBlockLoopCnt
 * （二分折叠主块轮数）、CalCacheBufferCount（UpdataCache二分树cache层数）、GetTypeSize
 * （dtype字节数）；其余公共件随模板收敛逐步上提至此
 */
#ifndef OPS_NN_NORM_GROUP_NORM_GRAD_TILING_COMMON_H
#define OPS_NN_NORM_GROUP_NORM_GRAD_TILING_COMMON_H

#include <exe_graph/runtime/tiling_context.h>
#include <graph/utils/type_utils.h>
#include "error_util.h"
#include "register/tilingdata_base.h"

namespace optiling {
// dtype字节数（fp32=4/fp16=2/bf16=2；非法dtype输出详细错误日志并返回0）
inline uint32_t GetTypeSize(const gert::TilingContext* context, ge::DataType dtypeStr)
{
    constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
    constexpr uint32_t BFLOAT16_DTYPE_BYTES = 2;
    constexpr uint32_t FLOAT16_DTYPE_BYTES = 2;
    switch (dtypeStr) {
        case ge::DT_FLOAT:
            return FLOAT_DTYPE_BYTES;
        case ge::DT_BF16:
            return BFLOAT16_DTYPE_BYTES;
        case ge::DT_FLOAT16:
            return FLOAT16_DTYPE_BYTES;
        default:
            OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x",
                                      ge::TypeUtils::DataTypeToSerialString(dtypeStr).c_str(),
                                      "float32, float16 or bfloat16");
            return 0;
    }
}

// 严格小于value的最大2的幂（value<=1为0、<=2为1、<=4为2，此后为2^floor(log2(value-1))，
// 即LastReduceSum折叠路径的foldPoint口径）
inline int64_t FindNearestPower2(const int64_t value)
{
    constexpr int64_t CONST_ZERO = 0;
    constexpr int64_t CONST_ONE = 1;
    constexpr int64_t CONST_TWO = 2;
    constexpr int64_t CONST_FOUR = 4;
    constexpr int64_t CONST_SIXTY_THREE = 63;
    if (value <= CONST_ONE) {
        return CONST_ZERO;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_FOUR) {
        return CONST_TWO;
    } else {
        const int64_t num = value - CONST_ONE;
        const int64_t pow = CONST_SIXTY_THREE - static_cast<int64_t>(__builtin_clzl(num));
        return (CONST_ONE << pow);
    }
}

// 二分折叠主块轮数：rounds<=1时为rounds本身（rounds=1时主块即唯一整块；rounds=0时无整块、
// 主块数量为0，kernel侧以主块数量判定“没有主块也至少处理1个尾块”）
inline int64_t CalBasicBlockLoopCnt(const int64_t rounds)
{
    constexpr int64_t CONST_ONE = 1;
    return (rounds <= CONST_ONE) ? rounds : FindNearestPower2(rounds);
}

// UpdataCache二分树cache层数：主块数量n>0时为floor(log2(n))+1（主块loopIdx按floor(log2(idx+1))
// 落层，层数=最深块所在层+1）；n=0（无主块、仅尾块）时仍有1层
inline int64_t CalCacheBufferCount(const int64_t basicBlockLoopCnt)
{
    constexpr int64_t CONST_ONE = 1;
    constexpr int64_t CONST_SIXTY_FOUR = 64;
    return (basicBlockLoopCnt != 0) ? CONST_SIXTY_FOUR - __builtin_clzl(basicBlockLoopCnt) : CONST_ONE;
}
} // namespace optiling

#endif // OPS_NN_NORM_GROUP_NORM_GRAD_TILING_COMMON_H
