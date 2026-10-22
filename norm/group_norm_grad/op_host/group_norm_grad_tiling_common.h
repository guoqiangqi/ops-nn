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
 * \brief group_norm_grad tiling 公共静态函数（从split_c_per_g模板收敛，供各regbase tiling复用）
 */
#ifndef OPS_NN_NORM_GROUP_NORM_GRAD_TILING_COMMON_H
#define OPS_NN_NORM_GROUP_NORM_GRAD_TILING_COMMON_H

#include "op_host/tiling_base.h"

namespace optiling {
// split_cperg家族的HW全载上限（可调节参数，small_hw/big_hw的路由边界，两模板共用必须一致）：
// small_hw要求单通道HW整行入UB，该值既是可行性边界（fp32下6*HW*4+预留<=UB），也约束性能
// 边界（超长行让位big_hw的HW分块路径更优），按目标平台UB与性能需求调整
constexpr int64_t SPLIT_C_PER_G_HW_MAX = 8192;

// bigNG重计算模板（优先级300）的CperG承接下限（可调节参数，路由边界，双侧共用必须一致）：
// mix模板让位条件与bigNG模板IsCapable门限共同引用——CperG超过该值且g_full_load不可行时
// mix返回false（落bigNG承接NG分核重计算路径）；取值与算子文档承载上限C/group<=8000对齐
constexpr int64_t BIG_NG_CPERG_MIN = 8000;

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

// 不超过value的最近二次幂（0/1/2/4...；value<=1时为0）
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

// 二分树cache层索引：idx与idx+1异或的置位数-1
inline int64_t GetCacheID(const int64_t idx)
{
    constexpr int64_t CONST_ONE = 1;
    return __builtin_popcountll(idx ^ (idx + CONST_ONE)) - CONST_ONE;
}

// 二分折叠参数（与GroupNormGradRegBaseMixTiling::CalBinaryParams一致，供二分折叠VF使用）：
// binaryQuotient为折叠前半段长度，binaryK为前半段内部折叠层数，binaryLastNum为最终尾段长度
inline void CalBinaryParams(const int64_t reduceNum, const uint32_t vectorLen, int64_t& binaryQuotient,
                            uint32_t& binaryK, uint32_t& binaryLastNum)
{
    constexpr uint16_t BINARY_ADD_COEF = 2;
    binaryQuotient = vectorLen;
    while (binaryQuotient < reduceNum) {
        binaryQuotient *= BINARY_ADD_COEF;
    }
    binaryQuotient /= BINARY_ADD_COEF;                     // 二分折叠之后的长度
    int64_t quotientVcaddNum = binaryQuotient / vectorLen; // 预留空间大小，存放二分折叠临时变量
    if (quotientVcaddNum <= vectorLen) {
        binaryLastNum = static_cast<uint32_t>(quotientVcaddNum);
        binaryK = 0;
    } else {
        auto binaryAddNum = quotientVcaddNum / vectorLen;
        binaryK = __builtin_ctzl(binaryAddNum);
        binaryLastNum = vectorLen;
    }
}
} // namespace optiling
#endif // OPS_NN_NORM_GROUP_NORM_GRAD_TILING_COMMON_H
