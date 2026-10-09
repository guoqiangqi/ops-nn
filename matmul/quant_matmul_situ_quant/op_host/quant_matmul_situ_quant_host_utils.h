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
 * \file quant_matmul_situ_quant_host_utils.h
 * \brief Index/常量定义：与 QuantMatmulSituQuant 同源，把 activation_type 换成 situ 相关属性。
 */

#ifndef QUANT_MATMUL_SITU_QUANT_HOST_UTILS_H
#define QUANT_MATMUL_SITU_QUANT_HOST_UTILS_H

#include <map>

namespace QuantMatmulSituQuantTilingConstant {
constexpr uint32_t X1_INDEX = 0;
constexpr uint32_t X2_INDEX = 1;
constexpr uint32_t BIAS_INDEX = 2;
constexpr uint32_t X1_SCALE_INDEX = 3;
constexpr uint32_t X2_SCALE_INDEX = 4;

constexpr uint32_t Y_OUTPUT_INDEX = 0;
constexpr uint32_t Y_SCALE_OUTPUT_INDEX = 1;

constexpr uint32_t ATTR_INDEX_TRANSPOSE_X1 = 0;
constexpr uint32_t ATTR_INDEX_TRANSPOSE_X2 = 1;
constexpr uint32_t ATTR_INDEX_GROUP_SIZE = 2;
constexpr uint32_t ATTR_INDEX_SITU_TYPE = 3;
constexpr uint32_t ATTR_INDEX_ACTIVATE_LEFT = 4;
constexpr uint32_t ATTR_INDEX_BETA = 5;
constexpr uint32_t ATTR_INDEX_LINEAR_BETA = 6;
constexpr uint32_t ATTR_INDEX_Y_DTYPE = 7;
constexpr uint32_t ATTR_INDEX_QUANT_MODE = 8;
constexpr uint32_t ATTR_INDEX_ROUND_MODE = 9;
constexpr uint32_t ATTR_INDEX_SCALE_ALG = 10;
constexpr uint32_t ATTR_INDEX_DST_TYPE_MAX = 11;

constexpr uint32_t ATTR_INDEX_NUMBERS = 12;

constexpr size_t LAST_FIRST_DIM_INDEX = 1;
constexpr size_t LAST_SECOND_DIM_INDEX = 2;
constexpr size_t LAST_THIRD_DIM_INDEX = 3;
constexpr size_t LAST_FOURTH_DIM_INDEX = 4;

constexpr uint32_t X1_MINIMUM_DIMENSION_LENGTH = 2;
constexpr uint32_t X2_MINIMUM_DIMENSION_LENGTH = 2;
constexpr uint32_t X1_MAXIMUM_DIMENSION_LENGTH = 6;
constexpr uint32_t X2_MAXIMUM_DIMENSION_LENGTH = 6;

constexpr uint32_t MX_X1_SCALE_DIM = 3;
constexpr uint32_t MX_X2_SCALE_DIM = 3;
constexpr uint64_t GROUP_MKN_BIT_SIZE = 0xFFFF;
// situ 通路只做 MX(fp8 e8m0) 量化：与 tensor 仓 common_utils.h 的 MXFP_* 保持一致
constexpr uint64_t MXFP_BASEK_FACTOR = 64UL;
constexpr uint64_t MXFP_DIVISOR_SIZE = 64UL;
constexpr uint64_t MXFP_MULTI_BASE_SIZE = 2UL;

constexpr uint64_t MX_BASEN_ALIGN = 32UL;
constexpr uint64_t CUBE_BLOCK = 16UL;

// ---- Situ 专有常量 ----
// situ_type 唯一合法取值：当前 epilogue 只实现 SiTU 一种数学核
constexpr const char* SITU_TYPE_SITU = "situ";
// concat 因子：x2 融合权重全宽 = 2 * 输出半宽，kernel 侧 CONCAT_N_FACTOR 同值
constexpr uint64_t SITU_CONCAT_N_FACTOR = 2UL;
// epilogue 硬帽（双半 concat 帧一次喂入上限），与 tensor 仓 BlockEpilogueSituMxQuant::MAX_SINGLE_MN 对齐
constexpr uint64_t SITU_MAX_SINGLE_MN = 64UL * 256UL;
// concat 帧单行 fp32 对齐粒度：ceil(baseN, ONE_BLK_SIZE/sizeof(float)) == ceil(baseN, 8)
constexpr uint64_t SITU_HALF_N_UB_ALIGN = 8UL;
} // namespace QuantMatmulSituQuantTilingConstant
#endif
