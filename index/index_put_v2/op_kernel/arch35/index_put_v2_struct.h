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
 * \file index_put_v2_struct.h
 * \brief
 */

#include "ascendc/host_api/tiling/template_argument.h"
#ifndef CANN_CUSTOM_OPS_INDEX_PUT_V2_STRUCT_H_
#define CANN_CUSTOM_OPS_INDEX_PUT_V2_STRUCT_H_

#define TPL_SCH_MODE_0 0
#define TILING_ARRAY_LEN_EIGHT 8

// 定义indexputv2自定义算子模板，目前让其支持3个bool类型的编译参数
ASCENDC_TPL_ARGS_DECL(IndexPutV2, 
    ASCENDC_TPL_BOOL_DECL(ACCUMULATE, 0, 1),
    ASCENDC_TPL_BOOL_DECL(ALL_INDEXED, 0, 1),
    ASCENDC_TPL_BOOL_DECL(KERNEL_SIMD, 0, 1),
);

// 模板选择器,根据KERNEL_SIMD的取值生成不同的模板
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(ACCUMULATE, 0, 1),
        ASCENDC_TPL_BOOL_SEL(ALL_INDEXED, 0, 1),
        ASCENDC_TPL_BOOL_SEL(KERNEL_SIMD, 0),
    ),
)

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_BOOL_SEL(ACCUMULATE, 0, 1),
        ASCENDC_TPL_BOOL_SEL(ALL_INDEXED, 0, 1),
        ASCENDC_TPL_BOOL_SEL(KERNEL_SIMD, 1),
    ),
)

// 现在先沿用simt的tilingdata
class IndexPutV2SimdTilingData {
public:
    uint64_t inputLength = 0;
    uint64_t valueLength = 0;
    uint64_t indexSize = 0;
    uint64_t inputDimNum = 0;
    uint64_t indexedDimNum = 0;
    uint64_t indexedSizesNum = 0;
    uint64_t accumulateMode = 0;
    uint64_t isSimd = 0;
    uint64_t m = 0; // value的行 = indices的维度数乘积
    uint64_t n = 0; // value的列 = 非索引轴合轴
    uint64_t normalCoreRowsNum = 0; // 正常核每个block行方向包含的元素数量
    uint64_t normalCoreColsNum = 0; // 正常核每个block列方向包含的元素数量
    uint64_t tailCoreRowsNum = 0;   // 尾核每个block行方向包含的元素数量
    uint64_t tailCoreColsNum = 0;   // 尾核每个block列方向包含的元素数量
    uint64_t blockNumInCol = 0;    // 列方向块数
    uint64_t blockNumInRow = 0;    // 行方向块数
    uint64_t rowsFactor = 0;        // 一个ub最多能够处理的value行数
    uint64_t colsFactor = 0;        // 一个ub最多能够处理的value列数
    uint64_t coreNum = 0;   // 所需核数
    uint64_t inputShape[TILING_ARRAY_LEN_EIGHT];    // 负索引处理时需要
    uint64_t indexedStrides[TILING_ARRAY_LEN_EIGHT];    // 索引轴对应步长，索引多维合一时使用
};

class IndexPutV2SimtTilingData {
public:
    uint64_t inputLength = 0;
    uint64_t outputLength = 0;
    uint64_t indexSize = 0;
    uint64_t inputDimNum = 0;
    uint64_t indexedDimNum = 0;
    uint64_t indexedSizesNum = 0;
    uint64_t accumulateMode = 0;
    uint64_t inputShape[TILING_ARRAY_LEN_EIGHT];

};
#endif // INDEX_PUT_V2_STRUCT_H
