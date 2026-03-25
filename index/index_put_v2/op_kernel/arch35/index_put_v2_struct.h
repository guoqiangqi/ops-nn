// /**
//  * Copyright (c) 2026 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// /*!
//  * \file index_put_v2_struct.h
//  * \brief
//  */

// #include "ascendc/host_api/tiling/template_argument.h"
// #ifndef CANN_CUSTOM_OPS_INDEX_PUT_V2_STRUCT_H_
// #define CANN_CUSTOM_OPS_INDEX_PUT_V2_STRUCT_H_

// #define TILING_ARRAY_LEN_EIGHT 8

// class IndexPutV2SimdTilingData {
// public:
//     int64_t inputLength = 0;
//     int64_t valueLength = 0;
//     int64_t inputDimNum = 0;
//     int64_t indexedSizesNum = 0;    // indexed_size单一维度的维度数量
//     int64_t indexedDimNum = 0;      // 索引轴数量
//     int64_t nonIndexedDimNum = 0;   // 非索引轴数量
//     int64_t accumulateMode = 0;
//     int64_t indexedLength = 0;      // value的行 = indices的维度数乘积
//     int64_t nonIndexedLength = 0; // value的列 = 非索引轴合轴
//     int64_t normalCoreRowsNum = 0; // 正常核每个block行方向包含的元素数量
//     int64_t normalCoreColsNum = 0; // 正常核每个block列方向包含的元素数量
//     int64_t tailCoreRowsNum = 0;   // 尾核每个block行方向包含的元素数量
//     int64_t tailCoreColsNum = 0;   // 尾核每个block列方向包含的元素数量
//     int64_t blockNumInCol = 0;    // 列方向块数
//     int64_t blockNumInRow = 0;    // 行方向块数
//     int64_t rowsFactor = 0;        // 一个ub最多能够处理的value行数
//     int64_t colsFactor = 0;        // 一个ub最多能够处理的value列数
//     int64_t coreNum = 0;   // 所需核数
//     int64_t inputShape[TILING_ARRAY_LEN_EIGHT];    // 负索引处理时需要
//     int64_t indexedStrides[TILING_ARRAY_LEN_EIGHT];    // 索引轴对应步长，索引多维合一时使用
// };

// #endif // INDEX_PUT_V2_STRUCT_H
