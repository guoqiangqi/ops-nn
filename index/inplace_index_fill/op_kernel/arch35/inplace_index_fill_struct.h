/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file inplace_index_fill_struct.h
 * \brief
 */

#ifndef INPLACE_INDEX_FILL_STRUCT_H_
#define INPLACE_INDEX_FILL_STRUCT_H_

namespace InplaceIndexFill {
class InplaceIndexFillSimtTilingData {
public:
    int64_t tilingKeySimt;
    int64_t p;  // x在dim轴前面的轴维度乘积
    int64_t n;  // dim轴的维度
    int64_t q;  // x在dimi后面的轴维度乘积
    int64_t indicesNum; // indices的长度
    int64_t totalDataSize;  // 需处理的总数据量
    int64_t usedCoreNum;    // 使用核个数
    int64_t perBlockData;   // 核处理的数据量
    int64_t tailBlockData;  // 尾核处理的数据量
    int64_t threadNum;      // 核内处理线程数
};

class InplaceIndexFillSimdTilingData {
public:
    int64_t tilingKey;
    int64_t p;   // x在dim轴前面的维度乘积
    int64_t n;   // dim轴的维度
    int64_t q;   // x在dim轴后面的轴维度乘积
    int64_t m;   //indicesNum

    int64_t perBlockData;
    int64_t tailBlockData;
    int64_t tailBlockNum;
    int64_t qBlockFactor;
    int64_t qUsedCoreNum;
    int64_t usedCoreNum;

    //UB参数
    int64_t qBufferSize;
    int64_t indicesBufferSize;
    int64_t indicesUbFactor;
    int64_t qUbFactor;
    int64_t qLoopSize;
    int64_t qUbTailFactor;
};

}   // namspace InplaceIndexFill
#endif //INPLACE_INDEX_FILL_STRUCT_H_
