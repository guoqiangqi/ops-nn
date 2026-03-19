/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file bucketize_v2_struct.h
 * \brief tiling base data
 */

#ifndef BUCKETIZE_V2E_STRUCT_H
#define BUCKETIZE_V2E_STRUCT_H
class BucketizeV2TilingData {
    public:
        int64_t xSize;
        int64_t boundDtypeSize;
};
class BucketizeV2FullLoadTilingData {
    public:
        int64_t usedCoreNum;
        int64_t blockFactor;
        int64_t blockTail;
        int64_t ubFactor;
        int64_t boundBufSize;
        int64_t inUbSize;
        int64_t outUbSize;
        int64_t boundSize;
        int64_t maxIter;
};

class BucketizeV2CascadeTilingData{
    public:
        int64_t usedCoreNum;
        int64_t blockFactor;
        int64_t blockTail;
        int64_t ubFactor;
        int64_t boundBufSize;
        int64_t inUbSize;
        int64_t outUbSize;
        int64_t midOutUbSize;
        int64_t boundSize;
        int64_t sampleBoundSize;
        int64_t sampleRatio;
        int64_t outerMaxIter;
        int64_t innerMaxIter;
};
#endif