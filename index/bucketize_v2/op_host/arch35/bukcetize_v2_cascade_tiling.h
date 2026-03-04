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
 * \file bukcetize_v2_full_load_tiling
 * \brief 
 */

#ifndef CANN_BUCKETIZE_V2_CASCADE_TILING_H
#define CANN_BUCKETIZE_V2_CASCADE_TILING_H

#include "bucketize_v2_tiling.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(BucketizeV2CascadeTilingData)
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, blockFactor);
TILING_DATA_FIELD_DEF(int64_t, blockTail);
TILING_DATA_FIELD_DEF(int64_t, ubFactor);
TILING_DATA_FIELD_DEF(int64_t, boundBufSize);
TILING_DATA_FIELD_DEF(int64_t, inUbSize);
TILING_DATA_FIELD_DEF(int64_t, outUbSize);
TILING_DATA_FIELD_DEF(int64_t, midOutUbSize);
TILING_DATA_FIELD_DEF(int64_t, boundSize);
TILING_DATA_FIELD_DEF(int64_t, sampleBoundSize);
TILING_DATA_FIELD_DEF(int64_t, sampleRatio);
TILING_DATA_FIELD_DEF(int64_t, outerMaxIter);
TILING_DATA_FIELD_DEF(int64_t, innerMaxIter);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BucketizeV2_411110, BucketizeV2CascadeTilingData);
REGISTER_TILING_DATA_CLASS(BucketizeV2_411111, BucketizeV2CascadeTilingData);
class BucketizeV2CascadeTiling : public BucketizeV2BaseTiling {
public:
    explicit BucketizeV2CascadeTiling(gert::TilingContext* context) : BucketizeV2BaseTiling(context)
    {}
    ~BucketizeV2CascadeTiling() override
    {}

protected:
    void DoUBTiling();
    void DoBlockTiling();
    void SetTilingData();
    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;
    int64_t GetUpLog2(int64_t n);
    BucketizeV2CascadeTilingData tiling;
    int64_t totalIdx_ {0};
    int64_t blockFactor_ {0};
    int64_t blockTail_ {0};
    int64_t ubFactor_ {0};
    int64_t usedCoreNum_ {0};
    int64_t boundBufSize_ {0};
    int64_t inUbSize_ {0};
    int64_t outUbSize_ {0};
    int64_t midOutUbSize_ {0};
    int64_t outerMaxIter_ {0};
    int64_t innerMaxIter_ {0};
    int64_t ubBlockSize_ {0};
    int64_t vRegLength_ {0};
    int64_t sampleRatio_ {1};
    int64_t sampleBoundSize_{0};
};

} // namespace optiling
#endif // CANN_BUCKETIZE_V2_CASCADE_TILING_H