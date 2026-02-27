/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file sorted_sparse_segment_mean_grad_tiling_simt_tiling.h
 * \brief
 */
 
#ifndef SORTED_SPARSE_SEGMENT_MEAN_GRAD_SIMT_TILING_H_
#define SORTED_SPARSE_SEGMENT_MEAN_GRAD_SIMT_TILING_H_

#include "sorted_sparse_segment_mean_grad_tiling_base.h"
#include "index/sorted_sparse_segment_mean_grad/op_kernel/arch35/sorted_sparse_segment_mean_grad_struct.h" 

namespace optiling
{

class SortedSparseSegmentMeanGradSimtTiling : public SortedSparseSegmentMeanGradBaseTiling
{
public:
    explicit SortedSparseSegmentMeanGradSimtTiling(gert::TilingContext* context)
        : SortedSparseSegmentMeanGradBaseTiling(context)
    {
    }

    ~SortedSparseSegmentMeanGradSimtTiling() override = default;

private:
    uint64_t GetTilingKey() const override;
    void PrintTilingData() const;
    bool IsCapable() override;
    int64_t GetUpPow2(int64_t n);
    void CalcThreadTiling();
    void CalcBlockTiling();
    void CalcSegIndexThreadTiling(int32_t& threadNumX, int32_t& threadNumY, int64_t num);
    
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetWorkspaceSize() override;

    int64_t needCoreNum_ = 0;
    int64_t threadNum_ = 512;
    int64_t threadNumX_ = 0;
    int64_t threadNumY_ = 0;
    int32_t segThreadNumX_ = 0;
    int32_t segThreadNumY_ = 0;
    int32_t indexThreadNumX_ = 0;
    int32_t indexThreadNumY_ = 0;
    int64_t perCoreIndicesNum_ = 0;
    int64_t resIndicesNum_ = 0;
    int64_t innerCore_ = 1;
    int64_t perCoreInnerSize_ = 0;
    int64_t resCoreInnerSize_ = 0;
    bool isSmallInner_ = false;
};

}  // namespace optiling

#endif