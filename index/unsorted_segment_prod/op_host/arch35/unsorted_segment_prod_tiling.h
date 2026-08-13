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
 * \file unsorted_segment_prod_tiling.h
 * \brief unsorted_segment_prod_tiling
 */

#ifndef UNSORTED_SEGMENT_PROD_TILING_H
#define UNSORTED_SEGMENT_PROD_TILING_H

#include "index/unsorted_segment_common/op_host/arch35/unsorted_segment_tiling_common.h"
#include "index/unsorted_segment_common/op_host/arch35/unsorted_segment_simt_tiling.h"
#include "index/unsorted_segment_common/op_host/arch35/unsorted_segment_simd_spilt_col_tiling.h"
#include "index/unsorted_segment_common/op_host/arch35/unsorted_segment_sort_simt_tiling.h"
#include "index/unsorted_segment_common/op_host/arch35/unsorted_segment_output_fullload_tiling.h"

namespace optiling {

// ---------------------------UnsortedSegmentProd Simt Tiling---------------------------
class UnsortedSegmentProdSimtTiling : public UnsortedSegmentSimtTiling {
public:
    explicit UnsortedSegmentProdSimtTiling(gert::TilingContext* context) : UnsortedSegmentSimtTiling(context) {}
    ~UnsortedSegmentProdSimtTiling() override {}

protected:
    ge::graphStatus DoOpTiling() override;
};

class UnsortedSegmentProdSimdSplitColTiling : public UnsortedSegmentSimdSplitColTiling {
public:
    explicit UnsortedSegmentProdSimdSplitColTiling(gert::TilingContext* context)
        : UnsortedSegmentSimdSplitColTiling(context)
    {}
    ~UnsortedSegmentProdSimdSplitColTiling() override {}

protected:
    bool IsCapable() override;
};

class UnsortedSegmentProdSortSimtTiling : public UnsortedSegmentSortSimtTiling {
public:
    explicit UnsortedSegmentProdSortSimtTiling(gert::TilingContext* context) : UnsortedSegmentSortSimtTiling(context) {}
    ~UnsortedSegmentProdSortSimtTiling() override {}

protected:
    bool IsCapable() override;
};

class UnsortedSegmentProdOutFlTiling : public UnsortedSegmentOutFlTiling {
public:
    explicit UnsortedSegmentProdOutFlTiling(gert::TilingContext* context) : UnsortedSegmentOutFlTiling(context) {}
    ~UnsortedSegmentProdOutFlTiling() override {}

protected:
    bool IsCapable() override;
};

class UnsortedSegmentProdOutFlWsMergeTiling : public UnsortedSegmentOutFlTiling {
public:
    explicit UnsortedSegmentProdOutFlWsMergeTiling(gert::TilingContext* context) : UnsortedSegmentOutFlTiling(context)
    {}
    ~UnsortedSegmentProdOutFlWsMergeTiling() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    uint64_t GetTilingKey() const override;
    void DumpTilingInfo() override;

    ge::graphStatus UbAddBranchFixedP();
    uint64_t wsStride_ = 0;
};

class UnsortedSegmentProdInputPartTiling : public UnsortedSegmentBaseTiling {
public:
    explicit UnsortedSegmentProdInputPartTiling(gert::TilingContext* context) : UnsortedSegmentBaseTiling(context) {}
    ~UnsortedSegmentProdInputPartTiling() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
    void DumpTilingInfo() override;
    void SetTilingData();

    uint64_t innerAlign_ = 0;
    uint64_t ySize_ = 0;
    uint64_t normRowNum_ = 0;
    uint64_t baseS_ = 1;
    uint64_t partCoreNum_ = 0;
    uint64_t mergeNormNum_ = 0;
    uint64_t mergeChunk_ = 0;
};

class UnsortedSegmentProdSegmentSortTiling : public UnsortedSegmentBaseTiling {
public:
    explicit UnsortedSegmentProdSegmentSortTiling(gert::TilingContext* context) : UnsortedSegmentBaseTiling(context) {}
    ~UnsortedSegmentProdSegmentSortTiling() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
    void DumpTilingInfo() override;
    void SetTilingData();

    uint64_t blockNum_ = 1;
    uint64_t blockTilingSize_ = 0;
    uint64_t tailBlockTilingSize_ = 0;
    uint64_t padM_ = 0;
};

} // namespace optiling
#endif // UNSORTED_SEGMENT_PROD_TILING_H
