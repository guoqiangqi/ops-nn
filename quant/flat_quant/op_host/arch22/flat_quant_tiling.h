/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLAT_QUANT_TILING_ARCH22_H
#define FLAT_QUANT_TILING_ARCH22_H

#include "../flat_quant_tiling.h"
#include "../flat_quant_tiling_key.h"

namespace optiling {

class FlatQuantTiling {
public:
    explicit FlatQuantTiling(gert::TilingContext* context) : tilingContext_(context) {};
    ge::graphStatus RunBigKernelTiling();

private:
    bool ValidateAll();
    bool CheckShapes() const;
    bool CheckClipRatio() const;
    bool CheckGroupList();
    bool CheckDstDtype(ge::DataType outDtype) const;
    bool CheckDstTypeMax(ge::DataType outDtype) const;
    void GetKernelMode(int64_t aivNum);
    void DetermineMmMode(ge::DataType outDtype);
    void CalculateWorkspace(int64_t aivNum, ge::DataType outDtype);
    ge::graphStatus GetTCubeTiling();
    ge::graphStatus InitializeInputsAndAttributes();
    ge::graphStatus SetBasicTilingData();
    ge::graphStatus CalculateIterBatch();
    ge::graphStatus SetTilingContextAndSaveData();

    template <typename T1, typename T2>
    inline auto CeilA2B(T1 a, T2 b) const -> T1;

private:
    ge::DataType dataType_ = ge::DT_UNDEFINED;

    gert::TilingContext* tilingContext_ = nullptr;
    gert::Shape xShape_;
    gert::Shape p1Shape_;
    gert::Shape p2Shape_;
    gert::Shape groupListShape_;

    uint64_t mAlign_ = 0;
    uint64_t nAlign_ = 0;
    uint64_t iterBatch_ = 0;
    int64_t groupNum_ = 0;

    uint8_t mmMode_ = 1;
    bool hasP2_ = true;
    bool hasGroupList_ = false;

    const float* clipRatio_ = nullptr;
    const int64_t* dstDtype_ = nullptr;
    const float* dstTypeMax_ = nullptr;
    const int64_t* groupListType_ = nullptr;
    FlatQuantTilingData tilingData_;
    FlatQuantTilingKey tilingKey_;
};

} // namespace optiling

#endif // FLAT_QUANT_TILING_ARCH22_H
