/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLAT_QUANT_TILING_ARCH22_H
#define FLAT_QUANT_TILING_ARCH22_H

#include "../flat_quant_tiling_base.h"

namespace optiling {

constexpr int32_t NUM_EIGHT = 8;
constexpr int32_t GROUPLIST_DENSE_DIM = 1;
constexpr int32_t GROUPLIST_SPARSE_DIM = 2;
constexpr int32_t GROUPLIST_SPARSE_TYPE = 2;
constexpr int32_t MAX_GROUP_LIST_SIZE = 1024;

constexpr uint8_t MM_BASE_MODE = 1;
constexpr uint8_t MM_DOUBLE_MODE = 2;
constexpr uint8_t MM_SPLIT_MODE = 3;
constexpr uint8_t MM_HIGH_MODE = 4;
constexpr uint8_t MM_ONE_MODE = 5;

class FlatQuantArch22Tiling : public FlatQuantBaseTiling {
public:
    explicit FlatQuantArch22Tiling(gert::TilingContext* context) : FlatQuantBaseTiling(context) {}

protected:
    ge::graphStatus InitializeInputsAndAttributes() override;
    ge::graphStatus SetBasicTilingData() override;
    void DetermineMmMode(ge::DataType outDtype) override;
    ge::graphStatus CalculateWorkspace(int64_t aivNum, ge::DataType outDtype) override;
    bool ValidateAll() override;
    bool NeedHighApi() const override { return mmMode_ == MM_HIGH_MODE; }

private:
    bool CheckGroupList();
    bool CheckDstDtype(ge::DataType outDtype) const;
    bool CheckDstTypeMax(ge::DataType outDtype) const;

    gert::Shape groupListShape_;
    int64_t groupNum_ = 0;
    uint8_t mmMode_ = MM_BASE_MODE;
    bool hasGroupList_ = false;
};

} // namespace optiling

#endif // FLAT_QUANT_TILING_ARCH22_H
