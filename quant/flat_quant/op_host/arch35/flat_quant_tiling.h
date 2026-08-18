/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLAT_QUANT_TILING_ARCH35_H
#define FLAT_QUANT_TILING_ARCH35_H

#include "../flat_quant_tiling_base.h"

namespace optiling {

constexpr float SIX_FLOAT = 6.0f;
constexpr float TWELVE_FLOAT = 12.0f;

constexpr uint8_t MM_HIGH_MODE = 4;
constexpr uint8_t MM_HIGH_MODE_ALIGN = 6;
constexpr uint64_t WORK_SPACE_SIZE_APT = 48 * 1024 * 1024;

class FlatQuantArch35Tiling : public FlatQuantBaseTiling {
public:
    explicit FlatQuantArch35Tiling(gert::TilingContext* context) : FlatQuantBaseTiling(context) {}

protected:
    ge::graphStatus InitializeInputsAndAttributes() override;
    ge::graphStatus SetBasicTilingData() override;
    void DetermineMmMode(ge::DataType outDtype) override;
    void CalculateWorkspace(int64_t aivNum, ge::DataType outDtype) override;
    bool ValidateAll() override;
    bool NeedHighApi() const override { return mmMode_ == MM_HIGH_MODE; }
    bool NeedIterBatch() const override { return mmMode_ == MM_HIGH_MODE_ALIGN; }
    ge::graphStatus CalculateIterBatch() override;

private:
    bool CheckGroupList() { return true; }
    bool CheckDstDtype(ge::DataType outDtype) const;
    bool CheckDstTypeMax(ge::DataType outDtype) const;

    enum class Arch35Mode { INT4_HIGH, MXFP4_HIGH, MXFP4_CMCT };
    Arch35Mode arch35Mode_ = Arch35Mode::INT4_HIGH;
    uint8_t mmMode_ = MM_HIGH_MODE;
};

} // namespace optiling

#endif // FLAT_QUANT_TILING_ARCH35_H
