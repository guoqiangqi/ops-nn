/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_quant_v2_tiling.h
 * \brief Tiling header for AddRmsNormQuantV2 with arch35 (Ascend 950) support.
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_QUANT_V2_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_QUANT_V2_H_

#include "add_rms_norm_quant_v2_tiling_data.h"
#include "norm/add_rms_norm_quant/op_host/add_rms_norm_quant_tiling.h"

namespace optiling {

struct AddRmsNormQuantV2CompileInfo {
    platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
    uint64_t totalCoreNum = 0;
    uint64_t maxUbSize = 0;
};

constexpr uint64_t RES_OUT_INDEX = 3;
constexpr uint32_t TILING_OFFSET_HAS_RES_OUT = 1000;

class AddRmsNormQuantV2RegbaseTiling : public AddRmsNormQuantRegbaseTiling {
public:
    explicit AddRmsNormQuantV2RegbaseTiling(gert::TilingContext* tilingContext)
        : AddRmsNormQuantRegbaseTiling(tilingContext)
    {}
    ~AddRmsNormQuantV2RegbaseTiling() override {}

    const string nodeName = "AddRmsNormQuantV2Regbase";
    AddRmsNormQuantV2RegbaseTilingData v2TilingData;

    void CheckResOut();
    uint64_t CalUBTotalSizeV2(uint64_t baseM, uint64_t baseN, const uint32_t tilingType);
    int64_t CalFullLoadBaseMV2(uint64_t baseN, int64_t& tmpPower);
    ge::graphStatus SetTilingParamsV2();
    void SetTilingData() override;
    void PrintTilingData() override;

protected:
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
};

ge::graphStatus Tiling4AddRmsNormQuantV2Regbase(gert::TilingContext* context);

} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_QUANT_V2_H_
