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
 * \file adaptive_sliding_window_mx_basic_api_v4_tiling.h
 * \brief
 */
#pragma once

#include "../../../../quant_batch_matmul_v3/op_host/op_tiling/arch35/adaptive_sliding_window_mx_basic_api_tiling.h"

namespace optiling {
class AdaptiveSlidingWindowMXBasicAPITilingV4 : public AdaptiveSlidingWindowMXBasicAPITiling {
public:
    explicit AdaptiveSlidingWindowMXBasicAPITilingV4(gert::TilingContext* context)
        : AdaptiveSlidingWindowMXBasicAPITiling(context)
    {
        inputParams_.Reset();
    }
    ~AdaptiveSlidingWindowMXBasicAPITilingV4() override = default;

    uint64_t GetTilingKey() const override;

protected:
    uint32_t GetX1Idx() const override { return X1_INDEX_V4; }
    uint32_t GetX2Idx() const override { return X2_INDEX_V4; }
    uint32_t GetScaleIdx() const override { return X2_SCALE_INDEX_V4; }
    uint32_t GetPertokenIdx() const override { return X1_SCALE_INDEX_V4; }
    uint32_t GetBiasIdx() const override { return BIAS_INDEX_V4; }
    uint32_t GetOffsetIdx() const override { return X2_OFFSET_INDEX_V4; }
    const char* GetDefaultOpName() const override { return "QuantBatchMatmulV4"; }

    ge::graphStatus GetShapeAttrsInfo() override;
    bool SetPlatformInfoForTiling() override;
    bool AnalyzeAttrs() override;
    bool CheckDtype() const override;
    bool AnalyzeInputs() override;
    bool IsCapable() override;
    bool IsWithoutBatchTilingData() const override;
    uint64_t GetApiLevel(NpuArch npuArch) const override;
    uint64_t GetKernelType() const override;

private:
    bool CheckMxShapes() const;
};
} // namespace optiling
