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
 * \file quant_batch_matmul_v4_pergroup_950pr_tiling.h
 * \brief
 */

#ifndef QUANT_BATCH_MATMUL_V4_PERGROUP_950PR_TILING_H
#define QUANT_BATCH_MATMUL_V4_PERGROUP_950PR_TILING_H

#include "../../../../quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_basic_tiling.h"
#include "quant_batch_matmul_v4_tiling.h"
#include "../quant_batch_matmul_v4_tiling_info.h"
// #include "../quant_batch_matmul_v4_tiling_info.h"

namespace optiling {

struct QuantBatchMatmulPergroup950PrInfo : public optiling::QuantBatchMatmulInfo {
    // QuantBatchMatmulV4QuantType antiQuantType = QuantBatchMatmulV4QuantType::PER_GROUP;
    ge::DataType x2OffsetDtype = ge::DT_UNDEFINED;
};

class QuantBatchMatmulV4Pergroup950PrTiling : public QuantBatchMatmulV3BasicTiling {
public:
    explicit QuantBatchMatmulV4Pergroup950PrTiling(gert::TilingContext* contextIn)
        : QuantBatchMatmulV3BasicTiling(contextIn)
    {}
    QuantBatchMatmulV4Pergroup950PrTiling(gert::TilingContext* contextIn, QuantBatchMatmulV3TilingData* out)
        : QuantBatchMatmulV3BasicTiling(contextIn, out)
    {}
    ~QuantBatchMatmulV4Pergroup950PrTiling() override = default;

protected:
    const gert::Shape GetShape(const size_t index);
    const gert::Shape GetOptionShape(const size_t index);
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus CheckContext() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    bool IsCapable() override;
    bool AnalyzeAttrs() override;
    bool AnalyzeDtype() override;
    bool AnalyzeInputs() override;
    bool SetPlatformInfoForTiling() override;
    ge::graphStatus CalcDequantTiling(uint32_t baseM, uint32_t baseN, uint32_t groupSizeK);
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;

private:
    bool CheckPergroupAttrs() const;
    bool CheckPergroupDtype() const;
    bool CheckPergroupShape();
    QuantBatchMatmulPergroup950PrInfo inputParamsPergroup_;
};
} // namespace optiling

#endif // QUANT_BATCH_MATMUL_V4_PERGROUP_950PR_TILING_H
