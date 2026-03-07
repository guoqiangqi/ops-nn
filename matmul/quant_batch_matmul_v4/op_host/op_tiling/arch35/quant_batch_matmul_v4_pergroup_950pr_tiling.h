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

#include "../quant_batch_matmul_v4_pergroup_tiling.h"
#include "quant_batch_matmul_v4_tiling.h"

namespace optiling {

class QuantBatchMatmulV4Pergroup950PrTiling : public QuantBatchMatmulV4PergroupTiling {
public:
    explicit QuantBatchMatmulV4Pergroup950PrTiling(gert::TilingContext *contextIn)
        : QuantBatchMatmulV4PergroupTiling(contextIn)
    {}
    QuantBatchMatmulV4Pergroup950PrTiling(gert::TilingContext *contextIn, QuantBatchMatmulV3TilingData *out)
        : QuantBatchMatmulV4PergroupTiling(contextIn, out)
    {}
    ~QuantBatchMatmulV4Pergroup950PrTiling() override = default;

protected:
    ge::graphStatus CheckContext() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    bool IsCapable() override;
    bool AnalyzeAttrs() override;
    bool AnalyzeDtype() override;
    bool AnalyzeInputs() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;

private:
    bool CheckPergroupAttrs() const;
    bool CheckPergroupDtype() const;
    bool CheckPergroupShape();
};
}  // namespace optiling

#endif  // QUANT_BATCH_MATMUL_V4_PERGROUP_950PR_TILING_H
