/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_w8a8_tiling.h
 * \brief 310P W8A8 KG(pergroup) tiling: x1 INT8(m,k) + x2 INT8(n,k,transposeX2=true) +
 *        x1Scale F32(m,) + x2Scale F32(k/gs,n), gs ∈ {32,64,128,256}。
 *        产出 QuantBatchMatmulV4MsdTilingData（kernel: quant_batch_matmul_v4_w8a8_v200.h）。
 */

#ifndef QUANT_BATCH_MATMUL_V4_W8A8_TILING_H
#define QUANT_BATCH_MATMUL_V4_W8A8_TILING_H

#include <cstdint>
#include <memory>

#include "tiling/tiling_api.h"
#include "quant_batch_matmul_v4_compile_info.h"
#include "quant_batch_matmul_v4_tiling_info.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "../../../quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_basic_tiling.h"

namespace optiling {

class QuantBatchMatmulV4W8A8Tiling : public QuantBatchMatmulV3BasicTiling
{
public:
    explicit QuantBatchMatmulV4W8A8Tiling(gert::TilingContext* contextIn)
        : QuantBatchMatmulV3BasicTiling(contextIn), context(contextIn)
    {}
    ~QuantBatchMatmulV4W8A8Tiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus CheckContext() override;
    bool AnalyzeAttrs() override;
    bool AnalyzeDtype() override;
    bool AnalyzeInputs() override;

private:
    bool AnalyzeScaleInputs();
    bool SetW8A8Tiling();
    const gert::Shape GetShape(const size_t index) const;
    const gert::Shape GetOptionShape(const size_t index) const;
    std::unique_ptr<QuantBatchMatmulV4MsdTilingData> tilingDataManager_;
    QuantBatchMatmulV4MsdTilingData* tilingData_ = nullptr;
    gert::TilingContext* context;
};
}   // namespace optiling
#endif  // QUANT_BATCH_MATMUL_V4_W8A8_TILING_H
