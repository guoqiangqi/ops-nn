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
 * \file quant_batch_matmul_v4_pergroup_basic_api_tiling.h
 * \brief
 */

#ifndef QUANT_BATCH_MATMUL_V4_PERGROUP_BASIC_API_TILING_H
#define QUANT_BATCH_MATMUL_V4_PERGROUP_BASIC_API_TILING_H

#include "../quant_batch_matmul_v4_pergroup_tiling.h"

namespace optiling {

class QuantBatchMatmulV4PergroupBasicApiTiling : public QuantBatchMatmulV4PergroupTiling {
public:
    explicit QuantBatchMatmulV4PergroupBasicApiTiling(gert::TilingContext* contextIn)
        : QuantBatchMatmulV4PergroupTiling(contextIn)
    {}
    ~QuantBatchMatmulV4PergroupBasicApiTiling() override = default;

protected:
    ge::graphStatus CheckContext() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    bool IsCapable() override;
    bool AnalyzeAttrs() override;
    bool AnalyzeDtype() override;
    bool AnalyzeInputs() override;

private:
    bool CheckPergroupAttrs() const;
    bool CheckPergroupDtype() const;
    bool CheckPergroupShape();
};

} // namespace optiling

#endif // QUANT_BATCH_MATMUL_V4_PERGROUP_BASIC_API_TILING_H
