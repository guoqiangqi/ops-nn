/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_simd_tiling.h
 * \brief SIMD tiling templates for Embedding operator.
 *        EmbeddingSimdTilingBase: contiguous SIMD (priority 11)
 *        EmbeddingSimdNoContiguousTiling: non-contiguous SIMD (priority 10)
 *        These templates serve PCIe chips only; SIMT templates (priority 0/1) serve other chips.
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_EMBEDDING_SIMD_TILING_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_EMBEDDING_SIMD_TILING_H

#include "embedding_tiling_simt.h"
#include "embedding_no_contiguous_tiling.h"
#include "embedding_chip_detect.h"

namespace optiling {

// SIMD连续模板 (priority 11)
// PCIe芯片的连续场景走此模板，复用EmbeddingTilingBase的全部逻辑
class EmbeddingSimdTilingBase : public EmbeddingTilingBase {
public:
    explicit EmbeddingSimdTilingBase(gert::TilingContext* context) : EmbeddingTilingBase(context) {}

protected:
    bool IsCapable() override { return IsPcieChip(); }
};

// SIMD非连续模板 (priority 10)
// PCIe芯片的非连续场景走此模板，复用EmbeddingNoContiguousTiling的全部逻辑
class EmbeddingSimdNoContiguousTiling : public EmbeddingNoContiguousTiling {
public:
    explicit EmbeddingSimdNoContiguousTiling(gert::TilingContext* context) : EmbeddingNoContiguousTiling(context) {}

protected:
    bool IsCapable() override
    {
        if (!IsPcieChip()) {
            return false;
        }
        return EmbeddingNoContiguousTiling::IsCapable();
    }
};

} // namespace optiling
#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_EMBEDDING_SIMD_TILING_H
