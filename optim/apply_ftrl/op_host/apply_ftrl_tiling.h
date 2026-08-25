/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_ftrl_tiling.h
 * \brief ApplyFtrl host tiling (arch35 / Ascend950) — RegBase rewrite.
 */
#ifndef RUNTIME_V2_OP_IMPL_APPLY_FTRL_REGBASE_TILING_H_
#define RUNTIME_V2_OP_IMPL_APPLY_FTRL_REGBASE_TILING_H_

#include "register/op_def_registry.h"
#include "../op_kernel/arch35/apply_ftrl_tiling_data.h"
#include "../op_kernel/arch35/apply_ftrl_tiling_key.h"

namespace optiling {

class ApplyFtrlRegbaseTiling {
public:
    explicit ApplyFtrlRegbaseTiling(gert::TilingContext* context) : tilingContext_(context) {};

    ge::graphStatus RunTiling();

protected:
    // Shape / dtype validation (unchanged semantics vs the atvoss version).
    ge::graphStatus CheckScalarShape(int32_t inputIdx);
    ge::graphStatus CheckSameShape(int32_t inputIdx, const gert::Shape& input0Shape);
    ge::graphStatus CheckSameDtype(int32_t inputIdx, const ge::DataType& input0Dtype);
    ge::graphStatus CheckShapeAndType();

    // Platform / shape acquisition. vecRegBytes = vector-register width in bytes
    // (platform GetVecRegLen), the source of every UB/block alignment granularity.
    ge::graphStatus GetPlatformInfo(uint64_t& ubSize, int64_t& coreNum, uint32_t& vecRegBytes);
    ge::graphStatus GetShapeInfo(int64_t& totalElements, ge::DataType& dataType);

    // Multi-core split then UB split. Alignment granularities (blockAlignElem /
    // ubAlignElem, in elements) are derived from the fetched vector-register width,
    // never hard-coded.
    ge::graphStatus ComputeMultiCoreSplit(int64_t totalElements, int64_t coreNum, int64_t blockAlignElem,
                                          int64_t& blockFactor, int64_t& usedCoreNum);
    ge::graphStatus ComputeUbSplit(uint64_t ubSize, ge::DataType dataType, int64_t blockFactor, int64_t ubAlignElem,
                                   int64_t& ubFactor, int64_t& powTmpBytes);

    void SetTilingKey(ge::DataType dataType);
    ge::graphStatus FillTiling(int64_t totalElements, ge::DataType dataType, uint64_t ubSize, int64_t coreNum,
                               uint32_t vecRegBytes, ApplyFtrlTilingData* tiling);

private:
    gert::TilingContext* tilingContext_;
};

} // namespace optiling

#endif // RUNTIME_V2_OP_IMPL_APPLY_FTRL_REGBASE_TILING_H_
