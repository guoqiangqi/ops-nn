/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef APPLY_FTRL_TILING_DATA_H
#define APPLY_FTRL_TILING_DATA_H

/*!
 * \file apply_ftrl_tiling_data.h
 * \brief
 */

#include <cstdint>

namespace ApplyFtrlOpTiling {
// WHY inline instead of atvoss EleBaseTilingData: the host tiling no longer runs the
// atvoss ElewiseBaseTiling core-split, so this operator must not depend on the atvoss
// elewise headers. The layout below is a byte-for-byte copy of Ops::Base::EleBaseTilingData
// (11-field POD, elewise_base_struct.h): field names / order / types are identical so the
// self-written host tiling, the RegBase kernel, and the ST/perf harnesses can still
// reinterpret a __gm__ pointer and copy the struct field-by-field.
struct ApplyFtrlEleTiling {
    int64_t dim0;
    int32_t coreNum;
    int32_t ubFormer;
    int64_t blockFormer;
    int64_t blockNum;
    int64_t ubLoopOfFormerBlock;
    int64_t ubLoopOfTailBlock;
    int64_t ubTailOfFormerBlock;
    int64_t ubTailOfTailBlock;
    int64_t elemNum;
    uint64_t scheMode;
};

struct ApplyFtrlRegbaseTilingData {
    ApplyFtrlEleTiling elewiseTiling;
};
} // namespace ApplyFtrlOpTiling
#endif // APPLY_FTRL_TILING_DATA_H
