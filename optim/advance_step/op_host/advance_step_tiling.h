/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file advance_step_tiling.h
 * \brief
 * 
 * 
 * 
 * 
 * 
 */

#ifndef ADVANCE_STEP_TILING_DEF_H
#define ADVANCE_STEP_TILING_DEF_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

struct AdvanceStepCompileInfo {
};

constexpr uint16_t MAX_CORE_COUNT = 48;
BEGIN_TILING_DATA_DEF(AdvanceStepTilingData)
TILING_DATA_FIELD_DEF(int64_t, needCoreNum);
TILING_DATA_FIELD_DEF(int64_t, blockTablesStride);
TILING_DATA_FIELD_DEF(int64_t, numSeqs);
TILING_DATA_FIELD_DEF(int64_t, numQueries);
TILING_DATA_FIELD_DEF(int64_t, blockSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdvanceStep, AdvanceStepTilingData)
} // namespace optiling

#endif // ADVANCE_STEP_TILING_H
