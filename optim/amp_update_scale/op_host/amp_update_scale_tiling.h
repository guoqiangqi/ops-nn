/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file amp_update_scale_tiling.h
 */
#ifndef Amp_Update_Scale_TILING_H
#define Amp_Update_Scale_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AmpUpdateScaleTilingData)
  TILING_DATA_FIELD_DEF(float, growthFactor);
  TILING_DATA_FIELD_DEF(float, backoffFactor);
  TILING_DATA_FIELD_DEF(int32_t, growthInterval);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AmpUpdateScale, AmpUpdateScaleTilingData)
}
#endif // Amp_Update_Scale_TILING_H