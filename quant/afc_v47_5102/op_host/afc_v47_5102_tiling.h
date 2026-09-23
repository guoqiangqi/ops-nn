/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AFC_V47_5102_TILING_H
#define AFC_V47_5102_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AfcV47_5102TilingData)
TILING_DATA_FIELD_DEF(int32_t, nch);
TILING_DATA_FIELD_DEF(int32_t, ntile);
TILING_DATA_FIELD_DEF(int32_t, ngrp);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AfcV47_5102, AfcV47_5102TilingData)
}  // namespace optiling

#endif  // AFC_V47_5102_TILING_H
