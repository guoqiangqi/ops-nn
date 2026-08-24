/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SoftplusV2_HOST_TILING_H
#define SoftplusV2_HOST_TILING_H

#include "register/tilingdata_base.h"
#include "../../op_kernel/arch31/softplus_v2_tiling_data.h"

namespace optiling {
#define SoftplusV2_HOST_FIELD(type, name) TILING_DATA_FIELD_DEF(type, name);
BEGIN_TILING_DATA_DEF(SoftplusV2TilingData)
    SoftplusV2_TILING_FIELDS(SoftplusV2_HOST_FIELD)
END_TILING_DATA_DEF;
#undef SoftplusV2_HOST_FIELD
REGISTER_TILING_DATA_CLASS(SoftplusV2, SoftplusV2TilingData)
}  // namespace optiling

#endif
