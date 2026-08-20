/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../op_kernel/arch35/flat_quant_tiling_key.h"
#include "../flat_quant_tiling_key.h"

namespace optiling {

uint64_t FlatQuantTilingKey::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(version_), static_cast<uint64_t>(kernelType_),
                              static_cast<uint64_t>(outDtype_), static_cast<uint64_t>(shapeMode_));
}

} // namespace optiling
