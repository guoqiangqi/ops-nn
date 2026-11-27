/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gemm_symm_inplaced_tiling_key.h"

namespace optiling {
namespace gemm_symm_inplaced {

uint64_t GemmSymmInplacedTilingKey::GetTilingKey() const { return GET_TPL_TILING_KEY(SYMM_KERNEL_BASIC); }

} // namespace gemm_symm_inplaced
} // namespace optiling
