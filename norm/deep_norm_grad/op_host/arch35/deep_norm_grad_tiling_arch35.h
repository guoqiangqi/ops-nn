/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DEEP_NORM_GRAD_TILING_ARCH35_H
#define DEEP_NORM_GRAD_TILING_ARCH35_H

#include <cstdint>
#include "register/op_def_registry.h"

namespace gert {
class TilingContext;
class TilingParseContext;
} // namespace gert

namespace optiling {

struct DeepNormGradCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

ge::graphStatus DeepNormGradTilingArch35(gert::TilingContext* context);
ge::graphStatus DeepNormGradTilingParseArch35(gert::TilingParseContext* context);

} // namespace optiling

#endif // DEEP_NORM_GRAD_TILING_ARCH35_H
