/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the software repository for the full text.
 */
#ifndef FOREACH_ERFC_SCALAR_TILING_H
#define FOREACH_ERFC_SCALAR_TILING_H
#include <cstdint>
// Ordinary inputsTensorUbSize is a positive UB element count below this bit.
// A flagged value stores only the scalar tensor count in the remaining bits.
constexpr uint32_t FOREACH_ERFC_SCALAR_FLAG = uint32_t(1) << 31;
#endif
