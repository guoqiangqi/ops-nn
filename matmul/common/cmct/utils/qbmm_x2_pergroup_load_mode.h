/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file qbmm_x2_pergroup_load_mode.h
 * \brief Plain loading-mode contract shared by dispatch and layout calculation.
 */
#pragma once
#include <cstdint>

namespace Cmct {
namespace Gemm {
// Decoded from the Host-selected TilingKey; this type performs no qualification.
enum class X2PerGroupLoadMode : uint8_t {
    STREAMING = 0,
    FULL_K = 1,
    A_FULL_LOAD = 2,
    B_FULL_LOAD = 3,
    BROADCAST_REUSE = 4,
};
} // namespace Gemm
} // namespace Cmct
