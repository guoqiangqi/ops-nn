/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MODULATE_GRAD_TILING_DATA_H_
#define MODULATE_GRAD_TILING_DATA_H_

struct ModulateGradTilingData {
    uint64_t B = 0;
    uint64_t L = 0;
    uint64_t D = 0;
    uint32_t dataType = 0;
    uint32_t block_dim = 0;
    uint32_t dataTypeSize = 0;
    uint32_t splitB = 0;
    uint32_t coresPerB = 0;
    uint32_t usedCores = 0;
    uint32_t formerNum = 0;
    uint32_t formerLength = 0;
    uint32_t tailNum = 0;
    uint32_t tailLength = 0;
    uint32_t has_scale = 0;
    uint32_t has_shift = 0;
};

#endif // MODULATE_GRAD_TILING_DATA_H_
