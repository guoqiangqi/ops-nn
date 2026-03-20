/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file diagonal_copy_custom_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __DIAGONAL_COPY_CUSTOM_TILLING_DATA_H__
#define __DIAGONAL_COPY_CUSTOM_TILLING_DATA_H__

#include <cstdint>

struct DiagonalCopyCustomTilingData {
    int64_t outputSize;
    int64_t inputShape0;
    int64_t inputShape1;
    int64_t inputShape2;
    int64_t offset;
    int64_t dim1;
    int64_t dim2;
    int64_t tileLength;
    int64_t nCores;
};
#endif
