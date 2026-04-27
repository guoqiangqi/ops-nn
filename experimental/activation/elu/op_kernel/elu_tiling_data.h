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
 * \file elu_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __ELU_TILLING_DATA_H__
#define __ELU_TILLING_DATA_H__

struct EluTilingData {
    int64_t coreProcessDataNum;
    int64_t tailBlockNum;
    int64_t smallCoreDataNum;
    int64_t smallCoreTileNum;
    int64_t smallCoreTailDataNum;
    int64_t bigCoreDataNum;
    int64_t bigCoreTileNum;
    int64_t bigCoreTailDataNum;
    float alpha;
    float scale;
    float inputScale;
};
#endif
