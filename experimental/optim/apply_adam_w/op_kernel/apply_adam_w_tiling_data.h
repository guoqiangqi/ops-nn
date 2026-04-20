/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */


#ifndef __APPLY_ADAM_W_TILLING_DATA_H__
#define __APPLY_ADAM_W_TILLING_DATA_H__

struct ApplyAdamWTilingData {

    uint64_t smallCoreDataNum;
    uint64_t smallTailDataNum;
    uint64_t bigCoreDataNum;
    uint64_t bigTailDataNum;
    uint64_t tailBlockNum;
    uint64_t tileDataNum;
    uint64_t finalBigTileNum;
    uint64_t finalSmallTileNum;
    uint64_t buffersign;
    uint64_t amsgrad;
    uint64_t maximize;

};
#endif
