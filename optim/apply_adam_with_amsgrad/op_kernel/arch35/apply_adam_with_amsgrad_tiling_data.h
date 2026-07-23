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
 * \file apply_adam_with_amsgrad_tiling_data.h
 * \brief ApplyAdamWithAmsgrad TilingData 结构体（arch35）
 *
 * POD struct，host/kernel 共用。
 * fp32-only 单变体；blockFactor=每核基础元素数（含尾），ubFactor=单块元素数。
 * 6 标量缓存（host Tiling 阶段一次读出，kernel 直取，不访问 GM (1,) tensor）。
 */
#ifndef _APPLY_ADAM_WITH_AMSGRAD_TILING_DATA_H_
#define _APPLY_ADAM_WITH_AMSGRAD_TILING_DATA_H_

#include <cstdint>

struct ApplyAdamWithAmsgradTilingData {
    int64_t totalNum = 0;    // var 总元素数
    int64_t blockFactor = 0; // 每核负责的标准元素数（32B 对齐向上取整）
    int64_t ubFactor = 0;    // UB 内一次循环处理的元素数（tile_numel）

    // 缓存标量参数（统一 fp32 存储）
    float beta1Power = 0.0f;
    float beta2Power = 0.0f;
    float lr = 0.0f;
    float beta1 = 0.0f;
    float beta2 = 0.0f;
    float epsilon = 0.0f;

    int32_t useLocking = 0; // use_locking 属性（0=false, 1=true）；语义占位
    int32_t reserved = 0;   // 8 字节对齐填充
};

#endif // _APPLY_ADAM_WITH_AMSGRAD_TILING_DATA_H_
