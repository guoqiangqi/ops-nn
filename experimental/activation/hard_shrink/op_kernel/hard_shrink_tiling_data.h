/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file hard_shrink_tiling_data.h
 * \brief HardShrink TilingData 结构体定义
 */

#ifndef _HARD_SHRINK_TILING_DATA_H_
#define _HARD_SHRINK_TILING_DATA_H_

struct HardShrinkTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 0;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量（已256B对齐）
    float lambd = 0.5f;       // 阈值参数 λ
};

#endif
