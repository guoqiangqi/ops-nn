/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rnn_gen_mask_v2_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __RNN_GEN_MASK_V2_TILING_DATA_H__
#define __RNN_GEN_MASK_V2_TILING_DATA_H__

#include <cstdint>

/* 调度策略：DUP为通用按行游程填充；BRCB为向量化比较+Brcb广播扩展（H对齐且较小时） */
#define RNN_GEN_MASK_V2_SCH_DUP 0
#define RNN_GEN_MASK_V2_SCH_BRCB 1

struct RnnGenMaskV2TilingData {
    int64_t totalRows = 0;   // T * B 总行数
    int64_t batchSize = 0;   // B
    int64_t hiddenSize = 0;  // H 输出最后一维大小
    int64_t blockFactor = 0; // DUP: 每核行数; BRCB: 每核时间步数
    int64_t tileFactor = 0;  // DUP: 每tile行数; BRCB: 每tile时间步数
};

#endif // __RNN_GEN_MASK_V2_TILING_DATA_H__
