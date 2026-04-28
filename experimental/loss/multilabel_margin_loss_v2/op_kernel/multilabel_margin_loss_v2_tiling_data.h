/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/**
 * \file multilabel_margin_loss_tiling_data.h
 * \brief MultilabelMarginLoss TilingData structure
 *
 * Per-row processing model: rows are split across cores (pivot distribution),
 * each core processes whole rows sequentially. C must fit in UB given the
 * per-row scratch budget (see multilabel_margin_loss_tiling.cpp).
 */
#ifndef _MULTILABEL_MARGIN_LOSS_TILING_DATA_H_
#define _MULTILABEL_MARGIN_LOSS_TILING_DATA_H_

struct MultilabelMarginLossTilingData {
    uint32_t N = 0;             // batch dimension (rows)
    uint32_t C = 0;             // class dimension (cols)
    uint32_t basePerCore = 0;   // floor(N / usedCoreNum) rows per core
    uint32_t pivot = 0;         // first 'pivot' cores get one extra row (N % usedCoreNum)
    uint32_t usedCoreNum = 0;   // active cores (<= total AIV count, capped at N)
    int32_t reductionMode = 1;  // 0=none, 1=mean, 2=sum (PyTorch convention)
    float invN = 0.0f;          // 1.0f / N for mean reduction (host-precomputed)
};

#endif
