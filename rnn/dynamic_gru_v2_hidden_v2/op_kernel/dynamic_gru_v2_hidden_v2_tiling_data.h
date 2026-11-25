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
 * \file dynamic_gru_v2_hidden_v2_tiling_data.h
 * \brief Tiling data of DynamicGRUV2HiddenV2 (vector implementation, batch-row split).
 */

#ifndef DYNAMIC_GRU_V2_HIDDEN_V2_TILING_DATA_H
#define DYNAMIC_GRU_V2_HIDDEN_V2_TILING_DATA_H

#include <cstdint>

struct DynamicGruV2HiddenV2TilingData {
    int64_t timeStep;    // T
    int64_t batch;       // B
    int64_t hiddenSize;  // H
    int64_t usedCoreNum; // launched blocks (<= batch)
    int64_t rowsPerCore; // batch rows assigned to one block
    int64_t tileRows;    // batch rows resident in UB per tile
    int64_t tileChunks;  // ceil(rowsPerCore / tileRows)
    int64_t hasBias;
    int64_t hasSeq;
    int64_t seqIsMask; // 1: fp16 element-wise mask, 0: int32 batch lengths
    int64_t hasInit;
    int64_t isTraining;
    int64_t direction; // 0: UNIDIRECTIONAL, 1: REDIRECTIONAL
    int64_t gateZ;
    int64_t gateR;
    int64_t gateN;
};

#endif
