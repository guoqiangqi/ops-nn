/**
 * Copyright (c) 2026 dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ctc_loss_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CTCLOSS_TILING_DATA_H_
#define _CTCLOSS_TILING_DATA_H_

struct CtcLossTilingData {
    int64_t timeStep = 0;
    int64_t batchSize = 0;
    int64_t numClasses = 0;
    int64_t maxTargetLength = 0;
    int64_t targetStride = 0;
    int64_t alphaAlign = 0;
    int64_t targetAlign = 0;
    int64_t sliceLength = 0;
    int64_t sliceAlign = 0;
    int64_t sliceCount = 0;
    int64_t sliceTail = 0;
    int64_t tasksPerCore = 0;
    int64_t tailCoreCount = 0;
    int64_t reduction = 0; // 0: none, 1: mean, 2: sum
    int64_t blank = 0;
    int64_t zeroInfinity = 0;
    int64_t probPingPong = 0;
    int64_t probRowAlign = 0;
    int64_t probBandRows = 0;
    int64_t pairMode = 0;
    int64_t fusedReverse = 0;
    int64_t fusedShortSerial = 0;
};
#endif
