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
 * \file in_training_update_grad_gamma_beta_tiling_data.h
 * \brief Tiling data shared by the host and the Ascend950 (arch35) kernel.
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_DATA_H_
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_DATA_H_

#include <cstdint>

// Single TilingKey / single generic path (ARA-RowSplit vertical accumulation). The struct is the
// 6-field superset shared by both channels: reduceCount / outputElements describe the ND-flattened
// (N, M) problem, blockFactor is the M-split per-core column workload, tileElements the in-core
// column tile width, rowsPerBatch the row-batch gather size and usedCoreNum the AIV core count.
// NOTE: plain struct + REGISTER_TILING_DEFAULT / GET_TILING_DATA_WITH_STRUCT (no deprecated
// BEGIN_TILING_DATA_DEF macros); the TilingKey itself is carried by the TPL template-parameter
// mechanism (see in_training_update_grad_gamma_beta_tiling_key.h), not by a field here.
struct INTrainingUpdateGradGammaBetaTilingData {
    uint64_t reduceCount;    // N: length of the reduction axis (dim0)
    uint64_t outputElements; // M: output element count = totalElements / N (product of dims[1..])
    uint64_t blockFactor;    // per-core column workload of the M-split
    uint32_t tileElements;   // column tile width T inside one core (<= blockFactor)
    uint32_t rowsPerBatch;   // row-batch gather size r (1 <= r <= min(N, MAX_ROW_BATCH))
    uint32_t usedCoreNum;    // actually used AIV cores (matches SetBlockDim)
};

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_DATA_H_
