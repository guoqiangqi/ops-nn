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
 * \file qbmm_x2_pergroup_config.h
 * \brief Host/device shared switches; deliberately independent of AscendC device headers.
 */
#pragma once

// 0: original per-output-tile A loading and N-fast linear scheduling.
// 1: automatically select A8W4 A-full-load reuse when batch/layout/L1 permit;
//    otherwise retain the original full-K or group-streaming path.
// Rebuild BOTH host tiling and kernel after changing this switch.
// A is loaded once per core's fixed M tile; B and scales retain two full-K
// windows. MTE2_SEGMENTED/BASEK_COUNT still control B's transfer granularity.
#ifndef QBMM_X2_PERGROUP_A_FULL_LOAD
#define QBMM_X2_PERGROUP_A_FULL_LOAD 1
#endif

#if (QBMM_X2_PERGROUP_A_FULL_LOAD != 0) && (QBMM_X2_PERGROUP_A_FULL_LOAD != 1)
#error "QBMM_X2_PERGROUP_A_FULL_LOAD must be 0 or 1"
#endif
