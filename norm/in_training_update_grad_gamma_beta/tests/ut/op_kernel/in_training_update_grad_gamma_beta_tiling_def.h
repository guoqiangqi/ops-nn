/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file in_training_update_grad_gamma_beta_tiling_def.h
 * \brief CPU kernel-test tiling adapter for INTrainingUpdateGradGammaBeta (deep_norm arch35 先例).
 *        The CPU framework passes a raw INTrainingUpdateGradGammaBetaTilingData object in GM,
 *        so GET_TILING_DATA_WITH_STRUCT degrades to a plain struct copy from the tiling pointer.
 *        The struct itself comes from the kernel's own tiling data header (plain struct, no
 *        BEGIN_TILING_DATA_DEF macros), so only the load macro needs to be provided here.
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_DEF_H_
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_DEF_H_

#ifndef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData = *reinterpret_cast<__gm__ const tilingStruct*>(tilingArg)
#endif

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_DEF_H_
