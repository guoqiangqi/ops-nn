/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_DATA_H
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_DATA_H

/*!
 * \file sigmoid_cross_entropy_with_logits_tiling_data.h
 * \brief SigmoidCrossEntropyWithLogits 算子 Tiling 数据结构定义
 */

#include "atvoss/elewise/elewise_base_struct.h"
struct SigmoidCrossEntropyWithLogitsTilingData {
    Ops::Base::EleBaseTilingDataV2 elewiseTiling;
};

#endif // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_DATA_H
