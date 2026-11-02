/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// 本文件仅供宿主头（*_regbase_*.h / *_base.h）包含，不可直接 include：
// 文件内使用的类型/常量（如 V_LENGTH、MeanVarLocalAddr）定义在宿头及其包含链上。

/*!
 * \file add_rms_norm_cast_vf.h
 * \brief AddRmsNormCast 的 SIMD VF 计算段（__simd_vf__）。
 *
 */

#ifndef ADD_RMS_NORM_CAST_VF_H_
#define ADD_RMS_NORM_CAST_VF_H_

#include "kernel_operator.h"
#include "../add_rms_norm_cast_regbase_common.h"

namespace AddRmsNormCast {
using namespace AscendC;
using namespace NormCommon;

} // namespace AddRmsNormCast

#endif // ADD_RMS_NORM_CAST_VF_H_
