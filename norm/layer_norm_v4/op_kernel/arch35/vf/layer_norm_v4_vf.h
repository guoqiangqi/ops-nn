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
 * \file layer_norm_v4_vf.h
 * \brief SIMD VF bodies (__simd_vf__) for the kernels of
 *        layer_norm_v4_regbase_common.h / _welford.h / _two_pass_perf.h.
 *
 * Internal implementation section of layer_norm_v4_regbase_common.h: include only from
 * layer_norm_v4_regbase_common.h (inside namespace LayerNormV4, after the shared constants
 * VL_B32 / VL_B16 / NUM_TWO / castTraitB162B32 / castTraitB322B16 are defined), so the
 * VF bodies below can reference them exactly like the original inline blocks did.
 *
 * Naming: "LayerNormV4<Entry>VF" is the VF body launched by the __aicore__ wrapper
 * "<Entry>" in the host files.
 */

#ifndef LAYER_NORM_V4_VF_H
#define LAYER_NORM_V4_VF_H

#include "kernel_operator.h"
#include "../../../norm_common/reduce_common_regbase.h"

using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::Reduce;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

// ======================= layer_norm_v4_regbase_common.h =======================

// ======================= layer_norm_v4_welford.h =======================

// ======================= layer_norm_v4_two_pass_perf.h =======================

#endif // LAYER_NORM_V4_VF_H
