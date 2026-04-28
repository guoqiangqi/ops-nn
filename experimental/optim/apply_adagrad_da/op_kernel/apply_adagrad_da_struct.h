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

/*!
 * \file apply_adagrad_da_struct.h
 * \brief ApplyAdagradDA TilingData 结构 + TilingKey 模板参数定义
 *
 * 迭代二（2026-04-23 整合穿刺结果）：
 *   设计文档要求 TilingKey 编码 dtype(2bit) + L1Branch(1bit) + Aligned(1bit) = 12 组合。
 *   实现简化（参考 apply_rms_prop 已验证模式）：TilingKey 仅按 dtype 分发为 3 组，
 *   L1Branch / Aligned 通过 TilingData 字段下发，由 Kernel 内部 if 分支选择，
 *   规避 ASCENDC_TPL 多参组合在 DAV_3510 上的模板膨胀风险。
 *   验证记录：apply_rms_prop（同结构 / Real NPU L0 10/10）已采用此模式。
 *
 * Scalar (lr/l1/l2/global_step) 通过 Attr 下发，由 Host Tiling 写入 TilingData。
 */

#ifndef APPLY_ADAGRAD_DA_STRUCT_H
#define APPLY_ADAGRAD_DA_STRUCT_H

#include <cstdint>
#include "ascendc/host_api/tiling/template_argument.h"

// -----------------------------------------------------------------------------
// TilingData
// -----------------------------------------------------------------------------
struct ApplyAdagradDaTilingData {
    // 优化器超参（fp32 缓存）
    float   lr            = 0.0f;
    float   l1            = 0.0f;
    float   l2            = 0.0f;
    float   globalStepF   = 0.0f;  // global_step 转 fp32 用于 (l2 * t) / (l1 * t) 预算
    float   l2t           = 0.0f;  // Host 预算: l2 * global_step
    float   l1t           = 0.0f;  // Host 预算: l1 * global_step

    // 多核 + UB 切分
    int64_t totalLength             = 0;
    int64_t blockLength             = 0;
    int64_t lastBlockLength         = 0;
    int64_t tileLength              = 0;
    int64_t tileNum                 = 0;
    int64_t lastTileLength          = 0;
    int64_t lastBlockTileNum        = 0;
    int64_t lastBlockLastTileLength = 0;
    int32_t usedCoreNum             = 0;

    // 分支标志（替代 TilingKey 高位编码，运行时通过 if 分支选择）
    int32_t l1Branch                = 0;  // 0: L1==0, 1: L1>0
    int32_t aligned                 = 1;  // 1: 32B aligned, 0: unaligned
    int32_t reserved                = 0;
};

// -----------------------------------------------------------------------------
// TilingKey 模板参数：仅 dtype 分发
// -----------------------------------------------------------------------------
ASCENDC_TPL_ARGS_DECL(ApplyAdagradDA,
    ASCENDC_TPL_DATATYPE_DECL(D_T_VAR, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0))
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_VAR, C_DT_FLOAT)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_VAR, C_DT_FLOAT16)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_VAR, C_DT_BF16)
    )
);

#endif  // APPLY_ADAGRAD_DA_STRUCT_H
