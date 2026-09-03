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
 * \file l2_normalize.cpp
 * \brief L2Normalize kernel entry (arch35 / Ascend950).
 *
 * Single kernel entry dispatched by ASCENDC_TPL template parameters (DESIGN.md §3.5):
 * the framework compiles one binary per dtype variant (fp16 / fp32, selected via
 * binary.json L2Normalize_float16 / L2Normalize_float32) and instantiates this
 * template once per ASCENDC_TPL_ARGS_SEL combination; template parameter order
 * matches the DECL fields (partition first, then mode).
 *
 * The two paradigm partitions carry different TilingData structs, so no single struct
 * is registered: REGISTER_NONE_TILING at the entry, and each `if constexpr` partition
 * branch fetches its own struct with GET_TILING_DATA_WITH_STRUCT. Legacy
 * TILING_KEY_IS / BEGIN_TILING_DATA_DEF macros are forbidden in this op.
 */

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "arch35/l2_normalize_tiling_key.h"
#include "arch35/l2_normalize_tiling_data.h"
#include "arch35/l2_normalize_regbase_common.h"
#include "arch35/l2_normalize_regbase_ar_full_load.h"
#include "arch35/l2_normalize_regbase_elewise.h"
#include "arch35/l2_normalize_regbase_ar_split_d.h"
#include "arch35/l2_normalize_regbase_ara_strided.h"
#include "arch35/l2_normalize_regbase_multi_seg.h"
#include "arch35/l2_normalize_empty.h"

template <uint32_t partition, uint32_t mode> // first param = partition switch, DECL-field order
__global__ __aicore__ void l2_normalize(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_NONE_TILING; // two TilingData structs across partitions -> none registered
    if constexpr (partition == L2NormalizeTpl::PARTITION_ELEMENTWISE) { // -- partition A: axis == [] --
        GET_TILING_DATA_WITH_STRUCT(L2NormalizeElewiseTilingData, tilingData, tiling);
        L2Normalize::ElewiseNorm<DTYPE_X> op; // sole sub-template MODE_ELEWISE
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (partition == L2NormalizeTpl::PARTITION_REDUCTION) { // -- partition B: axis non-empty --
        GET_TILING_DATA_WITH_STRUCT(L2NormalizeReductionTilingData, tilingData, tiling);
        if constexpr (mode == L2NormalizeTpl::MODE_EMPTY) {
            // Empty-tensor fallback: the no-op class touches no GM/UB data
            // (pending_device_probe; only keeps the launch within bounds).
            L2Normalize::L2NormalizeEmpty op;
            op.Init(x, y, &tilingData);
            op.Process();
        } else if constexpr (mode == L2NormalizeTpl::MODE_AR_FULLLOAD) {
            L2Normalize::ArFullLoad<DTYPE_X> op;
            op.Init(x, y, &tilingData);
            op.Process();
        } else if constexpr (mode == L2NormalizeTpl::MODE_AR_SPLIT_D) {
            L2Normalize::ArSplitD<DTYPE_X> op;
            op.Init(x, y, &tilingData);
            op.Process();
        } else if constexpr (mode == L2NormalizeTpl::MODE_ARA_STRIDED) {
            L2Normalize::AraStrided<DTYPE_X> op; // rChunk parameterizes full-load / row-split
            op.Init(x, y, &tilingData);
            op.Process();
        } else { // MODE_MULTI_SEG
            L2Normalize::MultiSeg<DTYPE_X> op;
            op.Init(x, y, &tilingData);
            op.Process();
        }
    }
}
