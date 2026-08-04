/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file apply_ftrl.cpp
 * \brief apply_ftrl
 *
 * Graph deployment entry. This entry dispatches the PRODUCTION hand-written RegBase
 * (DAV_3510 SIMD-Regbase, DB + 3-way VF) kernel — op_kernel/arch35/apply_ftrl_regbase.h
 * (ApplyFtrlRegbase::Kernel<U>) — NOT the atvoss DAG ElementwiseSch. This is the same
 * kernel the ST direct-invoke harness (tests/st/op_kernel/apply_ftrl_st_kernel.asc) and
 * the examples/kernel_direct harness exercise, so the DB+3vf optimization now flows through
 * the deployed graph path (previously the graph entry ran the DAG and the optimization
 * never reached deployment).
 *
 * The kernel consumes the host tiling produced by Tiling4ApplyFtrl (op_host/apply_ftrl_tiling.cpp),
 * a self-written elementwise core-split (no atvoss dependency) that sizes ubFormer directly to
 * this kernel's real DB+3vf UB footprint, so host tiling and RegBase kernel UB occupancy are
 * matched by construction.
 *
 * The DAG header (apply_ftrl_dag.h) is intentionally NOT included here; host tiling no longer
 * references ApplyFtrlDag or any atvoss elewise header either.
 *
 * Template param schMode and the workspace GM_ADDR are part of the fixed launch/binary signature
 * (schMode declared in apply_ftrl_tiling_key.h). The RegBase kernel drives its own tile loop and
 * uses no extra workspace scratch, so both are unused by the dispatch below.
 *
 * RegBase single-path collapse (方案 A): the schMode template signature is intentionally KEPT
 * (it is the fixed kernel-instance registration signature the ASCENDC_TPL framework expects),
 * but apply_ftrl_tiling_key.h now collapses the schMode DECL/SEL value list to the single value
 * SCH_MODE_0. As a result the framework registers and GE selects exactly ONE instance
 * (apply_ftrl<0>) — the previous redundant, bit-identical apply_ftrl<1> instance is gone.
 * schMode remains a dead template parameter (the RegBase kernel ignores it); removing the
 * template would risk breaking the fixed launch/registration signature, so it is retained.
 */
#include "apply_ftrl_tiling_key.h"
#include "apply_ftrl_tiling_data.h"
#include "kernel_operator.h"
#include "apply_ftrl_regbase.h"

using namespace AscendC;
using namespace ApplyFtrlOpTiling;

template <uint64_t schMode>
__global__ __aicore__ void apply_ftrl(GM_ADDR var, GM_ADDR accum, GM_ADDR linear, GM_ADDR grad, GM_ADDR lr, GM_ADDR l1,
                                      GM_ADDR l2, GM_ADDR lr_power, GM_ADDR var_out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ApplyFtrlRegbaseTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyFtrlRegbaseTilingData, tilingData, tiling);
    TPipe pipe;
    // tilingData.elewiseTiling is ApplyFtrlOpTiling::ApplyFtrlEleTiling — the exact const-ref
    // type ApplyFtrlRegbase::Kernel<U>::Init expects, so it binds directly with no adaptation.
    ApplyFtrlRegbase::Kernel<DTYPE_VAR> op;
    op.Init(var, accum, linear, grad, lr, l1, l2, lr_power, var_out, tilingData.elewiseTiling, &pipe);
    op.Process();
    return;
}
