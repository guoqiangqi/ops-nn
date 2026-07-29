/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

#include "arch35/renorm.h"
#include "arch35/renorm_sm_tl.h"
#include "arch35/renorm_sm_cr.h"
#include "arch35/renorm_sm_st.h"
#include "arch35/renorm_bm_vd.h"
#include "arch35/renorm_bm_vg.h"

// 模板编号
// 0: Template A (SM-CT) - Slice-Major Continuous Single-Level
// 1: Template B (SM-TL) - Slice-Major Continuous Two-Level
// 2: Template C (SM-CR) - Slice-Major Cross-Core Reduction
// 3: Template D (SM-ST) - Slice-Major Stride
// 4: Template E (BM-VD) - Block-Major Vector Direct
// 5: Template F (BM-VG) - Block-Major Vector Grouped

template <typename D_T_X, uint32_t TEMPLATE>
__global__ __aicore__ void renorm(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(RenormTilingData);
    GET_TILING_DATA_WITH_STRUCT(RenormTilingData, tilingData, tiling);

    if constexpr (TEMPLATE == 0) {
        // Template A: SM-CT (Slice-Major Continuous Single-Level)
        NsRenorm::Renorm<D_T_X> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (TEMPLATE == 1) {
        // Template B: SM-TL (Slice-Major Continuous Two-Level)
        // ARA HighPrecision BigDim Workspace: Pass1 累加→workspace, Pass2 聚合→scale, Pass3 应用
        // KERNEL_TASK_TYPE_DEFAULT required for SyncAll() (nll_loss_grad pattern)
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
        // TPipe 外置: 在类外创建 TPipe，触发 Scalar 常量折叠/传播编译优化
        AscendC::TPipe pipe;
        NsRenormSmTl::RenormSmTl<D_T_X> op;
        op.Init(x, y, workspace, &tilingData, &pipe);
        op.Process();
    } else if constexpr (TEMPLATE == 2) {
        // Template C: SM-CR (Slice-Major Cross-Core Reduction)
        // 多核沿 R 轴分核, workspace 聚合 partial norm, SyncAll 跨核同步
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
        AscendC::TPipe pipe;
        NsRenormSmCr::RenormSmCr<D_T_X> op;
        op.Init(x, y, workspace, &tilingData, &pipe);
        op.Process();
    } else if constexpr (TEMPLATE == 3) {
        // Template D: SM-ST (Slice-Major Stride)
        NsRenormSmSt::RenormSmSt<D_T_X> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (TEMPLATE == 4) {
        // Template E: BM-VD (Block-Major Vector Direct)
        NsRenormBmVd::RenormBmVd<D_T_X> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (TEMPLATE == 5) {
        // Template F: BM-VG (Block-Major Vector Grouped)
        NsRenormBmVg::RenormBmVg<D_T_X> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
