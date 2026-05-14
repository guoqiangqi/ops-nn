/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_nd_update.cpp
 * \brief scatter_nd_update arch32 kernel entry
 */
#include "./arch32/scatter_nd_update.h"
#include "./arch32/scatter_nd_update_linear_index.h"
#include "./arch32/scatter_nd_update_no_sort.h"
#include "./arch32/scatter_nd_update_large_index.h"

static constexpr uint64_t B8 = 1;

template <typename T>
struct GetComputeType {
    using type = typename std::conditional<sizeof(T) == B8, int8_t, T>::type;
};

using namespace ScatterNdUpdate;

extern "C" __global__ __aicore__ void scatter_nd_update(GM_ADDR var, GM_ADDR indices, GM_ADDR updates,
                                                      GM_ADDR varRef, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    GM_ADDR user = AscendC::GetUserWorkspace(workspace);
    if (user == nullptr) {
        return;
    }
    GET_TILING_DATA(tilingData, tiling);
    AscendC::TPipe tpipe;
#if (defined(DTYPE_VAR))
    // tilingKey: indexType * 10 + sortFlag
    // indexType: 1=int32, 2=int64(cast), 3=int64(large); sortFlag: 0=unsorted, 1=sorted
    // view 分支：在 kernel 入口一次性按 isViewStride0 实例化 ScatterKernel<DTYPE_VAR, true/false>，
    // 循环内部由 if constexpr 编译期分流，热点路径无运行时分支与除法。
    bool isView = tilingData.linearIndexTiling.isViewStride0 != 0;
    if (TILING_KEY_IS(11)) {
        ScatterNdUpdate::LinearIndexKernel<true, int> op1(indices, workspace, tilingData, tpipe);
        op1.Process();
        AscendC::SyncAll();
        tpipe.Destroy();
        AscendC::TPipe pipe;
        if (isView) {
            ScatterNdUpdate::ScatterNdUpdateKernel<DTYPE_VAR, true> op2(updates, varRef, workspace, tilingData, pipe);
            op2.Process();
        } else {
            ScatterNdUpdate::ScatterNdUpdateKernel<DTYPE_VAR, false> op2(updates, varRef, workspace, tilingData, pipe);
            op2.Process();
        }
    } else if (TILING_KEY_IS(10)) {
        ScatterNdUpdate::LinearIndexKernel<false, int> op1(indices, workspace, tilingData, tpipe);
        op1.Process();
        AscendC::SyncAll();
        tpipe.Destroy();
        AscendC::TPipe pipe;
        if (isView) {
            ScatterNdUpdate::ScatterNdUpdateKernelNoSort<DTYPE_VAR, true> op2(updates, varRef, workspace, tilingData, pipe);
            op2.Process();
        } else {
            ScatterNdUpdate::ScatterNdUpdateKernelNoSort<DTYPE_VAR, false> op2(updates, varRef, workspace, tilingData, pipe);
            op2.Process();
        }
    } else if (TILING_KEY_IS(21)) {
        ScatterNdUpdate::LinearIndexKernel<true, int64_t> op1(indices, workspace, tilingData, tpipe);
        op1.Process();
        AscendC::SyncAll();
        tpipe.Destroy();
        AscendC::TPipe pipe;
        if (isView) {
            ScatterNdUpdate::ScatterNdUpdateKernel<DTYPE_VAR, true> op2(updates, varRef, workspace, tilingData, pipe);
            op2.Process();
        } else {
            ScatterNdUpdate::ScatterNdUpdateKernel<DTYPE_VAR, false> op2(updates, varRef, workspace, tilingData, pipe);
            op2.Process();
        }
    } else if (TILING_KEY_IS(20)) {
        ScatterNdUpdate::LinearIndexKernel<false, int64_t> op1(indices, workspace, tilingData, tpipe);
        op1.Process();
        AscendC::SyncAll();
        tpipe.Destroy();
        AscendC::TPipe pipe;
        if (isView) {
            ScatterNdUpdate::ScatterNdUpdateKernelNoSort<DTYPE_VAR, true> op2(updates, varRef, workspace, tilingData, pipe);
            op2.Process();
        } else {
            ScatterNdUpdate::ScatterNdUpdateKernelNoSort<DTYPE_VAR, false> op2(updates, varRef, workspace, tilingData, pipe);
            op2.Process();
        }
    } else if (TILING_KEY_IS(30)) {
        if (isView) {
            ScatterNdUpdate::LargeIndexKernel<DTYPE_VAR, true> op(indices, updates, varRef, tilingData, tpipe);
            op.Process();
        } else {
            ScatterNdUpdate::LargeIndexKernel<DTYPE_VAR, false> op(indices, updates, varRef, tilingData, tpipe);
            op.Process();
        }
    }
#endif
}
