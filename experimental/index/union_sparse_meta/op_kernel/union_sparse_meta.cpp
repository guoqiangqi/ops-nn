/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#if defined(__CCE_AICORE__) && __CCE_AICORE__ < 300
#include "arch22/union_sparse_meta_simd.h"
#else
#include "arch35/union_sparse_meta_simt.h"
#endif

extern "C" __global__ __aicore__ void union_sparse_meta(
    GM_ADDR sparseIdx, GM_ADDR sparseCount, GM_ADDR cuSqlenQ, GM_ADDR cuSqlenKv, GM_ADDR seqUsedQ,
    GM_ADDR seqUsedKv, GM_ADDR unionIdx, GM_ADDR unionCount, GM_ADDR exactMask, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    AscendC::SetSysWorkspace(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(UnionSparseMetaTilingData);
    GET_TILING_DATA_WITH_STRUCT(UnionSparseMetaTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ < 300
    UnionSparseMetaArch22::UnionSparseMeta op;
#else
    UnionSparseMetaNs::UnionSparseMeta op;
#endif
    op.Init(sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv, unionIdx, unionCount, exactMask,
            workspace, tilingData);
    op.Process();
}
