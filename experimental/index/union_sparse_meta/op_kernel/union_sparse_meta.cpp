/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#if defined(__CCE_AICORE__) && __CCE_AICORE__ < 300
#include "arch22/union_sparse_meta_tiling_key.h"
#include "arch22/union_sparse_meta_scalar_baseline.h"
#include "arch22/union_sparse_meta_simd.h"
#else
#include "arch35/union_sparse_meta_simt.h"
#endif

extern "C" __global__ __aicore__ void union_sparse_meta(
    GM_ADDR sparseIdx, GM_ADDR sparseCount, GM_ADDR cuSqlenQ, GM_ADDR cuSqlenKv, GM_ADDR seqUsedQ,
    GM_ADDR seqUsedKv, GM_ADDR unionIdx, GM_ADDR unionCount, GM_ADDR exactMask, GM_ADDR workspace, GM_ADDR tiling)
{
#if !defined(__CCE_AICORE__) || __CCE_AICORE__ >= 300
    // The A5 SIMT bitset backend requires its system/user workspace. The arch22
    // SIMD backend uses only bounded UB/basic APIs and also accepts nullptr.
    if (workspace == nullptr) {
        return;
    }
    AscendC::SetSysWorkspace(workspace);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
#endif
    REGISTER_TILING_DEFAULT(UnionSparseMetaTilingData);
    GET_TILING_DATA_WITH_STRUCT(UnionSparseMetaTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ < 300
    if (TILING_KEY_IS(UNION_SPARSE_META_KEY_LEGACY_FALLBACK)) {
        UnionSparseMetaArch22Baseline::UnionSparseMeta op;
        op.Init(sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv, unionIdx,
            unionCount, exactMask, workspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(UNION_SPARSE_META_KEY_COMPACT_DOMAIN)) {
        UnionSparseMetaArch22::UnionSparseMeta<8,256,true,true> op;
        op.Init(sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv, unionIdx,
            unionCount, exactMask, workspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(UNION_SPARSE_META_KEY_ADAPTIVE_VECTOR512)) {
        // W8/Y8 gets the calibrated large-batch specialization. Other Y
        // values keep the smaller scratch budget and resident eligibility.
        UnionSparseMetaArch22::UnionSparseMeta<8> op;
        op.Init(sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv, unionIdx,
            unionCount, exactMask, workspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(UNION_SPARSE_META_KEY_ADAPTIVE_VECTOR256)) {
        UnionSparseMetaArch22::UnionSparseMeta<8,
            (UNION_SPARSE_META_SIMD_VECTOR_LANES > 256 ? 256 : UNION_SPARSE_META_SIMD_VECTOR_LANES)> op;
        op.Init(sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv, unionIdx,
            unionCount, exactMask, workspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(UNION_SPARSE_META_KEY_EXPERIMENTAL_W16)) {
        UnionSparseMetaArch22::UnionSparseMeta<16,0,(UNION_SPARSE_META_SIMD_VECTOR_PATH != 3)> op;
        op.Init(sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv, unionIdx,
            unionCount, exactMask, workspace, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(UNION_SPARSE_META_KEY_EXPERIMENTAL_W32)) {
        UnionSparseMetaArch22::UnionSparseMeta<32,0,(UNION_SPARSE_META_SIMD_VECTOR_PATH != 3)> op;
        op.Init(sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv, unionIdx,
            unionCount, exactMask, workspace, tilingData);
        op.Process();
    }
#else
    UnionSparseMetaNs::UnionSparseMeta op;
    op.Init(sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv, unionIdx,
        unionCount, exactMask, workspace, tilingData);
    op.Process();
#endif
}
