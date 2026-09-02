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
 * \file l2_normalize_tiling_key.h
 * \brief L2Normalize ASCENDC_TPL template-argument declaration (DESIGN.md §3.2).
 *
 * Single kernel entry, single ASCENDC_TPL_ARGS_DECL with two uint dimensions:
 *   - partition (first field): the spec op.paradigm_groups switch (axis) maps to one
 *     of the two paradigm partitions; the kernel entry reads it first for dispatch.
 *   - mode: sub-template of each partition (A: ELEWISE; B: 4 reduce templates +
 *     EMPTY fallback).
 * dtype (float16/float32) intentionally does NOT enter the DECL: it is selected via
 * the binary.json dual variants (L2Normalize_float16 / L2Normalize_float32) and
 * instantiated through the compile-time DTYPE_X macro.
 *
 * Values are exposed as #define macros (not constexpr) so that the ASCENDC_TPL_PRE
 * preprocessed .i keeps plain integers for the framework parser (repo convention,
 * cf. softplus_v2_grad / clipped_swiglu). Legacy macros TILING_KEY_IS /
 * BEGIN_TILING_DATA_DEF are forbidden anywhere in this op.
 */

#ifndef __L2_NORMALIZE_TILING_KEY_H__
#define __L2_NORMALIZE_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

/* Partition dimension (first DECL field): paradigm_groups switch = axis */
#define L2_NORMALIZE_TPL_PARTITION_ELEMENTWISE 0 /* partition A: axis == [] (incl. default {}) */
#define L2_NORMALIZE_TPL_PARTITION_REDUCTION 1   /* partition B: axis non-empty; EMPTY fallback routed here */

/* Mode dimension: partition-A sub-template + partition-B sub-templates (incl. EMPTY) */
#define L2_NORMALIZE_TPL_MODE_EMPTY 0       /* empty-tensor fallback (totalNum == 0), no data access */
#define L2_NORMALIZE_TPL_MODE_ELEWISE 1     /* partition A: y = x / sqrt(max(x*x, eps)) elementwise */
#define L2_NORMALIZE_TPL_MODE_AR_FULLLOAD 2 /* partition B: AR full-load (R tail axis, whole row in UB) */
#define L2_NORMALIZE_TPL_MODE_AR_SPLIT_D 3  /* partition B: AR split-D (R tail axis, column chunks) */
#define L2_NORMALIZE_TPL_MODE_ARA_STRIDED 4 /* partition B: ARA (R non-tail; rChunk param full/split) */
#define L2_NORMALIZE_TPL_MODE_MULTI_SEG 5   /* partition B: multi R segments (nested unfold) */

namespace L2NormalizeTpl {
// Kernel-side readable aliases (kept in sync with the macros above).
constexpr uint32_t PARTITION_ELEMENTWISE = L2_NORMALIZE_TPL_PARTITION_ELEMENTWISE;
constexpr uint32_t PARTITION_REDUCTION = L2_NORMALIZE_TPL_PARTITION_REDUCTION;
constexpr uint32_t MODE_EMPTY = L2_NORMALIZE_TPL_MODE_EMPTY;
constexpr uint32_t MODE_ELEWISE = L2_NORMALIZE_TPL_MODE_ELEWISE;
constexpr uint32_t MODE_AR_FULLLOAD = L2_NORMALIZE_TPL_MODE_AR_FULLLOAD;
constexpr uint32_t MODE_AR_SPLIT_D = L2_NORMALIZE_TPL_MODE_AR_SPLIT_D;
constexpr uint32_t MODE_ARA_STRIDED = L2_NORMALIZE_TPL_MODE_ARA_STRIDED;
constexpr uint32_t MODE_MULTI_SEG = L2_NORMALIZE_TPL_MODE_MULTI_SEG;
} // namespace L2NormalizeTpl

ASCENDC_TPL_ARGS_DECL(L2Normalize,
                      ASCENDC_TPL_UINT_DECL(partition, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST,
                                            L2_NORMALIZE_TPL_PARTITION_ELEMENTWISE,
                                            L2_NORMALIZE_TPL_PARTITION_REDUCTION),
                      ASCENDC_TPL_UINT_DECL(mode, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, L2_NORMALIZE_TPL_MODE_EMPTY,
                                            L2_NORMALIZE_TPL_MODE_ELEWISE, L2_NORMALIZE_TPL_MODE_AR_FULLLOAD,
                                            L2_NORMALIZE_TPL_MODE_AR_SPLIT_D, L2_NORMALIZE_TPL_MODE_ARA_STRIDED,
                                            L2_NORMALIZE_TPL_MODE_MULTI_SEG));

ASCENDC_TPL_SEL(
    /* -- partition A: axis == [] -- */
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, L2_NORMALIZE_TPL_PARTITION_ELEMENTWISE),
                         ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST, L2_NORMALIZE_TPL_MODE_ELEWISE)), /* ELEWISE */
    /* -- partition B: axis non-empty -- */
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, L2_NORMALIZE_TPL_PARTITION_REDUCTION),
                         ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST, L2_NORMALIZE_TPL_MODE_EMPTY)), /* EMPTY */
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, L2_NORMALIZE_TPL_PARTITION_REDUCTION),
                         ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST,
                                              L2_NORMALIZE_TPL_MODE_AR_FULLLOAD)), /* AR_FULLLOAD */
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, L2_NORMALIZE_TPL_PARTITION_REDUCTION),
                         ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST,
                                              L2_NORMALIZE_TPL_MODE_AR_SPLIT_D)), /* AR_SPLIT_D */
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, L2_NORMALIZE_TPL_PARTITION_REDUCTION),
                         ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST,
                                              L2_NORMALIZE_TPL_MODE_ARA_STRIDED)), /* ARA_STRIDED */
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, L2_NORMALIZE_TPL_PARTITION_REDUCTION),
                         ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST,
                                              L2_NORMALIZE_TPL_MODE_MULTI_SEG))); /* MULTI_SEG */

#endif // __L2_NORMALIZE_TILING_KEY_H__
