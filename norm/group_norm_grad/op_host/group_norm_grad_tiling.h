/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file group_norm_grad.h
 * \brief
 */
/*!
 * \file group_norm_grad.h
 * \brief tiling of GroupNormGrad op
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_GROUPNORMGRAD_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_GROUPNORMGRAD_H
#include "register/tilingdata_base.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "op_host/tiling_base.h"
#include "op_common/op_host/util/platform_util.h"
#include "error_util.h"
#include "op_host/tiling_templates_registry.h"
#include "group_norm_grad_ra_reduce_common_tiling.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GroupNormGradTilingData)
TILING_DATA_FIELD_DEF(uint64_t, Tiling_key);               // 0
TILING_DATA_FIELD_DEF(uint64_t, N);                        // 1
TILING_DATA_FIELD_DEF(uint64_t, C);                        // 2
TILING_DATA_FIELD_DEF(uint64_t, HXW);                      // 3
TILING_DATA_FIELD_DEF(uint64_t, G);                        // 4
TILING_DATA_FIELD_DEF(uint64_t, NXG);                      // 5
TILING_DATA_FIELD_DEF(uint64_t, C_G);                      // 6
TILING_DATA_FIELD_DEF(uint64_t, task_num_per_core);        // 7
TILING_DATA_FIELD_DEF(uint64_t, task_num_per_tail_core);   // 8
TILING_DATA_FIELD_DEF(uint64_t, tail_core);                // 9
TILING_DATA_FIELD_DEF(uint64_t, mode1_ub_cap_C_num);       // 10
TILING_DATA_FIELD_DEF(uint64_t, mode1_ub_iter_C_num);      // 11
TILING_DATA_FIELD_DEF(uint64_t, mode1_ub_tail_C_num);      // 12
TILING_DATA_FIELD_DEF(uint64_t, mode2_ub_capacity_ele);    // 13
TILING_DATA_FIELD_DEF(uint64_t, mode2_ub_iteration_num);   // 14
TILING_DATA_FIELD_DEF(uint64_t, mode2_ub_tail_num);        // 15
TILING_DATA_FIELD_DEF(uint64_t, workSpaceSize);            // 16
TILING_DATA_FIELD_DEF(uint64_t, stage2CoreUsed);           // 17
TILING_DATA_FIELD_DEF(uint64_t, castEleNum);               // 18
TILING_DATA_FIELD_DEF(uint64_t, tailCastNum);              // 19
TILING_DATA_FIELD_DEF(uint64_t, coreBatchParts);           // 20
TILING_DATA_FIELD_DEF(uint64_t, coreBatchPartsTailRepeat); // 21
TILING_DATA_FIELD_DEF(uint64_t, repeatTime4Stage2);        // 22
TILING_DATA_FIELD_DEF(uint64_t, dx_is_require);            // 23
TILING_DATA_FIELD_DEF(uint64_t, dgamma_is_require);        // 24
TILING_DATA_FIELD_DEF(uint64_t, dbeta_is_require);         // 25
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GroupNormGrad, GroupNormGradTilingData)

BEGIN_TILING_DATA_DEF(GroupNormGradBaseParams)
TILING_DATA_FIELD_DEF(int64_t, N);                         // 1
TILING_DATA_FIELD_DEF(int64_t, C);                         // 2
TILING_DATA_FIELD_DEF(int64_t, HXW);                       // 3
TILING_DATA_FIELD_DEF(int64_t, G);                         // 4
TILING_DATA_FIELD_DEF(int64_t, clrBlockSize);              // 5
TILING_DATA_FIELD_DEF(int64_t, clrTailBlockSize);          // 6
TILING_DATA_FIELD_DEF(uint32_t, clrBlockNum);              // 7
TILING_DATA_FIELD_DEF(uint32_t, taskNumPerCore);           // 8
TILING_DATA_FIELD_DEF(uint32_t, taskNumPerTailCore);       // 9
TILING_DATA_FIELD_DEF(uint32_t, tailCore);                 // 10
TILING_DATA_FIELD_DEF(uint32_t, stage1CoreUsed);           // 11
TILING_DATA_FIELD_DEF(uint32_t, mode0UbCapGNum);           // 12
TILING_DATA_FIELD_DEF(uint32_t, mode1UbCapCNum);           // 13
TILING_DATA_FIELD_DEF(uint32_t, mode2UbCapEle);            // 14
TILING_DATA_FIELD_DEF(uint32_t, mode2UbIterNum);           // 15
TILING_DATA_FIELD_DEF(uint32_t, mode2UbTailNum);           // 16
TILING_DATA_FIELD_DEF(uint32_t, mode2MainLoopCnt);         // 17
TILING_DATA_FIELD_DEF(uint32_t, mode2FoldLoopCnt);         // 18
TILING_DATA_FIELD_DEF(uint32_t, mode2OneLoopSize);         // 19
TILING_DATA_FIELD_DEF(uint32_t, mode2FoldTail);            // 20
TILING_DATA_FIELD_DEF(uint32_t, workSpaceSize);            // 21
TILING_DATA_FIELD_DEF(int32_t, dxIsRequire);               // 22
TILING_DATA_FIELD_DEF(int32_t, dgammaIsRequire);           // 23
TILING_DATA_FIELD_DEF(int32_t, dbetaIsRequire);            // 24
TILING_DATA_FIELD_DEF(uint32_t, stage0TaskNumPerCore);     // 25
TILING_DATA_FIELD_DEF(uint32_t, stage0TaskNumPerTailCore); // 26
TILING_DATA_FIELD_DEF(uint32_t, stage0TailCore);           // 27
TILING_DATA_FIELD_DEF(uint32_t, stage0CoreUsed);           // 28
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GroupNormGradBaseParamsOp, GroupNormGradBaseParams)

BEGIN_TILING_DATA_DEF(GroupNormGradReduceParams)
TILING_DATA_FIELD_DEF(int64_t, binaryAddQuotient); // 1
TILING_DATA_FIELD_DEF(uint32_t, binaryAddK);       // 2
TILING_DATA_FIELD_DEF(uint32_t, binaryAddLastNum); // 3
TILING_DATA_FIELD_DEF(int64_t, binaryCGQuotient);  // 4
TILING_DATA_FIELD_DEF(uint32_t, binaryCGK);        // 5
TILING_DATA_FIELD_DEF(uint32_t, binaryCGLastNum);  // 6
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GroupNormGradReduceParamsOp, GroupNormGradReduceParams)

BEGIN_TILING_DATA_DEF(GroupNormGradKernel2Params)
TILING_DATA_FIELD_DEF(uint32_t, stage2Mode);
TILING_DATA_FIELD_DEF(uint32_t, cFactor);
TILING_DATA_FIELD_DEF(uint32_t, cBlockFactor);
TILING_DATA_FIELD_DEF(uint32_t, cTailBlockFactor);
TILING_DATA_FIELD_DEF(uint32_t, stage2CoreUsed);
TILING_DATA_FIELD_DEF(uint32_t, stage2BinaryAddK);
TILING_DATA_FIELD_DEF(uint32_t, cNumMode2PerCore);
TILING_DATA_FIELD_DEF(uint32_t, tailcNumMode2PerCore);
TILING_DATA_FIELD_DEF(int64_t, stage2BinaryAddQuotient);
TILING_DATA_FIELD_DEF(int64_t, reduceNCnt);    // workSpace中一共有多少个N
TILING_DATA_FIELD_DEF(int64_t, stage2LoopCnt); // 核内需要循环几次
TILING_DATA_FIELD_DEF(int64_t, stage2FactorN); // UB一次处理多少个N
// Stage2Mode2 Use
TILING_DATA_FIELD_DEF(int64_t, cFactorStage2Mode2);
TILING_DATA_FIELD_DEF(int64_t, cLoopMainBlock);
TILING_DATA_FIELD_DEF(int64_t, cTailMainBlock);
TILING_DATA_FIELD_DEF(int64_t, cLoopTailBlock);
TILING_DATA_FIELD_DEF(int64_t, cTailTailBlock);
TILING_DATA_FIELD_DEF(int64_t, nFactorStage2Mode2);
TILING_DATA_FIELD_DEF(int64_t, nLoop);
TILING_DATA_FIELD_DEF(int64_t, nMainFlodCount);
TILING_DATA_FIELD_DEF(int64_t, nTail);
TILING_DATA_FIELD_DEF(int64_t, cacheBufferCount);
TILING_DATA_FIELD_DEF(int32_t, resultCacheId);

END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GroupNormGradKernel2ParamsOp, GroupNormGradKernel2Params)

BEGIN_TILING_DATA_DEF(GroupNormGradRegBaseTilingData)
TILING_DATA_FIELD_DEF_STRUCT(GroupNormGradBaseParams, gNGBaseParams);
TILING_DATA_FIELD_DEF_STRUCT(GroupNormGradReduceParams, gNGReduceParams);
TILING_DATA_FIELD_DEF_STRUCT(GroupNormGradKernel2Params, gNGKernel2Params);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GroupNormGrad_101, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_102, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_103, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_104, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_105, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_201, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_202, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_203, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_204, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_205, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_301, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_302, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_303, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_304, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_305, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_401, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_402, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_403, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_404, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_405, GroupNormGradRegBaseTilingData)

BEGIN_TILING_DATA_DEF(GroupNormGradEmptyTilingData)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNumDG);
TILING_DATA_FIELD_DEF(uint64_t, colsPerCoreDG);
TILING_DATA_FIELD_DEF(uint64_t, cols);
TILING_DATA_FIELD_DEF(uint32_t, ubSize);
TILING_DATA_FIELD_DEF(uint64_t, colsPerUBDG);
TILING_DATA_FIELD_DEF(uint64_t, coreUbBlockCount);
TILING_DATA_FIELD_DEF(uint64_t, tailUbCols);
TILING_DATA_FIELD_DEF(uint64_t, lastCoreBlockCount);
TILING_DATA_FIELD_DEF(uint64_t, lastCoreTailUbCols);
TILING_DATA_FIELD_DEF(uint64_t, colsLastCoreDG);
TILING_DATA_FIELD_DEF(uint32_t, workspaceSize);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GroupNormGrad_500, GroupNormGradEmptyTilingData)

// ==================== batchGroupFullLoad（g_full_load性能版：G方向批量整载，FuseStage123架构）模板
// tilingdata（完全独立） ====================
// 注：承接名义门限CPerG<=128且HxW<=128（两轴各自判定）且NG<=2M的场景（优先级110：empty=100
// 空tensor兜底之后、batch_group_recompute=120之前）；真正准入为DoOpTiling的UB精确口径校验自然拒绝（g批
// 全加载各块放不下则gFactor收缩到1，仍放不下返回失败，框架按优先级自动回落batch_group_recompute/mix兜底）。
// kernel主体为FuseStage123架构（batch_group_recompute的stage1~stage3融合为单loop：每核NGLoop块loop，块=
// [fusedGFactor]组，块内一遍完成ds/db→dgamma/dbeta→sum1/sum2→c2/c3→dx；per-g tile按
// fusedCpgChunk行Cpg方向分块搬运），stage4复用公共件ra_reduce_common做dgamma/dbeta的N轴reduce

// batch_group_full_load_base：shape、require开关、FuseStage切分量、派生量（各轴对齐行距/G方向切块/
// G尾块/sInv，kernel侧零派生计算）与UB预算（batch_group_recompute命名样式）
BEGIN_TILING_DATA_DEF(batch_group_full_load_base)
TILING_DATA_FIELD_DEF(int64_t, N);                   // N
TILING_DATA_FIELD_DEF(int64_t, C);                   // C
TILING_DATA_FIELD_DEF(int64_t, G);                   // G
TILING_DATA_FIELD_DEF(int64_t, HW);                  // H*W
TILING_DATA_FIELD_DEF(int32_t, ubSize);              // 平台UB大小（TBufPool预算）
TILING_DATA_FIELD_DEF(int32_t, dxIsRequire);         // dx是否需要计算
TILING_DATA_FIELD_DEF(int32_t, dgammaIsRequire);     // dgamma是否需要计算
TILING_DATA_FIELD_DEF(int32_t, dbetaIsRequire);      // dbeta是否需要计算
TILING_DATA_FIELD_DEF(uint32_t, fusedUsedCoreNum);   // FuseStage使用的核数
TILING_DATA_FIELD_DEF(uint32_t, fusedGFactor);       // FuseStage的G方向标准块长度（组数/块）
TILING_DATA_FIELD_DEF(uint32_t, fusedNGLoopPerCore); // FuseStage主核处理的NGLoop块数
TILING_DATA_FIELD_DEF(
    uint32_t,
    fusedCpgChunk); // tile分块行数（Cpg=1且HW>1切G轴g批；HW=1且Cpg>1且g行32B对齐切(gF,Cpg)flat批；UB预算下发）
TILING_DATA_FIELD_DEF(uint32_t, fusedGFactorAlignBlock); // G方向行距（mean/rstd U行与fp32行统一块对齐）
TILING_DATA_FIELD_DEF(uint32_t, fusedGLoopCnt);          // G方向可切块数（块序号取余定位gIdx）
TILING_DATA_FIELD_DEF(uint32_t, fusedGTailBlockLen);     // G尾块实际组数（0=整除无尾块）
TILING_DATA_FIELD_DEF(uint32_t, fusedCpgAlignBlock);     // Cpg方向块行pitch（[gF,Cpg]块统一块对齐）
TILING_DATA_FIELD_DEF(uint32_t, fusedHwAlign);           // HW方向行距（dy/x/dx tile的UB行pitch）
TILING_DATA_FIELD_DEF(uint32_t, fusedReduceTmpElems); // LastReduceSum折叠临时元素数（CPerG>2*VL走折叠路径时
                                                      // 为gFAlignBlock×Aligned(foldPoint,8)；否则恒[VecLen]占位）
TILING_DATA_FIELD_DEF(uint32_t, fusedFoldTmpElems); // stage1折叠双流暂存元素数/每流（HxW>2*VL走折叠双流VF时
                                                    // 为fusedCpgChunk×Aligned(foldPoint,8)；否则0不分配）
TILING_DATA_FIELD_DEF(float, sInv); // 1/(CPerG*HxW)（c2/c3系数）
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(batch_group_full_load_baseOp, batch_group_full_load_base)

// batchGroupFullLoad模板tilingdata组装（base + stage4复用公共件ra_reduce_common）
BEGIN_TILING_DATA_DEF(GroupNormGradBatchGroupFullLoadTilingData)
TILING_DATA_FIELD_DEF_STRUCT(batch_group_full_load_base, batchGroupFullLoadBase);
TILING_DATA_FIELD_DEF_STRUCT(ra_reduce_common, raReduceCommon);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GroupNormGrad_641, GroupNormGradBatchGroupFullLoadTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_642, GroupNormGradBatchGroupFullLoadTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_643, GroupNormGradBatchGroupFullLoadTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_644, GroupNormGradBatchGroupFullLoadTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_645, GroupNormGradBatchGroupFullLoadTilingData)

// ==================== batch_group_recompute重计算（BatchGroupRecompute）模板 tilingdata（完全独立）
// ====================
// 注：batch_group_recompute模板承接CperG>BIG_NG_CPERG_MIN(8000)且g_full_load不可行的场景（mix让位，优先级300，
// NG分核重计算路径），与small_hw/big_hw不共用任何tilingdata结构（用户决策：先完全隔开重复实现，
// 后续再考虑收敛）；stage4复用既有公共件ra_reduce_common（group_norm_grad_ra_reduce_common_tiling.h）

// batch_group_recompute_base：shape、require开关等公共量与各stage使用核数（kernel总体Init做派发守卫用）
BEGIN_TILING_DATA_DEF(batch_group_recompute_base)
TILING_DATA_FIELD_DEF(int64_t, N);                  // N
TILING_DATA_FIELD_DEF(int64_t, C);                  // C
TILING_DATA_FIELD_DEF(int64_t, G);                  // G
TILING_DATA_FIELD_DEF(int64_t, HW);                 // H*W
TILING_DATA_FIELD_DEF(int32_t, ubSize);             // 平台UB大小（TBufPool预算）
TILING_DATA_FIELD_DEF(int32_t, dxIsRequire);        // dx是否需要计算
TILING_DATA_FIELD_DEF(int32_t, dgammaIsRequire);    // dgamma是否需要计算
TILING_DATA_FIELD_DEF(int32_t, dbetaIsRequire);     // dbeta是否需要计算
TILING_DATA_FIELD_DEF(uint32_t, stage1UsedCoreNum); // stage1使用的核数
TILING_DATA_FIELD_DEF(uint32_t, stage2UsedCoreNum); // stage2使用的核数
TILING_DATA_FIELD_DEF(uint32_t, stage3UsedCoreNum); // stage3使用的核数
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(batch_group_recompute_baseOp, batch_group_recompute_base)

// batch_group_recompute_stage1：reduce HW得到NC中间数据（ds/db），NC分核、HW二分折叠分块。
// NC方向：主核stage1NcPerCore行/尾核stage1NcTailCore行，本核stage1NcCurCore行按stage1NcFactor
// 切成stage1NcBasicBlockCnt个主块+stage1NcTailBlockLen尾块（kernel侧派生）；HW方向：
// stage1BasicBlockLoopCnt个主块轮+stage1MainFoldCnt个折叠块轮+stage1HwTail尾块（lngv3
// transpose_gamma_beta Stage1样式：主/折叠配对累加+UpdataCache二分树，折叠参数kernel侧派生），
// 单核持有完整HW无需多核同步，结果直接从cache层取出走GM
BEGIN_TILING_DATA_DEF(batch_group_recompute_stage1)
TILING_DATA_FIELD_DEF(uint32_t, stage1NcPerCore);         // stage1主核处理NC数量
TILING_DATA_FIELD_DEF(uint32_t, stage1NcTailCore);        // stage1尾核处理NC数量
TILING_DATA_FIELD_DEF(uint32_t, stage1NcFactor);          // stage1 NC方向标准块长度
TILING_DATA_FIELD_DEF(uint32_t, stage1HwFactor);          // stage1 HW方向标准块长度（元素）
TILING_DATA_FIELD_DEF(uint32_t, stage1BasicBlockLoopCnt); // HW方向主块数量（二分树；无整块时为0）
TILING_DATA_FIELD_DEF(uint32_t, stage1ReduceTmpSize);     // LastReduceSum折叠临时行距（元素，已按fp32块对齐）
TILING_DATA_FIELD_DEF(uint32_t, stage1ResultCacheId);     // 二分树最终结果所在cache层（层数=本值+1）
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(batch_group_recompute_stage1Op, batch_group_recompute_stage1)

// batch_group_recompute_stage2：NC reduce成NG（sum1/sum2）+ dgamma中间量 + c2/c3，NGLoop分核
// （N×G/GFactor个[GFactor,CpgFactor]数据块均分各核，非合轴）。G方向非对齐切分（数据块gF为行数
// 无需对齐，mean/rstd/cache/sumPart/c2c3等单条gF行向量buffer按GFAlign=CeilAlign(GF,16)分配）；
// Cpg为数据块行内尾轴（行距按CpgAlign对齐）：
// G方向主块stage2GBasicBlockCnt+尾块stage2GTailBlockLen（kernel侧派生）；Cpg方向二分折叠
// （主块stage2CpgBasicBlockLoopCnt+折叠块stage2CpgMainFoldCnt+尾块stage2CpgTail，kernel侧派生），
// 逐轮按lngv3顺序：先把fold加到main上，再LastReduceSum，再UpdataCache；块末二分树结果行按
// vector方式计算c2/c3落workspace（stage3直接读回）
BEGIN_TILING_DATA_DEF(batch_group_recompute_stage2)
TILING_DATA_FIELD_DEF(uint32_t, stage2NGLoopPerCore);        // stage2主核处理NGLoop块数
TILING_DATA_FIELD_DEF(uint32_t, stage2GFactor);              // stage2 G方向标准块长度（非对齐；单条gF行向量buffer按GFAlign分配）
TILING_DATA_FIELD_DEF(uint32_t, stage2CpgFactor);            // stage2 Cpg方向标准块长度（8VL/4VL/2VL/VL，钳制到CperG）
TILING_DATA_FIELD_DEF(uint32_t, stage2CpgBasicBlockLoopCnt); // Cpg方向主块数量（二分树；无整块时为0）
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(batch_group_recompute_stage2Op, batch_group_recompute_stage2)

// batch_group_recompute_stage3：计算dx，NGCpg分核（N×G×Cpg/CpgFactor个[CpgFactor,HW]数据块
// 均分各核，非合轴）。Cpg/HW均为尾轴：Cpg方向主块stage3CpgBasicBlockCnt+尾块stage3CpgTail、
// HW方向主块stage3HwBasicBlockCnt+尾块stage3HwTail（kernel侧派生；dx为逐元素计算无跨块累计，
// 故无折叠/UpdataCache）。切分（VL倍数制）：cpg名义基线=VL（fp32元素数，CPerG<VL时整块取
// CPerG）→基于基线按UB预算反解cap，HW按VL倍数取值max(VL, min(CeilAlign(HW,VL),
// FloorAlign(cap,VL)))；基线==CPerG时直接得出cpgFactor（Cpg方向不拆），否则按hw档粗解最大
// cpg再精确口径校验。gamma搬入后rstd广播乘出rstd*gamma行驻留UB，
// dy/x按[CpgFactor,HwFactor]分块搬入，VF内cpg轴步长1、hw轴步长VL
BEGIN_TILING_DATA_DEF(batch_group_recompute_stage3)
TILING_DATA_FIELD_DEF(uint32_t, stage3NGCpgLoopPerCore); // stage3主核处理NGCpg块数
TILING_DATA_FIELD_DEF(uint32_t, stage3CpgFactor);        // stage3 Cpg方向标准块长度
TILING_DATA_FIELD_DEF(uint32_t, stage3HwFactor);         // stage3 HW方向标准块长度（VL倍数，即行距——天然行首32B对齐）
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(batch_group_recompute_stage3Op, batch_group_recompute_stage3)

// batch_group_recompute重计算模板tilingdata组装（全部为batch_group_recompute独立结构；stage4复用公共件ra_reduce_common）
BEGIN_TILING_DATA_DEF(GroupNormGradBatchGroupRecomputeTilingData)
TILING_DATA_FIELD_DEF_STRUCT(batch_group_recompute_base, cPerGBase);
TILING_DATA_FIELD_DEF_STRUCT(batch_group_recompute_stage1, cPerGStage1);
TILING_DATA_FIELD_DEF_STRUCT(batch_group_recompute_stage2, cPerGStage2);
TILING_DATA_FIELD_DEF_STRUCT(batch_group_recompute_stage3, cPerGStage3);
TILING_DATA_FIELD_DEF_STRUCT(ra_reduce_common, raReduceCommon);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GroupNormGrad_621, GroupNormGradBatchGroupRecomputeTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_622, GroupNormGradBatchGroupRecomputeTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_623, GroupNormGradBatchGroupRecomputeTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_624, GroupNormGradBatchGroupRecomputeTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_625, GroupNormGradBatchGroupRecomputeTilingData)

struct GroupNormGradCompileInfo {
    int32_t totalCoreNum = 0;
    uint32_t sysWorkspaceSize = 0;
    uint64_t ubSizePlatForm = 0;
    uint32_t vectorLen = 0;
    uint32_t blockSize = 0;
    bool isRegBase{false};
};

struct TilingCalculationParameters {
    uint32_t tilingKey = -1;
    uint64_t n = 0;
    uint64_t c = 0;
    uint64_t hxw = 0;
    uint64_t g = 0;
    uint64_t nxg = 0;
    uint64_t channelPerGroup = 0;
    uint32_t taskNumPerCore = 0;
    uint32_t taskNumPerTailCore = 0;
    uint32_t tailCore = 0;
    uint32_t mode0UbCapGNum = 0;
    uint32_t mode1UbCapCNum = 0;
    uint32_t mode1UbIterCNum = 0;
    uint32_t mode1UbTailCNum = 0;
    uint32_t mode2UbCapacityEle = 0;
    uint32_t mode2UbIterationNum = 0;
    uint32_t mode2UbTailNum = 0;
    uint64_t workSpaceSize = 0;
    uint32_t stage2CoreUsed = 0;
    uint32_t castEleNum = 0;
    uint32_t tailCastNum = 0;
    uint32_t coreBatchParts = 0;
    uint32_t coreBatchPartsTailRepeat = 0;
    uint64_t repeatTime4Stage2 = 0;
    uint32_t coreNumUsed = 0;
    bool dxIsRequire = true;
    bool dgammaIsRequire = true;
    bool dbetaIsRequire = true;
};

// TilingKey 的 dtype 组合后缀，供各 regbase tiling 模板复用
enum class GNGDtypeKey : int { FLOAT_FLOAT = 1, HALF_HALF = 2, BF16_BF16 = 3, HALF_FLOAT = 4, BF16_FLOAT = 5 };

// regbase 各 tiling 模板共享的公共参数，由基类统一解析填充
struct ParamsGroupNormGrad {
    uint32_t coreNum = 0;                     // AIV 核数
    uint64_t ubSizePlatForm = 0;              // 平台 UB 大小
    uint32_t vectorLen = 0;                   // 矢量寄存器长度(fp32 元素数)
    uint32_t blockSize = 0;                   // UB 搬运对齐块大小
    uint32_t sysWorkspaceSize = 0;            // 系统 workspace 大小
    int64_t N = 0;                            // x/dy 的 N 维
    int64_t C = 0;                            // x/dy 的 C 维
    int64_t G = 0;                            // num_groups
    int64_t CPerG = 0;                        // C / G
    int64_t HxW = 1;                          // 空间维乘积
    ge::DataType tTypeStr = ge::DT_UNDEFINED; // T type: x, dy, dx
    ge::DataType uTypeStr = ge::DT_UNDEFINED; // U type: mean, rstd, gamma, dgamma, dbeta
    bool isRegBase = false;
    bool dxIsRequire = true;
    bool dgammaIsRequire = true;
    bool dbetaIsRequire = true;
};

// group_norm_grad regbase 模板 tiling 公共基类：
// 仅内置公共参数 commonParams 与方法默认实现（参考 layer_norm_grad_v3 的 TilingBase 形态），
// 不内置任何模板私有成员；各 regbase tiling 模板（empty/mix 及后续新增）继承本类，
// 由注册路由机制按优先级调度
class GroupNormGradTilingBase : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit GroupNormGradTilingBase(gert::TilingContext* context) : TilingBaseClass(context) {}
    ~GroupNormGradTilingBase() override = default;
    ParamsGroupNormGrad commonParams;

protected:
    // 1、获取INPUT/OUTPUT/ATTR信息（公共骨架：require开关/HxW解析与InputCheck/ParamsCheck
    // 校验收敛于此，各模板共用；子类按需 override）
    ge::graphStatus GetShapeAttrsInfo() override;
    // 2、获取平台信息（从 compileInfo 统一取值填充 commonParams）
    ge::graphStatus GetPlatformInfo() override;
    // 3、模板能力自判（默认恒 true，特殊条件场景由子类 override）
    bool IsCapable() override;
    // 4、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 5、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override;
    // 6、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 7、计算Workspace大小
    ge::graphStatus GetWorkspaceSize() override;
    // 8、保存Tiling数据
    ge::graphStatus PostTiling() override;
    // 公共输入校验（默认严格版：要求所有维度大于等于1；空tensor等宽松场景由子类 override）
    virtual ge::graphStatus InputCheck(gert::Shape& dyShape);
    // 公共参数校验（默认严格版；C为0等宽松场景由子类 override）
    virtual ge::graphStatus ParamsCheck();
};

} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_GROUPNORMGRAD_H
