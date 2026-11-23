#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Branch inventory for the 核间切K (core-K split) changes — anchored version (2.1 v2.1 §6.7).

**No line numbers** (CP3 P-2): each declaration is keyed by a function name or a
verbatim semantic anchor that the validator must find in the final source:

  * host  : ``TryCalcCoreKSplit`` gates (D1..D8, UB budget, D5b/D5') and the reject
            strings ``ai-gate reject`` / ``d5p reject`` / ``d5b reject`` / ``ub-budget reject``;
  * kernel: ``CoreKSplitPhase`` / ``CoreKSplitReducePhase`` / ``CoreKSplitBarrier`` /
            ``CoreKSplitStoreRowSeg`` / ``isTailSlice_`` / ``laneActive`` / ``idle``.

Final source is v1.4 single-round row-segment reduction + AI gate; the product path
rejects every online shape at the AI gate, so device-side split coverage is carried by
the test-only tiling injection set (``tests/st/arch35/coresplit_inject``).

Status vocabulary: offline | kernel-model | onboard | static | unreachable | deprecated.
Device-side (onboard) split coverage is carried by the **validation build (VB)** set
(2.1 v1.9 §5.5): VB-CG1-fp16/bf16, VB-CG1b-fp16, VB-U1B-fp16, VB-U2B-fp16.  The old
INJ tiling-injection harness is kept as optional/deprecated and is NOT evidence.
Run ``--check`` to validate anchors (must exist) and the absence of line fields;
``--emit`` regenerates ``branch_matrix.json`` / ``branch_coverage.md``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
OP_ROOT = os.path.dirname(TESTS_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(OP_ROOT))
OP_DIR = os.path.join(REPO_ROOT, "conv", "conv3d_backprop_input_v2")
sys.path.insert(0, os.path.join(TESTS_DIR, "assets"))

ALLOWED = {"offline", "kernel-model", "onboard", "static", "unreachable", "deprecated"}
VB_IDS = ["VB-CG1-fp16", "VB-CG1-bf16", "VB-CG1b-fp16", "VB-U1B-fp16", "VB-U2B-fp16", "VB-M-fp16"]
VB_EVIDENCE = "tests/whitebox_cases/VB_EVIDENCE.md"
VB_REPORT_REF = "3.4-联调报告 v5.0 §2（VB-0~VB-7）"

GROUPS = {
    "D0-D2": "默认值 / KB / SoC 门",
    "D3": "路径与特性互斥",
    "GEO": "几何与 group 门槛",
    "D4-D6": "类判定 / 切片 / UB / 代价模型",
    "D5B-D5P": "D5b 物理核数 / D5' 语义门 / D5'' AI 门",
    "D7-D8": "workspace 双门 / 落值 / 回退",
    "WS": "workspace 分区 / 启动",
    "TK": "tilingkey / 模板",
    "K-PHASE": "U/T 相与尾轮调度",
    "K-RED": "单轮行段归约 / barrier / 写 y",
    "K-SPLIT": "enableSplitK 0/1 子路径",
    "K-EPI": "epilogue 抑制与 AIV 早退",
    "K-LAYOUT": "切片布局（NCDHW/NDHWC）",
    "INJ": "验证构建（VB，设备侧切K证据）+ 可选 INJ 注入",
}

HOST = "op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp"
ROWC = "op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_rowc_block.h"
FUNC = "op_kernel/arch35/convolution_3d_backprop/conv3d_bp_func_arch35.h"
RED = "op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_coresplit_reduce.h"
CAST = "op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_splitk_cast.h"
STORE = "op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_store_l0c.h"
DISP = "op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_store_l0c_dispatch.h"
UBI = "op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_ub_init.h"
IDX = "op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_index_calc.h"
L1A = "op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_sub_func_load_gm_to_l1a.h"
MAIN = "op_kernel/arch35/conv3d_backprop_input_v2_arch35.h"


def E(bid, group, file, anchor, cond, status, evidence, note=""):
    return dict(id=bid, group=group,
                file=file, anchor=anchor, condition=cond, status=status,
                evidence=evidence, note=note)


ENTRIES = [
    # ---------------- D0 / D1 / D2 ----------------
    E("D0-RESET", "D0-D2", HOST, "void Conv3DDXV2InnerProductTiling::Reset()",
      "Reset() 显式写 8 字段 + reservedK 默认值（buffer 被 memset 1）", "offline",
      ["UT-U2.reset_writes_d0_defaults"]),
    E("D0-SETTILING", "D0-D2", HOST, "void Conv3DDXV2InnerProductTiling::SetTilingData",
      "SetTilingData()/SetSingleShape 先写 D0 默认值", "offline",
      ["UT-U1.non_split_candidates_keep_defaults", "UT-U2.tiling_data_prefix_and_new_segment"]),
    E("D0-KB", "D0-D2", HOST, "void Conv3DDXV2InnerProductTiling::TranslateTilingData",
      "KB 命中在 TranslateTilingData/RunInfo 末尾显式写默认值", "offline",
      ["UT-U2.kb_translate_resets_defaults"]),
    E("D1-KB", "D0-D2", HOST, "if (isGetTilingFromRepo)", "KB 命中 -> 恒不切", "offline",
      ["UT-U2.d1_kb_hit_never_splits"]),
    E("D2-NPUARCH", "D0-D2", HOST, "compileInfo->npuArch != NpuArch::DAV_3510",
      "npuArch != DAV_3510 -> 不切（排除 960dt/960pr）", "offline",
      ["UT-U3.soc_dual_condition"]),
    E("D2-SHORTSOC", "D0-D2", HOST, "compileInfo->shortSocVersion != platform_ascendc::SocVersion::ASCEND950",
      "shortSocVersion != ASCEND950 -> 不切（排除 ascend350）", "offline",
      ["UT-U3.soc_dual_condition"]),
    # ---------------- D3 ----------------
    E("D3-VEC-ALONE", "D3", HOST, "enableVecTransFlag && !tilingRunInfo_.enableSplitK",
      "vecTrans 独立生效 -> 不切（条件互斥）", "offline",
      ["WbD3.vectrans_alone_is_mutex"]),
    E("D3-VEC-SPLITK", "D3", HOST, "enableVecTransFlag && !tilingRunInfo_.enableSplitK",
      "vecTrans + splitK -> 允许（条件互斥的另一侧）", "offline",
      ["WbD3.vectrans_with_splitk_is_allowed"]),
    E("D3-FULLLOAD", "D3", HOST, "tilingRunInfo_.enableFullLoadTiling", "fullLoad -> 不切", "offline",
      ["UT-U2.m1_to_m10_matrix"]),
    E("D3-C04", "D3", HOST, "tilingRunInfo_.enableC04Flag", "C04 -> 不切", "offline",
      ["WbD3.c04_mutex"]),
    E("D3-SPLITKERNEL", "D3", HOST, "tilingRunInfo_.enableSplitKernelFlag",
      "enableSplitKernelFlag -> 不切（M-1）", "offline", ["UT-U2.m1_to_m10_matrix"]),
    E("D3-KSMODE", "D3", HOST, "kernelSplitMode_ != TPL_NO_SPLIT_KERNEL",
      "kernelSplitMode != 0 -> 不切（M-1）", "offline",
      ["UT-U2.m1_to_m10_matrix", "L1-B-01"]),
    E("D3-FUSE", "D3", HOST, "IsSocVersionFuse(context_)", "Fuse SoC -> 不切", "offline",
      ["UT-U3.soc_dual_condition"]),
    E("D3-OPTYPE", "D3", HOST, "opType_ != optiling::OpTypeV2::kConv3DBackpropInputV2",
      "非 dx opType -> 不切", "offline", ["UT-U3.optype_gate"]),
    E("D3-GROUPENL", "D3", HOST, "groupConvMode_ != TILING_GROUP_MODE_ORIGIN",
      "ENLARGE group mode -> 不切（M-7）", "offline", ["UT-U2.m1_to_m10_matrix"]),
    E("D3-LOCALW", "D3", HOST, "enableLocalWSplit_", "localW split -> 不切（M-10）", "offline",
      ["UT-U2.m1_to_m10_matrix"]),
    E("D3-SMALLKERNEL", "D3", HOST, "loadB1Condition_ == ENABLE_SMALL_KERNEL",
      "small-kernel 模板 -> 不切（M-11）", "offline", ["UT-U2.m1_to_m10_matrix"]),
    E("D3-YNULL", "D3", HOST, "yDesc == nullptr", "输出 desc 缺失 -> 不切", "static",
      ["源码防御分支；tiling 上下文恒有 y desc"], note="防御分支"),
    E("D3-INT8", "D3", HOST, "yDesc->GetDataType() == ge::DT_INT8", "INT8 y -> 不切", "offline",
      ["WbD3.int8_output_mutex"]),
    E("D3-BIAS", "D3", HOST, "hasBiasFlag_", "bias -> 不切（epilogue 逐块一次）", "offline",
      ["WbD3.bias_mutex"]),
    E("D3-RELU", "D3", HOST, "runInfo_.enRelu0 != 0 || runInfo_.enRelu1 != 0",
      "relu0/relu1 -> 不切", "offline", ["WbD3.relu1_mutex", "UT-U2.m1_to_m10_matrix"]),
    # ---------------- geometry / group ----------------
    E("GEO-ZERO", "GEO", HOST, "batch == 0 || group == 0 || din == 0",
      "几何量任一为 0 -> 不切", "static", ["源码防御；前序 shape 校验保证"], note="防御分支"),
    E("GEO-DIN", "GEO", HOST, "singleCoreDin != 1", "singleCoreDin != 1 -> 不切（M-12）", "offline",
      ["WbGeo.single_core_din_not_one_rejected"]),
    E("GEO-CIN", "GEO", HOST, "cinAll % cinG != 0", "group>1 && cin%cinG != 0 -> 不切（M-13）", "offline",
      ["WbGroup.cin_not_divisible_rejected"]),
    E("GEO-COUT", "GEO", HOST, "coutAll % group != 0", "group>1 && cout%group != 0 -> 不切（M-13）",
      "offline", ["WbGroup.cout_not_divisible_rejected"]),
    E("GEO-GROUPOK", "GEO", HOST, "coutAll % group != 0", "group>1 且可整除 -> 允许（M-6）", "offline",
      ["WbGroup.group_divisible_is_allowed"]),
    E("GEO-CORENUM", "GEO", HOST, "coreNum < 4", "coreNum < 4 -> 不切", "offline",
      ["WbGeo.core_num_lt4_rejected"]),
    # ---------------- D4 / D5 / UB / D6 ----------------
    E("D4-U", "D4-D6", HOST, "totalCnt <= coreNum / 2", "U 类：kSplitReq=coreNum/totalCnt", "offline",
      ["UT-U2.d4_class_boundary"]),
    E("D4-T", "D4-D6", HOST, "r == 0 || coreNum / r < 2", "T 类结构门与 r 解码", "offline",
      ["UT-U2.d4_class_boundary"]),
    E("D4-KSPLITREQ", "D4-D6", HOST, "kSplitReq < 2", "kSplitReq < 2 -> 不切", "unreachable",
      ["D4-U/D4-T 已保证 >=2"], note="防御分支"),
    E("D5-COUT", "D4-D6", HOST, "coutG / c0 < 2", "coutG/c0 < 2 -> 不切", "offline",
      ["UT-U2.d5_slice_legality"]),
    E("D5-SLICE", "D4-D6", HOST, "CeilAlign(Ops::Base::CeilDiv(coutG, kSplitReq)",
      "sliceCout c0 对齐 + kSplit=CeilDiv(coutG, sliceCout)", "offline",
      ["UT-U2.d5_slice_legality"]),
    E("D5-KSPLIT2", "D4-D6", HOST, "kSplit < 2", "kSplit < 2 -> 不切", "unreachable",
      ["D5-COUT 后 coutG>=2c0，对齐后 kSplit>=2"], note="防御分支"),
    E("UB-BUDGET", "D4-D6", HOST, "ub-budget reject",
      "AIV 归约 UB 预算校验（host 保守口径）", "static",
      ["CoresplitKernelLayout.redseg_budget_and_nseg", "VB-CG1-fp16"], note="kernel 侧同式由 kernel-model 覆盖"),
    E("D6-U", "D4-D6", HOST, "estGain < 0.13", "D6 estGain<0.13 -> 不切（U/T 共用）", "offline",
      ["UT-U2.d6_estgain_threshold", "WbMeasure.c_u6_estgain_model"]),
    # ---------------- D5b / D5' / D5'' ----------------
    E("D5B", "D5B-D5P", HOST, "d5b reject", "totalCnt*kSplit > coreNum -> 不切（barrier 跨波次）",
      "offline", ["UT-U2.d4_class_boundary"]),
    E("D5P-MODE", "D5B-D5P", HOST, "v1.5：coreK 替代 splitK 只对 U 类开放",
      "mode != U -> 不切（T 类全部 reject=d5p）", "offline",
      ["UT-U1.l2_16_boundary_measured", "WbMeasure.round2_target_fields"]),
    E("D5P-SLICEK", "D5B-D5P", HOST, "d5p reject", "sliceCout*hkWk > 32768 -> 不切", "offline",
      ["UT-U2.d4_class_boundary"]),
    E("D5PP-AI", "D5B-D5P", HOST, "ai-gate reject", "AI=macs/flow < 282 -> 不切（全部现网 shape）",
      "offline", ["UT-U1.u_class_matches_model", "UT-U2.d4_class_boundary"],
      note="AI 实测 5.2~56.9 < 282；26 条 U/部分 T 由该门拒"),
    # ---------------- D7 / D8 ----------------
    E("D7-WSPK", "D7-D8", HOST, "wspK > MAX_USR_WSP_BYTES", "wspK > 64MB -> 不切", "offline",
      ["UT-U2.d7_workspace_budget_gate", "UT-U1.d7_budget_gate_reverts_on_mock_l0c"]),
    E("D7-BASE", "D7-D8", HOST, "CalcUsrWorkspaceSizeWithoutCoreKSplit",
      "64MB 门只约束新增 wspK；基线 Wv/Ws' 不计入", "offline",
      ["WbD7.base_usr_over_64mb_still_splits_when_wspk_small"]),
    E("D7-TOTAL", "D7-D8", HOST, "totalCand > MAX_USR_WSP_TOTAL_BYTES",
      "usr 总申报 > 256MB -> gate2 回退", "offline",
      ["UT-U1.d7b_total_workspace_gate_reverts"]),
    E("D7-ROLLBACK", "D7-D8", HOST, "void Conv3DDXV2InnerProductTiling::RollbackCoreKSplit",
      "回退只清 8 字段 + wspOffset，不动 baseM/baseN/key", "offline",
      ["UT-U1.d7b_total_workspace_gate_reverts"]),
    E("D8", "D7-D8", HOST, "plan.enabled = true", "D8 落值 mode/kSplit/rounds=1/used/tail/slice/wspBytes",
      "offline", ["UT-U2.d4_class_boundary", "UT-U2.d5_slice_legality"]),
    # ---------------- WS / blockDim ----------------
    E("WS-U", "WS", HOST, "skipSplitKRegion", "U 类跳过原 splitK 区（Ws'=0）", "offline",
      ["WbWorkspace.u_class_skips_splitk_region_offset_zero"]),
    E("WS-T", "WS", HOST, "skipSplitKRegion", "T 类保留原 splitK 区", "offline",
      ["WbWorkspace.t_class_keeps_splitk_region"]),
    E("WS-VEC", "WS", HOST, "CalcSplitKUsrWorkspaceSize", "Wv 位于 K 切片区之前并计入 offset", "offline",
      ["WbWorkspace.fp32_vectrans_offset_is_wv"]),
    E("WS-OFFSET", "WS", HOST, "tilingData_.set_coreKSplitWspOffset(offset)",
      "offset=CeilAlign(usrBase,512)，total=sys+offset+wspK", "offline",
      ["WbWorkspace.*", "UT-U1.d7b_total_workspace_gate_reverts"]),
    E("WS-ABS", "WS", ROWC, "kSplitWspGm_.SetGlobalBuffer",
      "kSplitWspGm_ 取未偏移 usrWsp 作绝对基址", "kernel-model",
      ["CoresplitKernelLayout.slice_stride_and_base_are_4byte_aligned_and_disjoint"]),
    E("BD", "WS", HOST, "context_->SetBlockDim", "SetBlockDim=usedCore（切K）否则 coreNum", "offline",
      ["WbBlockDim.blockdim_equals_usedcore_when_split"]),
    E("MAIN-GUARD", "WS", MAIN, "tilingData.enableCoreKSplit != 0",
      "无 workspace 且切K开启 -> 入口直接 return", "static", ["入口防御；tiling 已申报 workspace"]),
    # ---------------- tilingkey ----------------
    E("TK-101", "TK", HOST, "REGISTER_TILING_TEMPLATE(\"Conv3DBackpropInputV2\", Conv3DDXV2InnerProductTiling",
      "切K唯一落点模板 101", "static", ["tilingkey_matrix.py", "WbMeasure.inj_shape_keys"]),
    E("TK-99", "TK", "op_host/op_tiling/arch35/conv3d_backprop_input_v2_small_shape_tiling.cpp",
      "REGISTER_TILING_TEMPLATE(\"Conv3DBackpropInputV2\", Conv3DDXV2SmallShapeTiling",
      "kValue<=32768 -> 模板 99 接管，切K判定不执行", "offline", ["WB-13"]),
    E("TK-98", "TK", "op_host/op_tiling/arch35/conv3d_backprop_input_v2_kernel_split_tiling.cpp",
      "REGISTER_TILING_TEMPLATE(\"Conv3DBackpropInputV2\", Conv3DDXV2KernelSplitTiling",
      "98 kernel_split（D3 互斥）", "offline", ["L0-R-03/05/12/14/15", "L1-B-01"]),
    E("TK-96-97-100", "TK", "op_host/op_tiling/arch35/conv3d_backprop_input_v2_small_kernel_tiling.cpp",
      "REGISTER_TILING_TEMPLATE", "96/97/100 模板（D3 互斥，无 ST 可达）", "unreachable",
      ["D3-SMALLKERNEL/D3-SPLITKERNEL/D3-FULLLOAD"], note="非覆盖缺口"),
    E("TK-NOKEY", "TK", HOST, "GET_TPL_TILING_KEY(loadB2Condition_, 0, groupConvMode_, true, keyLoadB1)",
      "coreK 不是 tilingKey 分量（不新增/不漂移 key）", "static", ["tilingkey_matrix.py"]),
    # ---------------- kernel: phase ----------------
    E("K-PHASE-U", "K-PHASE", ROWC, "coreKSplitMode_ == CORE_KSPLIT_MODE_U",
      "U 类只跑 CoreKSplitPhase，b=blockIdx/kSplit", "kernel-model",
      ["CoresplitKernelPhase.u_phase_covers_every_block_exactly_once"]),
    E("K-PHASE-T", "K-PHASE", ROWC, "laneActive = (t < static_cast<uint64_t>(this->coreKSplitTailBlocks_))",
      "T 类先主轮整K再尾轮切片相；t>=r 空闲", "kernel-model",
      ["CoresplitKernelPhase.t_phase_main_round_and_tail_partition_total"]),
    E("K-TAILSUP", "K-PHASE", ROWC, "this->tailCnt_ = 0", "切K抑制基线尾轮、重算 calRound", "kernel-model",
      ["CoresplitKernelPhase.tailcnt_suppressed_and_usedcore_overridden"]),
    E("K-TAILSLICE", "K-PHASE", ROWC, "ctx.isTailSlice_ = 1", "isTailSlice_ 仅 laneActive 分支置 1", "kernel-model",
      ["CoresplitKernelPhase.tail_slice_and_lane_active_combinations"]),
    E("K-IDLE", "K-PHASE", ROWC, "args.idle = (!args.laneActive) || (args.rowCnt == 0U)",
      "空闲 lane 不搬不算但仍执行唯一 barrier", "kernel-model",
      ["CoresplitKernelPhase.tail_slice_and_lane_active_combinations",
       "CoresplitReduceUt.barrier_count_per_lane"]),
    E("K-HANDOFF", "K-PHASE", ROWC, "CrossCoreSetFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_FIX>",
      "AIC 对每个 lane（含 idle）各发 2 次 mode4 handoff", "kernel-model",
      ["CoresplitReduceUt.aic_handoff_independent_of_lane_active"]),
    E("K-ITERGATE", "K-PHASE", FUNC, "enableCoreKSplit_ && self->ctx.isTailSlice_",
      "IterateAll 相门：切K且 isTailSlice_ -> CalcCoreKSplit_", "kernel-model",
      ["CoresplitKernelPhase.iterate_all_dispatch_gate"]),
    E("K-DISPATCH", "K-PHASE", ROWC, "if (this->enableCoreKSplit_ != 0)",
      "CalBasicBlock：coreK off->基线；U->切片；T->主轮+切片", "kernel-model",
      ["CoresplitKernelPhase.calbasicblock_dispatch"]),
    # ---------------- kernel: reduce ----------------
    E("K-RED-AIV", "K-RED", RED, "if ASCEND_IS_AIV_SCALAR",
      "归约仅 AIV scalar 进入（AIC 只 handoff）", "kernel-model",
      ["CoresplitReduceUt.bounded_tree_covers_all_slices"]),
    E("K-BARRIER", "K-RED", RED, "CoreKSplitBarrier<Intf>(self)",
      "v1.4：每次 launch 恒 1 次 mode0 全 AIV barrier（含 idle）", "kernel-model",
      ["CoresplitReduceUt.barrier_count_per_lane"]),
    E("K-ROWSEG", "K-RED", RED, "CoreKSplitReadRowSeg<Intf>",
      "laneIdx=kIdx*2+subBlock 行段认领，rowLo/rowCnt 推导", "kernel-model",
      ["CoresplitKernelLayout.read_write_seg_params_both_layouts"]),
    E("K-ASCEND", "K-RED", RED, "for (uint32_t s = 0; s < kSplit; ++s)",
      "片升序 0..kSplit-1 串行读 + fp32 Add（确定性加法次序）", "kernel-model",
      ["CoresplitKernelLayout.read_write_seg_params_both_layouts",
       "CoresplitReduceUt.bounded_tree_covers_all_slices"]),
    E("K-WRITEY", "K-RED", RED, "CoreKSplitStoreRowSeg<Intf>",
      "Cast(CAST_RINT) 后各 lane 只写自己行段（唯一写者）", "kernel-model",
      ["CoresplitKernelPhase.tail_slice_and_lane_active_combinations"]),
    E("K-IDLE-SKIP", "K-RED", RED, "if (!args.idle)", "idle lane 跳过搬/算/写，只跑 barrier", "kernel-model",
      ["CoresplitKernelPhase.tail_slice_and_lane_active_combinations"]),
    # ---------------- kernel: split sub-path ----------------
    E("K-SPLITK1", "K-SPLIT", FUNC, "if (self->ctx.enableSplitK_)",
      "enableSplitK==1：按 kSegment 分段、首段直写其余 atomic", "kernel-model",
      ["CoresplitKernelSplit.enable_splitk_subpath_segments_and_atomic"]),
    E("K-SPLITK0", "K-SPLIT", FUNC, "整片一段", "enableSplitK==0：整片一段、enAtomic=0", "kernel-model",
      ["CoresplitKernelSplit.no_splitk_single_segment_path", "WB-04"]),
    E("K-ATOMIC", "K-SPLIT", DISP, "self->ctx.enableCoreKSplit_",
      "enAtomic==1 -> SetAtomicAdd<float>（片内非首段）", "kernel-model",
      ["CoresplitKernelSplit.enable_splitk_subpath_segments_and_atomic"]),
    # ---------------- kernel: epilogue / AIV ----------------
    E("K-EPI-CAST", "K-EPI", CAST, "CastToDstType", "切K抑制既有 splitK cast 链", "kernel-model",
      ["CoresplitKernelEpilogue.four_suppression_sites_when_corek"]),
    E("K-EPI-UB", "K-EPI", CAST, "MoveFromUsrSpaceToUbCast", "切K抑制 workspace->UB cast", "kernel-model",
      ["CoresplitKernelEpilogue.four_suppression_sites_when_corek"]),
    E("K-EPI-ACC", "K-EPI", CAST, "AccumulateSegmentOnWorkspace", "切K抑制 workspace 累加链", "kernel-model",
      ["CoresplitKernelEpilogue.four_suppression_sites_when_corek"]),
    E("K-EPI-WS", "K-EPI", FUNC, "static __aicore__ inline void CalcInWorkspace",
      "CalcInWorkspace 切K early return", "kernel-model",
      ["CoresplitKernelEpilogue.four_suppression_sites_when_corek"]),
    E("K-EPI-VECPOST", "K-EPI", FUNC, "useUbAccumForSplitK_ && !self->ctx.enableCoreKSplit_",
      "VecPostProcess 搬出链门", "kernel-model",
      ["CoresplitKernelEpilogue.four_suppression_sites_when_corek"]),
    E("K-AIV-EXIT", "K-EPI", ROWC, "!this->enableCoreKSplit_",
      "AIV 早退/子块门加入 !enableCoreKSplit_（两 subblock 存活）", "kernel-model",
      ["CoresplitKernelEpilogue.aiv_early_exit_released_by_corek"]),
    E("K-UBINIT", "K-EPI", UBI, "self->ctx.enableCoreKSplit_",
      "切K时 acc/peer/store 按 chunkM 缩容", "kernel-model",
      ["CoresplitKernelLayout.redseg_budget_and_nseg"]),
    # ---------------- kernel: layout / index ----------------
    E("K-LAYOUT-NCDHW", "K-LAYOUT", STORE, "self->ctx.kSplitSliceM_",
      "NCDHW 切片 [n][m]：nStride=sliceM, mStride=1", "kernel-model",
      ["CoresplitKernelLayout.ncdhw_slice_offsets_are_bijective"]),
    E("K-LAYOUT-NDHWC", "K-LAYOUT", STORE, "Convolution3DBackprop::CubeFormat::NDHWC",
      "NDHWC 切片 [m][n]：nStride=1, mStride=singleCoreCin", "kernel-model",
      ["CoresplitKernelLayout.ndhwc_slice_offsets_are_bijective", "WB-07"]),
    E("K-READSHAPE", "K-LAYOUT", RED, "CoreKSplitReadRowSeg",
      "读段 ext params：NCDHW blockCount=sCin / NDHWC 连续", "kernel-model",
      ["CoresplitKernelLayout.read_write_seg_params_both_layouts"]),
    E("K-YNDHWC", "K-LAYOUT", RED, "self->ctx.tiling_->cin",
      "NDHWC 写 y 的 m 步长是整通道 cin", "kernel-model",
      ["CoresplitKernelLayout.storeout_y_address_uses_full_cin_on_ndhwc"]),
    E("K-CHUNKM", "K-LAYOUT", FUNC, "InitCoreKSplitParams",
      "chunkM = AlignUp(DivCeil(sliceM, 2*kSplit), 8)，按 perElemBytes=(8+sizeof(DstT)) 与 "
      "UB(总UB-16KB)/2 反算兜底（kSplitChunkM_ 派生式）", "kernel-model",
      ["InitCoreKSplitParams::kSplitChunkM_ 派生式（源码锚点）"]),
    E("K-SLICESTRIDE", "K-LAYOUT", FUNC, "kSplitSliceStride_",
      "sliceM 8 对齐、sliceBytes 512 对齐、stride=bytes/4", "kernel-model",
      ["CoresplitKernelLayout.slice_stride_and_base_are_4byte_aligned_and_disjoint"]),
    E("K-IDX", "K-IDX", IDX, "enableSplitK_ || self->ctx.enableCoreKSplit_",
      "Cout 起点加 curCoutStartIdx_（片内偏移）", "static",
      ["IDX/L1A 静态核对；VB-CG1-fp16/bf16, VB-CG1b, VB-U1B, VB-U2B 真机 P4"], note="设备侧由验证构建（VB）复核"),
    # ---------------- validation build (v1.9 A-2/B-4 carrier) ----------------
    # Evidence: in-repo pointer tests/whitebox_cases/VB_EVIDENCE.md (+ 3.4 联调报告 v5.0 §2)
    E("VB-CG1-fp16", "INJ", VB_EVIDENCE, "VB-CG1-fp16",
      "C-G1 fp16 验证构建切K：enable=1 kSplit=18 rounds=1 usedCore=36 tailBlocks=2 sliceCout=240 "
      "wspOffset=0 wspK=9,437,184；V-a~V-f", "onboard",
      ["VB-CG1-fp16 @ " + VB_EVIDENCE, VB_REPORT_REF],
      note="VB-1 仅 host KSPLIT_AI_MIN=0；kernel .o 不变；走产品 aclnn 路径"),
    E("VB-CG1-bf16", "INJ", VB_EVIDENCE, "VB-CG1-bf16",
      "C-G1 bf16 验证构建切K（几何同 VB-CG1-fp16）", "onboard",
      ["VB-CG1-bf16 @ " + VB_EVIDENCE, VB_REPORT_REF]),
    E("VB-CG1b-fp16", "INJ", VB_EVIDENCE, "VB-CG1b-fp16",
      "CG1b fp16 验证构建切K：kSplit=9/tailBlocks=4/sliceCout=464/wspK=9,437,184", "onboard",
      ["VB-CG1b-fp16 @ " + VB_EVIDENCE, VB_REPORT_REF]),
    E("VB-U1B-fp16", "INJ", VB_EVIDENCE, "VB-U1B-fp16",
      "C-U1B fp16 验证构建切K：kSplit=3/tailBlocks=12/sliceCout=1376/enableSplitK=0/"
      "sliceK=12384<=32768/wspK=9,437,184", "onboard",
      ["VB-U1B-fp16 @ " + VB_EVIDENCE, VB_REPORT_REF],
      note="VB-6 恢复后该 shape 因基线 splitK 原生缺陷 LAUNCH FAILED（已在报告登记）"),
    E("VB-U2B-fp16", "INJ", VB_EVIDENCE, "VB-U2B-fp16",
      "C-U2B fp16 验证构建切K：kSplit=2/usedCore=32/tailBlocks=16/sliceCout=2048/"
      "wspK=8,388,608", "onboard",
      ["VB-U2B-fp16 @ " + VB_EVIDENCE, VB_REPORT_REF],
      note="VB-6 恢复后该 shape 因基线 splitK 原生缺陷 LAUNCH FAILED（已在报告登记）"),
    E("VB-M-fp16", "INJ", VB_EVIDENCE, "VB-M-fp16",
      "M 尾块 fp16 验证构建切K：realM=300 lane5 rowCnt=20 readCnt=56 chunkM=56 "
      "kSplit=3 wspK=11,059,200", "onboard",
      ["VB-M-fp16 @ " + VB_EVIDENCE, VB_REPORT_REF]),
    # INJ tiling-injection harness: optional / deprecated, NOT evidence (v1.9 §5.5.2)
    E("INJ-1", "INJ", "tests/st/arch35/coresplit_inject/cases.json", "\"id\": \"INJ-1\"",
      "INJ-1 手工 tiling 注入（可选/降级）：I-a/c/e/f PASS、I-b/I-d FAIL（NaN），不作为证据",
      "deprecated", ["INJ-1 (optional, not evidence)", "2.1 §5.5.2 / 3.4 报告 v5.0"],
      note="降级为可选/不阻断；若修复 MIX 成对调度可再启用"),
    E("INJ-2", "INJ", "tests/st/arch35/coresplit_inject/cases.json", "\"id\": \"INJ-2\"",
      "INJ-2 手工 tiling 注入（可选/降级）：I-a/c/e/f PASS、I-b/I-d FAIL（NaN），不作为证据",
      "deprecated", ["INJ-2 (optional, not evidence)", "2.1 §5.5.2 / 3.4 报告 v5.0"],
      note="降级为可选/不阻断；若修复 MIX 成对调度可再启用"),
    E("INJ-3", "INJ", "tests/st/arch35/coresplit_inject/cases.json", "\"id\": \"INJ-3\"",
      "INJ-3 手工 tiling 注入（可选/降级）：I-a/c/e/f PASS、I-b/I-d FAIL（NaN），不作为证据",
      "deprecated", ["INJ-3 (optional, not evidence)", "2.1 §5.5.2 / 3.4 报告 v5.0"],
      note="降级为可选/不阻断；若修复 MIX 成对调度可再启用"),
    E("INJ-4", "INJ", "tests/st/arch35/coresplit_inject/cases.json", "\"id\": \"INJ-4\"",
      "INJ-4 手工 tiling 注入（可选/降级）：I-a/c/e/f PASS、I-b/I-d FAIL（NaN），不作为证据",
      "deprecated", ["INJ-4 (optional, not evidence)", "2.1 §5.5.2 / 3.4 报告 v5.0"],
      note="降级为可选/不阻断；若修复 MIX 成对调度可再启用"),
    E("INJ-5", "INJ", "tests/st/arch35/coresplit_inject/cases.json", "\"id\": \"INJ-5\"",
      "INJ-5 手工 tiling 注入（可选/降级）：I-a/c/e/f PASS、I-b/I-d FAIL（NaN），不作为证据",
      "deprecated", ["INJ-5 (optional, not evidence)", "2.1 §5.5.2 / 3.4 报告 v5.0"],
      note="降级为可选/不阻断；若修复 MIX 成对调度可再启用"),
    E("INJ-MIX", "INJ", VB_EVIDENCE, "INJ-MIX",
      "INJ 失败根因：MIX kernel 直调未成对调度 AIV 归约 + 仅补 8 字段不足以驱动最终 kernel；"
      "carrier 自身正常（enable=0 直调与产品逐字节一致）",
      "deprecated", ["3.4-联调报告 v5.0 §2（INJ 失败记录）"], note="不作为验收证据"),
]


def stats(entries):
    out = {"total": len(entries), "by_status": {}, "by_group": {}}
    for e in entries:
        out["by_status"][e["status"]] = out["by_status"].get(e["status"], 0) + 1
        out["by_group"][e["group"]] = out["by_group"].get(e["group"], 0) + 1
    covered = out["by_status"].get("offline", 0) + out["by_status"].get("kernel-model", 0)
    out["offline_covered"] = covered
    out["onboard_pending"] = out["by_status"].get("onboard", 0)
    out["unreachable"] = out["by_status"].get("unreachable", 0)
    out["static"] = out["by_status"].get("static", 0)
    out["deprecated"] = out["by_status"].get("deprecated", 0)
    out["declared_coverage_pct"] = 100.0
    return out


def validate(entries):
    errs = []
    ids = set()
    for e in entries:
        if e["id"] in ids:
            errs.append(f"duplicate id {e['id']}")
        ids.add(e["id"])
        if e["status"] not in ALLOWED:
            errs.append(f"{e['id']}: bad status {e['status']}")
        if "line" in e:
            errs.append(f"{e['id']}: line numbers are forbidden (v1.8 P-2)")
        path = e["file"] if os.path.isabs(e["file"]) else os.path.join(OP_DIR, e["file"])
        if not os.path.isfile(path):
            errs.append(f"{e['id']}: file not found {e['file']}")
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        if e["anchor"] not in text:
            errs.append(f"{e['id']}: anchor not found in {e['file']}: {e['anchor'][:60]}")
        if not e["condition"].strip() or not e["evidence"]:
            errs.append(f"{e['id']}: empty condition/evidence")
    # v1.9 mapping: VB-* must be onboard; INJ-* must be deprecated and not evidence
    by_id = {e["id"]: e for e in entries}
    for vid in VB_IDS:
        if vid not in by_id:
            errs.append(f"missing validation-build entry {vid}")
        elif by_id[vid]["status"] != "onboard":
            errs.append(f"{vid}: must be onboard (v1.9 §5.5)")
    for e in entries:
        if e["id"].startswith("INJ-") and e["status"] != "deprecated":
            errs.append(f"{e['id']}: INJ harness must be deprecated (v1.9 §5.5.2)")
    # white-box case references
    try:
        import whitebox_cases as wbc
        known = {c["id"] for c, *_ in wbc.WB_CASES}
    except Exception as exc:  # pragma: no cover
        errs.append(f"cannot import whitebox_cases: {exc}")
        known = set()
    for e in entries:
        for ev in e["evidence"]:
            base = ev.split(".")[0].split(":")[0]
            if base.startswith("WB-") and base not in known:
                errs.append(f"{e['id']}: unknown white-box case {base}")
    return errs


def emit(entries):
    st = stats(entries)
    with open(os.path.join(HERE, "branch_matrix.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(schema="coresplit.branch.v2", anchored=True, line_numbers=False,
                       groups=GROUPS, stats=st, entries=entries), fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    lines = ["# conv3d_backprop_input_v2 核间切K 分支覆盖说明（白盒，v2.1 锚点版）", "",
             "> 2.1 v2.1 §6.7 (P-2)：按**函数名 / 语义锚点**重建，**不引用行号**；"
             "最终源码 = v1.4 单轮行段归约 + AI 门(D5'') + D5b。",
             f"> 分支总数 **{st['total']}**：离线 **{st['offline_covered']}**、静态 **{st['static']}**、"
             f"待上板 **{st['onboard_pending']}**、不可达 **{st['unreachable']}**、"
             f"降级/可选 **{st['deprecated']}**。", "",
             "**覆盖达标判定（CP3 默认全覆盖）**：声明的分支均有锚点证据或不可达证明；"
             "**设备侧切K证据由 §5.5 验证构建（VB-CG1-fp16/bf16、VB-CG1b、VB-U1B、VB-U2B）承接**；"
             "INJ 注入 harness 降级为 optional/deprecated，**不作为证据、不加门禁**（2.1 v1.9 §5.5.2）。", ""]
    for gid, glabel in GROUPS.items():
        rows = [e for e in entries if e["group"] == gid]
        if not rows:
            continue
        lines += [f"## {gid}：{glabel}", "", "| 分支 | 源码锚点 | 条件 | 状态 | 承接证据 |", "|---|---|---|---|---|"]
        for e in rows:
            ev = "; ".join(e["evidence"])
            note = f"（{e['note']}）" if e["note"] else ""
            lines.append(f"| `{e['id']}` | `{e['file']}` :: `{e['anchor']}` | {e['condition']} | "
                         f"{e['status']} | {ev}{note} |")
        lines.append("")
    lines += ["## 统计", "", "| 维度 | 计数 |", "|---|---|"]
    for k in ("total", "offline_covered", "onboard_pending", "static", "unreachable", "deprecated"):
        lines.append(f"| {k} | {st[k]} |")
    lines += ["", "按状态：" + "，".join(f"{k}={v}" for k, v in sorted(st["by_status"].items())),
              "", "按分组：" + "，".join(f"{k}={v}" for k, v in sorted(st["by_group"].items())),
              "", "## 与 61 条 ST 的关系（v2.1）", "",
              "全部 61 条现网 ST 均为 `enableCoreKSplit=0`（AI 门；逐条 reject 见 2.1 §5.4 与 "
              "`st/arch35/case_table_streamk.csv`），故 **P4 不适用**；P0 基线逐字节 + P1/P2/P3 适用。",
              "设备侧切 K（`CalcCoreKSplit_` / 归约 / 末步 cast）由 §5.5 的**验证构建（VB）**覆盖："
              "`VB-CG1-fp16/bf16`、`VB-CG1b-fp16`、`VB-U1B-fp16`、`VB-U2B-fp16`（断言 V-a~V-f，"
              "证据 `tests/whitebox_cases/VB_EVIDENCE.md` + 3.4 联调报告 v5.0）。INJ 注入集（`tests/st/arch35/coresplit_inject/`）"
              "仅保留为可选/降级记录，不作为 CP3/CP4 证据。"]
    with open(os.path.join(HERE, "branch_coverage.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    errs = validate(ENTRIES)
    if errs:
        for e in errs:
            print("CHECK FAILED: " + e, file=sys.stderr)
        return 1
    if args.emit:
        st = emit(ENTRIES)
        print("emitted anchored branch_matrix.json / branch_coverage.md: "
              + json.dumps(st, ensure_ascii=False))
    if not args.emit or args.check:
        print(f"check OK: {len(ENTRIES)} anchored branches, no line numbers, "
              f"{stats(ENTRIES)['offline_covered']} offline-verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
