#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
post_layer_norm Golden TestSpec（Kernel/GEIR 共用）

依据：outputs/post_layer_norm/01_post_layer_norm_se.md 第 7 章"Golden 计算"
与 §5.2 计算公式严格一致：
  r      = fp32(x) + zoomScaleValue * fp32(res_in)      # residual（kernel: Muls + Add）
  mu     = (Σ_j r[j]) / N                                # 行均值（有偏，除以 N）
  var    = (Σ_j (r[j] - mu)^2) / N                       # 有偏方差（除以 N）
  std    = sqrt(var + epsilon)                           # eps 加在方差上、开方号内
  result = fp16( fp32(gamma) * (r - mu) / std + fp32(beta) )
框架：torch（SE 第 7 章明确，禁止 numpy 替代）。

属性名与 def.cpp OpDef 一致：epsilon / zoomScaleValue（OPTIONAL Float，
tiling 兜底默认 1e-5 / 1.0）。参数顺序：x, res_in, gamma, beta, epsilon, zoomScaleValue。

精度策略（TTK 回调修复 v1，2026-09-03）：
- SE §5.5 精度目标为 "fp16 close rtol=1e-3/atol=1e-8（TTK 默认）"，由 CSV 行级
  precision_tolerances（fast 0.001/1e-08、slice/UB 贴边 0.02/0.02）+
  absolute_precision 承载，属本地 golden 直接比对语义。
- 原声明 cross_check 依赖远端 XPU third_party 端点；本环境仅有 Ascend950 NPU、
  无 XPU 端点（TTK 日志 "no third_party output" → 全量 GOLDEN_FAILURE），故改为
  本地可执行标准。
- TTK validator 规定 Spec.tolerance 仅接受 stat_rel_err/binary_equal/cross_check/
  quant 四个 2.1 标准，isclose 属 CLI-only token 不得写入；因此 standard 取合法
  占位 stat_rel_err（仅用于解除 cross_check 的 XPU 三方依赖），实际逐元素判据由
  TestSpec compare 钩子接管：从 compare_context.csv_fields 解析本用例行级
  rtol/ptol/atol，按 ttk is_close.py 同语义执行 np.isclose(output, golden,
  rtol, atol) 且 (1-precision) <= ptol，与 SE §5.5 分域精度目标精确对齐。
"""

import ast

import numpy as np
import torch

__spec__ = {
    "post_layer_norm": "PostLayerNormTestSpec",
}

# fast/slice 分域阈值（tiling：UB 128KB / 18B-per-elem ≈ 7281），
# 仅用于本地冒烟挑选代表 shape，不参与 golden 计算。
_FAST_MODE_NUM_COL_LIMIT = 7281


def _parse_row_tolerances(csv_fields, output_idx=0):
    """从 CSV 原始行字段解析 legacy 逐输出容差 (rtol, ptol, atol)。

    TTK resolve.py 将 CSV precision_tolerances[idx] 拆为 (rtol, ptol)、
    absolute_precision[idx] 作为 atol 注入 isclose 判据；本函数在 compare
    钩子内对 csv_fields（testcase.original_dict，值为 CSV 原始字符串）做
    同语义解析。解析失败或字段为空时对应值返回 None，由调用方回落
    TTK is_close.py 默认值。
    """
    rtol = ptol = atol = None
    if not csv_fields:
        return rtol, ptol, atol
    raw_pt = csv_fields.get("precision_tolerances")
    if raw_pt:
        try:
            parsed = ast.literal_eval(str(raw_pt))
            if isinstance(parsed, (tuple, list)) and len(parsed) > output_idx:
                pair = parsed[output_idx]
                if isinstance(pair, (tuple, list)) and len(pair) >= 2:
                    rtol, ptol = float(pair[0]), float(pair[1])
        except (ValueError, SyntaxError, TypeError):
            pass
    raw_ap = csv_fields.get("absolute_precision")
    if raw_ap not in (None, ""):
        try:
            ap = ast.literal_eval(str(raw_ap))
            if isinstance(ap, (tuple, list)):
                if len(ap) > output_idx and ap[output_idx] is not None:
                    atol = float(ap[output_idx])
            else:
                atol = float(ap)
        except (ValueError, SyntaxError, TypeError):
            pass
    return rtol, ptol, atol


def _torch_compute(x, res_in, gamma, beta, epsilon=1e-5, zoomScaleValue=1.0):
    """Tensor -> Tensor 共享计算核心（device/dtype 透明，Golden 与 third_party 复用）。

    SE 5.2/5.5 与 kernel 语义（CopyInAndCastF32 → Muls/Add → ReduceSum →
    Sqrt(var+eps) → Div → Mul(gamma)/Add(beta) → CastFrom32To16）明确要求
    fp32 中间精度，因此本核心显式 cast 到 fp32 计算（SE 明确要求的内部固定
    精度，Enable/Promote/provider 三路径下行为一致）；输出转回输入 dtype
    （.to 对 fp16 为 round-to-nearest-even，与硬件 CAST_NONE 一致，SE 5.5）。
    """
    num_col = x.shape[-1]
    # ① residual 相加：r = fp32(x) + zoomScaleValue * fp32(res_in)
    r = x.to(torch.float32) + zoomScaleValue * res_in.to(torch.float32)
    # ② 行均值：mu = Σr / N（aveNum = 1/N）
    mean = r.sum(dim=-1, keepdim=True) / num_col
    # ③ 有偏方差 + epsilon（开方号内）：var = Σ(r-mu)²/N，std = sqrt(var+eps)
    var = (r - mean).pow(2).sum(dim=-1, keepdim=True) / num_col
    std = torch.sqrt(var + epsilon)
    # ④ 归一化 + 仿射（gamma/beta Cast fp32 参与计算）
    y = gamma.to(torch.float32) * (r - mean) / std + beta.to(torch.float32)
    # ⑤ 转回输入 dtype（fp32 → fp16，round-to-nearest-even）
    return y.to(x.dtype)


class PostLayerNormTestSpec:
    """Kernel/GEIR 共用 TestSpec（CSV op_name = post_layer_norm）。"""

    def golden(x, res_in, gamma, beta, epsilon=1e-5, zoomScaleValue=1.0, **kwargs):
        """numpy 输入 → torch 计算 → numpy 输出，单输出返回 [result]。

        cross_check 自动 Promote 契约：golden_mode == "Promote" 时 numpy 输入
        已被 TTK 提升为 fp32，本函数不降精度（cast 到 fp32 对 fp32 无损），
        输出 dtype 跟随提升后的输入 dtype；Enable 模式下输入输出均为 fp16。
        """
        torch_x = torch.from_numpy(np.ascontiguousarray(x))
        torch_res_in = torch.from_numpy(np.ascontiguousarray(res_in))
        torch_gamma = torch.from_numpy(np.ascontiguousarray(gamma))
        torch_beta = torch.from_numpy(np.ascontiguousarray(beta))
        result = _torch_compute(
            torch_x,
            torch_res_in,
            torch_gamma,
            torch_beta,
            epsilon=epsilon,
            zoomScaleValue=zoomScaleValue,
        )
        return [result.detach().cpu().numpy()]

    class ThirdPartyImpl:
        """torch provider 三方实现：接收原 dtype provider Tensor，独立执行。

        禁止调用 Golden wrapper / 复用 Golden 结果；属性在 __init__ 绑定，
        输入在 __call__ 消费，与 def.cpp 的 Input/Attr 名称一致。
        """

        def __init__(self, epsilon=1e-5, zoomScaleValue=1.0, **kwargs):
            self.epsilon = epsilon
            self.zoomScaleValue = zoomScaleValue

        def __call__(self, x, res_in, gamma, beta, **kwargs):
            result = _torch_compute(
                x,
                res_in,
                gamma,
                beta,
                epsilon=self.epsilon,
                zoomScaleValue=self.zoomScaleValue,
            )
            return [result]

    # GEIR 远端派发需要显式 provider 映射（direct class 不可移植）。
    # third_party 保留 GEIR 远端契约：具备 XPU endpoint 的环境仍可经 CLI
    # --compare cross_check 激活三方；本地 TTK 上板路径不再消费（无 XPU 端点）。
    third_party = {"torch": ThirdPartyImpl}
    # TTK 回调修复 v1：cross_check 需要本环境不存在的 XPU third_party 端点，
    # 改为 TTK 2.1 合法本地标准 stat_rel_err（占位，解除三方依赖与 Promote
    # override）；实际判据由下方 compare 钩子按 CSV 行级容差执行 isclose 语义。
    # SE §5.5：fp16 close rtol=1e-3/atol=1e-8（TTK 默认）。
    tolerance = {
        "float16": {"standard": "stat_rel_err"},
    }

    def compare(output, golden, compare_context=None, **kwargs):
        """TTK TestSpec compare 钩子：isclose 语义的本地行级容差比对。

        判据与 ttk/core_modules/comparison/is_close.py 逐语义一致：
          diff = np.isclose(output, golden, rtol, atol, equal_nan=True)
          precision = matched / total
          pass ⇔ (1 - precision) <= ptol
        rtol/ptol 取自本用例 CSV 行 precision_tolerances[0]，atol 取自
        absolute_precision[0]（与 TTK resolve.py 的 legacy 注入同源）；缺失时
        回落 TTK 默认（fp16: rtol=ptol=1e-3, atol=1e-8）。custom compare 采信
        后跳过标准判据，不依赖远端 third_party（本环境无 XPU 端点），也不
        改变 golden 计算语义（golden 计算逻辑未修改）。
        """
        output = np.asarray(output)
        golden = np.asarray(golden)
        csv_fields = compare_context.csv_fields if compare_context is not None else None
        rtol, ptol, atol = _parse_row_tolerances(csv_fields, 0)
        is_fp16 = output.dtype == np.float16
        if rtol is None:
            rtol = 0.001 if is_fp16 else 0.0001
        if ptol is None:
            ptol = 0.001 if is_fp16 else 0.0001
        if atol is None:
            atol = 1e-8
        if output.size == 0 or golden.size == 0:
            return [{"pass": True, "precision": 100.0, "standard": "isclose"}]
        if output.size != golden.size:
            return [
                {
                    "pass": False,
                    "precision": 0.0,
                    "standard": "isclose",
                    "error_info": (
                        f"size mismatch: output {output.size} vs golden {golden.size}"
                    ),
                }
            ]
        if rtol == 0 and atol == 0:
            # 与 is_close.py 一致：全零容差退化为逐元素相等（NaN==NaN 视为相等）
            diff = (output == golden) | (np.isnan(output) & np.isnan(golden))
        else:
            diff = np.isclose(output, golden, rtol=rtol, atol=atol, equal_nan=True)
        n_mismatch = int(np.count_nonzero(~diff))
        precision = (golden.size - n_mismatch) / golden.size
        passed = (1.0 - precision) <= ptol
        item = {
            "pass": bool(passed),
            "precision": precision * 100.0,
            "standard": "isclose",
            "rtol": rtol,
            "ptol": ptol,
            "atol": atol,
        }
        if not passed:
            item["error_info"] = (
                f"isclose tolerance exceeded: rtol={rtol}, atol={atol}, "
                f"mismatch {n_mismatch}/{golden.size} > ptol={ptol}"
            )
        return [item]
