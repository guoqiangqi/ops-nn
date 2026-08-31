#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""E2E golden spec for torch_npu.fused_linear_online_max_sum.

E2E 路径：入参为 torch.Tensor（CPU），返回 torch.Tensor 列表。
框架 (_to_numpy_result) 负责将 torch.Tensor 转为 numpy 供精度比对。
golden 逻辑移植自 geir_fused_linear_online_max_sum_golden.py，去掉 numpy 转换，
packbits 用纯 torch 实现替代 numpy.packbits + np.flip。
"""

import torch

# 加载共享 compare 钩子。Spec.tolerance 只收 2.1 四标准，isclose 是 CLI-only
# 别名且其 rtol/atol 键会被 _resolve_params 丢弃；--compare close 又会无差别波及
# float32 输出。故用 TestSpec compare 钩子做 per-output 路由：output[5] 走 isclose
# 混合容差，其余输出保持原 stat_rel_err/binary_equal。详见 _fused_linear_online_max_sum_compare.py。
import importlib.util as _ilu
import os as _os
_cmp_spec = _ilu.spec_from_file_location(
    "_floms_compare_e2e",
    _os.path.join(_os.path.dirname(__file__), "_fused_linear_online_max_sum_compare.py"))
_compare_mod = _ilu.module_from_spec(_cmp_spec)
_cmp_spec.loader.exec_module(_compare_mod)


__spec__ = {"torch_npu.fused_linear_online_max_sum": "E2EFusedLinearOnlineMaxSumSpec"}


class E2EFusedLinearOnlineMaxSumSpec:
    """E2E 流程 golden — 收到 torch.Tensor，返回 torch.Tensor 列表。"""

    @staticmethod
    def golden(input, weight, target, vocab_start_index=0, vocab_end_index=0,
               vocab_parallel_logits_out_flag=False, **kwargs):
        # matmul 在 float32 下计算，避免 fp16 精度损失
        vpl = torch.matmul(input.to(torch.float32), weight.t().to(torch.float32))
        logits_max_local = torch.max(vpl, dim=-1)[0]
        logits_sub = vpl - logits_max_local.unsqueeze(dim=-1)

        # target mask: True 表示 target 不在 [vocab_start, vocab_end) 范围内
        target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
        masked_target = target.clone() - vocab_start_index
        masked_target[target_mask] = 0

        # pad target 到 8 的倍数，便于 packbits
        bt = target.shape[0]
        pad_num = (bt + 7) // 8 * 8 - bt
        if pad_num > 0:
            target_pad = torch.nn.functional.pad(target, (0, pad_num), "constant", 0)
            target_mask_pad = (target_pad < vocab_start_index) | (target_pad >= vocab_end_index)
        else:
            target_mask_pad = target_mask.clone()

        # packbits 的纯 torch 实现（替代 numpy packbits + flip）
        # 原始 geir: tm (N,8) uint8 → np.flip → np.packbits(MSB first)
        # np.packbits(bitorder='big') 对 [a0..a7] 得 a0*128+..+a7*1
        # flip 后 [b7..b0] → b7*128+..+b0*1
        # 等价: tm[i]*1 + tm[i+1]*2 + ... + tm[i+7]*128
        tm = target_mask_pad.to(torch.uint8).reshape(-1, 8)
        weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=tm.device)
        target_mask_out = (tm * weights).sum(dim=1).to(torch.uint8)

        # gather predicted logits
        partition_vocab_size = vpl.size()[-1]
        logits_2d = logits_sub.view(-1, partition_vocab_size)
        masked_target_1d = masked_target.view(-1)
        arange_1d = torch.arange(start=0, end=logits_2d.size()[0], device=input.device)
        predicted_logits_1d = logits_2d[arange_1d, masked_target_1d]
        predicted_logits = predicted_logits_1d.view_as(target)
        predicted_logits[target_mask] = 0.0

        # sum of exp
        logits_exp = torch.exp(logits_sub)
        sum_exp_logits = torch.sum(logits_exp, dim=-1)

        results = [
            logits_max_local.to(torch.float32),
            sum_exp_logits.to(torch.float32),
            predicted_logits.to(torch.float32),
            target_mask_out,
            masked_target,
        ]
        if vocab_parallel_logits_out_flag:
            results.append(vpl.to(input.dtype))
        else:
            results.append(torch.empty(0, dtype=torch.float32))
        return results

    # compare 钩子接管全部输出的比对路由（返回非 None 即采信，跳过 standards）：
    #   output[5] (vocab_parallel_logits, fp16/bf16) -> isclose 混合容差 (rtol+atol)
    #   float32 输出 -> stat_rel_err(0.001)；int/uint -> binary_equal（逐字复刻框架）
    # tolerance 仍声明 stat_rel_err/binary_equal（validator 只收 2.1 标准），
    # 仅在 compare 未接管时作为 fallback 判据。
    compare = staticmethod(_compare_mod.compare)

    tolerance = {
        "float32": {"standard": "stat_rel_err", "threshold": 0.001},
        "float16": {"standard": "stat_rel_err", "threshold": 0.01},
        "bfloat16": {"standard": "stat_rel_err", "threshold": 0.01},
        "uint8": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
    }
