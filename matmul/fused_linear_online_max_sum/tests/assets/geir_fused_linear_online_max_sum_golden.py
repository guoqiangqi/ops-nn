#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
import numpy as np
import torch

try:
    from ml_dtypes import bfloat16 as ml_bfloat16
except ImportError:
    ml_bfloat16 = None


def _to_numpy(tensor):
    if tensor.dtype == torch.bfloat16 and ml_bfloat16 is not None:
        return tensor.view(torch.int16).numpy().view(ml_bfloat16)
    return tensor.numpy()


def _from_numpy(arr):
    if ml_bfloat16 is not None and arr.dtype == ml_bfloat16:
        return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


# 加载共享 compare 钩子。Spec.tolerance 只收 2.1 四标准，isclose 是 CLI-only
# 别名且其 rtol/atol 键会被 _resolve_params 丢弃；--compare close 又会无差别波及
# float32 输出。故用 TestSpec compare 钩子做 per-output 路由：output[5] 走 isclose
# 混合容差，其余输出保持原 stat_rel_err/binary_equal。详见 _fused_linear_online_max_sum_compare.py。
# 注：本文件与 kernel_*_golden.py 注册同名 op（spec loader first-wins，geir 字母序在前），
# kernel 通路实际加载本文件，故 compare 钩子须在此声明。
import importlib.util as _ilu
import os as _os
_cmp_spec = _ilu.spec_from_file_location(
    "_floms_compare_geir",
    _os.path.join(_os.path.dirname(__file__), "_fused_linear_online_max_sum_compare.py"))
_compare_mod = _ilu.module_from_spec(_cmp_spec)
_cmp_spec.loader.exec_module(_compare_mod)

__spec__ = {"fused_linear_online_max_sum": "FusedLinearOnlineMaxSumKernelSpec"}


class FusedLinearOnlineMaxSumKernelSpec:
    @staticmethod
    def golden(input, weight, target, vocab_start_index=0, vocab_end_index=0,
               vocab_parallel_logits_out_flag=False, **kwargs):
        input_t = _from_numpy(input)
        weight_t = _from_numpy(weight)
        target_t = _from_numpy(target)
        vpl = torch.matmul(input_t.to(torch.float32), weight_t.t().to(torch.float32))
        logits_max_local = torch.max(vpl, dim=-1)[0]
        logits_sub = vpl - logits_max_local.unsqueeze(dim=-1)
        target_mask = (target_t < vocab_start_index) | (target_t >= vocab_end_index)
        masked_target = target_t.clone() - vocab_start_index
        masked_target[target_mask] = 0
        bt = target_t.shape[0]
        pad_num = (bt + 7) // 8 * 8 - bt
        if pad_num > 0:
            target_pad = torch.nn.functional.pad(target_t, (0, pad_num), "constant", 0)
            target_mask_pad = (target_pad < vocab_start_index) | (target_pad >= vocab_end_index)
        else:
            target_mask_pad = target_mask.clone()
        tm_uint8 = target_mask_pad.to(torch.uint8).cpu().numpy().reshape([-1, 8])
        tm_flip = np.flip(tm_uint8, axis=1)
        target_mask_out = np.packbits(tm_flip, axis=1).reshape(-1)
        partition_vocab_size = vpl.size()[-1]
        logits_2d = logits_sub.view(-1, partition_vocab_size)
        masked_target_1d = masked_target.view(-1)
        arange_1d = torch.arange(start=0, end=logits_2d.size()[0])
        predicted_logits_1d = logits_2d[arange_1d, masked_target_1d]
        predicted_logits = predicted_logits_1d.view_as(target_t)
        predicted_logits[target_mask] = 0.0
        logits_exp = torch.exp(logits_sub)
        sum_exp_logits = torch.sum(logits_exp, dim=-1)
        results = [
            logits_max_local.numpy().astype(np.float32),
            sum_exp_logits.numpy().astype(np.float32),
            predicted_logits.numpy().astype(np.float32),
            target_mask_out.astype(np.uint8),
            masked_target.numpy(),
        ]
        if vocab_parallel_logits_out_flag:
            results.append(_to_numpy(vpl.to(input_t.dtype)))
        else:
            results.append(np.array([], dtype=np.float32))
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
