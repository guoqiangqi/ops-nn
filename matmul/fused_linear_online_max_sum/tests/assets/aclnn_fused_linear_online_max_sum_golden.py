#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
import numpy as np
import torch

# 加载共享 compare 钩子。Spec.tolerance 只收 2.1 四标准（stat_rel_err/
# binary_equal/cross_check/quant），isclose 是 CLI-only 别名且其 rtol/atol 键
# 会被 _resolve_params 丢弃；--compare close 又会无差别波及 float32 输出。
# 故用 TestSpec compare 钩子做 per-output 路由：output[5] 走 isclose 混合容差，
# 其余输出保持原 stat_rel_err/binary_equal。详见 _fused_linear_online_max_sum_compare.py。
import importlib.util as _ilu
import os as _os
_cmp_spec = _ilu.spec_from_file_location(
    "_floms_compare_aclnn",
    _os.path.join(_os.path.dirname(__file__), "_fused_linear_online_max_sum_compare.py"))
_compare_mod = _ilu.module_from_spec(_cmp_spec)
_cmp_spec.loader.exec_module(_compare_mod)

__spec__ = {"aclnnFusedLinearOnlineMaxSum": "FusedLinearOnlineMaxSumSpec"}


class FusedLinearOnlineMaxSumSpec:

    @staticmethod
    def golden(input, weight, target, vocabStartIndex=0, vocabEndIndex=0,
               logitsMaxLocalOut=None, sumExpLogitsLocalOut=None,
               predictedLogitsLocalOut=None, targetMaskOut=None,
               maskedTargetOut=None, vocabParallelLogitsOutOptional=None, **kwargs):
        vpl = torch.matmul(input.to(torch.float64), weight.t().to(torch.float64)).to(torch.float32)
        logits_max_local = torch.max(vpl, dim=-1)[0]
        logits_sub = vpl - logits_max_local.unsqueeze(dim=-1)
        target_mask = (target < vocabStartIndex) | (target >= vocabEndIndex)
        masked_target = target.clone() - vocabStartIndex
        masked_target[target_mask] = 0
        bt = target.shape[0]
        pad_num = (bt + 7) // 8 * 8 - bt
        if pad_num > 0:
            target_pad = torch.nn.functional.pad(target, (0, pad_num), "constant", 0)
            target_mask_pad = (target_pad < vocabStartIndex) | (target_pad >= vocabEndIndex)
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
        predicted_logits = predicted_logits_1d.view_as(target)
        predicted_logits[target_mask] = 0.0
        logits_exp = torch.exp(logits_sub)
        sum_exp_logits = torch.sum(logits_exp, dim=-1)

        results = [
            logits_max_local,
            sum_exp_logits,
            predicted_logits,
            torch.from_numpy(target_mask_out.astype(np.uint8)),
            masked_target,
        ]
        if vocabParallelLogitsOutOptional is not None:
            results.append(vpl.to(input.dtype))
        return results

    @staticmethod
    def customize_inputs(input, weight, target, vocabStartIndex=0, vocabEndIndex=0,
                         logitsMaxLocalOut=None, sumExpLogitsLocalOut=None,
                         predictedLogitsLocalOut=None, targetMaskOut=None,
                         maskedTargetOut=None, vocabParallelLogitsOutOptional=None, **kwargs):
        tensor_dtypes = kwargs.get("tensor_dtypes", ())
        if len(tensor_dtypes) >= 2:
            import torch
            dt_map = {"float16": torch.float16, "bfloat16": torch.bfloat16}
            dt0 = str(tensor_dtypes[0])
            dt1 = str(tensor_dtypes[1])
            if dt0 in dt_map:
                input = input.to(dt_map[dt0])
                weight = weight.to(dt_map[dt0])
            if dt0 == "bfloat16" and vocabParallelLogitsOutOptional is not None:
                vocabParallelLogitsOutOptional = vocabParallelLogitsOutOptional.to(torch.bfloat16)
        return (input, weight, target, vocabStartIndex, vocabEndIndex,
                logitsMaxLocalOut, sumExpLogitsLocalOut, predictedLogitsLocalOut,
                targetMaskOut, maskedTargetOut, vocabParallelLogitsOutOptional)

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
