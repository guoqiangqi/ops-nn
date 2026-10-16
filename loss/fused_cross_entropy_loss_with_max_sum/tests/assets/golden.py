# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FCE reference: torch primitives, cross_check L0; kernel / ACLNN / eager.

The three row inputs and both operator outputs are FP32. Only vocab accepts
FP16/BF16/FP32. Mixed-dtype subtraction widens vocab to the row dtype naturally.
Kernel/ACLNN require TTK Promote for three-party checks; the framework owns
input promotion, and reference results are not narrowed. Eager retains its
FP64 workaround for unpromoted custom-plugin inputs.
"""

import torch

__spec__ = {
    "fused_cross_entropy_loss_with_max_sum": "FusedCrossEntropyLossWithMaxSumKernelSpec",
    "aclnnFusedCrossEntropyLossWithMaxSum": "FusedCrossEntropyLossWithMaxSumAclnnSpec",
    "torch_npu.npu_fused_cross_entropy_loss_with_max_sum": "FusedCrossEntropyLossWithMaxSumE2eSpec",
}

_L0 = {
    "float32": {"standard": "cross_check", "level": "L0"},
    "float16": {"standard": "cross_check", "level": "L0"},
    "bfloat16": {"standard": "cross_check", "level": "L0"},
}


def _compute(logits_max, sum_exp_logits, predicted_logits, vocab=None):
    """One formula for CPU/GPU; use the precision of the supplied row tensors."""
    loss = torch.log(sum_exp_logits) - predicted_logits
    if vocab is None:
        return [loss]
    delta = vocab - logits_max.reshape(-1, 1)
    denominator = sum_exp_logits.reshape(-1, 1)
    softmax = torch.exp(delta) / denominator
    if delta.dtype == torch.float32:
        # Avoid FP32 intermediate overflow when the quotient is still finite.
        half_exp = torch.exp(delta * 0.5)
        softmax = torch.where(
            delta > 80.0, (half_exp / denominator) * half_exp, softmax
        )
    return [loss, softmax]


def _torch_reference(
    logits_max, sum_exp_logits, predicted_logits, vocab_parallel_logits=None, **kwargs
):
    """GPU reference; no explicit casts or conversion cache in timed calls."""
    outs = _compute(logits_max, sum_exp_logits, predicted_logits, vocab_parallel_logits)
    if vocab_parallel_logits is None:
        # Kernel/eager test transport uses a placeholder, not a computed softmax.
        outs.append(torch.ones(1, dtype=outs[0].dtype))
    return outs


def _aclnn_reference(
    logitsMax,
    sumExpLogits,
    predictedLogits,
    labelSmoothing=0.0,
    inputOptional=None,
    weightOptional=None,
    vocabParallelLogitsOptional=None,
    lossOut=None,
    softMaxOutOptional=None,
    **kwargs,
):
    """Exact ACLNN parameter order; CPU follows Promote, GPU stays FP32."""
    return _compute(
        logitsMax, sumExpLogits, predictedLogits, vocabParallelLogitsOptional
    )


class FusedCrossEntropyLossWithMaxSumKernelSpec:
    """Requires TTK Promote; only converts NumPy/Torch containers, not dtypes."""

    @staticmethod
    def golden(
        logits_max,
        sum_exp_logits,
        predicted_logits,
        input=None,
        weight=None,
        vocab_parallel_logits=None,
        label_smoothing=0.0,
        **kwargs,
    ):
        outs = _torch_reference(
            *(
                None if x is None else torch.from_numpy(x)
                for x in (
                    logits_max,
                    sum_exp_logits,
                    predicted_logits,
                    vocab_parallel_logits,
                )
            )
        )
        return [out.numpy() for out in outs]

    third_party = {"torch": _torch_reference}
    tolerance = _L0


class FusedCrossEntropyLossWithMaxSumAclnnSpec:
    golden = staticmethod(_aclnn_reference)
    third_party = {"torch": _aclnn_reference}
    tolerance = _L0


class FusedCrossEntropyLossWithMaxSumE2eSpec:
    """Keep the requested FP64 fallback for TTK's unpromoted eager plugin inputs."""

    @staticmethod
    def golden(
        logits_max,
        sum_exp_logits,
        predicted_logits,
        label_smoothing=0.0,
        input=None,
        weight=None,
        vocab_parallel_logits=None,
        **kwargs,
    ):
        return _compute(
            logits_max.double(),
            sum_exp_logits.double(),
            predicted_logits.double(),
            None if vocab_parallel_logits is None else vocab_parallel_logits.double(),
        )

    third_party = {"torch": _torch_reference}
    tolerance = _L0
