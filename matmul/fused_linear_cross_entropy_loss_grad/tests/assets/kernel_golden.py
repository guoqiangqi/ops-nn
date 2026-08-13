__spec__ = {"fused_linear_cross_entropy_loss_grad": "FusedLinearCrossEntropyLossGradKernelTestSpec"}

import numpy as np


def _golden_impl(grad, input, weight, target_mask, masked_target,
                 logits_max=None, sum_exp_logits=None, softmax=None,
                 **kwargs):
    BT = input.shape[0]
    V = weight.shape[0]
    H = weight.shape[1]

    input_f32 = input.astype(np.float32)
    weight_f32 = weight.astype(np.float32)
    grad_f32 = grad.astype(np.float32) if grad.ndim >= 1 else np.ones(BT, dtype=np.float32)

    if softmax is not None and softmax.ndim >= 2:
        return _golden_high_perf(grad_f32, input_f32, weight_f32, target_mask, masked_target, softmax, BT, V, H)
    else:
        return _golden_mem_friendly(grad_f32, input_f32, weight_f32, target_mask, masked_target, logits_max, sum_exp_logits, BT, V, H)


def _golden_high_perf(grad_f32, input_f32, weight_f32, target_mask, masked_target, softmax, BT, V, H):
    grad_logits = softmax.astype(np.float32).copy()
    tm = _unpack_target_mask_vec(target_mask, BT)
    mt = np.clip(masked_target.astype(np.int64), 0, V - 1)
    update = 1.0 - tm
    grad_logits[np.arange(BT), mt] -= update
    grad_logits = grad_logits * grad_f32.reshape(-1, 1)
    input_grad = np.matmul(grad_logits, weight_f32)
    weight_grad = np.matmul(grad_logits.T, input_f32)
    out_dtype = input_f32.dtype
    return [input_grad.astype(out_dtype), weight_grad.astype(out_dtype)]


def _golden_mem_friendly(grad_f32, input_f32, weight_f32, target_mask, masked_target, logits_max, sum_exp, BT, V, H):
    logits = np.matmul(input_f32, weight_f32.T)
    if logits_max is not None and logits_max.ndim >= 1:
        lm = logits_max.astype(np.float32).reshape(-1, 1)
    else:
        lm = logits.max(axis=1, keepdims=True)
    if sum_exp is not None and sum_exp.ndim >= 1:
        se = sum_exp.astype(np.float32).reshape(-1, 1)
    else:
        se = np.exp(logits - lm).sum(axis=1, keepdims=True)
    grad_logits = np.exp(logits - lm) / se
    tm = _unpack_target_mask_vec(target_mask, BT)
    mt = np.clip(masked_target.astype(np.int64), 0, V - 1)
    update = 1.0 - tm
    grad_logits[np.arange(BT), mt] -= update
    grad_logits = grad_logits * grad_f32.reshape(-1, 1)
    input_grad = np.matmul(grad_logits, weight_f32)
    weight_grad = np.matmul(grad_logits.T, input_f32)
    out_dtype = input_f32.dtype
    return [input_grad.astype(out_dtype), weight_grad.astype(out_dtype)]


def _unpack_target_mask_vec(target_mask, BT):
    if target_mask.dtype == np.bool_:
        return target_mask[:BT].astype(np.float32)
    elif target_mask.dtype == np.uint8:
        result = np.zeros(BT, dtype=np.float32)
        for i in range(BT):
            byte_idx = i // 8
            bit_idx = i % 8
            if byte_idx < target_mask.shape[0]:
                result[i] = 1.0 if (target_mask[byte_idx] >> bit_idx) & 1 else 0.0
        return result
    return target_mask[:BT].astype(np.float32)


class FusedLinearCrossEntropyLossGradKernelTestSpec:
    golden = staticmethod(_golden_impl)
    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }
