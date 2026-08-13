__spec__ = {"aclnnFusedLinearCrossEntropyLossGrad": "AclnnFusedLinearCrossEntropyLossGradTestSpec"}

import torch

from ttk.utilities.simple_param_extractor import ParamInfo, register_api_params

register_api_params("aclnnFusedLinearCrossEntropyLossGrad", [
    ParamInfo(name="grad", type="Tensor"),
    ParamInfo(name="input", type="Tensor"),
    ParamInfo(name="weight", type="Tensor"),
    ParamInfo(name="targetMask", type="Tensor"),
    ParamInfo(name="maskedTarget", type="Tensor"),
    ParamInfo(name="labelSmoothing", type="float", default=0.0, is_optional=True),
    ParamInfo(name="logitsMaxOptional", type="Tensor", is_optional=True),
    ParamInfo(name="sumExpLogitsOptional", type="Tensor", is_optional=True),
    ParamInfo(name="softmaxOptional", type="Tensor", is_optional=True),
    ParamInfo(name="inputGradOut", type="Tensor"),
    ParamInfo(name="weightGradOut", type="Tensor"),
], source="manual")


def _golden_impl(grad, input, weight, targetMask, maskedTarget,
                 labelSmoothing, logitsMaxOptional, sumExpLogitsOptional,
                 softmaxOptional, inputGradOut, weightGradOut, **kwargs):
    BT = input.shape[0]
    V = weight.shape[0]
    H = weight.shape[1]

    input_f32 = input.float()
    weight_f32 = weight.float()
    grad_f32 = grad.float() if hasattr(grad, 'dim') and grad.dim() >= 1 else torch.ones(BT, dtype=torch.float32)

    if softmaxOptional is not None and hasattr(softmaxOptional, 'dim') and softmaxOptional.dim() >= 2:
        return _golden_high_perf(grad_f32, input_f32, weight_f32, targetMask, maskedTarget, softmaxOptional, BT, V, H)
    else:
        return _golden_mem_friendly(grad_f32, input_f32, weight_f32, targetMask, maskedTarget, logitsMaxOptional, sumExpLogitsOptional, BT, V, H)


def _golden_high_perf(grad_f32, input_f32, weight_f32, targetMask, maskedTarget, softmax, BT, V, H):
    grad_logits = softmax.float().clone()
    tm = _unpack_target_mask_vec(targetMask, BT)
    mt = maskedTarget.long().clamp(0, V - 1)
    update = 1.0 - tm
    grad_logits[torch.arange(BT), mt] -= update
    grad_logits = grad_logits * grad_f32.unsqueeze(1)
    input_grad = torch.matmul(grad_logits, weight_f32)
    weight_grad = torch.matmul(grad_logits.t(), input_f32)
    return [input_grad.to(input_f32.dtype), weight_grad.to(input_f32.dtype)]


def _golden_mem_friendly(grad_f32, input_f32, weight_f32, targetMask, maskedTarget, logitsMax, sumExp, BT, V, H):
    logits = torch.matmul(input_f32, weight_f32.t())
    lm = logitsMax.float().unsqueeze(1) if logitsMax is not None and hasattr(logitsMax, 'dim') and logitsMax.dim() >= 1 else logits.max(dim=1, keepdim=True)[0]
    se = sumExp.float().unsqueeze(1) if sumExp is not None and hasattr(sumExp, 'dim') and sumExp.dim() >= 1 else torch.exp(logits - lm).sum(dim=1, keepdim=True)
    grad_logits = torch.exp(logits - lm) / se
    tm = _unpack_target_mask_vec(targetMask, BT)
    mt = maskedTarget.long().clamp(0, V - 1)
    update = 1.0 - tm
    grad_logits[torch.arange(BT), mt] -= update
    grad_logits = grad_logits * grad_f32.unsqueeze(1)
    input_grad = torch.matmul(grad_logits, weight_f32)
    weight_grad = torch.matmul(grad_logits.t(), input_f32)
    return [input_grad.to(input_f32.dtype), weight_grad.to(input_f32.dtype)]


def _unpack_target_mask_vec(targetMask, BT):
    if targetMask.dtype == torch.bool:
        return targetMask[:BT].float()
    elif targetMask.dtype == torch.uint8:
        result = torch.zeros(BT, dtype=torch.float32)
        for i in range(BT):
            byte_idx = i // 8
            bit_idx = i % 8
            if byte_idx < targetMask.shape[0]:
                result[i] = 1.0 if (targetMask[byte_idx].item() >> bit_idx) & 1 else 0.0
        return result
    return targetMask[:BT].float()


class AclnnFusedLinearCrossEntropyLossGradTestSpec:
    golden = staticmethod(_golden_impl)
    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }
