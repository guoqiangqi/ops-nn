__spec__ = {"aclnnFusedLinearCrossEntropyLossGrad": "AclnnFusedLinearCrossEntropyLossGradTestSpec"}

import torch
import math


class AclnnFusedLinearCrossEntropyLossGradTestSpec:
    """Golden for aclnnFusedLinearCrossEntropyLossGrad.

    Parameters follow aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize
    (without workspaceSize & executor):

        grad:            [BT]           float32
        input:           [BT, H]        float16/bfloat16
        weight:          [V, H]         float16/bfloat16
        targetMask:      [BT] or [ceil(BT/8)]  bool/uint8
        maskedTarget:    [BT]           int32/int64
        labelSmoothing:  float          (attribute, must be 0.0)
        logitsMaxOptional:       [BT]   float32 (optional, None for mem-friendly branch)
        sumExpLogitsOptional:    [BT]   float32 (optional)
        softmaxOptional:         [BT,V] float32 (optional, None for mem-friendly branch)
        inputGradOut:    [BT, H]        float16/bfloat16 (output)
        weightGradOut:   [V, H]         float16/bfloat16 (output)
    """

    def golden(self, grad, input, weight, targetMask, maskedTarget,
               labelSmoothing=0.0,
               logitsMaxOptional=None, sumExpLogitsOptional=None,
               softmaxOptional=None,
               inputGradOut=None, weightGradOut=None, **kwargs):
        BT = grad.shape[0]
        V = weight.shape[0]
        H = weight.shape[1]

        input_f32 = input.float()
        weight_f32 = weight.float()

        if softmaxOptional is not None:
            return self._golden_high_perf(
                grad, input_f32, weight_f32, targetMask, maskedTarget,
                softmaxOptional, BT, V, H)
        else:
            return self._golden_mem_friendly(
                grad, input_f32, weight_f32, targetMask, maskedTarget,
                logitsMaxOptional, sumExpLogitsOptional, BT, V, H)

    def _golden_high_perf(self, grad, input_f32, weight_f32,
                          targetMask, maskedTarget, softmax, BT, V, H):
        grad_logits = softmax.float().clone()

        for i in range(BT):
            tm_val = self._unpack_target_mask(targetMask, i)
            update = 1.0 - tm_val
            mt_idx = int(maskedTarget[i].item())
            mt_idx = max(0, min(mt_idx, V - 1))
            grad_logits[i, mt_idx] -= update

        if grad.shape[0] == 1 and BT > 1:
            grad_logits = grad_logits * grad[0].float()
        else:
            grad_logits = grad_logits * grad.float()

        input_grad = torch.matmul(grad_logits, weight_f32)
        weight_grad = torch.matmul(grad_logits.t(), input_f32)

        out_dtype = input.dtype
        return [input_grad.to(out_dtype), weight_grad.to(out_dtype)]

    def _golden_mem_friendly(self, grad, input_f32, weight_f32,
                             targetMask, maskedTarget,
                             logitsMax, sumExp, BT, V, H):
        logits = torch.matmul(input_f32, weight_f32.t())

        if logitsMax is not None:
            lm = logitsMax.float().unsqueeze(1)
        else:
            lm = logits.max(dim=1, keepdim=True)[0]

        if sumExp is not None:
            se = sumExp.float().unsqueeze(1)
        else:
            exp_logits = torch.exp(logits - lm)
            se = exp_logits.sum(dim=1, keepdim=True)

        grad_logits = torch.exp(logits - lm) / se

        for i in range(BT):
            tm_val = self._unpack_target_mask(targetMask, i)
            update = 1.0 - tm_val
            mt_idx = int(maskedTarget[i].item())
            mt_idx = max(0, min(mt_idx, V - 1))
            grad_logits[i, mt_idx] -= update

        if grad.shape[0] == 1 and BT > 1:
            grad_logits = grad_logits * grad[0].float()
        else:
            grad_logits = grad_logits * grad.float()

        input_grad = torch.matmul(grad_logits, weight_f32)
        weight_grad = torch.matmul(grad_logits.t(), input_f32)

        out_dtype = input_f32.dtype
        return [input_grad.to(out_dtype), weight_grad.to(out_dtype)]

    def _unpack_target_mask(self, targetMask, idx):
        if targetMask.dtype == torch.bool:
            return 1.0 if targetMask[idx].item() else 0.0
        elif targetMask.dtype == torch.uint8:
            byte_idx = idx // 8
            bit_idx = idx % 8
            if byte_idx < targetMask.shape[0]:
                return 1.0 if (targetMask[byte_idx].item() >> bit_idx) & 1 else 0.0
            return 0.0
        else:
            return 1.0 if targetMask[idx].float().item() != 0.0 else 0.0

    tolerance = {
        "float16": {"standard": "isclose"},
        "bfloat16": {"standard": "isclose"},
    }
