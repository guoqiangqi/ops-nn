import torch


def customize_inputs(grad, input, weight, targetMask, maskedTarget,
                     labelSmoothing=0.0,
                     logitsMaxOptional=None, sumExpLogitsOptional=None,
                     softmaxOptional=None,
                     inputGradOut=None, weightGradOut=None,
                     **kwargs):
    """Customize inputs for aclnnFusedLinearCrossEntropyLossGrad.

    Handles:
    - targetMask: bool dtype uses per-byte mask; uint8 uses bit-packed format
    - maskedTarget: clip to valid range [0, V-1]
    - Optional tensors: None for omitted inputs
    """
    BT = grad.shape[0]
    V = weight.shape[0]

    if targetMask is not None:
        if targetMask.dtype == torch.bool:
            if targetMask.shape[0] != BT:
                targetMask = targetMask[:BT]
        elif targetMask.dtype == torch.uint8:
            packed_size = (BT + 7) // 8
            if targetMask.shape[0] != packed_size:
                targetMask = targetMask[:packed_size]

    if maskedTarget is not None:
        mt = maskedTarget.long()
        mt = torch.clamp(mt, 0, V - 1)
        maskedTarget = mt.to(maskedTarget.dtype)

    return (grad, input, weight, targetMask, maskedTarget, labelSmoothing,
            logitsMaxOptional, sumExpLogitsOptional, softmaxOptional,
            inputGradOut, weightGradOut)
