__spec__ = {"aclnnCtcLossBackward": "CtcLossBackwardTestSpec"}

import torch


class CtcLossBackwardTestSpec:
    def golden(gradOut, logProbs, targets, inputLengths, targetLengths,
               negLogLikelihood, logAlpha, blank, zeroInfinity, out=None, **kwargs):
        orig_dtype = logProbs.dtype
        fp32_args = [gradOut, logProbs, negLogLikelihood, logAlpha]
        has_half = any(isinstance(a, torch.Tensor) and a.dtype in (torch.float16, torch.bfloat16) for a in fp32_args)
        if has_half:
            gradOut = gradOut.to(torch.float32)
            logProbs = logProbs.to(torch.float32)
            negLogLikelihood = negLogLikelihood.to(torch.float32) if isinstance(negLogLikelihood, torch.Tensor) else negLogLikelihood
            logAlpha = logAlpha.to(torch.float32) if isinstance(logAlpha, torch.Tensor) else logAlpha
        result = torch.ops.aten._ctc_loss_backward(
            gradOut, logProbs, targets.to(torch.int64),
            list(inputLengths), list(targetLengths),
            negLogLikelihood, logAlpha, blank, zeroInfinity
        )
        if has_half:
            result = result.to(orig_dtype)
        return [result]
