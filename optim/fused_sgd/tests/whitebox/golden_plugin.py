#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TTK self-generated golden plugin for fused_sgd (kernel mode).

Reference: docs/aclnnFusedSgd.md «计算公式» (fused SGD, computed per sub-tensor
in float32):

  g_tilde = g / s          if grad_scale (s) is not None else g
  g_hat   = -g_tilde       if maximize else g_tilde
  g_bar   = g_hat + weight_decay * theta
  v_{t+1} = g_bar                                if is_first_step (or x empty) else
            momentum * v_t + (1 - dampening) * g_bar
  g_final = g_bar + momentum * v_{t+1}           if nesterov else
            v_{t+1}                              if x (momentum_buffer) is not None else
            g_bar
  theta_{t+1} = theta - lr * g_final             -> output params
  g_{t+1}     = g_tilde                          -> output grads
  y           = v_{t+1}                          -> output y (momentum buffer)

Input order (input_shapes):  params(list), grads(list), x(list), grad_scale(single or None)
Output order (output_dtypes): params(list), grads(list), y(list)
"""

import numpy as np


def __golden_fused_sgd(params, grads, x, grad_scale=None, **kwargs):
    # DYNAMIC TensorList inputs arrive as list[np.ndarray] (TTK input_apply_as_list).
    # grad_scale (OPTIONAL single tensor) arrives as np.ndarray or None.
    weight_decay = float(kwargs.get("weight_decay", 0.0))
    momentum = float(kwargs.get("momentum", 0.0))
    lr = float(kwargs.get("lr", 0.001))
    dampening = float(kwargs.get("dampening", 0.0))
    nesterov = bool(kwargs.get("nesterov", False))
    maximize = bool(kwargs.get("maximize", False))
    is_first_step = bool(kwargs.get("is_first_step", True))

    # grad_scale scalar value (None => no scaling).
    s = None
    if grad_scale is not None:
        gs = np.asarray(grad_scale, dtype=np.float32).reshape(-1)
        if gs.size > 0:
            s = float(gs[0])

    # x (momentum_buffer) may be an empty list => treated as nullptr (no momentum buffer).
    has_x = isinstance(x, (list, tuple)) and len(x) > 0

    out_params, out_grads, out_y = [], [], []

    n = len(params)
    for i in range(n):
        theta_dtype = np.asarray(params[i]).dtype
        theta = np.asarray(params[i], dtype=np.float32)
        g = np.asarray(grads[i], dtype=np.float32)

        # g_tilde = g / s (if grad_scale provided) else g
        g_tilde = g / s if (s is not None) else g
        # g_hat = -g_tilde if maximize else g_tilde
        g_hat = -g_tilde if maximize else g_tilde
        # g_bar = g_hat + weight_decay * theta
        g_bar = g_hat + weight_decay * theta

        if has_x and not is_first_step:
            v_prev = np.asarray(x[i], dtype=np.float32)
            v_next = momentum * v_prev + (1.0 - dampening) * g_bar
        else:
            # first step (or no momentum buffer): v = g_bar
            v_next = g_bar

        if nesterov:
            g_final = g_bar + momentum * v_next
        elif has_x:
            g_final = v_next
        else:
            g_final = g_bar

        theta_next = theta - lr * g_final

        out_params.append(theta_next.astype(theta_dtype))
        out_grads.append(g_tilde.astype(np.asarray(grads[i]).dtype))
        # y (momentum buffer output): dtype follows x if present, else params dtype
        if has_x:
            out_y.append(v_next.astype(np.asarray(x[i]).dtype))
        else:
            out_y.append(v_next.astype(theta_dtype))

    return [out_params, out_grads, out_y]


__golden__ = {
    "kernel": {
        "fused_sgd": "__golden_fused_sgd"
    }
}
