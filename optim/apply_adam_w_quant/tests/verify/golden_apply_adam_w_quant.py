#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ApplyAdamWQuant TTK golden (numpy port of ST executor single_tensor_adamwquant).

blockwise-256 量化 AdamW:反量化 m/v -> AdamW 更新 -> 重量化 + 更新 absmax。
qmap 必须单调(linspace),否则 kernel 的 BinarySearch 与 golden 的 argmin 不一致 ->
customize_inputs 强制 qmap_m=linspace(-1,1)/qmap_v=linspace(0,1)(与 ST executor 一致)。
torch 不可用,纯 numpy;fp32/fp16 原生支持(bf16 需 torch,本环境跳过)。
"""
import numpy as np

BLOCK = 256


def _quantize_state(state, qmap, absmax):
    if absmax == 0:
        absmax = 1.0
    normalized = state / absmax
    distances = np.abs(normalized[:, None] - qmap[None, :])
    indices = np.argmin(distances, axis=1)
    if np.any(qmap < 0):  # QuantM 分支:CheckSign
        quantiled = qmap[indices]
        sign_diff = np.sign(state) != np.sign(quantiled)
        adjusted = indices.copy()
        adjusted[sign_diff & (state > 0)] += 1
        adjusted[sign_diff & (state < 0)] -= 1
        indices = np.clip(adjusted, 0, len(qmap) - 1)
    return indices.astype(np.uint8)


class ApplyAdamWQuantSpec:
    def golden(var, grad, m, v, qmap_m, qmap_v, absmax_m, absmax_v, step, **kwargs):
        lr = float(kwargs.get("lr", 0.001))
        beta1 = float(kwargs.get("beta1", 0.9))
        beta2 = float(kwargs.get("beta2", 0.999))
        weight_decay = float(kwargs.get("weight_decay", 1.0))
        eps = float(kwargs.get("eps", 1e-8))
        gnorm_scale = float(kwargs.get("gnorm_scale", 1.0))
        block_size = int(kwargs.get("block_size", 256))

        out_dtype = var.dtype
        step_v = float(np.asarray(step).reshape(-1)[0]) + 1.0
        bias_c1 = 1.0 - beta1 ** step_v
        bias_c2_sqrt = np.sqrt(1.0 - beta2 ** step_v)
        step_size = -lr * bias_c2_sqrt / bias_c1

        var_f = var.astype(np.float32).flatten()
        grad_f = grad.astype(np.float32).flatten()
        m_f = m.flatten().copy()
        v_f = v.flatten().copy()
        qmap_m = qmap_m.astype(np.float32)
        qmap_v = qmap_v.astype(np.float32)
        n = var_f.size
        num_blocks = (n + block_size - 1) // block_size
        new_am = np.zeros_like(absmax_m, dtype=np.float32)
        new_av = np.zeros_like(absmax_v, dtype=np.float32)

        for b in range(num_blocks):
            s, e = b * block_size, min((b + 1) * block_size, n)
            p = var_f[s:e]
            g = grad_f[s:e] * gnorm_scale
            s1 = qmap_m[m_f[s:e].astype(np.int32)] * absmax_m[b]
            s2 = qmap_v[v_f[s:e].astype(np.int32)] * absmax_v[b]
            s1u = s1 * beta1 + (1.0 - beta1) * g
            s2u = s2 * beta2 + (1.0 - beta2) * (g ** 2)
            denom = np.sqrt(s2u) + eps * bias_c2_sqrt
            p = p + step_size * s1u / denom
            if weight_decay > 0:
                p = p * (1.0 - lr * weight_decay)
            na1 = float(np.max(np.abs(s1u)))
            na2 = float(np.max(s2u))
            var_f[s:e] = p
            m_f[s:e] = _quantize_state(s1u, qmap_m, na1)
            v_f[s:e] = _quantize_state(s2u, qmap_v, na2)
            new_am[b] = na1
            new_av[b] = na2

        var_out = var_f.reshape(var.shape).astype(out_dtype)
        return [var_out, m_f.reshape(m.shape), v_f.reshape(v.shape), new_am, new_av]

    def customize_inputs(var, grad, m, v, qmap_m, qmap_v, absmax_m, absmax_v, step, **kwargs):
        # qmap 必须单调(kernel BinarySearch 依赖),与 ST executor 保持一致
        qmap_m = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
        qmap_v = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        # m/v 是 [0,255] uint8 码本索引
        m = np.clip(m, 0, 255).astype(np.uint8)
        v = np.clip(v, 0, 255).astype(np.uint8)
        # absmax 必须为正
        absmax_m = np.abs(absmax_m).astype(np.float32) + 0.1
        absmax_v = np.abs(absmax_v).astype(np.float32) + 0.1
        # step >= 1
        step = np.maximum(np.asarray(step), 1)
        return (var, grad, m, v, qmap_m, qmap_v, absmax_m, absmax_v, step)

    tolerance = {
        "float32": {"standard": "IsClose", "rtol": 1e-4, "atol": 1e-4},
        "float16": {"standard": "IsClose", "rtol": 1e-3, "atol": 1e-3},
    }


__spec__ = {"apply_adam_w_quant": ApplyAdamWQuantSpec}
