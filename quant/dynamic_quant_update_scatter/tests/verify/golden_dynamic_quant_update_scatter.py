#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DynamicQuantUpdateScatter TTK golden (pure numpy).

算子 = 融合 DynamicQuant(per-row 对称量化) + Scatter 更新。
- 对每个 (b,h) 更新行(update[b,h,0,:],A_upd=1),先乘 smooth_scales(若有),
  求 amax=max(|row|),scale=amax/127,q=round(row*127/amax) -> int8。
- 按 kernel 的 GetDetOffsetNeg2 语义 scatter 写回 var / var_scale:
    rank1: validIdx=indices[b];      dst=(b*H+h)*A*D + validIdx*D
    rank2: bsIdx=indices[b,0],validIdx=indices[b,1];
           actualBatch=bsIdx*H+h;    dst=actualBatch*A*D + validIdx*D
    var_scale flat offset = dst // D
axis 固定 -2(算子仅支持 -2);输入 4D [B,H,A,D](merge 后不变)。
计算全程 fp32(与 kernel Cast fp16->fp32 一致)。torch/ml_dtypes 不可用 -> 纯 numpy。

重复索引语义(README 约束7 / changwei op-family-lessons):scatter 段重叠时多核写序
未定义,golden 与硬件可能不一致 = 语义非 bug。customize_inputs 用**唯一索引**构造
(rank1: indices[b]=b%A;rank2: bsIdx[b]=b,validIdx[b]=b%A),各 (b,h) 写不重叠段。
"""
import numpy as np


def _quant_scatter(var, var_scale, indices, updates, smooth_scales=None):
    var = np.asarray(var)
    B, H, A, D = updates.shape[0], updates.shape[1], var.shape[2], var.shape[3]
    var_out = var.copy().reshape(-1).astype(var.dtype)
    vs_out = np.asarray(var_scale).copy().reshape(-1).astype(np.float32)
    upd = updates.astype(np.float32).reshape(B, H, -1, D)  # [B,H,A_upd,D]
    idx = np.asarray(indices).reshape(-1)
    rank2 = (np.asarray(indices).ndim == 2)
    sm = None if smooth_scales is None else np.asarray(smooth_scales).astype(np.float32).reshape(-1)

    for b in range(B):
        for h in range(H):
            row = upd[b, h, 0, :].astype(np.float32)
            if sm is not None:
                row = row * sm
            amax = float(np.max(np.abs(row)))
            if amax == 0.0:
                amax = 1.0
            scale = amax / 127.0
            q = np.rint(row * (127.0 / amax))
            q = np.clip(q, -127, 127).astype(var.dtype)
            if rank2:
                bs_idx = int(idx[b * 2]); valid_idx = int(idx[b * 2 + 1])
                actual_batch = bs_idx * H + h
            else:
                valid_idx = int(idx[b])
                actual_batch = b * H + h
            dst = actual_batch * A * D + valid_idx * D
            var_out[dst:dst + D] = q
            vs_out[dst // D] = scale

    return [var_out.reshape(var.shape), vs_out.reshape(np.asarray(var_scale).shape)]


class DynamicQuantUpdateScatterSpec:
    def golden(var, var_scale, indices, updates, smooth_scales=None, **kwargs):
        return _quant_scatter(var, var_scale, indices, updates, smooth_scales)

    def customize_inputs(var, var_scale, indices, updates, smooth_scales=None, **kwargs):
        # 唯一索引:避免 scatter 段重叠(重复索引=多核写序未定义,语义非 bug)
        A = var.shape[2]
        idx = np.asarray(indices)
        B = updates.shape[0]
        if idx.ndim == 2:  # rank2: [B,2] -> (bsIdx=b, validIdx=b%A)
            new = np.zeros_like(idx)
            new[:, 0] = np.arange(B) % var.shape[0]
            new[:, 1] = np.arange(B) % A
            idx = new.astype(idx.dtype)
        else:              # rank1: [B] -> validIdx=b%A
            idx = (np.arange(idx.shape[0]) % A).astype(idx.dtype)
        # 始终返回 5 项(optional smooth_scales 缺省时保留 None 占位,匹配 op-info 入参数)
        return (var, var_scale, idx, updates, smooth_scales)

    tolerance = {
        "int8": {"standard": "IsClose", "rtol": 0, "atol": 1},
        "float32": {"standard": "IsClose", "rtol": 1e-3, "atol": 1e-3},
    }


__spec__ = {"dynamic_quant_update_scatter": DynamicQuantUpdateScatterSpec}
