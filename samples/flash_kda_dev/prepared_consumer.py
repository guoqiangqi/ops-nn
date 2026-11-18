# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Consume the single prepared BF16 query and FP32 gate and beta."""
import math

import torch

from .flash_kda_dev import CHUNK_SIZE, _compile_flash_kda_dev, _device_block_num
from .flash_kda_dev_metadata import HEADER_WORDS, WORKSPACE_SLOTS, TEMPLATE_PERSISTENT
from .metadata_plan import prepared_template
from .flash_kda_dev_staged import allocate_qk_exchange_workspace, allocate_stage1_workspace


def _logical_sequence(tensor, layout):
    if layout == 'TND':
        tokens, heads, width = tensor.shape
        return torch.as_strided(tensor, (1, heads, tokens, width),
                                (tokens * heads * width, width, heads * width, 1))
    return tensor if layout == 'BNSD' else tensor.transpose(1, 2)


def flash_kda_dev(q_normalized, k_normalized, v, gate_prefix, beta_plus,
                          initial_state, A_log, dt_bias, *, metadata,
                          scale, lower_bound=-5.0, layout_qkv='TND', compiled_provider=None):
    """Use the existing three-template entry with Prolog-prepared fields."""
    if layout_qkv not in ('TND', 'BNSD', 'BSND'):
        raise ValueError('layout_qkv must be TND, BNSD or BSND')
    if initial_state.dim() != 4 or tuple(initial_state.shape[-2:]) != (128, 128):
        raise ValueError('initial_state must be [B,Nv,128,128]')
    batch, nv = initial_state.shape[:2]
    if layout_qkv == 'TND':
        if k_normalized.dim() != 3:
            raise ValueError('TND K must be [T,Nk,128]')
        length, nk, width = k_normalized.shape
        expected_v = (length, nv, width)
        expected_beta = (length, nv)
    else:
        if k_normalized.dim() != 4 or k_normalized.shape[0] != batch:
            raise ValueError('Padded K must match the state batch')
        if layout_qkv == 'BNSD':
            _, nk, length, width = k_normalized.shape
            expected_v, expected_beta = (batch, nv, length, width), (batch, nv, length)
        else:
            _, length, nk, width = k_normalized.shape
            expected_v, expected_beta = (batch, length, nv, width), (batch, length, nv)
    if width != 128 or length < 1 or nk < 1 or nv < 1 or nv % nk:
        raise ValueError('Require D=128, positive length, and Nv divisible by Nk')
    if tuple(v.shape) != expected_v or tuple(gate_prefix.shape) != expected_v or tuple(beta_plus.shape) != expected_beta:
        raise ValueError('Prepared V, gate prefix and beta shapes must match the selected layout')
    if q_normalized.shape != k_normalized.shape:
        raise ValueError("Q and K must have identical shapes")
    if metadata.dim() != 1 or metadata.numel() < HEADER_WORDS or metadata.dtype != torch.int32:
        raise ValueError('Require the actual Dev int32 metadata header')
    if tuple(A_log.shape) != (nv,) or tuple(dt_bias.shape) != (nv, 128):
        raise ValueError('Upstream parameter shapes must match Nv and D')
    checks = ((q_normalized, torch.bfloat16), (k_normalized, torch.bfloat16), (v, torch.bfloat16),
              (gate_prefix, torch.float32), (beta_plus, torch.float32), (initial_state, torch.float32),
              (A_log, torch.float32), (dt_bias, torch.float32),
              (metadata, torch.int32))
    device = initial_state.device
    if device.type not in ('npu', 'privateuseone'):
        raise ValueError('Prepared C64 consumer requires NPU tensors')
    for tensor, dtype in checks:
        if tensor.dtype != dtype or tensor.device != device or not tensor.is_contiguous():
            raise ValueError('All prepared fields must have the specified dtype and contiguous device storage')
    if not math.isfinite(float(scale)) or not -5.0 <= float(lower_bound) <= 0.0:
        raise ValueError('Require finite scale and lower_bound in [-5,0]')
    q_logical = _logical_sequence(q_normalized, layout_qkv)
    k_logical = _logical_sequence(k_normalized, layout_qkv)
    v_logical = _logical_sequence(v, layout_qkv)
    g_logical = _logical_sequence(gate_prefix, layout_qkv)
    beta_logical = _logical_sequence(beta_plus.unsqueeze(-1), layout_qkv)
    padded = ((length + 63) // 64) * 64
    if layout_qkv == 'TND':
        out_storage = torch.empty((padded, nv, 128), dtype=torch.bfloat16, device=device)
        out = out_storage[:length]
        out_logical = _logical_sequence(out_storage, 'TND')
    elif layout_qkv == 'BNSD':
        out_storage = torch.empty((batch, nv, padded, 128), dtype=torch.bfloat16, device=device)
        out = out_storage[:, :, :length, :]
        out_logical = out_storage
    else:
        out_storage = torch.empty((batch, padded, nv, 128), dtype=torch.bfloat16, device=device)
        out = out_storage[:, :length, :, :]
        out_logical = out_storage.transpose(1, 2)
    core_num = _device_block_num(initial_state)
    tail_batch = 0
    workspace_slots = WORKSPACE_SLOTS
    if compiled_provider is None:
        # Select the compiled schedule without reading device metadata on the host.
        specialized = (prepared_template(metadata, core_num) == TEMPLATE_PERSISTENT
                       and core_num == 32 and v_logical.shape[0] == 1
                       and length in (8192, 16384, 32768) and abs(float(scale)) <= 0.125)
        if specialized and nk == nv == 12 and layout_qkv == 'TND' and batch in (3, 4):
            tail_batch = int(batch)
            if tail_batch == 4:
                tail_heads = batch * nv % core_num
                chunks_per_sequence = length // (CHUNK_SIZE * batch)
                workspace_slots = max(workspace_slots, tail_heads * chunks_per_sequence)
        balanced_batch = int(batch) if (specialized and nk == nv == 12
                                       and batch in (2, 5, 7) and layout_qkv == 'TND') else 0
        interleave = specialized and (nk == nv == 96
                                      or nk == nv == 12 and batch in (6, 8) and layout_qkv == 'TND')
        if interleave:
            # Compact scores and two MQK slots overlap the next inverse with Cube output.
            compiled_provider = _compile_flash_kda_dev(interleave=True, split_scores=True)
        else:
            compiled_provider = _compile_flash_kda_dev(interleave=interleave,
                                                       tail_batch=tail_batch,
                                                       balanced_batch=balanced_batch)
    qk_exchange = allocate_qk_exchange_workspace(active_block_num=core_num, ref=initial_state)
    workspace = allocate_stage1_workspace(1, 1, workspace_slots, 128, ref=initial_state)
    final_state = torch.empty(initial_state.shape, dtype=torch.float32, device=device)
    arguments = (k_logical, v_logical, q_logical, beta_logical, g_logical, qk_exchange,
                 A_log, dt_bias, workspace.K_restored, workspace.gamma_C, workspace.Q_decayed,
                 workspace.W, workspace.Mqk, workspace.U_pre, out_logical, initial_state,
                 final_state, workspace.identity16, metadata, float(scale), float(lower_bound),
                 core_num)
    if tail_batch:
        arguments += (torch.empty_like(workspace.Mqk),)
    # Keep the tensor storage live on the consumer stream.
    stream = torch.npu.current_stream(device)
    for value in arguments:
        if isinstance(value, torch.Tensor):
            value.record_stream(stream)
    compiled_provider(*arguments)
    return out, final_state
