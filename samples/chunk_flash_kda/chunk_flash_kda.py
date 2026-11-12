# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

from functools import lru_cache
from typing import (
    Tuple,
)
import cannbotdsl
from cannbotdsl import (
    Tensor,
    aot,
    dtypes,
)
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_num
from cannbotdsl.ops.sync import onchip_rewind
import torch
from .chunk_flash_kda_metadata import (
    ABI_VERSION,
    HEADER_ABI_VERSION,
    HEADER_HAS_CU,
    HEADER_CORE_NUM,
    HEADER_MAGIC,
    HEADER_STATUS,
    HEADER_TEMPLATE,
    HEADER_WORDS,
    MAGIC,
    MAX_AIC_CORES,
    STATUS_OK,
    TEMPLATE_PERSISTENT,
    TEMPLATE_WARPED,
    TEMPLATE_STAGED,
    WORKSPACE_SLOTS,
    HEADER_GATE_CHUNK_SIZE,
)
from .chunk_flash_kda_staged import (
    StageOneVector,
    run_staged_flash_kda,
)
from .chunk_flash_kda_warped import run_warped_flash_kda
from .chunk_flash_kda_persistent import (
    run_persistent_flash_kda,
)
from .chunk_flash_kda_metadata import (
    DEFAULT_CHUNK_SIZE,
    _device_block_num,
)

CHUNK_SIZE = 64

SUPPORTED_HEAD_DIM = 128

compile_cache = getattr(aot, "compile_cache", lru_cache(maxsize=1))

@kernel(profile=cannbotdsl.ProfileSpec(name='chunk_flash_kda', op_type='ChunkFlashKDA', inputs=('gm_K', 'gm_V', 'gm_Q', 'gm_beta', 'gm_g', 'gm_A_log', 'gm_dt_bias', 'gm_state_in', 'gm_metadata'), outputs=('gm_O',), inouts=('gm_state_out',)))
class chunk_flash_kda_kernel:
    def __init__(self, vector_type=StageOneVector, guard_padded=False):
        self.vector_type = vector_type
        self.guard_padded = guard_padded

    def __call__(self, gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float):
        block_num = get_block_num()
        if (gm_metadata[HEADER_MAGIC] == MAGIC and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION and (gm_metadata[HEADER_STATUS] == STATUS_OK) and (gm_metadata[HEADER_CORE_NUM] == block_num) and (gm_metadata[HEADER_TEMPLATE] == TEMPLATE_STAGED or gm_metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT or gm_metadata[HEADER_TEMPLATE] == TEMPLATE_WARPED)) and gm_metadata[HEADER_GATE_CHUNK_SIZE] == dtypes.int64(lower_bound):
            selected_template = gm_metadata[HEADER_TEMPLATE]
            if selected_template == TEMPLATE_STAGED:
                if const_expr(self.guard_padded):
                    if gm_metadata[HEADER_HAS_CU] == 1:
                        onchip_rewind(reset_sync_id=True)
                        run_staged_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=StageOneVector)
                    else:
                        onchip_rewind(reset_sync_id=True)
                        run_staged_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=self.vector_type)
                else:
                    onchip_rewind(reset_sync_id=True)
                    run_staged_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=self.vector_type)
            elif selected_template == TEMPLATE_WARPED:
                if const_expr(self.guard_padded):
                    if gm_metadata[HEADER_HAS_CU] == 1:
                        onchip_rewind(reset_sync_id=True)
                        run_warped_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=StageOneVector)
                    else:
                        onchip_rewind(reset_sync_id=True)
                        run_warped_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=self.vector_type)
                else:
                    onchip_rewind(reset_sync_id=True)
                    run_warped_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound, vector_type=self.vector_type)
            else:
                onchip_rewind(reset_sync_id=True)
                run_persistent_flash_kda(gm_Q, gm_K, gm_V, gm_g, gm_beta, gm_state_in, gm_A_log, gm_dt_bias, gm_identity16, gm_qk_exchange, gm_O, gm_state_out, gm_metadata, scale_value, lower_bound, dtypes.int64(lower_bound))

class ChunkFlashKDA:
    """Compiled AICore entry used by :func:`flash_kda`."""

    @host
    def run(self, K: Tensor, V: Tensor, Q: Tensor, beta: Tensor, g: Tensor, qk_exchange: Tensor, A_log: Tensor, dt_bias: Tensor, kr: Tensor, gamma: Tensor, qd: Tensor, w: Tensor, mqk: Tensor, u: Tensor, out: Tensor, state_in: Tensor, state_out: Tensor, identity: Tensor, metadata: Tensor, scale: float, lower_bound: float, core_num: int):
        op = chunk_flash_kda_kernel()
        op[core_num](K, V, Q, beta, g, qk_exchange, A_log, dt_bias, kr, gamma, qd, w, mqk, u, out, state_in, state_out, identity, metadata, scale, lower_bound)

def _sequence_spec(dtype, physical_batches, length, heads, width, stride_prefix):
    stride_0 = cannbotdsl.Dim(f"{stride_prefix}_S0")
    stride_1 = cannbotdsl.Dim(f"{stride_prefix}_S1")
    stride_2 = cannbotdsl.Dim(f"{stride_prefix}_S2")
    return cannbotdsl.TensorSpec(
        (physical_batches, heads, length, width), dtype, stride=(stride_0, stride_1, stride_2, 1),
    )

def _compile_staged_entry(entry, method='run'):
    """Share the tensor contract while compiling each named AICore entry separately."""
    physical_batches = cannbotdsl.Dim('P')
    storage_length = cannbotdsl.Dim('L')
    output_length = cannbotdsl.Dim('OL')
    batch = cannbotdsl.Dim('B')
    n_qk = cannbotdsl.Dim('NQK')
    n_v = cannbotdsl.Dim('NV')
    metadata_capacity = cannbotdsl.Dim('META')
    core_num = cannbotdsl.Dim('CORE_NUM', min=1, max=MAX_AIC_CORES)
    scratch_tokens = WORKSPACE_SLOTS * CHUNK_SIZE
    gamma_rows = WORKSPACE_SLOTS * SUPPORTED_HEAD_DIM
    fake = cannbotdsl.TensorSpec
    qk_spec = _sequence_spec(dtypes.bfloat16, physical_batches, storage_length, n_qk, SUPPORTED_HEAD_DIM, 'QK')
    v_spec = _sequence_spec(dtypes.bfloat16, physical_batches, storage_length, n_v, SUPPORTED_HEAD_DIM, 'V')
    gate_spec = _sequence_spec(dtypes.float32, physical_batches, storage_length, n_v, SUPPORTED_HEAD_DIM, 'GATE')
    beta_spec = _sequence_spec(dtypes.float32, physical_batches, storage_length, n_v, 1, 'BETA')
    output_spec = _sequence_spec(dtypes.bfloat16, physical_batches, output_length, n_v, SUPPORTED_HEAD_DIM, 'OUT')
    state_spec = fake((batch, n_v, SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM), dtypes.float32)
    return cannbotdsl.compile(getattr(entry(), method), qk_spec, v_spec, qk_spec, beta_spec, gate_spec, fake((core_num, 2, 6, CHUNK_SIZE), dtypes.float32), fake((n_v,), dtypes.float32), fake((n_v, SUPPORTED_HEAD_DIM), dtypes.float32), fake((scratch_tokens, SUPPORTED_HEAD_DIM), dtypes.bfloat16), fake((gamma_rows, 1), dtypes.float32), fake((scratch_tokens, SUPPORTED_HEAD_DIM), dtypes.bfloat16), fake((scratch_tokens, SUPPORTED_HEAD_DIM), dtypes.bfloat16), fake((scratch_tokens, CHUNK_SIZE), dtypes.bfloat16), fake((scratch_tokens, SUPPORTED_HEAD_DIM), dtypes.bfloat16), output_spec, state_spec, state_spec, fake((16, 16), dtypes.float16), fake((metadata_capacity,), dtypes.int32), dtypes.float32, dtypes.float32, dtypes.int64)

@compile_cache
def _compile_chunk_flash_kda():
    return _compile_staged_entry(ChunkFlashKDA)

@lru_cache(maxsize=8)
def _identity16(device):
    return torch.eye(16, dtype=torch.float16, device=device)

def chunk_flash_kda(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g_cumsum: torch.Tensor, beta: torch.Tensor, initial_state: torch.Tensor, layout_qkv: str, metadata: torch.Tensor, *, chunk_size: int=DEFAULT_CHUNK_SIZE) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run KDA on scaled normalized Q, normalized K, V, gate prefixes and beta.

    Q/K/V are BF16; g_cumsum and beta are FP32. Gate prefixes restart at
    every chunk_size tokens (32 by default, or 64) relative to each sequence.
    Q already includes its scale; no query scaling is performed here.
    State tensors use [B, Nv, Dv, Dk] FP32. Return BF16 output and FP32 state.
    """
    assert layout_qkv in ('TND', 'BNSD', 'BSND'), f'layout_qkv must be TND, BNSD, or BSND, got {layout_qkv!r}'
    assert initial_state is not None, 'initial_state is required'
    assert initial_state.dim() == 4, 'initial_state must be rank-4'
    batch, n_v, state_dv, state_dk = initial_state.shape
    assert state_dv == state_dk == SUPPORTED_HEAD_DIM, f'ChunkFlashKDA only supports D={SUPPORTED_HEAD_DIM}'
    if layout_qkv == 'TND':
        assert q.dim() == k.dim() == v.dim() == g_cumsum.dim() == 3, 'TND q/k/v/g_cumsum must be rank-3'
        storage_length, n_qk, dim = q.shape
        assert k.shape == q.shape, 'q/k shape does not match TND layout'
        assert v.shape == g_cumsum.shape == (storage_length, n_v, dim), 'v/g_cumsum shape does not match TND layout'
        assert beta.dim() == 2 and beta.shape == (storage_length, n_v), 'beta must be [T, Nv] for TND'
        q_logical = torch.as_strided(q, (1, n_qk, storage_length, dim), (storage_length * n_qk * dim, dim, n_qk * dim, 1))
        k_logical = torch.as_strided(k, (1, n_qk, storage_length, dim), (storage_length * n_qk * dim, dim, n_qk * dim, 1))
        v_logical = torch.as_strided(v, (1, n_v, storage_length, dim), (storage_length * n_v * dim, dim, n_v * dim, 1))
        g_logical = torch.as_strided(g_cumsum, (1, n_v, storage_length, dim), (storage_length * n_v * dim, dim, n_v * dim, 1))
        beta_logical = torch.as_strided(beta, (1, n_v, storage_length, 1), (storage_length * n_v, 1, n_v, 1))
        padded_length = (storage_length + CHUNK_SIZE - 1) // CHUNK_SIZE * CHUNK_SIZE
        out_stage_storage = torch.empty(padded_length, n_v, dim, dtype=torch.bfloat16, device=q.device)
        out = out_stage_storage[:storage_length]
        out_stage = torch.as_strided(out_stage_storage, (1, n_v, padded_length, dim), (padded_length * n_v * dim, dim, n_v * dim, 1))
    else:
        assert q.dim() == k.dim() == v.dim() == g_cumsum.dim() == 4, 'BNSD/BSND q/k/v/g_cumsum must be rank-4'
        if layout_qkv == 'BNSD':
            physical_batches, n_qk, storage_length, dim = q.shape
            assert k.shape == q.shape, 'q/k shape does not match BNSD layout'
            assert v.shape == g_cumsum.shape == (physical_batches, n_v, storage_length, dim), 'v/g_cumsum shape does not match BNSD layout'
            assert beta.dim() == 3 and beta.shape == (physical_batches, n_v, storage_length), 'beta must be [B, Nv, S] for BNSD'
            q_logical, k_logical, v_logical, g_logical = (q, k, v, g_cumsum)
            beta_logical = beta.unsqueeze(-1)
        else:
            physical_batches, storage_length, n_qk, dim = q.shape
            assert k.shape == q.shape, 'q/k shape does not match BSND layout'
            assert v.shape == g_cumsum.shape == (physical_batches, storage_length, n_v, dim), 'v/g_cumsum shape does not match BSND layout'
            assert beta.dim() == 3 and beta.shape == (physical_batches, storage_length, n_v), 'beta must be [B, S, Nv] for BSND'
            q_logical = q.transpose(1, 2)
            k_logical = k.transpose(1, 2)
            v_logical = v.transpose(1, 2)
            g_logical = g_cumsum.transpose(1, 2)
            beta_logical = beta.unsqueeze(-1).transpose(1, 2)
        assert physical_batches == batch, 'padded storage batch must match initial_state'
        padded_length = (storage_length + CHUNK_SIZE - 1) // CHUNK_SIZE * CHUNK_SIZE
        if layout_qkv == 'BNSD':
            out_stage_storage = torch.empty(batch, n_v, padded_length, dim, dtype=torch.bfloat16, device=q.device)
            out = out_stage_storage[:, :, :storage_length, :]
            out_stage = out_stage_storage
        else:
            out_stage_storage = torch.empty(batch, padded_length, n_v, dim, dtype=torch.bfloat16, device=q.device)
            out = out_stage_storage[:, :storage_length, :, :]
            out_stage = out_stage_storage.transpose(1, 2)
    assert dim == SUPPORTED_HEAD_DIM, f'ChunkFlashKDA only supports D={SUPPORTED_HEAD_DIM}'
    assert n_qk > 0 and n_v > 0, f'head counts must be positive, got Nv={n_v}, Nqk={n_qk}'
    assert n_v % n_qk == 0, f'GQA requires Nv % Nqk == 0, got Nv={n_v}, Nqk={n_qk}'
    assert storage_length > 0, 'storage sequence length must be positive'
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16, 'q/k/v must be bf16'
    assert initial_state.dtype == torch.float32, 'initial_state must be fp32'
    assert g_cumsum.dtype == beta.dtype == torch.float32, 'g_cumsum/beta must be fp32'
    assert type(chunk_size) is int and chunk_size in (32, 64), 'chunk_size must be 32 or 64'
    tensors = (q, k, v, g_cumsum, beta, initial_state)
    assert all((tensor.device == q.device for tensor in tensors)), 'all inputs must be on the same device'
    assert all((tensor.is_contiguous() for tensor in tensors)), 'all public inputs must be contiguous'
    assert metadata is not None, 'metadata is required'
    assert metadata.dtype == torch.int32, 'metadata must be int32'
    assert metadata.dim() == 1, 'metadata must be rank-1'
    assert metadata.numel() >= HEADER_WORDS, f'metadata must contain at least {HEADER_WORDS} header words'
    assert metadata.is_contiguous(), 'metadata must be contiguous'
    assert metadata.device == q.device, 'all inputs must be on the same device'
    assert q.device.type in ('npu', 'privateuseone'), 'ChunkFlashKDA requires NPU tensors'
    core_num = _device_block_num(q)
    exchange = torch.empty((core_num, 2, 6, CHUNK_SIZE), dtype=torch.float32, device=q.device)
    scratch_tokens = WORKSPACE_SLOTS * CHUNK_SIZE
    qd, w = (torch.empty((scratch_tokens, SUPPORTED_HEAD_DIM), dtype=torch.bfloat16, device=q.device) for _ in range(2))
    kr, u = (torch.empty((scratch_tokens, SUPPORTED_HEAD_DIM), dtype=torch.bfloat16, device=q.device) for _ in range(2))
    gamma = torch.empty((WORKSPACE_SLOTS * SUPPORTED_HEAD_DIM, 1), dtype=torch.float32, device=q.device)
    mqk = torch.empty((scratch_tokens, CHUNK_SIZE), dtype=torch.bfloat16, device=q.device)
    final_state = torch.empty_like(initial_state)
    identity = _identity16(str(q.device))
    _compile_chunk_flash_kda()(k_logical, v_logical, q_logical, beta_logical, g_logical, exchange, initial_state.flatten()[:n_v], initial_state.flatten()[:n_v * SUPPORTED_HEAD_DIM].view(n_v, SUPPORTED_HEAD_DIM), kr, gamma, qd, w, mqk, u, out_stage, initial_state, final_state, identity, metadata, SUPPORTED_HEAD_DIM ** (-0.5), float(chunk_size), core_num)
    return (out, final_state)

@aot.export("chunk_flash_kda")
def export_chunk_flash_kda():
    _compile_chunk_flash_kda()

def clear_caches():
    _compile_chunk_flash_kda.cache_clear()
    _identity16.cache_clear()

_GRAPH_LIBRARY = torch.library.Library("cannbotdsl_chunk_flash_kda", "DEF")

_GRAPH_LIBRARY.define(
    "chunk_flash_kda(Tensor q, Tensor k, Tensor v, Tensor g_cumsum, Tensor beta, "
    "Tensor initial_state, str layout_qkv, Tensor metadata, *, int chunk_size=32) -> (Tensor, Tensor)")

@torch.library.impl(_GRAPH_LIBRARY, "chunk_flash_kda", "PrivateUse1")
def _chunk_flash_kda_npu(*args, **kwargs):
    return chunk_flash_kda(*args, **kwargs)

@torch.library.impl(_GRAPH_LIBRARY, "chunk_flash_kda", "Meta")
def _chunk_flash_kda_meta(q, k, v, g_cumsum, beta, initial_state, layout_qkv, metadata, *, chunk_size=32):
    assert layout_qkv in ("TND", "BNSD", "BSND"), "invalid layout"
    sequence_axis = {"TND": 0, "BNSD": 2, "BSND": 1}[layout_qkv]
    length = v.shape[sequence_axis]
    padded_shape = list(v.shape)
    padded_shape[sequence_axis] = (length + CHUNK_SIZE - 1) // CHUNK_SIZE * CHUNK_SIZE
    storage = torch.empty(padded_shape, dtype=v.dtype, device="meta")
    if layout_qkv == "BNSD":
        out = storage[:, :, :length, :]
    elif layout_qkv == "BSND":
        out = storage[:, :length, :, :]
    else:
        out = storage[:length]
    return out, torch.empty_like(initial_state, device="meta")
