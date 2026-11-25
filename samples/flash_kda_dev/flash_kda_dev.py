# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""FlashKDA public entry with metadata-selected staged, persistent and warped device templates."""
__all__ = []
import math
from functools import lru_cache
from typing import Optional, Tuple
import cannbotdsl
from cannbotdsl import Tensor, aot, dtypes, get_platform_info
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_num
from cannbotdsl.ops.sync import onchip_rewind
import torch
from . import flash_kda_dev_staged as _staged_template
from .flash_kda_dev_metadata import (
    ABI_VERSION, HEADER_ABI_VERSION, HEADER_CHUNK_TASK_NUM, HEADER_CORE_NUM, HEADER_MAGIC,
    HEADER_STATUS, HEADER_TEMPLATE, HEADER_WORDS, MAGIC, MAX_AIC_CORES,
    PERSISTENT_DISTRIBUTED_TAIL, PERSISTENT_MQK, PERSISTENT_ONE_STATE, PERSISTENT_TWO_STATES,
    PERSISTENT_VALUE_SLICED, PERSISTENT_WAVES, STATUS_OK, TEMPLATE_PERSISTENT, TEMPLATE_STAGED, TEMPLATE_WARPED,
    WORKSPACE_SLOTS, prepared_persistent_profile,
)
from .flash_kda_dev_persistent import (
    ConsumePersistentTail, PlannedPersistent, PreparePersistentTail, run_persistent_flash_kda,
    run_persistent_interleaved,
)
from .flash_kda_dev_staged import (
    allocate_qk_exchange_workspace, allocate_stage1_workspace, run_staged_flash_kda, run_warped_flash_kda,
)
from .flash_kda_dev_warped import run_warped_flash_kda as run_continuous_warped


CHUNK_SIZE = 64
SUPPORTED_HEAD_DIM = 128
compile_cache = getattr(aot, 'compile_cache', lru_cache(maxsize=10))

def _device_block_num(ref: Optional[torch.Tensor]=None) -> int:
    """Return a grid-barrier-safe launch size for the current NPU stream."""
    if ref is not None and ref.device.type not in {'npu', 'privateuseone'}:
        return MAX_AIC_CORES
    npu = getattr(torch, 'npu', None)
    if npu is None:
        return MAX_AIC_CORES
    device_index = ref.device.index if ref is not None else None
    if device_index is None:
        try:
            device_index = npu.current_device()
        except RuntimeError:
            return MAX_AIC_CORES
    stream = npu.current_stream(device_index)
    platform_info = get_platform_info(stream=stream)
    try:
        cube_core_num = int(platform_info.cube_core_num)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f'NPU {device_index} does not expose a valid cube_core_num') from exc
    if cube_core_num <= 0:
        raise RuntimeError(f'NPU {device_index} reports invalid cube_core_num={cube_core_num}')
    return min(cube_core_num, MAX_AIC_CORES)

@kernel(profile=cannbotdsl.ProfileSpec(name='flash_kda_dev', op_type='FlashKDADev', inputs=('gm_K', 'gm_V', 'gm_Q', 'gm_beta', 'gm_g', 'gm_A_log', 'gm_dt_bias', 'gm_state_in', 'gm_metadata'), outputs=('gm_O',), inouts=('gm_state_out',)))
class flash_kda_dev_kernel:

    def __init__(self, interleave, tail_batch=0):
        self.interleave = interleave
        self.tail_batch = tail_batch

    def __call__(self, gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float):
        block_num = get_block_num()
        if gm_metadata[HEADER_MAGIC] == MAGIC and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION and (gm_metadata[HEADER_STATUS] == STATUS_OK) and (gm_metadata[HEADER_CORE_NUM] == block_num) and (gm_metadata[HEADER_TEMPLATE] == TEMPLATE_STAGED or gm_metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT or gm_metadata[HEADER_TEMPLATE] == TEMPLATE_WARPED):
            selected_template = gm_metadata[HEADER_TEMPLATE]
            if selected_template == TEMPLATE_STAGED:
                onchip_rewind(reset_sync_id=True)
                run_staged_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound)
            elif selected_template == TEMPLATE_WARPED:
                onchip_rewind(reset_sync_id=True)
                if gm_metadata[HEADER_CHUNK_TASK_NUM] > 0:
                    run_continuous_warped(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound)
                else:
                    run_warped_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound)
            else:
                if const_expr(not self.interleave):
                    onchip_rewind(reset_sync_id=True)
                    run_persistent_flash_kda(
                        gm_Q, gm_K, gm_V, gm_g, gm_beta, gm_state_in, gm_A_log, gm_dt_bias,
                        gm_identity16, gm_qk_exchange, gm_O, gm_state_out, gm_metadata,
                        scale_value, lower_bound, tail_batch=self.tail_batch,
                        workspace_slots=gm_k_restored.shape[0] // CHUNK_SIZE)


@kernel(profile=cannbotdsl.ProfileSpec(
    name='flash_kda_dev_interleaved', op_type='FlashKDADev',
    inputs=('gm_Q', 'gm_K', 'gm_V', 'gm_beta', 'gm_g', 'gm_state_in', 'gm_metadata'),
    outputs=('gm_O',), inouts=('gm_state_out',),
))
def flash_kda_dev_interleaved_kernel(gm_Q: Tensor, gm_K: Tensor, gm_V: Tensor,
                                     gm_g: Tensor, gm_beta: Tensor, gm_state_in: Tensor,
                                     gm_identity16: Tensor, gm_qk_exchange: Tensor,
                                     gm_O: Tensor, gm_state_out: Tensor, gm_metadata: Tensor,
                                     scale_value: float, lower_bound: float):
    if (gm_metadata[HEADER_MAGIC] == MAGIC and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION
            and gm_metadata[HEADER_STATUS] == STATUS_OK and gm_metadata[HEADER_CORE_NUM] == get_block_num()
            and gm_metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT):
        run_persistent_interleaved(gm_Q, gm_K, gm_V, gm_g, gm_beta, gm_state_in, gm_identity16,
                                   gm_qk_exchange, gm_O, gm_state_out, gm_metadata, scale_value, lower_bound)


@kernel(profile=cannbotdsl.ProfileSpec(
    name='flash_kda_dev_interleaved_split', op_type='FlashKDADev',
    inputs=('gm_Q', 'gm_K', 'gm_V', 'gm_beta', 'gm_g', 'gm_state_in', 'gm_metadata'),
    outputs=('gm_O',), inouts=('gm_state_out',),
))
def flash_kda_dev_interleaved_split_kernel(gm_Q: Tensor, gm_K: Tensor, gm_V: Tensor,
                                           gm_g: Tensor, gm_beta: Tensor, gm_state_in: Tensor,
                                           gm_identity16: Tensor, gm_qk_exchange: Tensor,
                                           gm_O: Tensor, gm_state_out: Tensor, gm_metadata: Tensor,
                                           scale_value: float, lower_bound: float):
    if (gm_metadata[HEADER_MAGIC] == MAGIC and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION
            and gm_metadata[HEADER_STATUS] == STATUS_OK and gm_metadata[HEADER_CORE_NUM] == get_block_num()
            and gm_metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT):
        run_persistent_interleaved(gm_Q, gm_K, gm_V, gm_g, gm_beta, gm_state_in, gm_identity16,
                                   gm_qk_exchange, gm_O, gm_state_out, gm_metadata, scale_value,
                                   lower_bound, split_scores=True)


class FlashKDADev:
    """Compiled AICore entry used by :func:`flash_kda`."""

    def __init__(self, interleave=False, split_scores=False):
        self.interleave = interleave
        self.split_scores = split_scores

    @host
    def run(self, K: Tensor, V: Tensor, Q: Tensor, beta: Tensor, g: Tensor, qk_exchange: Tensor, A_log: Tensor, dt_bias: Tensor, kr: Tensor, gamma: Tensor, qd: Tensor, w: Tensor, mqk: Tensor, u: Tensor, out: Tensor, state_in: Tensor, state_out: Tensor, identity: Tensor, metadata: Tensor, scale: float, lower_bound: float, core_num: int):
        if const_expr(self.interleave):
            # Metadata selects one body. Use separate kernels for independent sync ID allocation.
            if const_expr(self.split_scores):
                flash_kda_dev_interleaved_split_kernel[core_num](
                    Q, K, V, g, beta, state_in, identity, qk_exchange, out,
                    state_out, metadata, scale, lower_bound)
            else:
                flash_kda_dev_interleaved_kernel[core_num](
                    Q, K, V, g, beta, state_in, identity, qk_exchange, out,
                    state_out, metadata, scale, lower_bound)
        else:
            op = flash_kda_dev_kernel(False)
            op[core_num](K, V, Q, beta, g, qk_exchange, A_log, dt_bias, kr, gamma, qd, w, mqk, u, out, state_in, state_out, identity, metadata, scale, lower_bound)


class FlashKDADevPlanned:
    def __init__(self, profile):
        self.profile = profile

    @host
    def run(self, K: Tensor, V: Tensor, Q: Tensor, beta: Tensor, g: Tensor, qk_exchange: Tensor,
            A_log: Tensor, dt_bias: Tensor, kr: Tensor, gamma: Tensor, qd: Tensor, w: Tensor,
            mqk: Tensor, u: Tensor, out: Tensor, state_in: Tensor, state_out: Tensor,
            identity: Tensor, metadata: Tensor, scale: float, lower_bound: float, core_num: int):
        persistent = PlannedPersistent(self.profile)
        persistent[core_num](Q, K, V, g, beta, state_in, state_out, out, identity,
                              qk_exchange, metadata, scale, lower_bound)
        if const_expr(self.profile == PERSISTENT_WAVES):
            residual = PlannedPersistent(self.profile, wave=1)
            residual[core_num](Q, K, V, g, beta, state_in, state_out, out, identity,
                               qk_exchange, metadata, scale, lower_bound)


class FlashKDADevTail:
    """Keep the whole waves in persistent and split the partial wave."""

    def __init__(self, batch):
        self.batch = batch

    @host
    def run(self, K: Tensor, V: Tensor, Q: Tensor, beta: Tensor, g: Tensor, qk_exchange: Tensor,
            A_log: Tensor, dt_bias: Tensor, kr: Tensor, gamma: Tensor, qd: Tensor, w: Tensor,
            mqk: Tensor, u: Tensor, out: Tensor, state_in: Tensor, state_out: Tensor,
            identity: Tensor, metadata: Tensor, scale: float, lower_bound: float, core_num: int,
            inverse: Tensor):
        op = flash_kda_dev_kernel(False, self.batch)
        op[core_num](K, V, Q, beta, g, qk_exchange, A_log, dt_bias, kr, gamma, qd, w,
                     mqk, u, out, state_in, state_out, identity, metadata, scale, lower_bound)
        prepare = PreparePersistentTail(self.batch)
        prepare[core_num](Q, K, V, g, beta, state_in, qk_exchange, kr, gamma, qd, w,
                          mqk, u, inverse, identity, metadata, scale, lower_bound)
        consume = ConsumePersistentTail(self.batch)
        consume[core_num](Q, V, kr, gamma, qd, w, mqk, u, inverse, out,
                          state_in, state_out, metadata, scale, lower_bound)


def _sequence_spec(dtype, physical_batches, length, heads, width, stride_prefix):
    stride_0 = cannbotdsl.Dim(f'{stride_prefix}_S0')
    stride_1 = cannbotdsl.Dim(f'{stride_prefix}_S1')
    stride_2 = cannbotdsl.Dim(f'{stride_prefix}_S2')
    return cannbotdsl.TensorSpec((physical_batches, heads, length, width), dtype, stride=(stride_0, stride_1, stride_2, 1))

def _compile_dev_entry(entry, with_inverse=False, max_workspace_slots=WORKSPACE_SLOTS):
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
    if max_workspace_slots > WORKSPACE_SLOTS:
        scratch_tokens = cannbotdsl.Dim('SCRATCH_TOKENS', min=scratch_tokens,
                                         max=max_workspace_slots * CHUNK_SIZE,
                                         multiple_of=CHUNK_SIZE)
    gamma_rows = scratch_tokens * (SUPPORTED_HEAD_DIM // CHUNK_SIZE)
    fake = cannbotdsl.TensorSpec
    qk_spec = _sequence_spec(dtypes.bfloat16, physical_batches, storage_length, n_qk, SUPPORTED_HEAD_DIM, 'QK')
    v_spec = _sequence_spec(dtypes.bfloat16, physical_batches, storage_length, n_v, SUPPORTED_HEAD_DIM, 'V')
    beta_spec = _sequence_spec(dtypes.float32, physical_batches, storage_length, n_v, 1, 'BETA')
    output_spec = _sequence_spec(dtypes.bfloat16, physical_batches, output_length, n_v, SUPPORTED_HEAD_DIM, 'OUT')
    state_spec = fake((batch, n_v, SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM), dtypes.float32)
    token_workspace = fake((scratch_tokens, SUPPORTED_HEAD_DIM), dtypes.bfloat16)
    score_workspace = fake((scratch_tokens, CHUNK_SIZE), dtypes.bfloat16)
    specs = (qk_spec, v_spec, qk_spec, beta_spec,
             _sequence_spec(dtypes.float32, physical_batches, storage_length, n_v, SUPPORTED_HEAD_DIM, 'G'),
             fake((core_num, 2, 2, CHUNK_SIZE), dtypes.float32), fake((n_v,), dtypes.float32),
             fake((n_v, SUPPORTED_HEAD_DIM), dtypes.float32), token_workspace,
             fake((gamma_rows, 1), dtypes.float32), token_workspace, token_workspace, score_workspace,
             token_workspace, output_spec, state_spec, state_spec, fake((16, 16), dtypes.float16),
             fake((metadata_capacity,), dtypes.int32), dtypes.float32, dtypes.float32, dtypes.int64)
    if with_inverse:
        specs += (score_workspace,)
    return cannbotdsl.compile(entry().run, *specs)

@compile_cache
def _compile_flash_kda_dev(interleave=False, tail_batch=0, persistent_profile=0, split_scores=False):
    if split_scores:
        assert interleave and not tail_batch and not persistent_profile
    if persistent_profile:
        assert not interleave and not tail_batch
        assert persistent_profile in (PERSISTENT_ONE_STATE, PERSISTENT_TWO_STATES, PERSISTENT_VALUE_SLICED, PERSISTENT_MQK, PERSISTENT_WAVES)
        return _compile_dev_entry(lambda: FlashKDADevPlanned(persistent_profile))
    if tail_batch:
        # B4 has 16 tail heads and up to 128 chunks per head.
        max_slots = 2048 if tail_batch == 4 else WORKSPACE_SLOTS
        return _compile_dev_entry(lambda: FlashKDADevTail(tail_batch), with_inverse=True,
                                  max_workspace_slots=max_slots)
    return _compile_dev_entry(lambda: FlashKDADev(interleave, split_scores))


def _logical_sequence(tensor, layout):
    if layout == 'TND':
        tokens, heads, width = tensor.shape
        return torch.as_strided(tensor, (1, heads, tokens, width),
                                (tokens * heads * width, width, heads * width, 1))
    return tensor if layout == 'BNSD' else tensor.transpose(1, 2)


def _run_prepared(q_normalized, k_normalized, v, gate_prefix, beta_plus,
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
        profile = prepared_persistent_profile(metadata, core_num) if abs(float(scale)) <= 0.125 else 0
        if profile == PERSISTENT_DISTRIBUTED_TAIL:
            tail_batch = 3
            profile = 0
        compiled_provider = _compile_flash_kda_dev(tail_batch=tail_batch, persistent_profile=profile)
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


def flash_kda_dev(q, k, v, g, beta, scale, initial_state, a_log, dt_bias,
                  lower_bound, layout_qkv, metadata):
    """Run C64 FlashKDA on prepared BF16 Q/K and FP32 gate prefix/beta."""
    return _run_prepared(q, k, v, g, beta, initial_state, a_log, dt_bias,
                        metadata=metadata, scale=scale, lower_bound=lower_bound,
                        layout_qkv=layout_qkv)


def _flash_kda_meta_impl(q, k, v, g, beta, scale, initial_state, a_log, dt_bias,
                         lower_bound, layout_qkv, metadata):
    if layout_qkv not in ("TND", "BNSD", "BSND"):
        raise ValueError("layout_qkv must be TND, BNSD or BSND")
    axis = {"TND": 0, "BSND": 1, "BNSD": 2}[layout_qkv]
    length = v.shape[axis]
    shape = list(v.shape)
    shape[axis] = (length + CHUNK_SIZE - 1) // CHUNK_SIZE * CHUNK_SIZE
    storage = torch.empty(shape, dtype=v.dtype, device="meta")
    return storage.narrow(axis, 0, length), torch.empty_like(initial_state, device="meta")


_SCHEMA = (
    "flash_kda_dev(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, float scale, "
    "Tensor initial_state, Tensor a_log, Tensor dt_bias, float lower_bound, "
    "str layout_qkv, Tensor metadata) -> (Tensor, Tensor)"
)


def _register_flash_kda_dev(namespace):
    library = torch.library.Library(namespace, "DEF")
    library.define(_SCHEMA)
    library.impl("flash_kda_dev", _flash_kda_meta_impl, "Meta")
    library.impl("flash_kda_dev", flash_kda_dev, "PrivateUse1")
    return library


_GRAPH_LIBRARY = _register_flash_kda_dev("cannbotdsl_dev_flash_kda")
_STAGED_GRAPH_LIBRARY = _register_flash_kda_dev("cannbotdsl_dev_staged_flash_kda")
_PERSISTENT_GRAPH_LIBRARY = _register_flash_kda_dev("cannbotdsl_dev_persistent_flash_kda")
flash_kda = flash_kda_dev
flash_kda_dev_op = torch.ops.cannbotdsl_dev_flash_kda.flash_kda_dev
flash_kda_op = flash_kda_dev_op
__all__ = ["flash_kda_dev", "flash_kda_dev_op", "flash_kda", "flash_kda_op"]


@aot.export("dev_flash_kda")
def export_flash_kda():
    _compile_flash_kda_dev()
    for profile in (PERSISTENT_ONE_STATE, PERSISTENT_TWO_STATES, PERSISTENT_VALUE_SLICED, PERSISTENT_MQK, PERSISTENT_WAVES):
        _compile_flash_kda_dev(persistent_profile=profile)
    _compile_flash_kda_dev(tail_batch=3)


def clear_caches():
    _compile_flash_kda_dev.cache_clear()
