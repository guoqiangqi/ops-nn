# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""Asynchronous sequence and M-axis scheduling for KDA Prolog."""

import tempfile
import threading

import torch
from cannbotdsl import get_platform_info
from cannbotdsl.aicpu import I32, U32, aicpu_kernel, current_raw_stream, gm_in, gm_out
from cannbotdsl.aicpu.toolchain import compile_aicpu_kernel

MAGIC = 0x4B505231
ABI_VERSION = 4
M_TILE = 256
HEAD_DIM = 128
DEFAULT_CHUNK_SIZE = 64
HIDDEN_SIZE = 7168
HEADER_WORDS = 16
TASK_WORDS = 8
HEADER_MAGIC = 0
HEADER_ABI = 1
HEADER_STATUS = 2
HEADER_CORES = 3
HEADER_AUX_COUNT = 4
HEADER_MAIN_COUNT = 5
HEADER_MAIN_BASE = 6
HEADER_HEADS = 7
HEADER_TOKENS = 8
HEADER_CHUNK_SIZE = 9
HEADER_BATCH = 10
HEADER_SEQUENCE_BASE = 11
STATUS_OK = 0
STATUS_BAD_LENGTH = 1
STATUS_BAD_STATE = 2
STATUS_BAD_CAPACITY = 3

# Main records: sequence, token base, length, first/last M tile, head pair, cache slot, initial flag.
# Auxiliary word 5 stores the segment span. The sequence table holds each request's
# first auxiliary record offset, or -1 for an empty request.
TASK_SEQUENCE = 0
TASK_TOKEN_BASE = 1
TASK_LENGTH = 2
TASK_FIRST = 3
TASK_END = 4
TASK_HEAD_PAIR = 5
TASK_CACHE = 6
TASK_INITIAL = 7

_LOCK = threading.Lock()
_COMPILED = None


class KDAPrologMetadataArgs:
    cu_seqlens: gm_in(I32)
    cache_indices: gm_in(I32)
    initial_state_mode: gm_in(I32)
    metadata: gm_out(I32)
    capacity: U32
    batch: U32
    tokens: U32
    sequence_length: U32
    heads: U32
    state_slots: U32
    core_num: U32
    has_cu: U32
    has_indices: U32
    has_initial: U32
    is_packed: U32
    chunk_size: U32


@aicpu_kernel
def kda_prolog_metadata_kernel(a: KDAPrologMetadataArgs):
    for word in range(HEADER_WORDS):
        a.metadata[word] = 0
    a.metadata[HEADER_MAGIC] = MAGIC
    a.metadata[HEADER_ABI] = ABI_VERSION
    a.metadata[HEADER_CORES] = a.core_num
    a.metadata[HEADER_HEADS] = a.heads
    a.metadata[HEADER_TOKENS] = a.tokens
    a.metadata[HEADER_CHUNK_SIZE] = a.chunk_size
    a.metadata[HEADER_BATCH] = a.batch
    a.metadata[HEADER_SEQUENCE_BASE] = a.capacity - a.batch
    status = STATUS_OK
    aux_count = 0
    head_pairs = (a.heads + 1) // 2
    if a.has_cu == 1:
        if a.cu_seqlens[0] != 0:
            status = STATUS_BAD_LENGTH
        if a.is_packed == 1 and a.cu_seqlens[a.batch] != a.tokens:
            status = STATUS_BAD_LENGTH
    for batch in range(a.batch):
        start = batch * a.sequence_length
        length = a.sequence_length
        if a.has_cu == 1:
            start = a.cu_seqlens[batch]
            length = a.cu_seqlens[batch + 1] - start
            if a.is_packed == 0:
                start = batch * a.sequence_length
        if length < 0 or start < 0 or start + length > a.tokens:
            status = STATUS_BAD_LENGTH
        if a.is_packed == 0 and length > a.sequence_length:
            status = STATUS_BAD_LENGTH
        cache = batch
        if a.has_indices == 1:
            cache = a.cache_indices[batch]
        initial = 0
        if a.has_initial == 1:
            initial = a.initial_state_mode[batch]
        if cache < 0 or cache >= a.state_slots or initial < 0 or initial > 1:
            status = STATUS_BAD_STATE
        if length > 0 and cache > 0:
            for previous in range(batch):
                previous_cache = previous
                if a.has_indices == 1:
                    previous_cache = a.cache_indices[previous]
                if previous_cache == cache:
                    status = STATUS_BAD_STATE
        aux_count += (length + M_TILE - 1) // M_TILE
    main_base = HEADER_WORDS + aux_count * TASK_WORDS
    # Main task count is at most one per M tile and head pair.
    if main_base + aux_count * head_pairs * TASK_WORDS > a.capacity - a.batch:
        status = STATUS_BAD_CAPACITY
    if status != STATUS_OK:
        a.metadata[HEADER_STATUS] = status
        return 0
    aux = HEADER_WORDS
    main = main_base
    main_count = 0
    desired_segments = max(1, a.core_num * 4 // (a.batch * head_pairs))
    for batch in range(a.batch):
        start = batch * a.sequence_length
        length = a.sequence_length
        if a.has_cu == 1:
            start = a.cu_seqlens[batch]
            length = a.cu_seqlens[batch + 1] - start
            if a.is_packed == 0:
                start = batch * a.sequence_length
        cache = batch
        if a.has_indices == 1:
            cache = a.cache_indices[batch]
        initial = 0
        if a.has_initial == 1:
            initial = a.initial_state_mode[batch]
        if cache == 0:
            initial = 0
        tiles = (length + M_TILE - 1) // M_TILE
        span = max(1, (tiles + desired_segments - 1) // desired_segments)
        a.metadata[a.capacity - a.batch + batch] = -1
        if tiles > 0:
            a.metadata[a.capacity - a.batch + batch] = aux
        for tile in range(tiles):
            a.metadata[aux] = batch
            a.metadata[aux + 1] = start
            a.metadata[aux + 2] = length
            a.metadata[aux + 3] = tile
            a.metadata[aux + 4] = tile + 1
            a.metadata[aux + 5] = span
            a.metadata[aux + 6] = cache
            a.metadata[aux + 7] = initial
            aux += TASK_WORDS
        if tiles > 0:
            span = (tiles + desired_segments - 1) // desired_segments
            for pair in range(head_pairs):
                first = 0
                while first < tiles:
                    end = first + span
                    if end > tiles:
                        end = tiles
                    a.metadata[main] = batch
                    a.metadata[main + 1] = start
                    a.metadata[main + 2] = length
                    a.metadata[main + 3] = first
                    a.metadata[main + 4] = end
                    a.metadata[main + 5] = pair
                    a.metadata[main + 6] = cache
                    a.metadata[main + 7] = initial
                    main += TASK_WORDS
                    main_count += 1
                    first = end
    a.metadata[HEADER_AUX_COUNT] = aux_count
    a.metadata[HEADER_MAIN_COUNT] = main_count
    a.metadata[HEADER_MAIN_BASE] = main_base
    return 0


def device_core_count(ref):
    """Use the intersection of hardware capacity and the current stream quota."""
    hardware = torch.npu.get_device_properties(ref.device)
    stream = torch.npu.current_stream(ref.device)
    info = get_platform_info(stream=stream)
    cores = min(int(hardware.cube_core_num), int(info.cube_core_num),
                int(hardware.vector_core_num) // 2, int(info.vector_core_num) // 2)
    if cores < 1:
        raise RuntimeError("KDA Prolog requires a positive paired Cube/Vector stream quota")
    return cores


def _kernel():
    global _COMPILED
    if _COMPILED is None:
        _COMPILED = compile_aicpu_kernel(kda_prolog_metadata_kernel,
            workdir=tempfile.mkdtemp(prefix="kda_prolog_metadata_"),
            launch_mode="interface", npu_arch="dav-3510")
    return _COMPILED


def kda_prolog_metadata(
    hidden_states: torch.Tensor,
    qkv_projection_weight: torch.Tensor,
    conv_state: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_mode: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return reusable int32 metadata on the current stream without host readback.

    Hidden states are packed [T,7168] (TND). Required int32 cu_seqlens has B+1
    entries and cache_indices has B entries; optional initial_state_mode has B
    entries. Recreate the metadata after changing those values, shapes, or the
    stream's core quota.  The gate-prefix chunk is fixed at 64. Invalid device
    values set HEADER_STATUS and guard the compute body.
    """
    if hidden_states.dim() != 2:
        raise ValueError("metadata requires TND hidden_states [T,7168]")
    if cache_indices is None or cu_seqlens is None:
        raise ValueError("cache_indices [B] and cu_seqlens [B+1] are required")
    if hidden_states.dim() not in (2, 3) or hidden_states.dtype != torch.bfloat16:
        raise ValueError("hidden_states must be BF16 BSH or TH")
    if hidden_states.device.type not in ("npu", "privateuseone"):
        raise ValueError("kda_prolog_metadata requires NPU tensors")
    if (qkv_projection_weight.dim() != 2 or qkv_projection_weight.dtype != torch.bfloat16
        or qkv_projection_weight.device != hidden_states.device
        or qkv_projection_weight.shape[0] != hidden_states.shape[-1]
        or hidden_states.shape[-1] != HIDDEN_SIZE
        or not qkv_projection_weight.is_contiguous() or not hidden_states.is_contiguous()):
        raise ValueError("QKV weights must be contiguous BF16 [7168,3*N*128] in NZ storage")
    packed = hidden_states.dim() == 2
    if packed and cu_seqlens is None:
        raise ValueError("TND requires cu_seqlens")
    batch = cu_seqlens.numel() - 1 if packed else hidden_states.shape[0]
    length = hidden_states.shape[-2]
    tokens = length if packed else batch * length
    heads = qkv_projection_weight.shape[1] // (3 * HEAD_DIM)
    if batch < 1 or tokens < 1 or not 1 <= heads <= HEAD_DIM or qkv_projection_weight.shape[1] != heads * 3 * HEAD_DIM:
        raise ValueError("positive batch/tokens and complete D128 QKV heads are required")
    if (conv_state.dim() != 3 or conv_state.dtype != torch.bfloat16
        or conv_state.shape[0] < 1 or conv_state.shape[1] < 3 or conv_state.shape[2] != 3 * heads * HEAD_DIM
        or conv_state.layout != torch.strided or conv_state.device != hidden_states.device
        or conv_state.is_conj() or conv_state.is_neg()):
        raise ValueError("conv_state must be a BF16 strided [pool,L,3*N*128], L>=3")
    expected = 1
    for axis in range(conv_state.ndim - 1, 0, -1):
        if conv_state.stride(axis) != expected:
            raise ValueError(f"conv_state axis {axis} must be contiguous")
        expected *= conv_state.shape[axis]
    if conv_state.stride(0) < expected:
        raise ValueError("conv_state slot stride must not overlap blocks")
    for name, tensor, shape in (("cu_seqlens", cu_seqlens, (batch + 1,)),
                                ("cache_indices", cache_indices, (batch,)),
                                ("initial_state_mode", initial_state_mode, (batch,))):
        if tensor is not None and (tensor.dtype != torch.int32 or tuple(tensor.shape) != shape
                                  or not tensor.is_contiguous() or tensor.device != hidden_states.device):
            raise ValueError(f"{name} must be contiguous int32 {shape} on the input device")
    upper_tiles = (tokens + M_TILE - 1) // M_TILE + batch
    capacity = HEADER_WORDS + upper_tiles * (1 + (heads + 1) // 2) * TASK_WORDS + batch
    if capacity >= 2**31 or tokens >= 2**31:
        raise ValueError("metadata indices must fit int32")
    metadata = torch.empty(capacity, dtype=torch.int32, device=hidden_states.device)
    cores = device_core_count(hidden_states)
    with torch.npu.device(hidden_states.device), _LOCK:
        stream = torch.npu.current_stream(hidden_states.device)
        for tensor in (cu_seqlens, cache_indices, initial_state_mode, metadata):
            if tensor is not None:
                tensor.record_stream(stream)
        _kernel().launch(current_raw_stream(hidden_states.get_device()),
            cu_seqlens=0 if cu_seqlens is None else cu_seqlens.data_ptr(),
            cache_indices=0 if cache_indices is None else cache_indices.data_ptr(),
            initial_state_mode=0 if initial_state_mode is None else initial_state_mode.data_ptr(),
            metadata=metadata.data_ptr(), capacity=capacity, batch=batch, tokens=tokens,
            sequence_length=length, heads=heads, state_slots=conv_state.shape[0], core_num=cores,
            has_cu=int(cu_seqlens is not None), has_indices=int(cache_indices is not None),
            has_initial=int(initial_state_mode is not None), is_packed=int(packed),
            chunk_size=DEFAULT_CHUNK_SIZE)
    return metadata
