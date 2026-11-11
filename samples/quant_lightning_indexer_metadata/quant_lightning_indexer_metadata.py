# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""QLI AICPU 分核：固定 int32[1024] 的 LI/LD 边界 ABI。

LI: 36 records x 8 fields: enable, start B/M/S2, end B/M/S2,
first LD workspace index. LD: 72 records x 8 fields: enable, B/M,
workspace index/count, M start/count, reserved. Unused words are zero except the final zero-group flag.
M is the operator's query tile index; S2 is a 128-token tile index.
All query groups schedule indivisible 128-token blocks and write those
indices directly. Odd lengths use a final tail.
"""

__all__ = ["quant_lightning_indexer_metadata"]
from functools import lru_cache
import tempfile
import torch
from cannbotdsl import get_platform_info
from cannbotdsl.aicpu import (
    gm_in as GmIn,
    gm_out as GmOut,
    I32,
    I64,
    U32,
    aicpu_kernel,
    current_raw_stream,
)

METADATA_ELEMENTS = 1024
METADATA_FIELDS = 8
LD_RECORD_START = 36
LI_WORKSPACE_OFFSET_FIELD = 7
GROUP_QUERY_OFFSET_FIELD = 7
S2_TILE_TOKENS = 128
LI_UNPADDED_HEAD = 2
LI_UNPADDED_TAIL = 4
LD_UNPADDED = 2
LD_FIRST_CORE_FIELD = 7
GROUP_CACHE_FIELDS = 6
WORKER_SCRATCH_FIELDS = 11
GROUP_CACHE_ID = 0
GROUP_CACHE_BATCH = 1
GROUP_CACHE_OFFSET = 2
GROUP_CACHE_ACTIVE = 3
GROUP_CACHE_TILES = 4
GROUP_CACHE_COST = 5


class Args:
    cu: GmIn(I32)
    used_q: GmIn(I32)
    has_q: U32
    used_k: GmIn(I32)
    output: GmOut(I32)
    scratch: GmOut(I64)
    mask: U32
    total_q: I64
    batch: I64
    capacity: I64
    workers: I64
    query_rows: I64
    heads: I64
    topk: I64
    ld: U32
    causal_end: GmIn(I32)
    enable_dcp: U32
    cp_world: I64
    cp_rank: I64
    cp_stride: I64


# 缓存当前 Q 组的批次、可见列数与分核成本。
def _query_group_field(args, g, total_q, field):
    if g >= args.scratch[args.batch]:
        if field == 6:
            return args.batch
        return 0
    cache = args.batch + 1
    if args.scratch[cache + GROUP_CACHE_ID] != g:
        batch_idx = args.scratch[cache + GROUP_CACHE_BATCH]
        if g < args.scratch[batch_idx] or g >= args.scratch[batch_idx + 1]:
            lo = 0
            hi = args.batch
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if args.scratch[mid] <= g:
                    lo = mid
                else:
                    hi = mid
            batch_idx = lo
        qoff = (g - args.scratch[batch_idx]) * (
            4 if args.cu[args.batch] < args.workers else 8
        )
        begin = 0
        end = total_q
        begin = args.cu[batch_idx]
        end = args.cu[batch_idx + 1]
        used = end - begin
        if args.has_q != 0:
            used = args.used_q[batch_idx]
        span = min(
            (4 if args.cu[args.batch] < args.workers else 8), max(0, end - begin - qoff)
        )
        active = min(span, max(0, used - qoff))
        actual = args.capacity
        actual = args.used_k[batch_idx]
        visible = actual
        if args.mask == 3:
            if args.enable_dcp != 0:
                end = max(0, args.causal_end[batch_idx] - used + qoff + active)
                cycle = args.cp_world * args.cp_stride
                owned = end // cycle * args.cp_stride + min(
                    args.cp_stride, max(0, end % cycle - args.cp_rank * args.cp_stride)
                )
                visible = min(actual, owned)
            else:
                visible = min(actual, max(0, actual - used + qoff + active))
        if active == 0:
            visible = 0
        args.scratch[cache + GROUP_CACHE_ID] = g
        args.scratch[cache + GROUP_CACHE_BATCH] = batch_idx
        args.scratch[cache + GROUP_CACHE_OFFSET] = qoff
        args.scratch[cache + GROUP_CACHE_ACTIVE] = active
        args.scratch[cache + GROUP_CACHE_TILES] = (
            visible + S2_TILE_TOKENS - 1
        ) // S2_TILE_TOKENS
        args.scratch[cache + GROUP_CACHE_COST] = (
            6 * ((active * args.heads + 15) // 16) + 20
        )
    if field == 6:
        return args.scratch[cache + GROUP_CACHE_BATCH]
    if field == GROUP_QUERY_OFFSET_FIELD:
        return args.scratch[cache + GROUP_CACHE_OFFSET]
    if field == 2:
        return args.scratch[cache + GROUP_CACHE_ACTIVE]
    if field == 9:
        return args.scratch[cache + GROUP_CACHE_COST]
    return args.scratch[cache + GROUP_CACHE_TILES]


# 按实际设备核数生成 LI/LD 任务，并标记需要初始化的零可见组。
@aicpu_kernel
def metadata_kernel(args: Args):
    total_q = args.total_q
    total_q = args.cu[args.batch]
    groups = 0
    args.scratch[0] = 0
    for batch_idx in range(args.batch):
        length = total_q
        length = args.cu[batch_idx + 1] - args.cu[batch_idx]
        if args.has_q != 0:
            length = args.used_q[batch_idx]
        groups += (length + (4 if args.cu[args.batch] < args.workers else 8) - 1) // (
            4 if args.cu[args.batch] < args.workers else 8
        )
        args.scratch[batch_idx + 1] = groups
    args.scratch[args.batch + 1 + GROUP_CACHE_ID] = -1
    args.scratch[args.batch + 1 + GROUP_CACHE_BATCH] = 0
    workers = args.workers
    # 每次launch独占GM临时区，避免AICPU zeros使用共享静态arena。
    worker_scratch_base = args.batch + 1 + GROUP_CACHE_FIELDS
    for scratch_index in range(WORKER_SCRATCH_FIELDS * workers):
        args.scratch[worker_scratch_base + scratch_index] = 0
    for i in range(METADATA_ELEMENTS):
        args.output[i] = 0
    total_cost = 0
    has_zero_groups = 0
    for g in range(groups):
        n = _query_group_field(args, g, total_q, 8)
        total_cost += n * _query_group_field(args, g, total_q, 9)
        if n == 0:
            has_zero_groups = 1
    args.output[METADATA_ELEMENTS - 1] = has_zero_groups
    first_group = worker_scratch_base + 0 * workers
    last_group = worker_scratch_base + 1 * workers
    first_tile = worker_scratch_base + 2 * workers
    last_tile = worker_scratch_base + 3 * workers
    max_row_cost = 0
    for g in range(groups):
        n = _query_group_field(args, g, total_q, 8)
        if n > 0:
            max_row_cost = max(
                max_row_cost,
                (n - 1) * _query_group_field(args, g, total_q, 9)
                + _query_group_field(args, g, total_q, 9),
            )
    g = 0
    at = 0
    remaining = total_cost
    used_cores = 0
    for c in range(workers):
        if g >= groups or remaining <= 0:
            break
        args.scratch[first_group + c] = g
        args.scratch[first_tile + c] = at
        limit = remaining // (workers - c)
        if args.ld == 0:
            limit = max(limit, max_row_cost)
        used = 0
        blocks = 0
        while g < groups:
            batch_idx = _query_group_field(args, g, total_q, 6)
            end = g
            batch_cost = 0
            batch_blocks = 0
            batch_last = 0
            while (
                end < groups and _query_group_field(args, end, total_q, 6) == batch_idx
            ):
                n = _query_group_field(args, end, total_q, 8)
                start = 0
                if end == g:
                    start = at
                if n > start:
                    batch_cost += (n - start - 1) * _query_group_field(
                        args, end, total_q, 9
                    ) + _query_group_field(args, end, total_q, 9)
                    batch_blocks += n - start
                    batch_last = _query_group_field(args, end, total_q, 9)
                end += 1
            if batch_cost != 0 and used + batch_cost > limit + batch_last // 2:
                break
            used += batch_cost
            blocks += batch_blocks
            g = end
            at = 0
        while g < groups:
            n = _query_group_field(args, g, total_q, 8)
            row_cost = 0
            if n > at:
                row_cost = (n - at - 1) * _query_group_field(
                    args, g, total_q, 9
                ) + _query_group_field(args, g, total_q, 9)
            if used + row_cost > limit + _query_group_field(args, g, total_q, 9) // 2:
                break
            used += row_cost
            blocks += n - at
            g += 1
            at = 0
        if args.ld != 0 and g < groups:
            n = _query_group_field(args, g, total_q, 8)
            cost = _query_group_field(args, g, total_q, 9)
            take = min(n - at, max(0, (limit + cost // 2 - used) // cost))
            used += take * cost
            blocks += take
            at += take
            if blocks == 0 and at < n:
                cost = _query_group_field(args, g, total_q, 9)
                if at == n - 1:
                    cost = _query_group_field(args, g, total_q, 9)
                used += cost
                at += 1
            if at >= n:
                g += 1
                at = 0
        remaining -= used
        if remaining <= 0:
            g = groups
            at = 0
        args.scratch[last_group + c] = g
        args.scratch[last_tile + c] = at
        used_cores = c + 1
    # 沿用ASC逐核按剩余平均成本分配，不追加二次重排。
    # Q 组少于可用核时，优先独占组内分片，避免同一核重复建立局部 TopK。
    # 用同一成本模型比较原调度，仅在预计最慢核不增加时切换。
    if args.ld != 0 and groups > 0 and groups <= workers and has_zero_groups == 0:
        counts = worker_scratch_base + 6 * workers
        allocated = groups
        for group_index in range(groups):
            args.scratch[counts + group_index] = 1
        while allocated < workers:
            selected = -1
            maximum = -1
            for group_index in range(groups):
                n = _query_group_field(args, group_index, total_q, 8)
                count = args.scratch[counts + group_index]
                weight = _query_group_field(args, group_index, total_q, 9)
                cost = ((n + count - 1) // count + 6) * weight
                if count < n and cost > maximum:
                    maximum = cost
                    selected = group_index
            if selected < 0:
                break
            args.scratch[counts + selected] += 1
            allocated += 1
        original_max = 0
        for owner in range(used_cores):
            cost = 0
            for group_index in range(
                args.scratch[first_group + owner],
                min(groups, args.scratch[last_group + owner] + 1),
            ):
                begin = 0
                end = _query_group_field(args, group_index, total_q, 8)
                if group_index == args.scratch[first_group + owner]:
                    begin = args.scratch[first_tile + owner]
                if group_index == args.scratch[last_group + owner]:
                    end = args.scratch[last_tile + owner]
                if end > begin:
                    cost += (end - begin + 6) * _query_group_field(
                        args, group_index, total_q, 9
                    )
            original_max = max(original_max, cost)
        proposed_max = 0
        for group_index in range(groups):
            n = _query_group_field(args, group_index, total_q, 8)
            count = args.scratch[counts + group_index]
            proposed_max = max(
                proposed_max,
                ((n + count - 1) // count + 6)
                * _query_group_field(args, group_index, total_q, 9),
            )
        if proposed_max <= original_max:
            owner = 0
            for group_index in range(groups):
                n = _query_group_field(args, group_index, total_q, 8)
                count = args.scratch[counts + group_index]
                for part in range(count):
                    begin = n * part // count
                    end = n * (part + 1) // count
                    args.scratch[first_group + owner] = group_index
                    args.scratch[first_tile + owner] = begin
                    args.scratch[last_group + owner] = group_index
                    args.scratch[last_tile + owner] = end
                    if end == n:
                        args.scratch[last_group + owner] = group_index + 1
                        args.scratch[last_tile + owner] = 0
                    owner += 1
            used_cores = owner
    if used_cores == 0:
        used_cores = 1
        args.scratch[first_group + 0] = 0
        args.scratch[last_group + 0] = groups
    for c in range(used_cores):
        args.output[c * 8] = 1
        start = args.scratch[first_group + c]
        end = args.scratch[last_group + c]
        if start < groups:
            args.output[c * 8 + 1] = _query_group_field(args, start, total_q, 6)
            m = _query_group_field(args, start, total_q, GROUP_QUERY_OFFSET_FIELD)
            m = m // (4 if args.cu[args.batch] < args.workers else 8)
            args.output[c * 8 + 2] = m
            args.output[c * 8 + 3] = args.scratch[first_tile + c]
        if end < groups:
            args.output[c * 8 + 4] = _query_group_field(args, end, total_q, 6)
            m = _query_group_field(args, end, total_q, GROUP_QUERY_OFFSET_FIELD)
            m = m // (4 if args.cu[args.batch] < args.workers else 8)
            args.output[c * 8 + 5] = m
            args.output[c * 8 + 6] = args.scratch[last_tile + c]
        else:
            args.output[c * 8 + 4] = args.batch
    fd_group = worker_scratch_base + 6 * workers
    fd_parts = worker_scratch_base + 7 * workers
    fd_base = worker_scratch_base + 8 * workers
    fd_rows = worker_scratch_base + 9 * workers
    fd_first = worker_scratch_base + 10 * workers
    fd_num = 0
    workspace = 0
    total_fd_load = 0
    c = 0
    while c < used_cores - 1:
        if args.scratch[last_tile + c] > 0:
            group = args.scratch[last_group + c]
            first = c
            end = c + 1
            while (
                end < used_cores - 1
                and args.scratch[last_group + end] == group
                and (args.scratch[last_tile + end] > 0)
            ):
                end += 1
            parts = end - first + 1
            args.scratch[fd_group + fd_num] = group
            args.scratch[fd_first + fd_num] = first
            args.scratch[fd_parts + fd_num] = parts
            args.scratch[fd_base + fd_num] = workspace
            args.scratch[fd_rows + fd_num] = _query_group_field(args, group, total_q, 2)
            total_fd_load += parts * args.scratch[fd_rows + fd_num]
            workspace += parts
            fd_num += 1
            c = end
        else:
            c += 1
    for owner in range(used_cores):
        cursor = workspace
        for f in range(fd_num):
            if args.scratch[first_group + owner] <= args.scratch[fd_group + f]:
                cursor = args.scratch[fd_base + f]
                if args.scratch[first_group + owner] == args.scratch[fd_group + f]:
                    for previous in range(owner):
                        if (
                            args.scratch[last_group + previous]
                            == args.scratch[fd_group + f]
                            and args.scratch[last_tile + previous] > 0
                        ):
                            cursor += 1
                break
        args.output[owner * METADATA_FIELDS + LI_WORKSPACE_OFFSET_FIELD] = cursor
    vectors = workers * 2
    average = (total_fd_load + vectors - 1) // vectors
    spare = vectors - fd_num
    vector = 0
    for f in range(fd_num):
        count = 1
        row_chunk = args.scratch[fd_rows + f]
        if spare > 0:
            count = max(
                1, args.scratch[fd_parts + f] * args.scratch[fd_rows + f] // average
            )
            row_chunk = (args.scratch[fd_rows + f] + count - 1) // count
            count = (args.scratch[fd_rows + f] + row_chunk - 1) // row_chunk
            count = min(count, spare + 1)
        group = args.scratch[fd_group + f]
        m = _query_group_field(args, group, total_q, GROUP_QUERY_OFFSET_FIELD)
        m = m // (4 if args.cu[args.batch] < args.workers else 8)
        first_core = args.scratch[fd_first + f]
        parts = args.scratch[fd_parts + f]
        unpadded = 0
        if args.topk % 16 == 0:
            batch_idx = _query_group_field(args, group, total_q, 6)
            qoff = _query_group_field(args, group, total_q, GROUP_QUERY_OFFSET_FIELD)
            used_q = args.cu[batch_idx + 1] - args.cu[batch_idx]
            if args.has_q != 0:
                used_q = args.used_q[batch_idx]
            # 本组首个有效Q的可见长度最小，精确判断是否真的存在短候选片段。
            visible = args.used_k[batch_idx]
            if args.mask == 3:
                if args.enable_dcp != 0:
                    causal = max(0, args.causal_end[batch_idx] - used_q + qoff + 1)
                    cycle = args.cp_world * args.cp_stride
                    owned = causal // cycle * args.cp_stride + min(
                        args.cp_stride,
                        max(0, causal % cycle - args.cp_rank * args.cp_stride),
                    )
                    visible = min(visible, owned)
                else:
                    visible = max(0, visible - used_q + qoff + 1)
            n = _query_group_field(args, group, total_q, 8)
            for owner in range(first_core, first_core + parts):
                part_begin = 0
                part_end = n
                if args.scratch[first_group + owner] == group:
                    part_begin = args.scratch[first_tile + owner]
                if args.scratch[last_group + owner] == group:
                    part_end = args.scratch[last_tile + owner]
                candidates = max(
                    0,
                    min(visible, part_end * S2_TILE_TOKENS)
                    - part_begin * S2_TILE_TOKENS,
                )
                if candidates < args.topk:
                    unpadded = 1
            if unpadded != 0:
                for owner in range(first_core, first_core + parts):
                    flag = LI_UNPADDED_TAIL
                    if args.scratch[first_group + owner] == group:
                        flag = LI_UNPADDED_HEAD
                    args.output[owner * METADATA_FIELDS] |= flag
        for v in range(count):
            dst = LD_RECORD_START * METADATA_FIELDS + vector * METADATA_FIELDS
            args.output[dst] = 1 | (LD_UNPADDED if unpadded != 0 else 0)
            args.output[dst + LD_FIRST_CORE_FIELD] = first_core + 1
            args.output[dst + 1] = _query_group_field(args, group, total_q, 6)
            args.output[dst + 2] = m
            args.output[dst + 3] = args.scratch[fd_base + f]
            args.output[dst + 4] = args.scratch[fd_parts + f]
            args.output[dst + 5] = v * row_chunk
            rows = row_chunk
            if v == count - 1:
                rows = args.scratch[fd_rows + f] - v * row_chunk
            args.output[dst + 6] = rows
            vector += 1
        spare -= count - 1
    return 0


@lru_cache(None)
def compiled_metadata():
    from pathlib import Path
    from cannbotdsl.aicpu.toolchain import CompiledAicpuKernel, compile_aicpu_kernel

    binary = Path(__file__).parent / "_aicpu" / "metadata_kernel.so"
    if binary.is_file():
        return (
            None,
            CompiledAicpuKernel(
                str(binary),
                metadata_kernel.spec,
                name="metadata_kernel",
                launch_mode="interface",
            ),
        )
    directory = tempfile.TemporaryDirectory(prefix="qli_metadata_aicpu_")
    return (
        directory,
        compile_aicpu_kernel(
            metadata_kernel, workdir=directory.name, launch_mode="interface"
        ),
    )


def choose_splits(topk):
    return max(1, min(8, 16384 // topk))


def quant_lightning_indexer_metadata(
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    causal_seqlens_kv_global=None,
    *,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_k=-1,
    num_heads_q=32,
    num_heads_k=1,
    head_dim=128,
    topk,
    mask_mode=0,
    layout_q="TND",
    layout_k="PA_BBND",
    cmp_ratio=1,
    enable_dcp=False,
    cp_world=1,
    cp_rank=0,
    cp_kv_cache_interleave_size=1,
):
    """生成独立 Kimi LI/LD metadata；cu、L、C 内容直接由 AICPU 消费。"""

    for name, value in (
        ("cu_seqlens_k", cu_seqlens_k),
        ("cmp_residual_k", cmp_residual_k),
    ):
        if value is not None and (
            not isinstance(value, torch.Tensor) or value.numel() != 0
        ):
            raise ValueError(f"{name} only supports None or an empty tensor")
    if type(cmp_ratio) is not int or cmp_ratio != 1:
        raise ValueError("Kimi QLI only supports cmp_ratio=1 (no compression)")

    if (
        layout_q != "TND"
        or layout_k != "PA_BBND"
        or (num_heads_q, num_heads_k, head_dim) != (32, 1, 128)
    ):
        raise ValueError("Kimi metadata requires TND / PA_BBND, N1=32,N2=1,D=128")
    if mask_mode not in (0, 3) or not 1 <= topk <= 8192:
        raise ValueError("Invalid topk or mask mode")
    if seqused_q is not None and seqused_q.numel() == 0:
        seqused_q = None
    if cu_seqlens_q is None or seqused_k is None:
        raise ValueError("cu_seqlens_q and seqused_k required")
    if (
        any(
            (
                type(x) is not int
                for x in (cp_world, cp_rank, cp_kv_cache_interleave_size)
            )
        )
        or cp_world < 1
        or (not 0 <= cp_rank < cp_world)
        or (cp_kv_cache_interleave_size < 1)
        or (cp_world * cp_kv_cache_interleave_size > (1 << 63) - 1)
    ):
        raise ValueError("Invalid CP attributes")
    batch = cu_seqlens_q.numel() - 1
    if batch < 1 or (batch_size is not None and batch_size != batch):
        raise ValueError("Invalid batch size")
    causal = causal_seqlens_kv_global if enable_dcp and mask_mode == 3 else None
    if enable_dcp and mask_mode == 3 and (causal is None):
        raise ValueError("CP causal mask requires global causal ends")
    for name, tensor, shape in [
        ("cu_seqlens_q", cu_seqlens_q, (batch + 1,)),
        ("seqused_q", seqused_q, (batch,)),
        ("seqused_k", seqused_k, (batch,)),
        ("causal_seqlens_kv_global", causal, (batch,)),
    ]:
        if tensor is not None and (
            tensor.dtype != torch.int32
            or tuple(tensor.shape) != shape
            or tensor.device != cu_seqlens_q.device
            or (tensor.device.type != "npu")
            or (not tensor.is_contiguous())
        ):
            raise ValueError(f"{name} must be contiguous int32 {shape} on one NPU")
    if max_seqlen_q < -1 or max_seqlen_k < -1:
        raise ValueError("Invalid maximum sequence length")
    device = cu_seqlens_q.device
    stream = torch.npu.current_stream(device.index)
    workers = int(get_platform_info(stream=stream).cube_core_num)
    if not 1 <= workers <= LD_RECORD_START:
        raise RuntimeError("Cube worker count exceeds metadata ABI")
    output = torch.empty((METADATA_ELEMENTS,), dtype=torch.int32, device=device)
    scratch = torch.empty(
        (batch + 1 + GROUP_CACHE_FIELDS + WORKER_SCRATCH_FIELDS * workers,),
        dtype=torch.int64,
        device=device,
    )
    _, compiled = compiled_metadata()
    compiled.launch(
        current_raw_stream(device.index),
        cu=cu_seqlens_q.data_ptr(),
        used_q=0 if seqused_q is None else seqused_q.data_ptr(),
        has_q=int(seqused_q is not None),
        used_k=seqused_k.data_ptr(),
        causal_end=0 if causal is None else causal.data_ptr(),
        output=output.data_ptr(),
        scratch=scratch.data_ptr(),
        mask=mask_mode,
        capacity=max(0, max_seqlen_k),
        total_q=-1,
        batch=batch,
        workers=workers,
        query_rows=8,
        heads=32,
        topk=int(topk),
        ld=1,
        enable_dcp=int(enable_dcp),
        cp_world=cp_world,
        cp_rank=cp_rank,
        cp_stride=cp_kv_cache_interleave_size,
    )
    scratch.record_stream(stream)
    for tensor in (cu_seqlens_q, seqused_q, seqused_k, causal):
        if tensor is not None:
            tensor.record_stream(stream)
    return output
