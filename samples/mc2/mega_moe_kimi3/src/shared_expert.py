# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You may not use this file except in
# compliance with the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS,
# WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT
# LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
# PURPOSE. See LICENSE in the root of the software repository for the full text.

"""Shared-expert stages for MegaMoE."""

from src.api082_compat import Buffer, Channel, channel_rewind, make_copy_engine, matmul, mem_copy, reinterpret

from dataclasses import dataclass, replace

from cannbotdsl import CmpOp, StructRef, const_expr, dtypes, get_mem_size, host, jit, kernel, range_constexpr, range as dsl_range, vf
from cannbotdsl.ops import reg as rr, scalar
from cannbotdsl.ops.arch import get_block_idx, get_subblock_dim, get_subblock_id, is_aic
from cannbotdsl import CArray, datastruct


from cannbotdsl.ops.sync import PIPE, cube_sync_block_arrive, cube_sync_block_wait, dci, dcci_entire_out, global_sync_all, vec_busy_wait, vec_sync_all, vec_sync_block_arrive, vec_sync_block_wait, vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import MemLoc, Tensor, make_layout, make_pointer, make_tensor
from src.api082_compat import tile_view, row_copy_source
from cannbotdsl.types._numeric import Int32, Int64

from src.ep_comm import acquire_generation, fill_u8, gm_i32
from src.mega_moe_tiling import AUTO_BLOCK_DIM, MatmulV3Plan, align_up, plan_matmul_v3, platform_hardware, resolve_block_dim
from src.quantization import _situ_row


@datastruct(c_name="MegaMoeTpContextABI")
class CommContext:
    """Existing TP carrier ABI, expressed with the public082 struct schema."""
    rankId: dtypes.int32
    rankSize: dtypes.int32
    channelHandles: CArray[dtypes.int64, 64]
    commBufferAddrs: CArray[dtypes.int64, 64]


def _tp_window(ctx, rank, shape, dtype, heap_base):
    """Address an existing registered window; does not register or allocate it."""
    address = ctx.commBufferAddrs[Int64(rank)] + Int64(heap_base)
    return make_tensor(make_pointer(dtype, address, MemLoc.GM), make_layout(shape))

# Alignment and cache-line constants.
_ALIGN_BYTES = 512
_CACHE_LINE_BYTES = 64
_CACHE_LINE_I32 = _CACHE_LINE_BYTES // 4
_COPY_ELEMENTS = 256

# AllGather barrier handshake constants.
_AG_COPY_READY_EVENT = 6
_AG_UB_REUSE_EVENT = 7
_AG_BARRIER_BLOCK_FLAG = 9

# Vector and matmul tiling constants.
_VF_ELEMENTS = 64
_MM_TILE_MAX = 256
_MM_ALIGN = 16
_MM_BASE_K_CANDIDATES = (128, 64, 32)
_MM_K_L1_MAX = 256
_MM_B_L1_DEPTH = 2
_MM_L0_DEPTH = 2
_MM_TRANSFER_HALF_BYTES = 32 * 1024

# L0/L1 buffer budgets (bytes).
_L1_BYTES = 512 * 1024
_L0A_BYTES = 64 * 1024
_L0B_BYTES = 64 * 1024
_L0C_BYTES = 256 * 1024
_MM_L1_BYTES = 496 * 1024
_L1_SINGLE_TRANSFER_BYTES = 48 * 1024
_L1_ROTATION_STAGES = 4

# Final-add tile constants.
_FINAL_ADD_CHANNELS = 3
_FINAL_ADD_CHANNEL_DEPTH = 2
_FINAL_ADD_ELEMENT_BYTES = 2
_FINAL_ADD_RETAINED_BYTES = 2 * 1024

# Reduce-scatter constants.
_REDUCE_SCATTER_TILE_ELEMENTS = 896
_REDUCE_SCATTER_BARRIER_FLAG_IDS = (13, 14, 15)
_SHARED_A_CHUNKS = 4

# Memory/register reservation.
_MIN_SELF_REGISTERED_BYTES = 2 * 1024 * 1024

# Shared protocol timeout codes (for diagnostics).
SHARED_PROTOCOL_FATAL = 3
SHARED_AG_READY_TIMEOUT = 31
SHARED_AG_CONSUMED_TIMEOUT = 32
SHARED_AG_PUBLISH_TIMEOUT = 33
SHARED_AG_PULL_TIMEOUT = 34
SHARED_RS_READY_TIMEOUT = 81
SHARED_RS_CONSUMED_TIMEOUT = 82

_SHARED_WAIT_ATTEMPTS = 4194304


@jit
def _reduce_scatter_aiv_grid_sync(barrier_flag_ids):
    """只同步所有 AIV，使 AIC 可以同时执行 latent_up。"""
    flag_id = (_REDUCE_SCATTER_BARRIER_FLAG_IDS[1] if barrier_flag_ids is None else barrier_flag_ids[1])
    # 先排空各 AIV 的搬运/计算再跨核汇合：MTE3 写完输出前不得发布 CONSUMED，否则远端可能提前复用输入窗口。
    vec_sync_all()
    vec_sync_block_arrive(PIPE.MTE3, flag_id, mode=0)
    vec_sync_block_wait(PIPE.S, flag_id, mode=0)


@dataclass(frozen=True)
class _MmPlan:
    """One dense GMM's tiling, derived the way MatMulV3 derives its own."""
    tile_m: int
    tile_n: int
    tile_k: int
    k_l1: int
    a_resident: bool
    l0c_depth: int
    m_tiles: int
    n_tiles: int

    @property
    def tasks(self) -> int:
        return self.m_tiles * self.n_tiles


def _align_tile(value: int) -> int:
    return (value + _MM_ALIGN - 1) // _MM_ALIGN * _MM_ALIGN


def _mm_m_tiles(rows: int):
    """Candidate (tile_m, m_tiles), by MatMulV3's align16(ceil(M/blocks))."""
    ceiling = min(_MM_TILE_MAX, max(_MM_ALIGN, rows // _MM_ALIGN * _MM_ALIGN))
    seen = set()
    for blocks in range(1, (rows + _MM_ALIGN - 1) // _MM_ALIGN + 1):
        tile_m = min(_align_tile(-(-rows // blocks)), ceiling)
        if tile_m in seen:
            continue
        seen.add(tile_m)
        yield (tile_m, -(-rows // tile_m))


def _mm_n_tiles(cols: int):
    """Candidate (tile_n, n_tiles)."""
    for tile_n in range(_MM_ALIGN, min(cols, _MM_TILE_MAX) + 1, _MM_ALIGN):
        if cols % tile_n == 0:
            yield (tile_n, cols // tile_n)


def _mm_base_k(tile_m: int, tile_n: int, reduction: int):
    """Widest baseK the L0 operand buffers admit for a fixed output tile."""
    for tile_k in _MM_BASE_K_CANDIDATES:
        if reduction % tile_k:
            continue
        if _MM_L0_DEPTH * tile_m * tile_k * 2 > _L0A_BYTES:
            continue
        if _MM_L0_DEPTH * tile_n * tile_k * 2 > _L0B_BYTES:
            continue
        return tile_k
    return None


def _mm_l1_fit(tile_m: int, tile_n: int, tile_k: int, reduction: int, a_resident: bool):
    """Widest B L1 K window that fits beside A, or None if nothing does."""
    a_bytes = tile_m * (reduction if a_resident else tile_k) * 2
    budget = _MM_L1_BYTES - a_bytes - _MM_L0_DEPTH * tile_m * tile_k * 2
    window = None
    for steps in range(_MM_K_L1_MAX // tile_k, 0, -1):
        candidate = steps * tile_k
        if reduction % candidate:
            continue
        if _MM_B_L1_DEPTH * tile_n * candidate * 2 <= budget:
            window = candidate
            break
    return (window, a_bytes)


def _mm_cost(rows: int, cols: int, reduction: int, block_dim: int, plan: _MmPlan) -> float:
    """Per-cube GM->L1 cost: bytes, discounted by how big each transfer is."""
    weight_bytes = plan.m_tiles * cols * reduction * 2
    if plan.a_resident:
        a_bytes = rows * reduction * 2
    else:
        a_bytes = plan.tasks * plan.tile_m * reduction * 2
    transfer_bytes = plan.tile_n * plan.k_l1 * 2
    granularity = 1.0 + _MM_TRANSFER_HALF_BYTES / transfer_bytes
    live_rows = rows / (plan.m_tiles * plan.tile_m)
    rounds = -(-plan.tasks // block_dim)
    return (weight_bytes + a_bytes) * granularity * rounds / plan.tasks / live_rows


def _al1_full_load_rotation(plan: MatmulV3Plan, l1_bytes: int) -> MatmulV3Plan:
    """Port of MatmulV3 arch35 ASWT ``DoAL1FullLoad`` B-window policy."""
    if not plan.a_resident:
        return plan
    reduction = plan.a_k_l1
    a_bytes = plan.tile_m * reduction * 2
    stage_bytes = plan.tile_m * plan.tile_k * 2
    for steps in range(1, 5):
        k_l1 = steps * plan.tile_k
        if k_l1 > reduction or reduction % k_l1:
            continue
        slot = plan.tile_n * k_l1 * 2
        if slot < _L1_SINGLE_TRANSFER_BYTES:
            continue
        if k_l1 % (256 // 2):
            continue
        rotation = _L1_ROTATION_STAGES * slot
        if rotation + a_bytes + _L1_ROTATION_STAGES * stage_bytes > l1_bytes:
            return plan
        return replace(plan, k_l1=k_l1, l1_depth=_L1_ROTATION_STAGES)
    return plan


def shared_dense_plan(rows: int, cols: int, reduction: int, block_dim: int, *, hardware=None) -> MatmulV3Plan:
    """Tile a BF16 dense GMM using the shared MatmulV3 planner."""
    hw = platform_hardware() if hardware is None else hardware
    plan = plan_matmul_v3(
        rows, cols, reduction, block_dim, dtype_bytes=2, accum_bytes=4,
        hardware=hw, l0_depth=_MM_L0_DEPTH, l1_depth=_MM_B_L1_DEPTH,
        extra_a_buffer_depth=1, require_n_divisor=cols != 6144)
    return _al1_full_load_rotation(plan, hw.l1_bytes)


def shared_dense_output_tiles(rows: int, cols: int, block_dim: int, reduction: int) -> int:
    """Output tile count for a dense GMM, matching the device tiling."""
    return shared_dense_plan(rows, cols, reduction, block_dim).tasks


def _reduce_scatter_tile_elements(hidden: int) -> int:
    """Largest <= 3584 64-lane tile that divides one output row."""
    upper = min(hidden, _REDUCE_SCATTER_TILE_ELEMENTS)
    return next(tile for tile in range(upper - upper % _VF_ELEMENTS, 0, -_VF_ELEMENTS) if hidden % tile == 0)


def _final_add_tile_elements(tokens: int, hidden: int, block_dim: int, ub_size: int | None = None) -> int:
    """Choose the largest balanced final-add tile that fits the AIV UB."""
    if tokens <= 0 or hidden <= 0 or block_dim <= 0:
        raise ValueError('final-add shape and block_dim must be positive')
    if hidden % _VF_ELEMENTS:
        raise ValueError('final-add hidden must be vector-lane aligned')
    ub_size = get_mem_size('ub') if ub_size is None else ub_size
    bytes_per_tile_element = (_FINAL_ADD_CHANNELS * _FINAL_ADD_CHANNEL_DEPTH * _FINAL_ADD_ELEMENT_BYTES)
    available_bytes = ub_size - _FINAL_ADD_RETAINED_BYTES
    max_tile_vectors = available_bytes // bytes_per_tile_element // _VF_ELEMENTS
    if max_tile_vectors < 1:
        raise ValueError('UB is too small for one final-add vector tile')
    vector_count = block_dim * 2
    min_tiles_per_row = max(1, (vector_count + tokens - 1) // tokens)
    row_vectors = hidden // _VF_ELEMENTS
    ub_tiles_per_row = (row_vectors + max_tile_vectors - 1) // max_tile_vectors
    first_tiles_per_row = max(min_tiles_per_row, ub_tiles_per_row)
    for tiles_per_row in range(first_tiles_per_row, row_vectors + 1):
        if row_vectors % tiles_per_row == 0:
            return hidden // tiles_per_row
    raise ValueError('cannot find an aligned final-add tile within UB capacity')


def active_all_gather_workers(workers, block_dim, protocol, *, tp_world_size=1):
    if workers != 0 or protocol != "barrier":
        raise ValueError("barrier protocol has no configurable AllGather workers")
    return 0


@dataclass(frozen=True)
class SharedExpertConfig:
    """Compile-time shape and execution contract for one dense-TP rank."""
    tokens: int = 32
    hidden: int = 7168
    intermediate_per_expert: int = 3072
    shared_experts: int = 2
    tp_world_size: int = 8
    block_dim: int = AUTO_BLOCK_DIM
    beta: float = 1.702
    linear_beta: float = 1.4
    high_precision: bool = False
    shared_sync_protocol: str = 'barrier'

    def __post_init__(self):
        # 标量参数已由 MegaMoeKimi3DslConfig 校验；此处解析核数，下游 tiling/步长/同步共用同一常驻网格。
        object.__setattr__(self, 'block_dim', resolve_block_dim(self.block_dim))
        if (self.shared_sync_protocol == 'barrier' and self.block_dim < self.tp_world_size):
            raise ValueError('barrier AllGather requires block_dim >= tp_world_size')
        if self.local_intermediate % 16:
            raise ValueError('local intermediate must be 16-aligned')
        if self.local_intermediate % 256:
            raise ValueError('local intermediate must be 256-aligned for SiTU')
        for (cols, reduction) in ((self.gate_up_width, self.hidden), (self.hidden, self.local_intermediate)):
            shared_dense_plan(self.gathered_tokens, cols, reduction, self.block_dim)

    @property
    def global_intermediate(self) -> int:
        return self.intermediate_per_expert * self.shared_experts

    @property
    def active_all_gather_workers(self) -> int:
        return 0

    @property
    def all_gather_chunks_per_peer(self) -> int:
        max_chunks = self.block_dim // self.tp_world_size
        return next(chunks for chunks in range(max_chunks, 0, -1) if self.hidden % chunks == 0)

    @property
    def local_intermediate(self) -> int:
        return self.global_intermediate // self.tp_world_size

    @property
    def gathered_tokens(self) -> int:
        return self.tokens * self.tp_world_size

    @property
    def gate_up_width(self) -> int:
        return 2 * self.local_intermediate

    @classmethod
    def reduced(cls):
        return cls(tokens=32, hidden=256, intermediate_per_expert=128, shared_experts=2, tp_world_size=1, block_dim=1)

    @classmethod
    def target_2p(cls, *, shared_sync_protocol='barrier'):
        """Full Kimi K3 shapes sharded across the available two-rank TP group."""
        return cls(tp_world_size=2, shared_sync_protocol=shared_sync_protocol)


@dataclass(frozen=True)
class SharedExpertWindowLayout:
    """Per-rank symmetric window used by the two in-kernel collectives."""
    config: SharedExpertConfig

    @staticmethod
    def required_bytes_for(tokens: int, hidden: int, tp_world_size: int) -> int:
        """Exact protocol-window size independent of compute tile legality."""
        control_lines = 2 * tp_world_size + 2
        control_bytes = align_up(control_lines * _CACHE_LINE_BYTES, _ALIGN_BYTES)
        input_bytes = tokens * hidden * 2
        partial_offset = align_up(control_bytes + input_bytes, _ALIGN_BYTES)
        partial_bytes = tokens * tp_world_size * hidden * 2
        return align_up(partial_offset + 2 * partial_bytes, _ALIGN_BYTES)

    @property
    def control_lines(self) -> int:
        return 2 * self.config.tp_world_size + 2

    @property
    def control_bytes(self) -> int:
        return align_up(self.control_lines * _CACHE_LINE_BYTES, _ALIGN_BYTES)

    @property
    def input_offset(self) -> int:
        return self.control_bytes

    @property
    def input_bytes(self) -> int:
        return self.config.tokens * self.config.hidden * 2

    @property
    def partial_offset(self) -> int:
        return align_up(self.input_offset + self.input_bytes, _ALIGN_BYTES)

    @property
    def partial_bytes(self) -> int:
        return self.config.gathered_tokens * self.config.hidden * 2

    @property
    def all_gather_receive_offset(self) -> int:
        # Distinct from RS partial: next AG may overlap a slow peer's prior RS read.
        return align_up(self.partial_offset + self.partial_bytes, _ALIGN_BYTES)

    @property
    def required_bytes(self) -> int:
        return self.required_bytes_for(self.config.tokens, self.config.hidden, self.config.tp_world_size)

    @property
    def all_gather_ready_line(self) -> int:
        return 0

    def all_gather_consumed_line(self, source_rank: int) -> int:
        return 1 + source_rank

    @property
    def reduce_scatter_ready_line(self) -> int:
        return 1 + self.config.tp_world_size

    def reduce_scatter_consumed_line(self, source_rank: int) -> int:
        return 2 + self.config.tp_world_size + source_rank


def make_shared_expert_comm_engine(config: SharedExpertConfig, *, tail_guard_bytes: int = 0):
    """Build the UBMEM engine required by the shared TP window."""
    if (isinstance(tail_guard_bytes, bool) or tail_guard_bytes < 0 or tail_guard_bytes % _ALIGN_BYTES):
        raise ValueError('tail_guard_bytes must be a non-negative 512B multiple')
    # Keep the real legacy provider constructor lazy. The082 AOT path only
    # consumes its registered raw carrier; it does not invent a provider.
    from cannbotdsl.ops.distributed import CommEngine
    return CommEngine(
        protocol=CommEngine.Protocol.UBMEM,
        buffer_source=CommEngine.BufferSource.SELF_REGISTERED,
        buffer_size=max(SharedExpertWindowLayout(config).required_bytes + tail_guard_bytes, _MIN_SELF_REGISTERED_BYTES))


def _gm_tensor(address, dtype, shape):
    return make_tensor(make_pointer(dtype, address, MemLoc.GM), make_layout(shape))


def _window_flags(base, layout: SharedExpertWindowLayout):
    return _gm_tensor(base, dtypes.int32, (layout.control_lines * _CACHE_LINE_I32,))


def _window_input(base, layout: SharedExpertWindowLayout):
    cfg = layout.config
    return _gm_tensor(base + layout.input_offset, dtypes.bfloat16, (cfg.tokens, cfg.hidden))


def _window_partial(base, layout: SharedExpertWindowLayout):
    cfg = layout.config
    return _gm_tensor(base + layout.partial_offset, dtypes.bfloat16, (cfg.gathered_tokens, cfg.hidden))


@jit
def _copy_rows_chunked(dst: Tensor, src: Tensor, *, rows: int, cols: int):
    staging = Channel(MemLoc.UB, (1, _COPY_ELEMENTS), dtypes.bfloat16, depth=2)
    for row in dsl_range(rows):
        for chunk in dsl_range(cols // _COPY_ELEMENTS):
            mem_copy(staging.produce(), tile_view(src, (1, _COPY_ELEMENTS), (row, chunk)))
            mem_copy(tile_view(dst, (1, _COPY_ELEMENTS), (row, chunk)), staging.consume())


@jit
def _zero_rows_chunked(dst: Tensor, *, rows: int, cols: int):
    staging_u8 = Channel(MemLoc.UB, (_COPY_ELEMENTS * 2,), dtypes.uint8, depth=2)
    write_slot = staging_u8.produce()
    fill_u8(write_slot, _COPY_ELEMENTS * 2, 0)
    ready_slot = reinterpret(staging_u8.consume(), dtypes.bfloat16, shape=(_COPY_ELEMENTS,))
    for row in dsl_range(rows):
        for chunk in dsl_range(cols // _COPY_ELEMENTS):
            mem_copy(tile_view(dst, (1, _COPY_ELEMENTS), (row, chunk)), row_copy_source(ready_slot, _COPY_ELEMENTS))


def _all_gather_barrier_chunk_cols(*, rows: int, cols: int, workers: int) -> int:
    """Trace-time chunk selection of the barrier AllGather."""
    align = 16
    max_cols = min(cols, (248 * 1024 // 2) // (rows * 2))
    max_cols = max(align, max_cols // align * align)
    target = max(align, align_up(-(-cols // workers), align))
    candidates = [value for value in range(align, max_cols + 1, align) if cols % value == 0]
    if not candidates:
        raise ValueError("hidden has no 32-byte-aligned divisor that fits the UB tile")
    return min(candidates, key=lambda value: (abs(value - target), -value))


@jit
def _stage_shared_all_gather_barrier(ctx, hidden: Tensor, gathered: Tensor, *, config: SharedExpertConfig, layout: SharedExpertWindowLayout, sequence, error: Tensor = None,):
    """Reference ``all_gather.py`` X-only UBMEM AllGather as an inline stage."""
    rows = config.tokens
    cols = config.hidden
    rank_size = config.tp_world_size
    workers = config.block_dim * 2
    worker = get_block_idx() * 2 + get_subblock_id()
    chunk_cols = _all_gather_barrier_chunk_cols(rows=rows, cols=cols, workers=workers)
    chunk_count = cols // chunk_cols
    x_window = _tp_window(ctx, ctx.rankId, (rows, cols), dtypes.bfloat16, layout.input_offset)
    staging = Channel(MemLoc.UB, (rows, chunk_cols), dtypes.bfloat16, depth=2)
    my_rank = dtypes.int64(ctx.rankId)
    local_base = ctx.commBufferAddrs[ctx.rankId]
    for chunk in dsl_range(worker, chunk_count, workers):
        mem_copy(staging.produce(), tile_view(hidden, (rows, chunk_cols), (0, chunk)))
        staged = staging.consume()
        mem_copy(tile_view(x_window, (rows, chunk_cols), (0, chunk)), staged)
        mem_copy(tile_view(gathered, (rows, chunk_cols), (my_rank, chunk)), staged)
    # 本地分片须在发布 epoch 前全部落窗；第二次握手在所有 rank 到齐后放行 worker。
    vec_sync_block_arrive(PIPE.MTE3, _AG_BARRIER_BLOCK_FLAG, mode=0)
    vec_sync_block_wait(PIPE.S, _AG_BARRIER_BLOCK_FLAG, mode=0)
    if get_block_idx() == 0:
        for peer in dsl_range(rank_size):
            address = ctx.commBufferAddrs[peer] + my_rank * 32
            scalar.vec_store_bypass(gm_i32(address, 8).ptr(0), sequence)
        for peer in dsl_range(rank_size):
            acquired = acquire_generation(gm_i32(local_base + Int64(peer) * 32, 8).ptr(0), sequence, _SHARED_WAIT_ATTEMPTS, cmp=CmpOp.GE)
            if not acquired:
                if error is not None:
                    # The returned acquire result must reach a GM side effect;
                    # otherwise the frontend can erase the READY polling loop.
                    scalar.vec_store_bypass(error.ptr(1), Int32(SHARED_AG_READY_TIMEOUT))
                    scalar.vec_store_bypass(error.ptr(2), Int32(peer))
                    scalar.vec_store_bypass(error.ptr(3), sequence)
                    scalar.vec_store_bypass(error.ptr(0), Int32(SHARED_PROTOCOL_FATAL))
    vec_sync_block_arrive(PIPE.MTE3, _AG_BARRIER_BLOCK_FLAG, mode=0)
    vec_sync_block_wait(PIPE.S, _AG_BARRIER_BLOCK_FLAG, mode=0)
    for task in dsl_range(worker, rank_size * chunk_count, workers):
        source = task // chunk_count
        chunk = task % chunk_count
        if source != ctx.rankId:
            mem_copy(staging.produce(), tile_view(_tp_window(ctx, source, (rows, cols), dtypes.bfloat16, layout.input_offset), (rows, chunk_cols), (0, chunk)))
            mem_copy(tile_view(gathered, (rows, chunk_cols), (source, chunk)), staging.consume())


@jit
def stage_shared_all_gather(
    ctx, hidden: Tensor, gathered: Tensor, *, config: SharedExpertConfig,
    layout: SharedExpertWindowLayout, sequence, synchronize: bool = True,
    barrier_flag_ids=None, error: Tensor = None,
):
    """Barrier-only TP AllGather over the symmetric UBMEM window."""
    _stage_shared_all_gather_barrier(ctx, hidden, gathered, config=config, layout=layout, sequence=sequence, error=error)
    if synchronize:
        global_sync_all(flag_ids=barrier_flag_ids)


@jit
def _ag_report_timeout(error: Tensor, stage, owner, sequence):
    """Observable fatal state; normal success path performs no error stores."""
    if scalar.load_bypass(error.ptr(0)) == 0:
        scalar.vec_store_bypass(error.ptr(1), stage)
        scalar.vec_store_bypass(error.ptr(2), owner)
        scalar.vec_store_bypass(error.ptr(3), sequence)
        scalar.vec_store_bypass(error.ptr(0), Int32(SHARED_PROTOCOL_FATAL))


def shared_all_gather_receive(ctx, layout: SharedExpertWindowLayout):
    cfg = layout.config
    return _tp_window(ctx, ctx.rankId, (cfg.gathered_tokens, cfg.hidden),
                      dtypes.bfloat16, layout.all_gather_receive_offset)


@jit
def stage_shared_all_gather_aiv0(
    ctx, hidden: Tensor, gathered: Tensor, *, config: SharedExpertConfig,
    layout: SharedExpertWindowLayout, sequence,
    input_done: Tensor, remote_acquired: Tensor, error: Tensor,
    destination_done: Tensor,
):
    """Send disjoint column chunks directly to each TP peer.

    A destination owner publishes TP READY after all its chunk writes retire.
    Every AIV0 waits for the receive quorum, including any worker without a chunk.
    """
    if get_subblock_dim() == 2 and get_subblock_id() == 0:
        rows, cols, rank_size = config.tokens, config.hidden, config.tp_world_size
        workers = config.block_dim
        groups = config.all_gather_chunks_per_peer
        chunk_cols = cols // groups
        worker = get_block_idx()
        local_base = ctx.commBufferAddrs[ctx.rankId]
        sends_chunk = True
        if const_expr(groups * rank_size < workers):
            sends_chunk = worker < groups * rank_size
        if sends_chunk:
            destination = worker // groups
            chunk = worker % groups
            my_rank = dtypes.int64(ctx.rankId)
            receiving = _tp_window(ctx, destination, (config.gathered_tokens, cols),
                                   dtypes.bfloat16, layout.all_gather_receive_offset)
            staging = Channel(MemLoc.UB, (rows, chunk_cols), dtypes.bfloat16, depth=1)
            mem_copy(staging.produce(), tile_view(hidden, (rows, chunk_cols), (0, chunk)))
            mem_copy(tile_view(receiving, (rows, chunk_cols), (my_rank, chunk)), staging.consume())
            vec_sync_notify(PIPE.MTE3, PIPE.S, _AG_COPY_READY_EVENT)
            vec_sync_wait(PIPE.MTE3, PIPE.S, _AG_COPY_READY_EVENT)
            scalar.atomic_add(destination_done.ptr(destination * _CACHE_LINE_I32), Int32(1))
            if chunk == 0:
                outgoing_ready = acquire_generation(
                    destination_done.ptr(destination * _CACHE_LINE_I32), Int32(groups),
                    _SHARED_WAIT_ATTEMPTS, cmp=CmpOp.GE)
                if outgoing_ready:
                    address = ctx.commBufferAddrs[destination] + my_rank * 32
                    scalar.vec_store_bypass(gm_i32(address, 8).ptr(0), sequence)
                else:
                    _ag_report_timeout(error, Int32(SHARED_AG_PUBLISH_TIMEOUT), Int32(destination), sequence)
        if worker == 0:
            all_remote_ready = Int32(1)
            for peer in dsl_range(rank_size):
                if all_remote_ready != 0:
                    acquired = acquire_generation(
                        gm_i32(local_base + Int64(peer) * 32, 8).ptr(0), sequence,
                        _SHARED_WAIT_ATTEMPTS, cmp=CmpOp.EQ)
                    if not acquired:
                        _ag_report_timeout(error, Int32(SHARED_AG_READY_TIMEOUT), Int32(peer), sequence)
                        all_remote_ready = Int32(0)
            scalar.vec_store_bypass(remote_acquired.ptr(1), Int32(1) - all_remote_ready)
            scalar.vec_store_bypass(remote_acquired.ptr(0), sequence)
        released = acquire_generation(remote_acquired.ptr(0), sequence,
            (rank_size + 2) * _SHARED_WAIT_ATTEMPTS, cmp=CmpOp.EQ)
        if released:
            if scalar.load_bypass(remote_acquired.ptr(1)) != 0:
                _ag_report_timeout(error, Int32(SHARED_AG_PULL_TIMEOUT), Int32(worker), sequence)
        else:
            _ag_report_timeout(error, Int32(SHARED_AG_PULL_TIMEOUT), Int32(worker), sequence)


class _SharedAChunking:
    """Trace-time constants for the chunked A-residency pipeline."""

    def __init__(self, a_chunks, a_window, wpchunk):
        self.a_chunks = a_chunks
        self.a_window = a_window
        self.wpchunk = wpchunk


def _shared_a_chunking(plan: MatmulV3Plan):
    """Chunked A residency for single-round resident plans, or None."""
    if not plan.a_resident or plan.tasks > plan.block_dim:
        return None
    reduction = plan.a_k_l1
    a_window = reduction // _SHARED_A_CHUNKS
    if (a_window < plan.k_l1 or reduction % _SHARED_A_CHUNKS or a_window % plan.k_l1):
        return None
    a_bytes = 2 * plan.tile_m * a_window * 2
    b_bytes = plan.l1_depth * plan.tile_n * plan.k_l1 * 2
    if a_bytes + b_bytes > _MM_L1_BYTES:
        return None
    return _SharedAChunking(_SHARED_A_CHUNKS, a_window, a_window // plan.k_l1)


@jit
def _shared_dense_chunk_windows(
    a_read, rhs, l1b, l0a, l0b, l0c_valid, n_tile, w_base, wpchunk,
    k_subtiles, valid_m, tile_m, tile_n, tile_k, k_l1, cols, reduction,
):
    """One run of ``wpchunk`` B windows from global window ``w_base``."""
    for w in dsl_range(wpchunk):
        k_window = w_base + w
        _shared_dense_copy_b(l1b.produce(), rhs, n_tile, k_window, cols=cols, reduction=reduction, tile_n=tile_n, k_l1=k_l1)
        l1b_read = l1b.consume()
        for k_sub in range_constexpr(k_subtiles):
            k_tile = k_window * k_subtiles + k_sub
            mem_copy(l0a.produce(), tile_view(a_read, (tile_m, tile_k), (0, w * k_subtiles + k_sub)))
            l0a_read = l0a.consume()
            mem_copy(l0b.produce(), tile_view(l1b_read, (tile_k, tile_n), (k_sub, 0)), transpose=True)
            l0b_read = l0b.consume()
            matmul(l0c_valid, reinterpret(l0a_read, shape=(valid_m, tile_k), stride=(tile_k, 1)), l0b_read, init=k_tile == 0)


@jit
def _shared_dense_matmul_chunked(
    lhs: Tensor, rhs: Tensor, output: Tensor, *, rows: int, cols: int,
    reduction: int, block_dim: int, task_begin: int, task_end, plan, chunking,
):
    """A-resident dense matmul with the chunked-A pipeline."""
    tile_m, tile_n, tile_k = plan.tile_m, plan.tile_n, plan.tile_k
    k_l1 = plan.k_l1
    k_subtiles = k_l1 // tile_k
    a_window = chunking.a_window
    wpchunk = chunking.wpchunk
    last = chunking.a_chunks - 1
    nd2nz = make_copy_engine(format_transform='nd2nz')
    l1a = Channel(MemLoc.L1, (tile_m, a_window), dtypes.bfloat16, depth=2)
    l1b = Channel(MemLoc.L1, (k_l1, tile_n), dtypes.bfloat16, depth=plan.l1_depth, data_format='nz')
    l0a = Channel(MemLoc.L0A, (tile_m, tile_k), dtypes.bfloat16, depth=plan.l0_depth, data_format='zn')
    l0b = Channel(MemLoc.L0B, (tile_n, tile_k), dtypes.bfloat16, depth=plan.l0_depth)
    l0c = Channel(MemLoc.L0C, (tile_m, tile_n), dtypes.float32, depth=plan.l0c_depth)
    fix = make_copy_engine()
    n_tiles = plan.n_tiles
    stop = plan.tasks if task_end is None else task_end
    for task in dsl_range(task_begin + get_block_idx(), stop, block_dim):
        m_tile = task // n_tiles
        n_tile = task % n_tiles
        valid_m = min(tile_m, rows - m_tile * tile_m)
        valid_n = min(tile_n, cols - n_tile * tile_n)
        s0 = l1a.produce()
        mem_copy(s0, tile_view(lhs, (tile_m, a_window), (0, 0)), engine=nd2nz)
        acc = l0c.produce()
        l0c_valid = reinterpret(acc, shape=(valid_m, valid_n), stride=(tile_n, 1))
        for chunk in dsl_range(last):
            a_read = l1a.consume()
            _shared_dense_chunk_windows(
                a_read, rhs, l1b, l0a, l0b, l0c_valid, n_tile,
                chunk * wpchunk, wpchunk, k_subtiles, valid_m, tile_m, tile_n,
                tile_k, k_l1, cols, reduction)
            s2 = l1a.produce()
            mem_copy(s2, tile_view(lhs, (tile_m, a_window), (0, chunk + 1)), engine=nd2nz)
        a_read = l1a.consume()
        _shared_dense_chunk_windows(
            a_read, rhs, l1b, l0a, l0b, l0c_valid, n_tile, last * wpchunk,
            wpchunk, k_subtiles, valid_m, tile_m, tile_n, tile_k, k_l1, cols,
            reduction)
        acc_read = l0c.consume()
        mem_copy(tile_view(output, (tile_m, tile_n), (m_tile, n_tile)), reinterpret(acc_read, shape=(valid_m, valid_n), stride=(tile_n, 1)), engine=fix)


def _shared_dense_matmul(
    lhs: Tensor, rhs: Tensor, output: Tensor, *, rows: int, cols: int,
    reduction: int, block_dim: int, task_begin=0, task_end=None,
    tile_plan=None,
):
    """BF16 ND x FRACTAL_NZ matmul over an output-tile task interval."""
    plan = (shared_dense_plan(rows, cols, reduction, block_dim) if tile_plan is None else tile_plan)
    chunking = _shared_a_chunking(plan)
    if chunking is not None:
        _shared_dense_matmul_chunked(
            lhs, rhs, output, rows=rows, cols=cols, reduction=reduction,
            block_dim=block_dim, task_begin=task_begin, task_end=task_end,
            plan=plan, chunking=chunking)
    else:
        _shared_dense_matmul_windows(
            lhs, rhs, output, rows=rows, cols=cols, reduction=reduction,
            block_dim=block_dim, task_begin=task_begin, task_end=task_end,
            plan=plan)


@jit
def _shared_dense_matmul_windows(
    lhs: Tensor, rhs: Tensor, output: Tensor, *, rows: int, cols: int,
    reduction: int, block_dim: int, task_begin: int, task_end, plan,
):
    (tile_m, tile_n, tile_k) = (plan.tile_m, plan.tile_n, plan.tile_k)
    (k_l1, a_resident) = (plan.k_l1, plan.a_resident)
    l1a_full = Buffer(MemLoc.L1, (tile_m, reduction if a_resident else tile_k), dtypes.bfloat16)
    k_subtiles = k_l1 // tile_k
    nd2nz = make_copy_engine(format_transform='nd2nz')
    if a_resident:
        mem_copy(l1a_full, tile_view(lhs, (tile_m, reduction), (0, 0)), engine=nd2nz)
    l1a = Channel(MemLoc.L1, (tile_m, tile_k if a_resident else k_l1), dtypes.bfloat16, depth=plan.l1_depth)
    l1b = Channel(MemLoc.L1, (k_l1, tile_n), dtypes.bfloat16, depth=plan.l1_depth, data_format='nz')
    l0a = Channel(MemLoc.L0A, (tile_m, tile_k), dtypes.bfloat16, depth=plan.l0_depth, data_format='zn')
    l0b = Channel(MemLoc.L0B, (tile_n, tile_k), dtypes.bfloat16, depth=plan.l0_depth)
    l0c = Channel(MemLoc.L0C, (tile_m, tile_n), dtypes.float32, depth=plan.l0c_depth)
    fix = make_copy_engine()
    n_tiles = plan.n_tiles
    tasks = plan.tasks
    stop = tasks if task_end is None else task_end
    for task in dsl_range(task_begin + get_block_idx(), stop, block_dim):
        m_tile = task // n_tiles
        n_tile = task % n_tiles
        valid_m = min(tile_m, rows - m_tile * tile_m)
        valid_n = min(tile_n, cols - n_tile * tile_n)
        acc = l0c.produce()
        l0c_valid = reinterpret(acc, shape=(valid_m, valid_n), stride=(tile_n, 1))
        for k_window in dsl_range(reduction // k_l1):
            l1a_slot = l1a.produce()
            if not a_resident:
                mem_copy(l1a_slot, tile_view(lhs, (tile_m, k_l1), (m_tile, k_window)), engine=nd2nz)
            l1a_read = l1a.consume()
            _shared_dense_copy_b(l1b.produce(), rhs, n_tile, k_window, cols=cols, reduction=reduction, tile_n=tile_n, k_l1=k_l1)
            l1b_read = l1b.consume()
            for k_sub in range_constexpr(k_subtiles):
                k_tile = k_window * k_subtiles + k_sub
                l0a_slot = l0a.produce()
                if a_resident:
                    mem_copy(l0a_slot, tile_view(l1a_full, (tile_m, tile_k), (0, k_tile)))
                else:
                    mem_copy(l0a_slot, tile_view(l1a_read, (tile_m, tile_k), (0, k_sub)))
                l0a_read = l0a.consume()
                mem_copy(l0b.produce(), tile_view(l1b_read, (tile_k, tile_n), (k_sub, 0)), transpose=True)
                l0b_read = l0b.consume()
                matmul(l0c_valid, reinterpret(l0a_read, shape=(valid_m, tile_k), stride=(tile_k, 1)), l0b_read, init=k_tile == 0)
        acc_read = l0c.consume()
        mem_copy(tile_view(output, (tile_m, tile_n), (m_tile, n_tile)), reinterpret(acc_read, shape=(valid_m, valid_n), stride=(tile_n, 1)), engine=fix)


@jit
def stage_shared_gate_up_tiles(gathered: Tensor, gate_up_weight: Tensor, gate_up: Tensor, *, config: SharedExpertConfig, task_begin, task_end,):
    """Run a bounded set of shared GMM1 output tiles without a grid fence."""
    _shared_dense_matmul(
        gathered, gate_up_weight, gate_up, rows=config.gathered_tokens,
        cols=config.gate_up_width, reduction=config.hidden,
        block_dim=config.block_dim, task_begin=task_begin, task_end=task_end)


@jit
def stage_shared_gate_up(
    gathered: Tensor, gate_up_weight: Tensor, gate_up: Tensor, *,
    config: SharedExpertConfig, synchronize: bool = True,
    barrier_flag_ids=None,
):
    tasks = shared_dense_output_tiles(config.gathered_tokens, config.gate_up_width, config.block_dim, config.hidden)
    stage_shared_gate_up_tiles(gathered, gate_up_weight, gate_up, config=config, task_begin=0, task_end=tasks)
    if synchronize:
        global_sync_all(flag_ids=barrier_flag_ids)


@jit
def stage_shared_situ_tiles(gate_up: Tensor, activated: Tensor, *, config: SharedExpertConfig, task_begin, task_end,):
    """Run a bounded set of row/chunk SwiGLU tasks without a grid fence."""
    chunk = 256
    gate = Channel(MemLoc.UB, (1, chunk), dtypes.bfloat16, depth=2)
    up = Channel(MemLoc.UB, (1, chunk), dtypes.bfloat16, depth=2)
    result = Channel(MemLoc.UB, (1, chunk), dtypes.bfloat16, depth=2)
    is_aiv = get_subblock_dim() == 2
    if is_aiv:
        vector_id = get_block_idx() * 2 + get_subblock_id()
        vector_count = config.block_dim * 2
        chunks = config.local_intermediate // chunk
        total = config.gathered_tokens * chunks
        for task in dsl_range(vector_id, total, vector_count):
            if task >= task_begin and task < task_end:
                row = task // chunks
                chunk_id = task % chunks
                mem_copy(gate.produce(), tile_view(gate_up, (1, chunk), (row, chunk_id)))
                mem_copy(up.produce(), tile_view(gate_up, (1, chunk), (row, config.local_intermediate // chunk + chunk_id)))
                _situ_row(result.produce(), gate.consume(), up.consume(), chunk, config.beta, config.linear_beta, config.high_precision)
                mem_copy(tile_view(activated, (1, chunk), (row, chunk_id)), result.consume())


@jit
def stage_shared_situ(gate_up: Tensor, activated: Tensor, *, config: SharedExpertConfig, synchronize: bool = True, barrier_flag_ids=None,):
    tasks = config.gathered_tokens * (config.local_intermediate // 256)
    stage_shared_situ_tiles(gate_up, activated, config=config, task_begin=0, task_end=tasks)
    if synchronize:
        global_sync_all(flag_ids=barrier_flag_ids)


@jit
def stage_shared_situ_aiv1(gate_up: Tensor, activated: Tensor, *, config: SharedExpertConfig):
    """Shared SiTU on32 AIV1 workers, leaving AIV0 free for expert weights."""
    if get_subblock_dim() == 2 and get_subblock_id() == 1:
        chunk = 256
        gate = Channel(MemLoc.UB, (1, chunk), dtypes.bfloat16, depth=2)
        up = Channel(MemLoc.UB, (1, chunk), dtypes.bfloat16, depth=2)
        result = Channel(MemLoc.UB, (1, chunk), dtypes.bfloat16, depth=2)
        chunks = config.local_intermediate // chunk
        total = config.gathered_tokens * chunks
        for task in dsl_range(get_block_idx(), total, config.block_dim):
            row = task // chunks
            chunk_id = task % chunks
            mem_copy(gate.produce(), tile_view(gate_up, (1, chunk), (row, chunk_id)))
            mem_copy(up.produce(), tile_view(gate_up, (1, chunk), (row, chunks + chunk_id)))
            _situ_row(result.produce(), gate.consume(), up.consume(), chunk,
                      config.beta, config.linear_beta, config.high_precision)
            mem_copy(tile_view(activated, (1, chunk), (row, chunk_id)), result.consume())


@jit
def stage_shared_down_tiles(
    ctx, activated: Tensor, down_weight: Tensor, *,
    config: SharedExpertConfig, layout: SharedExpertWindowLayout, task_begin,
    task_end,
):
    """Run bounded shared GMM2 tiles; publication is deliberately separate."""
    local_base = ctx.commBufferAddrs[ctx.rankId]
    partial = _window_partial(local_base, layout)
    _shared_dense_matmul(
        activated, down_weight, partial, rows=config.gathered_tokens,
        cols=config.hidden, reduction=config.local_intermediate,
        block_dim=config.block_dim, task_begin=task_begin, task_end=task_end)


@jit
def stage_shared_down_publish_early(ctx, *, layout: SharedExpertWindowLayout, sequence,):
    """One bulk FIX join; only block0 AIV1 publishes before CombineNorm.

    Expert flags12/28 and ACK9 are fully retired before shared Down begins.
    Every AIC joins flag5 in FIX, then block0 notifies its two AIVs with12.
    The AIV0 mirror is consumed after CombineNorm, before the old full fence.
    No GM publication, polling, or per-tile rendezvous is added on AIC.
    """
    if is_aic():
        cube_sync_block_arrive(PIPE.FIXPIPE, 5, mode=0)
        cube_sync_block_wait(PIPE.S, 5, mode=0)
        if get_block_idx() == 0:
            cube_sync_block_arrive(PIPE.FIXPIPE, 12, mode=2)
    elif get_subblock_dim() == 2 and get_subblock_id() == 1 and get_block_idx() == 0:
        vec_sync_block_wait(PIPE.MTE2, 12, mode=2)
        vec_sync_notify(PIPE.MTE2, PIPE.S, 3)
        vec_sync_wait(PIPE.MTE2, PIPE.S, 3)
        dcci_entire_out()
        local_flags = _window_flags(ctx.commBufferAddrs[ctx.rankId], layout)
        scalar.vec_store_bypass(local_flags.ptr(layout.reduce_scatter_ready_line * _CACHE_LINE_I32), sequence)


@jit
def stage_shared_down_publish_early_retire():
    """Retire the paired block0 AIV0 mirror without delaying its Combine work."""
    if get_subblock_dim() == 2 and get_subblock_id() == 0 and get_block_idx() == 0:
        vec_sync_block_wait(PIPE.MTE3, 12, mode=2)


@jit
def stage_shared_down_publish(ctx, *, layout: SharedExpertWindowLayout, sequence, config: SharedExpertConfig = SharedExpertConfig(), barrier_flag_ids=None,):
    """Fence all GMM2 tiles, then publish the TP reduce input lease."""
    global_sync_all(flag_ids=barrier_flag_ids)
    local_base = ctx.commBufferAddrs[ctx.rankId]
    is_comm_owner = (get_subblock_dim() == 2 and get_subblock_id() == 1 and get_block_idx() == 0)
    if is_comm_owner:
        dcci_entire_out()
        local_flags = _window_flags(local_base, layout)
        scalar.vec_store_bypass(local_flags.ptr(layout.reduce_scatter_ready_line * _CACHE_LINE_I32), sequence)


@jit
def stage_shared_down(ctx, activated: Tensor, down_weight: Tensor, *, config: SharedExpertConfig, layout: SharedExpertWindowLayout, sequence,):
    tasks = shared_dense_output_tiles(config.gathered_tokens, config.hidden, config.block_dim, config.local_intermediate)
    stage_shared_down_tiles(ctx, activated, down_weight, config=config, layout=layout, task_begin=0, task_end=tasks)
    stage_shared_down_publish(ctx, layout=layout, sequence=sequence, config=config)


@jit
def stage_shared_reduce_scatter_tiles(
    ctx, shared_output: Tensor, *, config: SharedExpertConfig,
    layout: SharedExpertWindowLayout, sequence, barrier_flag_ids=None,
    error: Tensor = None,
):
    """Acquire remote partials and reduce this AIV's tiles, without a fence."""
    tile_elements = _reduce_scatter_tile_elements(config.hidden)
    incoming = Buffer(MemLoc.UB, (config.tp_world_size, tile_elements), dtypes.bfloat16)
    accumulator = Buffer(MemLoc.UB, (tile_elements,), dtypes.float32)
    result = Buffer(MemLoc.UB, (tile_elements,), dtypes.bfloat16)
    is_comm_owner = (get_subblock_dim() == 2 and get_subblock_id() == 1 and get_block_idx() == 0)
    if is_comm_owner:
        for source_rank in dsl_range(config.tp_world_size):
            source_flags = _window_flags(ctx.commBufferAddrs[source_rank], layout)
            vec_busy_wait(source_flags[layout.reduce_scatter_ready_line * _CACHE_LINE_I32], sequence, cmp=CmpOp.NE)
    # READY 仅由 AIV 读取，结果在 AIV 间可见即可；shared_down 发布 READY 前的全核屏障仍保证 AIC 写入完成。
    _reduce_scatter_aiv_grid_sync(barrier_flag_ids)
    is_aiv = get_subblock_dim() == 2
    if is_aiv:
        dci()
        vector_id = get_block_idx() * 2 + get_subblock_id()
        vector_count = config.block_dim * 2
        col_tiles = config.hidden // tile_elements
        task_end = Int32(config.tokens * col_tiles)
        if error is not None:
            if error[0] != 0:
                task_end = Int32(0)
        for task in dsl_range(vector_id, task_end, vector_count):
            local_row = task // col_tiles
            col_tile = task % col_tiles
            gathered_row = ctx.rankId * config.tokens + local_row
            # All TP sources were acquired before the kept AIV-only grid
            # join. Each source has a private slot; queue every input without
            # waiting for a preceding Vector read to return a ping/pong slot.
            for source_step in range_constexpr(config.tp_world_size):
                partial = _window_partial(ctx.commBufferAddrs[source_step], layout)
                mem_copy(tile_view(incoming, (1, tile_elements), (source_step, 0)),
                         tile_view(partial, (1, tile_elements), (gathered_row, col_tile)))
            vec_sync_notify(PIPE.MTE2, PIPE.V, 0)
            vec_sync_wait(PIPE.MTE2, PIPE.V, 0)
            for source_step in range_constexpr(config.tp_world_size):
                current = tile_view(incoming, (1, tile_elements), (source_step, 0)).view(tile_elements)
                with vf(mode='simd'):
                    for offset in dsl_range(0, tile_elements, _VF_ELEMENTS, unroll=4):
                        (mask, _) = rr.update_mask(_VF_ELEMENTS, elem_bits=32)
                        value = rr.vcast(rr.vload_unpack(current, offset, unpack_mode=rr.UnpackMode.UNPACK2), dtypes.float32, mask=mask)
                        if source_step != 0:
                            previous = rr.vload(accumulator, offset)
                            value = rr.vadd(previous, value, mask=mask)
                        rr.vstore(accumulator, offset, value, mask)
                    rr.vmem_bar('vst_vld')
            with vf(mode='simd'):
                for offset in dsl_range(0, tile_elements, _VF_ELEMENTS, unroll=4):
                    (mask, _) = rr.update_mask(_VF_ELEMENTS, elem_bits=32)
                    value = rr.vload(accumulator, offset)
                    narrowed = rr.vcast(value, dtypes.bfloat16, mask=mask)
                    rr.vstore_pack(result, offset, narrowed, mask, pack_mode=rr.PackMode.B32_TO_B16)
                rr.vmem_bar('vst_vld')
            vec_sync_notify(PIPE.V, PIPE.MTE3, 4)
            vec_sync_wait(PIPE.V, PIPE.MTE3, 4)
            mem_copy(tile_view(shared_output, (1, tile_elements), (local_row, col_tile)), result.view(1, tile_elements))
            vec_sync_notify(PIPE.MTE3, PIPE.V, 5)
            vec_sync_wait(PIPE.MTE3, PIPE.V, 5)
            # General shapes may assign multiple output tasks to one worker.
            # Complete previous Vector reads before any next MTE2 slot reuse.
            if config.tokens * col_tiles > vector_count:
                vec_sync_notify(PIPE.V, PIPE.MTE2, 6)
                vec_sync_wait(PIPE.V, PIPE.MTE2, 6)
        if task_end == 0 and is_comm_owner:
            _zero_rows_chunked(shared_output, rows=config.tokens, cols=config.hidden)


@jit
def stage_shared_reduce_scatter_finalize(
    ctx, *, config: SharedExpertConfig, layout: SharedExpertWindowLayout,
    sequence, barrier_flag_ids=None, error: Tensor = None,
):
    """Fence ReduceScatter tiles and close every remote partial lease."""
    # 这里只需确认所有 AIV 已读完远端 partial 并写完各自输出 tile。
    _reduce_scatter_aiv_grid_sync(barrier_flag_ids)
    is_comm_owner = (get_subblock_dim() == 2 and get_subblock_id() == 1 and get_block_idx() == 0)
    if is_comm_owner:
        local_base = ctx.commBufferAddrs[ctx.rankId]
        local_flags = _window_flags(local_base, layout)
        for source_rank in dsl_range(config.tp_world_size):
            scalar.vec_store_bypass(local_flags.ptr(layout.reduce_scatter_consumed_line(source_rank) * _CACHE_LINE_I32), sequence)
        dcci_entire_out()
        for consumer_rank in dsl_range(config.tp_world_size):
            consumer_flags = _window_flags(ctx.commBufferAddrs[consumer_rank], layout)
            vec_busy_wait(consumer_flags[layout.reduce_scatter_consumed_line(ctx.rankId) * _CACHE_LINE_I32], sequence, cmp=CmpOp.NE)
        dci()


@jit
def stage_shared_reduce_scatter(ctx, shared_output: Tensor, *, config: SharedExpertConfig, layout: SharedExpertWindowLayout, sequence,):
    stage_shared_reduce_scatter_tiles(ctx, shared_output, config=config, layout=layout, sequence=sequence, barrier_flag_ids=_REDUCE_SCATTER_BARRIER_FLAG_IDS)
    stage_shared_reduce_scatter_finalize(ctx, config=config, layout=layout, sequence=sequence, barrier_flag_ids=_REDUCE_SCATTER_BARRIER_FLAG_IDS)


@jit
def stage_add_routed_shared(
    routed_output: Tensor, shared_output: Tensor, output: Tensor, *,
    tokens: int, hidden: int, block_dim: int, synchronize: bool = True,
    barrier_flag_ids=None,
):
    """BF16 final join used by ``decode_mega`` after both branches are ready."""
    tile_elements = _final_add_tile_elements(tokens, hidden, block_dim)
    routed = Channel(MemLoc.UB, (1, tile_elements), dtypes.bfloat16, depth=_FINAL_ADD_CHANNEL_DEPTH)
    shared = Channel(MemLoc.UB, (1, tile_elements), dtypes.bfloat16, depth=_FINAL_ADD_CHANNEL_DEPTH)
    result = Channel(MemLoc.UB, (1, tile_elements), dtypes.bfloat16, depth=_FINAL_ADD_CHANNEL_DEPTH)
    if get_subblock_dim() == 2:
        vector_id = get_block_idx() * 2 + get_subblock_id()
        vector_count = block_dim * 2
        col_tiles = hidden // tile_elements
        for task in dsl_range(vector_id, tokens * col_tiles, vector_count):
            row = task // col_tiles
            col_tile = task % col_tiles
            mem_copy(routed.produce(), tile_view(routed_output, (1, tile_elements), (row, col_tile)))
            mem_copy(shared.produce(), tile_view(shared_output, (1, tile_elements), (row, col_tile)))
            routed_read = routed.consume()
            shared_read = shared.consume()
            result_write = result.produce()
            with vf(mode='simd'):
                for col in range_constexpr(0, tile_elements, _VF_ELEMENTS):
                    (mask, _) = rr.update_mask(tile_elements - col, elem_bits=32)
                    lhs = rr.vcast(rr.vload_unpack(routed_read, col, unpack_mode=rr.UnpackMode.UNPACK2), dtypes.float32, mask=mask)
                    rhs = rr.vcast(rr.vload_unpack(shared_read, col, unpack_mode=rr.UnpackMode.UNPACK2), dtypes.float32, mask=mask)
                    summed = rr.vadd(lhs, rhs, mask=mask)
                    narrowed = rr.vcast(summed, dtypes.bfloat16, mask=mask)
                    rr.vstore_pack(result_write, col, narrowed, mask, pack_mode=rr.PackMode.B32_TO_B16)
            mem_copy(tile_view(output, (1, tile_elements), (row, col_tile)), row_copy_source(result.consume(), tile_elements))
    if synchronize:
        global_sync_all(flag_ids=barrier_flag_ids)


class SharedExpertTpKernel:
    """One-launch shared branch using a dedicated dense-TP context."""

    def __init__(self, config: SharedExpertConfig):
        self.config = config
        self.layout = SharedExpertWindowLayout(config)

    @kernel
    def kernel(
        self, ctx: StructRef[CommContext], hidden: Tensor,
        gate_up_weight: Tensor, down_weight: Tensor, gathered: Tensor,
        gate_up: Tensor, activated: Tensor, shared_output: Tensor,
        epoch: dtypes.int32,
    ):
        sequence = Int32(epoch + 1)
        stage_shared_all_gather(ctx, hidden, gathered, config=self.config, layout=self.layout, sequence=sequence)
        stage_shared_gate_up(gathered, gate_up_weight, gate_up, config=self.config)
        channel_rewind()
        stage_shared_situ(gate_up, activated, config=self.config)
        channel_rewind()
        stage_shared_down(ctx, activated, down_weight, config=self.config, layout=self.layout, sequence=sequence)
        stage_shared_reduce_scatter(ctx, shared_output, config=self.config, layout=self.layout, sequence=sequence)

    @host
    def run(self, ctx: StructRef[CommContext], hidden, gate_up_weight, down_weight, gathered, gate_up, activated, shared_output, epoch: dtypes.int32,):
        self.kernel[self.config.block_dim](ctx, hidden, gate_up_weight, down_weight, gathered, gate_up, activated, shared_output, epoch)


__all__ = [
    'shared_dense_output_tiles', 'shared_dense_plan', 'SharedExpertConfig',
    'SharedExpertTpKernel', 'SharedExpertWindowLayout',
    'make_shared_expert_comm_engine', 'stage_add_routed_shared',
    'stage_shared_all_gather', 'stage_shared_all_gather_aiv0', 'stage_shared_down',
    'stage_shared_down_publish', 'stage_shared_down_tiles',
    'stage_shared_gate_up', 'stage_shared_gate_up_tiles',
    'stage_shared_reduce_scatter', 'stage_shared_reduce_scatter_finalize',
    'stage_shared_reduce_scatter_tiles', 'stage_shared_situ',
    'stage_shared_situ_tiles',
]


@jit
def _shared_dense_copy_b(channel, rhs, n_tile, k_window, *, cols, reduction, tile_n, k_l1):
    """Copy fixed-N tiles from the [K, N] NZ carrier, preserving the L1 allocation pitch."""
    tail_n = cols % tile_n
    if cols == 6144 and tail_n:
        slot = channel
        if n_tile < cols // tile_n:
            mem_copy(slot, tile_view(tile_view(rhs, (reduction, cols - tail_n), (0, 0)), (k_l1, tile_n), (k_window, n_tile)))
        else:
            mem_copy(tile_view(slot, (k_l1, tail_n), (0, 0)), tile_view(tile_view(rhs, (reduction, cols - tail_n), (0, 1)), (k_l1, tail_n), (k_window, 0)))
    else:
        mem_copy(channel, tile_view(rhs, (k_l1, tile_n), (k_window, n_tile)))
