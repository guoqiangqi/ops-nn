# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You may not use this file except in
# compliance with the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS,
# WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT
# LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
# PURPOSE. See LICENSE in the root of the software repository for the full text.
"""Routed MoE stages for MegaMoE."""

from __future__ import annotations

from dataclasses import dataclass, replace

from cannbotdsl._mlir import ir
from cannbotdsl._mlir.dialects import arith, asccube, ascvec

from cannbotdsl import (
    CmpOp, const_expr, dtypes, jit,
    range_constexpr, range as dsl_range, vf,
)
from cannbotdsl.ops import reg as rr, scalar
from cannbotdsl.ops.arch import get_block_idx, get_subblock_dim, get_subblock_id, is_aic
from src.api082_compat import (
    Buffer, Channel, channel_rewind, reinterpret, make_copy_engine, mem_copy, matmul,
)
from cannbotdsl.ops.sync import (
    PIPE,
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    cube_sync_intra_arrive,
    cube_sync_intra_wait,
    vec_sync_intra_arrive,
    dci,
    dcci_entire_out,
    global_sync_all,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
    vec_sync_intra_wait,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.tensor import MemLoc, Tensor, tile_slice
from src.api082_compat import tile_view
from cannbotdsl.types._numeric import Int32, Int64

from src.ep_comm import (
    ACK_STATE,
    COMBINE_WAIT_POLL_LIMIT,
    ERROR_STATE,
    EpCommProtocolConfig,
    PROTOCOL_WAIT_POLL_LIMIT,
    ProviderAddressCommAccessor,
    _accumulate_bf16,
    _narrow_bf16,
    _zero_f32,
    acquire_generation,
    build_generation_record,
    fill_u8,
    gm_i32,
    gm_u8,
    load_combine_routes,
    publish_generation_cube,
    receive_combine_token_columns,
    send_combine_tile,
    wait_generation_record,
)
from src.mega_moe_matmul import QbmmMxMatmul, StandaloneGmmConfig, StandaloneMxfp4Gmm, StandalonePipelineResources, make_packed_weight_slots, make_weight_l1_slots
from src.mega_moe_tiling import (
    PRODUCTION_UB_WIDEN_DEPTH,
    PRODUCTION_WEIGHT_L1_DEPTH,
    SITU_QUAD_COLUMNS,
    UnifiedWorkspaceLayout,
    plan_matmul_v3,
    platform_hardware,
    require_down_streamk,
    require_router_streamk,
)
from src.shared_expert import _shared_dense_matmul
from src.quantization import RmsNorm, RmsNormMxQuant, SituMxWaveStage, mx_quantize_row, sigmoid


# Vector / sentinel constants
LANES_F32 = 64
NEG_SENTINEL = -3.4028234663852886e38  # below any sigmoid(x) + bias
IDX_SENTINEL = 0x7FFFFFFF  # above any expert index

# Validation tile shapes
(ROUTER_TM, ROUTER_TN, ROUTER_TK) = (32, 64, 64)
(DOWN_TM, DOWN_TN, DOWN_TK) = (32, 128, 128)

# StreamK AIC/AIV fence flags
_ROUTER_STREAMK_AIC_FENCE_FLAG = 5
_ROUTER_STREAMK_AIC_TO_AIV_FLAG = 6
_DOWN_STREAMK_AIC_FENCE_FLAG = 7
_DOWN_STREAMK_AIC_TO_AIV_FLAG = 8
_GMM2_L1_AVAILABLE_FLAG = 12

# Default protocol config and error codes
CFG = EpCommProtocolConfig()
LAYOUT = CFG.layout
DISPATCH_PROTOCOL_FATAL = 2

# Wave ready handshake codes
WAVE_READY_FATAL = 4
WAVE_READY_STAGE = 60

# Wave GMM L0B budget
_WAVE_L0B_BYTES_PER_GMM = 64 * 1024


@jit
def sigmoid_with_bias(p_out, b_out, logits, bias, num_experts: int):
    """Stage 11 (1)(2): ``p = sigmoid(logits)`` and ``b = p + bias``."""
    with vf(mode="simd"):
        for col in range_constexpr(0, num_experts, LANES_F32):
            mask, _ = rr.update_mask(num_experts - col, elem_bits=32)
            p = sigmoid(rr.vload(logits, col), mask=mask)
            rr.vstore(p_out, col, p, mask)
            rr.vstore(b_out, col, rr.vadd(p, rr.vload(bias, col), mask=mask), mask)
        rr.vmem_bar("vst_vld")


@jit
def mask_inactive_suffix(scores, active_experts: int, num_experts: int):
    """Exclude a communication prefix suffix without shrinking router width."""
    aligned = active_experts // LANES_F32 * LANES_F32
    with vf(mode="simd"):
        if const_expr(aligned < num_experts):
            mask, _ = rr.update_mask(num_experts - aligned, elem_bits=32)
            sentinel = rr.vdups(NEG_SENTINEL, dtypes.float32, mask=mask)
            if const_expr(aligned < active_experts):
                # Partial register: keep columns < active_experts intact.
                inactive = rr.vges(rr.varange(aligned, dtypes.int32), active_experts, mask=mask,)
                rr.vstore(scores, aligned, rr.vselect(sentinel, rr.vload(scores, aligned), cond_mask=inactive,), mask,)
            else:
                rr.vstore(scores, aligned, sentinel, mask)
            for col in range_constexpr(aligned + LANES_F32, num_experts, LANES_F32):
                tail, _ = rr.update_mask(num_experts - col, elem_bits=32)
                rr.vstore(scores, col, rr.vdups(NEG_SENTINEL, dtypes.float32, mask=tail), tail,)
        rr.vmem_bar("vst_vld")


@jit
def _select_topk(idx_out, scores, num_experts: int, k: int):
    """Bound live registers; preserve strict-value/lowest-ID selection."""
    num_regs = num_experts // 64
    cached_regs = min(num_regs, 4)
    with vf(mode="simd"):
        mask, _ = rr.update_mask(64, elem_bits=32)
        sentinel = rr.vdups(NEG_SENTINEL, dtypes.float32, mask=mask)
        winner_idx = rr.vdups(-1, dtypes.int32, mask=mask)
        lane = rr.varange(0, dtypes.int32)
        values = []
        for reg in range_constexpr(cached_regs):
            values.append(rr.vload(scores, reg * 64))
        for slot in range_constexpr(k):
            best = None
            best_idx = None
            for reg in range_constexpr(num_regs):
                index = rr.vadds(lane, reg * 64, mask=mask)
                retired = rr.veq(index, winner_idx, mask=mask)
                if const_expr(reg < cached_regs):
                    value = rr.vselect(sentinel, values[reg], cond_mask=retired)
                    values[reg] = value
                else:
                    value = rr.vselect(sentinel, rr.vload(scores, reg * 64), cond_mask=retired)
                    rr.vstore(scores, reg * 64, value, mask)
                if const_expr(reg == 0):
                    best = value
                    best_idx = index
                else:
                    greater = rr.vgt(value, best, mask=mask)
                    best = rr.vmax(best, value, mask=mask)
                    best_idx = rr.vselect(index, best_idx, cond_mask=greater)
            winner_value = rr.vdup(rr.vreduce_max(best, mask=mask), mask=mask)
            at_max = rr.veq(best, winner_value, mask=mask)
            candidates = rr.vselect(best_idx, rr.vdups(0x7FFFFFFF, dtypes.int32, mask=mask), cond_mask=at_max)
            winner_idx = rr.vdup(rr.vreduce_min(candidates, mask=mask), mask=mask)
            rr.vstore_first(idx_out, slot, winner_idx)
            if const_expr(num_regs > cached_regs):
                rr.vmem_bar("vst_vld")
        rr.vmem_bar("vst_vld")


@jit
def _gather_and_normalize(weight_out, idx_in, probabilities, k: int, eps: float, scale: float):
    """Stage 11 (4)(5)(6): gather ``p`` at the winning indices and normalize."""
    with vf(mode="simd"):
        mask, _ = rr.update_mask(k, elem_bits=32)
        # Gather uses a ui32 index, so reinterpret the signed i32 indices.
        index = rr.vreinterpret(rr.vload(idx_in, 0), dtypes.uint32)
        gathered = rr.vgather(probabilities, index, mask=mask)
        total = rr.vadds(rr.vreduce_sum(gathered, mask=mask), eps, mask=mask)
        normalized = rr.vdiv(gathered, rr.vdup(total, mask=mask), mask=mask)
        rr.vstore(weight_out, 0, rr.vmuls(normalized, scale, mask=mask), mask)
        rr.vmem_bar("vst_vld")


def topk_router(
    weight_out,
    idx_out,
    logits,
    bias,
    p_scratch,
    b_scratch,
    *,
    num_experts: int,
    k: int,
    active_experts: int | None = None,
    eps: float = 1e-20,
    routed_scaling_factor: float = 1.0,
):
    """One token: fp32 ``logits[num_experts]`` + ``bias`` -> top-k weights and indices."""
    if num_experts % LANES_F32 != 0:
        raise ValueError(f"topk_router: num_experts must be a multiple of {LANES_F32}, " f"got {num_experts}")
    if k > LANES_F32:
        raise ValueError(f"topk_router: k must be at most {LANES_F32} so the gather and " f"normalize stay single-pass, got {k}")
    sigmoid_with_bias(p_scratch, b_scratch, logits, bias, num_experts)
    if active_experts is not None:
        mask_inactive_suffix(b_scratch, active_experts, num_experts)
    _select_topk(idx_out, b_scratch, num_experts, k)
    _gather_and_normalize(weight_out, idx_out, p_scratch, k, eps, routed_scaling_factor)


@jit
def stage_route_topk(cfg, bias, logits_workspace, topk_weight, topk_idx):
    """TopK only; no dependency on latent-down output."""
    tokens_per_wave = 2 * cfg.block_dim
    for wave in dsl_range((cfg.tokens + tokens_per_wave - 1) // tokens_per_wave):
        token = wave * tokens_per_wave + get_block_idx() * 2 + get_subblock_id()
        if token < cfg.tokens:
            _route_token(cfg, logits_workspace, bias, topk_weight, topk_idx, token)


@dataclass(frozen=True)
class MegaMoeKernelConfig:
    tokens: int = 32
    hidden: int = 7168
    expert_hidden: int = 3584
    experts: int = 896
    topk: int = 16
    route_eps: float = 1e-20
    route_scale: float = 1.0
    block_dim: int = 32
    active_experts: int = 0

    def __post_init__(self):
        if not 8 <= self.tokens <= 256:
            raise ValueError('tokens must be in [8, 256]')
        if self.hidden % DOWN_TK:
            raise ValueError(f'hidden must be {DOWN_TK}-aligned')
        if self.expert_hidden % DOWN_TN:
            raise ValueError(f'expert_hidden must be {DOWN_TN}-aligned')
        if self.experts % ROUTER_TN:
            raise ValueError(f'router width must be {ROUTER_TN}-aligned')
        if not 1 <= self.topk <= LANES_F32:
            raise ValueError('topk must be in [1, 64]')
        if self.block_dim <= 0:
            raise ValueError('block_dim must be positive')
        if self.active_experts == 0:
            object.__setattr__(self, 'active_experts', self.experts)
        if not self.topk <= self.active_experts <= self.experts:
            raise ValueError('active_experts must be in [topk, experts]')


@jit
def _router_matmul_streaming(cfg, x: Tensor, gate_w: Tensor, logits: Tensor, tile_m: int = 0, tile_n: int = 0, tile_k: int = 0):
    """Runtime-loop router used by the target fused graph to bound IR size."""
    plan = plan_matmul_v3(cfg.tokens, cfg.experts, cfg.hidden, cfg.block_dim, dtype_bytes=2, accum_bytes=4,
                          hardware=platform_hardware(), l0_depth=2, l1_depth=2, allow_a_resident=False)
    (tile_m, tile_n, tile_k) = (plan.tile_m, plan.tile_n, plan.tile_k)
    l1a = Channel(MemLoc.L1, (tile_m, plan.k_l1), dtypes.bfloat16, depth=plan.l1_depth)
    l1b = Channel(MemLoc.L1, (tile_n, plan.k_l1), dtypes.bfloat16, depth=plan.l1_depth)
    l0a = Channel(MemLoc.L0A, (tile_m, tile_k), dtypes.bfloat16, depth=plan.l0_depth, data_format='zn')
    l0b = Channel(MemLoc.L0B, (tile_n, tile_k), dtypes.bfloat16, depth=plan.l0_depth)
    l0c = Channel(MemLoc.L0C, (tile_m, tile_n), dtypes.float32, depth=plan.l0c_depth)
    nd2nz = make_copy_engine(format_transform='nd2nz')
    fix = make_copy_engine()
    core = get_block_idx()
    n_tiles = plan.n_tiles
    for task in dsl_range(core, plan.tasks, plan.block_dim):
        m = task // n_tiles
        n = task % n_tiles
        valid_m = min(tile_m, cfg.tokens - m * tile_m)
        acc = l0c.produce()
        l0c_valid = reinterpret(acc, shape=(valid_m, tile_n), stride=(tile_n, 1))
        k_subtiles = plan.k_l1 // tile_k
        for k_window in dsl_range(cfg.hidden // plan.k_l1):
            mem_copy(l1a.produce(), tile_view(x, (tile_m, plan.k_l1), (m, k_window)), engine=nd2nz)
            l1a_read = l1a.consume()
            mem_copy(l1b.produce(), tile_view(gate_w, (tile_n, plan.k_l1), (n, k_window)), engine=nd2nz)
            l1b_read = l1b.consume()
            for k_sub in range_constexpr(k_subtiles):
                k = k_window * k_subtiles + k_sub
                mem_copy(l0a.produce(), tile_view(l1a_read, (tile_m, tile_k), (0, k_sub)))
                l0a_read = l0a.consume()
                mem_copy(l0b.produce(), tile_view(l1b_read, (tile_n, tile_k), (0, k_sub)))
                l0b_read = l0b.consume()
                matmul(l0c_valid, reinterpret(l0a_read, shape=(valid_m, tile_k), stride=(tile_k, 1)), l0b_read, init=k == 0)
        acc_read = l0c.consume()
        mem_copy(tile_view(logits, (tile_m, tile_n), (m, n)), reinterpret(acc_read, shape=(valid_m, tile_n), stride=(tile_n, 1)), engine=fix)


@jit
def _down_matmul_streamk_v3(cfg, hidden: Tensor, down_w: Tensor, partial: Tensor, routed: Tensor, *,
                            aic_only_epilogue_sync: bool = False, producer_only: bool = False,
                            reserved_route_workers=0):
    """Down projection with the native MatMulV3 StreamK ownership."""
    plan = require_down_streamk(cfg.tokens, cfg.hidden, cfg.expert_hidden, cfg.block_dim)
    tile_m = plan.tile_m
    (tile_n, k_l1, base_k) = (plan.tile_n, plan.k_l1, plan.base_k)
    k_chunks_per_window = k_l1 // base_k
    l1a = Channel(MemLoc.L1, (tile_m, k_l1), dtypes.bfloat16, depth=2)
    l1b = Channel(MemLoc.L1, (tile_n, k_l1), dtypes.bfloat16, depth=2)
    l0a = Channel(MemLoc.L0A, (tile_m, base_k), dtypes.bfloat16, depth=2, data_format='zn')
    l0b = Channel(MemLoc.L0B, (tile_n, base_k), dtypes.bfloat16, depth=2)
    l0c = Channel(MemLoc.L0C, (tile_m, tile_n), dtypes.float32, depth=1)
    nd2nz = make_copy_engine(format_transform='nd2nz')
    fix_f32 = make_copy_engine()
    core = get_block_idx()
    owner = core % plan.k_owners
    n = core // plan.k_owners
    valid_m = min(tile_m, cfg.tokens)
    l0c_valid = reinterpret(l0c.produce(), shape=(valid_m, tile_n), stride=(tile_n, 1))
    if core < plan.active_cores:
        for owner_index in range_constexpr(plan.k_owners):
            if owner == owner_index:
                owner_chunks = plan.owner_chunk_counts[owner_index]
                owner_offset = plan.owner_chunk_offsets[owner_index]
                owner_begin = owner_offset * base_k
                owner_end = min(cfg.hidden, owner_begin + owner_chunks * base_k)
                hidden_owner = hidden[None, owner_begin:owner_end]
                down_w_owner = down_w[None, owner_begin:owner_end]
                owner_windows = (owner_chunks + k_chunks_per_window - 1) // k_chunks_per_window
                for k_window in range_constexpr(owner_windows):
                    window_chunks = min(k_chunks_per_window, owner_chunks - k_window * k_chunks_per_window)
                    a_slot = l1a.produce()
                    mem_copy(a_slot, tile_view(hidden_owner, (tile_m, k_l1), (0, k_window)), engine=nd2nz)
                    a_held = l1a.consume()
                    a_held_valid = reinterpret(a_held, shape=(valid_m, k_l1), stride=(k_l1, 1))
                    b_slot = l1b.produce()
                    mem_copy(b_slot, tile_view(down_w_owner, (tile_n, k_l1), (n, k_window)), engine=nd2nz)
                    b_held = l1b.consume()
                    for k_inner in range_constexpr(k_chunks_per_window):
                        if k_inner < window_chunks:
                            mem_copy(l0a.produce(), tile_view(a_held_valid, (tile_m, base_k), (0, k_inner)))
                            l0a_read = l0a.consume()
                            mem_copy(l0b.produce(), tile_view(b_held, (tile_n, base_k), (0, k_inner)))
                            l0b_read = l0b.consume()
                            local_k = k_window * k_chunks_per_window + k_inner
                            matmul(l0c_valid, reinterpret(l0a_read, shape=(valid_m, base_k), stride=(base_k, 1)), l0b_read, init=local_k == 0)
        mem_copy(tile_view(partial, (tile_m, tile_n), (core, 0)), l0c_valid, engine=fix_f32)
    if aic_only_epilogue_sync:
        cube_sync_block_arrive(PIPE.FIXPIPE, _DOWN_STREAMK_AIC_FENCE_FLAG, mode=0)
        cube_sync_block_wait(PIPE.S, _DOWN_STREAMK_AIC_FENCE_FLAG, mode=0)
        cube_sync_intra_arrive(PIPE.FIXPIPE, _DOWN_STREAMK_AIC_TO_AIV_FLAG)
        cube_sync_intra_arrive(PIPE.FIXPIPE, _DOWN_STREAMK_AIC_TO_AIV_FLAG + 16)
    else:
        global_sync_all()
    if not producer_only:
        stage_latent_down_reduce(cfg, partial, routed, wait_for_aic=aic_only_epilogue_sync, reserved_route_workers=reserved_route_workers)


@jit
def stage_latent_down_reduce(cfg, partial, routed, *, wait_for_aic: bool = True, reserved_route_workers=0):
    plan = require_down_streamk(cfg.tokens, cfg.hidden, cfg.expert_hidden, cfg.block_dim)
    tile_m, tile_n = plan.tile_m, plan.tile_n
    core = get_block_idx()
    if wait_for_aic:
        vec_sync_intra_wait(PIPE.MTE2, _DOWN_STREAMK_AIC_TO_AIV_FLAG)
    vector = core * plan.aiv_per_core + get_subblock_id()
    reducer_count = plan.reducer_count
    n_tile = vector // reducer_count
    reducer = vector % reducer_count
    partial_pages = partial.view(plan.block_dim, tile_m, tile_n)
    sources = Buffer(MemLoc.UB, (plan.k_owners, plan.m_burst_base, tile_n), dtypes.float32)
    owner_stride = plan.m_burst_base * tile_n
    output = Buffer(MemLoc.UB, (plan.m_burst_base, tile_n), dtypes.bfloat16)
    if vector >= reserved_route_workers:
        for reduction_job in dsl_range(vector - reserved_route_workers, plan.n_tiles * plan.m_burst_count,
                                       cfg.block_dim * plan.aiv_per_core - reserved_route_workers):
            n_tile = reduction_job // plan.m_burst_count
            reducer = reduction_job % plan.m_burst_count
            for worker in range_constexpr(plan.m_burst_count):
                row_begin = worker * plan.m_burst_base
                worker_rows = plan.m_burst_tail if worker == plan.m_burst_count - 1 else plan.m_burst_base
                row_end = row_begin + worker_rows
                if reducer == worker:
                    output_valid = reinterpret(output, stride=(tile_n, 1), shape=(worker_rows, tile_n))
                    for owner_index in range_constexpr(plan.k_owners):
                        page = partial_pages[plan.k_owners * n_tile + owner_index, None, None].view(tile_m, tile_n)
                        source_valid = reinterpret(sources, stride=(tile_n, 1), offset=owner_index * owner_stride * 4, shape=(worker_rows, tile_n))
                        mem_copy(source_valid, page[row_begin:row_end, None])
                    with vf(mode='simd'):
                        for row in range_constexpr(worker_rows):
                            for col in range_constexpr(0, tile_n, LANES_F32):
                                (mask, _) = rr.update_mask(tile_n - col, elem_bits=32)
                                offset = row * tile_n + col
                                summed = rr.vload(sources, offset)
                                for owner_index in range_constexpr(1, plan.k_owners):
                                    summed = rr.vadd(summed, rr.vload(sources, owner_index * owner_stride + offset), mask=mask)
                                narrowed = rr.vcast(summed, dtypes.bfloat16, mask=mask)
                                rr.vstore_pack(output, offset, narrowed, mask, pack_mode=rr.PackMode.B32_TO_B16)
                        rr.vmem_bar('vst_vld')
                    output_rows = routed[row_begin:row_end, None]
                    mem_copy(tile_view(output_rows, (worker_rows, tile_n), (0, n_tile)), output_valid)


@jit
def _route_token(cfg, logits_gm, bias_gm, weights_gm, indices_gm, token):
    logits = Buffer(MemLoc.UB, (cfg.experts, ), dtypes.float32)
    bias = Buffer(MemLoc.UB, (cfg.experts, ), dtypes.float32)
    weights = Buffer(MemLoc.UB, (cfg.topk, ), dtypes.float32)
    indices = Buffer(MemLoc.UB, (cfg.topk, ), dtypes.int32)
    p = Buffer(MemLoc.UB, (cfg.experts, ), dtypes.float32)
    score = Buffer(MemLoc.UB, (cfg.experts, ), dtypes.float32)
    mem_copy(logits, tile_view(logits_gm, (cfg.experts, ), (token, )))
    mem_copy(bias, bias_gm)
    topk_router(weights, indices, logits, bias, p, score, num_experts=cfg.experts, active_experts=cfg.active_experts,
                k=cfg.topk, eps=cfg.route_eps, routed_scaling_factor=cfg.route_scale)
    mem_copy(tile_view(weights_gm, (cfg.topk, ), (token, )), weights)
    mem_copy(tile_view(indices_gm, (cfg.topk, ), (token, )), indices)


@jit
def stage_router_matmul_streaming(cfg, router_input_workspace: Tensor, gate_w: Tensor, logits_workspace: Tensor, *,
                                  tile_m: int = 0, tile_n: int = 0, tile_k: int = 0):
    _router_matmul_streaming(cfg, router_input_workspace, gate_w, logits_workspace, tile_m, tile_n, tile_k)


@jit
def _router_matmul_streamk(cfg, x: Tensor, gate_w: Tensor, partial: Tensor, logits: Tensor, *,
                           aic_only_epilogue_sync: bool = False, producer_only: bool = False):
    """Router projection using MatmulV3's pure-StreamK ownership."""
    plan = require_router_streamk(cfg.tokens, cfg.experts, cfg.hidden, cfg.block_dim)
    (tile_m, tile_n) = (plan.tile_m, plan.tile_n)
    (k_l1, base_k) = (plan.k_l1, plan.base_k)
    l1a = Channel(MemLoc.L1, (tile_m, k_l1), dtypes.bfloat16, depth=2)
    l1b = Channel(MemLoc.L1, (tile_n, k_l1), dtypes.bfloat16, depth=2)
    l0a = Channel(MemLoc.L0A, (tile_m, base_k), dtypes.bfloat16, depth=2, data_format='zn')
    l0b = Channel(MemLoc.L0B, (tile_n, base_k), dtypes.bfloat16, depth=2)
    l0c = Channel(MemLoc.L0C, (tile_m, tile_n), dtypes.float32, depth=1)
    nd2nz = make_copy_engine(format_transform='nd2nz')
    fix_f32 = make_copy_engine()
    core = get_block_idx()
    valid_m = cfg.tokens
    acc = l0c.produce()
    acc_valid = reinterpret(acc, shape=(valid_m, tile_n), stride=(tile_n, 1))
    if plan.uniform_owner_chunks:
        for k_window in range_constexpr(plan.windows_per_owner):
            global_window = core * plan.windows_per_owner + k_window
            mem_copy(l1a.produce(), tile_view(x, (tile_m, k_l1), (0, global_window)), engine=nd2nz)
            l1a_read = l1a.consume()
            mem_copy(l1b.produce(), tile_view(gate_w, (tile_n, k_l1), (0, global_window)), engine=nd2nz)
            l1b_read = l1b.consume()
            for k_inner in range_constexpr(plan.chunks_per_window):
                mem_copy(l0a.produce(), tile_view(l1a_read, (tile_m, base_k), (0, k_inner)))
                l0a_read = l0a.consume()
                mem_copy(l0b.produce(), tile_view(l1b_read, (tile_n, base_k), (0, k_inner)))
                l0b_read = l0b.consume()
                local_k = k_window * plan.chunks_per_window + k_inner
                matmul(acc_valid, reinterpret(l0a_read, shape=(valid_m, base_k), stride=(base_k, 1)), l0b_read, init=local_k == 0)
    else:
        owner_chunks = plan.base_chunks_per_owner
        owner_offset = core * plan.base_chunks_per_owner + plan.extra_chunk_owners
        if core < plan.extra_chunk_owners:
            owner_chunks = plan.base_chunks_per_owner + 1
            owner_offset = core * owner_chunks
        for owner_chunk in range_constexpr(plan.max_chunks_per_owner):
            if owner_chunk < owner_chunks:
                global_chunk = owner_offset + owner_chunk
                mem_copy(l1a.produce(), tile_view(x, (tile_m, base_k), (0, global_chunk)), engine=nd2nz)
                l1a_read = l1a.consume()
                mem_copy(l1b.produce(), tile_view(gate_w, (tile_n, base_k), (0, global_chunk)), engine=nd2nz)
                l1b_read = l1b.consume()
                mem_copy(l0a.produce(), l1a_read)
                l0a_read = l0a.consume()
                mem_copy(l0b.produce(), l1b_read)
                l0b_read = l0b.consume()
                matmul(acc_valid, reinterpret(l0a_read, shape=(valid_m, base_k), stride=(base_k, 1)), l0b_read, init=owner_chunk == 0)
    acc_read = l0c.consume()
    acc_read_valid = reinterpret(acc_read, shape=(valid_m, tile_n), stride=(tile_n, 1))
    mem_copy(tile_view(partial, (tile_m, tile_n), (core, 0)), acc_read_valid, engine=fix_f32)
    if aic_only_epilogue_sync:
        cube_sync_block_arrive(PIPE.FIXPIPE, _ROUTER_STREAMK_AIC_FENCE_FLAG, mode=0)
        cube_sync_block_wait(PIPE.S, _ROUTER_STREAMK_AIC_FENCE_FLAG, mode=0)
        cube_sync_intra_arrive(PIPE.FIXPIPE, _ROUTER_STREAMK_AIC_TO_AIV_FLAG)
        cube_sync_intra_arrive(PIPE.FIXPIPE, _ROUTER_STREAMK_AIC_TO_AIV_FLAG + 16)
    else:
        global_sync_all()
    if not producer_only:
        stage_router_reduce(cfg, partial, logits, wait_for_aic=aic_only_epilogue_sync)


@jit
def stage_router_reduce(cfg, partial, logits, *, wait_for_aic: bool = True):
    plan = require_router_streamk(cfg.tokens, cfg.experts, cfg.hidden, cfg.block_dim)
    tile_m, tile_n = plan.tile_m, plan.tile_n
    core = get_block_idx()
    if wait_for_aic:
        vec_sync_intra_wait(PIPE.MTE2, _ROUTER_STREAMK_AIC_TO_AIV_FLAG)
    vector = core * plan.aiv_per_core + get_subblock_id()
    reducer = vector % plan.reducer_count
    partial_pages = partial.view(plan.block_dim, tile_m, tile_n)
    sources = Buffer(MemLoc.UB, (plan.k_owners, plan.m_burst_base, tile_n), dtypes.float32)
    output = Buffer(MemLoc.UB, (plan.m_burst_base, tile_n), dtypes.float32)
    for worker in range_constexpr(plan.m_burst_count):
        row_begin = worker * plan.m_burst_base
        worker_rows = plan.m_burst_tail if worker == plan.m_burst_count - 1 else plan.m_burst_base
        row_end = row_begin + worker_rows
        if reducer == worker:
            worker_owner_stride = worker_rows * tile_n
            sources_valid = reinterpret(sources, shape=(plan.k_owners, worker_rows, tile_n), stride=(worker_owner_stride, tile_n, 1))
            mem_copy(sources_valid, partial_pages[None, row_begin:row_end, None])
            output_valid = reinterpret(output, shape=(worker_rows, tile_n), stride=(tile_n, 1))
            with vf(mode='simd'):
                for row in range_constexpr(worker_rows):
                    for col in range_constexpr(0, tile_n, LANES_F32):
                        (mask, _) = rr.update_mask(tile_n - col, elem_bits=32)
                        offset = row * tile_n + col
                        summed = rr.vload(sources, offset)
                        for owner_index in range_constexpr(1, plan.k_owners):
                            summed = rr.vadd(summed, rr.vload(sources, owner_index * worker_owner_stride + offset), mask=mask)
                        rr.vstore(output, offset, summed, mask)
                rr.vmem_bar('vst_vld')
            mem_copy(logits[row_begin:row_end, None], output_valid)


@jit
def stage_router_matmul_streamk(cfg, router_input_workspace: Tensor, gate_w: Tensor, partial: Tensor,
                                logits_workspace: Tensor, *, aic_only_epilogue_sync: bool = False,
                                producer_only: bool = False):
    _router_matmul_streamk(cfg, router_input_workspace, gate_w, partial, logits_workspace,
                           aic_only_epilogue_sync=aic_only_epilogue_sync, producer_only=producer_only)


@jit
def _add_f32(dst: Tensor, src: Tensor, count: int):
    """Ordered FP32 vector add used to merge one rank partial."""
    with vf(mode='simd'):
        for col in range_constexpr(0, count, 64):
            (mask, _) = rr.update_mask(count - col, elem_bits=32)
            rr.vstore(dst, col, rr.vadd(rr.vload(dst, col), rr.vload(src, col), mask=mask), mask)


@jit
def _fill_i32(dst: Tensor, count: int, value):
    """Fill a small UB int32 vector without scalar point stores."""
    with vf(mode='simd'):
        (mask, _) = rr.update_mask(count, elem_bits=32)
        rr.vstore(dst, 0, rr.vdups(value, dtypes.int32, mask=mask), mask)


@jit
def _compact_expert_indices(ids: Tensor, compact: Tensor, expert, items: int):
    """AscendC-style vector compare + stable index compaction in UB."""
    with vf(mode='simd'):
        cursor = rr.vstore_unalign_begin(compact)
        for start in range_constexpr(0, items, 64):
            mask, _ = rr.update_mask(min(64, items - start), elem_bits=32)
            matched = rr.veqs(rr.vload(ids, start), expert, mask=mask)
            indexes = rr.varange(start, dtypes.int32)
            selected = rr.vsqueeze_and_storeunalign_init(indexes, mask=matched)
            rr.vsqueeze_and_storeunalign(compact, 1, selected, cursor)
        rr.vsqueeze_and_storeunalign_finalize(compact, 1, cursor)
        rr.vstorealign_squeeze_status(compact, 0)


class SelfRegisteredCommAccessor:
    """Frozen DSL CommContext field mapping for the existing R4 path."""

    @staticmethod
    def rank(ctx):
        return ctx.rankId

    @staticmethod
    def rank_size(ctx):
        return ctx.rankSize

    @staticmethod
    def peer_base(ctx, peer):
        return ctx.commBufferAddrs[peer]


SELF_REGISTERED_ACCESSOR = SelfRegisteredCommAccessor()


class EpDispatchStages:
    """Topology-configured Dispatch count/prefix/send/compact-receive stage."""

    def __init__(self, config=CFG, accessor=SELF_REGISTERED_ACCESSOR):
        self.config = config
        self.layout = config.layout
        self.accessor = accessor

    @jit
    def build_routes_from_topk(self, ctx, topk_ids, groups, source_counts, error, sequence, *, block_dim: int):
        """Source TopK -> expert compact indices -> epoch-qualified counts."""
        worker = get_block_idx() * 2 + get_subblock_id()
        workers = block_dim * 2
        rank = self.accessor.rank(ctx)
        local = self.accessor.peer_base(ctx, rank)
        items = self.config.tokens * self.config.topk
        ids = Buffer(MemLoc.UB, (items, ), dtypes.int32)
        compact = Buffer(MemLoc.UB, (self.layout.compact_route_payload_bytes // 4, ), dtypes.int32)
        epoch = sequence % 128 + 128
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 14, mode=0)
        vec_sync_block_wait(PIPE.S, 14, mode=0)
        if worker < self.config.active_experts:
            mem_copy(ids, topk_ids.view((items, )))
            vec_sync_notify(PIPE.MTE2, PIPE.V, 3)
            vec_sync_wait(PIPE.MTE2, PIPE.V, 3)
            for expert in dsl_range(worker, self.config.active_experts, workers):
                _compact_expert_indices(ids, compact, expert, items)
                vec_sync_all()
                count = compact[0] // 4
                dst = expert // self.config.local_experts
                le = expert % self.config.local_experts
                slot = le * self.config.world_size + rank
                peer = self.accessor.peer_base(ctx, dst)
                address = peer + Int64(self.layout.compact_routes_offset) + Int64(slot) * self.layout.compact_route_stride
                # Emit one aligned UB record with epoch/count header followed by indices.
                _fill_i32(compact, 1, (epoch - 256) * 16777216 + count)
                vec_sync_all()
                mem_copy(gm_i32(address, self.config.tokens + 1), reinterpret(compact, shape=(self.config.tokens + 1,)))
                vec_sync_all()

    @jit
    def finish_route_inputs(self, ctx, groups, source_counts, error, sequence, *, block_dim: int):
        """Called after latent quantization/publication, before any token pull."""
        worker = get_block_idx() * 2 + get_subblock_id()
        workers = block_dim * 2
        rank = self.accessor.rank(ctx)
        local = self.accessor.peer_base(ctx, rank)
        epoch = sequence % 128 + 128
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 14, mode=0)
        vec_sync_block_wait(PIPE.S, 14, mode=0)
        for peer_rank in dsl_range(worker, self.config.world_size, workers):
            peer = self.accessor.peer_base(ctx, peer_rank)
            scalar.vec_store_bypass(gm_i32(peer + Int64(self.layout.route_handshake_offset) + Int64(rank) * 64, 1).ptr(0), sequence)
            ok = acquire_generation(
                gm_i32(local + Int64(self.layout.route_handshake_offset) + Int64(peer_rank) * 64, 1).ptr(0), sequence,
                PROTOCOL_WAIT_POLL_LIMIT, cmp=CmpOp.GE)
            if not ok:
                vec_sync_all()
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 14, mode=0)
        vec_sync_block_wait(PIPE.S, 14, mode=0)
        for expert in dsl_range(worker, self.config.local_experts, workers):
            rows = Int32(0)
            for source in dsl_range(self.config.world_size):
                slot = expert * self.config.world_size + source
                ptr = gm_i32(local + Int64(self.layout.compact_routes_offset) + Int64(slot) * self.layout.compact_route_stride, 1).ptr(0)
                word = scalar.load_bypass(ptr)
                attempts = Int32(0)
                while ((Int64(word) + 4294967296) // 16777216) != epoch and attempts < PROTOCOL_WAIT_POLL_LIMIT:
                    word = scalar.load_bypass(ptr)
                    attempts = attempts + 1
                if ((Int64(word) + 4294967296) // 16777216) != epoch:
                    vec_sync_all()
                count = Int32((Int64(word) + 4294967296) % 16777216)
                rows = rows + count
                # Cumulative source ends give each route its deterministic row.
                scalar.vec_store_bypass(source_counts.ptr(slot), rows)
            scalar.vec_store_bypass(groups.ptr(expert), rows)

    @jit
    def _store_expert_token(self, slot, row, source, flat, expand_q, expand_scale, triplets, ready_counts, *, event_id: int, publish_ready: bool = True):
        hidden = self.config.expert_hidden
        scale_bytes = hidden // 32
        vec_sync_wait(PIPE.MTE2, PIPE.MTE3, event_id)
        mem_copy(tile_view(expand_q[row, None], (hidden,), (0,)).view(1, hidden), reinterpret(slot, shape=(hidden,), offset=0).view(1, hidden))
        mem_copy(
            tile_view(expand_scale, (1, scale_bytes // 2, 2), (row, 0, 0)).view(1, scale_bytes),
            reinterpret(slot, shape=(scale_bytes, ), offset=hidden).view(1, scale_bytes))
        scalar.vec_store_bypass(triplets.ptr((row, 0)), source)
        scalar.vec_store_bypass(triplets.ptr((row, 1)), flat // self.config.topk)
        scalar.vec_store_bypass(triplets.ptr((row, 2)), flat % self.config.topk)
        if const_expr(publish_ready):
            # Legacy callers retain their original per-row publication.
            vec_sync_notify(PIPE.MTE3, PIPE.S, event_id)
            vec_sync_wait(PIPE.MTE3, PIPE.S, event_id)
            scalar.atomic_add(ready_counts.ptr(row // self.ready_m * 16), Int32(1))
        vec_sync_notify(PIPE.MTE3, PIPE.MTE2, event_id)

    @jit
    def pull_expert_routes(self, ctx, expand_q, expand_scale, triplets, source_counts, ready_counts, *, expert, m0, row_begin, valid_m, block_dim: int):
        """Pull expert-local routes into one compact M block, keeping q/scale together."""
        ping = Buffer(MemLoc.UB, (self.layout.dispatch_input_stride, ), dtypes.uint8)
        pong = Buffer(MemLoc.UB, (self.layout.dispatch_input_stride, ), dtypes.uint8)
        worker = get_block_idx() * 2 + get_subblock_id()
        workers = block_dim * 2
        local = self.accessor.peer_base(ctx, self.accessor.rank(ctx))
        pending_row = Int32(0)
        pending_source = Int32(0)
        pending_flat = Int32(0)
        next_slot = Int32(0)
        has_pending = Int32(0)
        # Only owners allocate events and read this expert's source boundaries.
        first_row = (worker + workers - row_begin % workers) % workers
        counts = Buffer(MemLoc.UB, (self.config.world_size, ), dtypes.int32)
        if first_row < valid_m:
            mem_copy(counts.view(1, self.config.world_size), tile_view(source_counts, (self.config.world_size,), (expert,)).view(1, self.config.world_size))
            vec_sync_notify(PIPE.MTE2, PIPE.S, 3)
            vec_sync_wait(PIPE.MTE2, PIPE.S, 3)
            vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 4)
            vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 5)
            for rel in dsl_range(first_row, valid_m, workers):
                ordinal = m0 + rel
                source = Int32(0)
                begin = Int32(0)
                for candidate in range_constexpr(self.config.world_size - 1):
                    end = counts[candidate]
                    if ordinal >= end:
                        source = Int32(candidate + 1)
                        begin = end
                address = local + Int64(self.layout.compact_routes_offset) + Int64(
                    expert * self.config.world_size + source) * self.layout.compact_route_stride + Int64(1 + ordinal - begin) * 4
                flat = scalar.load_bypass(gm_i32(address, 1).ptr(0))
                task = source * self.config.tokens + flat // self.config.topk
                # Source indices remain expert-local; destination blocks are packed across experts.
                row = row_begin + rel
                if next_slot == 0:
                    self._pull_dispatch_token(ctx, ping, task, event_id=4)
                    if has_pending != 0:
                        self._store_expert_token(pong, pending_row, pending_source, pending_flat, expand_q, expand_scale, triplets, ready_counts, event_id=5)
                    next_slot = Int32(1)
                else:
                    self._pull_dispatch_token(ctx, pong, task, event_id=5)
                    self._store_expert_token(ping, pending_row, pending_source, pending_flat, expand_q, expand_scale, triplets, ready_counts, event_id=4)
                    next_slot = Int32(0)
                pending_row = Int32(row)
                pending_source = source
                pending_flat = flat
                has_pending = Int32(1)
            if has_pending != 0:
                if next_slot == 1:
                    self._store_expert_token(ping, pending_row, pending_source, pending_flat, expand_q, expand_scale, triplets, ready_counts, event_id=4)
                else:
                    self._store_expert_token(pong, pending_row, pending_source, pending_flat, expand_q, expand_scale, triplets, ready_counts, event_id=5)
            vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 4)
            vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 5)

    @jit
    def _pull_dispatch_token(self, ctx, slot: Tensor, task, *, event_id: int):
        """Acquire one free UB slot and start a whole-token remote MTE2 read."""
        source = task // self.config.tokens
        token = task % self.config.tokens
        address = self.accessor.peer_base(ctx, source) + Int64(self.layout.dispatch_offset) + Int64(token) * self.layout.dispatch_input_stride
        vec_sync_wait(PIPE.MTE3, PIPE.MTE2, event_id)
        mem_copy(slot, gm_u8(address, self.layout.dispatch_input_stride))
        vec_sync_notify(PIPE.MTE2, PIPE.MTE3, event_id)

    @jit
    def publish_token_inputs(self, ctx, routed: Tensor, *, block_dim: int):
        """Token-strided send side: quantize each local token into its own window slot."""
        rank = self.accessor.rank(ctx)
        expert_hidden = self.config.expert_hidden
        scale_bytes = expert_hidden // 32
        scratch = Buffer(MemLoc.UB, (16896, ), dtypes.uint8)
        src = reinterpret(reinterpret(scratch, shape=(2 * expert_hidden,), offset=0), dtypes.bfloat16, shape=(expert_hidden,))
        q = reinterpret(reinterpret(scratch, shape=(expert_hidden,), offset=7168), dtypes.float8_e4m3fn, shape=(expert_hidden,))
        scale = reinterpret(scratch, shape=(scale_bytes, ), offset=10752)
        amax = reinterpret(reinterpret(scratch, shape=(4 * scale_bytes,), offset=10880), dtypes.int32, shape=(scale_bytes,))
        worker_count = block_dim * 2
        worker = get_block_idx() * 2 + get_subblock_id()
        for token in dsl_range(worker, self.config.tokens, worker_count):
            mem_copy(src, tile_view(routed, (expert_hidden, ), (token, )))
            mx_quantize_row(q, scale, amax, src, expert_hidden)
            vec_sync_all()
            address = self.accessor.peer_base(ctx, rank) + Int64(self.layout.dispatch_offset) + Int64(token) * self.layout.dispatch_input_stride
            mem_copy(gm_u8(address, expert_hidden), reinterpret(q, dtypes.uint8))
            mem_copy(gm_u8(address + Int64(expert_hidden), scale_bytes), scale)
            vec_sync_notify(PIPE.MTE3, PIPE.S, 4)
            vec_sync_wait(PIPE.MTE3, PIPE.S, 4)
        vec_sync_all()


@jit
def stage_combine_return_job(ctx, expert_out_root, triplets: Tensor, error: Tensor, *, base_row, m0, valid_m,
                             all_rows=False, config=CFG, accessor=SELF_REGISTERED_ACCESSOR, error_index=0,
                             tensor_abi: bool = False, sequence=1):
    """Publish row-complete GMM2 output immediately from its owner MIX block."""
    block_ub = Buffer(MemLoc.UB, (512, ), dtypes.uint8)
    vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 3)
    vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 3)
    sub = get_subblock_id()
    local_begin = sub * 32
    local_rows = min(32, max(0, valid_m - local_begin))
    if all_rows:
        local_begin = 0
        local_rows = valid_m
    for local_row in dsl_range(local_rows):
        row = base_row + m0 + local_begin + local_row
        origin = triplets[row, 0]
        token = triplets[row, 1]
        topk = triplets[row, 2]
        slot = token * config.topk + topk
        for b in range_constexpr(config.layout.combine.blocks):
            valid = config.layout.combine.payload_valid_bytes(b)
            fill_u8(block_ub, 512, 0)
            build_generation_record(reinterpret(block_ub, shape=(32, ), offset=480), sequence, accessor.rank(ctx), slot)
            if tensor_abi:
                mem_copy(
                    reinterpret(reinterpret(block_ub, shape=(valid, ), offset=0), dtypes.bfloat16,
                                shape=(valid // 2, )), tile_view(expert_out_root[row, None], (240, ), (b, )))
            else:
                source = gm_u8(expert_out_root + UInt64(row) * (config.expert_hidden * 2) + UInt64(b * 480), valid)
                mem_copy(reinterpret(block_ub, shape=(valid, ), offset=0), source)
            vec_sync_all()
            address = accessor.peer_base(ctx, origin) + Int64(config.layout.combine_offset) + Int64(slot) * config.layout.combine.stride + Int64(b * 512)
            mem_copy(gm_u8(address, 480), reinterpret(block_ub, shape=(480, ), offset=0))
            vec_sync_all()
            mem_copy(gm_u8(address + Int64(480), 32), reinterpret(block_ub, shape=(32, ), offset=480))
    vec_sync_all()


@jit
def stage_lifecycle_rendezvous(ctx, config=CFG, accessor=SELF_REGISTERED_ACCESSOR, sequence=1, site=0, error: Tensor = None, block_dim: int = 0, require_success: bool = False):
    """Single-phase cross-rank rendezvous on monotonic generation lanes."""
    lane_base = config.layout.lifecycle_slot_offset(site, 0)
    rank = accessor.rank(ctx)
    vec_sync_all()
    if get_subblock_dim() == 2:
        worker = Int32(0)
        workers = 1
        if block_dim > 0:
            worker = get_block_idx() * 2 + get_subblock_id()
            workers = block_dim * 2
        publish = True
        if const_expr(require_success):
            publish = scalar.load_bypass(error.ptr(0)) == 0
        if publish:
            for peer in dsl_range(worker, config.world_size, workers):
                address = accessor.peer_base(ctx, peer) + Int64(lane_base) + Int64(rank) * 32
                scalar.vec_store_bypass(gm_i32(address, 8).ptr(0), sequence)
        local = accessor.peer_base(ctx, rank)
        acquire_failed = Int32(0)
        for peer in dsl_range(worker, config.world_size, workers):
            if acquire_failed == 0:
                address = local + Int64(lane_base) + Int64(peer) * 32
                acquired = acquire_generation(gm_i32(address, 8).ptr(0), sequence, PROTOCOL_WAIT_POLL_LIMIT, cmp=CmpOp.GE)
                if not acquired:
                    acquire_failed = Int32(1)
        if acquire_failed != 0:
            if error is not None:
                if scalar.load_bypass(error.ptr(0)) == 0:
                    if const_expr(require_success):
                        scalar.vec_store_bypass(error.ptr(0), Int32(DISPATCH_PROTOCOL_FATAL))
                    else:
                        error[0] = Int32(DISPATCH_PROTOCOL_FATAL)


@jit
def stage_finish_combine_epoch(ctx, config=CFG, accessor=SELF_REGISTERED_ACCESSOR, sequence=1, error: Tensor = None):
    """Coordinator publishes and consumes the four-rank repeat-launch ack."""
    line = Buffer(MemLoc.UB, (32, ), dtypes.uint8)
    clear = Buffer(MemLoc.UB, (32, ), dtypes.uint8)
    fill_u8(clear, 32, 0)
    vec_sync_all()
    rank = accessor.rank(ctx)
    for peer in dsl_range(config.world_size):
        build_generation_record(line, sequence, rank, rank)
        vec_sync_all()
        address = accessor.peer_base(ctx, peer) + Int64(config.layout.ack_offset) + Int64(rank) * 32
        mem_copy(gm_u8(address, 32), line)
    vec_sync_all()
    local = accessor.peer_base(ctx, rank)
    acquire_failed = Int32(0)
    for peer in dsl_range(config.world_size):
        address = local + Int64(config.layout.ack_offset) + Int64(peer) * 32
        record_error = sequence == sequence
        if acquire_failed == 0:
            record_error = wait_generation_record(address, sequence, peer, peer)
        if record_error:
            acquire_failed = Int32(1)
        else:
            build_generation_record(line, -sequence, rank, peer, state=ACK_STATE)
            vec_sync_all()
            mem_copy(gm_u8(address, 32), line)
    vec_sync_all()
    ack_failed = Int32(0)
    for peer in dsl_range(config.world_size):
        address = accessor.peer_base(ctx, peer) + Int64(config.layout.ack_offset) + Int64(rank) * 32
        ack_error = sequence == sequence
        if ack_failed == 0:
            ack_error = wait_generation_record(address, -sequence, peer, rank, state=ACK_STATE)
        if ack_error:
            ack_failed = Int32(1)
        else:
            mem_copy(gm_u8(address, 32), clear)


def hidden_mxquant_tile_cols(hidden: int) -> int:
    """Keep MX groups intact while exposing small-batch column parallelism."""
    if type(hidden) is not int or hidden <= 0 or hidden % 128:
        raise ValueError('hidden MX requires a positive K divisible by 128')
    return next(tile for tile in (512, 256, 128) if hidden % tile == 0)


@jit
def _reset_region_aiv(dst, zero, elements: int, worker, workers, chunk_size: int):
    """AscendC ResetWorkspaceRegion: disjoint GM ranges, UB zero -> MTE3."""
    target = dst.view(1, elements)
    source = zero.view(1, chunk_size)
    if const_expr(chunk_size == 256):
        if elements >= chunk_size:
            for chunk in dsl_range(worker, elements // chunk_size, workers):
                begin = chunk * chunk_size
                mem_copy(target[None, begin:begin + chunk_size], source)
    else:
        for chunk in dsl_range(worker, elements // chunk_size, workers):
            begin = chunk * chunk_size
            mem_copy(target[None, begin:begin + chunk_size], source)
    if elements % chunk_size:
        if worker == (elements // chunk_size) % workers:
            mem_copy(target[None, elements - elements % chunk_size:elements], source[None, 0:elements % chunk_size])


def _wave_tile_k(tile_n: int) -> int:
    for tile_k in (512, 256):
        if tile_n * tile_k <= _WAVE_L0B_BYTES_PER_GMM:
            return tile_k
    raise ValueError(f'expert_tile_n={tile_n} leaves no 256-aligned K tile within the wave L0B budget')


class _DirectWorkspaceViews:

    def __init__(self, workspace, layout: UnifiedWorkspaceLayout, down_plan, router_plan):
        self.routed_latent = layout.view(workspace, 'routed_latent', shape=(layout.tokens, layout.latent))
        down_partial_bytes = down_plan.partial_bytes
        expert_gate_up = layout.region('expert_gate_up')
        if expert_gate_up.payload_bytes < down_partial_bytes:
            raise ValueError('expert_gate_up cannot hold down StreamK partials')
        self.down_partial = workspace[
            slice(expert_gate_up.offset, expert_gate_up.offset + down_partial_bytes),
        ].view(dtypes.float32).view(down_plan.partial_shape)
        if router_plan is not None:
            router_partial_bytes = router_plan.partial_bytes
            if expert_gate_up.payload_bytes < down_partial_bytes + router_partial_bytes:
                raise ValueError('expert_gate_up cannot hold router StreamK partials')
            self.router_partial = workspace[
                slice(expert_gate_up.offset + down_partial_bytes, expert_gate_up.offset + down_partial_bytes + router_partial_bytes),
            ].view(dtypes.float32).view(router_plan.partial_shape)
        # Router consumes BF16 x directly; keep its partials separate from Down.
        self.router_logits = layout.view(workspace, 'router_logits', shape=(layout.tokens, layout.router_experts))
        self.topk_ids = layout.view(workspace, 'topk_ids')
        self.topk_weights = layout.view(workspace, 'topk_weights')
        self.source_counts = layout.view(workspace, 'source_counts')
        self.triplets = layout.view(workspace, 'compact_triplet')
        self.expand_q = layout.view(workspace, 'expand_q', dtype=dtypes.float8_e4m3fn)
        self.expand_scale = layout.view(workspace, 'expand_scale')
        self.hidden_q = layout.view(workspace, 'hidden_q')
        self.hidden_scale = layout.view(workspace, 'hidden_scale')
        self.gate_up = layout.view(workspace, 'expert_gate_up')
        self.activated_q = layout.subregion_view(workspace, 'expert_activated', 'slot_activated_q').view(dtypes.float8_e4m3fn)
        self.activated_scale = layout.subregion_view(workspace, 'expert_activated', 'slot_activated_scale')
        self.expert_output = layout.view(workspace, 'expert_output')
        self.combined = layout.view(workspace, 'combined_latent')
        self.normed = layout.view(workspace, 'normed_latent')
        self.normed_scale = layout.view(workspace, 'normed_scale')
        self.routed_output = layout.view(workspace, 'routed_output')
        self.send_count = layout.subregion_view(workspace, 'route_metadata', 'direct_send_count')
        self.send_base = layout.subregion_view(workspace, 'route_metadata', 'direct_send_base')
        self.occurrence = layout.subregion_view(workspace, 'route_metadata', 'direct_occurrence')
        self.groups = layout.subregion_view(workspace, 'route_metadata', 'direct_group_count')
        self.group_base = layout.subregion_view(workspace, 'route_metadata', 'direct_group_base')
        self.mvalid = layout.subregion_view(workspace, 'route_metadata', 'direct_mvalid')
        self.error = layout.subregion_view(workspace, 'route_metadata', 'direct_error')
        self.dispatch_m_ready = layout.subregion_view(workspace, 'route_metadata', 'dispatch_m_ready').view((-1, ))
        self.dispatch_token_done = layout.subregion_view(workspace, 'route_metadata', 'dispatch_token_done').view((-1,))
        self.gmm2_tile_ready = layout.subregion_view(workspace, 'route_metadata', 'gmm2_tile_ready').view((-1, ))
        self.combine_tile_done = layout.subregion_view(workspace, 'route_metadata', 'combine_tile_done').view((-1, ))
        self.hidden_quant_done = layout.subregion_view(workspace, 'route_metadata', 'hidden_quant_done').view((-1, ))
        self.gmm1_tile_ready = layout.subregion_view(workspace, 'route_metadata', 'gmm1_tile_ready').view((-1, ))
        self.activation_m_ready = layout.subregion_view(workspace, 'route_metadata', 'activation_m_ready').view((-1, ))
        self.shared_input_ready = layout.subregion_view(workspace, 'route_metadata', 'shared_input_ready')


def _aiv1_epilogue_event(pipe, event_id, cube, arrive):
    # Declare AIV1 ownership explicitly for the DSL 0.8.0 verifier.
    # AIC addresses its paired AIV1 with the local flag plus 16.
    dialect = asccube if cube else ascvec
    emit = dialect.sync_intra_arrive if arrive else dialect.sync_intra_wait
    value = arith.ConstantOp(ir.IntegerType.get_signless(64), event_id).result
    operation = emit(int(pipe), value)
    operation.attributes["cannir.sync.banks"] = ir.IntegerAttr.get(
        ir.IntegerType.get_signless(32), 2)


@jit
def _asc_expert_tile(tile, m_groups, n_tiles):
    # AscendC BlockSchedulerSwizzle<3, 0>: M first within each group
    # of three M blocks, with the N direction reversed on odd groups.
    span = 3 * n_tiles
    band = tile // span
    within_band = tile % span
    m_base = band * 3
    m_width = max(1, min(m_groups - m_base, 3))
    m_index = m_base + within_band % m_width
    n_index = within_band // m_width
    if band % 2 != 0:
        n_index = n_tiles - 1 - n_index
    return m_index, n_index


class ProductionRoutedStages:
    """Inline routed implementation selected by ``MegaMoeKimi3``."""

    def __init__(self, config):
        self.config = config
        self.hidden_mx_tile = hidden_mxquant_tile_cols(config.hidden)
        self.hidden_quant_workers = min(config.block_dim, config.tokens * (config.hidden // self.hidden_mx_tile))
        # N128 has independent 8P ABBA evidence only for T8/T20 in this domain.
        # Keep the original planner for every other shape and topology.
        down_n128 = (
            config.tokens in (8, 20)
            and config.ep_world_size == 8 and config.tp_world_size == 8
            and config.block_dim == 32
            and (config.hidden, config.latent, config.intermediate) == (7168, 3584, 3072)
            and (config.routed_experts, config.n_activated_experts, config.shared_experts) == (224, 16, 2)
            and config.expert_tile_n == 256
            and config.wave_m_groups == 8 and config.combine_workers == 8
            and config.shared_sync_protocol == "barrier"
            and config.routed_gmm_impl == "standalone" and config.w2_layout == "nk_format50"
        )
        # T8-only panel experiment on the independently retained N128 path.
        # 3xK1024 uses506880B L1 and grows the B DMA from64KiB to128KiB.
        down_wide_window = down_n128 and config.tokens == 8
        # Keep hidden quantization identical when selecting a routed M capacity.
        self.hidden_mx_pingpong = False
        self.latent_down_mx = QbmmMxMatmul(m_capacity=((config.tokens + 15) // 16) * 16, n=config.latent, k=config.hidden, block_dim=config.block_dim, tile_n_hint=128 if down_n128 else 0, k_l1_hint=1024 if down_wide_window else 0, l1_buffers_hint=3 if down_wide_window else 0)
        self.layout = UnifiedWorkspaceLayout.from_config(config, workspace_bytes=config.workspace_bytes)
        self.down_plan = require_down_streamk(config.tokens, config.hidden, config.latent, config.block_dim)
        self.router_plan = self.layout.router_plan
        self.protocol = EpCommProtocolConfig.for_topology(world_size=config.ep_world_size,
                                                      router_experts=config.routed_experts, tokens=config.tokens,
                                                      topk=config.n_activated_experts, expert_hidden=config.latent)
        self.accessor = ProviderAddressCommAccessor()
        self.dispatch = EpDispatchStages(self.protocol, self.accessor)
        # Latent path keeps normalized activations in MX form; BF16 object is legacy-only.
        self.rmsnorm = RmsNorm(dtype=dtypes.bfloat16)
        self.rmsnorm_mxquant = RmsNormMxQuant()
        # Only LatentUp retains the MX FP8 matmul path.
        self.latent_up_mx = QbmmMxMatmul(m_capacity=((config.tokens + 15) // 16) * 16, n=config.hidden, k=config.latent, block_dim=config.block_dim,)
        self.front = MegaMoeKernelConfig(tokens=config.tokens, hidden=config.hidden, expert_hidden=config.latent,
                                         experts=config.router_experts, active_experts=config.routed_experts,
                                         topk=config.n_activated_experts, route_scale=config.route_scale,
                                         block_dim=config.block_dim)

        geometry = dict(
            experts=config.local_experts, rows_per_expert=self.layout.expert_stride,
            tile_m=config.expert_tile_m, block_dim=config.block_dim,
            single_aiv_prologue=True, weight_layout=config.w2_layout,
            ub_depth=PRODUCTION_UB_WIDEN_DEPTH, b_depth=PRODUCTION_WEIGHT_L1_DEPTH,
            a_depth=3, scale_window_k=2048, interleave_b=True,
        )
        gmm1 = StandaloneGmmConfig(n=2 * config.intermediate, k=config.latent, **geometry)
        gmm2 = StandaloneGmmConfig(n=config.latent, k=config.intermediate, **geometry)
        # Each operand retains its full K scale span until the tile retires.
        # One slot fits some geometries where two full-K slots would not.
        full_span = max(gmm1.k, gmm2.k) // 64
        full_scale_bytes = 2 * full_span * (gmm1.tile_m + gmm1.tile_n)
        if gmm1.l1_bytes - gmm1.scale_l1_bytes + full_scale_bytes <= platform_hardware().l1_bytes:
            gmm1 = replace(gmm1, scale_window_k=0, scale_depth=1)
            gmm2 = replace(gmm2, scale_window_k=0, scale_depth=1)
        # With a narrower A tile, trade one A slot for a pair of B slots.
        # Keep B interleaving even and preserve the shared GMM1/GMM2 lease.
        extra_l1 = 2 * gmm1.tile_n * gmm1.tile_k - gmm1.tile_m * gmm1.a_window_k
        if max(gmm1.l1_bytes, gmm2.l1_bytes) + extra_l1 <= platform_hardware().l1_bytes:
            gmm1 = replace(gmm1, a_depth=gmm1.a_depth - 1, b_depth=gmm1.b_depth + 2)
            gmm2 = replace(gmm2, a_depth=gmm2.a_depth - 1, b_depth=gmm2.b_depth + 2)
        self.expert_resources = max((gmm1, gmm2), key=lambda cfg: cfg.scale_l1_groups)
        self.gmm1 = StandaloneMxfp4Gmm(gmm1)
        self.situ = SituMxWaveStage(intermediate=config.intermediate, beta=config.situ_beta, linear_beta=config.situ_linear_beta, high_precision=False,)
        self.gmm2_wave = StandaloneMxfp4Gmm(gmm2)
        self.expert_tile_m = config.expert_tile_m
        self.wave_m_groups = getattr(config, 'wave_m_groups', 1) or 1
        self.wave_rows = self.expert_tile_m * self.wave_m_groups
        self.dispatch.ready_m = self.expert_tile_m
        self.gmm1_pair_offset = config.intermediate // config.expert_tile_n
        self.situ_quads_per_mgroup = config.intermediate // SITU_QUAD_COLUMNS
        self.gmm2_tiles_per_mgroup = config.latent // config.expert_tile_n
        gmm1_tiles = 2 * self.situ_quads_per_mgroup
        gmm1_groups = (config.block_dim * 4 + gmm1_tiles - 1) // gmm1_tiles
        gmm2_groups = (config.block_dim + self.gmm2_tiles_per_mgroup - 1) // self.gmm2_tiles_per_mgroup
        self.groups_per_wave = max(gmm1_groups, gmm2_groups)
        aivs = config.block_dim * 2
        lanes_per_token = aivs // min(config.tokens, aivs)
        # Reserve one lane for Norm and keep each receive a contiguous,
        # 256-column-aligned transfer. The smallest group determines capacity.
        tiles = min(max(1, lanes_per_token - 1), config.latent // 256)
        while config.latent % (tiles * 256):
            tiles -= 1
        self.combine_column_tiles = tiles
        self.wave_ready_poll_limit = self.protocol.wave_ready_poll_limit

    def views(self, workspace):
        return _DirectWorkspaceViews(workspace, self.layout, self.down_plan, self.router_plan)

    @jit
    def router_aic(self, x, wg, workspace, *, producer_only=False):
        views = self.views(workspace)
        if self.router_plan is not None:
            stage_router_matmul_streamk(self.front, x, wg, views.router_partial, views.router_logits, aic_only_epilogue_sync=True, producer_only=producer_only)
        else:
            stage_router_matmul_streaming(self.front, x, wg, views.router_logits)
            # All TopK rows consume tiles from multiple AIC producers.
            cube_sync_block_arrive(PIPE.FIXPIPE, _ROUTER_STREAMK_AIC_FENCE_FLAG, mode=0)
            cube_sync_block_wait(PIPE.S, _ROUTER_STREAMK_AIC_FENCE_FLAG, mode=0)
            cube_sync_intra_arrive(PIPE.FIXPIPE, _ROUTER_STREAMK_AIC_TO_AIV_FLAG)
            cube_sync_intra_arrive(PIPE.FIXPIPE, _ROUTER_STREAMK_AIC_TO_AIV_FLAG + 16)


    @jit
    def front_aic(self, x, wg, w_latent_down, w_latent_down_scale, workspace):
        """Keep the original Router schedule; Down consumes original BF16 X."""
        self.router_aic(x, wg, workspace, producer_only=True)
        self.latent_down_aic(x, w_latent_down, w_latent_down_scale, workspace)

    @jit
    def _hidden_mxquant_pingpong_tile(self, x, workspace, scratch, task, slot_flag: int):
        """A full private slot is returned only after its q/scale MTE3 reads."""
        views = self.views(workspace)
        cols = self.hidden_mx_tile
        groups = cols // 32
        tiles_per_row = self.config.hidden // cols
        scale_gm = views.hidden_scale.view((self.layout.front_rows, self.config.hidden // 32))
        src = reinterpret(reinterpret(scratch, shape=(2 * cols,), offset=0), dtypes.bfloat16, shape=(1, cols))
        q = reinterpret(reinterpret(scratch, shape=(cols,), offset=2 * cols), dtypes.float8_e4m3fn, shape=(cols,))
        scale = reinterpret(scratch, shape=(32,), offset=3 * cols)
        amax = reinterpret(reinterpret(scratch, shape=(256,), offset=3 * cols + 32), dtypes.int32, shape=(64,))
        # Initial credit or the previous use's actual completed output DMA.
        vec_sync_wait(PIPE.MTE3, PIPE.MTE2, slot_flag)
        row = task // tiles_per_row
        column = task % tiles_per_row
        mem_copy(src, tile_slice(x, (1, cols), (row, column)))
        vec_sync_notify(PIPE.MTE2, PIPE.V, 0)
        vec_sync_wait(PIPE.MTE2, PIPE.V, 0)
        mx_quantize_row(q, scale, amax, src.view((cols,)), cols)
        vec_sync_notify(PIPE.V, PIPE.MTE3, 1)
        vec_sync_wait(PIPE.V, PIPE.MTE3, 1)
        mem_copy(tile_slice(views.hidden_q, (1, cols), (row, column)), q.view(1, cols))
        mem_copy(tile_slice(scale_gm, (1, groups), (row, column)), scale[0:groups,].view(1, groups))
        # No immediate wait: the next iteration uses the other disjoint slot.
        vec_sync_notify(PIPE.MTE3, PIPE.MTE2, slot_flag)

    @jit
    def _hidden_mxquant_pingpong_aiv0(self, x, workspace):
        cols = self.hidden_mx_tile
        tasks = self.config.tokens * (self.config.hidden // cols)
        workers = self.config.block_dim
        worker = get_block_idx()
        scratch_bytes = ((3 * cols + 32 + 256 + 255) // 256) * 256
        scratch0 = Buffer(MemLoc.UB, (scratch_bytes,), dtypes.uint8)
        scratch1 = Buffer(MemLoc.UB, (scratch_bytes,), dtypes.uint8)
        vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 2)
        vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 3)
        for task in dsl_range(worker, tasks, workers * 2):
            self._hidden_mxquant_pingpong_tile(x, workspace, scratch0, task, 2)
            if task + workers < tasks:
                self._hidden_mxquant_pingpong_tile(x, workspace, scratch1, task + workers, 3)
        # Consume both final credits, including an unused slot's initial credit.
        vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 2)
        vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 3)
        vec_sync_notify(PIPE.MTE3, PIPE.S, 0)
        vec_sync_wait(PIPE.MTE3, PIPE.S, 0)
        scalar.atomic_add(self.views(workspace).hidden_quant_done.ptr(0), Int32(1))

    @jit
    def hidden_mxquant_aiv0(self, x, workspace):
        """Original MXK32 math; one private UB root avoids extra logical IDs."""
        if get_subblock_dim() == 2 and get_subblock_id() == 0:
            if self.hidden_mx_pingpong:
                self._hidden_mxquant_pingpong_aiv0(x, workspace)
            else:
                views = self.views(workspace)
                cols = self.hidden_mx_tile
                groups = cols // 32
                tiles_per_row = self.config.hidden // cols
                scale_gm = views.hidden_scale.view((self.layout.front_rows, self.config.hidden // 32))
                tasks = self.config.tokens * tiles_per_row
                worker = get_block_idx()
                workers = self.config.block_dim
                scratch_bytes = ((3 * cols + 32 + 256 + 255) // 256) * 256
                scratch = Buffer(MemLoc.UB, (scratch_bytes,), dtypes.uint8)
                src = reinterpret(reinterpret(scratch, shape=(2 * cols,), offset=0), dtypes.bfloat16, shape=(1, cols))
                q = reinterpret(reinterpret(scratch, shape=(cols,), offset=2 * cols), dtypes.float8_e4m3fn, shape=(cols,))
                scale = reinterpret(scratch, shape=(32,), offset=3 * cols)
                amax = reinterpret(reinterpret(scratch, shape=(256,), offset=3 * cols + 32), dtypes.int32, shape=(64,))
                for task in dsl_range(worker, tasks, workers):
                    row = task // tiles_per_row
                    column = task % tiles_per_row
                    mem_copy(src, tile_slice(x, (1, cols), (row, column)))
                    vec_sync_notify(PIPE.MTE2, PIPE.V, 0)
                    vec_sync_wait(PIPE.MTE2, PIPE.V, 0)
                    mx_quantize_row(q, scale, amax, src.view((cols,)), cols)
                    vec_sync_notify(PIPE.V, PIPE.MTE3, 1)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, 1)
                    mem_copy(tile_slice(views.hidden_q, (1, cols), (row, column)), q.view(1, cols))
                    mem_copy(tile_slice(scale_gm, (1, groups), (row, column)), scale[0:groups,].view(1, groups))
                    vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 2)
                    vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 2)
                # A Scalar-visible completion edge precedes the current-launch vote.
                vec_sync_notify(PIPE.MTE3, PIPE.S, 0)
                vec_sync_wait(PIPE.MTE3, PIPE.S, 0)
                scalar.atomic_add(views.hidden_quant_done.ptr(0), Int32(1))

    @jit
    def latent_down_aic(self, x, w_latent_down, w_latent_down_scale, workspace):
        """FP8 MX Down after the current launch's32 AIV0 entrance producers."""
        views = self.views(workspace)
        if is_aic():
            quant_ready = acquire_generation(views.hidden_quant_done.ptr(0), Int32(self.hidden_quant_workers), self.wave_ready_poll_limit, cmp=CmpOp.GE)
            if not quant_ready:
                scalar.cube_store_bypass(views.error.ptr(1), Int32(36))
                scalar.cube_store_bypass(views.error.ptr(0), Int32(3))
        channel_rewind(reset_sync_id=False)
        self.latent_down_mx.run(views.hidden_q, views.hidden_scale, w_latent_down, w_latent_down_scale, views.routed_latent)

    @jit
    def route_and_down(self, x, bias, w_latent_down, w_latent_down_scale, workspace, ep, sequence):
        views = self.views(workspace)
        if self.router_plan is not None:
            stage_router_reduce(self.front, views.router_partial, views.router_logits)
            vec_sync_block_arrive(PIPE.MTE3, 14, mode=0)
            vec_sync_block_wait(PIPE.S, 14, mode=0)
        else:
            vec_sync_intra_wait(PIPE.MTE2, _ROUTER_STREAMK_AIC_TO_AIV_FLAG)
        stage_route_topk(self.front, bias, views.router_logits, views.topk_weights, views.topk_ids)
        if get_subblock_dim() == 2:
            vec_sync_notify(PIPE.MTE3, PIPE.MTE2, 6)
            vec_sync_wait(PIPE.MTE3, PIPE.MTE2, 6)
            self.dispatch.build_routes_from_topk(ep, views.topk_ids, views.groups, views.source_counts, views.error, sequence, block_dim=self.config.block_dim)
            vec_sync_all()
        channel_rewind(reset_sync_id=False)

    @jit
    def initialize_error_aiv(self, workspace):
        """Vector zero + partitioned MTE3 reset, matching AscendC's mechanism."""
        views = self.views(workspace)
        zero = Buffer(MemLoc.UB, (8, ), dtypes.int32)
        if get_subblock_dim() == 2:
            worker = get_block_idx() * 2 + get_subblock_id()
            workers = self.config.block_dim * 2
            with vf(mode='simd'):
                mask, _ = rr.update_mask(8, elem_bits=32)
                rr.vstore(zero, 0, rr.vdups(Int32(0), dtypes.int32, mask=mask), mask)
            _reset_region_aiv(views.error, zero, 8, worker, workers, 8)
            ready_zero = Buffer(MemLoc.UB, (256, ), dtypes.int32)
            with vf(mode='simd'):
                for offset in range_constexpr(0, 256, 64):
                    mask, _ = rr.update_mask(64, elem_bits=32)
                    rr.vstore(ready_zero, offset, rr.vdups(Int32(0), dtypes.int32, mask=mask), mask)
            _reset_region_aiv(views.shared_input_ready, ready_zero, 16, worker, workers, 256)
            _reset_region_aiv(views.hidden_quant_done, ready_zero, 16, worker, workers, 256)
            _reset_region_aiv(views.dispatch_m_ready, ready_zero, views.dispatch_m_ready.shape[0], worker, workers, 256)
            _reset_region_aiv(views.activation_m_ready, ready_zero, views.activation_m_ready.shape[0], worker, workers, 256)
            _reset_region_aiv(views.gmm1_tile_ready, ready_zero, views.gmm1_tile_ready.shape[0], worker, workers, 256)
            _reset_region_aiv(views.gmm2_tile_ready, ready_zero, views.gmm2_tile_ready.shape[0], worker, workers, 256)
            _reset_region_aiv(views.combine_tile_done, ready_zero, views.combine_tile_done.shape[0], worker, workers, 256)
            _reset_region_aiv(views.dispatch_token_done, ready_zero, views.dispatch_token_done.shape[0], worker, workers, 256)
        # The following input-phase boundary waits for these MTE3 writes.

    @jit
    def dispatch_aiv(self, ep, workspace, sequence):
        views = self.views(workspace)
        if get_subblock_dim() == 2:
            worker = get_block_idx() * 2 + get_subblock_id()
            workers = self.config.block_dim * 2
            self.dispatch.publish_token_inputs(ep, views.routed_latent, block_dim=self.config.block_dim)
            self.dispatch.finish_route_inputs(ep, views.groups, views.source_counts, views.error, sequence, block_dim=self.config.block_dim)
            # Counts must be visible before traversal; finish_route_inputs already handshook.
            vec_sync_all()
            vec_sync_block_arrive(PIPE.MTE3, 14, mode=0)
            vec_sync_block_wait(PIPE.S, 14, mode=0)
            dci()
            self._dispatch_experts(ep, views)

    @jit
    def _dispatch_experts(self, ep, views):
        if get_subblock_dim() == 2:
            index = Int32(0)
            for expert in dsl_range(self.config.local_experts):
                rows = views.groups[expert]
                for m0 in dsl_range(0, rows, self.expert_tile_m):
                    valid_m = min(self.expert_tile_m, rows - m0)
                    self.dispatch.pull_expert_routes(ep, views.expand_q, views.expand_scale, views.triplets,
                                                     views.source_counts, views.dispatch_m_ready, expert=expert, m0=m0,
                                                     row_begin=index * self.expert_tile_m,
                                                     valid_m=valid_m, block_dim=self.config.block_dim)
                    index = index + 1

    @jit
    def _gmm1_experts(self, w1, descale_w1, views, m_groups, resources, *, first_group, state, start_block):
        tiles = 2 * self.situ_quads_per_mgroup
        total = (m_groups - first_group) * tiles
        first_job = (get_block_idx() + self.config.block_dim - start_block) % self.config.block_dim
        cfg = self.gmm1.cfg
        b_start, pending, expert_cursor, group_begin, group_end = state
        last_ready_group = Int64(-1)
        for job in dsl_range(first_job, total, self.config.block_dim):
            # Locate the expert before applying the same tile permutation on all roles.
            index = job // tiles + first_group
            while index >= group_end and expert_cursor + 1 < self.config.local_experts:
                expert_cursor = expert_cursor + 1
                group_begin = group_end
                group_end = group_end + (views.groups[expert_cursor] + self.expert_tile_m - 1) // self.expert_tile_m
            expert = expert_cursor
            slice_begin = max(first_group, group_begin)
            slice_end = min(m_groups, group_end)
            slice_job = job - (slice_begin - first_group) * tiles
            m_tile, nt = _asc_expert_tile(slice_job, slice_end - slice_begin, tiles)
            index = slice_begin + m_tile
            m0 = (index - group_begin) * self.expert_tile_m
            row = index * self.expert_tile_m
            expert_rows = views.groups[expert]
            valid_m = min(self.expert_tile_m, expert_rows - m0)
            packed_weight_l2 = Int32(0)
            if get_subblock_dim() == 2 and get_subblock_id() == 0:
                # Retain packed W1 in cache when a later M group can reuse it.
                if m0 == 0 and expert_rows > 0 and expert_rows <= self.expert_tile_m:
                    packed_weight_l2 = Int32(4)
            if const_expr(cfg.scale_window_k == 0):
                # Weight scales do not use Dispatch payload or its READY count.
                self.gmm1.prefetch_full_b_scale(descale_w1, resources, expert, nt, concat_halves=True)
            if is_aic():
                if index != last_ready_group:
                    acquired = acquire_generation(views.dispatch_m_ready.ptr(index * 16), valid_m,
                                                  self.wave_ready_poll_limit, cmp=CmpOp.GE)
                    if not acquired:
                        cube_sync_all()
                    last_ready_group = index
                if pending == 15:
                    _aiv1_epilogue_event(PIPE.S, 27, True, False)
                    pending = pending - 1
                pending = pending + 1
            self.gmm1.stage_tensor_job_actual_m(
                views.expand_q, views.expand_scale, w1, descale_w1, views.gate_up,
                expert=expert, n_tile=nt, a_row_tile=index, out_row_tile=index,
                b_start=b_start, ub_start=0, resources=resources, concat_halves=True, valid_m=valid_m,
                b_scale_prefetched=(cfg.scale_window_k == 0),
                packed_weight_l2=packed_weight_l2,
            )
            b_start = (b_start + cfg.k_tiles) % cfg.b_depth
            if is_aic():
                _aiv1_epilogue_event(PIPE.FIXPIPE, 26, True, True)
            if get_subblock_dim() == 2 and get_subblock_id() == 1:
                channel_rewind(reset_sync_id=False)
                _aiv1_epilogue_event(PIPE.MTE2, 10, False, False)
                if valid_m > 0:
                    self.situ.stage_concat_rows(views.gate_up, views.activated_q, views.activated_scale,
                                                row=row, tile=nt, valid_m=valid_m, tile_m=self.expert_tile_m)
                _aiv1_epilogue_event(PIPE.MTE3, 11, False, True)
                vec_sync_notify(PIPE.MTE3, PIPE.S, 0)
                vec_sync_wait(PIPE.MTE3, PIPE.S, 0)
                scalar.atomic_add(views.activation_m_ready.ptr(index * 16), Int32(1))
        return b_start, pending, expert_cursor, group_begin, group_end

    @jit
    def _gmm2_experts(self, ep, sequence, w2, descale_w2, views, m_groups, resources, b_start,
                      *, first_group, state, start_block):
        tiles = self.gmm2_tiles_per_mgroup
        total = (m_groups - first_group) * tiles
        first_job = (get_block_idx() + self.config.block_dim - start_block) % self.config.block_dim
        cfg = self.gmm2_wave.cfg
        pending, expert_cursor, group_begin, group_end = state
        last_input_row = Int64(-1)
        for job in dsl_range(first_job, total, self.config.block_dim):
            index = job // tiles + first_group
            while index >= group_end and expert_cursor + 1 < self.config.local_experts:
                expert_cursor = expert_cursor + 1
                group_begin = group_end
                group_end = group_end + (views.groups[expert_cursor] + self.expert_tile_m - 1) // self.expert_tile_m
            expert = expert_cursor
            slice_begin = max(first_group, group_begin)
            slice_end = min(m_groups, group_end)
            slice_job = job - (slice_begin - first_group) * tiles
            m_tile, n_tile = _asc_expert_tile(slice_job, slice_end - slice_begin, tiles)
            index = slice_begin + m_tile
            m0 = (index - group_begin) * self.expert_tile_m
            row = index * self.expert_tile_m
            expert_rows = views.groups[expert]
            valid_m = min(self.expert_tile_m, expert_rows - m0)
            packed_weight_l2 = Int32(0)
            if get_subblock_dim() == 2 and get_subblock_id() == 0:
                # Split experts can reuse the same packed N/K weights in later M groups.
                if m0 == 0 and expert_rows > 0 and expert_rows <= self.expert_tile_m:
                    packed_weight_l2 = Int32(4)
            if is_aic():
                if row != last_input_row:
                    acquired = acquire_generation(views.activation_m_ready.ptr(index * 16), Int32(2 * self.situ_quads_per_mgroup),
                                                  self.wave_ready_poll_limit, cmp=CmpOp.GE)
                    if not acquired:
                        cube_sync_all()
                    last_input_row = row
                if pending == 15:
                    _aiv1_epilogue_event(PIPE.S, 25, True, False)
                    pending = pending - 1
                pending = pending + 1
            self.gmm2_wave.stage_tensor_job_actual_m(
                views.activated_q, views.activated_scale, w2, descale_w2, views.expert_output,
                expert=expert, n_tile=n_tile, a_row_tile=index, out_row_tile=index,
                b_start=b_start, ub_start=0, resources=resources, valid_m=valid_m,
                packed_weight_l2=packed_weight_l2,
            )
            if const_expr(cfg.k_tiles % cfg.b_depth != 0):
                b_start = (b_start + cfg.k_tiles) % cfg.b_depth
            if is_aic():
                _aiv1_epilogue_event(PIPE.FIXPIPE, 28, True, True)
            if get_subblock_dim() == 2 and get_subblock_id() == 1:
                channel_rewind(reset_sync_id=False)
                routes = load_combine_routes(views.triplets, row, valid_m, tile_m=self.expert_tile_m)
                _aiv1_epilogue_event(PIPE.MTE2, 12, False, False)
                if valid_m > 0:
                    send_combine_tile(
                        ep, views.expert_output, views.triplets, views.error, sequence,
                        row=row, valid_m=valid_m, nt=n_tile, config=self.protocol, accessor=self.accessor,
                        routes=routes, batch_rows=self.expert_tile_m, publish_row_ready=False,
                    )
                _aiv1_epilogue_event(PIPE.MTE3, 9, False, True)
        return b_start, pending, expert_cursor, group_begin, group_end

    @jit
    def load_expert_group_count(self, workspace, count_offset):
        views = self.views(workspace)
        dci()
        m_groups = Int32(0)
        # The existing front vote retires all current-launch counts and cleanup.
        # Error disables the seed even if some workers published a partial count.
        if scalar.load_bypass(views.error.ptr(0)) == 0:
            m_groups = scalar.load_bypass(views.dispatch_token_done.ptr(count_offset))
        return m_groups

    @jit
    def dispatch_first_expert_wave(self, ep, workspace, m_groups, front_roles, dispatch_scratch):
        expert, row, owner = Int32(0), Int32(0), Int32(0)
        if get_subblock_dim() == 2 and get_subblock_id() == 1:
            first_wave_end = min(m_groups, self.groups_per_wave)
            if first_wave_end > 0:
                expert, row, owner, _ = front_roles.dispatch_wave32(
                    ep, self.views(workspace), Int32(0), first_wave_end, (expert, row, owner),
                    worker=get_block_idx(), seed=True, scratch=dispatch_scratch,
                )
        return expert, row, owner

    @jit
    def expert_pipelined_stages(self, ep, sequence, w1, w2, descale_w1, descale_w2, workspace, *,
                                front_roles, first_routed_block, m_groups, dispatch_state, dispatch_scratch):
        views = self.views(workspace)
        # A failure signaled while preparing the seed must suppress later remote work.
        if scalar.load_bypass(views.error.ptr(0)) != 0:
            m_groups = Int32(0)
        resources = StandalonePipelineResources(self.expert_resources)
        pending_gmm1, pending_gmm2 = self._interleave_expert_waves(
            ep, sequence, w1, w2, descale_w1, descale_w2, views, resources,
            m_groups, front_roles, first_routed_block, dispatch_state, dispatch_scratch,
        )
        # Retire Cube work before reusing its on-chip slots. The numbered
        # epilogue credits survive this boundary and drain at kernel exit.
        cube_sync_all()
        return pending_gmm1, pending_gmm2

    @jit
    def retire_wave_epilogue(self, pending_gmm1, pending_gmm2):
        if is_aic():
            for _ in dsl_range(pending_gmm1):
                _aiv1_epilogue_event(PIPE.S, 27, True, False)
            for _ in dsl_range(pending_gmm2):
                _aiv1_epilogue_event(PIPE.S, 25, True, False)

    @jit
    def _interleave_expert_waves(self, ep, sequence, w1, w2, descale_w1, descale_w2,
                                 views, resources, m_groups, front_roles, first_routed_block,
                                 dispatch_state, dispatch_scratch):
        groups_per_wave = self.groups_per_wave
        wave_count = (m_groups + groups_per_wave - 1) // groups_per_wave
        b_start = Int32(0)
        gmm1_tiles = 2 * self.situ_quads_per_mgroup
        gmm2_tiles = self.gmm2_tiles_per_mgroup
        pending_gmm1 = Int32(0)
        pending_gmm2 = Int32(0)
        expert1, begin1 = Int32(0), Int32(0)
        expert2, begin2 = Int32(0), Int32(0)
        end1 = (views.groups[0] + self.expert_tile_m - 1) // self.expert_tile_m
        end2 = end1
        dispatch_expert, dispatch_row, dispatch_owner = dispatch_state
        # Dispatch remains one wave ahead. Follow current GMM1 with the
        # previous wave's GMM2, then drain the only outstanding wave.
        for phase in dsl_range(1, wave_count + 2):
            send_first = min(phase * groups_per_wave, m_groups)
            send_end = min((phase + 1) * groups_per_wave, m_groups)
            current_first = min((phase - 1) * groups_per_wave, m_groups)
            current_end = min(phase * groups_per_wave, m_groups)
            previous_first = min(max(phase - 2, 0) * groups_per_wave, m_groups)
            # Derive both rotors from the original immediate-consume order so
            # moving GMM2 changes no tile's owner or within-stage ordering.
            start_block = (first_routed_block + current_first * (gmm1_tiles + gmm2_tiles)) % self.config.block_dim
            next_dispatch_group = send_end
            if get_subblock_dim() == 2 and get_subblock_id() == 1:
                next_dispatch_group = send_first
            next_compute_group = current_first
            while next_dispatch_group < send_end or next_compute_group < current_end:
                if get_subblock_dim() == 2 and get_subblock_id() == 1:
                    if next_dispatch_group < send_end:
                        dispatch_expert, dispatch_row, dispatch_owner, next_dispatch_group = front_roles.dispatch_wave32(
                            ep, views, next_dispatch_group, send_end,
                            (dispatch_expert, dispatch_row, dispatch_owner),
                            worker=get_block_idx(), seed=False, scratch=dispatch_scratch,
                        )
                if next_compute_group < current_end:
                    slice_end = current_end
                    if get_subblock_dim() == 2 and get_subblock_id() == 1:
                        # Only AIV1 alternates activation with next-wave Dispatch.
                        # Its per-expert rotor matches the full-wave tile mapping.
                        while next_compute_group >= end1 and expert1 + 1 < self.config.local_experts:
                            expert1 = expert1 + 1
                            begin1 = end1
                            end1 = end1 + (views.groups[expert1] + self.expert_tile_m - 1) // self.expert_tile_m
                        slice_end = min(end1, current_end)
                    b_start, pending_gmm1, expert1, begin1, end1 = self._gmm1_experts(
                        w1, descale_w1, views, slice_end, resources, first_group=next_compute_group,
                        state=(b_start, pending_gmm1, expert1, begin1, end1),
                        start_block=start_block,
                    )
                    start_block = (start_block + (slice_end - next_compute_group) * gmm1_tiles) % self.config.block_dim
                    next_compute_group = slice_end
            if previous_first < current_first:
                previous_block = (first_routed_block + previous_first * (gmm1_tiles + gmm2_tiles)
                                  + (current_first - previous_first) * gmm1_tiles) % self.config.block_dim
                b_start, pending_gmm2, expert2, begin2, end2 = self._gmm2_experts(
                    ep, sequence, w2, descale_w2, views, current_first, resources,
                    b_start, first_group=previous_first,
                    state=(pending_gmm2, expert2, begin2, end2),
                    start_block=previous_block,
                )
        return pending_gmm1, pending_gmm2

    @jit
    def combine_norm_aiv(self, ep, norm_weight, workspace):
        views = self.views(workspace)
        completed = Int32(0)
        if get_subblock_dim() == 2:
            payload_ready = scalar.load_bypass(views.error.ptr(0)) == 0
            worker = get_block_idx() * 2 + get_subblock_id()
            workers = self.config.block_dim * 2
            groups = min(self.config.tokens, workers)
            base_lanes, extra = workers // groups, workers % groups
            wide_end = extra * (base_lanes + 1)
            group, lane = Int64(0), Int64(0)
            if worker < wide_end:
                group = worker // (base_lanes + 1)
                lane = worker % (base_lanes + 1)
            else:
                group = extra + (worker - wide_end) // base_lanes
                lane = (worker - wide_end) % base_lanes
            tiles = self.combine_column_tiles
            width = self.config.latent // tiles
            norm_lane_reserved = int(tiles > 1)
            for token in dsl_range(group, self.config.tokens, groups):
                tile = lane - norm_lane_reserved
                if tile >= 0 and tile < tiles:
                    receive_combine_token_columns(
                        ep, views.topk_weights, views.combined, token, self.protocol,
                        self.accessor, payload_ready, tile=tile, width=width,
                    )
                    if const_expr(tiles > 1):
                        # The helper retires the output DMA before contributing.
                        scalar.atomic_add(views.combine_tile_done.ptr(token * 16), Int32(1))
                if lane == 0:
                    ready = Int32(1)
                    if const_expr(tiles > 1):
                        ready = acquire_generation(views.combine_tile_done.ptr(token * 16), Int32(tiles),
                                                   self.wave_ready_poll_limit, cmp=CmpOp.GE)
                    if ready:
                        self.rmsnorm_mxquant.run_token(views.combined, norm_weight, views.normed,
                                                      views.normed_scale, token, self.config.norm_eps)
                    else:
                        scalar.vec_store_bypass(views.error.ptr(0), Int32(DISPATCH_PROTOCOL_FATAL))
                    # Retire each owned token even if it reported an error.
                    # The caller drains its writes before contributing.
                    completed += Int32(1)
        return completed

    @jit
    def finish_combine_aiv(self, ep, sequence, workspace):
        """Publish the combine completion epoch."""
        views = self.views(workspace)
        if get_subblock_dim() == 2 and get_subblock_id() == 1 and (get_block_idx() == 0):
            stage_finish_combine_epoch(ep, config=self.protocol, accessor=self.accessor, sequence=sequence, error=views.error)

    @jit
    def lifecycle_barrier_aiv(self, ep, sequence, workspace, site=0, *, require_success=False):
        """Generation-qualified rank rendezvous for launch/retirement."""
        views = self.views(workspace)
        if get_subblock_dim() == 2:
            stage_lifecycle_rendezvous(ep, config=self.protocol, accessor=self.accessor, sequence=sequence, site=site,
                                       error=views.error, block_dim=self.config.block_dim, require_success=require_success)


    @jit
    def latent_up_aic(self, w_latent_up, w_latent_up_scale, workspace, *, prefetched_b=None):
        views = self.views(workspace)
        self.latent_up_mx.run(views.normed, views.normed_scale, w_latent_up, w_latent_up_scale, views.routed_output,
                              prefetched_b=prefetched_b)
        return views.routed_output


__all__ = [
    'LANES_F32', 'NEG_SENTINEL', 'IDX_SENTINEL', 'sigmoid_with_bias', 'mask_inactive_suffix', 'topk_router',
    'MegaMoeKernelConfig', 'stage_route_topk', 'stage_router_matmul_streaming', 'stage_router_matmul_streamk',
    'stage_router_reduce', 'stage_latent_down_reduce', 'EpDispatchStages',
    'stage_finish_combine_epoch', 'stage_lifecycle_rendezvous', 'ProductionRoutedStages'
]
