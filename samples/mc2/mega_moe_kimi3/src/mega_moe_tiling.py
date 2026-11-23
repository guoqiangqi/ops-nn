# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You may not use this file except in
# compliance with the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS,
# WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT
# LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
# PURPOSE. See LICENSE in the root of the software repository for the full text.

"""Unified host-side tiling and scheduling for the Kimi3 MegaMoE kernel."""

from __future__ import annotations

import os
from dataclasses import dataclass
from math import isqrt
from typing import Iterable

import torch

import cannbotdsl as dsl
from cannbotdsl import dtypes, get_mem_size

# Common constants
ALIGN = 16
K256_BYTES = 256
K512_BYTES = 512
L1_SINGLE_SIZE_LIMIT = 48 * 1024
MIN_TAIL_BLOCK_SIZE = 4096
DOUBLE_BUFFER_SIZE = 2

# Grouped MXFP4 / arch35 mirror constants
BASE_M = 256
BASE_N = 256
HOST_BASE_K = 64
KB_L1 = HOST_BASE_K * 4
L0_K = 128
A_L1_BYTES = 80 * 1024
WEIGHT_L1_SLOT_BYTES = 256 * 256
SCALE_L1_SLOT_BYTES = 32 * 1024
UB_MTE2_DEPTH = 4
UB_WIDEN_DEPTH = 4
WEIGHT_L1_DEPTH = 2
A_L1_DEPTH = 2
SCALE_L1_DEPTH = 2
L0_DEPTH = 2
L0C_DEPTH = 1

# Production ring depths used by StandaloneGmmConfig
PRODUCTION_WEIGHT_L1_DEPTH = 4
PRODUCTION_UB_WIDEN_DEPTH = 4

# Scheduling policy constants
COMBINE_PARTITION = "striped"
SITU_QUAD_COLUMNS = 256
GMM1_MIN_LOGICAL_TILES_PER_CORE = 4
MEASURED_WAVE_M_GROUPS = 8

# Launch configuration constants
AUTO_BLOCK_DIM = 0
_SUPPORTED_EP_WORLD_SIZES = (2, 4, 8, 16, 32, 64, 128)
_SUPPORTED_TP_WORLD_SIZES = (2, 4, 8)

# Unified workspace layout constants
WORKSPACE_ALIGNMENT = 512
CONTROL_CACHE_LINE_BYTES = 64
PROVIDER_PREFIX_BYTES = 60 * 1024
WORKSPACE_REGIONS = (
    "routed_latent", "router_logits", "topk_ids",
    "topk_weights", "route_metadata", "source_counts",
    "compact_triplet", "expand_q", "expand_scale",
    "hidden_q", "hidden_scale",
    "expert_gate_up", "expert_activated", "expert_output",
    "combined_latent", "normed_latent", "normed_scale", "routed_output", "shared_gathered",
    "shared_gate_up", "shared_activated", "shared_output",
)
_DTYPE_BYTES = {"uint8": 1, "int8": 1, "float8_e4m3fn": 1, "bfloat16": 2, "int32": 4, "int64": 8, "float32": 4}
_DSL_DTYPES = {
    "uint8": dtypes.uint8, "int8": dtypes.int8,
    "float8_e4m3fn": dtypes.float8_e4m3fn,
    "bfloat16": dtypes.bfloat16, "int32": dtypes.int32,
    "int64": dtypes.int64,
    "float32": dtypes.float32,
}
_UINT64_MAX = (1 << 64) - 1


# Compile-target platform fallback
#
# ``get_platform_info`` reads a live CANN runtime, so operator-packaging
# hosts without an NPU see an empty/zero snapshot. cannbot-dsl 0.7.x already
# serves static per-arch on-chip capacities through ``get_mem_size`` (keyed
# by the compile target and transcribed from CANN's data/platform_config
# ini for the arch's canonical SoC); the AIC/AIV core counts below are the
# values ``rtGetSocSpec`` serves on the production dav-3510 SKU. Together
# they let AOT build-time tiling see the target platform exactly as live,
# unclamped production hardware reports it.
#
# Canonical (cube_cores, vector_cores) per compile-target arch. NpuArch
# alone does not identify unique counts: the 3510 family spans SKUs with
# 4–36 cube cores (data/platform_config/Ascend950PR_9599.ini is the 36-core
# top bin), while production Kimi3 boxes report 32 cube / 64 vector cores.
# Baking the 36-core bin would oversubscribe the production grid and breaks
# the down-StreamK geometry (require_down_streamk), so the production SKU
# is pinned explicitly. On-chip memory sizes are identical across the
# family, matching cannbotdsl.ops.info._ARCH_MEM_SIZES.
_ARCH_CORE_COUNTS = {
    "dav-3510": (32, 64),  # production dav-3510 SKU, per rtGetSocSpec
}


def compile_target_arch() -> str:
    """Bisheng ``--npu-arch`` spelling for the current compile target.

    The AOT builder pins ``CANNBOTDSL_NPU_ARCH`` to the build target while
    collecting operators, so cross-compilation stays deterministic; outside
    AOT builds the live SoC detection wins, then the DSL default arch.
    """
    try:
        from cannbotdsl.core.toolchain.ascendc import resolve_npu_arch

        return resolve_npu_arch()
    except Exception:
        pass
    arch = os.environ.get("CANNBOTDSL_NPU_ARCH", "").strip().lower().replace("_", "-")
    if arch:
        return arch
    try:
        from cannbotdsl import get_platform_info

        detected = get_platform_info().npu_arch
    except Exception:
        detected = ""
    return detected or "dav-3510"


def static_core_counts(arch: str) -> tuple[int, int] | None:
    """Return the canonical ``(cube_cores, vector_cores)`` for ``arch``.

    Returns None for arches without a canonical entry, preserving the
    live-runtime error path on unknown targets.
    """
    return _ARCH_CORE_COUNTS.get(arch.strip().lower())


# Hardware snapshot
@dataclass(frozen=True)
class MatmulV3Hardware:
    l1_bytes: int
    l0a_bytes: int
    l0b_bytes: int
    l0c_bytes: int
    cube_cores: int
    ub_bytes: int = 0

    @classmethod
    def from_platform(cls):
        """Return a live platform snapshot, or the compile-target snapshot.

        In cannbot-dsl 0.7.x ``get_mem_size`` returns a static architecture table
        and may report non-zero capacities even when no NPU is present, so the
        availability decision is based on whether ``get_platform_info`` succeeds.
        On hosts without an NPU (AOT build boxes) the AIC core count falls back
        to the compile target's canonical core counts, keeping the snapshot
        identical to live, unclamped target hardware.
        """
        try:
            from cannbotdsl import get_platform_info
            info = get_platform_info()
        except Exception:
            info = None
        cube_cores = int(getattr(info, "cube_core_num", 0))
        if cube_cores <= 0:
            counts = static_core_counts(compile_target_arch())
            if counts is None:
                return cls(0, 0, 0, 0, 0, 0)
            cube_cores = counts[0]
        return cls(
            l1_bytes=int(get_mem_size("l1")),
            l0a_bytes=int(get_mem_size("l0a")),
            l0b_bytes=int(get_mem_size("l0b")),
            l0c_bytes=int(get_mem_size("l0c")),
            cube_cores=cube_cores,
            ub_bytes=int(get_mem_size("ub")),
        )

    @property
    def available(self) -> bool:
        return all(value > 0 for value in (self.l1_bytes, self.l0a_bytes, self.l0b_bytes, self.l0c_bytes, self.cube_cores,))


def platform_hardware() -> MatmulV3Hardware:
    return MatmulV3Hardware.from_platform()


def require_hardware(hardware: MatmulV3Hardware) -> MatmulV3Hardware:
    if not hardware.available:
        raise RuntimeError("MatmulV3 tiling requires CANN platform information; " "get_mem_size/get_platform_info returned an unavailable snapshot")
    return hardware


# Common geometry helpers
def ceil_div(value: int, divisor: int) -> int:
    if divisor <= 0:
        raise ValueError("divisor must be positive")
    return (value + divisor - 1) // divisor


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return ceil_div(value, alignment) * alignment


def align_down(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return value // alignment * alignment


def partial_shape(block_dim: int, tile_m: int, tile_n: int) -> tuple[int, int]:
    return block_dim * tile_m, tile_n


def partial_bytes(block_dim: int, tile_m: int, tile_n: int, item_bytes: int = 4) -> int:
    rows, cols = partial_shape(block_dim, tile_m, tile_n)
    return rows * cols * item_bytes


def burst_count(valid_m: int, burst_base: int) -> int:
    return ceil_div(valid_m, burst_base)


def burst_tail(valid_m: int, burst_base: int) -> int:
    return valid_m - (burst_count(valid_m, burst_base) - 1) * burst_base


# MatmulV3 planner
@dataclass(frozen=True)
class MatmulV3Plan:
    tile_m: int
    tile_n: int
    tile_k: int
    k_l1: int
    a_resident: bool
    l0c_depth: int
    l0_depth: int
    l1_depth: int
    m_tiles: int
    n_tiles: int
    block_dim: int
    a_k_l1: int

    @property
    def tasks(self) -> int:
        return self.m_tiles * self.n_tiles

    @property
    def step_ka(self) -> int:
        return self.a_k_l1 // self.tile_k

    @property
    def step_kb(self) -> int:
        return self.k_l1 // self.tile_k

    @property
    def template(self) -> str:
        return "normal"

    @property
    def stream_k(self) -> bool:
        return False

    @property
    def l0c2out(self) -> str:
        return "on_the_fly"


def _align_down(value: int) -> int:
    return value // ALIGN * ALIGN


def _divisors_aligned(value: int, upper: int):
    return tuple(n for n in range(ALIGN, min(value, upper) + 1, ALIGN) if value % n == 0)


def _m_candidates(rows: int, upper: int):
    aligned_rows = align_up(rows, ALIGN)
    ceiling = max(ALIGN, min(aligned_rows, upper))
    seen = set()
    for blocks in range(1, (rows + ALIGN - 1) // ALIGN + 1):
        tile = min(ceiling, align_up((rows + blocks - 1) // blocks, ALIGN))
        if tile not in seen:
            seen.add(tile)
            yield tile, (rows + tile - 1) // tile


def _k_candidates(reduction: int, tile_m: int, tile_n: int, hardware: MatmulV3Hardware, dtype_bytes: int, l0_depth: int):
    max_k = min(hardware.l0a_bytes // (l0_depth * tile_m * dtype_bytes), hardware.l0b_bytes // (l0_depth * tile_n * dtype_bytes), reduction,)
    if max_k <= 0:
        return ()
    candidates = [reduction] if reduction <= max_k and reduction % ALIGN == 0 else []
    aligned = max_k // max(ALIGN, K256_BYTES // dtype_bytes)
    aligned *= max(ALIGN, K256_BYTES // dtype_bytes)
    candidates.extend(range(aligned, 0, -max(ALIGN, K256_BYTES // dtype_bytes)))
    candidates.extend((128, 64, 32, 16))
    return tuple(candidate for candidate in dict.fromkeys(candidates) if candidate <= max_k and reduction % candidate == 0)


def _l1_window(tile_m: int, tile_n: int, tile_k: int, reduction: int,
               hardware: MatmulV3Hardware, dtype_bytes: int,
               a_resident: bool, l1_depth: int,
               max_steps: int, extra_a_buffer_depth: int):
    resident_bytes = tile_m * reduction * dtype_bytes if a_resident else 0
    extra_a_bytes = (0 if a_resident else extra_a_buffer_depth * tile_m * tile_k * dtype_bytes)
    budget = hardware.l1_bytes - resident_bytes - extra_a_bytes
    if budget <= 0:
        return ()
    max_steps = min(max_steps, 8, reduction // tile_k)
    k_align_unit = max(ALIGN, K512_BYTES // dtype_bytes)
    k_align_256 = max(ALIGN, K256_BYTES // dtype_bytes)
    result = 0
    single_mte_size = 0
    for steps in range(1, max_steps + 1):
        k_l1 = steps * tile_k
        if reduction % k_l1:
            continue
        a_size = tile_m * k_l1 * dtype_bytes
        b_size = tile_n * k_l1 * dtype_bytes
        if (a_size + b_size) * l1_depth > budget:
            break
        if max(a_size, b_size) * l1_depth * DOUBLE_BUFFER_SIZE > hardware.l1_bytes:
            break
        cond_no_res = result == 0
        cond_k_align_256 = k_l1 % k_align_256 == 0
        cond_k_align = (result % k_align_unit != 0 and (cond_k_align_256 or single_mte_size < L1_SINGLE_SIZE_LIMIT))
        cond_mte_size = (result % k_align_unit == 0 and k_l1 % k_align_unit == 0 and single_mte_size < L1_SINGLE_SIZE_LIMIT)
        if cond_no_res or cond_k_align or cond_mte_size:
            result = k_l1
            single_mte_size = max(a_size, b_size)
    return (result,) if result else ()


def _balance_rate_with_tail(rows: int, cols: int, plan: MatmulV3Plan) -> float:
    total_round = plan.tasks
    cores = plan.block_dim
    main_round = -(-total_round // cores) - 1
    tail_tasks = total_round - cores * main_round
    total_tail_split = cores // tail_tasks if tail_tasks else cores
    base_m = rows if rows <= ALIGN else plan.tile_m
    base_n = cols if cols <= ALIGN else plan.tile_n
    if (main_round == 0 or base_m * base_n // total_tail_split < MIN_TAIL_BLOCK_SIZE):
        return (rows * cols / cores) / ((main_round + 1) * base_m * base_n)
    tail_sqrt = isqrt(total_tail_split)
    offset = (total_tail_split - tail_sqrt * tail_sqrt) // tail_sqrt + 1
    tail_round = 1.0 / (tail_sqrt * (tail_sqrt + offset - 1))
    return (rows * cols / cores) / ((main_round + tail_round) * base_m * base_n)


def _estimate_cost(rows: int, cols: int, reduction: int, plan: MatmulV3Plan, dtype_bytes: int) -> float:
    a_bytes = (
        min(plan.tasks, plan.block_dim) * plan.tile_m * reduction * dtype_bytes
        if plan.a_resident
        else plan.tasks * plan.tile_m * reduction * dtype_bytes
    )
    b_bytes = plan.m_tiles * cols * reduction * dtype_bytes
    transfer = max(1, plan.tile_n * plan.k_l1 * dtype_bytes)
    descriptor_penalty = 1.0 + 32768.0 / transfer
    live_rows = rows / (plan.m_tiles * plan.tile_m)
    rounds = (plan.tasks + plan.block_dim - 1) // plan.block_dim
    cube_bound_param = 1.0 / plan.tile_m + 1.0 / plan.tile_n
    balance_rate = _balance_rate_with_tail(rows, cols, plan)
    return ((a_bytes + b_bytes) * descriptor_penalty * rounds / plan.tasks * cube_bound_param / balance_rate / live_rows)


def plan_matmul_v3(
    rows: int,
    cols: int,
    reduction: int,
    block_dim: int,
    *,
    dtype_bytes: int = 2,
    accum_bytes: int = 4,
    hardware: MatmulV3Hardware | None = None,
    l0_depth: int = 1,
    l1_depth: int = 2,
    max_k_window_steps: int = 8,
    require_n_divisor: bool = True,
    extra_a_buffer_depth: int = 0,
    allow_a_resident: bool = True,
) -> MatmulV3Plan:
    """Return a resource-valid MatmulV3 plan for a dense MxK @ KxN op."""
    if min(rows, cols, reduction, block_dim, dtype_bytes, accum_bytes) <= 0:
        raise ValueError("matmul dimensions and byte widths must be positive")
    if l0_depth <= 0 or l1_depth <= 0 or extra_a_buffer_depth < 0:
        raise ValueError("buffer depth must be positive")
    if max_k_window_steps <= 0:
        raise ValueError("max_k_window_steps must be positive")
    hardware = require_hardware(hardware or platform_hardware())
    if block_dim > hardware.cube_cores:
        raise ValueError("block_dim exceeds available cube cores")

    max_axis = _align_down(isqrt(hardware.l0c_bytes // accum_bytes))
    if max_axis < ALIGN:
        raise ValueError("L0C cannot hold one aligned output tile")
    n_candidates = (_divisors_aligned(cols, max_axis) if require_n_divisor else range(ALIGN, min(cols, max_axis) + 1, ALIGN))
    best = None
    best_key = None
    for tile_m, m_tiles in _m_candidates(rows, max_axis):
        for tile_n in n_candidates:
            if tile_m * tile_n * accum_bytes > hardware.l0c_bytes:
                continue
            for tile_k in _k_candidates(reduction, tile_m, tile_n, hardware, dtype_bytes, l0_depth):
                resident_options = (False,)
                if allow_a_resident and m_tiles == 1:
                    resident_options = (True, False)
                for a_resident in resident_options:
                    windows = _l1_window(
                        tile_m, tile_n, tile_k, reduction, hardware,
                        dtype_bytes, a_resident, l1_depth,
                        max_k_window_steps, extra_a_buffer_depth,
                    )
                    for k_l1 in windows:
                        l0c_depth = max(1, min(2, hardware.l0c_bytes // (tile_m * tile_n * accum_bytes),),)
                        plan = MatmulV3Plan(
                            tile_m, tile_n, tile_k, k_l1, a_resident,
                            l0c_depth, l0_depth, l1_depth,
                            m_tiles, (cols + tile_n - 1) // tile_n,
                            block_dim, reduction if a_resident else k_l1,
                        )
                        key = (_estimate_cost(rows, cols, reduction, plan, dtype_bytes), rows % tile_m != 0, -k_l1, -tile_n, -tile_m,)
                        if best_key is None or key < best_key:
                            best, best_key = plan, key
    if best is None:
        raise ValueError(f"no MatmulV3 tile fits M={rows} N={cols} K={reduction}; " "check aligned dimensions and platform L0/L1 capacities")
    return best


def compatibility_constants(hardware: MatmulV3Hardware | None = None):
    hw = hardware or platform_hardware()
    return {"l1": hw.l1_bytes, "l0a": hw.l0a_bytes, "l0b": hw.l0b_bytes, "l0c": hw.l0c_bytes, "cube_cores": hw.cube_cores}


# StreamK common helpers
@dataclass(frozen=True)
class _StreamKBase:
    valid_m: int
    tile_m: int
    tile_n: int
    k_l1: int
    base_k: int
    k_owners: int
    aiv_per_core: int
    m_burst_base: int
    block_dim: int

    @property
    def reducer_count(self):
        return self.k_owners * self.aiv_per_core

    @property
    def m_burst_count(self):
        return burst_count(self.valid_m, self.m_burst_base)

    @property
    def m_burst_tail(self):
        return burst_tail(self.valid_m, self.m_burst_base)

    @property
    def partial_shape(self):
        return partial_shape(self.block_dim, self.tile_m, self.tile_n)

    @property
    def partial_bytes(self):
        return partial_bytes(self.block_dim, self.tile_m, self.tile_n)


def _streamk_m_burst_base(tokens: int, tile_n: int, k_owners: int, aiv_per_core: int) -> int:
    """Compute the M burst base used by the StreamK epilogue."""
    m_burst_alignment = max(1, (32 + tile_n - 1) // tile_n)
    reducer_count = k_owners * aiv_per_core
    rows_per_reducer = ceil_div(tokens, reducer_count)
    return align_up(rows_per_reducer, m_burst_alignment)


def _streamk_resource_check(
    tile_m: int, tile_n: int, base_k: int, k_l1: int,
    dtype_bytes: int, epilogue_ub_bytes: int,
    hardware: MatmulV3Hardware, block_dim: int,
) -> bool:
    """Return True if the StreamK plan fits on-chip resources."""
    if block_dim > hardware.cube_cores:
        return False
    if tile_m * tile_n * 4 > hardware.l0c_bytes:
        return False
    if tile_m * base_k * dtype_bytes * DOUBLE_BUFFER_SIZE > hardware.l0a_bytes:
        return False
    if tile_n * base_k * dtype_bytes * DOUBLE_BUFFER_SIZE > hardware.l0b_bytes:
        return False
    if (tile_m + tile_n) * k_l1 * dtype_bytes * DOUBLE_BUFFER_SIZE > hardware.l1_bytes:
        return False
    if hardware.ub_bytes > 0 and epilogue_ub_bytes > hardware.ub_bytes:
        return False
    return True


# Down StreamK planner
@dataclass(frozen=True)
class DownStreamKPlan(_StreamKBase):
    active_cores: int
    n_tiles: int
    owner_chunk_counts: tuple
    owner_chunk_offsets: tuple


def plan_down_streamk(tokens, hidden, latent, block_dim, *, hardware=None):
    """Derive the regular StreamK geometry for the down projection (bf16)."""
    base_n, k_l1, base_k, aiv_per_core = 256, 256, 64, 2
    if tokens <= 0 or latent <= 0 or hidden <= 0 or block_dim <= 0:
        return None

    m_tiles = 1
    n_tiles = (latent + base_n - 1) // base_n
    total_mn = m_tiles * n_tiles
    k_owners = None
    if total_mn <= block_dim // 2:
        if block_dim // 3 < m_tiles < block_dim // 2:
            m_tiles = block_dim // 2
        if block_dim // 3 < n_tiles < block_dim // 2:
            # Use the widest legal partition in the promoted range. For
            # example, half the grid need not divide the latent dimension.
            n_tiles = next(
                (count for count in range(block_dim // 2, n_tiles, -1)
                 if latent % (16 * count) == 0),
                n_tiles,
            )
        total_mn = m_tiles * n_tiles
    else:
        if total_mn > block_dim:
            return None
        tail_mn = total_mn % block_dim
        if tail_mn == 0:
            return None
        tentative_k_owners = block_dim // tail_mn
        if tentative_k_owners <= 0:
            return None
        sk_single_core_k = (hidden + tentative_k_owners - 1) // tentative_k_owners
        k_owners = (hidden + sk_single_core_k - 1) // sk_single_core_k

    if m_tiles != 1 or latent % n_tiles:
        return None
    tile_m = align_up(tokens, 16)
    tile_n = (latent + n_tiles - 1) // n_tiles
    if tile_n % 16:
        return None
    if k_owners is None:
        k_owners = block_dim // total_mn
    if k_owners <= 0:
        return None

    total_k_chunks = (hidden + base_k - 1) // base_k
    block_k_chunks = (total_k_chunks + k_owners - 1) // k_owners
    owner_chunk_offsets = tuple(owner * block_k_chunks for owner in range(k_owners))
    owner_chunk_counts = tuple(min(block_k_chunks, max(0, total_k_chunks - owner_chunk_offsets[owner])) for owner in range(k_owners))
    if not owner_chunk_counts or owner_chunk_counts[-1] <= 0:
        return None

    active_cores = total_mn * k_owners
    hw = platform_hardware() if hardware is None else hardware
    m_burst_base = _streamk_m_burst_base(tokens, tile_n, k_owners, aiv_per_core)
    epilogue_ub_bytes = m_burst_base * tile_n * (k_owners * 4 + 2)
    if not _streamk_resource_check(tile_m, tile_n, base_k, k_l1, 2, epilogue_ub_bytes, hw, block_dim):
        return None
    return DownStreamKPlan(
        tokens, tile_m, tile_n, k_l1, base_k, k_owners, aiv_per_core,
        m_burst_base, block_dim, active_cores, n_tiles,
        owner_chunk_counts, owner_chunk_offsets,
    )


def require_down_streamk(tokens, hidden, latent, block_dim):
    plan = plan_down_streamk(tokens, hidden, latent, block_dim)
    if plan is None:
        raise ValueError("down StreamK requires a compatible launch and tile plan")
    return plan


# Router StreamK planner
@dataclass(frozen=True)
class RouterStreamKPlan(_StreamKBase):
    valid_k: int
    total_k_chunks: int
    base_chunks_per_owner: int
    extra_chunk_owners: int

    @property
    def single_core_k(self):
        return ceil_div(self.valid_k, self.k_owners)

    @property
    def uniform_owner_chunks(self):
        return self.extra_chunk_owners == 0

    @property
    def max_chunks_per_owner(self):
        return self.base_chunks_per_owner + bool(self.extra_chunk_owners)

    @property
    def chunks_per_window(self):
        return self.k_l1 // self.base_k

    @property
    def windows_per_owner(self):
        return ceil_div(self.base_chunks_per_owner, self.chunks_per_window)


def plan_router_streamk(tokens, experts, hidden, block_dim, *, hardware=None):
    """Return the StreamK geometry for the FP32 router projection."""
    if min(tokens, experts, hidden, block_dim) <= 0:
        return None
    hw = platform_hardware() if hardware is None else hardware
    if block_dim > hw.cube_cores:
        return None
    if align_up(hidden, 256) < max(8192, block_dim * 256) // 4:
        return None
    check_m = ceil_div(tokens, 32)
    check_n = ceil_div(experts, 32)
    if check_m * check_n > block_dim // 2:
        return None
    if experts > 256 or experts % 16:
        return None

    tile_m = align_up(tokens, 16)
    tile_n = experts
    k_owners = block_dim
    native_single_core_k = ceil_div(hidden, k_owners)

    max_base_k = min(hw.l0a_bytes // (2 * tile_m * 4), hw.l0b_bytes // (2 * tile_n * 4), native_single_core_k,)
    base_k = align_down(max_base_k, 32)
    if base_k <= 0:
        return None
    total_k_chunks = ceil_div(hidden, base_k)
    if total_k_chunks < k_owners:
        return None
    base_chunks_per_owner = total_k_chunks // k_owners
    extra_chunk_owners = total_k_chunks % k_owners
    if extra_chunk_owners == 0:
        owner_k = base_chunks_per_owner * base_k
        k_l1 = owner_k if tile_m <= 64 else max(base_k, owner_k // 2)
    else:
        k_l1 = base_k
    if k_l1 % base_k:
        return None

    aiv_per_core = 2
    m_burst_base = _streamk_m_burst_base(tokens, tile_n, k_owners, aiv_per_core)
    epilogue_ub_bytes = m_burst_base * tile_n * (k_owners * 4 + 4)
    if not _streamk_resource_check(tile_m, tile_n, base_k, k_l1, 4, epilogue_ub_bytes, hw, block_dim):
        return None
    return RouterStreamKPlan(
        tokens, tile_m, tile_n, k_l1, base_k, k_owners,
        aiv_per_core, m_burst_base, block_dim, hidden,
        total_k_chunks, base_chunks_per_owner, extra_chunk_owners,
    )


def require_router_streamk(tokens, experts, hidden, block_dim):
    plan = plan_router_streamk(tokens, experts, hidden, block_dim)
    if plan is None:
        raise ValueError("router StreamK requires a compatible launch and tile plan")
    return plan


# Grouped MXFP4 schedule
def production_m_capacity(tokens: int, ep_size: int, *, reductions, hardware=None, max_m=None) -> int:
    """Static M capacity compatible with every expert-strided row origin."""
    if tokens <= 0 or ep_size <= 0:
        raise ValueError("tokens and ep_size must be positive")
    if not reductions or any(k <= 0 or k % KB_L1 for k in reductions):
        raise ValueError("reductions must be positive K256 multiples")
    if hardware is None:
        hardware = platform_hardware()
    stride = align_up(tokens * ep_size, 64)
    upper = min(stride, hardware.l0a_bytes // (L0_K * L0_DEPTH), hardware.l0c_bytes // (BASE_N * 4))
    if max_m is not None:
        upper = min(upper, max_m)
    if (BASE_N * L0_K * L0_DEPTH > hardware.l0b_bytes or PRODUCTION_UB_WIDEN_DEPTH * 3 * BASE_N * (KB_L1 // 2) // 2 > hardware.ub_bytes):
        raise ValueError("standalone N/K rings exceed platform L0B/UB capacity")
    candidates = []
    for m in range(16, upper + 1, 16):
        if stride % m:
            continue
        fits = True
        for k in reductions:
            l1_bytes = (PRODUCTION_WEIGHT_L1_DEPTH * BASE_N * KB_L1 + A_L1_DEPTH * m * KB_L1 + SCALE_L1_DEPTH * (m + BASE_N) * (k // 32))
            fits = fits and l1_bytes <= hardware.l1_bytes
        if fits:
            candidates.append(m)
    if not candidates:
        raise ValueError("no aligned standalone M tile fits the platform and expert stride")
    return next((m for m in candidates if m >= max(64, 2 * tokens)), candidates[-1])


@dataclass(frozen=True, slots=True)
class ScheduleResources:
    weight_l1: int
    a_l1: int
    scale_a_l1: int
    scale_b_l1: int
    l0a: int
    l0b: int
    l0c: int

    @property
    def l1_total(self) -> int:
        return self.weight_l1 + self.a_l1 + self.scale_a_l1 + self.scale_b_l1


def ka_l1_size(m_size: int, n_size: int) -> int:
    """Return the controller's dynamic A K-window for one basic block."""
    if m_size <= 0 or n_size <= 0:
        raise ValueError("M and N must be positive")
    m_align = align_up(m_size, 16)
    wanted_depth = ceil_div(n_size, m_align * 2)
    max_depth = A_L1_BYTES // (m_align * KB_L1)
    depth = max(1, min(wanted_depth, max_depth))
    return depth * KB_L1


def resources(m_size: int, n_size: int) -> ScheduleResources:
    """On-chip high-water for the custom MxA8W4 basic API."""
    ka = ka_l1_size(m_size, n_size)
    return ScheduleResources(
        weight_l1=WEIGHT_L1_DEPTH * WEIGHT_L1_SLOT_BYTES,
        a_l1=A_L1_DEPTH * align_up(m_size, 16) * ka,
        scale_a_l1=SCALE_L1_DEPTH * SCALE_L1_SLOT_BYTES,
        scale_b_l1=SCALE_L1_DEPTH * SCALE_L1_SLOT_BYTES,
        l0a=2 * 32 * 1024,
        l0b=2 * 32 * 1024,
        l0c=align_up(m_size, 16) * n_size * 4,
    )


# Scheduling policies (compile-time, no device operations)
def active_combine_workers(requested: int, tokens: int, available: int) -> int:
    """Return the number of workers which can own at least one token."""
    return min(requested, tokens, available)


def token_owner(token: int, tokens: int, workers: int) -> int:
    """Return the striped owner of ``token``."""
    if not 0 <= token < tokens:
        raise ValueError("token must be in [0, tokens)")
    if not 1 <= workers <= tokens:
        raise ValueError("workers must be in [1, tokens]")
    return token % workers


def quads_per_mgroup(intermediate: int) -> int:
    """SiTU credit units produced by one M-group of GMM1 output."""
    if (isinstance(intermediate, bool) or not isinstance(intermediate, int) or intermediate <= 0):
        raise ValueError("intermediate must be a positive integer")
    if intermediate % SITU_QUAD_COLUMNS:
        raise ValueError(f"intermediate must be a multiple of {SITU_QUAD_COLUMNS}")
    return intermediate // SITU_QUAD_COLUMNS


def default_wave_m_groups(*, block_dim: int, intermediate: int, latent: int, expert_tile_n: int,) -> int:
    """Pick the smallest wave that keeps both GMM1 and SiTU supplied."""
    gmm1_tiles = -(-(2 * intermediate) // expert_tile_n)
    gmm2_tiles = -(-latent // expert_tile_n)
    arch_bound = max(-(-(block_dim * GMM1_MIN_LOGICAL_TILES_PER_CORE) // gmm1_tiles), -(-block_dim // gmm2_tiles),)
    situ_bound = -(-block_dim // quads_per_mgroup(intermediate))
    return max(1, arch_bound, situ_bound, MEASURED_WAVE_M_GROUPS)


def plan_waves(group_counts, *, expert_tile_m: int, wave_m_groups: int):
    """Partition per-expert row counts into waves of M-group segments."""
    waves, current = [], []
    for expert, rows in enumerate(group_counts):
        if isinstance(rows, bool) or not isinstance(rows, int):
            raise ValueError("group counts must be non-negative integers")
        if rows < 0:
            raise ValueError("group counts must be non-negative integers")
        for m0 in range(0, rows, expert_tile_m):
            current.append((expert, m0, min(expert_tile_m, rows - m0)))
            if len(current) == wave_m_groups:
                waves.append(tuple(current))
                current = []
    if current:
        waves.append(tuple(current))
    return tuple(waves)


def wave_rows(*, expert_tile_m: int, wave_m_groups: int) -> int:
    """Row capacity of one ring slot."""
    if (isinstance(expert_tile_m, bool) or not isinstance(expert_tile_m, int) or expert_tile_m <= 0):
        raise ValueError("expert_tile_m must be a positive integer")
    if (isinstance(wave_m_groups, bool) or not isinstance(wave_m_groups, int) or wave_m_groups <= 0):
        raise ValueError("wave_m_groups must be a positive integer")
    return expert_tile_m * wave_m_groups


def wave_quad_jobs(*, wave_m_groups: int, intermediate: int) -> int:
    """SiTU credit units in one full wave."""
    return wave_m_groups * quads_per_mgroup(intermediate)


def _platform_info(ref=None):
    # 延迟查询平台；若传入 NPU tensor 则从其 stream 获取快照。
    try:
        from cannbotdsl import get_platform_info
    except (ImportError, ModuleNotFoundError):
        return None
    if ref is not None and getattr(ref, "device", None) is not None:
        device = ref.device
        if device.type in ("npu", "privateuseone"):
            npu = getattr(torch, "npu", None)
            if npu is not None:
                device_index = device.index
                if device_index is None:
                    try:
                        device_index = npu.current_device()
                    except RuntimeError:
                        device_index = None
                if device_index is not None:
                    try:
                        stream = npu.current_stream(device_index)
                        return get_platform_info(stream=stream)
                    except Exception:
                        pass
    return get_platform_info()


def resolve_block_dim(block_dim=AUTO_BLOCK_DIM, *, platform_info=None, ref=None) -> int:
    """将 AUTO_BLOCK_DIM 解析为实际核数，用于 workspace、分核与 JIT cache key。"""
    if block_dim is not None and (isinstance(block_dim, bool) or not isinstance(block_dim, int)):
        raise TypeError("block_dim must be an integer or None")
    if block_dim is not None and block_dim < 0:
        raise ValueError("block_dim must be >= 0 (0 selects all available cores)")
    info = _platform_info(ref) if platform_info is None else platform_info
    if block_dim is None or block_dim == AUTO_BLOCK_DIM:
        cube = int(getattr(info, "cube_core_num", 0))
        vector = int(getattr(info, "vector_core_num", 0))
        if cube <= 0 or vector < 2:
            # AOT build hosts have no NPU runtime; take the compile target's
            # canonical AIC/AIV counts instead.
            counts = static_core_counts(compile_target_arch())
            if counts is not None:
                cube, vector = counts
        if cube <= 0 or vector < 2:
            raise RuntimeError("automatic block_dim requires a valid AIC/AIV platform snapshot")
        block_dim = min(cube, vector // 2)
    validate_block_dim(block_dim, platform_info=info, ref=ref)
    return block_dim


def validate_block_dim(block_dim: int, *, platform_info=None, ref=None) -> None:
    """Reject block_dim oversubscription without hard-coding core counts."""
    if isinstance(block_dim, bool) or not isinstance(block_dim, int):
        raise TypeError("block_dim must be an integer")
    if block_dim <= 0:
        raise ValueError("block_dim must be positive")
    info = _platform_info(ref) if platform_info is None else platform_info
    cube_cores = int(getattr(info, "cube_core_num", 0))
    if cube_cores > 0 and block_dim > cube_cores:
        raise ValueError(f"block_dim={block_dim} exceeds available Cube cores ({cube_cores})")
    vector_cores = int(getattr(info, "vector_core_num", 0))
    if vector_cores > 0 and block_dim * 2 > vector_cores:
        raise ValueError(f"block_dim={block_dim} requires {block_dim * 2} AIV cores, " f"but only {vector_cores} are available")


# Unified workspace layout
def _product(values: Iterable[int]) -> int:
    result = 1
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("workspace shapes require positive integer extents")
        result *= value
        if result > _UINT64_MAX:
            raise OverflowError("workspace shape exceeds uint64 address space")
    return result


def _stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    result, running = [0] * len(shape), 1
    for index in range(len(shape) - 1, -1, -1):
        result[index], running = running, running * shape[index]
    return tuple(result)


@dataclass(frozen=True)
class WorkspaceSubregion:
    name: str
    offset: int
    size_bytes: int
    payload_bytes: int
    dtype: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    logical_shape: tuple[int, ...] | None = None
    initialization: str = "none"

    @property
    def end(self) -> int:
        return self.offset + self.size_bytes


@dataclass(frozen=True)
class WorkspaceRegion:
    name: str
    offset: int
    size_bytes: int
    payload_bytes: int
    shape: tuple[int, ...]
    dtype: str
    alignment: int
    lifetime: tuple[str, str]
    stride: tuple[int, ...]
    logical_shape: tuple[int, ...] | None = None
    control_cache_lines: tuple[int, ...] = ()
    subregions: tuple[WorkspaceSubregion, ...] = ()

    @property
    def end(self) -> int:
        return self.offset + self.size_bytes

    @property
    def bytes(self) -> int:
        return self.payload_bytes

    @property
    def reserved(self) -> int:
        return self.size_bytes


def _metadata_subregions(
    routed_experts: int, local_experts: int, block_dim: int,
    max_m_groups: int, world_size: int, tokens: int, intermediate: int, latent: int, tp_world_size: int,
):
    specs = (
        ("direct_send_count", (routed_experts,)),
        ("direct_send_base", (routed_experts,)),
        ("direct_occurrence", (routed_experts,)),
        ("direct_group_count", (local_experts,)),
        ("direct_group_base", (local_experts,)),
        ("direct_mvalid", (16,)),
        ("direct_error", (16,)),
        # Publish wave plan once per block; per-core derivation risks deadlock.
        ("wave_mgroup_expert", (max_m_groups,)),
        ("wave_mgroup_m0", (max_m_groups,)),
        ("wave_meta", (16,)),
        ("dispatch_m_ready", (max_m_groups, 16)),
        ("dispatch_token_done", (max(world_size * tokens, tokens + 7 + tp_world_size), 16)),
        # Gate/up completion and activation readiness; expert rows stay live.
        ("gmm1_tile_ready", (max_m_groups * (2 * intermediate // 256), 16)),
        ("activation_m_ready", (max_m_groups, 16)),
        ("gmm2_tile_ready", (max_m_groups * (latent // 256), 16)),
        ("combine_tile_done", (tokens, 16)),
        # One-way shared input readiness: gathered X at 0, SiTU at 8.
        ("shared_input_ready", (16,)),
        # Hidden-MX quant completion; LatentDown waits for quant workers instead of the front grid barrier.
        ("hidden_quant_done", (16,)),
    )
    cursor, result = 0, []
    for name, shape in specs:
        cursor = align_up(cursor, WORKSPACE_ALIGNMENT)
        payload = _product(shape) * 4
        size = align_up(payload, WORKSPACE_ALIGNMENT)
        result.append(WorkspaceSubregion(name, cursor, size, payload, "int32", shape, _stride(shape), initialization="zero",))
        cursor += size
    return align_up(cursor, WORKSPACE_ALIGNMENT), tuple(result)


class UnifiedWorkspaceLayout:
    """Generate the direct-compact workspace contract."""

    def __init__(
        self, *, tokens: int, hidden: int = 7168, latent: int = 3584,
        intermediate: int = 3072, routed_experts: int = 896,
        activated_experts: int = 16, shared_experts: int = 2,
        ep_world_size: int = 32, tp_world_size: int = 8,
        block_dim: int = AUTO_BLOCK_DIM, workspace_bytes: int | None = None,
        pipelined_wave: bool = True, wave_m_groups: int = 1,
        expert_tile_m: int = 64,
    ):
        block_dim = resolve_block_dim(block_dim)
        # Keep only workspace-local checks; external scalars are validated upstream.
        if latent % 32:
            raise ValueError("latent must be divisible by the MX scale group 32")
        if not isinstance(pipelined_wave, bool):
            raise TypeError("pipelined_wave must be bool")

        self.tokens, self.hidden, self.latent = tokens, hidden, latent
        self.intermediate = intermediate
        self.routed_experts, self.activated_experts = routed_experts, activated_experts
        self.router_experts = ((routed_experts + 63) // 64) * 64
        self.shared_experts = shared_experts
        self.ep_world_size, self.tp_world_size = ep_world_size, tp_world_size
        self.block_dim = block_dim
        self.down_plan = plan_down_streamk(tokens, hidden, latent, block_dim)
        self.router_plan = None  # Experiment: always use the existing ordinary M/N Router path.
        self.local_experts = routed_experts // ep_world_size
        self.route_capacity = tokens * ep_world_size * min(self.local_experts, activated_experts)
        self.front_rows = align_up(tokens, 32)
        self.router_rows = self.front_rows
        self.shared_gathered_tokens = tokens * tp_world_size
        self.shared_rows = align_up(self.shared_gathered_tokens, 32)
        self.shared_local_intermediate = shared_experts * intermediate // tp_world_size
        self.expert_stride = align_up(tokens * ep_world_size, expert_tile_m)
        self.pipelined_wave = pipelined_wave
        self.wave_m_groups = wave_m_groups
        self.expert_tile_m = expert_tile_m
        self.wave_rows = expert_tile_m * wave_m_groups
        # All local experts share one compact sequence of M groups. Each expert
        # may leave at most M-1 tail rows, so round the total route upper bound
        # plus those tails down to a whole number of groups. Keep the previous
        # capacity when it is already smaller, including the small-EP cases.
        expert_strided_rows = self.local_experts * self.expert_stride
        compact_rows = (self.route_capacity + self.local_experts * (expert_tile_m - 1)) // expert_tile_m * expert_tile_m
        self.routed_rows = min(expert_strided_rows, compact_rows)
        self.max_m_groups = self.routed_rows // expert_tile_m
        # After a group's activation readiness is published, GMM2 may overwrite
        # that same group's Gate/Up rows. Both views retain this physical pitch.
        self.expert_output_pitch = max(2 * intermediate, latent)

        metadata_bytes, metadata_subs = _metadata_subregions(
            routed_experts, self.local_experts, block_dim, self.max_m_groups,
            ep_world_size, tokens, intermediate, latent, tp_world_size,
        )
        regions, cursor = [], 0

        def add(name, shape, dtype, lifetime, *, logical_shape=None, payload_bytes=None, subregions=(), control_lines=(), stride=None):
            nonlocal cursor
            cursor = align_up(cursor, WORKSPACE_ALIGNMENT)
            shape = tuple(shape)
            payload = (_product(shape) * _DTYPE_BYTES[dtype] if payload_bytes is None else payload_bytes)
            size = align_up(payload, WORKSPACE_ALIGNMENT)
            region = WorkspaceRegion(
                name, cursor, size, payload, shape, dtype, WORKSPACE_ALIGNMENT,
                lifetime, _stride(shape) if stride is None else tuple(stride),
                None if logical_shape is None else tuple(logical_shape),
                tuple(cursor + line for line in control_lines), tuple(subregions),
            )
            regions.append(region)
            cursor += size
            return region

        t, tr, h, eh, inter = tokens, self.front_rows, hidden, latent, intermediate
        routed_rows = self.routed_rows
        scale_physical = align_up(eh // 32, 16)
        gathered, local_i = self.shared_gathered_tokens, self.shared_local_intermediate

        add("routed_latent", (tr, eh), "bfloat16", ("front", "dispatch"))
        add("router_logits", (tr, self.router_experts), "float32", ("front", "topk"),)
        add("topk_ids", (t, activated_experts), "int32", ("topk", "combine"))
        add("topk_weights", (t, activated_experts), "float32", ("topk", "combine"))
        add("route_metadata", (metadata_bytes,), "uint8", ("dispatch", "routed_done"),
            subregions=metadata_subs,
            control_lines=tuple(sub.offset for sub in metadata_subs))
        # Compact expert/source counts; per-task completion records were removed.
        add("source_counts", (self.local_experts * ep_world_size,), "int32", ("dispatch", "routed_done"), logical_shape=(self.local_experts, ep_world_size),)
        add("compact_triplet", (routed_rows, 8), "int32", ("dispatch", "combine"), logical_shape=(routed_rows, 3))
        add("expand_q", (routed_rows, eh), "uint8", ("dispatch", "gmm1"))
        add("expand_scale", (routed_rows, scale_physical // 2, 2), "uint8", ("dispatch", "gmm1"), logical_shape=(routed_rows, eh // 64, 2))
        # Fused AIV MX quantization result consumed by LatentDown copy engines.
        add("hidden_q", (tr, h), "float8_e4m3fn", ("front", "latent_down"))
        add("hidden_scale", (tr, h // 64, 2), "uint8", ("front", "latent_down"), logical_shape=(tr, h // 64, 2))
        # Gate/Up and GMM2 output share compact M-group storage. A group is
        # released for output only after all of its activation quads complete.
        gate_up_rows = routed_rows
        expert_result_bytes = routed_rows * self.expert_output_pitch * 2
        gate_up_bytes = expert_result_bytes
        # Reuse front-stage StreamK scratch at the larger size; partials stay disjoint until retire.
        front_partial_bytes = self.down_plan.partial_bytes if self.down_plan is not None else 0
        if self.router_plan is not None:
            front_partial_bytes += self.router_plan.partial_bytes
        gate_up_bytes = max(gate_up_bytes, front_partial_bytes)
        gate_up_region = add(
            "expert_gate_up", (gate_up_rows, 2 * inter), "bfloat16", ("front", "situ"),
            payload_bytes=gate_up_bytes, stride=(self.expert_output_pitch, 1),
        )

        activated_rows = routed_rows
        q_bytes = activated_rows * inter
        scale_bytes = activated_rows * (inter // 32)
        scale_offset = align_up(q_bytes, WORKSPACE_ALIGNMENT)
        activated_bytes = align_up(scale_offset + scale_bytes, WORKSPACE_ALIGNMENT)
        activated_subs = (
            WorkspaceSubregion("slot_activated_q", 0, align_up(q_bytes, WORKSPACE_ALIGNMENT), q_bytes,
                               "uint8", (activated_rows, inter),
                               _stride((activated_rows, inter))),
            WorkspaceSubregion("slot_activated_scale", scale_offset,
                               align_up(scale_bytes, WORKSPACE_ALIGNMENT), scale_bytes, "uint8",
                               (activated_rows, inter // 64, 2),
                               _stride((activated_rows, inter // 64, 2))),
        )
        add("expert_activated", (activated_bytes,), "uint8", ("situ", "gmm2"), payload_bytes=activated_bytes, subregions=activated_subs)
        # Alias the existing allocation without advancing cursor. Keeping the
        # Gate/Up pitch prevents one group's FIX output from crossing into a
        # different group that may still be running GMM1 on another core.
        regions.append(WorkspaceRegion(
            "expert_output", gate_up_region.offset,
            align_up(expert_result_bytes, WORKSPACE_ALIGNMENT), expert_result_bytes,
            (routed_rows, eh), "bfloat16", WORKSPACE_ALIGNMENT, ("gmm2", "return"),
            (self.expert_output_pitch, 1),
        ))
        add("combined_latent", (t, eh), "float32", ("combine", "norm"))
        add("normed_latent", (tr, eh), "float8_e4m3fn", ("norm", "latent_up"))
        add("normed_scale", (tr, eh // 64, 2), "uint8", ("norm", "latent_up"), logical_shape=(tr, eh // 64, 2))
        # LatentUp uses an aligned front-row capacity; only ``[:t]`` is consumed.
        add("routed_output", (tr, h), "bfloat16", ("latent_up", "join"))
        add("shared_gathered", (gathered, h), "bfloat16", ("shared_all_gather", "shared_gate_up"))
        add("shared_gate_up", (gathered, 2 * local_i), "bfloat16", ("shared_gate_up", "shared_situ"))
        add("shared_activated", (gathered, local_i), "bfloat16", ("shared_situ", "shared_down"))
        add("shared_output", (t, h), "bfloat16", ("shared_reduce_scatter", "join"))

        if tuple(region.name for region in regions) != WORKSPACE_REGIONS:
            raise AssertionError("canonical workspace region order drift")
        self.regions = tuple(regions)
        self._by_name = {region.name: region for region in regions}
        self.total_bytes = align_up(cursor, WORKSPACE_ALIGNMENT)
        if workspace_bytes is not None:
            self.validate_workspace_bytes(workspace_bytes)

    @classmethod
    def from_config(cls, config, *, workspace_bytes: int | None = None):
        return cls(
            tokens=config.tokens, hidden=config.hidden, latent=config.latent,
            intermediate=config.intermediate, routed_experts=config.routed_experts,
            activated_experts=config.n_activated_experts,
            shared_experts=config.shared_experts, ep_world_size=config.ep_world_size,
            tp_world_size=config.tp_world_size, block_dim=config.block_dim,
            workspace_bytes=workspace_bytes,
            # Wave pipeline is the only routed schedule, so ring geometry is fixed.
            pipelined_wave=True,
            wave_m_groups=getattr(config, "wave_m_groups", 0) or 1,
            expert_tile_m=getattr(config, "expert_tile_m", 64),
        )

    @property
    def routed_execution_supported(self) -> bool:
        return (
            8 <= self.tokens <= 256 and self.hidden % 128 == 0
            and self.latent % 256 == 0 and self.intermediate % 256 == 0
            and self.routed_experts >= self.activated_experts
            and self.activated_experts == 16
            and self.ep_world_size in _SUPPORTED_EP_WORLD_SIZES
        )

    def region(self, name: str) -> WorkspaceRegion:
        try:
            return self._by_name[name]
        except KeyError as error:
            raise KeyError(f"unknown unified workspace region {name!r}") from error

    @property
    def offsets(self):
        return {region.name: region.offset for region in self.regions}

    @property
    def region_sizes(self):
        return {region.name: region.size_bytes for region in self.regions}

    def validate_workspace_bytes(self, workspace_bytes: int, *, exact=False) -> int:
        if isinstance(workspace_bytes, bool) or not isinstance(workspace_bytes, int):
            raise TypeError("workspace_bytes must be an integer")
        if workspace_bytes <= 0 or workspace_bytes % WORKSPACE_ALIGNMENT:
            raise ValueError("workspace_bytes must be positive and 512-byte aligned")
        if workspace_bytes < self.total_bytes:
            raise ValueError(f"unified workspace is too small: need {self.total_bytes} bytes, got {workspace_bytes}")
        if exact and workspace_bytes != self.total_bytes:
            raise ValueError(f"workspace_bytes must equal canonical size {self.total_bytes}")
        return workspace_bytes

    def view(self, workspace, name: str, *, dtype=None, shape=None):
        region = self.region(name)
        if name == "combined_latent" and dtype is None:
            # The frozen allocation reserves FP32 capacity, while R/U's
            # generated Combine stores and Norm loads use compact BF16
            # element addressing. Bind that actual storage contract explicitly.
            # Keep the region size, offset and existing BF16 rounding point.
            dtype = dtypes.bfloat16
        view_dtype = _DSL_DTYPES[region.dtype] if dtype is None else dtype
        view_shape = region.shape if shape is None else tuple(shape)
        dtype_name = next((key for key, value in _DSL_DTYPES.items() if value == view_dtype), None)
        if dtype_name is None:
            raise TypeError("workspace view dtype is not part of the canonical ABI")
        requested_bytes = _product(view_shape) * _DTYPE_BYTES[dtype_name]
        if region.stride != _stride(region.shape):
            if view_dtype != _DSL_DTYPES[region.dtype] or len(view_shape) != 2:
                raise ValueError("strided result views must retain their dtype and two-dimensional shape")
            if any(size > extent for size, extent in zip(view_shape, region.shape)):
                raise ValueError(f"view exceeds workspace region {name}")
            physical_shape = (view_shape[0], region.stride[0])
            requested_bytes = _product(physical_shape) * _DTYPE_BYTES[dtype_name]
            if requested_bytes > region.payload_bytes:
                raise ValueError(f"view exceeds workspace region {name}")
            if dsl.__version__ == '0.8.0':
                from src.api082_compat import workspace_region_gm_view
                return workspace_region_gm_view(
                    workspace, byte_offset=region.offset, dtype=view_dtype,
                    shape=view_shape, stride=region.stride,
                    element_bytes=_DTYPE_BYTES[dtype_name],
                    payload_bytes=region.payload_bytes, total_bytes=self.total_bytes)
            root = workspace[(slice(region.offset, region.offset + requested_bytes),)].view(view_dtype).view(physical_shape)
            # GM interval slicing keeps the full physical row pitch while
            # exposing only the logical result columns to FIX and MTE2.
            return root[(slice(0, view_shape[0]), slice(0, view_shape[1]))]
        if requested_bytes > region.payload_bytes:
            raise ValueError(f"view exceeds workspace region {name}")
        if dsl.__version__ == '0.8.0':
            from src.api082_compat import workspace_region_gm_view
            return workspace_region_gm_view(
                workspace, byte_offset=region.offset, dtype=view_dtype,
                shape=view_shape, stride=_stride(view_shape),
                element_bytes=_DTYPE_BYTES[dtype_name],
                payload_bytes=region.payload_bytes, total_bytes=self.total_bytes)
        return workspace[(slice(region.offset, region.offset + requested_bytes),)].view(view_dtype).view(view_shape)

    def subregion_view(self, workspace, region_name: str, subregion_name: str):
        region = self.region(region_name)
        matches = tuple(sub for sub in region.subregions if sub.name == subregion_name)
        if len(matches) != 1:
            raise KeyError(f"workspace subregion {region_name}.{subregion_name} is absent")
        sub = matches[0]
        begin = region.offset + sub.offset
        if dsl.__version__ == '0.8.0':
            from src.api082_compat import workspace_region_gm_view
            return workspace_region_gm_view(
                workspace, byte_offset=begin, dtype=_DSL_DTYPES[sub.dtype],
                shape=sub.shape, stride=_stride(sub.shape),
                element_bytes=_DTYPE_BYTES[sub.dtype],
                payload_bytes=sub.payload_bytes, total_bytes=self.total_bytes)
        return workspace[(slice(begin, begin + sub.payload_bytes),)].view(_DSL_DTYPES[sub.dtype]).view(sub.shape)

    def host_workspace_contract(self):
        return {
            "workspace_bytes": self.total_bytes,
            "region_names": WORKSPACE_REGIONS,
            "region_offsets": tuple(region.offset for region in self.regions),
            "region_sizes": tuple(region.size_bytes for region in self.regions),
            "routed_execution_supported": self.routed_execution_supported,
        }

    @property
    def required_ep_window_bytes(self) -> int:
        if not self.routed_execution_supported:
            raise NotImplementedError("routed communication window is unsupported for this layout")
        from src.ep_comm import EpCommProtocolConfig
        # Size against the layout the kernel actually binds
        # (EpCommProtocolConfig.layout), so the requirement always tracks the
        # offsets the kernel addresses.
        protocol = EpCommProtocolConfig.for_topology(
            world_size=self.ep_world_size, router_experts=self.routed_experts,
            tokens=self.tokens, topk=self.activated_experts, expert_hidden=self.latent,
        )
        return PROVIDER_PREFIX_BYTES + protocol.layout.total_bytes


# Public API
__all__ = [
    # hardware
    "MatmulV3Hardware", "compile_target_arch", "platform_hardware",
    "require_hardware", "static_core_counts",
    # matmul v3
    "ALIGN", "MatmulV3Plan", "plan_matmul_v3", "compatibility_constants",
    # streamk
    "DownStreamKPlan", "plan_down_streamk", "require_down_streamk",
    "RouterStreamKPlan", "plan_router_streamk", "require_router_streamk",
    # grouped mxfp4
    "production_m_capacity",
    "A_L1_BYTES", "A_L1_DEPTH", "BASE_M", "BASE_N",
    "HOST_BASE_K", "KB_L1", "L0C_DEPTH", "L0_DEPTH", "L0_K",
    "PRODUCTION_UB_WIDEN_DEPTH", "PRODUCTION_WEIGHT_L1_DEPTH",
    "SCALE_L1_DEPTH", "ScheduleResources", "UB_MTE2_DEPTH", "UB_WIDEN_DEPTH",
    "WEIGHT_L1_DEPTH", "ka_l1_size", "resources",
    # scheduling
    "AUTO_BLOCK_DIM", "COMBINE_PARTITION", "GMM1_MIN_LOGICAL_TILES_PER_CORE",
    "MEASURED_WAVE_M_GROUPS", "SITU_QUAD_COLUMNS", "active_combine_workers",
    "default_wave_m_groups", "plan_waves", "quads_per_mgroup", "resolve_block_dim",
    "token_owner", "validate_block_dim", "wave_quad_jobs", "wave_rows",
    # workspace layout
    "CONTROL_CACHE_LINE_BYTES", "PROVIDER_PREFIX_BYTES", "UnifiedWorkspaceLayout",
    "WORKSPACE_ALIGNMENT", "WORKSPACE_REGIONS", "WorkspaceRegion", "WorkspaceSubregion",
]
