# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You may not use this file except in
# compliance with the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS,
# WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT
# LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
# PURPOSE. See LICENSE in the root of the software repository for the full text.

"""EP (Expert Parallelism) communication primitives and context."""

from __future__ import annotations

from src.api082_compat import Buffer, Channel, mem_copy, reinterpret

import hashlib
import json
from dataclasses import dataclass

from cannbotdsl import CmpOp, const_expr, dtypes, jit, range_constexpr, range as dsl_range, vf
from cannbotdsl.ops import reg as rr, scalar
from cannbotdsl.ops.arch import get_block_idx, get_subblock_dim, get_subblock_id

from cannbotdsl.ops.sync import PIPE, cube_sync_notify, cube_sync_wait, dci, dcci_entire_out, vec_sync_all, vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import MemLoc, Tensor, make_layout, make_pointer, make_tensor
from src.api082_compat import tile_view
from cannbotdsl.types._numeric import Int32, Int64

from src.mega_moe_tiling import align_up

# Unified kernel ABI constants moved from mega_moe.py to break the import cycle.
UNIFIED_CONTEXT_MAGIC = 0x4D4D4B33  # "MMK3"
UNIFIED_CONTEXT_ABI_MAJOR = 1
UNIFIED_CONTEXT_ABI_MINOR = 0
UNIFIED_CONTEXT_BYTES = 128
EP_PROVIDER_CONTEXT_BYTES = 16_400
TP_COMM_CONTEXT_BYTES = 1_032

# Barrier flag IDs used by the unified routed-priority pipeline.
_UNIFIED_BARRIER_FLAG_IDS = (13, 14, 15)

# Context flags.
CONTEXT_FLAG_EP_PROVIDER = 1 << 0
CONTEXT_FLAG_TP_SELF_REGISTERED = 1 << 1
CONTEXT_FLAG_DEVICE_EPOCH = 1 << 2
CONTEXT_REQUIRED_FLAGS = (CONTEXT_FLAG_EP_PROVIDER | CONTEXT_FLAG_TP_SELF_REGISTERED | CONTEXT_FLAG_DEVICE_EPOCH)

# Byte offsets shared by host packer, raw device view and C++ ABI.
CONTEXT_MAGIC_OFFSET = 0
CONTEXT_ABI_MAJOR_OFFSET = 4
CONTEXT_ABI_MINOR_OFFSET = 6
CONTEXT_STRUCT_BYTES_OFFSET = 8
CONTEXT_FLAGS_OFFSET = 12
CONTEXT_EP_WORLD_SIZE_OFFSET = 16
CONTEXT_TP_WORLD_SIZE_OFFSET = 20
CONTEXT_EP_ADDRESS_OFFSET = 24
CONTEXT_TP_ADDRESS_OFFSET = 32
CONTEXT_EP_BUFFER_BYTES_OFFSET = 40
CONTEXT_TP_BUFFER_BYTES_OFFSET = 48
CONTEXT_EPOCH_ADDRESS_OFFSET = 56
CONTEXT_ERROR_ADDRESS_OFFSET = 64

# Window layout record constants.
BLOCK_BYTES = 512
PAYLOAD_BYTES = 480
FLAG_BYTES = 32
LIFECYCLE_SYNC_SITES = 4

# Protocol state and polling limits.
STATUS_COMPLETE = 0x3F800000
READY_WORD = -1
READY_STATE = 1
ACK_STATE = 2
ERROR_STATE = 3
# Bound volatile attempts because AIV get_system_cycle did not advance.
PROTOCOL_WAIT_POLL_LIMIT = 1_048_576
# Combine uses a larger finite budget for legitimately skewed large-BS GMM2.
COMBINE_WAIT_POLL_LIMIT = 8_388_608
COMBINE_RETURN_READY_TIMEOUT_ERROR = 4

# Provider context ABI (host side).
PROVIDER_MAX_RANKS = 1024
PROVIDER_RESERVED_PREFIX_BYTES = 60 * 1024

# Provider context address view (device side).
MASTER_EP_CONTEXT_ADDRESS_OFFSET = 24
PROVIDER_RANK_OFFSET = 0
PROVIDER_RANK_SIZE_OFFSET = 4
PROVIDER_KFC_CONTEXT_ADDRESS_OFFSET = 8
PROVIDER_PEER_BUFFERS_OFFSET = 16
PROVIDER_HCOMM_HANDLES_OFFSET = (PROVIDER_PEER_BUFFERS_OFFSET + PROVIDER_MAX_RANKS * 8)

# TP context address view offsets.
TP_CONTEXT_CHANNEL_HANDLES_OFFSET = 8
TP_CONTEXT_BUFFER_ADDRESSES_OFFSET = 8 + 64 * 8

# Device context epoch/error constants.
CONTEXT_ERROR_WORDS = 16

# Unified context validation error codes.
CONTEXT_ERROR_EP_WORLD_SIZE = 5
CONTEXT_ERROR_TP_WORLD_SIZE = 6
CONTEXT_ERROR_ADDRESS = 7
CONTEXT_ERROR_BUFFER_BYTES = 8


@dataclass(frozen=True)
class BlockRecordGeometry:
    logical_bytes: int

    @property
    def blocks(self):
        return (self.logical_bytes + PAYLOAD_BYTES - 1) // PAYLOAD_BYTES

    @property
    def stride(self):
        return self.blocks * BLOCK_BYTES

    def payload_valid_bytes(self, block):
        if not 0 <= block < self.blocks:
            raise IndexError(block)
        return min(PAYLOAD_BYTES, self.logical_bytes - block * PAYLOAD_BYTES)

    def block_offset(self, slot, block):
        if slot < 0:
            raise IndexError(slot)
        self.payload_valid_bytes(block)
        return slot * self.stride + block * BLOCK_BYTES

    def flag_offset(self, slot, block):
        return self.block_offset(slot, block) + PAYLOAD_BYTES


@dataclass(frozen=True)
class MegaMoeCommWindowLayout:
    world_size: int = 32
    experts_per_rank: int = 28
    tokens: int = 32
    topk: int = 16
    expert_hidden: int = 3584
    guard_bytes: int = BLOCK_BYTES
    ack_records: int = 0
    protocol_version: str = 'g9-compact-route-v2'
    window_bytes: int | None = None

    def __post_init__(self):
        if min(self.world_size, self.experts_per_rank, self.tokens, self.topk, self.expert_hidden) <= 0:
            raise ValueError('communication dimensions must be positive')
        if self.world_size > 128:
            raise ValueError('world_size exceeds the unified provider limit 128')
        if self.expert_hidden % 32:
            raise ValueError('expert_hidden must be divisible by one MX block (32)')
        if self.guard_bytes % BLOCK_BYTES:
            raise ValueError('guard_bytes must be 512-byte aligned')
        if self.ack_records < 0:
            raise ValueError('ack_records must be non-negative')
        if self.window_bytes is not None and self.window_bytes % BLOCK_BYTES:
            raise ValueError('provider window_bytes must be 512-byte aligned')
        if self.total_bytes > (1 << 64) - 1:
            raise ValueError('window byte arithmetic exceeds uint64')
        if self.window_bytes is not None and self.total_bytes > self.window_bytes:
            raise ValueError(f'comm window needs {self.total_bytes} bytes, provider has {self.window_bytes}')

    @property
    def dispatch_input_stride(self):
        return align_up(self.expert_hidden + self.expert_hidden // 32, 32)

    @property
    def combine(self):
        return BlockRecordGeometry(self.expert_hidden * 2)

    @property
    def status_bytes(self):
        return self.world_size * self.experts_per_rank * FLAG_BYTES

    @property
    def dispatch_offset(self):
        return align_up(self.ack_offset + self.ack_bytes, BLOCK_BYTES)

    @property
    def ack_offset(self):
        return align_up(self.guard_bytes + self.status_bytes, BLOCK_BYTES)

    @property
    def ack_bytes(self):
        return self.ack_records * FLAG_BYTES

    @property
    def dispatch_bytes(self):
        """Pull-mode receive area: one compact record per local token.

        The kernel reads and writes this region at ``dispatch_input_stride``
        indexed by token id. The removed push path addressed it with a
        block-record stride indexed by wire row over the expert-expanded
        row count, so sizing against that convention left ~99% unused.
        """
        return align_up(self.tokens * self.dispatch_input_stride, BLOCK_BYTES)

    @property
    def compact_routes_offset(self):
        return align_up(self.dispatch_offset + self.dispatch_bytes, BLOCK_BYTES)

    @property
    def compact_route_payload_bytes(self):
        # count followed by stable flattened (token, topk) indices.
        return align_up((1 + self.tokens * self.topk) * 4, 256)

    @property
    def compact_route_stride(self):
        return self.compact_route_payload_bytes + FLAG_BYTES

    @property
    def compact_routes_bytes(self):
        # Destination-local [expert][source], each sender owns its full slot.
        return self.experts_per_rank * self.world_size * self.compact_route_stride

    @property
    def expert_counts_offset(self):
        return align_up(self.compact_routes_offset + self.compact_routes_bytes, BLOCK_BYTES)

    @property
    def route_handshake_offset(self):
        return align_up(self.expert_counts_offset + self.experts_per_rank * self.world_size * 4, BLOCK_BYTES)

    @property
    def combine_offset(self):
        return align_up(self.route_handshake_offset + self.world_size * 64, BLOCK_BYTES)

    @property
    def lifecycle_offset(self):
        """Monotonic rendezvous lanes: one 32B lane per (site, source rank)."""
        return align_up(self.combine_offset + self.tokens * self.topk * self.combine.stride, BLOCK_BYTES)

    @property
    def lifecycle_bytes(self):
        return LIFECYCLE_SYNC_SITES * self.world_size * FLAG_BYTES

    def lifecycle_slot_offset(self, site, source_rank):
        if not 0 <= site < LIFECYCLE_SYNC_SITES:
            raise IndexError(site)
        if not 0 <= source_rank < self.world_size:
            raise IndexError(source_rank)
        return self.lifecycle_offset + (site * self.world_size + source_rank) * FLAG_BYTES

    @property
    def total_bytes(self):
        return align_up(self.lifecycle_offset + self.lifecycle_bytes + self.guard_bytes, BLOCK_BYTES)

    def status_offset(self, source_rank, local_expert):
        if not 0 <= source_rank < self.world_size:
            raise IndexError(source_rank)
        if not 0 <= local_expert < self.experts_per_rank:
            raise IndexError(local_expert)
        return self.guard_bytes + local_expert * self.world_size * FLAG_BYTES + source_rank * FLAG_BYTES

    def combine_block_offset(self, token_id, topk_id, block):
        if not 0 <= token_id < self.tokens or not 0 <= topk_id < self.topk:
            raise IndexError((token_id, topk_id))
        slot = token_id * self.topk + topk_id
        return self.combine_offset + self.combine.block_offset(slot, block)

    def validate_interval(self, offset, size):
        return self.guard_bytes <= offset and offset + size <= self.total_bytes - self.guard_bytes

    def ack_record_offset(self, rank):
        if not 0 <= rank < self.ack_records:
            raise IndexError(rank)
        return self.ack_offset + rank * FLAG_BYTES

    def canonical_descriptor(self, *, router_experts=None, active_experts=None):
        """Stable context-cache ABI descriptor; includes every byte offset."""
        return {
            'version': self.protocol_version, 'world_size': self.world_size,
            'router_experts': router_experts, 'active_experts': active_experts,
            'experts_per_rank': self.experts_per_rank, 'tokens': self.tokens,
            'topk': self.topk, 'expert_hidden': self.expert_hidden,
            'guard_bytes': self.guard_bytes,
            'status_offset': self.guard_bytes, 'status_bytes': self.status_bytes,
            'ack_offset': self.ack_offset, 'ack_records': self.ack_records,
            'dispatch_offset': self.dispatch_offset,
            'dispatch_input_stride': self.dispatch_input_stride,
            'dispatch_bytes': self.dispatch_bytes,
            'compact_routes_offset': self.compact_routes_offset,
            'compact_route_stride': self.compact_route_stride,
            'compact_routes_bytes': self.compact_routes_bytes,
            'combine_offset': self.combine_offset,
            'combine_blocks': self.combine.blocks,
            'combine_stride': self.combine.stride,
            'lifecycle_offset': self.lifecycle_offset,
            'lifecycle_sites': LIFECYCLE_SYNC_SITES,
            'total_bytes': self.total_bytes,
        }

    def canonical_hash(self, *, router_experts=None, active_experts=None):
        payload = json.dumps(self.canonical_descriptor(router_experts=router_experts, active_experts=active_experts), sort_keys=True, separators=(',', ':'),)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def publish_generation_vec(ptr, generation, *, event_id: int = 0):
    """Drain MTE3, then release-publish ``generation`` from an AIV block."""
    vec_sync_notify(PIPE.MTE3, PIPE.S, event_id)
    vec_sync_wait(PIPE.MTE3, PIPE.S, event_id)
    scalar.vec_store_bypass(ptr, generation)


def publish_generation_cube(ptr, generation, *, event_id: int = 0):
    """Drain FIXPIPE, then release-publish ``generation`` from the Cube."""
    cube_sync_notify(PIPE.FIXPIPE, PIPE.S, event_id)
    cube_sync_wait(PIPE.FIXPIPE, PIPE.S, event_id)
    scalar.cube_store_bypass(ptr, generation)


@jit
def acquire_generation(ptr, expected, poll_limit, cmp=CmpOp.EQ):
    """Poll one GM int32 generation with a finite budget."""
    attempts = Int32(0)
    if const_expr(cmp == CmpOp.GE):
        matched = scalar.load_bypass(ptr) >= expected
    else:
        matched = scalar.load_bypass(ptr) == expected
    while attempts < Int32(poll_limit):
        if matched:
            attempts = Int32(poll_limit)
        else:
            if const_expr(cmp == CmpOp.GE):
                matched = scalar.load_bypass(ptr) >= expected
            else:
                matched = scalar.load_bypass(ptr) == expected
            attempts = attempts + 1
    acquired = attempts != attempts
    if matched:
        acquired = attempts == attempts
    return acquired


@jit
def wait_ep_peer_generation(ptr, expected):
    """Wait for the peer to publish this EP rendezvous generation or later."""
    seen = scalar.load_bypass(ptr)
    while seen < expected:
        seen = scalar.load_bypass(ptr)
    return seen


@dataclass(frozen=True)
class EpCommProtocolConfig:
    """Topology-explicit communication ABI (not router topology inference)."""
    router_experts: int = 896
    active_experts: int = 112
    world_size: int = 4
    local_experts: int = 28
    tokens: int = 32
    topk: int = 16
    expert_hidden: int = 3584
    protocol_version: str = "g1g9-r4-v2-status-scan-fence"
    op_namespace: str = "mega_moe_g1g9_r4"
    protocol_poll_limit: int = PROTOCOL_WAIT_POLL_LIMIT
    combine_poll_limit: int = COMBINE_WAIT_POLL_LIMIT
    wave_ready_poll_limit: int = 4_194_304

    def __post_init__(self):
        if self.active_experts != self.world_size * self.local_experts:
            raise ValueError("active_experts must equal world_size*local_experts")
        if self.active_experts > self.router_experts:
            raise ValueError("active expert prefix exceeds router experts")
        if not 8 <= self.tokens <= 256 or self.topk != 16:
            raise ValueError("this gate requires T in [8,256] and K16")
        if self.expert_hidden % 256:
            raise ValueError("expert_hidden must be 256-aligned")
        if (not self.protocol_version.startswith("mega-moe-direct-compact-") and self.expert_hidden != 3584):
            raise ValueError("non-direct-compact protocols require expert_hidden 3584")
        if not 0 < self.world_size <= 128:
            raise ValueError("world_size must be in [1,128]")
        for name, value in (
            ("protocol_poll_limit", self.protocol_poll_limit),
            ("combine_poll_limit", self.combine_poll_limit),
            ("wave_ready_poll_limit", self.wave_ready_poll_limit),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


    @classmethod
    def for_topology(cls, *, world_size, router_experts=896, tokens=32, topk=16, expert_hidden=3584):
        if router_experts % world_size:
            raise ValueError("world_size must divide router_experts")
        # Scale poll budgets with the work that can legitimately be in flight.
        work_items = world_size * tokens * topk
        protocol_poll_limit = max(PROTOCOL_WAIT_POLL_LIMIT, work_items * 16)
        combine_poll_limit = max(COMBINE_WAIT_POLL_LIMIT, work_items * 128)
        wave_ready_poll_limit = max(4_194_304, work_items * 64)
        return cls(
            router_experts=router_experts, active_experts=router_experts,
            world_size=world_size, local_experts=router_experts // world_size,
            tokens=tokens, topk=topk, expert_hidden=expert_hidden,
            protocol_version=f"mega-moe-direct-compact-ep{world_size}-v2-generation",
            op_namespace="mega_moe_kimi3",
            protocol_poll_limit=protocol_poll_limit,
            combine_poll_limit=combine_poll_limit,
            wave_ready_poll_limit=wave_ready_poll_limit,
        )

    @property
    def routes_per_source(self):
        return self.tokens * self.topk

    @property
    def max_routed_rows(self):
        """Expert-expanded carrier capacity, in rows."""
        return self.tokens * self.world_size * min(self.local_experts, self.topk)

    @property
    def expert_row_stride(self):
        """64-row-aligned direct-workspace capacity for one local expert."""
        logical = self.tokens * self.world_size
        return (logical + 63) // 64 * 64

    @property
    def layout(self):
        return MegaMoeCommWindowLayout(
            world_size=self.world_size, experts_per_rank=self.local_experts,
            tokens=self.tokens, topk=self.topk, expert_hidden=self.expert_hidden,
            ack_records=self.world_size, protocol_version=self.protocol_version,
        )

    def peer_local(self, global_expert):
        if not 0 <= global_expert < self.active_experts:
            raise IndexError(global_expert)
        return divmod(global_expert, self.local_experts)

    @property
    def layout_hash(self):
        return self.layout.canonical_hash(router_experts=self.router_experts, active_experts=self.active_experts,)

    @property
    def op_name(self):
        return f"{self.op_namespace}_{self.layout_hash}"

    def require_layout_hash(self, observed):
        if observed != self.layout_hash:
            raise ValueError(f"communication layout hash mismatch: expected {self.layout_hash}, got {observed}")

    @property
    def carrier_shapes(self):
        """Rank-local communication carrier dimensions for host allocation."""
        return {
            "send_counters": (self.active_experts,),
            "expand_q": (self.max_routed_rows, self.expert_hidden),
            "expand_scale": (self.max_routed_rows, self.expert_hidden // 32),
            "triplets": (self.max_routed_rows, 3),
            "groups": (self.local_experts,),
        }


def gm_u8(address, size):
    return make_tensor(make_pointer(dtypes.uint8, address, MemLoc.GM), make_layout((size,)))


def gm_i32(address, count):
    return make_tensor(make_pointer(dtypes.int32, address, MemLoc.GM), make_layout((count,)))


@jit
def wait_status_complete(address):
    words = gm_i32(address, FLAG_BYTES // 4)
    return bounded_wait_equal(words.ptr(0), Int32(STATUS_COMPLETE))


@jit
def wait_status_count(address):
    """Acquire a status record and return its zero-or-positive route count."""
    words = gm_i32(address, FLAG_BYTES // 4)
    timed_out = bounded_wait_equal(words.ptr(0), Int32(STATUS_COMPLETE))
    count = words[1]
    if timed_out:
        count = Int32(-1)
    return count


@jit
def fill_u8(dst: Tensor, count: int, value: int):
    with vf(mode="simd"):
        for col in range_constexpr(0, count, 256):
            mask, _ = rr.update_mask(count - col, elem_bits=8)
            rr.vstore(dst, col, rr.vdups(value, dtypes.uint8, mask=mask), mask)


@jit
def build_status_record(line_ub: Tensor, count, generation=STATUS_COMPLETE):
    """Build count/reserved words first and completion in the same DMA line."""
    fill_u8(line_ub, FLAG_BYTES, 0)
    words = reinterpret(line_ub, dtypes.int32, shape=(FLAG_BYTES // 4,))
    with vf(mode="simd"):
        mask, _ = rr.update_mask(FLAG_BYTES // 4, elem_bits=32)
        rr.vstore_first(words, 1, rr.vdups(count, dtypes.int32, mask=mask))
        rr.vstore_first(words, 0, rr.vdups(generation, dtypes.int32, mask=mask),)


@jit
def build_ready_line(line_ub: Tensor):
    fill_u8(line_ub, FLAG_BYTES, 0xFF)


@jit
def build_generation_record(line_ub: Tensor, generation, producer, slot, state=READY_STATE):
    """Build a release record that cannot match a prior launch."""
    fill_u8(line_ub, FLAG_BYTES, 0)
    words = reinterpret(line_ub, dtypes.int32, shape=(FLAG_BYTES // 4,))
    with vf(mode="simd"):
        mask, _ = rr.update_mask(FLAG_BYTES // 4, elem_bits=32)
        rr.vstore_first(words, 1, rr.vdups(Int32(state), dtypes.int32, mask=mask))
        rr.vstore_first(words, 2, rr.vdups(producer, dtypes.int32, mask=mask))
        rr.vstore_first(words, 3, rr.vdups(slot, dtypes.int32, mask=mask))
        rr.vstore_first(words, 4, rr.vdups(generation, dtypes.int32, mask=mask))
        rr.vstore_first(words, 0, rr.vdups(generation, dtypes.int32, mask=mask))


@jit
def build_error_record(line_ub: Tensor, generation, producer, error_code):
    """Build a generation-qualified rank error record for consensus."""
    build_generation_record(line_ub, generation, producer, producer, state=ERROR_STATE)
    words = reinterpret(line_ub, dtypes.int32, shape=(FLAG_BYTES // 4,))
    with vf(mode="simd"):
        mask, _ = rr.update_mask(FLAG_BYTES // 4, elem_bits=32)
        rr.vstore_first(words, 5, rr.vdups(error_code, dtypes.int32, mask=mask))


@jit
def bounded_wait_equal(ptr, expected):
    """Poll one GM int32 value a finite number of times; returns true on timeout."""
    attempts = Int32(0)
    matched = scalar.load_bypass(ptr) == expected
    while attempts < Int32(PROTOCOL_WAIT_POLL_LIMIT):
        if matched:
            attempts = Int32(PROTOCOL_WAIT_POLL_LIMIT)
        else:
            matched = scalar.load_bypass(ptr) == expected
            attempts = attempts + 1
    timed_out = attempts == attempts
    if matched:
        timed_out = attempts != attempts
    return timed_out


@jit
def bounded_wait_words_equal(words, expected, poll_limit=PROTOCOL_WAIT_POLL_LIMIT):
    """Poll ``words[0]`` through a fresh DCache-bypass GM load."""
    attempts = Int32(0)
    matched = scalar.load_bypass(words.ptr(0)) == expected
    while attempts < Int32(poll_limit):
        if matched:
            attempts = Int32(poll_limit)
        else:
            matched = scalar.load_bypass(words.ptr(0)) == expected
            attempts = attempts + 1
    timed_out = attempts == attempts
    if matched:
        timed_out = attempts != attempts
    return timed_out


@jit
def wait_generation_words(words, generation, producer, slot, state=READY_STATE, poll_limit=PROTOCOL_WAIT_POLL_LIMIT, validate: bool = False,):
    """Acquire a caller-rebound release view and validate its metadata."""
    timed_out = bounded_wait_words_equal(words, generation, poll_limit=poll_limit)
    if const_expr(not validate):
        return timed_out
    return (
        timed_out
        or scalar.load_bypass(words.ptr(0)) != generation
        or scalar.load_bypass(words.ptr(1)) != Int32(state)
        or (producer >= 0 and scalar.load_bypass(words.ptr(2)) != producer)
        or scalar.load_bypass(words.ptr(3)) != slot
        or scalar.load_bypass(words.ptr(4)) != generation
    )


@jit
def wait_generation_record(address, generation, producer, slot, state=READY_STATE, poll_limit=PROTOCOL_WAIT_POLL_LIMIT, validate: bool = False,):
    """Acquire a release at an address which is static for this call site."""
    return wait_generation_words(gm_i32(address, FLAG_BYTES // 4), generation, producer, slot, state=state, poll_limit=poll_limit, validate=validate,)


@jit
def pack_dispatch_tail(tail_ub: Tensor, scale: Tensor, origin, token, topk):
    """Pack scale[96:112] and a three-i32 triplet into one aligned 32B tail."""
    fill_u8(tail_ub, FLAG_BYTES, 0)
    words = reinterpret(tail_ub, dtypes.int32, shape=(FLAG_BYTES // 4,))
    with vf(mode="simd"):
        byte_mask, _ = rr.update_mask(16, elem_bits=8)
        rr.vstore(tail_ub, 0, rr.vload(scale, 96), byte_mask)
        word_mask, _ = rr.update_mask(8, elem_bits=32)
        rr.vstore_first(words, 4, rr.vdups(origin, dtypes.int32, mask=word_mask))
        rr.vstore_first(words, 5, rr.vdups(token, dtypes.int32, mask=word_mask))
        rr.vstore_first(words, 6, rr.vdups(topk, dtypes.int32, mask=word_mask))


@jit
def wait_ready32(address):
    words = gm_i32(address, FLAG_BYTES // 4)
    timed_out = Int32(0)
    for word in range_constexpr(FLAG_BYTES // 4):
        if bounded_wait_equal(words.ptr(word), Int32(READY_WORD)):
            timed_out = Int32(1)
    return timed_out


@jit
def publish_512(peer_address, block_ub: Tensor):
    """Publish payload and its ready flag in one aligned MTE3 transaction."""
    mem_copy(gm_u8(peer_address, BLOCK_BYTES), block_ub)


@jit
def copy_payload_480_after_acquire(payload_ub: Tensor, block_address):
    """Acquire all ready words, then observe payload through GM->UB MTE2."""
    timed_out = wait_ready32(block_address + PAYLOAD_BYTES)
    if timed_out != 0:
        fill_u8(payload_ub, PAYLOAD_BYTES, 0)
    else:
        mem_copy(payload_ub, gm_u8(block_address, PAYLOAD_BYTES))
    vec_sync_all()


@jit
def clear32_and_drain(flag_address, zero_ub: Tensor):
    """Clear the complete 32-byte flag and drain before slot reuse/ack."""
    mem_copy(gm_u8(flag_address, FLAG_BYTES), zero_ub)
    vec_sync_all()


@jit
def acquire_payload_and_clear(payload_ub: Tensor, block_address, zero_ub: Tensor):
    copy_payload_480_after_acquire(payload_ub, block_address)
    clear32_and_drain(block_address + PAYLOAD_BYTES, zero_ub)


# PR-style tile return: unweighted route rows, destination-side unpermute.


@jit
def _zero_f32(dst: Tensor, count: int):
    with vf(mode="simd"):
        for col in range_constexpr(0, count, 64):
            mask, _ = rr.update_mask(count - col, elem_bits=32)
            rr.vstore(dst, col, rr.vdups(0.0, dtypes.float32, mask=mask), mask)
        rr.vmem_bar("vst_vld")


@jit
def _accumulate_bf16(dst: Tensor, src: Tensor, weight, count: int):
    """One ordered route contribution: bf16 -> f32, multiply, then add."""
    with vf(mode="simd"):
        for col in range_constexpr(0, count, 64):
            mask, _ = rr.update_mask(count - col, elem_bits=32)
            value = rr.vcast(rr.vload_unpack(src, col, unpack_mode=rr.UnpackMode.UNPACK2), dtypes.float32, mask=mask,)
            scale = rr.vdups(weight, dtypes.float32, mask=mask)
            updated = rr.vadd(rr.vload(dst, col), rr.vmul(value, scale, mask=mask), mask=mask)
            rr.vstore(dst, col, updated, mask)
        rr.vmem_bar("vst_vld")


@jit
def _narrow_bf16(dst: Tensor, src: Tensor, count: int):
    with vf(mode="simd"):
        for col in range_constexpr(0, count, 64):
            mask, _ = rr.update_mask(count - col, elem_bits=32)
            narrowed = rr.vcast(rr.vload(src, col), dtypes.bfloat16, mask=mask)
            rr.vstore_pack(dst, col, narrowed, mask, pack_mode=rr.PackMode.B32_TO_B16)
        rr.vmem_bar("vst_vld")


def validate_tile_combine_layout(hidden, slot_stride):
    if hidden % 256 or hidden * 2 + hidden // 256 * 32 > slot_stride:
        raise ValueError('N256 direct Combine data and generation lanes exceed the slot')


@jit
def load_combine_routes(triplets, row, valid_m, *, tile_m):
    """Load immutable Dispatch metadata before waiting for GMM2 output."""
    routes = Buffer(MemLoc.UB, (tile_m, 3), dtypes.int32)
    mem_copy(reinterpret(routes, shape=(valid_m, 3), stride=(3, 1)), triplets[row:row + valid_m, 0:3],)
    vec_sync_notify(PIPE.MTE2, PIPE.S, 3)
    vec_sync_wait(PIPE.MTE2, PIPE.S, 3)
    return routes


@jit
def send_combine_tile(ctx, output, triplets, error, sequence, *, row, valid_m, nt, config, accessor, routes, batch_rows: int = 16, publish_row_ready: bool = True):
    """Load one M/N256 tile and send its individual route rows."""
    validate_tile_combine_layout(config.expert_hidden, config.layout.combine.stride)
    tile = Buffer(MemLoc.UB, (batch_rows, 256), dtypes.bfloat16)
    tile_bytes = reinterpret(tile, dtypes.uint8, shape=(batch_rows, 512))
    for m0 in dsl_range(0, valid_m, batch_rows):
        chunk = min(batch_rows, valid_m - m0)
        mem_copy(reinterpret(tile, shape=(chunk, 256), stride=(256, 1)), output[row + m0:row + m0 + chunk, nt * 256:nt * 256 + 256],)
        # Only MTE3 consumes the payload; Scalar can prepare row addresses.
        vec_sync_notify(PIPE.MTE2, PIPE.MTE3, 2)
        vec_sync_wait(PIPE.MTE2, PIPE.MTE3, 2)
        for i in dsl_range(chunk):
            origin = routes[m0 + i, 0]
            token = routes[m0 + i, 1]
            topk = routes[m0 + i, 2]
            slot = token * config.topk + topk
            address = (accessor.peer_base(ctx, origin) + Int64(config.layout.combine_offset) + Int64(slot) * config.layout.combine.stride + Int64(nt) * 512)
            mem_copy(gm_u8(address, 512).view((1, 512)), tile_view(tile_bytes, (1, 512), (i, 0)),)
        vec_sync_notify(PIPE.MTE3, PIPE.S, 2)
        vec_sync_wait(PIPE.MTE3, PIPE.S, 2)
        if const_expr(publish_row_ready):
            for i in dsl_range(chunk):
                origin = routes[m0 + i, 0]
                token = routes[m0 + i, 1]
                topk = routes[m0 + i, 2]
                slot = token * config.topk + topk
                ready_address = (
                    accessor.peer_base(ctx, origin)
                    + Int64(config.layout.combine_offset)
                    + Int64(slot) * config.layout.combine.stride
                    + Int64(config.expert_hidden * 2 + nt * 32)
                )
                scalar.vec_store_bypass(gm_i32(ready_address, 8).ptr(0), sequence)


@jit
def _zero_bf16(dst):
    with vf(mode='simd'):
        for col in range_constexpr(0, 256, 64):
            (mask, _) = rr.update_mask(256 - col, elem_bits=32)
            zero = rr.vcast(rr.vdups(0.0, dtypes.float32, mask=mask), dtypes.bfloat16, mask=mask)
            rr.vstore_pack(dst, col, zero, mask, pack_mode=rr.PackMode.B32_TO_B16)


@jit
def _load_return_tile(inputs, ctx, error, sequence, *, token, k, nt, config, accessor, error_index, rank_join=False, payload_ready=True):
    if get_subblock_dim() == 2:
        slot = token * config.topk + k
        address = (accessor.peer_base(ctx, accessor.rank(ctx)) + Int64(config.layout.combine_offset) + Int64(slot) * config.layout.combine.stride)
        acquired = payload_ready
        if const_expr(not rank_join):
            acquired = acquire_generation(gm_i32(address + Int64(config.expert_hidden * 2 + nt * 32), 8).ptr(0), sequence, config.combine_poll_limit,)
        incoming = inputs.produce()
        if acquired:
            mem_copy(incoming, gm_u8(address + Int64(nt * 512), 512).view(dtypes.bfloat16))
        else:
            # A missing contribution is a protocol failure even when zero
            # happens to match the numerical output. No hot-path barrier.
            if const_expr(not rank_join):
                scalar.vec_store_bypass(error.ptr(error_index), Int32(COMBINE_RETURN_READY_TIMEOUT_ERROR))
            _zero_bf16(incoming)


def validate_pair_combine_layout(hidden, slot_stride):
    # Host/tracing validation, matching validate_tile_combine_layout.
    validate_tile_combine_layout(hidden, slot_stride)
    if hidden % 512:
        raise ValueError('Adjacent N512 receiver requires a complete pair')


@jit
def _return_pair_address(ctx, token, k, config, accessor):
    slot = token * config.topk + k
    return (accessor.peer_base(ctx, accessor.rank(ctx)) + Int64(config.layout.combine_offset)
            + Int64(slot) * config.layout.combine.stride)


@jit
def _return_pair_ready_ptr(address, nt, config):
    return gm_i32(address + Int64(config.expert_hidden * 2 + nt * 32), 8).ptr(0)


@jit
def _fill_return_pair(inputs, address, nt, ready0, ready1, error, error_index):
    if get_subblock_dim() == 2:
        both = Int32(1)
        if not ready0:
            both = Int32(0)
            scalar.vec_store_bypass(error.ptr(error_index), Int32(COMBINE_RETURN_READY_TIMEOUT_ERROR))
        if not ready1:
            both = Int32(0)
            scalar.vec_store_bypass(error.ptr(error_index), Int32(COMBINE_RETURN_READY_TIMEOUT_ERROR))
        incoming = inputs.produce()
        if both != 0:
            mem_copy(incoming, gm_u8(address + Int64(nt * 512), 1024).view(dtypes.bfloat16))
        else:
            # Preserve the old per-N256 zero fallback for each missing half.
            if ready0:
                mem_copy(tile_view(incoming, (256,), (0,)),
                         gm_u8(address + Int64(nt * 512), 512).view(dtypes.bfloat16))
            else:
                _zero_bf16(tile_view(incoming, (256,), (0,)))
            if ready1:
                mem_copy(tile_view(incoming, (256,), (1,)),
                         gm_u8(address + Int64((nt + 1) * 512), 512).view(dtypes.bfloat16))
            else:
                _zero_bf16(tile_view(incoming, (256,), (1,)))


@jit
def _load_return_pair(inputs, ctx, error, sequence, *, token, k, nt, config, accessor, error_index):
    if get_subblock_dim() == 2:
        address = _return_pair_address(ctx, token, k, config, accessor)
        ready0 = acquire_generation(_return_pair_ready_ptr(address, nt, config),
                                    sequence, config.combine_poll_limit)
        ready1 = acquire_generation(_return_pair_ready_ptr(address, nt + 1, config),
                                    sequence, config.combine_poll_limit)
        _fill_return_pair(inputs, address, nt, ready0, ready1, error, error_index)


@jit
def receive_combine_token_pair(ctx, weights, combined, error, sequence, *, token, nt,
                               config, accessor, error_index, advance_ready_first=False):
    """One N512 output;TopK accumulation order and N256 READY granularity stay."""
    validate_pair_combine_layout(config.expert_hidden, config.layout.combine.stride)
    inputs = Channel(MemLoc.UB, (512,), dtypes.bfloat16, depth=2)
    accum = Buffer(MemLoc.UB, (512,), dtypes.float32)
    result = Buffer(MemLoc.UB, (512,), dtypes.bfloat16)
    _zero_f32(accum, 512)
    for k in range_constexpr(min(2, config.topk)):
        _load_return_pair(inputs, ctx, error, sequence, token=token, k=k, nt=nt,
                          config=config, accessor=accessor, error_index=error_index)
    if const_expr(advance_ready_first):
        advanced = Int32(0)
        for k in dsl_range(config.topk):
            if advanced == 0:
                incoming = inputs.consume()
                _accumulate_bf16(accum, incoming, weights[token, k], 512)
            advanced = Int32(0)
            if k + 2 < config.topk:
                address = _return_pair_address(ctx, token, k + 2, config, accessor)
                ptr0 = _return_pair_ready_ptr(address, nt, config)
                ptr1 = _return_pair_ready_ptr(address, nt + 1, config)
                ready0 = scalar.load_bypass(ptr0) == sequence
                ready1 = scalar.load_bypass(ptr1) == sequence
                both_ready = Int32(0)
                if ready0:
                    if ready1:
                        both_ready = Int32(1)
                if both_ready == 0:
                    # The second contribution already owns the other slot.
                    # Queue its Vector work before an unrelated READY wait.
                    incoming = inputs.consume()
                    _accumulate_bf16(accum, incoming, weights[token, k + 1], 512)
                    advanced = Int32(1)
                    if not ready0:
                        ready0 = acquire_generation(ptr0, sequence, config.combine_poll_limit)
                    if not ready1:
                        ready1 = acquire_generation(ptr1, sequence, config.combine_poll_limit)
                _fill_return_pair(inputs, address, nt, ready0, ready1, error, error_index)
    else:
        for k in dsl_range(config.topk):
            incoming = inputs.consume()
            _accumulate_bf16(accum, incoming, weights[token, k], 512)
            if k + 2 < config.topk:
                _load_return_pair(inputs, ctx, error, sequence, token=token, k=k + 2, nt=nt,
                                  config=config, accessor=accessor, error_index=error_index)
    _narrow_bf16(result, accum, 512)
    vec_sync_notify(PIPE.V, PIPE.MTE3, 0)
    vec_sync_wait(PIPE.V, PIPE.MTE3, 0)
    mem_copy(tile_view(combined[token, None], (512,), (nt // 2,)), result)
    vec_sync_all()


@jit
def receive_combine_token(ctx, weights, combined, error, sequence, *, token, config, accessor, error_index, n_begin=0, n_end=None,
                          rank_join=False, payload_ready=True):
    """Unpermute in ascending topk order, applying each weight exactly once."""
    validate_tile_combine_layout(config.expert_hidden, config.layout.combine.stride)
    inputs = Channel(MemLoc.UB, (256,), dtypes.bfloat16, depth=2)
    accum = Buffer(MemLoc.UB, (256,), dtypes.float32)
    result = Buffer(MemLoc.UB, (256,), dtypes.bfloat16)
    end = config.expert_hidden // 256 if n_end is None else n_end
    for nt in dsl_range(n_begin, end):
        _zero_f32(accum, 256)
        for k in range_constexpr(min(2, config.topk)):
            _load_return_tile(inputs, ctx, error, sequence, token=token, k=k, nt=nt, config=config, accessor=accessor, error_index=error_index,
                              rank_join=rank_join, payload_ready=payload_ready,)
        for k in dsl_range(config.topk):
            incoming = inputs.consume()
            _accumulate_bf16(accum, incoming, weights[token, k], 256)
            if k + 2 < config.topk:
                _load_return_tile(inputs, ctx, error, sequence, token=token, k=k + 2, nt=nt, config=config, accessor=accessor, error_index=error_index,
                              rank_join=rank_join, payload_ready=payload_ready,)
        _narrow_bf16(result, accum, 256)
        vec_sync_notify(PIPE.V, PIPE.MTE3, 0)
        vec_sync_wait(PIPE.V, PIPE.MTE3, 0)
        mem_copy(tile_view(combined[token, None], (256,), (nt,)), result)
        vec_sync_all()



@jit
def _load_combine_column_group(inputs, base, token, first_k, config, *, column, width, group_size):
    first_slot = token * config.topk + first_k
    slot_stride = config.layout.combine.stride
    address = base + Int64(first_slot) * slot_stride + Int64(column) * 2
    # Four consecutive route slots share the same column span and row pitch.
    source = make_tensor(
        make_pointer(dtypes.bfloat16, address, MemLoc.GM),
        make_layout((group_size, width), stride=(slot_stride // 2, 1)),
    )
    mem_copy(inputs.produce(), source)



@jit
def _accumulate_column_group(accum, incoming, weights, token, first_k, *, width, group_size):
    scales = [weights[token, first_k + part] for part in range(group_size)]
    partials = incoming.view(group_size * width)
    with vf(mode="simd"):
        for col in dsl_range(0, width, 64, unroll=4):
            mask, _ = rr.update_mask(width - col, elem_bits=32)
            acc = rr.vload(accum, col)
            for part in range_constexpr(group_size):
                value = rr.vload_unpack(partials, part * width + col, unpack_mode=rr.UnpackMode.UNPACK2)
                value = rr.vcast(value, dtypes.float32, mask=mask)
                weighted = rr.vmul(value, rr.vdups(scales[part], dtypes.float32, mask=mask), mask=mask)
                acc = rr.vadd(acc, weighted, mask=mask)
            rr.vstore(accum, col, acc, mask)
        rr.vmem_bar("vst_vld")


@jit
def receive_combine_token_columns(ctx, weights, combined, token, config, accessor, payload_ready, *, tile, width):
    """Reduce route groups in order, using separate current and next UB batches."""
    group_size = 4
    group_count = config.topk // group_size
    lookahead = min(2, group_count)
    inputs = Channel(MemLoc.UB, (group_size, width), dtypes.bfloat16, depth=2)
    accum = Buffer(MemLoc.UB, (width,), dtypes.float32)
    result = Buffer(MemLoc.UB, (width,), dtypes.bfloat16)
    column = tile * width
    _zero_f32(accum, width)
    if payload_ready:
        base = accessor.peer_base(ctx, accessor.rank(ctx)) + Int64(config.layout.combine_offset)
        for group in range_constexpr(lookahead):
            _load_combine_column_group(inputs, base, token, group * group_size, config,
                                       column=column, width=width, group_size=group_size)
        for group in dsl_range(group_count):
            incoming = inputs.consume()
            _accumulate_column_group(accum, incoming, weights, token, group * group_size,
                                     width=width, group_size=group_size)
            if group + lookahead < group_count:
                _load_combine_column_group(inputs, base, token, (group + lookahead) * group_size,
                                           config, column=column, width=width, group_size=group_size)
    _narrow_bf16(result, accum, width)
    vec_sync_notify(PIPE.V, PIPE.MTE3, 0)
    vec_sync_wait(PIPE.V, PIPE.MTE3, 0)
    mem_copy(tile_view(combined[token, None], (width,), (tile,)), result)
    vec_sync_all()


def _gm_tensor(address, dtype, shape):
    return make_tensor(make_pointer(dtype, address, MemLoc.GM), make_layout(shape),)


class ProviderContextAddressView:
    """Typed raw views over the provider EP context referenced by ``master``."""

    def __init__(self, master_context=None, *, address=None):
        if address is None:
            if master_context is None:
                raise TypeError("master_context or address is required")
            master_words = master_context.view(dtypes.int64)
            address = master_words[MASTER_EP_CONTEXT_ADDRESS_OFFSET // 8]
        self.address = address

        header = _gm_tensor(self.address + Int64(PROVIDER_RANK_OFFSET), dtypes.int32, (2,))
        self.epRankId = header[0]
        self.rankSizePerServer = header[1]
        self.kfcContextAddr = _gm_tensor(self.address + Int64(PROVIDER_KFC_CONTEXT_ADDRESS_OFFSET), dtypes.int64, (1,))[0]
        self.epHcclBuffer = _gm_tensor(self.address + Int64(PROVIDER_PEER_BUFFERS_OFFSET), dtypes.int64, (PROVIDER_MAX_RANKS,),)
        self.hcommHandle = _gm_tensor(self.address + Int64(PROVIDER_HCOMM_HANDLES_OFFSET), dtypes.int64, (PROVIDER_MAX_RANKS,),)

    def peer_buffer_base(self, peer):
        return self.epHcclBuffer[peer]

    def peer_window_base(self, peer):
        return self.peer_buffer_base(peer) + Int64(PROVIDER_RESERVED_PREFIX_BYTES)

    def peer_hcomm_handle(self, peer):
        return self.hcommHandle[peer]


class ProviderAddressCommAccessor:
    """Communication accessor for a validated raw provider context view."""

    @staticmethod
    def rank(ctx):
        return ctx.epRankId

    @staticmethod
    def rank_size(ctx):
        return ctx.rankSizePerServer

    @staticmethod
    def peer_base(ctx, peer):
        return ctx.peer_window_base(peer)


class TpContextAddressView:
    """Raw device view of the self-registered TP ``CommContext``."""

    def __init__(self, *, master_context=None, address=None):
        if address is None:
            if master_context is None:
                raise TypeError("master_context or address is required")
            address = master_context.view(dtypes.int64)[CONTEXT_TP_ADDRESS_OFFSET // 8]
        self.address = address
        header = _gm_tensor(address, dtypes.int32, (2,))
        self.rankId = header[0]
        self.rankSize = header[1]
        self.channelHandles = _gm_tensor(address + Int64(TP_CONTEXT_CHANNEL_HANDLES_OFFSET), dtypes.int64, (64,))
        self.commBufferAddrs = _gm_tensor(address + Int64(TP_CONTEXT_BUFFER_ADDRESSES_OFFSET), dtypes.int64, (64,))


class UnifiedContextAddressView:
    """Parse, validate and acquire one launch sequence from ``uint8[128]``."""

    def __init__(self, master_context):
        u16 = master_context.view(dtypes.uint16)
        i32 = master_context.view(dtypes.int32)
        i64 = master_context.view(dtypes.int64)
        self.magic = i32[CONTEXT_MAGIC_OFFSET // 4]
        self.abi_major = u16[CONTEXT_ABI_MAJOR_OFFSET // 2]
        self.abi_minor = u16[CONTEXT_ABI_MINOR_OFFSET // 2]
        self.struct_bytes = i32[CONTEXT_STRUCT_BYTES_OFFSET // 4]
        self.flags = i32[CONTEXT_FLAGS_OFFSET // 4]
        self.ep_world_size = i32[CONTEXT_EP_WORLD_SIZE_OFFSET // 4]
        self.tp_world_size = i32[CONTEXT_TP_WORLD_SIZE_OFFSET // 4]
        self.ep_context_address = i64[CONTEXT_EP_ADDRESS_OFFSET // 8]
        self.tp_context_address = i64[CONTEXT_TP_ADDRESS_OFFSET // 8]
        self.ep_buffer_bytes = i64[CONTEXT_EP_BUFFER_BYTES_OFFSET // 8]
        self.tp_buffer_bytes = i64[CONTEXT_TP_BUFFER_BYTES_OFFSET // 8]
        self.epoch_address = i64[CONTEXT_EPOCH_ADDRESS_OFFSET // 8]
        self.error_address = i64[CONTEXT_ERROR_ADDRESS_OFFSET // 8]

    @jit
    def _is_writer(self):
        return get_block_idx() == 0 and (get_subblock_dim() != 2 or get_subblock_id() == 1)

    def epoch_word(self):
        return _gm_tensor(self.epoch_address, dtypes.int32, (1,))

    def error_words(self):
        """Canonical target for later ABI/capacity/protocol failures."""
        return _gm_tensor(self.error_address, dtypes.int32, (CONTEXT_ERROR_WORDS,))

    @jit
    def advance_epoch(self):
        """Advance a host-validated context without per-launch ABI audits."""
        if self._is_writer():
            epoch = self.epoch_word()
            epoch[0] = epoch[0] + 1
            error_words = self.error_words()
            for word in dsl_range(CONTEXT_ERROR_WORDS):
                error_words[word] = Int32(0)
            dcci_entire_out()

    @jit
    def acquire_epoch(self):
        """Read the published generation after the caller's grid fence."""
        dci()
        return self.epoch_word()[0]

    def tp_context(self):
        return TpContextAddressView(address=self.tp_context_address)

    def provider_context(self):
        return ProviderContextAddressView(address=self.ep_context_address)
