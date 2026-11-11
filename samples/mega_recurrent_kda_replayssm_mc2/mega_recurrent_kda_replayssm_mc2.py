# Experimental PR6 + M64/B1 TP8 B4/B8; r2 config contract fix.
"""ReplaySSM MC2: shared computation, five schedules and caller-prepared CCU binding."""
from __future__ import annotations
from types import SimpleNamespace
from cannbotdsl.ops.scalar import cube_store_bypass
from cannbotdsl.ops.sync import cube_busy_wait
import dataclasses
import math
from typing import NamedTuple
import cannbotdsl
import torch
from cannbotdsl import make_layout, PIPE, MemLoc, Tensor, TensorSpec, dtypes
from cannbotdsl.aot import export
from cannbotdsl.buffer import Buffer
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import PackMode, UnpackMode, update_mask, vadd, vadds, vcast, vdiv, vdup, vdups, vexp, vload, vload_broadcast, vload_unpack, vmadd, vmem_bar, vmul, vmuls, vneg, vreduce_sum, vsqrt, vstore, vstore_first, vstore_pack, vsub
from cannbotdsl.ops.sync import onchip_rewind, cube_sync_all, cube_sync_block_arrive, cube_sync_block_wait, global_sync_all, vec_sync_all, vec_sync_block_arrive, vec_sync_block_wait, vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import ceil_div, idx2crd, make_tiler, reinterpret, tile_slice
from cannbotdsl import PIPE, MemLoc, Tensor, TensorSpec, dtypes
TILE = 128
HIDDEN_SIZE = 7168
VL = 64
D_SEGMENTS = TILE // VL
CONV_KERNEL = 4
BATCH_TILE = 16
BETA_TILE = 16
OPROJ_KC = 256
OPROJ_KS = 64
PROJECTION_KC = 256
PROJECTION_KS = 128
CONV_RAW_V_TO_MTE3_EVENT = 2
KDA_STATE_KEY_UNROLL = 4
KDA_STATE_UPDATE_UNROLL = 2

class _CompiledLaunch_Generic:
    __slots__ = ('fn', 'workspace', 'workspace_views', 'norm_exchange')

    def __init__(self, fn, workspace: torch.Tensor, workspace_views: tuple[torch.Tensor, ...], norm_exchange: torch.Tensor):
        self.fn = fn
        self.workspace = workspace
        self.workspace_views = workspace_views
        self.norm_exchange = norm_exchange

def publish_vector_grid_to_cube(vector_flag: int, cube_flag: int, ack_flag: int):
    """Acknowledge slot receipt before AIV flag reuse, then project concurrently."""
    vec_sync_block_arrive(PIPE.MTE3, vector_flag, mode=2)
    cube_sync_block_wait(PIPE.S, vector_flag, mode=2)
    cube_sync_block_arrive(PIPE.MTE3, ack_flag, mode=2)
    vec_sync_block_wait(PIPE.S, ack_flag, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, cube_flag, mode=0)
    cube_sync_block_wait(PIPE.S, cube_flag, mode=0)

def publish_batch_group_vector_grid_to_cube(vector_flag: int, cube_flag: int):
    """Publish ordered AIV MTE3 writes to every AIC without a return broadcast."""
    vec_sync_block_arrive(PIPE.MTE3, vector_flag, mode=2)
    cube_sync_block_wait(PIPE.S, vector_flag, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, cube_flag, mode=0)
    cube_sync_block_wait(PIPE.S, cube_flag, mode=0)

class _ProjectionOperations_Generic:
    """Projection operations shared by stages with independent buffer layouts."""
    projection_fp32: object

    @jit
    def matmul_hidden(self, hidden_gm: Tensor, weight_gm: Tensor, output_tile, k_tiles):
        """Compute ``hidden @ weight.T`` from model-layout ``[out,in]``."""
        accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
        if const_expr(self.tile_width == BETA_TILE):
            beta_l1 = Buffer(MemLoc.L1, weight_gm.dtype, make_layout((BETA_TILE, HIDDEN_SIZE)), data_format='nz').reinterpret(layout=weight_gm.layout, data_format='nz', physical_layout=weight_gm.physical_layout)
            mem_copy(beta_l1, weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (self.row_capacity, PROJECTION_KC), (0, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            if const_expr(self.tile_width == BETA_TILE):
                self._accumulate_panel(accumulator, a_l1_slot, beta_l1, kc_idx * (PROJECTION_KC // PROJECTION_KS), kc_idx == 0)
            else:
                b_l1_slot = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
                mem_copy(b_l1_slot, tile_slice(weight_gm, (self.tile_width, PROJECTION_KC), (output_tile, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                self._accumulate_panel(accumulator, a_l1_slot, b_l1_slot, 0, kc_idx == 0)

    @jit
    def _accumulate_panel(self, accumulator, a_l1_slot, b_l1_slot, first_k, init):
        for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
            l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            mem_copy(l0a_slot, tile_slice(a_l1_slot, (self.row_capacity, PROJECTION_KS), (0, ks_idx)))
            mem_copy(l0b_slot, tile_slice(b_l1_slot, (self.tile_width, PROJECTION_KS), (0, first_k + ks_idx)))
            matmul(accumulator, l0a_slot, l0b_slot, init=init and ks_idx == 0)

    @jit
    def matmul_resident(self, resident_l1, weight_l1):
        """Compute one K=128 projection from a resident BF16 L1 tile."""
        accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
        for ks_idx in range(TILE // PROJECTION_KS):
            l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
            l0a_slot_source = tile_slice(resident_l1, (self.row_capacity, PROJECTION_KS), (0, ks_idx))
            l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source.shape))]
            mem_copy(l0a_slot, l0a_slot_source)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            l0b_slot_source = tile_slice(weight_l1, (self.tile_width, PROJECTION_KS), (0, ks_idx))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source.shape))]
            mem_copy(l0b_slot, l0b_slot_source)
            matmul(accumulator, l0a_slot, l0b_slot, init=ks_idx == 0)

    @jit
    def acquire_result(self):
        """Send L0C to both paired AIVs and hold the FP32 half tile."""
        mem_copy(self.projection_half, self.l0c.next_read().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format).partition(dim=0))
        self.projection_fp32 = self.projection_half

    @jit
    def cast_result(self):
        """Send L0C to both paired AIVs and cast each AIV half."""
        self.acquire_result()
        with vf(mode='simd'):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(self.row_block * self.tile_width // VL):
                offset = segment * VL
                projected = vload(self.projection_fp32, offset)
                projected_bf16 = vcast(projected, dtypes.bfloat16, mask=full)
                vstore_pack(self.projection_bf16, offset, projected_bf16, full, pack_mode=PackMode.B32_TO_B16)
        vec_sync_all()

    @jit
    def project(self, hidden_gm: Tensor, weight_gm: Tensor, n_idx, k_tiles):
        """Compute one output tile and cast its AIV half."""
        self.matmul_hidden(hidden_gm, weight_gm, n_idx, k_tiles)
        self.cast_result()

    @jit
    def project_to_gm(self, hidden_gm, weight_gm, workspace_tile, n_idx, k_tiles):
        """Round a complete projection to BF16 in Fixpipe without an AIV cast."""
        self.matmul_hidden(hidden_gm, weight_gm, n_idx, k_tiles)
        self.publish_result(workspace_tile)

    @jit
    def publish_result(self, workspace_tile):
        mem_copy(workspace_tile[0:self.row_count, 0:self.tile_width], self.l0c.next_read().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format))

    def publish(self, workspace_tile, subblock_idx):
        out_half = tile_slice(workspace_tile, make_tiler((self.row_block, self.tile_width), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, self.projection_bf16)

    def publish_source(self, workspace_tile, source, subblock_idx):
        out_half = tile_slice(workspace_tile, make_tiler((self.row_block, self.tile_width), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)

class ProjectionStage_Generic(_ProjectionOperations_Generic):
    """Cube projection over all BSH rows and paired-AIV publication."""

    def __init__(self, row_count: int=TILE, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0, tile_width: int=TILE, row_capacity: int=128):
        self.row_count = row_count
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((self.row_capacity * PROJECTION_KC,))
        self._mc2_a_l1_format = 'nd'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity * PROJECTION_KC,)), depth=2, data_format='nd')
        self.a_l1_shape = (self.row_count, PROJECTION_KC)
        if self.tile_width != BETA_TILE:
            self._mc2_b_l1_layout = make_layout((self.tile_width, PROJECTION_KC))
            self._mc2_b_l1_format = 'nz'
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((self.row_count, PROJECTION_KS))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0a_shape = (self.row_count, PROJECTION_KS)
        self._mc2_l0b_layout = make_layout((self.tile_width, PROJECTION_KS))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, PROJECTION_KS)), depth=2, data_format='nz')
        self._mc2_l0c_layout = make_layout((self.row_count, self.tile_width))
        self._mc2_l0c_format = 'nz'
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity, self.tile_width)), depth=2, data_format='nz')
        self.l0c_shape = (self.row_count, self.tile_width)
        self.projection_half = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.row_capacity // 2 * self.tile_width,)), depth=1, data_format='nd').next_write().view((self.row_block, self.tile_width))
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((self.row_capacity // 2 * self.tile_width,)), data_format='nd').view(self.row_block, self.tile_width)
        self.projection_fp32: object

class _ResidentN384ProjectionStage_Generic:
    """M128xN384 projection that reuses each hidden panel for three outputs."""

    def __init__(self, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((TILE, PROJECTION_KC))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, PROJECTION_KC)), depth=2, data_format='nz')
        self.a_l1_shape = (TILE, PROJECTION_KC)
        self._mc2_b_l1_layout = make_layout((3 * TILE, PROJECTION_KC))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((TILE, PROJECTION_KS))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0a_shape = (TILE, PROJECTION_KS)
        self._mc2_l0b_layout = make_layout((TILE, PROJECTION_KS))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.projection_half0 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((TILE // 2, TILE)), depth=1, data_format='nd').next_write()
        self.projection_half1 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((TILE // 2, TILE)), depth=1, data_format='nd').next_write()
        self.projection_half2 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((TILE // 2, TILE)), depth=1, data_format='nd').next_write()
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((TILE // 2, TILE)), data_format='nd')
        self.projection_fp32: object

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (TILE, PROJECTION_KC), (m_group, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
            mem_copy(b_l1_slot, tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                l0a_slot_source_2 = tile_slice(a_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx))
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_2.shape))]
                mem_copy(l0a_slot, l0a_slot_source_2)
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_slot_source_5 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_5.shape))]
                mem_copy(l0b_slot, l0b_slot_source_5)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_slot_source_6 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_6.shape))]
                mem_copy(l0b_slot, l0b_slot_source_6)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_slot_source_7 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_7.shape))]
                mem_copy(l0b_slot, l0b_slot_source_7)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.projection_half0

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.projection_half1

    @jit
    def acquire_result2(self):
        self.projection_fp32 = self.projection_half2

    @jit
    def cast_result(self):
        with vf(mode='simd'):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(TILE // 2 * TILE // VL):
                offset = segment * VL
                value = vcast(vload(self.projection_fp32, offset), dtypes.bfloat16, mask=full)
                vstore_pack(self.projection_bf16, offset, value, full, pack_mode=PackMode.B32_TO_B16)

    @staticmethod
    def publish(workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, (TILE, TILE), (m_group, output_head))
        out_half = tile_slice(whole_tile, make_tiler((TILE // 2, TILE), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)

class GateDecayProjectionStage_Generic:
    """Share one hidden K128 walk across gate heads 3..5 and decay Fa."""

    def __init__(self, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((TILE, TILE))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2, data_format='nz')
        self.a_l1_shape = (TILE, TILE)
        self._mc2_g_l1_layout = make_layout((3 * TILE, TILE))
        self._mc2_g_l1_format = 'nz'
        self.g_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, TILE)), depth=2, data_format='nz')
        self._mc2_fa_weight_l1_layout = make_layout((TILE, TILE))
        self._mc2_fa_weight_l1_format = 'nz'
        self.fa_weight_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((TILE, TILE))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2, data_format='nz')
        self.l0a_shape = (TILE, TILE)
        self._mc2_l0b_layout = make_layout((TILE, TILE))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.l0c_fa = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.fa_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()

    @jit
    def matmul_hidden3_fa(self, hidden_gm, gate_weight_gm, fa_weight_gm, m_group, k_tiles):
        for k_idx in range(k_tiles):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (TILE, TILE), (m_group, k_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            g_l1_slot = self.g_l1.next_write().reinterpret(layout=self._mc2_g_l1_layout, data_format=self._mc2_g_l1_format)
            mem_copy(g_l1_slot, tile_slice(gate_weight_gm, (3 * TILE, TILE), (1, k_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            fa_weight_l1_slot = self.fa_weight_l1.next_write().reinterpret(layout=self._mc2_fa_weight_l1_layout, data_format=self._mc2_fa_weight_l1_format)
            mem_copy(fa_weight_l1_slot, tile_slice(fa_weight_gm, (TILE, TILE), (0, k_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
            l0a_slot = l0a_slot[tuple(map(slice, a_l1_slot.shape))]
            mem_copy(l0a_slot, a_l1_slot)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            l0b_slot_source_2 = tile_slice(g_l1_slot, (TILE, TILE), (0, 0))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_2.shape))]
            mem_copy(l0b_slot, l0b_slot_source_2)
            matmul(self.l0c0, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            l0b_slot_source_3 = tile_slice(g_l1_slot, (TILE, TILE), (1, 0))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_3.shape))]
            mem_copy(l0b_slot, l0b_slot_source_3)
            matmul(self.l0c1, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            l0b_slot_source_4 = tile_slice(g_l1_slot, (TILE, TILE), (2, 0))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_4.shape))]
            mem_copy(l0b_slot, l0b_slot_source_4)
            matmul(self.l0c2, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            l0b_slot = l0b_slot[tuple(map(slice, fa_weight_l1_slot.shape))]
            mem_copy(l0b_slot, fa_weight_l1_slot)
            matmul(self.l0c_fa, l0a_slot, l0b_slot, init=k_idx == 0)

    @jit
    def _publish_l0c(self, workspace_gm, source_l0c, m_group, output_head, subblock_idx):
        whole_tile = tile_slice(workspace_gm, (TILE, TILE), (m_group, output_head))
        mem_copy(whole_tile, source_l0c)

    @jit
    def publish_gate(self, output_gate_workspace_gm, m_group, subblock_idx):
        self._publish_l0c(output_gate_workspace_gm, self.l0c0, m_group, 3, subblock_idx)
        self._publish_l0c(output_gate_workspace_gm, self.l0c1, m_group, 4, subblock_idx)
        self._publish_l0c(output_gate_workspace_gm, self.l0c2, m_group, 5, subblock_idx)

    @jit
    def project_fb(self, decay_workspace_gm, fb_weight_gm, m_group, subblock_idx):
        mem_copy(self.fa_l1, self.l0c_fa)
        for output_head in range(6):
            mem_copy(self.fb_l1, tile_slice(fb_weight_gm, (TILE, TILE), (output_head, 0)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
            l0a_slot = l0a_slot[tuple(map(slice, self.fa_l1.shape))]
            mem_copy(l0a_slot, self.fa_l1)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            l0b_slot = l0b_slot[tuple(map(slice, self.fb_l1.shape))]
            mem_copy(l0b_slot, self.fb_l1)
            matmul(self.l0c_fa, l0a_slot, l0b_slot, init=True)
            self._publish_l0c(decay_workspace_gm, self.l0c_fa, m_group, output_head, subblock_idx)

class LowRankDecayStage_Generic:
    """Keep ``f_a`` in L1 and execute six dependent ``f_b`` tiles."""

    def __init__(self, projection_stage: ProjectionStage_Generic, num_heads: int):
        self.projection_stage = projection_stage
        self.num_heads = int(num_heads)
        self.fa_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.projection_stage.row_capacity * TILE,)), depth=1, data_format='nd').next_write().reinterpret(layout=make_layout((self.projection_stage.row_count, TILE)), data_format='nz')
        self.fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()

    @jit
    def project(self, decay_workspace_gm: Tensor, hidden_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, k_tiles, subblock_idx):
        """Compute ``f_b(f_a(hidden))`` without a GM intermediate."""
        self.projection_stage.matmul_hidden(hidden_gm, fa_weight_gm, 0, k_tiles)
        fa_result = self.projection_stage.l0c.next_read().reinterpret(layout=self.projection_stage._mc2_l0c_layout, data_format=self.projection_stage._mc2_l0c_format).reinterpret(layout=make_layout(self.projection_stage.l0c_shape), data_format='nz')
        mem_copy(self.fa_l1, fa_result)
        for output_head in range(self.num_heads):
            mem_copy(self.fb_l1, tile_slice(fb_weight_gm, (TILE, TILE), (output_head, 0)), options=copy_options(l2_cache_ctl=self.projection_stage.weight_l2_cache_ctl))
            self.projection_stage.matmul_resident(self.fa_l1, self.fb_l1)
            self.projection_stage.publish_result(tile_slice(decay_workspace_gm, (self.projection_stage.row_capacity, TILE), (0, output_head)))
            vec_sync_all()

class ConvSiluStage_Generic:
    """K=4 depthwise causal Conv1D and SiLU in the same AIV pipeline."""

    def __init__(self, seq_len: int, row_block: int, row_capacity: int=64):
        self.seq_len = seq_len
        self.row_block = row_block
        self.window = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL, TILE)), data_format='nd')
        self.weight = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * CONV_KERNEL, TILE)), data_format='nd')
        self.output_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((row_capacity * TILE,)), data_format='nd').view(self.row_block, TILE)
        self.raw_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((row_capacity * TILE,)), data_format='nd').view(self.row_block, TILE)
        self.weight_ch = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL, TILE)), depth=1, data_format='nd').next_write()

    @jit
    def install_history(self, history_ub):
        mem_copy(tile_slice(self.window, (3, TILE), (0, 0)), history_ub)
        vec_sync_all()

    @jit
    def load_weight(self, weight_gm):
        mem_copy(self.weight_ch, weight_gm)
        mem_copy(tile_slice(self.weight, (CONV_KERNEL, TILE), (0, 0)), self.weight_ch)
        vec_sync_all()

    @jit
    def convolve_sequence(self, local_batch: int, raw_projection, weight_ub):
        with vf(mode='simd'):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(TILE // VL):
                off = segment * VL
                x0_bf16 = vload_unpack(self.window, off, unpack_mode=UnpackMode.B16_TO_B32)
                x0 = vcast(x0_bf16, dtypes.float32, mask=full)
                x1_bf16 = vload_unpack(self.window, TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                x1 = vcast(x1_bf16, dtypes.float32, mask=full)
                x2_bf16 = vload_unpack(self.window, 2 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                x2 = vcast(x2_bf16, dtypes.float32, mask=full)
                w0_bf16 = vload_unpack(weight_ub, off, unpack_mode=UnpackMode.B16_TO_B32)
                w0 = vcast(w0_bf16, dtypes.float32, mask=full)
                w1_bf16 = vload_unpack(weight_ub, TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                w1 = vcast(w1_bf16, dtypes.float32, mask=full)
                w2_bf16 = vload_unpack(weight_ub, 2 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                w2 = vcast(w2_bf16, dtypes.float32, mask=full)
                w3_bf16 = vload_unpack(weight_ub, 3 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                w3 = vcast(w3_bf16, dtypes.float32, mask=full)
                for token in range(self.seq_len):
                    local_row = local_batch * self.seq_len + token
                    raw_offset = local_row * TILE
                    x3 = vload(raw_projection, raw_offset + off)
                    x3_bf16 = vcast(x3, dtypes.bfloat16, mask=full)
                    product1 = vmul(x1, w1, mask=full)
                    product01 = vmadd(x0, w0, product1, mask=full)
                    product3 = vmul(x3, w3, mask=full)
                    product23 = vmadd(x2, w2, product3, mask=full)
                    acc = vadd(product01, product23, mask=full)
                    negative_acc = vneg(acc, mask=full)
                    exp_value = vexp(negative_acc, mask=full)
                    denominator = vadds(exp_value, 1.0, mask=full)
                    activated = vdiv(acc, denominator, mask=full)
                    activated_bf16 = vcast(activated, dtypes.bfloat16, mask=full)
                    output_offset = raw_offset + off
                    vstore_pack(self.output_bf16, output_offset, activated_bf16, full, pack_mode=PackMode.B32_TO_B16)
                    vstore_pack(self.raw_bf16, output_offset, x3_bf16, full, pack_mode=PackMode.B32_TO_B16)
                    x0 = x1
                    x1 = x2
                    x2 = vcast(x3_bf16, dtypes.float32, mask=full)
                final_x0 = vcast(x0, dtypes.bfloat16, mask=full)
                final_x1 = vcast(x1, dtypes.bfloat16, mask=full)
                final_x2 = vcast(x2, dtypes.bfloat16, mask=full)
                vstore_pack(self.window, off, final_x0, full, pack_mode=PackMode.B32_TO_B16)
                vstore_pack(self.window, TILE + off, final_x1, full, pack_mode=PackMode.B32_TO_B16)
                vstore_pack(self.window, 2 * TILE + off, final_x2, full, pack_mode=PackMode.B32_TO_B16)
            vmem_bar('vst_vld')

    @jit
    def zero_sequence(self, local_batch: int):
        with vf(mode='simd'):
            full_bf16, _ = update_mask(TILE, elem_bits=16)
            zero = vdups(0.0, dtypes.bfloat16, mask=full_bf16)
            for token in range(self.seq_len):
                local_row = local_batch * self.seq_len + token
                vstore(self.output_bf16, local_row * TILE, zero, full_bf16)
            vmem_bar('vst_vld')

class RecurrentKDAStage:
    """Replay-record delta-rule recurrence for one complete value head."""

    def __init__(self, row_block: int, num_heads: int, state_key_unroll: int=KDA_STATE_KEY_UNROLL, state_update_unroll: int=KDA_STATE_UPDATE_UNROLL, state_buffer_depth: int=1):
        self.row_block = row_block
        self.num_heads = int(num_heads)
        self.state_key_unroll = int(state_key_unroll)
        self.state_update_unroll = int(state_update_unroll)
        self.state_ring = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.row_block, TILE)), depth=state_buffer_depth)
        self.state = self.state_ring.next_write()
        self.key = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.query = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.decay_exp = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.ub_value = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        self.ub_beta = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, VL)))
        self.out = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        self.value = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, self.row_block)), depth=2)
        self.state_key_sums = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        self.delta_row = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        self.replay_u = RingBuffer(MemLoc.UB, dtypes.float16, make_layout((1, self.row_block)), depth=1)
        self.replay_k = RingBuffer(MemLoc.UB, dtypes.float16, make_layout((1, TILE)), depth=1)
        self.replay_decay = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)), depth=1)
        self.raw_query = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.raw_key = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.raw_g = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.raw_beta = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, VL)), depth=2)
        self.dt_bias = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.num_heads, TILE)))
        self.a_log = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.num_heads,)))

    def load_gate_params(self, a_log_gm, dt_bias_gm):
        mem_copy(self.a_log, a_log_gm)
        mem_copy(self.dt_bias, dt_bias_gm)

    def load_state(self, state_gm):
        mem_copy(self.state, state_gm, options=copy_options(l2_cache_ctl=2))

    def prefetch_inputs(self, raw_key_gm, raw_query_gm, raw_g_gm, value_gm, raw_beta_gm):
        mem_copy(self.raw_query.next_write(), raw_query_gm)
        mem_copy(self.raw_key.next_write(), raw_key_gm)
        mem_copy(self.raw_g.next_write(), raw_g_gm)
        mem_copy(tile_slice(self.raw_beta.next_write(), (1, 1), (0, 0)), raw_beta_gm)
        mem_copy(self.value.next_write(), value_gm)

    @jit
    def normalize_qk(self, scale_value: float):
        raw_query = self.raw_query.next_read()
        raw_key = self.raw_key.next_read()
        replay_k = self.replay_k.next_write()
        with vf(mode='simd'):
            full, _ = update_mask(VL, elem_bits=32)
            query_pre_bf16 = vload_unpack(raw_query, 0, unpack_mode=UnpackMode.B16_TO_B32)
            query_pre = vcast(query_pre_bf16, dtypes.float32, mask=full)
            query_post_bf16 = vload_unpack(raw_query, VL, unpack_mode=UnpackMode.B16_TO_B32)
            query_post = vcast(query_post_bf16, dtypes.float32, mask=full)
            key_pre_bf16 = vload_unpack(raw_key, 0, unpack_mode=UnpackMode.B16_TO_B32)
            key_pre = vcast(key_pre_bf16, dtypes.float32, mask=full)
            key_post_bf16 = vload_unpack(raw_key, VL, unpack_mode=UnpackMode.B16_TO_B32)
            key_post = vcast(key_post_bf16, dtypes.float32, mask=full)
            query_pre_square = vmul(query_pre, query_pre, mask=full)
            query_pre_sum = vreduce_sum(query_pre_square, mask=full)
            query_post_square = vmul(query_post, query_post, mask=full)
            query_post_sum = vreduce_sum(query_post_square, mask=full)
            key_pre_square = vmul(key_pre, key_pre, mask=full)
            key_pre_sum = vreduce_sum(key_pre_square, mask=full)
            key_post_square = vmul(key_post, key_post, mask=full)
            key_post_sum = vreduce_sum(key_post_square, mask=full)
            lane0, _ = update_mask(1, elem_bits=32)
            query_sum = vadd(query_pre_sum, query_post_sum, mask=lane0)
            key_sum = vadd(key_pre_sum, key_post_sum, mask=lane0)
            query_sum_eps = vadds(query_sum, 1e-06, mask=lane0)
            query_norm = vsqrt(query_sum_eps, mask=lane0)
            key_sum_eps = vadds(key_sum, 1e-06, mask=lane0)
            key_norm = vsqrt(key_sum_eps, mask=lane0)
            full, _ = update_mask(VL, elem_bits=32)
            query_denom = vdup(query_norm, mask=full)
            key_denom = vdup(key_norm, mask=full)
            query_pre = vdiv(query_pre, query_denom, mask=full)
            query_pre = vmuls(query_pre, scale_value, mask=full)
            vstore(self.query, 0, query_pre, full)
            query_post = vdiv(query_post, query_denom, mask=full)
            query_post = vmuls(query_post, scale_value, mask=full)
            vstore(self.query, VL, query_post, full)
            key_pre = vdiv(key_pre, key_denom, mask=full)
            vstore(self.key, 0, key_pre, full)
            key_pre_fp16 = vcast(key_pre, dtypes.float16, mask=full)
            vstore_pack(replay_k, 0, key_pre_fp16, full, pack_mode=PackMode.B32_TO_B16)
            key_post = vdiv(key_post, key_denom, mask=full)
            vstore(self.key, VL, key_post, full)
            key_post_fp16 = vcast(key_post, dtypes.float16, mask=full)
            vstore_pack(replay_k, VL, key_post_fp16, full, pack_mode=PackMode.B32_TO_B16)

    @jit
    def activate_g_beta(self, lower_bound: float, value_head):
        raw_g = self.raw_g.next_read()
        raw_beta = self.raw_beta.next_read()
        value_slot = self.value.next_read()
        replay_decay = self.replay_decay.next_write()
        with vf(mode='simd'):
            full, _ = update_mask(VL, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            alpha = vload_broadcast(self.a_log, value_head)
            alpha = vexp(alpha, mask=full)
            negative_alpha = vneg(alpha, mask=full)
            gate_offset = value_head * TILE
            raw_gate_pre_bf16 = vload_unpack(raw_g, 0, unpack_mode=UnpackMode.B16_TO_B32)
            raw_gate_pre = vcast(raw_gate_pre_bf16, dtypes.float32, mask=full)
            raw_gate_post_bf16 = vload_unpack(raw_g, VL, unpack_mode=UnpackMode.B16_TO_B32)
            raw_gate_post = vcast(raw_gate_post_bf16, dtypes.float32, mask=full)
            gate_bias_pre = vload(self.dt_bias, gate_offset)
            gate_pre = vadd(raw_gate_pre, gate_bias_pre, mask=full)
            gate_pre = vmul(negative_alpha, gate_pre, mask=full)
            gate_bias_post = vload(self.dt_bias, gate_offset + VL)
            gate_post = vadd(raw_gate_post, gate_bias_post, mask=full)
            gate_post = vmul(negative_alpha, gate_post, mask=full)
            activated_pre = vexp(gate_pre, mask=full)
            activated_pre = vadds(activated_pre, 1.0, mask=full)
            activated_pre = vdiv(one, activated_pre, mask=full)
            activated_pre = vmuls(activated_pre, lower_bound, mask=full)
            activated_post = vexp(gate_post, mask=full)
            activated_post = vadds(activated_post, 1.0, mask=full)
            activated_post = vdiv(one, activated_post, mask=full)
            activated_post = vmuls(activated_post, lower_bound, mask=full)
            decay_exp_pre = vexp(activated_pre, mask=full)
            vstore(self.decay_exp, 0, decay_exp_pre, full)
            vstore(replay_decay, 0, decay_exp_pre, full)
            decay_exp_post = vexp(activated_post, mask=full)
            vstore(self.decay_exp, VL, decay_exp_post, full)
            vstore(replay_decay, VL, decay_exp_post, full)
            beta_logit_bf16 = vload_unpack(raw_beta, 0, unpack_mode=UnpackMode.B16_TO_B32)
            beta_logit = vcast(beta_logit_bf16, dtypes.float32, mask=full)
            beta = vneg(beta_logit, mask=full)
            beta = vexp(beta, mask=full)
            beta = vadds(beta, 1.0, mask=full)
            beta = vdiv(one, beta, mask=full)
            vstore(self.ub_beta, 0, beta, full)
            value_bf16 = vload_unpack(value_slot, 0, unpack_mode=UnpackMode.B16_TO_B32)
            value = vcast(value_bf16, dtypes.float32, mask=full)
            vstore(self.ub_value, 0, value, full)
            value_post_bf16 = vload_unpack(value_slot, VL, unpack_mode=UnpackMode.B16_TO_B32)
            value_post = vcast(value_post_bf16, dtypes.float32, mask=full)
            vstore(self.ub_value, VL, value_post, full)

    @jit
    def compute_delta(self):
            replay_u = self.replay_u.next_write()
            with vf(mode="simd"):
                mask, _ = update_mask(VL, elem_bits=32)
                decay_pre = vload(self.decay_exp, 0)
                decay_post = vload(self.decay_exp, VL)
                key_pre = vload(self.key, 0)
                key_post = vload(self.key, VL)
                decay_key_pre = vmul(decay_pre, key_pre, mask=mask)
                decay_key_post = vmul(decay_post, key_post, mask=mask)
                for dv in dsl_range(0, self.row_block, 1, unroll=self.state_key_unroll):
                    offset = dv * TILE
                    state_key_pre = vload(self.state, offset)
                    state_key_post = vload(self.state, offset + VL)
                    state_key_post = vmul(state_key_post, decay_key_post, mask=mask)
                    state_key = vmadd(state_key_pre, decay_key_pre, state_key_post, mask=mask)
                    state_key_sum = vreduce_sum(state_key, mask=mask)
                    vstore_first(self.state_key_sums, dv, state_key_sum)
            with vf(mode="simd"):
                mask, _ = update_mask(VL, elem_bits=32)
                beta = vload_broadcast(self.ub_beta, 0)
                value_pre = vload(self.ub_value, 0)
                state_key_sum_pre = vload(self.state_key_sums, 0)
                residual_pre = vsub(value_pre, state_key_sum_pre, mask=mask)
                delta_pre = vmul(residual_pre, beta, mask=mask)
                vstore(self.delta_row, 0, delta_pre, mask)
                delta_pre_fp16 = vcast(delta_pre, dtypes.float16, mask=mask)
                vstore_pack(replay_u, 0, delta_pre_fp16, mask, pack_mode=PackMode.B32_TO_B16)
                value_post = vload(self.ub_value, VL)
                state_key_sum_post = vload(self.state_key_sums, VL)
                residual_post = vsub(value_post, state_key_sum_post, mask=mask)
                delta_post = vmul(residual_post, beta, mask=mask)
                vstore(self.delta_row, VL, delta_post, mask)
                delta_post_fp16 = vcast(delta_post, dtypes.float16, mask=mask)
                vstore_pack(replay_u, VL, delta_post_fp16, mask, pack_mode=PackMode.B32_TO_B16)

    @jit
    def update_state(self):
            with vf(mode="simd"):
                mask, _ = update_mask(VL, elem_bits=32)
                decay_pre = vload(self.decay_exp, 0)
                decay_post = vload(self.decay_exp, VL)
                key_pre = vload(self.key, 0)
                key_post = vload(self.key, VL)
                query_pre = vload(self.query, 0)
                query_post = vload(self.query, VL)
                for dv in dsl_range(0, self.row_block, 1, unroll=self.state_update_unroll):
                    offset = dv * TILE
                    delta = vload_broadcast(self.delta_row, dv)
                    state_pre = vload(self.state, offset)
                    update_pre = vmul(delta, key_pre, mask=mask)
                    state_pre = vmadd(state_pre, decay_pre, update_pre, mask=mask)
                    state_post = vload(self.state, offset + VL)
                    update_post = vmul(delta, key_post, mask=mask)
                    state_post = vmadd(state_post, decay_post, update_post, mask=mask)
                    vstore(self.state, offset, state_pre, mask)
                    vstore(self.state, offset + VL, state_post, mask)
                    output_post = vmul(state_post, query_post, mask=mask)
                    output = vmadd(state_pre, query_pre, output_post, mask=mask)
                    output = vreduce_sum(output, mask=mask)
                    vstore_first(self.out, dv, output)

    @jit
    def publish_replay_k(self, replay_k_gm):
        """Publish the FP16 key produced by normalization."""
        mem_copy(replay_k_gm, self.replay_k.next_read())

    @jit
    def publish_replay_decay(self, replay_decay_gm):
        """Publish the FP32 decay produced by gate activation."""
        mem_copy(replay_decay_gm, self.replay_decay.next_read())

    @jit
    def publish_replay_u(self, replay_u_gm):
        """Publish the FP16 correction produced by delta computation."""
        mem_copy(replay_u_gm, self.replay_u.next_read())

class OutputGateStage:
    """RMSNorm and sigmoid output gate for one complete value head."""

    def __init__(self):
        self.gamma_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((TILE,)))
        self.gate_input = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.output = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)

    @jit
    def load_gamma(self, output_norm_weight_gm: Tensor):
        mem_copy(self.gamma_fp32, output_norm_weight_gm)

    def issue_gate(self, gate_gm):
        mem_copy(self.gate_input.next_write(), gate_gm)

    @jit
    def apply_and_store(self, output_gm, rms_norm_eps: float, recurrent_output):
        """Apply FP32 RMSNorm and sigmoid, then publish gated BF16."""
        gate_input_slot = self.gate_input.next_read()
        output_slot = self.output.next_write()
        with vf(mode='simd'):
            full, _ = update_mask(VL, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            raw_pre = vload(recurrent_output, 0)
            raw_post = vload(recurrent_output, VL)
            sum_pre = vreduce_sum(vmul(raw_pre, raw_pre, mask=full), mask=full)
            sum_post = vreduce_sum(vmul(raw_post, raw_post, mask=full), mask=full)
            total_sum = vadd(vdup(sum_pre, mask=full), vdup(sum_post, mask=full), mask=full)
            mean_square = vmuls(total_sum, 1.0 / TILE, mask=full)
            mean_square = vadds(mean_square, rms_norm_eps, mask=full)
            root_mean_square = vsqrt(mean_square, mask=full)
            inverse_rms = vdiv(one, root_mean_square, mask=full)
            for segment in range(D_SEGMENTS):
                offset = segment * VL
                raw = vload(recurrent_output, offset)
                gamma = vload(self.gamma_fp32, offset)
                normalized = vmul(raw, inverse_rms, mask=full)
                normalized = vmul(normalized, gamma, mask=full)
                gate_bf16 = vload_unpack(gate_input_slot, offset, unpack_mode=UnpackMode.B16_TO_B32)
                gate = vcast(gate_bf16, dtypes.float32, mask=full)
                activated_gate = vneg(gate, mask=full)
                activated_gate = vexp(activated_gate, mask=full)
                activated_gate = vadds(activated_gate, 1.0, mask=full)
                activated_gate = vdiv(one, activated_gate, mask=full)
                final_output = vmul(normalized, activated_gate, mask=full)
                final_bf16 = vcast(final_output, dtypes.bfloat16, mask=full)
                vstore_pack(output_slot, offset, final_bf16, full, pack_mode=PackMode.B32_TO_B16)
        mem_copy(output_gm, output_slot)

@jit
def _recurrent_item_index_Generic(item, batch_size: int, num_heads: int, nb_group_batch: int):
    """Order heads before batches within each complete OProj publication block.

    The last block uses its actual batch count, so no padded task can read or
    overwrite another request's state. Publication counters remain task ordinals.
    """
    group_tasks = nb_group_batch * num_heads
    group_start = item // group_tasks * nb_group_batch
    group_batch = batch_size - group_start
    if group_batch > nb_group_batch:
        group_batch = nb_group_batch
    offset = item % group_tasks
    batch = group_start + offset % group_batch
    head = offset // group_batch
    return batch * num_heads + head

@jit
def prefetch_recurrent_item_Generic(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, item, batch_size: int, seq_len: int, num_heads: int, row_block: int, nb_group_batch: int=1):
    """Issue token-0 inputs for one complete batch/head item."""
    batch_index, value_head = idx2crd(_recurrent_item_index_Generic(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
    base = batch_index * seq_len
    recurrent_stage.prefetch_inputs(tile_slice(k_workspace_gm, (1, TILE), (base, value_head)), tile_slice(q_workspace_gm, (1, TILE), (base, value_head)), tile_slice(decay_workspace_gm, (1, TILE), (base, value_head)), tile_slice(v_workspace_gm, (1, row_block), (base, value_head)), tile_slice(beta_workspace_gm, (1, 1), (base, value_head)))
    output_gate_stage.issue_gate(tile_slice(output_gate_workspace_gm, (1, row_block), (base, value_head)))

@jit
def prefetch_recurrent_state_Generic(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, item, batch_size: int, seq_len: int, num_heads: int, row_block: int, nb_group_batch: int=1):
    """Read the immutable checkpoint for one batch/head item."""
    batch_index, value_head = idx2crd(_recurrent_item_index_Generic(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
    recurrent_stage.load_state(tile_slice(initial_state_gm[batch_index, value_head, None, None], (row_block, TILE), (0, 0)))

@jit
def run_recurrent_wave_Generic(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, item_start, item_end, batch_size: int, seq_len: int, num_heads: int, row_block: int, scale_value: float, lower_bound: float, rms_norm_eps: float, defer_final_snapshot: bool=False, first_inputs_prefetched: bool=False, first_state_prefetched: bool=False, next_item_stride: int=0, nb_group_batch: int=1):
    """Run NB tasks and carry the same order into token/state prefetch."""
    for item in range(item_start, item_end):
        batch_index, value_head = idx2crd(_recurrent_item_index_Generic(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
        base = batch_index * seq_len
        if not const_expr(first_inputs_prefetched):
            prefetch_recurrent_item_Generic(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)
        if not const_expr(first_state_prefetched):
            recurrent_stage.load_state(tile_slice(initial_state_gm[batch_index, value_head, None, None], (row_block, TILE), (0, 0)))
        for token in range(seq_len):
            recurrent_stage.normalize_qk(scale_value)
            recurrent_stage.publish_replay_k(tile_slice(replay_k_gm[batch_index, token, None, None], (1, TILE), (value_head, 0)))
            recurrent_stage.activate_g_beta(lower_bound, value_head)
            recurrent_stage.publish_replay_decay(tile_slice(replay_decay_gm[batch_index, token, None, None], (1, TILE), (value_head, 0)))
            if token + 1 < seq_len:
                next_row = base + token + 1
                recurrent_stage.prefetch_inputs(tile_slice(k_workspace_gm, (1, TILE), (next_row, value_head)), tile_slice(q_workspace_gm, (1, TILE), (next_row, value_head)), tile_slice(decay_workspace_gm, (1, TILE), (next_row, value_head)), tile_slice(v_workspace_gm, (1, row_block), (next_row, value_head)), tile_slice(beta_workspace_gm, (1, 1), (next_row, value_head)))
                output_gate_stage.issue_gate(tile_slice(output_gate_workspace_gm, (1, row_block), (next_row, value_head)))
            recurrent_stage.compute_delta()
            recurrent_stage.publish_replay_u(tile_slice(replay_u_gm[batch_index, token, None, None], (1, row_block), (value_head, 0)))
            recurrent_stage.update_state()
            output_gate_stage.apply_and_store(tile_slice(q_workspace_gm, (1, row_block), (base + token, value_head)), rms_norm_eps, recurrent_stage.out)
            if next_item_stride > 0:
                if token + 1 == seq_len:
                    next_item = item + next_item_stride
                    if next_item < batch_size * num_heads:
                        prefetch_recurrent_item_Generic(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, next_item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)
                        prefetch_recurrent_state_Generic(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, next_item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)

class _TiledOutputProjectionStage_Generic:
    """Shared output projection with compile-time tile mapping and buffer sizes."""

    def __init__(self, tile_width: int=128, row_count: int=TILE, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0, store_l2_cache_ctl: int=0, tiles_per_core: int=2, *, kc: int=OPROJ_KC, resident_input: bool=False, resident_weight: bool=False, tile_stride: int=1, l0c_depth: int=1, row_capacity: int=64):
        self.tiles_per_core = int(tiles_per_core)
        self.tile_width = int(tile_width)
        self.row_count = row_count
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.store_l2_cache_ctl = int(store_l2_cache_ctl)
        self.kc = int(kc)
        self.resident_input = resident_input
        self.resident_weight = resident_weight
        self.tile_stride = int(tile_stride)
        self.row_capacity = int(row_capacity)
        self.ks = OPROJ_KS
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.resident_weight_rows, 6 * TILE)), data_format='nz')
        else:
            self._mc2_b_l1_layout = make_layout((self.tile_width, self.kc))
            self._mc2_b_l1_format = 'nz'
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, self.kc)), depth=2, data_format='nz')
        self._mc2_a_l1_layout = make_layout((self.row_capacity * (768 if self.resident_input else self.kc),))
        self._mc2_a_l1_format = 'nd'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity * (768 if self.resident_input else self.kc),)), depth=1 if self.resident_input else 2, data_format='nd')
        self.a_l1_shape = (self.row_count, 768 if self.resident_input else self.kc)
        self._mc2_l0a_layout = make_layout((self.row_count, self.ks))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity, self.ks)), depth=2, data_format='nz')
        self.l0a_shape = (self.row_count, self.ks)
        self._mc2_l0b_layout = make_layout((self.tile_width, self.ks))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, self.ks)), depth=2, data_format='nz')
        self._mc2_l0c_layout = make_layout((self.row_count, self.tile_width))
        self._mc2_l0c_format = 'nz'
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity, self.tile_width)), depth=l0c_depth, data_format='nz')
        self.l0c_shape = (self.row_count, self.tile_width)

    @jit
    def prefetch_weight(self, weight_gm: Tensor):
        """Keep this AIC's complete output-width-by-K768 Weight-NZ shard in L1."""
        if const_expr(self.resident_weight):
            resident_shards = ceil_div(weight_gm.shape[0], self.resident_weight_rows)
            if get_block_idx() < resident_shards:
                mem_copy(self.b_l1, tile_slice(weight_gm, (self.resident_weight_rows, 6 * TILE), (get_block_idx(), 0)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def project(self, out_gm: Tensor, gated_workspace_gm: Tensor, weight_gm: Tensor, k_tiles: int, row_tile: int):
        """Compute each AIC's assigned output tiles."""
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        wave_end = wave_start + self.row_count
        gated_wave = gated_workspace_gm[wave_start:wave_end, None]
        out_wave = out_gm[wave_start:wave_end, None]
        if const_expr(self.resident_input):
            resident_a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(resident_a, tile_slice(gated_wave, (self.row_capacity, 768), (0, 0)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
        first_tile = get_block_idx() * self.tiles_per_core
        for local_tile in range(self.tiles_per_core):
            if const_expr(self.resident_input):
                output_tile = get_block_idx() * self.tiles_per_core + local_tile
            elif const_expr(self.tile_stride != 1):
                output_tile = get_block_idx() + local_tile * self.tile_stride
            else:
                output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
                for kc_idx in range(k_tiles * TILE // self.kc):
                    if const_expr(self.resident_input):
                        a_panel = tile_slice(resident_a, (self.row_capacity, self.kc), (0, kc_idx))
                    else:
                        a_panel = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
                        mem_copy(a_panel, tile_slice(gated_wave, (self.row_capacity, self.kc), (0, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                    if const_expr(self.resident_weight):
                        b_panel = tile_slice(self.b_l1, (self.tile_width, self.kc), (local_tile, kc_idx))
                    else:
                        b_panel = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
                        mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                        l0a_slot_source_5 = tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks_idx))
                        l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_5.shape))]
                        mem_copy(l0a_slot, l0a_slot_source_5)
                        l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                        l0b_slot_source_14 = tile_slice(b_panel, (self.tile_width, self.ks), (0, ks_idx))
                        l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_14.shape))]
                        mem_copy(l0b_slot, l0b_slot_source_14)
                        matmul(accumulator, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator, options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))

class BetaZSharedStage_Generic:
    """Share one hidden KC load between the last gate head and Beta."""

    def __init__(self, rows, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.rows = rows
        self.half = rows // 2
        self._mc2_a_layout = make_layout((128 * 256,))
        self._mc2_a_format = 'nd'
        self.a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128 * 256,)), depth=2, data_format='nd')
        self.a_shape = (rows, 256)
        self._mc2_z_layout = make_layout((128, 256))
        self._mc2_z_format = 'nz'
        self.z = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 256)), depth=2, data_format='nz')
        self._mc2_la_layout = make_layout((rows, 128))
        self._mc2_la_format = 'nz'
        self.la = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((128, 128)), depth=2, data_format='nz')
        self.la_shape = (rows, 128)
        self.lz = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write()
        self._mc2_lb_layout = make_layout((16, 128))
        self._mc2_lb_format = 'nz'
        self.lb = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((16, 128)), depth=2, data_format='nz')
        self.cz = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((rows, 128)), data_format='nz')
        self.cb = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, 16)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((rows, 16)), data_format='nz')

    @jit
    def project(self, hidden_gm, z_weight_gm, beta_weight_gm, z_gm, beta_gm, subblock):
        beta_l1 = Buffer(MemLoc.L1, beta_weight_gm.dtype, make_layout((BETA_TILE, HIDDEN_SIZE)), data_format='nz').reinterpret(layout=beta_weight_gm.layout, data_format='nz', physical_layout=beta_weight_gm.physical_layout)
        mem_copy(beta_l1, beta_weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc in range(HIDDEN_SIZE // PROJECTION_KC):
            a_slot = self.a.next_write().reinterpret(layout=self._mc2_a_layout, data_format=self._mc2_a_format).reinterpret(layout=make_layout(self.a_shape), data_format='nz')
            mem_copy(a_slot, tile_slice(hidden_gm, (128, 256), (0, kc)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            z_slot = self.z.next_write().reinterpret(layout=self._mc2_z_layout, data_format=self._mc2_z_format)
            mem_copy(z_slot, tile_slice(z_weight_gm, (128, 256), (5, kc)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks in range(2):
                la_slot = self.la.next_write().reinterpret(layout=self._mc2_la_layout, data_format=self._mc2_la_format)
                la_slot_source = tile_slice(a_slot, (128, 128), (0, ks))
                la_slot = la_slot[tuple(map(slice, la_slot_source.shape))]
                mem_copy(la_slot, la_slot_source)
                mem_copy(self.lz, tile_slice(z_slot, (128, 128), (0, ks)))
                matmul(self.cz, la_slot, self.lz, init=kc == 0 and ks == 0)
                lb_slot = self.lb.next_write().reinterpret(layout=self._mc2_lb_layout, data_format=self._mc2_lb_format)
                mem_copy(lb_slot, tile_slice(beta_l1, (16, 128), (0, kc * 2 + ks)))
                matmul(self.cb, la_slot, lb_slot, init=kc == 0 and ks == 0)
        mem_copy(z_gm[0:self.rows, None], self.cz)
        mem_copy(beta_gm[0:self.rows, None], self.cb)
        cube_sync_all()

class _GridSchedule_Generic:
    """Compile-time branch configuration with one shared KDA wave schedule."""

    def __init__(self, block_num: int, hidden_size: int, num_heads: int):
        self.state_store_l2_cache_ctl = 0
        self.block_num = block_num
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.projection_groups = 8
        self.batch_tile = BATCH_TILE
        self.qkv_block_count = 3 * num_heads
        self.output_gate_block_count = num_heads
        self.beta_block = self.qkv_block_count + num_heads
        self.low_rank_block = self.beta_block + 1
        self.recurrent_wave_count = 2
        self.output_tiles_per_core = {8: 7, 16: 2, 24: 2, 28: 1, 32: 1}[block_num]
        self.output_tile_width = {8: 128, 16: 256, 24: 256, 28: 256, 32: 256}[block_num]
        activation_channel_bytes = 2 * 64 * OPROJ_KC * 2
        self.output_weight_resident = self.output_tile_width * self.output_tiles_per_core * num_heads * TILE * 2 + activation_channel_bytes <= cannbotdsl.get_mem_size('l1')
        self.projection_input_l2_cache_ctl = 0
        self.projection_weight_l2_cache_ctl = 4
        self.output_input_l2_cache_ctl = 0
        self.output_weight_l2_cache_ctl = 0
        self.output_store_l2_cache_ctl = 0
        self.batch_groups: object
        self.seq_len: object
        self.row_count: object
        self.projection_row_block: object
        self.recurrent_wave_rows: object

    @jit
    def _run_qkvg_task(self, projection_stage: ProjectionStage_Generic, conv_stage: ConvSiluStage_Generic, hidden_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, qkv_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind, projection_head, batch_start, batch_count, subblock_idx, k_tiles):
        """Run one complete QKV+Conv or gate projection task."""
        if projection_kind == 0:
            projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, projection_head, k_tiles)
            batches_per_subblock = batch_count // 2
            selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)), data_format='nd')
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    projection = candidate_head // self.num_heads
                    value_head = candidate_head - projection * self.num_heads
                    conv_stage.load_weight(tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                        history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                        if cache_index != 0:
                            state_view = conv_state_gm[cache_index, None, None]
                            for history_row in range(CONV_KERNEL - 1):
                                mem_copy(tile_slice(selected_history, (1, TILE), (local_batch * (CONV_KERNEL - 1) + history_row, 0)), tile_slice(state_view, (1, TILE), (history_offset + history_row, candidate_head)))
            projection_stage.acquire_result()
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index == 0:
                            conv_stage.zero_sequence(local_batch)
                        else:
                            history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                            conv_stage.install_history(history_view)
                            state_view = conv_state_gm[cache_index, None, None]
                            for cache_row in range(2):
                                mem_copy(tile_slice(state_view, (1, TILE), (cache_row, candidate_head)), tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                            conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index != 0:
                            state_view = conv_state_gm[cache_index, None, None]
                            for cache_token in range(self.seq_len):
                                mem_copy(tile_slice(state_view, (1, TILE), (cache_token + 2, candidate_head)), tile_slice(conv_stage.raw_bf16, (1, TILE), (local_batch * self.seq_len + cache_token, 0)))
            vec_sync_all()
            if projection_head < self.num_heads:
                projection_stage.publish_source(tile_slice(q_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)), conv_stage.output_bf16, subblock_idx)
            elif projection_head < 2 * self.num_heads:
                projection_stage.publish_source(tile_slice(k_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head - self.num_heads)), conv_stage.output_bf16, subblock_idx)
            else:
                projection_stage.publish_source(tile_slice(v_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head - 2 * self.num_heads)), conv_stage.output_bf16, subblock_idx)
        else:
            projection_stage.project(hidden_gm, output_gate_weight_gm, projection_head, k_tiles)
            projection_stage.publish(tile_slice(output_gate_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)), subblock_idx)
        vec_sync_all()

    @jit
    def _run_frontend_main_task(self, projection_stage: ProjectionStage_Generic, conv_stage: ConvSiluStage_Generic, low_rank_stage: LowRankDecayStage_Generic, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind, projection_head, batch_start, batch_count, subblock_idx, k_tiles):
        rows = projection_stage.row_capacity
        row_tile = batch_start // batch_count
        hidden_tile = make_tiler((rows, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((rows, self.num_heads * TILE), alignment=(16, 16))
        if projection_kind < 2:
            self._run_qkvg_task(projection_stage, conv_stage, tile_slice(hidden_gm, hidden_tile, (row_tile, 0)), tile_slice(q_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(k_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(v_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(output_gate_workspace_gm, qkv_tile, (row_tile, 0)), qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind, projection_head, batch_start, batch_count, subblock_idx, k_tiles)
        else:
            low_rank_stage.project(tile_slice(decay_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(hidden_gm, hidden_tile, (row_tile, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _prefetch_n384_panel(self, conv_stage: ConvSiluStage_Generic, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index != 0:
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _consume_n384_panel(self, projection_stage: _ResidentN384ProjectionStage_Generic, conv_stage: ConvSiluStage_Generic, selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                if cache_index == 0:
                    conv_stage.zero_sequence(local_batch)
                else:
                    history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                    conv_stage.install_history(history_view)
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)), tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                    conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    mem_copy(tile_slice(state_view[None, 2:2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)), tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

    @jit
    def _consume_n384_triplet(self, projection_stage: _ResidentN384ProjectionStage_Generic, conv_stage: ConvSiluStage_Generic, selected_history, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx):
        history0 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (0, 0))
        history1 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (1, 0))
        history2 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (2, 0))
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(conv_stage, history0, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 0)
        self._prefetch_n384_panel(conv_stage, history1, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 1)
        self._prefetch_n384_panel(conv_stage, history2, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 2)
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(projection_stage, conv_stage, history0, weight0, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 0)
        projection_stage.acquire_result1()
        self._consume_n384_panel(projection_stage, conv_stage, history1, weight1, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 1)
        projection_stage.acquire_result2()
        self._consume_n384_panel(projection_stage, conv_stage, history2, weight2, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 2)

    @jit
    def _frontend_adaptive_n384(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        """Balance every group's eight M128xN384 tasks across the launch grid."""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        task_count = self.batch_groups * self.projection_groups
        batches_per_subblock = BATCH_TILE // 2
        for task_idx in range(block_idx, task_count, block_num):
            n_macro = task_idx // self.batch_groups
            m_group = task_idx - n_macro * self.batch_groups
            batch_base = m_group * BATCH_TILE + subblock_idx * batches_per_subblock
            onchip_rewind(reset_sync_id=True)
            if n_macro == 7 and task_count <= block_num:
                projection_stage = GateDecayProjectionStage_Generic(self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                projection_stage.matmul_hidden3_fa(hidden_gm, output_gate_weight_gm, fa_weight_gm, m_group, k_tiles)
                projection_stage.publish_gate(output_gate_workspace_gm, m_group, subblock_idx)
                projection_stage.project_fb(decay_workspace_gm, fb_weight_gm, m_group, subblock_idx)
            else:
                projection_stage = _ResidentN384ProjectionStage_Generic(self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                conv_stage = ConvSiluStage_Generic(self.seq_len, TILE // 2)
                selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * batches_per_subblock * (CONV_KERNEL - 1), TILE)), data_format='nd')
                if n_macro < 6:
                    projection_stage.matmul_hidden3(hidden_gm, qkv_weight_gm, m_group, n_macro, k_tiles)
                else:
                    projection_stage.matmul_hidden3(hidden_gm, output_gate_weight_gm, m_group, n_macro - 6, k_tiles)
                self._consume_n384_triplet(projection_stage, conv_stage, selected_history, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx)

    @jit
    def _frontend_adaptive_auxiliary(self, decay_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor):
        """Place Beta and multi-wave decay tasks on the lightest AICs."""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        task_count = self.batch_groups * 8
        extra_task_cores = task_count % block_num
        aux_start = block_num - 8 if extra_task_cores == 0 else extra_task_cores
        aux_slot = (block_idx - aux_start + block_num) % block_num
        auxiliary_count = self.batch_groups if task_count <= block_num else 2 * self.batch_groups
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        for auxiliary_idx in range(aux_slot, auxiliary_count, block_num):
            onchip_rewind(reset_sync_id=True)
            if auxiliary_idx < self.batch_groups:
                m_group = auxiliary_idx
                beta_stage = ProjectionStage_Generic(row_count=TILE, row_capacity=TILE, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
                beta_stage.project_to_gm(tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)), beta_weight_gm, tile_slice(beta_workspace_gm, (TILE, BETA_TILE), (m_group, 0)), 0, k_tiles)
                vec_sync_all()
            else:
                m_group = auxiliary_idx - self.batch_groups
                projection_stage = ProjectionStage_Generic(row_count=TILE, row_capacity=TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
                low_rank_stage = LowRankDecayStage_Generic(projection_stage, self.num_heads)
                low_rank_stage.project(tile_slice(decay_workspace_gm, (TILE, self.num_heads * TILE), (m_group, 0)), tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _frontend_tail(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        """Exact host-model task order; cores progress without a grid barrier."""
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        groups = replay_decay_gm.shape[0] // 16
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        frontend_weight_l2_cache_ctl = 1
        full_qkv_count = 32 if groups == 2 else groups * 18
        full_gate_count = 0 if groups == 2 else 7 if groups == 3 else 20
        full_stage = ProjectionStage_Generic(row_count=128, row_capacity=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
        full_conv = ConvSiluStage_Generic(8, 64, row_capacity=64)
        full_decay = LowRankDecayStage_Generic(full_stage, self.num_heads)
        for local_round in range(groups - 1):
            ordinal = local_round * 32 + block_idx
            projection_kind = 0
            logical = ordinal
            if ordinal >= full_qkv_count:
                projection_kind = 1
                logical = ordinal - full_qkv_count
                if logical >= full_gate_count:
                    projection_kind = 2
                    logical = logical - full_gate_count
            projection_head = logical // groups
            group = logical % groups
            self._run_frontend_main_task(full_stage, full_conv, full_decay, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind, projection_head, group * 16, 16, subblock_idx, k_tiles)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        if groups == 2 or (groups == 3 and block_idx < 12):
            half_stage = ProjectionStage_Generic(row_count=64, row_capacity=64, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            half_conv = ConvSiluStage_Generic(8, 32, row_capacity=32)
            half_decay = LowRankDecayStage_Generic(half_stage, self.num_heads)
            projection_kind = 1
            logical = block_idx // 2 + 7
            if groups == 2:
                if block_idx < 8:
                    projection_kind = 0
                    logical = block_idx // 2 + 32
                elif block_idx < 28:
                    logical = (block_idx - 8) // 2
                else:
                    projection_kind = 2
                    logical = (block_idx - 28) // 2
            projection_head = logical // groups
            group = logical % groups
            batch_start = group * 16 + block_idx % 2 * 8
            self._run_frontend_main_task(half_stage, half_conv, half_decay, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind, projection_head, batch_start, 8, subblock_idx, k_tiles)
            cube_sync_all()
            vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        quarter_core = 0 if groups == 2 else 12 if groups == 3 else 8
        quarter_count = 8 if groups == 2 else 20 if groups == 3 else 16
        if block_idx >= quarter_core and block_idx < quarter_core + quarter_count:
            quarter_stage = ProjectionStage_Generic(row_count=32, row_capacity=32, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            piece = block_idx - quarter_core
            first_gate = 10 if groups == 2 else 13 if groups == 3 else 20
            logical = first_gate + piece // 4
            projection_head = logical // groups
            group = logical % groups
            row_tile = group * 4 + piece % 4
            quarter_stage.project(tile_slice(hidden_gm, (32, self.hidden_size), (row_tile, 0)), output_gate_weight_gm, projection_head, k_tiles)
            quarter_stage.publish(tile_slice(output_gate_workspace_gm, (32, TILE), (row_tile, projection_head)), subblock_idx)
            cube_sync_all()
            vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        beta_group = -1
        if groups == 2:
            if block_idx >= 8 and block_idx < 10:
                beta_group = block_idx - 8
        elif groups == 3:
            if block_idx >= 12 and block_idx <= 20 and (block_idx % 4 == 0):
                beta_group = (block_idx - 12) // 4
        elif block_idx >= 24 and block_idx < 28:
            beta_group = block_idx - 24
        if beta_group >= 0:
            beta_stage = ProjectionStage_Generic(row_count=128, row_capacity=128, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            beta_stage.project_to_gm(tile_slice(hidden_gm, (128, self.hidden_size), (beta_group, 0)), beta_weight_gm, tile_slice(beta_workspace_gm, (128, BETA_TILE), (beta_group, 0)), 0, k_tiles)

    @jit
    def _frontend_flat_m128(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        block_num = self.block_num
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        groups = replay_decay_gm.shape[0] // BATCH_TILE
        task_count = groups * 24
        round_count = ceil_div(task_count, block_num)
        hidden_tile = make_tiler((128, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((128, self.num_heads * TILE), alignment=(16, 16))
        beta_tile = make_tiler((128, BETA_TILE), alignment=(16, 16))
        projection_stage = ProjectionStage_Generic(row_count=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl, row_capacity=128)
        conv_stage = ConvSiluStage_Generic(self.seq_len, 64, row_capacity=64)
        for local_round in range(round_count):
            task = local_round * block_num + block_idx
            if task < task_count:
                group = task // 24
                projection = task - group * 24
                batch_start = group * 16
                self._run_qkvg_task(projection_stage, conv_stage, tile_slice(hidden_gm, hidden_tile, (group, 0)), tile_slice(q_workspace_gm, qkv_tile, (group, 0)), tile_slice(k_workspace_gm, qkv_tile, (group, 0)), tile_slice(v_workspace_gm, qkv_tile, (group, 0)), tile_slice(output_gate_workspace_gm, qkv_tile, (group, 0)), qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind=0 if projection < 18 else 1, projection_head=projection if projection < 18 else projection - 18, batch_start=batch_start, batch_count=16, subblock_idx=subblock_idx, k_tiles=k_tiles)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        aux_kind = -1
        aux_group = 0
        tail_tasks = task_count % get_block_num()
        aux_start = 2 if tail_tasks == 0 else tail_tasks + 2
        beta_gap = groups if tail_tasks == 0 else 0
        beta_start = aux_start + groups + beta_gap
        if block_idx >= aux_start and block_idx < aux_start + groups:
            aux_kind = 0
            aux_group = block_idx - aux_start
        elif block_idx >= beta_start and block_idx < beta_start + groups:
            aux_kind = 1
            aux_group = block_idx - beta_start
        if aux_kind == 0:
            auxiliary_stage = ProjectionStage_Generic(row_count=128, row_capacity=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
            low_rank_stage = LowRankDecayStage_Generic(auxiliary_stage, self.num_heads)
            low_rank_stage.project(tile_slice(decay_workspace_gm, qkv_tile, (aux_group, 0)), tile_slice(hidden_gm, hidden_tile, (aux_group, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)
        elif aux_kind == 1:
            beta_stage = ProjectionStage_Generic(row_count=128, row_capacity=128, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
            beta_stage.project_to_gm(tile_slice(hidden_gm, hidden_tile, (aux_group, 0)), beta_weight_gm, tile_slice(beta_workspace_gm, beta_tile, (aux_group, 0)), 0, k_tiles)

    @jit
    def _frontend_24_single_group(self, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm):
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if block_idx < 18:
            vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
            projection_stage = ProjectionStage_Generic(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
            conv_stage = ConvSiluStage_Generic(self.seq_len, self.projection_row_block)
            self._run_qkvg_task(projection_stage, conv_stage, hidden_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, 0, block_idx, 0, BATCH_TILE, subblock_idx, k_tiles)
            vec_sync_block_wait(PIPE.S, 0, mode=0)
            vec_sync_block_wait(PIPE.S, 3, mode=0)
            vec_sync_block_wait(PIPE.S, 4, mode=0)
        else:
            onchip_rewind(reset_sync_id=True)
            if block_idx < 23:
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 1, mode=2)
                cube_sync_block_wait(PIPE.S, 1, mode=2)
                projection_stage = ProjectionStage_Generic(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                first_kc = (block_idx - 18) * 6 if block_idx < 21 else 18 + (block_idx - 21) * 5
                kc_count = 6 if block_idx < 21 else 5
                accumulator = projection_stage.l0c.next_write().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format).reinterpret(layout=make_layout(projection_stage.l0c_shape), data_format='nz')
                for local_kc in range(kc_count):
                    kc = first_kc + local_kc
                    a_slot = projection_stage.a_l1.next_write().reinterpret(layout=projection_stage._mc2_a_l1_layout, data_format=projection_stage._mc2_a_l1_format).reinterpret(layout=make_layout(projection_stage.a_l1_shape), data_format='nz')
                    b_slot = projection_stage.b_l1.next_write().reinterpret(layout=projection_stage._mc2_b_l1_layout, data_format=projection_stage._mc2_b_l1_format)
                    mem_copy(a_slot, tile_slice(hidden_gm, (128, 256), (0, kc)), options=copy_options(l2_cache_ctl=self.projection_input_l2_cache_ctl))
                    mem_copy(b_slot, tile_slice(fa_weight_gm, (128, 256), (0, kc)), options=copy_options(l2_cache_ctl=self.projection_weight_l2_cache_ctl))
                    for ks in range(2):
                        a_input = projection_stage.l0a.next_write().reinterpret(layout=projection_stage._mc2_l0a_layout, data_format=projection_stage._mc2_l0a_format).reinterpret(layout=make_layout(projection_stage.l0a_shape), data_format='nz')
                        b_input = projection_stage.l0b.next_write().reinterpret(layout=projection_stage._mc2_l0b_layout, data_format=projection_stage._mc2_l0b_format)
                        mem_copy(a_input, tile_slice(a_slot, (128, 128), (0, ks)))
                        mem_copy(b_input, tile_slice(b_slot, (128, 128), (0, ks)))
                        matmul(accumulator, a_input, b_input, init=local_kc == 0 and ks == 0)
                mem_copy(norm_exchange_gm, projection_stage.l0c.next_read().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format).reinterpret(layout=make_layout(projection_stage.l0c_shape), data_format='nz'), options=copy_options(atomic_add=True))
                cube_sync_block_arrive(PIPE.FIXPIPE, 2, mode=2)
                vec_sync_block_wait(PIPE.S, 2, mode=2)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                projection_stage.project(hidden_gm, output_gate_weight_gm, block_idx - 18, k_tiles)
                projection_stage.publish(tile_slice(output_gate_workspace_gm, (128, 128), (0, block_idx - 18)), subblock_idx)
                vec_sync_all()
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                f_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128 * 128,)), depth=1, data_format='nd').next_write().reinterpret(layout=make_layout((self.row_count, 128)), data_format='nz')
                fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (block_idx - 18, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(tile_slice(decay_workspace_gm, (128, 128), (0, block_idx - 18)), projection_stage.l0c.next_read().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format).reinterpret(layout=make_layout(projection_stage.l0c_shape), data_format='nz'))
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 3, mode=0)
            else:
                acc_half = Buffer(MemLoc.UB, dtypes.float32, make_layout((64 * 128,)), data_format='nd').view(self.projection_row_block, 128)
                f_half = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((64 * 128,)), data_format='nd').view(self.projection_row_block, 128)
                with vf(mode='simd'):
                    full, _ = update_mask(VL, elem_bits=32)
                    zero = vdups(0.0, dtypes.float32, mask=full)
                    for segment in range(self.projection_row_block * 128 // VL):
                        vstore(acc_half, segment * VL, zero, full)
                vec_sync_all()
                mem_copy(tile_slice(norm_exchange_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)), (subblock_idx, 0)), acc_half)
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 3, mode=0)
                mem_copy(acc_half, tile_slice(norm_exchange_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)), (subblock_idx, 0)))
                vec_sync_all()
                with vf(mode='simd'):
                    full, _ = update_mask(VL, elem_bits=32)
                    for segment in range(self.projection_row_block * 128 // VL):
                        offset = segment * VL
                        value = vcast(vload(acc_half, offset), dtypes.bfloat16, mask=full)
                        vstore_pack(f_half, offset, value, full, pack_mode=PackMode.B32_TO_B16)
                vec_sync_all()
                mem_copy(tile_slice(fa_workspace_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)), (subblock_idx, 0)), f_half)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                fused = BetaZSharedStage_Generic(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                fused.project(hidden_gm, output_gate_weight_gm, beta_weight_gm, tile_slice(output_gate_workspace_gm, (128, 128), (0, 5)), beta_workspace_gm, subblock_idx)
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                onchip_rewind(reset_sync_id=True)
                projection_stage = ProjectionStage_Generic(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                f_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128 * 128,)), depth=1, data_format='nd').next_write().reinterpret(layout=make_layout((self.row_count, 128)), data_format='nz')
                fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (5, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(tile_slice(decay_workspace_gm, (128, 128), (0, 5)), projection_stage.l0c.next_read().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format).reinterpret(layout=make_layout(projection_stage.l0c_shape), data_format='nz'))
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 0, mode=0)

    @jit
    def _frontend_large(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.row_count = hidden_gm.shape[0]
        self.projection_row_block = self.row_count // 2
        self.recurrent_wave_rows = self.row_count // self.recurrent_wave_count
        batches_per_subblock = self.batch_tile // 2
        block_idx = get_block_idx()
        block_num = get_block_num()
        subblock_idx = get_subblock_id()
        n_tiles = self.qkv_block_count
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = group_idx * 9 + local_idx if local_idx < 9 else 18 + group_idx * 3 + local_idx - 9 if local_idx < 12 else 24 + group_idx if local_idx == 12 else 26 + group_idx * 3 + local_idx - 13
        if block_idx == self.beta_block:
            beta_stage = ProjectionStage_Generic(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl, tile_width=BETA_TILE)
            beta_stage.project_to_gm(hidden_gm, beta_weight_gm, beta_workspace_gm, 0, k_tiles)
        else:
            onchip_rewind(reset_sync_id=True)
            projection_stage = ProjectionStage_Generic(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
            low_rank_stage = LowRankDecayStage_Generic(projection_stage, self.num_heads)
            conv_stage = ConvSiluStage_Generic(self.seq_len, self.projection_row_block)
            selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)), data_format='nd')
            for n_idx in range(block_idx, n_tiles, block_num):
                projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, n_idx, k_tiles)
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        value_head = projection_head - projection * self.num_heads
                        channel_tile = projection * self.num_heads + value_head
                        conv_stage.load_weight(tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                            history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                            if cache_index != 0:
                                state_view = conv_state_gm[cache_index, None, None]
                                for history_row in range(CONV_KERNEL - 1):
                                    mem_copy(tile_slice(selected_history, (1, TILE), (local_batch * (CONV_KERNEL - 1) + history_row, 0)), tile_slice(state_view, (1, TILE), (history_offset + history_row, channel_tile)))
                projection_stage.acquire_result()
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            if cache_index == 0:
                                conv_stage.zero_sequence(local_batch)
                            else:
                                history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                                conv_stage.install_history(history_view)
                                state_view = conv_state_gm[cache_index, None, None]
                                for cache_row in range(2):
                                    mem_copy(tile_slice(state_view, (1, TILE), (cache_row, projection_head)), tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                                conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            if cache_index != 0:
                                state_view = conv_state_gm[cache_index, None, None]
                                for cache_token in range(self.seq_len):
                                    mem_copy(tile_slice(state_view, (1, TILE), (cache_token + 2, projection_head)), tile_slice(conv_stage.raw_bf16, (1, TILE), (local_batch * self.seq_len + cache_token, 0)))
                vec_sync_all()
                if n_idx < self.num_heads:
                    projection_stage.publish_source(tile_slice(q_workspace_gm, (128, TILE), (0, n_idx)), conv_stage.output_bf16, subblock_idx)
                elif n_idx < 2 * self.num_heads:
                    projection_stage.publish_source(tile_slice(k_workspace_gm, (128, TILE), (0, n_idx - self.num_heads)), conv_stage.output_bf16, subblock_idx)
                else:
                    projection_stage.publish_source(tile_slice(v_workspace_gm, (128, TILE), (0, n_idx - 2 * self.num_heads)), conv_stage.output_bf16, subblock_idx)
            if block_idx >= self.qkv_block_count and block_idx < self.beta_block:
                output_head = block_idx - self.qkv_block_count
                projection_stage.project(hidden_gm, output_gate_weight_gm, output_head, k_tiles)
                projection_stage.publish(tile_slice(output_gate_workspace_gm, (128, TILE), (0, output_head)), subblock_idx)
            if block_idx == self.low_rank_block:
                low_rank_stage.project(decay_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _execute_compact_s8(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = replay_decay_gm.shape[0] // BATCH_TILE
        self.seq_len = 8
        self.row_count = replay_decay_gm.shape[0] * self.seq_len
        self.projection_row_block = self.row_count // 2
        recurrent_items = replay_decay_gm.shape[0] * self.num_heads
        recurrent_lanes = min(48, 2 * self.block_num)
        recurrent_wave_count = ceil_div(recurrent_items, recurrent_lanes)
        self.recurrent_wave_rows = self.row_count // recurrent_wave_count
        if const_expr(self.block_num == 24):
            self._frontend_24_single_group(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        else:
            self._frontend_large(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        state_row_block = TILE
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = group_idx * 12 + local_idx if local_idx < 12 else 24 + group_idx * 4 + local_idx - 12
        recurrent_active = block_idx < recurrent_lanes // 2
        recurrent_stage = RecurrentKDAStage(state_row_block, self.num_heads, state_key_unroll=KDA_STATE_KEY_UNROLL, state_update_unroll=KDA_STATE_UPDATE_UNROLL)
        output_gate_stage = OutputGateStage()
        output_projection_stage = _TiledOutputProjectionStage_Generic(self.output_tile_width, self.recurrent_wave_rows, kc=OPROJ_KS * 2 if self.output_weight_resident else OPROJ_KC, tiles_per_core=self.output_tiles_per_core, resident_input=False, resident_weight=self.output_weight_resident, tile_stride=24 if self.block_num == 24 else 1, l0c_depth=2 if self.block_num == 24 else 1)
        if const_expr(self.output_weight_resident):
            output_projection_stage.prefetch_weight(o_proj_weight_gm)
        if recurrent_active:
            recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
            output_gate_stage.load_gamma(output_norm_weight_gm)
        for wave in range(recurrent_wave_count):
            item_start = wave * recurrent_lanes + block_idx * 2 + subblock_idx
            item_count = 1
            if recurrent_active:
                run_recurrent_wave_Generic(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, item_start, item_start + item_count, replay_decay_gm.shape[0], self.seq_len, self.num_heads, state_row_block, scale_value, lower_bound, rms_norm_eps, nb_group_batch=self.recurrent_wave_rows // self.seq_len)
            publish_batch_group_vector_grid_to_cube(3 + wave * 2, 4 + wave * 2)
            output_projection_stage.project(out_gm, q_workspace_gm, o_proj_weight_gm, self.num_heads, wave)

    @jit
    def _run_backend_stream(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        batch_size = replay_decay_gm.shape[0]
        total = batch_size * 6
        slot_capacity = 2 * get_block_num()
        slot_count = ceil_div(total, slot_capacity)
        chunk_rows = 8 * self.seq_len
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        recurrent_stage = RecurrentKDAStage(TILE, self.num_heads, state_key_unroll=KDA_STATE_KEY_UNROLL, state_update_unroll=KDA_STATE_UPDATE_UNROLL)
        output_gate_stage = OutputGateStage()
        if const_expr(self.block_num == 8):
            output_projection_stage = _TiledOutputProjectionStage_Generic(self.output_tile_width, chunk_rows, kc=384, tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=True, resident_weight=False, tile_stride=1, l0c_depth=2)
        elif const_expr(self.block_num == 16 or self.block_num == 24):
            output_projection_stage = _TiledOutputProjectionStage_Generic(self.output_tile_width, chunk_rows, kc=384, tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=False, resident_weight=False, tile_stride=self.block_num, l0c_depth=2)
        else:
            output_projection_stage = _TiledOutputProjectionStage_Generic(self.output_tile_width, chunk_rows, kc=384, tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=False, resident_weight=True, tile_stride=1, l0c_depth=1)
        output_projection_stage.prefetch_weight(o_proj_weight_gm)
        recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
        output_gate_stage.load_gamma(output_norm_weight_gm)
        first_item = block_idx * 2 + subblock_idx
        if first_item < total:
            prefetch_recurrent_item_Generic(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, first_item, batch_size, self.seq_len, 6, TILE, nb_group_batch=chunk_rows // self.seq_len)
            prefetch_recurrent_state_Generic(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, first_item, batch_size, self.seq_len, 6, TILE, nb_group_batch=chunk_rows // self.seq_len)
        for slot in range(slot_count):
            item = slot * slot_capacity + block_idx * 2 + subblock_idx
            if item < total:
                run_recurrent_wave_Generic(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, item, item + 1, batch_size, self.seq_len, 6, TILE, scale_value, lower_bound, rms_norm_eps, defer_final_snapshot=True, first_inputs_prefetched=True, first_state_prefetched=True, next_item_stride=2 * self.block_num, nb_group_batch=chunk_rows // self.seq_len)
            completed_before = slot * slot_capacity if slot * slot_capacity < total else total
            completed_after = (slot + 1) * slot_capacity if (slot + 1) * slot_capacity < total else total
            ready_before = completed_before // 48
            ready_after = completed_after // 48
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                output_projection_stage.project(out_gm, q_workspace_gm, o_proj_weight_gm, k_tiles=6, row_tile=chunk)
            onchip_rewind(reset_sync_id=True)

    @jit
    def _execute_task_pool_s8(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = replay_decay_gm.shape[0] // BATCH_TILE
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        self.recurrent_wave_rows = 64
        n384_task_count = self.batch_groups * 8
        use_n384 = n384_task_count * 4 >= self.block_num * 3
        use_32core_g2_tail = self.batch_groups == 2 and self.block_num == 32
        if use_n384:
            onchip_rewind(reset_sync_id=True)
            self._frontend_adaptive_n384(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            self._frontend_adaptive_auxiliary(decay_workspace_gm, beta_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm)
        elif use_32core_g2_tail:
            onchip_rewind(reset_sync_id=True)
            self._frontend_tail(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        else:
            onchip_rewind(reset_sync_id=True)
            self._frontend_flat_m128(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self._run_backend_stream(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)

    @jit
    def execute(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        execution_args = (out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)
        batch_groups = replay_decay_gm.shape[0] // BATCH_TILE
        frontend_panel_tasks = batch_groups * (self.qkv_block_count + self.output_gate_block_count)
        if const_expr(self.block_num >= 24) and frontend_panel_tasks <= self.block_num:
            self._execute_compact_s8(*execution_args)
        else:
            self._execute_task_pool_s8(*execution_args)

def _pack_conv_weights(conv1d_weight: torch.Tensor, num_heads: int) -> torch.Tensor:
    if tuple(conv1d_weight.shape) == (3, num_heads, CONV_KERNEL, TILE):
        return conv1d_weight
    if tuple(conv1d_weight.shape) == (3, CONV_KERNEL, TILE):
        return conv1d_weight[:, None, :, :].expand(3, num_heads, CONV_KERNEL, TILE).contiguous()
    if tuple(conv1d_weight.shape) == (CONV_KERNEL, 3 * num_heads * TILE):
        return conv1d_weight.view(CONV_KERNEL, 3, num_heads, TILE).permute(1, 2, 0, 3).contiguous()
    raise ValueError('conv1d_weight must be [3,N,4,128], [3,4,128], or [4,3*N*128]')

def _validate_runtime_scalars(scale: float, lower_bound: float, rms_norm_eps: float) -> tuple[float, float, float]:
    scale_value = float(scale)
    lower_bound_value = float(lower_bound)
    rms_norm_eps_value = float(rms_norm_eps)
    if not math.isfinite(scale_value):
        raise ValueError('scale must be finite')
    if not -5.0 <= lower_bound_value <= 0.0:
        raise ValueError('lower_bound must be in [-5,0]')
    if not math.isfinite(rms_norm_eps_value) or rms_norm_eps_value <= 0.0:
        raise ValueError('rms_norm_eps must be finite and positive')
    return (scale_value, lower_bound_value, rms_norm_eps_value)

def _mega_workspace_views(workspace, row_count, widths):
    regions = torch.split(workspace, [row_count * width for width in widths])
    views = []
    for region, width in zip(regions, widths):
        views.append(region.view(row_count, width))
    return tuple(views)
CORE_NUM = 32

class _Projection384Operations_Generic:
    """Projection operations shared by stages with independent buffer layouts."""
    projection_fp32: object

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (self.rows, PROJECTION_KC), (m_group, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
            mem_copy(b_l1_slot, tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                l0a_slot_source_3 = tile_slice(a_l1_slot, (self.rows, PROJECTION_KS), (0, ks_idx))
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_3.shape))]
                mem_copy(l0a_slot, l0a_slot_source_3)
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_slot_source_8 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_8.shape))]
                mem_copy(l0b_slot, l0b_slot_source_8)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_slot_source_9 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_9.shape))]
                mem_copy(l0b_slot, l0b_slot_source_9)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_slot_source_10 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_10.shape))]
                mem_copy(l0b_slot, l0b_slot_source_10)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.projection_half0

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.projection_half1

    @jit
    def acquire_result2(self):
        self.projection_fp32 = self.projection_half2

    @jit
    def cast_result(self):
        with vf(mode='simd'):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(self.rows // 2 * TILE // VL):
                offset = segment * VL
                value = vcast(vload(self.projection_fp32, offset), dtypes.bfloat16, mask=full)
                vstore_pack(self.projection_bf16, offset, value, full, pack_mode=PackMode.B32_TO_B16)

    @jit
    def publish(self, workspace_gm, m_group, output_head, subblock_idx, source):
        if const_expr(self.allow_tail):
            start = m_group * self.rows + subblock_idx * (self.rows // 2)
            valid = workspace_gm.shape[0] - start
            if valid > self.rows // 2:
                valid = self.rows // 2
            if valid > 0:
                mem_copy(workspace_gm[start:start + valid, output_head * TILE:(output_head + 1) * TILE], source[0:valid, None])
        else:
            self.publish_full(workspace_gm, m_group, output_head, subblock_idx, source)

    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, (self.rows, TILE), (m_group, output_head))
        out_half = tile_slice(whole_tile, make_tiler((self.rows // 2, TILE), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)

class _BaseProjection384_Generic(_Projection384Operations_Generic):
    """MxN384 projection that reuses each hidden panel for three outputs."""

    def __init__(self, rows=128, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        self.rows = int(rows)
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((self.rows, PROJECTION_KC))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.rows, PROJECTION_KC)), depth=2, data_format='nz')
        self.a_l1_shape = (self.rows, PROJECTION_KC)
        self._mc2_b_l1_layout = make_layout((3 * TILE, PROJECTION_KC))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((self.rows, PROJECTION_KS))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.rows, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0a_shape = (self.rows, PROJECTION_KS)
        self._mc2_l0b_layout = make_layout((TILE, PROJECTION_KS))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.rows, TILE)), depth=1, data_format='nz').next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.rows, TILE)), depth=1, data_format='nz').next_write()
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.rows, TILE)), depth=1, data_format='nz').next_write()
        self.projection_half0 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.rows // 2, TILE)), depth=1, data_format='nd').next_write()
        self.projection_half1 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.rows // 2, TILE)), depth=1, data_format='nd').next_write()
        self.projection_half2 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.rows // 2, TILE)), depth=1, data_format='nd').next_write()
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((self.rows // 2, TILE)), data_format='nd')
        self.projection_fp32: object

class _BaseProjection256_Generic(_Projection384Operations_Generic):
    """Two N128 accumulators, including the M256 L0C capacity boundary."""

    def __init__(self, rows, allow_tail=False):
        self.rows = int(rows)
        self.allow_tail = bool(allow_tail)
        self.input_l2_cache_ctl = 0
        self.weight_l2_cache_ctl = 4
        self._mc2_a_l1_layout = make_layout((rows, 256))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((rows, 256)), depth=2, data_format='nz')
        self.a_l1_shape = (rows, 256)
        self._mc2_b_l1_layout = make_layout((256, 256))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256, 256)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((rows, 64))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((rows, 64)), depth=2, data_format='nz')
        self.l0a_shape = (rows, 64)
        self._mc2_l0b_layout = make_layout((128, 64))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 64)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 128)), depth=1, data_format='nz').next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 128)), depth=1, data_format='nz').next_write()
        self._mc2_half_layout = make_layout((rows // 2, 128))
        self._mc2_half_format = 'nd'
        self.half = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((rows // 2, 128)), depth=1, data_format='nd')
        self.half_shape = (rows // 2, 128)
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((rows // 2, 128)), data_format='nd')

    @jit
    def matmul_hidden2(self, x, w, group, macro):
        for kc in range(28):
            a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            b = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
            if const_expr(self.allow_tail):
                valid = x.shape[0] - group * self.rows
                if valid > self.rows:
                    valid = self.rows
                mem_copy(a[0:valid, None], x[group * self.rows:group * self.rows + valid, kc * 256:(kc + 1) * 256], options=copy_options(l2_cache_ctl=0))
            else:
                mem_copy(a, tile_slice(x, (self.rows, 256), (group, kc)), options=copy_options(l2_cache_ctl=0))
            mem_copy(b, tile_slice(w, (256, 256), (macro, kc)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks in range(4):
                l0a = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                l0a_source = tile_slice(a, (self.rows, 64), (0, ks))
                l0a = l0a[tuple(map(slice, l0a_source.shape))]
                mem_copy(l0a, l0a_source)
                l0b = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_source = tile_slice(b, (128, 64), (0, ks))
                l0b = l0b[tuple(map(slice, l0b_source.shape))]
                mem_copy(l0b, l0b_source)
                matmul(self.l0c0, l0a, l0b, init=kc == 0 and ks == 0)
                l0b = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_source_2 = tile_slice(b, (128, 64), (1, ks))
                l0b = l0b[tuple(map(slice, l0b_source_2.shape))]
                mem_copy(l0b, l0b_source_2)
                matmul(self.l0c1, l0a, l0b, init=kc == 0 and ks == 0)

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.half.next_write().reinterpret(layout=self._mc2_half_layout, data_format=self._mc2_half_format).view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.half.next_write().reinterpret(layout=self._mc2_half_layout, data_format=self._mc2_half_format).view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))

class OutputProjectionStage_Generic:
    """Shared output projection with compile-time tile mapping and buffer sizes."""

    def __init__(self, tile_width: int=128, row_count: int=TILE, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0, store_l2_cache_ctl: int=0, tiles_per_core: int=2, *, kc: int=OPROJ_KC, resident_input: bool=False, resident_weight: bool=False, tile_stride: int=1, l0c_depth: int=1, row_capacity: int=64, num_heads: int=6, allow_tail: bool=False):
        self.allow_tail = bool(allow_tail)
        self.num_heads = int(num_heads)
        self.tiles_per_core = int(tiles_per_core)
        self.tile_width = int(tile_width)
        self.row_count = row_count
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.store_l2_cache_ctl = int(store_l2_cache_ctl)
        self.kc = int(kc)
        self.resident_input = resident_input
        self.resident_weight = resident_weight
        self.tile_stride = int(tile_stride)
        self.row_capacity = int(row_capacity)
        self.ks = OPROJ_KS
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.resident_weight_rows, self.num_heads * TILE)), data_format='nz')
        else:
            self._mc2_b_l1_layout = make_layout((self.tile_width, self.kc))
            self._mc2_b_l1_format = 'nz'
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, self.kc)), depth=2, data_format='nz')
        self._mc2_a_l1_layout = make_layout((self.row_capacity * (self.num_heads * TILE if self.resident_input else self.kc),))
        self._mc2_a_l1_format = 'nd'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity * (self.num_heads * TILE if self.resident_input else self.kc),)), depth=1 if self.resident_input else 2, data_format='nd')
        self.a_l1_shape = (self.row_count, self.num_heads * TILE if self.resident_input else self.kc)
        self._mc2_l0a_layout = make_layout((self.row_count, self.ks))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity, self.ks)), depth=2, data_format='nz')
        self.l0a_shape = (self.row_count, self.ks)
        self._mc2_l0b_layout = make_layout((self.tile_width, self.ks))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, self.ks)), depth=2, data_format='nz')
        self._mc2_l0c_layout = make_layout((self.row_count, self.tile_width))
        self._mc2_l0c_format = 'nz'
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity, self.tile_width)), depth=l0c_depth, data_format='nz')
        self.l0c_shape = (self.row_count, self.tile_width)

    @jit
    def prefetch_weight(self, weight_gm: Tensor):
        """Keep this AIC's complete output-width-by-K768 Weight-NZ shard in L1."""
        if const_expr(self.resident_weight):
            resident_shards = ceil_div(weight_gm.shape[0], self.resident_weight_rows)
            if get_block_idx() < resident_shards:
                mem_copy(self.b_l1, tile_slice(weight_gm, (self.resident_weight_rows, self.num_heads * TILE), (get_block_idx(), 0)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def project(self, out_gm: Tensor, gated_workspace_gm: Tensor, weight_gm: Tensor, k_tiles: int, row_tile: int):
        """Compute each AIC's assigned output tiles."""
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        wave_end = wave_start + self.row_count
        if const_expr(self.allow_tail):
            if wave_end > out_gm.shape[0]:
                wave_end = out_gm.shape[0]
        valid = wave_end - wave_start
        gated_wave = gated_workspace_gm[wave_start:wave_end, None]
        out_wave = out_gm[wave_start:wave_end, None]
        if const_expr(self.resident_input):
            resident_a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(resident_a, tile_slice(gated_wave, (self.row_capacity, self.num_heads * TILE), (0, 0)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
        first_tile = get_block_idx() * self.tiles_per_core
        for local_tile in range(self.tiles_per_core):
            if const_expr(self.resident_input):
                output_tile = get_block_idx() * self.tiles_per_core + local_tile
            elif const_expr(self.tile_stride != 1):
                output_tile = get_block_idx() + local_tile * self.tile_stride
            else:
                output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
                for kc_idx in range(k_tiles * TILE // self.kc):
                    if const_expr(self.resident_input):
                        a_panel = tile_slice(resident_a, (self.row_capacity, self.kc), (0, kc_idx))
                    else:
                        a_panel = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
                        if const_expr(self.allow_tail):
                            mem_copy(a_panel[0:valid, None], gated_wave[None, kc_idx * self.kc:(kc_idx + 1) * self.kc], options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                        else:
                            mem_copy(a_panel, tile_slice(gated_wave, (self.row_capacity, self.kc), (0, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                    if const_expr(self.resident_weight):
                        b_panel = tile_slice(self.b_l1, (self.tile_width, self.kc), (local_tile, kc_idx))
                    else:
                        b_panel = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
                        mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                        l0a_slot_source_6 = tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks_idx))
                        l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_6.shape))]
                        mem_copy(l0a_slot, l0a_slot_source_6)
                        l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                        l0b_slot_source_15 = tile_slice(b_panel, (self.tile_width, self.ks), (0, ks_idx))
                        l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_15.shape))]
                        mem_copy(l0b_slot, l0b_slot_source_15)
                        matmul(accumulator, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if const_expr(self.allow_tail):
                    if valid < self.row_count:
                        for row in range(valid // 32):
                            mem_copy(tile_slice(out_wave, (32, self.tile_width), (row, output_tile)), tile_slice(accumulator, (32, self.tile_width), (row, 0)), options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))
                    else:
                        mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator, options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))
                else:
                    mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator, options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))

@dataclasses.dataclass(frozen=True)
class Schedule:
    """Compile-time candidates. Timings select the public default per TP/batch."""
    output_kc: int = 0
    ragged_output: bool = False
    ragged_main: bool = False
    main_rows: int = 128
    auxiliary_rows: int = 0
    main_width: int = 384
    split_fb: bool = True
    publish_rows: int = 64
    resident_output_weight: bool = True
    phase: str = 'full'
    state_update_unroll: int = 2
    main_weight_l2_cache_ctl: int = 4
    state_store_l2_cache_ctl: int = 4
    state_load_l2_cache_ctl: int = 2
    fa_width: int = 128

    def __post_init__(self):
        if self.output_kc not in (0, 128, 256, 384):
            raise ValueError('output_kc must be0,128,256 or384')
        if self.fa_width not in (32, 64, 128):
            raise ValueError('unsupported Fa partition width')
        if self.fa_width != 128 and (not self.split_fb):
            raise ValueError('partitioned Fa requires split_fb')
        if self.main_weight_l2_cache_ctl not in (0, 4):
            raise ValueError('main_weight_l2_cache_ctl must be 0 or 4')
        if self.state_store_l2_cache_ctl not in (0, 4):
            raise ValueError('state_store_l2_cache_ctl must be 0 or 4')
        if self.state_load_l2_cache_ctl not in (0, 2, 4):
            raise ValueError('state_load_l2_cache_ctl must be 0, 2 or 4')
        if self.ragged_main and self.main_width != 256:
            raise ValueError('ragged_main requires N256')
        if self.main_width not in (128, 256, 384):
            raise ValueError('main_width must be 128,256,384')
        if self.main_rows not in (32, 64, 128, 256):
            raise ValueError('main_rows must be 32,64,128,256')
        if self.main_rows == 256 and self.main_width != 256:
            raise ValueError('M256 requires the N256 projection stage')
        if self.auxiliary_rows not in (0, 16, 32, 64, 128):
            raise ValueError('auxiliary_rows must be 0,16,32,64,128')
        if self.publish_rows not in (16, 32, 64, 128, 256):
            raise ValueError('publish_rows must be 16,32,64,128,256')
        if self.state_update_unroll not in (1, 2, 4):
            raise ValueError('state_update_unroll must be 1,2,4')
        if self.phase not in ('full', 'frontend', 'main', 'auxiliary', 'backend', 'recurrent', 'oproj', 'backend_no_output'):
            raise ValueError('unsupported benchmark phase')

class BetaProjectionStage_Generic(_ProjectionOperations_Generic):

    def __init__(self, rows, input_l2_cache_ctl=0, weight_l2_cache_ctl=0, tile_width=16, row_capacity=128):
        self.row_count = int(rows)
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((rows, 128))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((rows, 128)), depth=2, data_format='nz')
        self.a_l1_shape = (rows, 128)
        self._mc2_l0a_layout = make_layout((rows, 64))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((rows, 64)), depth=2, data_format='nz')
        self.l0a_shape = (rows, 64)
        self._mc2_l0b_layout = make_layout((tile_width, 64))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((tile_width, 64)), depth=2, data_format='nz')
        self._mc2_l0c_layout = make_layout((rows, tile_width))
        self._mc2_l0c_format = 'nz'
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, tile_width)), depth=2, data_format='nz')
        self.l0c_shape = (rows, tile_width)

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
        beta_l1 = Buffer(MemLoc.L1, weight_gm.dtype, make_layout((self.tile_width, HIDDEN_SIZE)), data_format='nz').reinterpret(layout=weight_gm.layout, data_format='nz', physical_layout=weight_gm.physical_layout)
        mem_copy(beta_l1, weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc_idx in range(k_tiles):
            a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(a, tile_slice(hidden_gm, (self.row_capacity, 128), (0, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            for ks_idx in range(2):
                l0a = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                l0b = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0a, tile_slice(a, (self.row_capacity, 64), (0, ks_idx)))
                mem_copy(l0b, tile_slice(beta_l1, (self.tile_width, 64), (0, kc_idx * 2 + ks_idx)))
                matmul(accumulator, l0a, l0b, init=kc_idx == 0 and ks_idx == 0)

class FaResident_Generic(BetaProjectionStage_Generic):

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
        wb = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, HIDDEN_SIZE)), data_format='nz')
        mem_copy(wb, weight_gm, options=copy_options(l2_cache_ctl=0))
        for kc in range(k_tiles):
            a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(a, tile_slice(hidden_gm, (self.row_count, 128), (0, kc)))
            for ks in range(2):
                la = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                lb = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(la, tile_slice(a, (self.row_count, 64), (0, ks)))
                mem_copy(lb, tile_slice(wb, (self.tile_width, 64), (0, kc * 2 + ks)))
                matmul(accumulator, la, lb, init=kc == 0 and ks == 0)

class RecurrentStage(RecurrentKDAStage):
    """Keep FP32 live state and the schedule-specific checkpoint load policy."""

    def __init__(self, row_block, num_heads, config, state_buffer_depth: int=1):
        super().__init__(row_block, num_heads, state_key_unroll=4, state_update_unroll=config.state_update_unroll, state_buffer_depth=state_buffer_depth)
        self.store_policy = config.state_store_l2_cache_ctl
        self.load_policy = config.state_load_l2_cache_ctl

    def load_state(self, state_gm):
        mem_copy(self.state, state_gm, options=copy_options(l2_cache_ctl=self.load_policy))

class TPSchedule_Generic(_GridSchedule_Generic):

    def __init__(self, num_heads, rows, auxiliary_rows, publish_rows, config):
        super().__init__(32, HIDDEN_SIZE, num_heads)
        self.main_rows = rows
        self.auxiliary_rows = auxiliary_rows
        self.publish_rows = publish_rows
        self.config = config
        self.seq_len = 8

    @jit
    def _consume_n384_panel(self, projection_stage: _BaseProjection384_Generic, conv_stage: ConvSiluStage_Generic, selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    if cache_index == 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                        conv_stage.install_history(history_view)
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)), tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                        conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(tile_slice(state_view[None, 2:2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)), tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

    @jit
    def _prefetch_n256_panel(self, conv_stage: ConvSiluStage_Generic, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index != 0:
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def frontend_main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc):
        groups = ceil_div(x.shape[0], self.main_rows) if const_expr(self.config.ragged_main) else x.shape[0] // self.main_rows
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            batches = self.main_rows // 16
            for task in range(get_block_idx(), task_count, 32):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection256_Generic(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.config.main_weight_l2_cache_ctl
                convolution = ConvSiluStage_Generic(8, self.main_rows // 2, self.main_rows // 2)
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((2 * batches * 3, 128)), data_format='nd')
                batch_base = group * (self.main_rows // 8) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.num_heads // 2)
                h0 = tile_slice(history, (batches * 3, 128), (0, 0))
                h1 = tile_slice(history, (batches * 3, 128), (1, 0))
                self._prefetch_n256_panel(convolution, h0, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 0)
                self._prefetch_n256_panel(convolution, h1, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 1)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, h0, tile_slice(convolution.weight, (4, 128), (0, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2)
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, h1, tile_slice(convolution.weight, (4, 128), (1, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2 + 1)
        elif const_expr(self.config.main_width == 384):
            task_count = groups * (4 * self.num_heads // 3)
            for task in range(get_block_idx(), task_count, CORE_NUM):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection384_Generic(self.main_rows, 0, self.config.main_weight_l2_cache_ctl)
                convolution = ConvSiluStage_Generic(8, self.main_rows // 2, self.main_rows // 2)
                batches = self.main_rows // 16
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * batches * 3, TILE)), data_format='nd')
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(projection, convolution, history, q, k, v, gate, conv, conv_indices, conv_accepted, wc, group, macro, group * (self.main_rows // 8) + subblock * batches, batches, subblock)
        else:
            for task in range(get_block_idx(), groups * 4 * self.num_heads, CORE_NUM):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage_Generic(self.main_rows, 0, self.config.main_weight_l2_cache_ctl, row_capacity=self.main_rows)
                convolution = ConvSiluStage_Generic(8, self.main_rows // 2, self.main_rows // 2)
                self._run_qkvg_task(projection, convolution, tile_slice(x, (self.main_rows, HIDDEN_SIZE), (group, 0)), tile_slice(q, (self.main_rows, self.num_heads * TILE), (group, 0)), tile_slice(k, (self.main_rows, self.num_heads * TILE), (group, 0)), tile_slice(v, (self.main_rows, self.num_heads * TILE), (group, 0)), tile_slice(gate, (self.main_rows, self.num_heads * TILE), (group, 0)), wqkv, wz, conv, conv_indices, conv_accepted, wc, 0 if head < 3 * self.num_heads else 1, head if head < 3 * self.num_heads else head - 3 * self.num_heads, group * (self.main_rows // 8), self.main_rows // 8, subblock, 56)

    @jit
    def frontend_auxiliary_partitioned(self, decay, beta, fa, x, wa, wb, wbeta):
        groups = x.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * (1 + 128 // self.config.fa_width), 32):
            onchip_rewind(reset_sync_id=True)
            group = task % groups
            part = task // groups
            hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
            if part == 0:
                stage = BetaProjectionStage_Generic(self.auxiliary_rows, 0, 0, tile_width=(self.num_heads + 15) // 16 * 16, row_capacity=self.auxiliary_rows)
                stage.project_to_gm(hidden, wbeta, tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
            else:
                if const_expr(self.config.fa_width <= 32):
                    stage = FaResident_Generic(self.auxiliary_rows, 0, 0, tile_width=self.config.fa_width, row_capacity=self.auxiliary_rows)
                else:
                    stage = ProjectionStage_Generic(self.auxiliary_rows, 0, 0, tile_width=self.config.fa_width, row_capacity=self.auxiliary_rows)
                stage.project_to_gm(hidden, tile_slice(wa, (self.config.fa_width, HIDDEN_SIZE), (part - 1, 0)), tile_slice(fa, (self.auxiliary_rows, self.config.fa_width), (group, part - 1)), 0, 56)
            vec_sync_all()

    @jit
    def frontend_auxiliary(self, decay, beta, fa, x, wa, wb, wbeta):
        groups = x.shape[0] // self.auxiliary_rows
        if groups * (1 + 128 // self.config.fa_width) <= CORE_NUM:
            self._frontend_auxiliary_concurrent(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self._frontend_auxiliary_separate(decay, beta, fa, x, wa, wb, wbeta)

    @jit
    def _frontend_auxiliary_concurrent(self, decay, beta, fa, x, wa, wb, wbeta):
        if const_expr(self.config.fa_width != 128):
            self.frontend_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for task in range(get_block_idx(), 2 * groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                group = task % groups
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                if task < groups:
                    stage = BetaProjectionStage_Generic(self.auxiliary_rows, 0, 4, tile_width=(self.num_heads + 15) // 16 * 16, row_capacity=self.auxiliary_rows)
                    stage.project_to_gm(hidden, wbeta, tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
                    vec_sync_all()
                else:
                    stage = ProjectionStage_Generic(self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows)
                    if const_expr(self.config.split_fb):
                        stage.project_to_gm(hidden, wa, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)), 0, 56)
                        vec_sync_all()
                    else:
                        low_rank = LowRankDecayStage_Generic(stage, self.num_heads)
                        low_rank.project(tile_slice(decay, (self.auxiliary_rows, self.num_heads * TILE), (group, 0)), hidden, wa, wb, 56, subblock)

    @jit
    def _frontend_auxiliary_separate(self, decay, beta, fa, x, wa, wb, wbeta):
        if const_expr(self.config.fa_width != 128):
            self.frontend_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = BetaProjectionStage_Generic(self.auxiliary_rows, 0, 4, tile_width=(self.num_heads + 15) // 16 * 16, row_capacity=self.auxiliary_rows)
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                stage.project_to_gm(hidden, wbeta, tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
                vec_sync_all()
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = ProjectionStage_Generic(self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows)
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                if const_expr(self.config.split_fb):
                    stage.project_to_gm(hidden, wa, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)), 0, 56)
                    vec_sync_all()
                else:
                    low_rank = LowRankDecayStage_Generic(stage, self.num_heads)
                    low_rank.project(tile_slice(decay, (self.auxiliary_rows, self.num_heads * TILE), (group, 0)), hidden, wa, wb, 56, subblock)

    @jit
    def frontend_fb(self, decay, fa, wb):
        groups = fa.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * self.num_heads, CORE_NUM):
            group = task // self.num_heads
            head = task % self.num_heads
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage_Generic(self.auxiliary_rows, 0, 0, row_capacity=self.auxiliary_rows)
            a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.auxiliary_rows, TILE)), depth=1, data_format='nz').next_write()
            b = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
            mem_copy(a, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)))
            mem_copy(b, tile_slice(wb, (TILE, TILE), (head, 0)))
            stage.matmul_resident(a, b)
            stage.publish_result(tile_slice(decay, (self.auxiliary_rows, TILE), (group, head)))
            vec_sync_all()

    @jit
    def _configure_recurrent(self, _recurrent_stage):
        """Static schedules use the policies installed by the stage constructor."""
        return

    @jit
    def backend(self, out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps):
        total = replay_decay.shape[0] * self.num_heads
        slots = ceil_div(total, 64)
        recurrent = RecurrentStage(128, self.num_heads, self.config)
        self._configure_recurrent(recurrent)
        output_gate = OutputGateStage()
        resident = self.config.resident_output_weight and self.num_heads == 6
        kc = 384 if self.publish_rows <= 64 else 256
        if self.publish_rows == 256 and resident:
            kc = 128
        output = OutputProjectionStage_Generic(256, self.publish_rows, kc=kc, tiles_per_core=1, resident_weight=resident, row_capacity=self.publish_rows, num_heads=self.num_heads, allow_tail=self.config.ragged_output)
        if const_expr(self.config.phase != 'recurrent'):
            output.prefetch_weight(wo)
        if const_expr(self.config.phase != 'oproj'):
            recurrent.load_gate_params(alog, bias)
            output_gate.load_gamma(gamma)
        if const_expr(self.config.phase == 'oproj'):
            for chunk in range(ceil_div(q.shape[0], self.publish_rows)):
                output.project(out, q, wo, self.num_heads, chunk)
        else:
            first = get_block_idx() * 2 + get_subblock_id()
            if first < total:
                prefetch_recurrent_item_Generic(recurrent, output_gate, q, k, v, decay, gate, beta, first, replay_decay.shape[0], 8, self.num_heads, 128, nb_group_batch=self.publish_rows // 8)
                prefetch_recurrent_state_Generic(recurrent, initial, replay_k, replay_decay, first, replay_decay.shape[0], 8, self.num_heads, 128, nb_group_batch=self.publish_rows // 8)
            for slot in range(slots):
                item = slot * 64 + first
                if item < total:
                    run_recurrent_wave_Generic(recurrent, output_gate, q, k, v, decay, gate, beta, initial, replay_u, replay_k, replay_decay, item, item + 1, replay_decay.shape[0], 8, self.num_heads, 128, scale, lower, eps, defer_final_snapshot=True, first_inputs_prefetched=True, first_state_prefetched=True, next_item_stride=64, nb_group_batch=self.publish_rows // 8)
                before = slot * 64
                after = (slot + 1) * 64 if (slot + 1) * 64 < total else total
                jobs = self.publish_rows // 8 * self.num_heads
                ready_before = before // jobs
                ready_after = after // jobs
                if const_expr(self.config.ragged_output):
                    if after == total:
                        ready_after = ceil_div(after, jobs)
                if const_expr(self.config.phase != 'recurrent'):
                    publish_vector_grid_to_cube(3, 4, ack_flag=5)
                if const_expr(self.config.phase not in ('recurrent', 'backend_no_output')):
                    for chunk in range(ready_before, ready_after):
                        output.project(out, q, wo, self.num_heads, chunk)
                onchip_rewind(reset_sync_id=True)

def _validate_mega_hidden_Generic(hidden_states, beta_weight):
    if hidden_states.ndim != 3 or hidden_states.shape[1] != 8:
        raise ValueError('mega_recurrent_kda_replayssm_mc2_generic requires S=8 and hidden_states [B,8,7168]')
    if beta_weight.ndim != 2:
        raise ValueError('hidden_states must be [B,8,7168], beta weight [N,7168]')
    b, s, h = map(int, hidden_states.shape)
    n = int(beta_weight.shape[0])
    if n not in (6, 12, 24):
        raise ValueError('TP4/8/16 requires N=24/12/6')
    tp = 96 // n
    if h != 7168 or b % tp or (not tp <= b <= (512 if n == 6 else 32 * tp)):
        raise ValueError('requires S8,H7168; extended TP4/8/16 model_batch=1..32')
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
        raise ValueError('hidden_states must be contiguous BF16')
    if beta_weight.shape[1] != 7168:
        raise ValueError('beta weight must have H=7168')
    return (b, s, h, n)

@dataclasses.dataclass(frozen=True)
class _Core32TaskSchedule(Schedule):
    """Use the existing 32-core S8 task pool where it wins at short batches."""
    state_store_l2_cache_ctl: int = 0
_SHORT_SCHEDULES = {24: {'main_rows': 32, 'main_width': 384, 'auxiliary_rows': 32, 'main_weight_l2_cache_ctl': 4, 'state_store_l2_cache_ctl': 0, 'state_load_l2_cache_ctl': 2, 'fa_width': 64}, 12: {'main_rows': 128, 'main_width': 384, 'auxiliary_rows': 32, 'main_weight_l2_cache_ctl': 4, 'state_store_l2_cache_ctl': 0, 'state_load_l2_cache_ctl': 2, 'fa_width': 32}, 6: {'task_pool32': True}}
_LARGE_SCHEDULES = {heads: dict(ragged_output=True, ragged_main=True, main_rows=256, auxiliary_rows=0, main_width=256, split_fb=True, publish_rows=64 if heads == 6 else 128, resident_output_weight=True, phase='full', state_update_unroll=2, main_weight_l2_cache_ctl=0, state_store_l2_cache_ctl=4, state_load_l2_cache_ctl=4 if heads == 12 else 2) for heads in (24, 12, 6)}

def _tp16_schedule(model_batch):
    if not 1 <= model_batch <= 32:
        raise ValueError('TP16 requires model_batch=1..32')
    if model_batch == 1:
        return _Core32TaskSchedule()
    if model_batch == 2:
        return Schedule(main_rows=64, main_width=384, auxiliary_rows=64, publish_rows=64, main_weight_l2_cache_ctl=0, state_store_l2_cache_ctl=0, fa_width=32)
    return _Core32TaskSchedule(main_weight_l2_cache_ctl=0, state_store_l2_cache_ctl=4 if model_batch >= 7 else 0)

def _intermediate_schedule(num_heads, model_batch):
    rows = model_batch * (96 // num_heads) * 8
    if rows <= 128 and rows & rows - 1 == 0:
        options = dict(main_rows=128, main_width=384)
    else:
        publish_rows = 256
        if num_heads == 12:
            publish_rows = 128 if model_batch >= 8 else 64 if model_batch == 5 else 256
        options = dict(main_rows=256, main_width=256, ragged_main=True, ragged_output=True, publish_rows=publish_rows)
    physical_rows = _tile_rows(rows, options['main_rows'], options.get('ragged_main'))
    options['main_weight_l2_cache_ctl'] = 0 if rows > physical_rows else 4
    options['state_store_l2_cache_ctl'] = 4 if model_batch >= 4 else 0
    return Schedule(**options)

def default_schedule(num_heads, model_batch):
    """Select tile and cache policies for TP and model batch."""
    if num_heads == 6:
        return _tp16_schedule(model_batch)
    if num_heads in (12, 24) and 17 <= model_batch <= 32:
        return Schedule(**_LARGE_SCHEDULES[num_heads])
    if num_heads not in (6, 12, 24) or not 1 <= model_batch <= 16:
        raise ValueError('requires N=24/12/6 and model_batch=1..16')
    if model_batch in (1, 16):
        options = (_SHORT_SCHEDULES if model_batch == 1 else _LARGE_SCHEDULES)[num_heads]
        if options.get('task_pool32'):
            return _Core32TaskSchedule()
        return Schedule(**options)
    return _intermediate_schedule(num_heads, model_batch)

class _Core32ProjectionOperations_Generic(_Projection384Operations_Generic):
    """Projection operations shared by stages with independent buffer layouts."""

    @jit
    def _copy_projection_weight(self, dst, src):
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(a_l1_slot, tile_slice(hidden_gm, make_tiler((self.rows, PROJECTION_KC), alignment=(16, 16)), (m_group, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
            self._copy_projection_weight(b_l1_slot, tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)))
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                l0a_slot_source_4 = tile_slice(a_l1_slot, (128, 128), (0, ks_idx * PROJECTION_KS // 128))[0:self.rows, None]
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_4.shape))]
                mem_copy(l0a_slot, l0a_slot_source_4)
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_slot_source_11 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_11.shape))]
                mem_copy(l0b_slot, l0b_slot_source_11)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_slot_source_12 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_12.shape))]
                mem_copy(l0b_slot, l0b_slot_source_12)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_slot_source_13 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_13.shape))]
                mem_copy(l0b_slot, l0b_slot_source_13)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, make_tiler((self.rows, TILE), alignment=(16, 16)), (m_group, output_head))
        out_half = tile_slice(whole_tile, make_tiler((self.rows // 2, TILE), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)

    @jit
    def matmul_hidden2(self, x, w, group, macro):
        for kc in range(28):
            a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            b = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
            if const_expr(self.allow_tail):
                valid = x.shape[0] - group * self.rows
                if valid > self.rows:
                    valid = self.rows
                mem_copy(a[0:valid, None], x[group * self.rows:group * self.rows + valid, kc * 256:(kc + 1) * 256], options=copy_options(l2_cache_ctl=0))
            else:
                mem_copy(a, tile_slice(x, make_tiler((self.rows, 256), alignment=(16, 16)), (group, kc)), options=copy_options(l2_cache_ctl=0))
            self._copy_projection_weight(b, tile_slice(w, (256, 256), (macro, kc)))
            for ks in range(4):
                l0a = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                l0a_source_2 = tile_slice(a, (256, 64), (0, ks * 64 // 64))[0:self.rows, None]
                l0a = l0a[tuple(map(slice, l0a_source_2.shape))]
                mem_copy(l0a, l0a_source_2)
                l0b = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_source_3 = tile_slice(b, (128, 64), (0, ks))
                l0b = l0b[tuple(map(slice, l0b_source_3.shape))]
                mem_copy(l0b, l0b_source_3)
                matmul(self.l0c0, l0a, l0b, init=kc == 0 and ks == 0)
                l0b = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                l0b_source_4 = tile_slice(b, (128, 64), (1, ks))
                l0b = l0b[tuple(map(slice, l0b_source_4.shape))]
                mem_copy(l0b, l0b_source_4)
                matmul(self.l0c1, l0a, l0b, init=kc == 0 and ks == 0)

class _Core32Projection384_Generic(_Core32ProjectionOperations_Generic):
    """Logical M32/64/128 with fixed M128 on-chip capacities."""

    def __init__(self, rows=128, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        self.rows = rows
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((128 * PROJECTION_KC,))
        self._mc2_a_l1_format = 'nd'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128 * PROJECTION_KC,)), depth=2, data_format='nd')
        self.a_l1_shape = (self.rows, PROJECTION_KC)
        self._mc2_b_l1_layout = make_layout((3 * TILE, PROJECTION_KC))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((self.rows, PROJECTION_KS))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((128, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0a_shape = (self.rows, PROJECTION_KS)
        self._mc2_l0b_layout = make_layout((TILE, PROJECTION_KS))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, TILE)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.rows, TILE)), data_format='nz')
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, TILE)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.rows, TILE)), data_format='nz')
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, TILE)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.rows, TILE)), data_format='nz')
        self.projection_half0 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((128 // 2 * TILE,)), depth=1, data_format='nd').next_write().view((self.rows // 2, TILE))
        self.projection_half1 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((128 // 2 * TILE,)), depth=1, data_format='nd').next_write().view((self.rows // 2, TILE))
        self.projection_half2 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((128 // 2 * TILE,)), depth=1, data_format='nd').next_write().view((self.rows // 2, TILE))
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((128 // 2 * TILE,)), data_format='nd').view(self.rows // 2, TILE)
        self.projection_fp32: object

class _Core32Projection256_Generic(_Core32ProjectionOperations_Generic):
    """Logical M32/64/128/256 with fixed M256 capacities and masked tails."""

    def __init__(self, rows, allow_tail=False):
        self.rows = rows
        self.allow_tail = bool(allow_tail)
        self.input_l2_cache_ctl = 0
        self.weight_l2_cache_ctl = 4
        self._mc2_a_l1_layout = make_layout((256 * 256,))
        self._mc2_a_l1_format = 'nd'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256 * 256,)), depth=2, data_format='nd')
        self.a_l1_shape = (rows, 256)
        self._mc2_b_l1_layout = make_layout((256, 256))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256, 256)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((rows, 64))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((256, 64)), depth=2, data_format='nz')
        self.l0a_shape = (rows, 64)
        self._mc2_l0b_layout = make_layout((128, 64))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 64)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((256, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((rows, 128)), data_format='nz')
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((256, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((rows, 128)), data_format='nz')
        self._mc2_half_layout = make_layout((256 // 2 * 128,))
        self._mc2_half_format = 'nd'
        self.half = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((256 // 2 * 128,)), depth=1, data_format='nd')
        self.half_shape = (rows // 2, 128)
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((256 // 2 * 128,)), data_format='nd').view(rows // 2, 128)

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.half.next_write().reinterpret(layout=self._mc2_half_layout, data_format=self._mc2_half_format).view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.half.next_write().reinterpret(layout=self._mc2_half_layout, data_format=self._mc2_half_format).view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))

class _ProjectionScheduleOperations_Generic(TPSchedule_Generic):
    """Shared constructor and Conv prefetches for both projection schedules."""

    def __init__(self, heads, rows, width):
        config = Schedule(main_rows=rows, main_width=width, ragged_main=width == 256, split_fb=True, ragged_output=True)
        super().__init__(heads, rows, 32, 64, config)
        self.heads = heads
        self.projection_groups = 4 * heads // 3
        self.row_capacity = rows

    @jit
    def _prefetch_n384_panel(self, conv_stage: ConvSiluStage_Generic, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index != 0:
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _prefetch_n256_panel(self, conv_stage: ConvSiluStage_Generic, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index != 0:
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _consume_n384_triplet(self, projection_stage: _Projection384Operations_Generic, conv_stage: ConvSiluStage_Generic, selected_history, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx):
        history0 = selected_history[0 * (batches_per_subblock * (CONV_KERNEL - 1)):(0 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)), 0 * TILE:(0 + 1) * TILE]
        history1 = selected_history[1 * (batches_per_subblock * (CONV_KERNEL - 1)):(1 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)), 0 * TILE:(0 + 1) * TILE]
        history2 = selected_history[2 * (batches_per_subblock * (CONV_KERNEL - 1)):(2 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)), 0 * TILE:(0 + 1) * TILE]
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(conv_stage, history0, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 0)
        self._prefetch_n384_panel(conv_stage, history1, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 1)
        self._prefetch_n384_panel(conv_stage, history2, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 2)
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(projection_stage, conv_stage, history0, weight0, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 0)
        projection_stage.acquire_result1()
        self._consume_n384_panel(projection_stage, conv_stage, history1, weight1, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 1)
        projection_stage.acquire_result2()
        self._consume_n384_panel(projection_stage, conv_stage, history2, weight2, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 2)

    @jit
    def _consume_n384_panel(self, projection_stage: _Projection384Operations_Generic, conv_stage: ConvSiluStage_Generic, selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    if cache_index == 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                        conv_stage.install_history(history_view)
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)), tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                        conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(tile_slice(state_view[None, 2:2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)), tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

class _Core32ProjectionSchedule_Generic(_ProjectionScheduleOperations_Generic):

    @jit
    def main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, n, logical_rows, enabled=True):
        self.enabled = enabled
        self.main_rows = logical_rows
        self.num_heads = self.heads
        self.frontend_main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc)

    @jit
    def frontend_main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc):
        groups = ceil_div(x.shape[0], self.main_rows) if const_expr(self.config.ragged_main) else x.shape[0] // self.main_rows
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            if not self.enabled:
                task_count = 0
            batches = self.main_rows // 16
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _Core32Projection256_Generic(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_Generic(8, self.main_rows // 2, self.row_capacity // 2)
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * (self.row_capacity // 16) * 3 * TILE,)), data_format='nd').view(2 * batches * 3, 128)
                batch_base = group * (self.main_rows // 8) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.num_heads // 2)
                h0 = history[0 * (batches * 3):(0 + 1) * (batches * 3), 0 * 128:(0 + 1) * 128]
                h1 = history[1 * (batches * 3):(1 + 1) * (batches * 3), 0 * 128:(0 + 1) * 128]
                self._prefetch_n256_panel(convolution, h0, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 0)
                self._prefetch_n256_panel(convolution, h1, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 1)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, h0, tile_slice(convolution.weight, (4, 128), (0, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2)
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, h1, tile_slice(convolution.weight, (4, 128), (1, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2 + 1)
        elif const_expr(self.config.main_width == 384):
            task_count = groups * self.projection_groups
            if not self.enabled:
                task_count = 0
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _Core32Projection384_Generic(self.main_rows, 0, self.config.main_weight_l2_cache_ctl)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_Generic(8, self.main_rows // 2, self.row_capacity // 2)
                batches = self.main_rows // 16
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * (self.row_capacity // 16) * 3 * TILE,)), data_format='nd').view(3 * batches * 3, TILE)
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(projection, convolution, history, q, k, v, gate, conv, conv_indices, conv_accepted, wc, group, macro, group * (self.main_rows // 8) + subblock * batches, batches, subblock)
        else:
            for task in range(get_block_idx(), groups * 4 * self.num_heads, get_block_num()):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage_Generic(self.main_rows, 0, self.config.main_weight_l2_cache_ctl, row_capacity=self.main_rows)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_Generic(8, self.main_rows // 2, self.row_capacity // 2)
                self._run_qkvg_task(projection, convolution, tile_slice(x, make_tiler((self.main_rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)), tile_slice(q, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(k, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(v, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(gate, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), wqkv, wz, conv, conv_indices, conv_accepted, wc, 0 if head < 3 * self.num_heads else 1, head if head < 3 * self.num_heads else head - 3 * self.num_heads, group * (self.main_rows // 8), self.main_rows // 8, subblock, 56)

class _HeadOutputStage:
    """Retain output partial sums for up to four column tiles per AIC."""

    def __init__(self, rows, heads):
        self.rows = rows
        self.heads = heads
        self.panel_width = 256 if heads == 24 else TILE
        self._mc2_a_l1_layout = make_layout((rows, self.panel_width))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((rows, self.panel_width)), depth=2, data_format='nz')
        self.a_l1_shape = (rows, self.panel_width)
        self._mc2_b_l1_layout = make_layout((256, self.panel_width))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256, self.panel_width)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((rows, OPROJ_KS))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((rows, OPROJ_KS)), depth=2, data_format='nz')
        self.l0a_shape = (rows, OPROJ_KS)
        self._mc2_l0b_layout = make_layout((256, OPROJ_KS))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((256, OPROJ_KS)), depth=2, data_format='nz')
        self.c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1, data_format='nz').next_write()
        self.c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1, data_format='nz').next_write()
        self.c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1, data_format='nz').next_write()
        self.c3 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1, data_format='nz').next_write()

    @jit
    def _accumulate_tile(self, tensors, accumulator, column, head_range):
        out, gated, weight = tensors
        first_head, last_head = head_range
        if column < HIDDEN_SIZE // 256:
            if self.heads == 24 and get_block_num() <= 24:
                for head in range(first_head, last_head, 2):
                    a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
                    b = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
                    mem_copy(a, tile_slice(gated, (self.rows, 256), (0, head // 2)))
                    mem_copy(b, tile_slice(weight, (256, 256), (column, head // 2)))
                    for ks in range(4):
                        la = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                        lb = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                        mem_copy(la, tile_slice(a, (self.rows, OPROJ_KS), (0, ks)))
                        mem_copy(lb, tile_slice(b, (256, OPROJ_KS), (0, ks)))
                        matmul(accumulator, la, lb, init=head == 0 and ks == 0)
            else:
                for head in range(first_head, last_head):
                    a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
                    b = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
                    mem_copy(tile_slice(a, (self.rows, TILE), (0, 0)), tile_slice(gated, (self.rows, TILE), (0, head)))
                    mem_copy(tile_slice(b, (256, TILE), (0, 0)), tile_slice(weight, (256, TILE), (column, head)))
                    for ks in range(TILE // OPROJ_KS):
                        la = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                        lb = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                        mem_copy(la, tile_slice(a, (self.rows, OPROJ_KS), (0, ks)))
                        mem_copy(lb, tile_slice(b, (256, OPROJ_KS), (0, ks)))
                        matmul(accumulator, la, lb, init=head == 0 and ks == 0)
            if last_head == self.heads:
                mem_copy(tile_slice(out, (self.rows, 256), (0, column)), accumulator)

    @jit
    def accumulate(self, out, gated, weight, first_head, last_head):
        tensors = (out, gated, weight)
        head_range = (first_head, last_head)
        column = get_block_idx()
        stride = get_block_num()
        self._accumulate_tile(tensors, self.c0, column, head_range)
        self._accumulate_tile(tensors, self.c1, column + stride, head_range)
        self._accumulate_tile(tensors, self.c2, column + 2 * stride, head_range)
        self._accumulate_tile(tensors, self.c3, column + 3 * stride, head_range)

class _HeadPanelBackend:
    """Overlap small-batch NB recurrence with output K-panel accumulation."""

    def __init__(self, heads):
        self.heads = heads
        self.rows = 64 if heads == 12 else 32
        self.config = Schedule()

    @jit
    def backend(self, out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps):
        batch = replay_decay.shape[0]
        stride = 2 * get_block_num()
        total = batch * self.heads
        recurrent = RecurrentStage(128, self.heads, self.config)
        output_gate = OutputGateStage()
        output = _HeadOutputStage(self.rows, self.heads)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = 2 * get_block_idx() + get_subblock_id()
        for slot in range(ceil_div(total, stride)):
            nb_item = slot * stride + first
            if nb_item < total:
                run_recurrent_wave_Generic(recurrent, output_gate, q, k, v, decay, gate, beta, initial, replay_u, replay_k, replay_decay, nb_item, nb_item + 1, batch, 8, self.heads, 128, scale, lower, eps, nb_group_batch=batch)
            ready = (slot + 1) * stride
            if ready > total:
                ready = total
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            output.accumulate(out, q, wo, slot * stride // batch, ready // batch)
        onchip_rewind(reset_sync_id=True)

class _PhaseSchedule_Generic(TPSchedule_Generic):
    """Keep measured output geometry while sharing runtime cache controls."""

    @jit
    def _configure_recurrent(self, _recurrent_stage):
        _recurrent_stage.store_policy = self.store_policy
        _recurrent_stage.load_policy = self.load_policy

class _TP12Logic:

    def __init__(self):
        self.head_backend = _HeadPanelBackend(12)
        self.main384 = _Core32ProjectionSchedule_Generic(12, 128, 384)
        self.main256 = _Core32ProjectionSchedule_Generic(12, 256, 256)
        self.aux0 = TPSchedule_Generic(12, 128, 32, 64, Schedule(fa_width=32))
        self.aux1 = TPSchedule_Generic(12, 128, 64, 64, Schedule(fa_width=128))
        self.back0 = _PhaseSchedule_Generic(12, 128, 64, 64, Schedule(publish_rows=64, ragged_output=False))
        self.back1 = _PhaseSchedule_Generic(12, 128, 64, 256, Schedule(publish_rows=256, ragged_output=True))
        self.back2 = _PhaseSchedule_Generic(12, 128, 64, 128, Schedule(publish_rows=128, ragged_output=True))

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps):
        mb = replay_decay.shape[0] // 8
        main_policy = dtypes.int32(4)
        if mb > 4:
            main_policy = dtypes.int32(0)
        store_policy = dtypes.int32(0)
        if mb >= 4:
            store_policy = dtypes.int32(4)
        load_policy = dtypes.int32(2)
        if mb >= 16:
            load_policy = dtypes.int32(4)
        main_rows = 256
        if mb == 1:
            main_rows = 64
        elif mb == 2:
            main_rows = 128
        use384 = mb <= 2
        if mb >= 8 and out.shape[0] % 128 == 0:
            main_rows = 128
            use384 = True
        self.main256.main_policy = main_policy
        self.main256.main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, 12, main_rows, not use384)
        self.main384.main_policy = main_policy
        self.main384.main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, 12, main_rows, use384)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.aux0.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self.aux1.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.aux0.frontend_fb(decay, fa, wb)
        else:
            self.aux1.frontend_fb(decay, fa, wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.head_backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps)
        elif mb == 2 or mb == 5:
            self.back0.store_policy = store_policy
            self.back0.load_policy = load_policy
            self.back0.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps)
        elif mb < 8:
            self.back1.store_policy = store_policy
            self.back1.load_policy = load_policy
            self.back1.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps)
        else:
            self.back2.store_policy = store_policy
            self.back2.load_policy = load_policy
            self.back2.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps)

class _TP24Logic:

    def __init__(self):
        self.head_backend = _HeadPanelBackend(24)
        self.main384 = _Core32ProjectionSchedule_Generic(24, 128, 384)
        self.main256 = _Core32ProjectionSchedule_Generic(24, 256, 256)
        self.aux0 = TPSchedule_Generic(24, 128, 32, 64, Schedule(fa_width=64))
        self.aux1 = TPSchedule_Generic(24, 128, 32, 64, Schedule(fa_width=128))
        self.back0 = _PhaseSchedule_Generic(24, 128, 64, 32, Schedule(publish_rows=32, ragged_output=False))
        self.back1 = _PhaseSchedule_Generic(24, 128, 64, 64, Schedule(publish_rows=64, ragged_output=False))
        self.back2 = _PhaseSchedule_Generic(24, 128, 64, 128, Schedule(publish_rows=128, ragged_output=True))
        self.back3 = _PhaseSchedule_Generic(24, 128, 64, 256, Schedule(publish_rows=256, ragged_output=True))

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps):
        mb = replay_decay.shape[0] // 4
        main_policy = dtypes.int32(4)
        if mb > 8:
            main_policy = dtypes.int32(0)
        store_policy = dtypes.int32(0)
        if mb >= 4:
            store_policy = dtypes.int32(4)
        load_policy = dtypes.int32(2)
        main_rows = 256
        if mb == 1:
            main_rows = 32
        elif mb == 2:
            main_rows = 64
        elif mb == 3 or mb == 4:
            main_rows = 128
        use384 = mb == 1 or mb == 2 or mb == 4
        if mb >= 8 and out.shape[0] % 128 == 0:
            main_rows = 128
            use384 = True
        self.main256.main_policy = main_policy
        self.main256.main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, 24, main_rows, not use384)
        self.main384.main_policy = main_policy
        self.main384.main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, 24, main_rows, use384)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.aux0.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self.aux1.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.aux0.frontend_fb(decay, fa, wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.head_backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps)
        elif mb == 2 or mb == 4:
            self.back1.store_policy = store_policy
            self.back1.load_policy = load_policy
            self.back1.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps)
        elif mb == 3 or mb >= 16:
            self.back2.store_policy = store_policy
            self.back2.load_policy = load_policy
            self.back2.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps)
        else:
            self.back3.store_policy = store_policy
            self.back3.load_policy = load_policy
            self.back3.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps)
VALID_CORES = (32,)
MAIN_TEMPLATES = ((32, 384), (64, 384), (128, 384), (32, 256), (128, 256), (256, 256), (64, 256))

class _MainGeometry(NamedTuple):
    cost: int
    jobs: int
    rounds: int
    input_bytes: int
    weight_bytes: int
    padded_rows: int

def main_geometry(rows, heads, cores, tile_m, tile_n):
    """Balance each core's row work and repeated projection setup.

    Charge one head-width of setup per wave. N384 requires complete row tiles;
    N256 masks the last row tile. Byte counts are logical traffic estimates.
    """
    groups = (rows + tile_m - 1) // tile_m
    jobs = groups * (4 * heads * 128 // tile_n)
    rounds = (jobs + cores - 1) // cores
    a_bytes = jobs * tile_m * 7168 * 2
    w_bytes = groups * 4 * heads * 128 * 7168 * 2
    cost = rounds * (tile_m + 128)
    if tile_n == 384 and rows % tile_m:
        cost = 1 << 60
    return _MainGeometry(cost, jobs, rounds, a_bytes, w_bytes, groups * tile_m)

def select_main(rows, heads, cores):
    if heads not in (6, 12, 24) or cores not in VALID_CORES:
        raise ValueError('unsupported heads or AIC quota')
    return min(range(len(MAIN_TEMPLATES)), key=lambda i: main_geometry(rows, heads, cores, *MAIN_TEMPLATES[i]).cost)

def _tile_rows(rows, tile_rows, ragged):
    return min(tile_rows, 1 << (rows - 1).bit_length()) if ragged else math.gcd(rows, tile_rows)

def _core32_geometry(model_batch, heads, rows):
    if heads == 6:
        return dict(main_m=64 if model_batch == 2 else 128, main_n=128 if model_batch == 1 else 384, auxiliary_rows=64 if model_batch == 2 else 128, publish_rows=64)
    config = default_schedule(heads, model_batch)
    aligned = model_batch >= 8 and rows % 128 == 0
    return dict(main_m=128 if aligned else _tile_rows(rows, config.main_rows, config.ragged_main), main_n=384 if aligned else config.main_width, auxiliary_rows=math.gcd(rows, config.auxiliary_rows or 96 // heads * 8), publish_rows=_tile_rows(rows, config.publish_rows, config.ragged_output))

def _core32_plan(model_batch, tp):
    rows = model_batch * tp * 8
    heads = 96 // tp
    geometry = _core32_geometry(model_batch, heads, rows)
    lanes = 48 if heads == 6 and model_batch == 1 else 64
    return dict(model_batch=model_batch, tp=tp, cores=32, rows=rows, heads=heads, main_id=-1, **geometry, main_geometry=main_geometry(rows, heads, 32, geometry['main_m'], geometry['main_n']), kda_waves=(96 * model_batch + lanes - 1) // lanes, vector_lanes=lanes, output_width=256, output='nb_head_panels' if model_batch == 1 and heads != 6 else 'weight256_r64' if heads == 6 else 'measured32_stream', mode='specialized32_compact' if heads == 6 and model_batch == 1 else 'specialized32')

def _output_policy(rows, heads, cores):
    if heads != 6 and rows * heads == 768:
        return 'nb_head_panels'
    if rows in (32, 64):
        return 'short32' if rows == 32 else 'short64'
    if heads == 6:
        return 'weight256_r64' if cores >= 28 else 'input128_r256'
    return 'input128_r128' if heads == 12 else 'stream256_r128'

def plan_Generic(model_batch, tp, cores):
    if tp not in (4, 8, 16) or not 1 <= model_batch <= 32 or cores not in VALID_CORES:
        raise ValueError('requires TP4/8/16, model batch1..32, AIC8/16/24/28/32')
    rows = model_batch * tp * 8
    heads = 96 // tp
    if tp == 16:
        compact = cores >= 24 and 24 * model_batch <= cores
        width = 384 if not compact and model_batch * 32 >= cores * 3 else 128
        return dict(model_batch=model_batch, tp=tp, cores=cores, rows=rows, heads=heads, main_m=128, main_n=width, main_geometry=main_geometry(rows, heads, cores, 128, width), auxiliary_rows=128, kda_waves=(96 * model_batch + 2 * cores - 1) // (2 * cores), output='tp16_grid_r64', weight_policy=4 if cores == 32 and model_batch == 1 else 1)
    if cores == 32:
        return _core32_plan(model_batch, tp)
    i = select_main(rows, heads, cores)
    m, n = MAIN_TEMPLATES[i]
    return dict(model_batch=model_batch, tp=tp, cores=cores, rows=rows, heads=heads, main_id=i, main_m=m, main_n=n, main_geometry=main_geometry(rows, heads, cores, m, n), kda_waves=(96 * model_batch + 2 * cores - 1) // (2 * cores), auxiliary_rows=math.gcd(rows, 128), output=_output_policy(rows, heads, cores), weight_policy=0 if rows > m else 4)

class DynamicRecurrentStage(RecurrentStage):

    def __init__(self):
        super().__init__(128, 24, Schedule())

    @jit
    def load_gate_params(self, a_log_gm, dt_bias_gm):
        n = a_log_gm.shape[0]
        mem_copy(self.a_log[0:n,], a_log_gm)
        mem_copy(self.dt_bias[0:n, None], dt_bias_gm)

class DynamicBetaStage(BetaProjectionStage_Generic):

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
        beta_l1 = Buffer(MemLoc.L1, weight_gm.dtype, make_layout((32, HIDDEN_SIZE)), data_format='nz').reinterpret(layout=weight_gm.layout, data_format='nz', physical_layout=weight_gm.physical_layout)
        mem_copy(beta_l1, weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc_idx in range(k_tiles):
            a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(a, tile_slice(hidden_gm, (self.row_capacity, 128), (0, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            for ks_idx in range(2):
                l0a = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                l0b = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0a, tile_slice(a, (self.row_capacity, 64), (0, ks_idx)))
                mem_copy(l0b, tile_slice(beta_l1, (self.tile_width, 64), (0, kc_idx * 2 + ks_idx)))
                matmul(accumulator, l0a, l0b, init=kc_idx == 0 and ks_idx == 0)

@jit
def _copy_weight_with_policy(dst, src, policy):
    if policy == 0:
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=0))
    else:
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=4))

class _DynamicProjectionOperations(_Core32ProjectionOperations_Generic):
    """Use the shared projections with runtime-selected weight cache policy."""

    @jit
    def _copy_projection_weight(self, dst, src):
        _copy_weight_with_policy(dst, src, self.weight_l2_cache_ctl)

class N384ProjectionStage(_DynamicProjectionOperations):

    def __init__(self, rows=128, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        self.rows = rows
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((128 * PROJECTION_KC,))
        self._mc2_a_l1_format = 'nd'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128 * PROJECTION_KC,)), depth=2, data_format='nd')
        self.a_l1_shape = (self.rows, PROJECTION_KC)
        self._mc2_b_l1_layout = make_layout((3 * TILE, PROJECTION_KC))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((self.rows, PROJECTION_KS))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((128, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0a_shape = (self.rows, PROJECTION_KS)
        self._mc2_l0b_layout = make_layout((TILE, PROJECTION_KS))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, TILE)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.rows, TILE)), data_format='nz')
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, TILE)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.rows, TILE)), data_format='nz')
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, TILE)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.rows, TILE)), data_format='nz')
        self.projection_half0 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((128 // 2 * TILE,)), depth=1, data_format='nd').next_write().view((self.rows // 2, TILE))
        self.projection_half1 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((128 // 2 * TILE,)), depth=1, data_format='nd').next_write().view((self.rows // 2, TILE))
        self.projection_half2 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((128 // 2 * TILE,)), depth=1, data_format='nd').next_write().view((self.rows // 2, TILE))
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((128 // 2 * TILE,)), data_format='nd').view(self.rows // 2, TILE)
        self.projection_fp32: object

class N256ProjectionStage(_DynamicProjectionOperations):

    def __init__(self, rows, allow_tail=False):
        self.rows = rows
        self.allow_tail = bool(allow_tail)
        self.input_l2_cache_ctl = 0
        self.weight_l2_cache_ctl = 4
        self._mc2_a_l1_layout = make_layout((256 * 256,))
        self._mc2_a_l1_format = 'nd'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256 * 256,)), depth=2, data_format='nd')
        self.a_l1_shape = (rows, 256)
        self._mc2_b_l1_layout = make_layout((256, 256))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256, 256)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((rows, 64))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((256, 64)), depth=2, data_format='nz')
        self.l0a_shape = (rows, 64)
        self._mc2_l0b_layout = make_layout((128, 64))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 64)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((256, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((rows, 128)), data_format='nz')
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((256, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((rows, 128)), data_format='nz')
        self._mc2_half_layout = make_layout((256 // 2 * 128,))
        self._mc2_half_format = 'nd'
        self.half = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((256 // 2 * 128,)), depth=1, data_format='nd')
        self.half_shape = (rows // 2, 128)
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((256 // 2 * 128,)), data_format='nd').view(rows // 2, 128)

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.half.next_write().reinterpret(layout=self._mc2_half_layout, data_format=self._mc2_half_format).view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.half.next_write().reinterpret(layout=self._mc2_half_layout, data_format=self._mc2_half_format).view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))

class MultiCoreSchedule(_ProjectionScheduleOperations_Generic):

    @jit
    def main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, n, logical_rows, policy=4):
        self.main_policy = policy
        self.main_rows = logical_rows
        self.num_heads = self.heads
        self.frontend_main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc)

    @jit
    def frontend_main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc):
        groups = ceil_div(x.shape[0], self.main_rows) if const_expr(self.config.ragged_main) else x.shape[0] // self.main_rows
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            batches = self.main_rows // 16
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = N256ProjectionStage(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_Generic(8, self.main_rows // 2, self.row_capacity // 2)
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * (self.row_capacity // 16) * 3 * TILE,)), data_format='nd').view(2 * batches * 3, 128)
                batch_base = group * (self.main_rows // 8) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.num_heads // 2)
                h0 = history[0 * (batches * 3):(0 + 1) * (batches * 3), 0 * 128:(0 + 1) * 128]
                h1 = history[1 * (batches * 3):(1 + 1) * (batches * 3), 0 * 128:(0 + 1) * 128]
                self._prefetch_n256_panel(convolution, h0, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 0)
                self._prefetch_n256_panel(convolution, h1, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 1)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, h0, tile_slice(convolution.weight, (4, 128), (0, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2)
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, h1, tile_slice(convolution.weight, (4, 128), (1, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2 + 1)
        elif const_expr(self.config.main_width == 384):
            task_count = groups * (4 * self.num_heads // 3)
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = N384ProjectionStage(self.main_rows, 0, self.config.main_weight_l2_cache_ctl)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_Generic(8, self.main_rows // 2, self.row_capacity // 2)
                batches = self.main_rows // 16
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * (self.row_capacity // 16) * 3 * TILE,)), data_format='nd').view(3 * batches * 3, TILE)
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(projection, convolution, history, q, k, v, gate, conv, conv_indices, conv_accepted, wc, group, macro, group * (self.main_rows // 8) + subblock * batches, batches, subblock)
        else:
            for task in range(get_block_idx(), groups * 4 * self.num_heads, get_block_num()):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage_Generic(self.main_rows, 0, self.config.main_weight_l2_cache_ctl, row_capacity=self.main_rows)
                convolution = ConvSiluStage_Generic(8, self.main_rows // 2, self.row_capacity // 2)
                self._run_qkvg_task(projection, convolution, tile_slice(x, make_tiler((self.main_rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)), tile_slice(q, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(k, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(v, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(gate, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), wqkv, wz, conv, conv_indices, conv_accepted, wc, 0 if head < 3 * self.num_heads else 1, head if head < 3 * self.num_heads else head - 3 * self.num_heads, group * (self.main_rows // 8), self.main_rows // 8, subblock, 56)

class AuxiliarySchedule(TPSchedule_Generic):

    def __init__(self, heads, rows):
        super().__init__(heads, 32, rows, 64, Schedule(split_fb=True))
        self.heads = heads

    @jit
    def beta_tasks(self, beta, x, wbeta, width):
        groups = x.shape[0] // self.auxiliary_rows
        for group in range(get_block_idx(), groups, get_block_num()):
            onchip_rewind(reset_sync_id=True)
            stage = DynamicBetaStage(self.auxiliary_rows, 0, 4, tile_width=width, row_capacity=self.auxiliary_rows)
            stage.project_to_gm(tile_slice(x, make_tiler((self.auxiliary_rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)), wbeta, tile_slice(beta, make_tiler((self.auxiliary_rows, width), alignment=(16, 16)), (group, 0)), 0, 56)
            vec_sync_all()

    @jit
    def execute(self, decay, beta, fa, x, wa, wb, wbeta):
        self.num_heads = self.heads
        if self.num_heads == 24:
            self.beta_tasks(beta, x, wbeta, 32)
        else:
            self.beta_tasks(beta, x, wbeta, 16)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        groups = x.shape[0] // self.auxiliary_rows
        for group in range(get_block_idx(), groups, get_block_num()):
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage_Generic(self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows)
            stage.project_to_gm(tile_slice(x, make_tiler((self.auxiliary_rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)), wa, tile_slice(fa, make_tiler((self.auxiliary_rows, TILE), alignment=(16, 16)), (group, 0)), 0, 56)
            vec_sync_all()
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.frontend_fb(decay, fa, wb)

    @jit
    def frontend_fb(self, decay, fa, wb):
        groups = fa.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * self.num_heads, get_block_num()):
            group = task // self.num_heads
            head = task % self.num_heads
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage_Generic(self.auxiliary_rows, 0, 0, row_capacity=self.auxiliary_rows)
            a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.auxiliary_rows, TILE)), depth=1, data_format='nz').next_write()
            b = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
            mem_copy(a, tile_slice(fa, make_tiler((self.auxiliary_rows, TILE), alignment=(16, 16)), (group, 0)))
            mem_copy(b, tile_slice(wb, (TILE, TILE), (head, 0)))
            stage.matmul_resident(a, b)
            stage.publish_result(tile_slice(decay, make_tiler((self.auxiliary_rows, TILE), alignment=(16, 16)), (group, head)))
            vec_sync_all()

class DynamicOutputStage(OutputProjectionStage_Generic):

    @jit
    def project(self, out_gm, gated_workspace_gm, weight_gm, k_tiles, row_tile):
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        valid = out_gm.shape[0] - wave_start
        if valid > self.row_count:
            valid = self.row_count
        gated_wave = gated_workspace_gm[wave_start:wave_start + valid, None]
        out_wave = out_gm[wave_start:wave_start + valid, None]
        if const_expr(self.resident_input):
            resident_a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(resident_a[0:valid, None], gated_wave[None, 0:self.num_heads * TILE])
        for output_tile in range(get_block_idx(), tile_count, get_block_num()):
            accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
            for kc_idx in range(k_tiles * TILE // self.kc):
                if const_expr(self.resident_input):
                    a_panel = tile_slice(resident_a, (self.row_capacity, self.kc), (0, kc_idx))
                else:
                    a_panel = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format).reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
                    mem_copy(a_panel[0:valid, None], gated_wave[None, kc_idx * self.kc:(kc_idx + 1) * self.kc], options=copy_options())
                if const_expr(self.resident_weight):
                    b_panel = tile_slice(self.b_l1, (self.tile_width, self.kc), (0, kc_idx))
                else:
                    b_panel = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
                    mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)))
                for ks in range(self.kc // self.ks):
                    a = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                    b = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                    mem_copy(a, tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks)))
                    mem_copy(b, tile_slice(b_panel, (self.tile_width, self.ks), (0, ks)))
                    matmul(accumulator, a, b, init=kc_idx == 0 and ks == 0)
            if valid < self.row_count:
                for row in range(valid // 32):
                    mem_copy(tile_slice(out_wave, (32, self.tile_width), (row, output_tile)), tile_slice(accumulator, (32, self.tile_width), (row, 0)))
            else:
                mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator, options=copy_options())
            cube_sync_all()

class BackendSchedule:

    def __init__(self, heads):
        self.config = Schedule(ragged_output=True)
        self.heads = heads

    @jit
    def project_template(self, out, q, wo, n, chunk, width, rows, heads, resident_input, resident_weight):
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        output = DynamicOutputStage(width, rows, kc=384 if resident_weight else 256, row_capacity=rows, allow_tail=True, num_heads=heads, resident_input=resident_input, resident_weight=resident_weight, tiles_per_core=1)
        if const_expr(resident_weight):
            if chunk == 0:
                output.prefetch_weight(wo)
        output.project(out, q, wo, n, chunk)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)

    @jit
    def project_output(self, out, q, wo, n, chunk):
        if q.shape[0] == 32:
            self.project_template(out, q, wo, n, chunk, 256, 32, 24, False, False)
        elif q.shape[0] == 64:
            self.project_template(out, q, wo, n, chunk, 256, 64, 24, False, False)
        elif n == 6:
            if get_block_num() >= 28:
                self.project_template(out, q, wo, n, chunk, 256, 64, 6, False, True)
            else:
                self.project_template(out, q, wo, n, chunk, 128, 256, 6, True, False)
        elif n == 12:
            self.project_template(out, q, wo, n, chunk, 128, 128, 12, True, False)
        else:
            self.project_template(out, q, wo, n, chunk, 256, 128, 24, False, False)
        cube_sync_all()

    @jit
    def backend(self, out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps, beta_weight):
        n = self.heads
        core_count = get_block_num()
        stride = 2 * core_count
        total = replay_decay.shape[0] * n
        slots = ceil_div(total, stride)
        recurrent = DynamicRecurrentStage()
        output_gate = OutputGateStage()
        publish_rows = 128
        if q.shape[0] == 32:
            publish_rows = 32
        elif q.shape[0] == 64 or (n == 6 and core_count >= 28):
            publish_rows = 64
        elif n == 6:
            publish_rows = 256
        if const_expr(self.config.phase != 'oproj'):
            recurrent.load_gate_params(alog, bias)
            output_gate.load_gamma(gamma)
        if const_expr(self.config.phase == 'oproj'):
            for chunk in range(ceil_div(q.shape[0], publish_rows)):
                self.project_output(out, q, wo, n, chunk)
        else:
            first = get_block_idx() * 2 + get_subblock_id()
            if first < total:
                prefetch_recurrent_item_Generic(recurrent, output_gate, q, k, v, decay, gate, beta, first, replay_decay.shape[0], 8, n, 128, nb_group_batch=publish_rows // 8)
                prefetch_recurrent_state_Generic(recurrent, initial, replay_k, replay_decay, first, replay_decay.shape[0], 8, n, 128, nb_group_batch=publish_rows // 8)
            for slot in range(slots):
                item = slot * stride + first
                if item < total:
                    run_recurrent_wave_Generic(recurrent, output_gate, q, k, v, decay, gate, beta, initial, replay_u, replay_k, replay_decay, item, item + 1, replay_decay.shape[0], 8, n, 128, scale, lower, eps, defer_final_snapshot=True, first_inputs_prefetched=True, first_state_prefetched=True, next_item_stride=stride, nb_group_batch=publish_rows // 8)
                before = slot * stride
                after = (slot + 1) * stride if (slot + 1) * stride < total else total
                jobs = publish_rows // 8 * n
                ready_before = before // jobs
                ready_after = after // jobs
                if const_expr(self.config.ragged_output):
                    if after == total:
                        ready_after = ceil_div(after, jobs)
                if const_expr(self.config.phase != 'recurrent'):
                    publish_vector_grid_to_cube(3, 4, ack_flag=5)
                if const_expr(self.config.phase not in ('recurrent', 'backend_no_output')):
                    for chunk in range(ready_before, ready_after):
                        self.project_output(out, q, wo, n, chunk)
                cube_sync_all()
                onchip_rewind(reset_sync_id=True)

@jit
def _run_tp16_grid(grid, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps):
    """Keep the compact B16 buffers static; larger batches use the existing task pool."""
    if replay_decay.shape[0] == 16:
        grid.execute(out[0:128, None], q[0:128, None], k[0:128, None], v[0:128, None], decay[0:128, None], gate[0:128, None], beta[0:128, None], fa[0:128, None], norm, x[0:128, None], wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial[0:16, None, None, None], replay_u[0:16, None, None, None], replay_k[0:16, None, None, None], replay_decay[0:16, None, None, None], conv, conv_indices[0:16,], conv_accepted[0:16,], wc, scale, lower, eps)
    else:
        grid._execute_task_pool_s8(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps)

class _RawRecurrentContext(NamedTuple):
    q: Tensor
    k: Tensor
    v: Tensor
    decay: Tensor
    beta: Tensor
    initial: Tensor
    replay_u: Tensor
    replay_k: Tensor
    replay_decay: Tensor
    scale: float
    lower: float

@jit
def _run_raw_recurrent_item(recurrent, context, batch, head, raw, item):
    q, k, v, decay, beta, initial, replay_u, replay_k, replay_decay, scale, lower = context
    base = batch * 8
    recurrent.load_state(tile_slice(initial[batch, head, None, None], (128, 128), (0, 0)))
    recurrent.prefetch_inputs(tile_slice(k, (1, 128), (base, head)), tile_slice(q, (1, 128), (base, head)), tile_slice(decay, (1, 128), (base, head)), tile_slice(v, (1, 128), (base, head)), tile_slice(beta, (1, 1), (base, head)))
    for token in range(8):
        recurrent.normalize_qk(scale)
        recurrent.publish_replay_k(tile_slice(replay_k[batch, token, None, None], (1, 128), (head, 0)))
        recurrent.activate_g_beta(lower, head)
        recurrent.publish_replay_decay(tile_slice(replay_decay[batch, token, None, None], (1, 128), (head, 0)))
        if token + 1 < 8:
            recurrent.prefetch_inputs(tile_slice(k, (1, 128), (base + token + 1, head)), tile_slice(q, (1, 128), (base + token + 1, head)), tile_slice(decay, (1, 128), (base + token + 1, head)), tile_slice(v, (1, 128), (base + token + 1, head)), tile_slice(beta, (1, 1), (base + token + 1, head)))
        recurrent.compute_delta()
        recurrent.publish_replay_u(tile_slice(replay_u[batch, token, None, None], (1, 128), (head, 0)))
        recurrent.update_state()
        mem_copy(tile_slice(raw, (1, 128), (item // 64 * 8 + token, 0)), recurrent.out)

class _DelayedGateProjection_Generic(_ProjectionOperations_Generic):
    """Complete gate projection with no cast-only Vector buffers."""

    def __init__(self, row_count: int=TILE, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0, tile_width: int=TILE, row_capacity: int=128):
        self.row_count = row_count
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((self.row_capacity * PROJECTION_KC,))
        self._mc2_a_l1_format = 'nd'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity * PROJECTION_KC,)), depth=2, data_format='nd')
        self.a_l1_shape = (self.row_count, PROJECTION_KC)
        if self.tile_width != BETA_TILE:
            self._mc2_b_l1_layout = make_layout((self.tile_width, PROJECTION_KC))
            self._mc2_b_l1_format = 'nz'
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((self.row_count, PROJECTION_KS))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0a_shape = (self.row_count, PROJECTION_KS)
        self._mc2_l0b_layout = make_layout((self.tile_width, PROJECTION_KS))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, PROJECTION_KS)), depth=2, data_format='nz')
        self._mc2_l0c_layout = make_layout((self.row_count, self.tile_width))
        self._mc2_l0c_format = 'nz'
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity, self.tile_width)), depth=2, data_format='nz')
        self.l0c_shape = (self.row_count, self.tile_width)

class _RawGateContext(NamedTuple):
    q: Tensor
    gate: Tensor
    raw: Tensor
    eps: float

@jit
def _store_raw_gated_item(output_gate, context, batch, head, item):
    q, gate, raw, eps = context
    output_gate.issue_gate(tile_slice(gate, (1, 128), (batch * 8, head)))
    for token in range(8):
        if token + 1 < 8:
            output_gate.issue_gate(tile_slice(gate, (1, 128), (batch * 8 + token + 1, head)))
        output_gate.apply_and_store(tile_slice(q, (1, 128), (batch * 8 + token, head)), eps, tile_slice(raw, (1, 128), (item // 64 * 8 + token, 0)))

class _DelayedProjectionSchedule_Generic:
    """Overlap gate projection and recurrence for complete large row blocks."""

    def __init__(self, heads):
        self.heads = heads
        self.zrows = 128
        self.publish_rows = 256 if heads == 12 else 128
        self.window_rows = self.publish_rows
        self.minimum_rows = 4 * self.publish_rows
        self.main = _Core32ProjectionSchedule_Generic(heads, 128, 384)
        self.main.projection_groups = heads
        self.aux = TPSchedule_Generic(heads, 128, 32 if heads == 24 else 64, 128, Schedule(publish_rows=128))

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
        self.main.main_policy = dtypes.int32(0)
        self.main.main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, self.heads, 128)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.aux.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.aux.frontend_fb(decay, fa, wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        context = _RawRecurrentContext(q, k, v, decay, beta, initial, replay_u, replay_k, replay_decay, scale, lower)
        for chunk in range(x.shape[0] // self.publish_rows):
            config = Schedule(state_load_l2_cache_ctl=4 if self.heads == 12 else 2)
            recurrent = RecurrentStage(128, self.heads, config)
            output_gate = OutputGateStage()
            raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((ceil_div(self.publish_rows // 8 * self.heads, 64) * 8, 128)), data_format='nd')
            gate_context = _RawGateContext(q, gate, raw, eps)
            zstage = _DelayedGateProjection_Generic(self.zrows, 0, 0, row_capacity=self.zrows)
            recurrent.load_gate_params(alog, bias)
            output_gate.load_gamma(gamma)
            for ztask in range(get_block_idx(), self.publish_rows // self.zrows * self.heads, get_block_num()):
                head = ztask // (self.publish_rows // self.zrows)
                rowpart = ztask % (self.publish_rows // self.zrows)
                zstage.project_to_gm(tile_slice(x, (self.zrows, HIDDEN_SIZE), (chunk * (self.publish_rows // self.zrows) + rowpart, 0)), wz, tile_slice(gate, (self.zrows, 128), (chunk * (self.publish_rows // self.zrows) + rowpart, head)), head, 56)
            first = get_block_idx() * 2 + get_subblock_id()
            for item in range(first, self.publish_rows // 8 * self.heads, 64):
                batch = chunk * (self.publish_rows // 8) + item % (self.publish_rows // 8)
                head = item // (self.publish_rows // 8)
                _run_raw_recurrent_item(recurrent, context, batch, head, raw, item)
            cube_sync_block_arrive(PIPE.FIXPIPE, 0, mode=0)
            cube_sync_block_wait(PIPE.S, 0, mode=0)
            cube_sync_block_arrive(PIPE.FIXPIPE, 1, mode=2)
            vec_sync_block_wait(PIPE.S, 1, mode=2)
            for item in range(first, self.publish_rows // 8 * self.heads, 64):
                batch = chunk * (self.publish_rows // 8) + item % (self.publish_rows // 8)
                head = item // (self.publish_rows // 8)
                _store_raw_gated_item(output_gate, gate_context, batch, head, item)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            onchip_rewind(reset_sync_id=True)
            output = OutputProjectionStage_Generic(256, self.publish_rows, kc=256, tiles_per_core=1, resident_weight=False, row_capacity=self.publish_rows, num_heads=self.heads)
            output.project(out, q, wo, self.heads, chunk)
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)

class _ResidentDelayedZResources:
    """Reuse OProj scratch while keeping its complete Wo shard alive in L1."""

    def __init__(self):
        self.output = _TiledOutputProjectionStage_Generic(256, 64, kc=256, tiles_per_core=1, row_capacity=64, resident_input=False, resident_weight=True, l0c_depth=1)
        self._mc2_z_weight_layout = make_layout((128, 128))
        self._mc2_z_weight_format = 'nz'
        self.z_weight = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=2, data_format='nz')
        self._mc2_z_l0a_layout = make_layout((128, 128))
        self._mc2_z_l0a_format = 'nz'
        self.z_l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz')

    @jit
    def project_z(self, gate, x, weight, row, head):
        accumulator = reinterpret(self.output.l0c.next_write().reinterpret(layout=self.output._mc2_l0c_layout, data_format=self.output._mc2_l0c_format).reinterpret(layout=make_layout(self.output.l0c_shape), data_format='nz'), layout=make_layout((128, 128)), data_format='nz')
        for kc in range(56):
            a = reinterpret(self.output.a_l1.next_write().reinterpret(layout=self.output._mc2_a_l1_layout, data_format=self.output._mc2_a_l1_format).reinterpret(layout=make_layout(self.output.a_l1_shape), data_format='nz'), layout=make_layout((128, 128)), data_format='nz')
            b = self.z_weight.next_write().reinterpret(layout=self._mc2_z_weight_layout, data_format=self._mc2_z_weight_format)
            mem_copy(a, tile_slice(x, (128, 128), (row, kc)), options=copy_options(l2_cache_ctl=0))
            mem_copy(b, tile_slice(weight, (128, 128), (head, kc)), options=copy_options(l2_cache_ctl=1))
            l0a = self.z_l0a.next_write().reinterpret(layout=self._mc2_z_l0a_layout, data_format=self._mc2_z_l0a_format)
            l0a = l0a[tuple(map(slice, a.shape))]
            mem_copy(l0a, a)
            l0b = reinterpret(self.output.l0b.next_write().reinterpret(layout=self.output._mc2_l0b_layout, data_format=self.output._mc2_l0b_format), layout=make_layout((128, 128)), data_format='nz')
            mem_copy(l0b, b)
            matmul(accumulator, l0a, l0b, init=kc == 0)
        mem_copy(tile_slice(gate, (128, 128), (row, head)), accumulator)

class _ResidentDelayedZSchedule(_GridSchedule_Generic):

    def __init__(self, block_num, hidden_size, num_heads):
        super().__init__(block_num, hidden_size, num_heads)
        self.projection_groups = 6
        self.window_rows = 512
        self.minimum_rows = 8 * self.window_rows
        self.projection_weight_l2_cache_ctl = 1

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
        self.batch_groups = replay_decay.shape[0] // 16
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        self.recurrent_wave_rows = 64
        self._frontend_adaptive_n384(q, k, v, decay, gate, x, wqkv, wa, wb, wz, conv, conv_indices, conv_accepted, wc)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        self._frontend_adaptive_auxiliary(decay, beta, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        resources = _ResidentDelayedZResources()
        recurrent = RecurrentKDAStage(128, 6, state_key_unroll=4, state_update_unroll=2)
        output_gate = OutputGateStage()
        raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((48, 128)), data_format='nd')
        resources.output.prefetch_weight(wo)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        context = _RawRecurrentContext(q, k, v, decay, beta, initial, replay_u, replay_k, replay_decay, scale, lower)
        gate_context = _RawGateContext(q, gate, raw, eps)
        for chunk in range(x.shape[0] // 512):
            for ztask in range(get_block_idx(), 24, get_block_num()):
                resources.project_z(gate, x, wz, chunk * 4 + ztask // 6, ztask % 6)
            for item in range(first, 384, 64):
                batch = chunk * 64 + item % 64
                head = item // 64
                _run_raw_recurrent_item(recurrent, context, batch, head, raw, item)
            cube_sync_block_arrive(PIPE.FIXPIPE, 0, mode=0)
            cube_sync_block_wait(PIPE.S, 0, mode=0)
            cube_sync_block_arrive(PIPE.FIXPIPE, 1, mode=2)
            vec_sync_block_wait(PIPE.S, 1, mode=2)
            for item in range(first, 384, 64):
                batch = chunk * 64 + item % 64
                head = item // 64
                _store_raw_gated_item(output_gate, gate_context, batch, head, item)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for piece in range(8):
                resources.output.project(out, q, wo, 6, chunk * 8 + piece)
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)

class _DefaultTPStages:

    def __init__(self, heads):
        self.heads = heads
        if heads == 6:
            self.grid8 = _GridSchedule_Generic(8, HIDDEN_SIZE, 6)
            self.grid16 = _GridSchedule_Generic(16, HIDDEN_SIZE, 6)
            self.grid24 = _GridSchedule_Generic(24, HIDDEN_SIZE, 6)
            self.grid28 = _GridSchedule_Generic(28, HIDDEN_SIZE, 6)
            self.grid32 = _GridSchedule_Generic(32, HIDDEN_SIZE, 6)
            self.compact32 = _GridSchedule_Generic(32, HIDDEN_SIZE, 6)
            for grid in (self.grid8, self.grid16, self.grid24, self.grid28, self.grid32):
                grid.projection_weight_l2_cache_ctl = 1
        else:
            self.main384 = MultiCoreSchedule(heads, 128, 384)
            self.main256 = MultiCoreSchedule(heads, 256, 256)
            self.aux32 = AuxiliarySchedule(heads, 32)
            self.aux64 = AuxiliarySchedule(heads, 64)
            self.aux128 = AuxiliarySchedule(heads, 128)
            self.backend = BackendSchedule(heads)
            self.head_backend = _HeadPanelBackend(heads)
            self.fast32 = _TP12Logic() if heads == 12 else _TP24Logic()

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
        if const_expr(self.heads == 6):
            arguments = (out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog[0:6,], bias[0:6, None], initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps)
            if get_block_num() == 8:
                onchip_rewind(reset_sync_id=True)
                _run_tp16_grid(self.grid8, *arguments)
            elif get_block_num() == 16:
                onchip_rewind(reset_sync_id=True)
                _run_tp16_grid(self.grid16, *arguments)
            elif get_block_num() == 24:
                onchip_rewind(reset_sync_id=True)
                _run_tp16_grid(self.grid24, *arguments)
            elif get_block_num() == 28:
                onchip_rewind(reset_sync_id=True)
                _run_tp16_grid(self.grid28, *arguments)
            elif replay_decay.shape[0] == 16:
                onchip_rewind(reset_sync_id=True)
                _run_tp16_grid(self.compact32, *arguments)
            else:
                onchip_rewind(reset_sync_id=True)
                self.grid32._execute_task_pool_s8(*arguments)
        elif get_block_num() == 32:
            self.fast32.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog[0:self.heads,], bias[0:self.heads, None], initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps)
        else:
            n = self.heads
            logical_rows = plan_rows
            if plan_width == 384:
                self.main384.main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, n, logical_rows, plan_policy)
            else:
                self.main256.main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, n, logical_rows, plan_policy)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            if x.shape[0] % 128 == 0:
                self.aux128.execute(decay, beta, fa, x, wa, wb, wbeta)
            elif x.shape[0] % 64 == 0:
                self.aux64.execute(decay, beta, fa, x, wa, wb, wbeta)
            else:
                self.aux32.execute(decay, beta, fa, x, wa, wb, wbeta)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            if replay_decay.shape[0] * n == 96:
                self.head_backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog[0:n,], bias[0:n, None], initial, replay_u, replay_k, replay_decay, scale, lower, eps)
            else:
                self.backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps, wbeta)
        if const_expr(self.heads != 6):
            global_sync_all()

class TPStages(_DefaultTPStages):

    def __init__(self, heads):
        super().__init__(heads)
        self.delayed = _ResidentDelayedZSchedule(32, HIDDEN_SIZE, 6) if heads == 6 else _DelayedProjectionSchedule_Generic(heads)

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
        if get_block_num() == 32 and x.shape[0] >= self.delayed.minimum_rows and (x.shape[0] % self.delayed.window_rows == 0):
            self.delayed.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
            global_sync_all()
        else:
            _DefaultTPStages.execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)

class MegaRecurrentKDAReplaySSMKernel_Generic:

    def __init__(self):
        self.tp6 = TPStages(6)
        self.tp12 = TPStages(12)
        self.tp24 = TPStages(24)

    @kernel(profile=cannbotdsl.ProfileSpec(name='mega_recurrent_kda_replayssm_mc2_generic', op_type='MegaRecurrentKDAReplaySSM', inputs=('x', 'wqkv6', 'wqkv12', 'wqkv24', 'wa', 'wb6', 'wb12', 'wb24', 'wbeta6', 'wbeta12', 'wbeta24', 'wz6', 'wz12', 'wz24', 'gamma', 'wo6', 'wo12', 'wo24', 'alog', 'bias', 'initial', 'conv_indices', 'conv_accepted', 'wc'), outputs=('out', 'replay_u', 'replay_k', 'replay_decay'), inouts=('conv',)))
    def mega_recurrent_kda_replayssm_mc2_generic(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv6, wqkv12, wqkv24, wa, wb6, wb12, wb24, wbeta6, wbeta12, wbeta24, wz6, wz12, wz24, gamma, wo6, wo12, wo24, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, comm_flags, comm_done):
        if get_block_idx() == 0:
            cube_store_bypass(comm_done.ptr((0,)), 0)
        n = alog.shape[0]
        if n == 6:
            self.tp6.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv6, wa, wb6, wbeta6, wz6, gamma, wo6, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
        elif n == 12:
            self.tp12.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv12, wa, wb12, wbeta12, wz12, gamma, wo12, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
        else:
            self.tp24.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv24, wa, wb24, wbeta24, wz24, gamma, wo24, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
        global_sync_all()
        cube_sync_block_arrive(PIPE.FIXPIPE, 14, mode=0)
        cube_sync_block_wait(PIPE.S, 14, mode=0)
        if get_block_idx() == 0:
            cube_store_bypass(comm_flags.ptr((0, 0)), 1)
            cube_busy_wait(comm_done[0], dtypes.int32(1))
            cube_busy_wait(comm_done[2], dtypes.int32(0))
            cube_store_bypass(comm_flags.ptr((0, 0)), 0)
        global_sync_all()

    @host
    def run(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv6, wqkv12, wqkv24, wa, wb6, wb12, wb24, wbeta6, wbeta12, wbeta24, wz6, wz12, wz24, gamma, wo6, wo12, wo24, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, launch_cores, comm_flags, comm_done):
        self.mega_recurrent_kda_replayssm_mc2_generic[launch_cores](out, q, k, v, decay, gate, beta, fa, norm, x, wqkv6, wqkv12, wqkv24, wa, wb6, wb12, wb24, wbeta6, wbeta12, wbeta24, wz6, wz12, wz24, gamma, wo6, wo12, wo24, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, comm_flags, comm_done)

def specification_Generic():
    """All dimensions affecting TP or batch remain dynamic in one contract."""
    n = cannbotdsl.Dim('heads', min=6, max=24, multiple_of=6)
    b = cannbotdsl.Dim('batch', min=4, max=512, multiple_of=4)
    rows = 8 * b
    p = 128 * n
    beta_width = 16 * ((n + 15) // 16)
    conv_pool = cannbotdsl.Dim('conv_pool')
    tokens = cannbotdsl.Dim('conv_tokens', min=10)
    bf, fp = (dtypes.bfloat16, dtypes.float32)
    return (TensorSpec((rows, HIDDEN_SIZE), bf), *(TensorSpec((rows, p), bf) for _ in range(5)), TensorSpec((rows, beta_width), bf), TensorSpec((rows, 128), bf), TensorSpec((128, 128), fp), TensorSpec((rows, HIDDEN_SIZE), bf), *(TensorSpec((3 * 128 * h, HIDDEN_SIZE), bf, storage_format='nz') for h in (6, 12, 24)), TensorSpec((128, HIDDEN_SIZE), bf, storage_format='nz'), *(TensorSpec((128 * h, 128), bf, storage_format='nz') for h in (6, 12, 24)), *(TensorSpec((h, HIDDEN_SIZE), bf, storage_format='nz') for h in (6, 12, 24)), *(TensorSpec((128 * h, HIDDEN_SIZE), bf, storage_format='nz') for h in (6, 12, 24)), TensorSpec((128,), fp), *(TensorSpec((HIDDEN_SIZE, 128 * heads), bf, storage_format='nz') for heads in (6, 12, 24)), TensorSpec((n,), fp), TensorSpec((n, 128), fp), TensorSpec((b, n, 128, 128), fp), TensorSpec((b, 8, n, 128), dtypes.float16), TensorSpec((b, 8, n, 128), dtypes.float16), TensorSpec((b, 8, n, 128), fp), TensorSpec((conv_pool, tokens, 3 * p), bf), TensorSpec((b,), dtypes.int32), TensorSpec((b,), dtypes.int32), TensorSpec((3, n, 4, 128), bf), fp, fp, fp, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, TensorSpec((64, 16), dtypes.int32), TensorSpec((16,), dtypes.int32))
_COMPILED_FNS_Generic = {}
_LAUNCHES_Generic = {}

def compiled_entry_Generic(device):
    device = torch.device(device)
    if device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    key = ('megakda_replayssm_unified_dynamic_logical_m', device)
    if key not in _COMPILED_FNS_Generic:
        op = MegaRecurrentKDAReplaySSMKernel_Generic()
        _COMPILED_FNS_Generic[key] = cannbotdsl.compile(op.run, *specification_Generic())
    return _COMPILED_FNS_Generic[key]

def _require_core_stream_Generic(ref, cores):
    if cores not in VALID_CORES:
        raise ValueError('AIC quota must be 8,16,24,28 or32')
    info = cannbotdsl.get_platform_info(stream=torch.npu.current_stream(ref.device))
    if int(info.cube_core_num) < cores or int(info.vector_core_num) < 2 * cores:
        raise ValueError(f'stream needs at least {cores} AIC and {2 * cores} AIV')
_UNUSED_WEIGHTS = {}

def _unused_weight_slot(weight, heads, role):
    import torch_npu
    key = (weight.device, heads, role)
    if key not in _UNUSED_WEIGHTS:
        p = 128 * heads
        shapes = {'wqkv': (3 * p, HIDDEN_SIZE), 'wb': (p, 128), 'wbeta': (heads, HIDDEN_SIZE), 'wz': (p, HIDDEN_SIZE), 'wo': (HIDDEN_SIZE, p)}
        shape = shapes.get(role)
        if shape is None:
            raise ValueError(f'unsupported weight slot role: {role}')
        _UNUSED_WEIGHTS[key] = torch_npu.empty_with_format(shape, dtype=torch.bfloat16, device=weight.device, acl_format=29)
    return _UNUSED_WEIGHTS[key]

def _weight_slots(weight, n, role):
    """Route an unchanged NZ weight; unused ABI slots only allocate storage.

    Three static slots avoid unsupported dynamic NZ subtiles without another
    Native variant or data copies. A TP sweep retains about 370 MiB of storage.
    """
    return tuple((weight if heads == n else _unused_weight_slot(weight, heads, role) for heads in (6, 12, 24)))

def _invoke_multicore_launch_Generic(launch, output, call, scalars, geometry):
    b, s, h = map(int, call.hidden_states.shape)
    n = int(call.beta_weight.shape[0])
    weights = (*_weight_slots(call.qkv_weight, n, 'wqkv'), call.decay_a_weight, *_weight_slots(call.decay_b_weight, n, 'wb'), *_weight_slots(call.beta_weight, n, 'wbeta'), *_weight_slots(call.output_gate_weight, n, 'wz'), call.output_norm_weight, *_weight_slots(call.output_weight, n, 'wo'), call.a_log, call.dt_bias)
    scale, lower, eps, cores = scalars
    launch.fn(output, *launch.workspace_views, launch.norm_exchange, call.hidden_states.view(b * s, h), *weights, call.recurrent_state, call.replay_u, call.replay_k, call.replay_decay, call.conv_state, call.conv_indices, call.conv_accepted, _pack_conv_weights(call.conv_weight, n), scale, lower, eps, *geometry, cores, call.comm_flags, call.comm_done)

def _prepare_mega_launch_Generic(hidden_states, b, s, n):
    key = (n, b, hidden_states.device)
    launch = _LAUNCHES_Generic.get(key)
    if launch is None:
        widths = (n * 128,) * 5 + ((n + 15) // 16 * 16, 128)
        workspace = torch.empty(b * s * sum(widths), dtype=torch.bfloat16, device=hidden_states.device)
        launch = _CompiledLaunch_Generic(compiled_entry_Generic(hidden_states.device), workspace, _mega_workspace_views(workspace, b * s, widths), torch.empty(128, 128, dtype=torch.float32, device=hidden_states.device))
        _LAUNCHES_Generic[key] = launch
    return launch

class _ReplayCall_Generic(NamedTuple):
    """Host inputs in the unchanged ReplaySSM public argument order."""
    hidden_states: torch.Tensor
    qkv_weight: torch.Tensor
    decay_a_weight: torch.Tensor
    decay_b_weight: torch.Tensor
    beta_weight: torch.Tensor
    output_gate_weight: torch.Tensor
    output_norm_weight: torch.Tensor
    output_weight: torch.Tensor
    conv_weight: torch.Tensor
    conv_state: torch.Tensor
    recurrent_state: torch.Tensor
    replay_u: torch.Tensor
    replay_k: torch.Tensor
    replay_decay: torch.Tensor
    conv_indices: torch.Tensor
    conv_accepted: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    scale: float
    lower_bound: float
    rms_norm_eps: float
    comm_flags: object = None
    comm_done: object = None

def _validate_replay_weight_shapes(hidden_size, num_heads, qkv_weight, decay_a_weight, decay_b_weight, output_gate_weight, output_norm_weight, output_weight):
    shape_checks = ((tuple(qkv_weight.shape) == (3 * num_heads * TILE, hidden_size), 'qkv_projection_weight must be [3*N*128,H]'), (tuple(decay_a_weight.shape) == (TILE, hidden_size), 'decay_projection_a_weight must be [128,H]'), (tuple(decay_b_weight.shape) == (num_heads * TILE, TILE), 'decay_projection_b_weight must be [N*128,128]'), (tuple(output_gate_weight.shape) == (num_heads * TILE, hidden_size), 'output_gate_projection_weight must be [N*128,H]'), (tuple(output_norm_weight.shape) == (TILE,), 'output_norm_weight must be [128]'), (tuple(output_weight.shape) == (hidden_size, num_heads * TILE), 'output_projection_weight must be [H,N*128]'))
    for condition, message in shape_checks:
        if not condition:
            raise ValueError(message)

def _validate_replay_weight_properties(hidden_states, bf16_tensors, output_norm_weight):
    for name, tensor in bf16_tensors:
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f'{name} must be BF16')
        if tensor.device != hidden_states.device:
            raise ValueError(f'{name} must be on the hidden_states device')
        if not tensor.is_contiguous():
            raise ValueError(f'{name} must be contiguous')
    if output_norm_weight.dtype != torch.float32:
        raise ValueError('output_norm_weight must be FP32')
    if output_norm_weight.device != hidden_states.device:
        raise ValueError('output_norm_weight must be on the hidden_states device')
    if not output_norm_weight.is_contiguous():
        raise ValueError('output_norm_weight must be contiguous')

def _validate_replay_weights(hidden_states, hidden_size, num_heads, qkv_weight, decay_a_weight, decay_b_weight, beta_weight, output_gate_weight, output_norm_weight, output_weight, conv_weight):
    _validate_replay_weight_shapes(hidden_size, num_heads, qkv_weight, decay_a_weight, decay_b_weight, output_gate_weight, output_norm_weight, output_weight)
    bf16_tensors = (('qkv_projection_weight', qkv_weight), ('decay_projection_a_weight', decay_a_weight), ('decay_projection_b_weight', decay_b_weight), ('beta_projection_weight', beta_weight), ('output_gate_projection_weight', output_gate_weight), ('output_projection_weight', output_weight), ('conv1d_weight', conv_weight))
    _validate_replay_weight_properties(hidden_states, bf16_tensors, output_norm_weight)

def _validate_replay_state_shapes(batch_size, seq_len, num_heads, conv_state, recurrent_state):
    conv_shape_error = conv_state.ndim != 3 or int(conv_state.shape[0]) < 1 or int(conv_state.shape[1]) < seq_len + CONV_KERNEL - 2 or (int(conv_state.shape[2]) != 3 * num_heads * TILE)
    if conv_shape_error:
        raise ValueError('conv_state must be [pool,state_length,3*N*128] with state_length >= S+2')
    if conv_state.dtype != torch.bfloat16 or not conv_state.is_contiguous():
        raise ValueError('conv_state must be contiguous BF16')
    if tuple(recurrent_state.shape) != (batch_size, num_heads, TILE, TILE):
        raise ValueError('recurrent_state must be [B,N,128,128]')
    if recurrent_state.dtype != torch.float32 or not recurrent_state.is_contiguous():
        raise ValueError('recurrent_state must be contiguous FP32')

def _validate_replay_buffers(replay_buffers, replay_shape):
    replay_u, replay_k, replay_decay = replay_buffers
    for name, tensor in (('replay_u', replay_u), ('replay_k', replay_k)):
        if tuple(tensor.shape) != replay_shape:
            raise ValueError(f'{name} must be [B,S,N,128]')
        if tensor.dtype != torch.float16 or not tensor.is_contiguous():
            raise ValueError(f'{name} must be contiguous FP16')
    if tuple(replay_decay.shape) != replay_shape:
        raise ValueError('replay_decay must be [B,S,N,128]')
    if replay_decay.dtype != torch.float32 or not replay_decay.is_contiguous():
        raise ValueError('replay_decay must be contiguous FP32')

def _validate_replay_state(hidden_states, batch_size, seq_len, num_heads, conv_state, recurrent_state, replay_buffers, a_log, dt_bias):
    _validate_replay_state_shapes(batch_size, seq_len, num_heads, conv_state, recurrent_state)
    replay_shape = (batch_size, seq_len, num_heads, TILE)
    _validate_replay_buffers(replay_buffers, replay_shape)
    replay_u, replay_k, replay_decay = replay_buffers
    if tuple(a_log.shape) != (num_heads,) or a_log.dtype != torch.float32:
        raise ValueError('A_log must be FP32 [N]')
    if tuple(dt_bias.shape) != (num_heads, TILE) or dt_bias.dtype != torch.float32:
        raise ValueError('dt_bias must be FP32 [N,128]')
    state_tensors = (conv_state, recurrent_state, replay_u, replay_k, replay_decay, a_log, dt_bias)
    if any((tensor.device != hidden_states.device for tensor in state_tensors)):
        raise ValueError('all inputs must share one device')
    if any((not tensor.is_contiguous() for tensor in (a_log, dt_bias))):
        raise ValueError('A_log and dt_bias must be contiguous')

def _validate_replay_indices(device, batch_size, index_tensors):
    for name, tensor in index_tensors:
        if tuple(tensor.shape) != (batch_size,):
            raise ValueError(f'{name} must be [B]')
        if tensor.dtype != torch.int32:
            raise ValueError(f'{name} must be int32')
        if tensor.device != device or not tensor.is_contiguous():
            raise ValueError(f'{name} must be contiguous on the input device')

def _validate_replay_call_Generic(call):
    shape = _validate_mega_hidden_Generic(call.hidden_states, call.beta_weight)
    batch_size, seq_len, hidden_size, num_heads = shape
    _validate_replay_weights(call.hidden_states, hidden_size, num_heads, call.qkv_weight, call.decay_a_weight, call.decay_b_weight, call.beta_weight, call.output_gate_weight, call.output_norm_weight, call.output_weight, call.conv_weight)
    _validate_replay_state(call.hidden_states, batch_size, seq_len, num_heads, call.conv_state, call.recurrent_state, (call.replay_u, call.replay_k, call.replay_decay), call.a_log, call.dt_bias)
    scalar_values = _validate_runtime_scalars(call.scale, call.lower_bound, call.rms_norm_eps)
    index_tensors = (('conv_state_indices', call.conv_indices), ('conv_num_accepted_tokens', call.conv_accepted))
    _validate_replay_indices(call.hidden_states.device, batch_size, index_tensors)
    launch_cores = _device_block_num_Generic(call.hidden_states)
    return (shape, (*scalar_values, launch_cores))

def _device_block_num_Generic(ref):
    if ref.device.type != 'npu':
        raise ValueError('mega_recurrent_kda_replayssm_mc2_generic requires an NPU tensor')
    hardware = torch.npu.get_device_properties(ref.device)
    info = cannbotdsl.get_platform_info(stream=torch.npu.current_stream(ref.device))
    cube = min(int(hardware.cube_core_num), int(info.cube_core_num))
    vector = min(int(hardware.vector_core_num), int(info.vector_core_num))
    available = tuple((core for core in VALID_CORES if core <= cube and 2 * core <= vector))
    if not available:
        raise ValueError('requires at least 8 AIC and 16 AIV cores in the current stream')
    return max(available)

@jit
def _mc2_mb8_publish(flags, chunk):
    cube_sync_block_arrive(PIPE.FIXPIPE, 14, mode=0)
    cube_sync_block_wait(PIPE.S, 14, mode=0)
    if get_block_idx() == 0:
        cube_store_bypass(flags.ptr((chunk, 0)), 1)

class _ProjectionOperations_TP4MB8:
    """Projection operations shared by stages with independent buffer layouts."""
    projection_fp32: object

    @jit
    def matmul_hidden(self, hidden_gm: Tensor, weight_gm: Tensor, output_tile, k_tiles):
        """Compute ``hidden @ weight.T`` from model-layout ``[out,in]``."""
        accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
        if const_expr(self.tile_width == BETA_TILE):
            beta_l1 = Buffer(MemLoc.L1, weight_gm.dtype, make_layout((BETA_TILE, HIDDEN_SIZE)), data_format='nz').reinterpret(layout=weight_gm.layout, data_format='nz', physical_layout=weight_gm.physical_layout)
            mem_copy(beta_l1, weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (self.row_capacity, PROJECTION_KC), (0, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            if const_expr(self.tile_width == BETA_TILE):
                self._accumulate_panel(accumulator, a_l1_slot, beta_l1, kc_idx * (PROJECTION_KC // PROJECTION_KS), kc_idx == 0)
            else:
                b_l1_slot = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
                mem_copy(b_l1_slot, tile_slice(weight_gm, (self.tile_width, PROJECTION_KC), (output_tile, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                self._accumulate_panel(accumulator, a_l1_slot, b_l1_slot, 0, kc_idx == 0)

    @jit
    def _accumulate_panel(self, accumulator, a_l1_slot, b_l1_slot, first_k, init):
        for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
            l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            mem_copy(l0a_slot, tile_slice(a_l1_slot, (self.row_capacity, PROJECTION_KS), (0, ks_idx)))
            mem_copy(l0b_slot, tile_slice(b_l1_slot, (self.tile_width, PROJECTION_KS), (0, first_k + ks_idx)))
            matmul(accumulator, l0a_slot, l0b_slot, init=init and ks_idx == 0)

    @jit
    def matmul_resident(self, resident_l1, weight_l1):
        """Compute one K=128 projection from a resident BF16 L1 tile."""
        accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
        for ks_idx in range(TILE // PROJECTION_KS):
            l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
            mem_copy(l0a_slot, tile_slice(resident_l1, (self.row_capacity, PROJECTION_KS), (0, ks_idx)))
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            mem_copy(l0b_slot, tile_slice(weight_l1, (self.tile_width, PROJECTION_KS), (0, ks_idx)))
            matmul(accumulator, l0a_slot, l0b_slot, init=ks_idx == 0)

    @jit
    def acquire_result(self):
        """Send L0C to both paired AIVs and hold the FP32 half tile."""
        mem_copy(self.projection_half, self.l0c.next_read().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format).partition(dim=0))
        self.projection_fp32 = self.projection_half

    @jit
    def cast_result(self):
        """Send L0C to both paired AIVs and cast each AIV half."""
        self.acquire_result()
        with vf(mode='simd'):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(self.row_block * self.tile_width // VL):
                offset = segment * VL
                projected = vload(self.projection_fp32, offset)
                projected_bf16 = vcast(projected, dtypes.bfloat16, mask=full)
                vstore_pack(self.projection_bf16, offset, projected_bf16, full, pack_mode=PackMode.B32_TO_B16)
        vec_sync_all()

    @jit
    def project(self, hidden_gm: Tensor, weight_gm: Tensor, n_idx, k_tiles):
        """Compute one output tile and cast its AIV half."""
        self.matmul_hidden(hidden_gm, weight_gm, n_idx, k_tiles)
        self.cast_result()

    @jit
    def project_to_gm(self, hidden_gm, weight_gm, workspace_tile, n_idx, k_tiles):
        """Round a complete projection to BF16 in Fixpipe without an AIV cast."""
        self.matmul_hidden(hidden_gm, weight_gm, n_idx, k_tiles)
        self.publish_result(workspace_tile)

    @jit
    def publish_result(self, workspace_tile):
        mem_copy(workspace_tile[0:self.row_count, 0:self.tile_width], self.l0c.next_read().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format))

    def publish(self, workspace_tile, subblock_idx):
        out_half = tile_slice(workspace_tile, make_tiler((self.row_block, self.tile_width), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, self.projection_bf16)

    def publish_source(self, workspace_tile, source, subblock_idx):
        out_half = tile_slice(workspace_tile, make_tiler((self.row_block, self.tile_width), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)

class ProjectionStage_TP4MB8(_ProjectionOperations_TP4MB8):
    """Cube projection over all BSH rows and paired-AIV publication."""

    def __init__(self, row_count: int=TILE, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0, tile_width: int=TILE, row_capacity: int=128):
        self.row_count = row_count
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((self.row_count, PROJECTION_KC))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity, PROJECTION_KC)), depth=2, data_format='nz')
        if self.tile_width != BETA_TILE:
            self._mc2_b_l1_layout = make_layout((self.tile_width, PROJECTION_KC))
            self._mc2_b_l1_format = 'nz'
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((self.row_count, PROJECTION_KS))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity, PROJECTION_KS)), depth=2, data_format='nz')
        self._mc2_l0b_layout = make_layout((self.tile_width, PROJECTION_KS))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, PROJECTION_KS)), depth=2, data_format='nz')
        self._mc2_l0c_layout = make_layout((self.row_count, self.tile_width))
        self._mc2_l0c_format = 'nz'
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity, self.tile_width)), depth=2, data_format='nz')
        self.projection_half = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.row_capacity // 2, self.tile_width)), depth=1, data_format='nd').next_write().reinterpret(layout=make_layout((self.row_block, self.tile_width)), data_format='nd')
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((self.row_capacity // 2, self.tile_width)), data_format='nd').reinterpret(layout=make_layout((self.row_block, self.tile_width)), data_format='nd')
        self.projection_fp32: object

class _ResidentN384ProjectionStage_TP4MB8:
    """M128xN384 projection that reuses each hidden panel for three outputs."""

    def __init__(self, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((TILE, PROJECTION_KC))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_b_l1_layout = make_layout((3 * TILE, PROJECTION_KC))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((TILE, PROJECTION_KS))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2, data_format='nz')
        self._mc2_l0b_layout = make_layout((TILE, PROJECTION_KS))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.projection_half0 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((TILE // 2, TILE)), depth=1, data_format='nd').next_write()
        self.projection_half1 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((TILE // 2, TILE)), depth=1, data_format='nd').next_write()
        self.projection_half2 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((TILE // 2, TILE)), depth=1, data_format='nd').next_write()
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((TILE // 2, TILE)), data_format='nd')
        self.projection_fp32: object

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (TILE, PROJECTION_KC), (m_group, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
            mem_copy(b_l1_slot, tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                mem_copy(l0a_slot, tile_slice(a_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx)))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b_slot, tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx)))
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b_slot, tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx)))
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b_slot, tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx)))
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.projection_half0

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.projection_half1

    @jit
    def acquire_result2(self):
        self.projection_fp32 = self.projection_half2

    @jit
    def cast_result(self):
        with vf(mode='simd'):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(TILE // 2 * TILE // VL):
                offset = segment * VL
                value = vcast(vload(self.projection_fp32, offset), dtypes.bfloat16, mask=full)
                vstore_pack(self.projection_bf16, offset, value, full, pack_mode=PackMode.B32_TO_B16)

    @staticmethod
    def publish(workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, (TILE, TILE), (m_group, output_head))
        out_half = tile_slice(whole_tile, make_tiler((TILE // 2, TILE), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)

class GateDecayProjectionStage_TP4MB8:
    """Share one hidden K128 walk across gate heads 3..5 and decay Fa."""

    def __init__(self, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((TILE, TILE))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2, data_format='nz')
        self._mc2_g_l1_layout = make_layout((3 * TILE, TILE))
        self._mc2_g_l1_format = 'nz'
        self.g_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, TILE)), depth=2, data_format='nz')
        self._mc2_fa_weight_l1_layout = make_layout((TILE, TILE))
        self._mc2_fa_weight_l1_format = 'nz'
        self.fa_weight_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((TILE, TILE))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2, data_format='nz')
        self._mc2_l0b_layout = make_layout((TILE, TILE))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.l0c_fa = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.fa_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
        self.fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()

    @jit
    def matmul_hidden3_fa(self, hidden_gm, gate_weight_gm, fa_weight_gm, m_group, k_tiles):
        for k_idx in range(k_tiles):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (TILE, TILE), (m_group, k_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            g_l1_slot = self.g_l1.next_write().reinterpret(layout=self._mc2_g_l1_layout, data_format=self._mc2_g_l1_format)
            mem_copy(g_l1_slot, tile_slice(gate_weight_gm, (3 * TILE, TILE), (1, k_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            fa_weight_l1_slot = self.fa_weight_l1.next_write().reinterpret(layout=self._mc2_fa_weight_l1_layout, data_format=self._mc2_fa_weight_l1_format)
            mem_copy(fa_weight_l1_slot, tile_slice(fa_weight_gm, (TILE, TILE), (0, k_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
            mem_copy(l0a_slot, a_l1_slot)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            mem_copy(l0b_slot, tile_slice(g_l1_slot, (TILE, TILE), (0, 0)))
            matmul(self.l0c0, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            mem_copy(l0b_slot, tile_slice(g_l1_slot, (TILE, TILE), (1, 0)))
            matmul(self.l0c1, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            mem_copy(l0b_slot, tile_slice(g_l1_slot, (TILE, TILE), (2, 0)))
            matmul(self.l0c2, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            mem_copy(l0b_slot, fa_weight_l1_slot)
            matmul(self.l0c_fa, l0a_slot, l0b_slot, init=k_idx == 0)

    @jit
    def _publish_l0c(self, workspace_gm, source_l0c, m_group, output_head, subblock_idx):
        whole_tile = tile_slice(workspace_gm, (TILE, TILE), (m_group, output_head))
        mem_copy(whole_tile, source_l0c)

    @jit
    def publish_gate(self, output_gate_workspace_gm, m_group, subblock_idx):
        self._publish_l0c(output_gate_workspace_gm, self.l0c0, m_group, 3, subblock_idx)
        self._publish_l0c(output_gate_workspace_gm, self.l0c1, m_group, 4, subblock_idx)
        self._publish_l0c(output_gate_workspace_gm, self.l0c2, m_group, 5, subblock_idx)

    @jit
    def project_fb(self, decay_workspace_gm, fb_weight_gm, m_group, subblock_idx):
        mem_copy(self.fa_l1, self.l0c_fa)
        for output_head in range(6):
            mem_copy(self.fb_l1, tile_slice(fb_weight_gm, (TILE, TILE), (output_head, 0)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
            mem_copy(l0a_slot, self.fa_l1)
            l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
            mem_copy(l0b_slot, self.fb_l1)
            matmul(self.l0c_fa, l0a_slot, l0b_slot, init=True)
            self._publish_l0c(decay_workspace_gm, self.l0c_fa, m_group, output_head, subblock_idx)

class LowRankDecayStage_TP4MB8:
    """Keep ``f_a`` in L1 and execute six dependent ``f_b`` tiles."""

    def __init__(self, projection_stage: ProjectionStage_TP4MB8, num_heads: int):
        self.projection_stage = projection_stage
        self.num_heads = int(num_heads)
        self.fa_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.projection_stage.row_capacity, TILE)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.projection_stage.row_count, TILE)), data_format='nz')
        self.fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()

    @jit
    def project(self, decay_workspace_gm: Tensor, hidden_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, k_tiles, subblock_idx):
        """Compute ``f_b(f_a(hidden))`` without a GM intermediate."""
        self.projection_stage.matmul_hidden(hidden_gm, fa_weight_gm, 0, k_tiles)
        fa_result = self.projection_stage.l0c.next_read().reinterpret(layout=self.projection_stage._mc2_l0c_layout, data_format=self.projection_stage._mc2_l0c_format)
        mem_copy(self.fa_l1, fa_result)
        for output_head in range(self.num_heads):
            mem_copy(self.fb_l1, tile_slice(fb_weight_gm, (TILE, TILE), (output_head, 0)), options=copy_options(l2_cache_ctl=self.projection_stage.weight_l2_cache_ctl))
            self.projection_stage.matmul_resident(self.fa_l1, self.fb_l1)
            self.projection_stage.publish_result(tile_slice(decay_workspace_gm, (self.projection_stage.row_capacity, TILE), (0, output_head)))
            vec_sync_all()

class ConvSiluStage_TP4MB8:
    """K=4 depthwise causal Conv1D and SiLU in the same AIV pipeline."""

    def __init__(self, seq_len: int, row_block: int, row_capacity: int=64):
        self.seq_len = seq_len
        self.row_block = row_block
        self.window = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL, TILE)), data_format='nd')
        self.weight = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * CONV_KERNEL, TILE)), data_format='nd')
        self.output_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((row_capacity, TILE)), data_format='nd').reinterpret(layout=make_layout((self.row_block, TILE)), data_format='nd')
        self.raw_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((row_capacity, TILE)), data_format='nd').reinterpret(layout=make_layout((self.row_block, TILE)), data_format='nd')
        self.weight_ch = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL, TILE)), depth=1, data_format='nd').next_write()

    @jit
    def install_history(self, history_ub):
        mem_copy(tile_slice(self.window, (3, TILE), (0, 0)), history_ub)
        vec_sync_all()

    @jit
    def load_weight(self, weight_gm):
        mem_copy(self.weight_ch, weight_gm)
        mem_copy(tile_slice(self.weight, (CONV_KERNEL, TILE), (0, 0)), self.weight_ch)
        vec_sync_all()

    @jit
    def convolve_sequence(self, local_batch: int, raw_projection, weight_ub):
        with vf(mode='simd'):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(TILE // VL):
                off = segment * VL
                x0_bf16 = vload_unpack(self.window, off, unpack_mode=UnpackMode.B16_TO_B32)
                x0 = vcast(x0_bf16, dtypes.float32, mask=full)
                x1_bf16 = vload_unpack(self.window, TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                x1 = vcast(x1_bf16, dtypes.float32, mask=full)
                x2_bf16 = vload_unpack(self.window, 2 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                x2 = vcast(x2_bf16, dtypes.float32, mask=full)
                w0_bf16 = vload_unpack(weight_ub, off, unpack_mode=UnpackMode.B16_TO_B32)
                w0 = vcast(w0_bf16, dtypes.float32, mask=full)
                w1_bf16 = vload_unpack(weight_ub, TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                w1 = vcast(w1_bf16, dtypes.float32, mask=full)
                w2_bf16 = vload_unpack(weight_ub, 2 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                w2 = vcast(w2_bf16, dtypes.float32, mask=full)
                w3_bf16 = vload_unpack(weight_ub, 3 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                w3 = vcast(w3_bf16, dtypes.float32, mask=full)
                for token in range(self.seq_len):
                    local_row = local_batch * self.seq_len + token
                    raw_offset = local_row * TILE
                    x3 = vload(raw_projection, raw_offset + off)
                    x3_bf16 = vcast(x3, dtypes.bfloat16, mask=full)
                    product1 = vmul(x1, w1, mask=full)
                    product01 = vmadd(x0, w0, product1, mask=full)
                    product3 = vmul(x3, w3, mask=full)
                    product23 = vmadd(x2, w2, product3, mask=full)
                    acc = vadd(product01, product23, mask=full)
                    negative_acc = vneg(acc, mask=full)
                    exp_value = vexp(negative_acc, mask=full)
                    denominator = vadds(exp_value, 1.0, mask=full)
                    activated = vdiv(acc, denominator, mask=full)
                    activated_bf16 = vcast(activated, dtypes.bfloat16, mask=full)
                    output_offset = raw_offset + off
                    vstore_pack(self.output_bf16, output_offset, activated_bf16, full, pack_mode=PackMode.B32_TO_B16)
                    vstore_pack(self.raw_bf16, output_offset, x3_bf16, full, pack_mode=PackMode.B32_TO_B16)
                    x0 = x1
                    x1 = x2
                    x2 = vcast(x3_bf16, dtypes.float32, mask=full)
                final_x0 = vcast(x0, dtypes.bfloat16, mask=full)
                final_x1 = vcast(x1, dtypes.bfloat16, mask=full)
                final_x2 = vcast(x2, dtypes.bfloat16, mask=full)
                vstore_pack(self.window, off, final_x0, full, pack_mode=PackMode.B32_TO_B16)
                vstore_pack(self.window, TILE + off, final_x1, full, pack_mode=PackMode.B32_TO_B16)
                vstore_pack(self.window, 2 * TILE + off, final_x2, full, pack_mode=PackMode.B32_TO_B16)
            vmem_bar('vst_vld')

    @jit
    def zero_sequence(self, local_batch: int):
        with vf(mode='simd'):
            full_bf16, _ = update_mask(TILE, elem_bits=16)
            zero = vdups(0.0, dtypes.bfloat16, mask=full_bf16)
            for token in range(self.seq_len):
                local_row = local_batch * self.seq_len + token
                vstore(self.output_bf16, local_row * TILE, zero, full_bf16)
            vmem_bar('vst_vld')

@jit
def _recurrent_item_index_TP4MB8(item, batch_size: int, num_heads: int, nb_group_batch: int):
    """Order heads before batches within each complete OProj publication block.

    The last block uses its actual batch count, so no padded task can read or
    overwrite another request's state. Publication counters remain task ordinals.
    """
    group_tasks = nb_group_batch * num_heads
    group_start = item // group_tasks * nb_group_batch
    group_batch = batch_size - group_start
    if group_batch > nb_group_batch:
        group_batch = nb_group_batch
    offset = item % group_tasks
    batch = group_start + offset % group_batch
    head = offset // group_batch
    natural_batch = batch // 4 % 4 * 8 + batch // 16 * 4 + batch % 4
    return natural_batch * num_heads + head

@jit
def prefetch_recurrent_item_TP4MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, item, batch_size: int, seq_len: int, num_heads: int, row_block: int, nb_group_batch: int=1):
    """Issue token-0 inputs for one complete batch/head item."""
    batch_index, value_head = idx2crd(_recurrent_item_index_TP4MB8(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
    base = batch_index * seq_len
    recurrent_stage.prefetch_inputs(tile_slice(k_workspace_gm, (1, TILE), (base, value_head)), tile_slice(q_workspace_gm, (1, TILE), (base, value_head)), tile_slice(decay_workspace_gm, (1, TILE), (base, value_head)), tile_slice(v_workspace_gm, (1, row_block), (base, value_head)), tile_slice(beta_workspace_gm, (1, 1), (base, value_head)))
    output_gate_stage.issue_gate(tile_slice(output_gate_workspace_gm, (1, row_block), (base, value_head)))

@jit
def prefetch_recurrent_state_TP4MB8(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, item, batch_size: int, seq_len: int, num_heads: int, row_block: int, nb_group_batch: int=1):
    """Read the immutable checkpoint for one batch/head item."""
    batch_index, value_head = idx2crd(_recurrent_item_index_TP4MB8(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
    recurrent_stage.load_state(tile_slice(initial_state_gm[batch_index, value_head, None, None], (row_block, TILE), (0, 0)))

@jit
def run_recurrent_wave_TP4MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, item_start, item_end, batch_size: int, seq_len: int, num_heads: int, row_block: int, scale_value: float, lower_bound: float, rms_norm_eps: float, defer_final_snapshot: bool=False, first_inputs_prefetched: bool=False, first_state_prefetched: bool=False, next_item_stride: int=0, nb_group_batch: int=1):
    """Run NB tasks and carry the same order into token/state prefetch."""
    for item in range(item_start, item_end):
        batch_index, value_head = idx2crd(_recurrent_item_index_TP4MB8(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
        base = batch_index * seq_len
        if not const_expr(first_inputs_prefetched):
            prefetch_recurrent_item_TP4MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)
        if not const_expr(first_state_prefetched):
            recurrent_stage.load_state(tile_slice(initial_state_gm[batch_index, value_head, None, None], (row_block, TILE), (0, 0)))
        for token in range(seq_len):
            recurrent_stage.normalize_qk(scale_value)
            recurrent_stage.publish_replay_k(tile_slice(replay_k_gm[batch_index, token, None, None], (1, TILE), (value_head, 0)))
            recurrent_stage.activate_g_beta(lower_bound, value_head)
            recurrent_stage.publish_replay_decay(tile_slice(replay_decay_gm[batch_index, token, None, None], (1, TILE), (value_head, 0)))
            if token + 1 < seq_len:
                next_row = base + token + 1
                recurrent_stage.prefetch_inputs(tile_slice(k_workspace_gm, (1, TILE), (next_row, value_head)), tile_slice(q_workspace_gm, (1, TILE), (next_row, value_head)), tile_slice(decay_workspace_gm, (1, TILE), (next_row, value_head)), tile_slice(v_workspace_gm, (1, row_block), (next_row, value_head)), tile_slice(beta_workspace_gm, (1, 1), (next_row, value_head)))
                output_gate_stage.issue_gate(tile_slice(output_gate_workspace_gm, (1, row_block), (next_row, value_head)))
            recurrent_stage.compute_delta()
            recurrent_stage.publish_replay_u(tile_slice(replay_u_gm[batch_index, token, None, None], (1, row_block), (value_head, 0)))
            recurrent_stage.update_state()
            output_gate_stage.apply_and_store(tile_slice(q_workspace_gm, (1, row_block), (base + token, value_head)), rms_norm_eps, recurrent_stage.out)
            if next_item_stride > 0:
                if token + 1 == seq_len:
                    next_item = item + next_item_stride
                    if next_item < batch_size * num_heads:
                        prefetch_recurrent_item_TP4MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, next_item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)
                        prefetch_recurrent_state_TP4MB8(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, next_item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)

class _TiledOutputProjectionStage_TP4MB8:
    """Shared output projection with compile-time tile mapping and buffer sizes."""

    def __init__(self, tile_width: int=128, row_count: int=TILE, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0, store_l2_cache_ctl: int=0, tiles_per_core: int=2, *, kc: int=OPROJ_KC, resident_input: bool=False, resident_weight: bool=False, tile_stride: int=1, l0c_depth: int=1, row_capacity: int=64):
        self.tiles_per_core = int(tiles_per_core)
        self.tile_width = int(tile_width)
        self.row_count = row_count
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.store_l2_cache_ctl = int(store_l2_cache_ctl)
        self.kc = int(kc)
        self.resident_input = resident_input
        self.resident_weight = resident_weight
        self.tile_stride = int(tile_stride)
        self.row_capacity = int(row_capacity)
        self.ks = OPROJ_KS
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.resident_weight_rows, 6 * TILE)), data_format='nz')
        else:
            self._mc2_b_l1_layout = make_layout((self.tile_width, self.kc))
            self._mc2_b_l1_format = 'nz'
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, self.kc)), depth=2, data_format='nz')
        self._mc2_a_l1_layout = make_layout((self.row_count, 768 if self.resident_input else self.kc))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity, 768 if self.resident_input else self.kc)), depth=1 if self.resident_input else 2, data_format='nz')
        self._mc2_l0a_layout = make_layout((self.row_count, self.ks))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity, self.ks)), depth=2, data_format='nz')
        self._mc2_l0b_layout = make_layout((self.tile_width, self.ks))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, self.ks)), depth=2, data_format='nz')
        self._mc2_l0c_layout = make_layout((self.row_count, self.tile_width))
        self._mc2_l0c_format = 'nz'
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity, self.tile_width)), depth=l0c_depth, data_format='nz')

    @jit
    def prefetch_weight(self, weight_gm: Tensor):
        """Keep this AIC's complete output-width-by-K768 Weight-NZ shard in L1."""
        if const_expr(self.resident_weight):
            resident_shards = ceil_div(weight_gm.shape[0], self.resident_weight_rows)
            if get_block_idx() < resident_shards:
                mem_copy(self.b_l1, tile_slice(weight_gm, (self.resident_weight_rows, 6 * TILE), (get_block_idx(), 0)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def project(self, out_gm: Tensor, gated_workspace_gm: Tensor, weight_gm: Tensor, k_tiles: int, row_tile: int):
        """Compute each AIC's assigned output tiles."""
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        wave_end = wave_start + self.row_count
        gated_wave = gated_workspace_gm[wave_start:wave_end, None]
        out_wave = out_gm[wave_start:wave_end, None]
        if const_expr(self.resident_input):
            resident_a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
            mem_copy(resident_a, tile_slice(gated_wave, (self.row_capacity, 768), (0, 0)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
        first_tile = get_block_idx() * self.tiles_per_core
        for local_tile in range(self.tiles_per_core):
            if const_expr(self.resident_input):
                output_tile = get_block_idx() * self.tiles_per_core + local_tile
            elif const_expr(self.tile_stride != 1):
                output_tile = get_block_idx() + local_tile * self.tile_stride
            else:
                output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
                for kc_idx in range(k_tiles * TILE // self.kc):
                    if const_expr(self.resident_input):
                        a_panel = tile_slice(resident_a, (self.row_capacity, self.kc), (0, kc_idx))
                    else:
                        a_panel = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
                        mem_copy(a_panel, tile_slice(gated_wave, (self.row_capacity, self.kc), (0, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                    if const_expr(self.resident_weight):
                        b_panel = tile_slice(self.b_l1, (self.tile_width, self.kc), (local_tile, kc_idx))
                    else:
                        b_panel = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
                        mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                        mem_copy(l0a_slot, tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks_idx)))
                        l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                        mem_copy(l0b_slot, tile_slice(b_panel, (self.tile_width, self.ks), (0, ks_idx)))
                        matmul(accumulator, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator, options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))

class BetaZSharedStage_TP4MB8:
    """Share one hidden KC load between the last gate head and Beta."""

    def __init__(self, rows, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.rows = rows
        self.half = rows // 2
        self._mc2_a_layout = make_layout((rows, 256))
        self._mc2_a_format = 'nz'
        self.a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 256)), depth=2, data_format='nz')
        self._mc2_z_layout = make_layout((128, 256))
        self._mc2_z_format = 'nz'
        self.z = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 256)), depth=2, data_format='nz')
        self._mc2_la_layout = make_layout((rows, 128))
        self._mc2_la_format = 'nz'
        self.la = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((128, 128)), depth=2, data_format='nz')
        self.lz = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write()
        self._mc2_lb_layout = make_layout((16, 128))
        self._mc2_lb_format = 'nz'
        self.lb = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((16, 128)), depth=2, data_format='nz')
        self.cz = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((rows, 128)), data_format='nz')
        self.cb = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, 16)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((rows, 16)), data_format='nz')

    @jit
    def project(self, hidden_gm, z_weight_gm, beta_weight_gm, z_gm, beta_gm, subblock):
        beta_l1 = Buffer(MemLoc.L1, beta_weight_gm.dtype, make_layout((BETA_TILE, HIDDEN_SIZE)), data_format='nz').reinterpret(layout=beta_weight_gm.layout, data_format='nz', physical_layout=beta_weight_gm.physical_layout)
        mem_copy(beta_l1, beta_weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc in range(HIDDEN_SIZE // PROJECTION_KC):
            a_slot = self.a.next_write().reinterpret(layout=self._mc2_a_layout, data_format=self._mc2_a_format)
            mem_copy(a_slot, tile_slice(hidden_gm, (128, 256), (0, kc)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            z_slot = self.z.next_write().reinterpret(layout=self._mc2_z_layout, data_format=self._mc2_z_format)
            mem_copy(z_slot, tile_slice(z_weight_gm, (128, 256), (5, kc)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks in range(2):
                la_slot = self.la.next_write().reinterpret(layout=self._mc2_la_layout, data_format=self._mc2_la_format)
                mem_copy(la_slot, tile_slice(a_slot, (128, 128), (0, ks)))
                mem_copy(self.lz, tile_slice(z_slot, (128, 128), (0, ks)))
                matmul(self.cz, la_slot, self.lz, init=kc == 0 and ks == 0)
                lb_slot = self.lb.next_write().reinterpret(layout=self._mc2_lb_layout, data_format=self._mc2_lb_format)
                mem_copy(lb_slot, tile_slice(beta_l1, (16, 128), (0, kc * 2 + ks)))
                matmul(self.cb, la_slot, lb_slot, init=kc == 0 and ks == 0)
        mem_copy(z_gm[0:self.rows, None], self.cz)
        mem_copy(beta_gm[0:self.rows, None], self.cb)
        cube_sync_all()

class _GridSchedule_TP4MB8:
    """Compile-time branch configuration with one shared KDA wave schedule."""

    def __init__(self, block_num: int, hidden_size: int, num_heads: int):
        self.state_store_l2_cache_ctl = 0
        self.block_num = block_num
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.projection_groups = 8
        self.batch_tile = BATCH_TILE
        self.qkv_block_count = 3 * num_heads
        self.output_gate_block_count = num_heads
        self.beta_block = self.qkv_block_count + num_heads
        self.low_rank_block = self.beta_block + 1
        self.recurrent_wave_count = 2
        self.output_tiles_per_core = {8: 7, 16: 2, 24: 2, 28: 1, 32: 1}[block_num]
        self.output_tile_width = {8: 128, 16: 256, 24: 256, 28: 256, 32: 256}[block_num]
        activation_channel_bytes = 2 * 64 * OPROJ_KC * 2
        self.output_weight_resident = self.output_tile_width * self.output_tiles_per_core * num_heads * TILE * 2 + activation_channel_bytes <= cannbotdsl.get_mem_size('l1')
        self.projection_input_l2_cache_ctl = 0
        self.projection_weight_l2_cache_ctl = 4
        self.output_input_l2_cache_ctl = 0
        self.output_weight_l2_cache_ctl = 0
        self.output_store_l2_cache_ctl = 0
        self.batch_groups: object
        self.seq_len: object
        self.row_count: object
        self.projection_row_block: object
        self.recurrent_wave_rows: object

    @jit
    def _run_qkvg_task(self, projection_stage: ProjectionStage_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, hidden_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, qkv_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind, projection_head, batch_start, batch_count, subblock_idx, k_tiles):
        """Run one complete QKV+Conv or gate projection task."""
        if projection_kind == 0:
            projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, projection_head, k_tiles)
            batches_per_subblock = batch_count // 2
            selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)), data_format='nd')
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    projection = candidate_head // self.num_heads
                    value_head = candidate_head - projection * self.num_heads
                    conv_stage.load_weight(tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                        history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                        if cache_index != 0:
                            state_view = conv_state_gm[cache_index, None, None]
                            for history_row in range(CONV_KERNEL - 1):
                                mem_copy(tile_slice(selected_history, (1, TILE), (local_batch * (CONV_KERNEL - 1) + history_row, 0)), tile_slice(state_view, (1, TILE), (history_offset + history_row, candidate_head)))
            projection_stage.acquire_result()
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index == 0:
                            conv_stage.zero_sequence(local_batch)
                        else:
                            history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                            conv_stage.install_history(history_view)
                            state_view = conv_state_gm[cache_index, None, None]
                            for cache_row in range(2):
                                mem_copy(tile_slice(state_view, (1, TILE), (cache_row, candidate_head)), tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                            conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index != 0:
                            state_view = conv_state_gm[cache_index, None, None]
                            for cache_token in range(self.seq_len):
                                mem_copy(tile_slice(state_view, (1, TILE), (cache_token + 2, candidate_head)), tile_slice(conv_stage.raw_bf16, (1, TILE), (local_batch * self.seq_len + cache_token, 0)))
            vec_sync_all()
            if projection_head < self.num_heads:
                projection_stage.publish_source(tile_slice(q_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)), conv_stage.output_bf16, subblock_idx)
            elif projection_head < 2 * self.num_heads:
                projection_stage.publish_source(tile_slice(k_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head - self.num_heads)), conv_stage.output_bf16, subblock_idx)
            else:
                projection_stage.publish_source(tile_slice(v_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head - 2 * self.num_heads)), conv_stage.output_bf16, subblock_idx)
        else:
            projection_stage.project(hidden_gm, output_gate_weight_gm, projection_head, k_tiles)
            projection_stage.publish(tile_slice(output_gate_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)), subblock_idx)
        vec_sync_all()

    @jit
    def _run_frontend_main_task(self, projection_stage: ProjectionStage_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, low_rank_stage: LowRankDecayStage_TP4MB8, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind, projection_head, batch_start, batch_count, subblock_idx, k_tiles):
        rows = projection_stage.row_capacity
        row_tile = batch_start // batch_count
        hidden_tile = make_tiler((rows, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((rows, self.num_heads * TILE), alignment=(16, 16))
        if projection_kind < 2:
            self._run_qkvg_task(projection_stage, conv_stage, tile_slice(hidden_gm, hidden_tile, (row_tile, 0)), tile_slice(q_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(k_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(v_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(output_gate_workspace_gm, qkv_tile, (row_tile, 0)), qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind, projection_head, batch_start, batch_count, subblock_idx, k_tiles)
        else:
            low_rank_stage.project(tile_slice(decay_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(hidden_gm, hidden_tile, (row_tile, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _prefetch_n384_panel(self, conv_stage: ConvSiluStage_TP4MB8, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index != 0:
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _consume_n384_panel(self, projection_stage: _ResidentN384ProjectionStage_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                if cache_index == 0:
                    conv_stage.zero_sequence(local_batch)
                else:
                    history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                    conv_stage.install_history(history_view)
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)), tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                    conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    mem_copy(tile_slice(state_view[None, 2:2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)), tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

    @jit
    def _consume_n384_triplet(self, projection_stage: _ResidentN384ProjectionStage_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx):
        history0 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (0, 0))
        history1 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (1, 0))
        history2 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (2, 0))
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(conv_stage, history0, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 0)
        self._prefetch_n384_panel(conv_stage, history1, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 1)
        self._prefetch_n384_panel(conv_stage, history2, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 2)
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(projection_stage, conv_stage, history0, weight0, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 0)
        projection_stage.acquire_result1()
        self._consume_n384_panel(projection_stage, conv_stage, history1, weight1, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 1)
        projection_stage.acquire_result2()
        self._consume_n384_panel(projection_stage, conv_stage, history2, weight2, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 2)

    @jit
    def _frontend_adaptive_n384(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        """Balance every group's eight M128xN384 tasks across the launch grid."""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        task_count = self.batch_groups * self.projection_groups
        batches_per_subblock = BATCH_TILE // 2
        for task_idx in range(block_idx, task_count, block_num):
            n_macro = task_idx // self.batch_groups
            m_group = task_idx - n_macro * self.batch_groups
            batch_base = m_group * BATCH_TILE + subblock_idx * batches_per_subblock
            onchip_rewind(reset_sync_id=True)
            if n_macro == 7 and task_count <= block_num:
                projection_stage = GateDecayProjectionStage_TP4MB8(self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                projection_stage.matmul_hidden3_fa(hidden_gm, output_gate_weight_gm, fa_weight_gm, m_group, k_tiles)
                projection_stage.publish_gate(output_gate_workspace_gm, m_group, subblock_idx)
                projection_stage.project_fb(decay_workspace_gm, fb_weight_gm, m_group, subblock_idx)
            else:
                projection_stage = _ResidentN384ProjectionStage_TP4MB8(self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                conv_stage = ConvSiluStage_TP4MB8(self.seq_len, TILE // 2)
                selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * batches_per_subblock * (CONV_KERNEL - 1), TILE)), data_format='nd')
                if n_macro < 6:
                    projection_stage.matmul_hidden3(hidden_gm, qkv_weight_gm, m_group, n_macro, k_tiles)
                else:
                    projection_stage.matmul_hidden3(hidden_gm, output_gate_weight_gm, m_group, n_macro - 6, k_tiles)
                self._consume_n384_triplet(projection_stage, conv_stage, selected_history, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx)

    @jit
    def _frontend_adaptive_auxiliary(self, decay_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor):
        """Place Beta and multi-wave decay tasks on the lightest AICs."""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        task_count = self.batch_groups * 8
        extra_task_cores = task_count % block_num
        aux_start = block_num - 8 if extra_task_cores == 0 else extra_task_cores
        aux_slot = (block_idx - aux_start + block_num) % block_num
        auxiliary_count = self.batch_groups if task_count <= block_num else 2 * self.batch_groups
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        for auxiliary_idx in range(aux_slot, auxiliary_count, block_num):
            onchip_rewind(reset_sync_id=True)
            if auxiliary_idx < self.batch_groups:
                m_group = auxiliary_idx
                beta_stage = ProjectionStage_TP4MB8(row_count=TILE, row_capacity=TILE, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
                beta_stage.project_to_gm(tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)), beta_weight_gm, tile_slice(beta_workspace_gm, (TILE, BETA_TILE), (m_group, 0)), 0, k_tiles)
                vec_sync_all()
            else:
                m_group = auxiliary_idx - self.batch_groups
                projection_stage = ProjectionStage_TP4MB8(row_count=TILE, row_capacity=TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
                low_rank_stage = LowRankDecayStage_TP4MB8(projection_stage, self.num_heads)
                low_rank_stage.project(tile_slice(decay_workspace_gm, (TILE, self.num_heads * TILE), (m_group, 0)), tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _frontend_tail(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        """Exact host-model task order; cores progress without a grid barrier."""
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        groups = replay_decay_gm.shape[0] // 16
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        frontend_weight_l2_cache_ctl = 1
        full_qkv_count = 32 if groups == 2 else groups * 18
        full_gate_count = 0 if groups == 2 else 7 if groups == 3 else 20
        full_stage = ProjectionStage_TP4MB8(row_count=128, row_capacity=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
        full_conv = ConvSiluStage_TP4MB8(8, 64, row_capacity=64)
        full_decay = LowRankDecayStage_TP4MB8(full_stage, self.num_heads)
        for local_round in range(groups - 1):
            ordinal = local_round * 32 + block_idx
            projection_kind = 0
            logical = ordinal
            if ordinal >= full_qkv_count:
                projection_kind = 1
                logical = ordinal - full_qkv_count
                if logical >= full_gate_count:
                    projection_kind = 2
                    logical = logical - full_gate_count
            projection_head = logical // groups
            group = logical % groups
            self._run_frontend_main_task(full_stage, full_conv, full_decay, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind, projection_head, group * 16, 16, subblock_idx, k_tiles)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        if groups == 2 or (groups == 3 and block_idx < 12):
            half_stage = ProjectionStage_TP4MB8(row_count=64, row_capacity=64, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            half_conv = ConvSiluStage_TP4MB8(8, 32, row_capacity=32)
            half_decay = LowRankDecayStage_TP4MB8(half_stage, self.num_heads)
            projection_kind = 1
            logical = block_idx // 2 + 7
            if groups == 2:
                if block_idx < 8:
                    projection_kind = 0
                    logical = block_idx // 2 + 32
                elif block_idx < 28:
                    logical = (block_idx - 8) // 2
                else:
                    projection_kind = 2
                    logical = (block_idx - 28) // 2
            projection_head = logical // groups
            group = logical % groups
            batch_start = group * 16 + block_idx % 2 * 8
            self._run_frontend_main_task(half_stage, half_conv, half_decay, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind, projection_head, batch_start, 8, subblock_idx, k_tiles)
            cube_sync_all()
            vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        quarter_core = 0 if groups == 2 else 12 if groups == 3 else 8
        quarter_count = 8 if groups == 2 else 20 if groups == 3 else 16
        if block_idx >= quarter_core and block_idx < quarter_core + quarter_count:
            quarter_stage = ProjectionStage_TP4MB8(row_count=32, row_capacity=32, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            piece = block_idx - quarter_core
            first_gate = 10 if groups == 2 else 13 if groups == 3 else 20
            logical = first_gate + piece // 4
            projection_head = logical // groups
            group = logical % groups
            row_tile = group * 4 + piece % 4
            quarter_stage.project(tile_slice(hidden_gm, (32, self.hidden_size), (row_tile, 0)), output_gate_weight_gm, projection_head, k_tiles)
            quarter_stage.publish(tile_slice(output_gate_workspace_gm, (32, TILE), (row_tile, projection_head)), subblock_idx)
            cube_sync_all()
            vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        beta_group = -1
        if groups == 2:
            if block_idx >= 8 and block_idx < 10:
                beta_group = block_idx - 8
        elif groups == 3:
            if block_idx >= 12 and block_idx <= 20 and (block_idx % 4 == 0):
                beta_group = (block_idx - 12) // 4
        elif block_idx >= 24 and block_idx < 28:
            beta_group = block_idx - 24
        if beta_group >= 0:
            beta_stage = ProjectionStage_TP4MB8(row_count=128, row_capacity=128, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            beta_stage.project_to_gm(tile_slice(hidden_gm, (128, self.hidden_size), (beta_group, 0)), beta_weight_gm, tile_slice(beta_workspace_gm, (128, BETA_TILE), (beta_group, 0)), 0, k_tiles)

    @jit
    def _frontend_flat_m128(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        block_num = self.block_num
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        groups = replay_decay_gm.shape[0] // BATCH_TILE
        task_count = groups * 24
        round_count = ceil_div(task_count, block_num)
        hidden_tile = make_tiler((128, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((128, self.num_heads * TILE), alignment=(16, 16))
        beta_tile = make_tiler((128, BETA_TILE), alignment=(16, 16))
        projection_stage = ProjectionStage_TP4MB8(row_count=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl, row_capacity=128)
        conv_stage = ConvSiluStage_TP4MB8(self.seq_len, 64, row_capacity=64)
        for local_round in range(round_count):
            task = local_round * block_num + block_idx
            if task < task_count:
                group = task // 24
                projection = task - group * 24
                batch_start = group * 16
                self._run_qkvg_task(projection_stage, conv_stage, tile_slice(hidden_gm, hidden_tile, (group, 0)), tile_slice(q_workspace_gm, qkv_tile, (group, 0)), tile_slice(k_workspace_gm, qkv_tile, (group, 0)), tile_slice(v_workspace_gm, qkv_tile, (group, 0)), tile_slice(output_gate_workspace_gm, qkv_tile, (group, 0)), qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind=0 if projection < 18 else 1, projection_head=projection if projection < 18 else projection - 18, batch_start=batch_start, batch_count=16, subblock_idx=subblock_idx, k_tiles=k_tiles)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        aux_kind = -1
        aux_group = 0
        tail_tasks = task_count % get_block_num()
        aux_start = 2 if tail_tasks == 0 else tail_tasks + 2
        beta_gap = groups if tail_tasks == 0 else 0
        beta_start = aux_start + groups + beta_gap
        if block_idx >= aux_start and block_idx < aux_start + groups:
            aux_kind = 0
            aux_group = block_idx - aux_start
        elif block_idx >= beta_start and block_idx < beta_start + groups:
            aux_kind = 1
            aux_group = block_idx - beta_start
        if aux_kind == 0:
            auxiliary_stage = ProjectionStage_TP4MB8(row_count=128, row_capacity=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
            low_rank_stage = LowRankDecayStage_TP4MB8(auxiliary_stage, self.num_heads)
            low_rank_stage.project(tile_slice(decay_workspace_gm, qkv_tile, (aux_group, 0)), tile_slice(hidden_gm, hidden_tile, (aux_group, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)
        elif aux_kind == 1:
            beta_stage = ProjectionStage_TP4MB8(row_count=128, row_capacity=128, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
            beta_stage.project_to_gm(tile_slice(hidden_gm, hidden_tile, (aux_group, 0)), beta_weight_gm, tile_slice(beta_workspace_gm, beta_tile, (aux_group, 0)), 0, k_tiles)

    @jit
    def _frontend_24_single_group(self, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm):
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if block_idx < 18:
            vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
            projection_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
            conv_stage = ConvSiluStage_TP4MB8(self.seq_len, self.projection_row_block)
            self._run_qkvg_task(projection_stage, conv_stage, hidden_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, 0, block_idx, 0, BATCH_TILE, subblock_idx, k_tiles)
            vec_sync_block_wait(PIPE.S, 0, mode=0)
            vec_sync_block_wait(PIPE.S, 3, mode=0)
            vec_sync_block_wait(PIPE.S, 4, mode=0)
        else:
            onchip_rewind(reset_sync_id=True)
            if block_idx < 23:
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 1, mode=2)
                cube_sync_block_wait(PIPE.S, 1, mode=2)
                projection_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                first_kc = (block_idx - 18) * 6 if block_idx < 21 else 18 + (block_idx - 21) * 5
                kc_count = 6 if block_idx < 21 else 5
                accumulator = projection_stage.l0c.next_write().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format)
                for local_kc in range(kc_count):
                    kc = first_kc + local_kc
                    a_slot = projection_stage.a_l1.next_write().reinterpret(layout=projection_stage._mc2_a_l1_layout, data_format=projection_stage._mc2_a_l1_format)
                    b_slot = projection_stage.b_l1.next_write().reinterpret(layout=projection_stage._mc2_b_l1_layout, data_format=projection_stage._mc2_b_l1_format)
                    mem_copy(a_slot, tile_slice(hidden_gm, (128, 256), (0, kc)), options=copy_options(l2_cache_ctl=self.projection_input_l2_cache_ctl))
                    mem_copy(b_slot, tile_slice(fa_weight_gm, (128, 256), (0, kc)), options=copy_options(l2_cache_ctl=self.projection_weight_l2_cache_ctl))
                    for ks in range(2):
                        a_input = projection_stage.l0a.next_write().reinterpret(layout=projection_stage._mc2_l0a_layout, data_format=projection_stage._mc2_l0a_format)
                        b_input = projection_stage.l0b.next_write().reinterpret(layout=projection_stage._mc2_l0b_layout, data_format=projection_stage._mc2_l0b_format)
                        mem_copy(a_input, tile_slice(a_slot, (128, 128), (0, ks)))
                        mem_copy(b_input, tile_slice(b_slot, (128, 128), (0, ks)))
                        matmul(accumulator, a_input, b_input, init=local_kc == 0 and ks == 0)
                mem_copy(norm_exchange_gm, projection_stage.l0c.next_read().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format), options=copy_options(atomic_add=True))
                cube_sync_block_arrive(PIPE.FIXPIPE, 2, mode=2)
                vec_sync_block_wait(PIPE.S, 2, mode=2)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                projection_stage.project(hidden_gm, output_gate_weight_gm, block_idx - 18, k_tiles)
                projection_stage.publish(tile_slice(output_gate_workspace_gm, (128, 128), (0, block_idx - 18)), subblock_idx)
                vec_sync_all()
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                f_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.row_count, 128)), data_format='nz')
                fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (block_idx - 18, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(tile_slice(decay_workspace_gm, (128, 128), (0, block_idx - 18)), projection_stage.l0c.next_read().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format))
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 3, mode=0)
            else:
                acc_half = Buffer(MemLoc.UB, dtypes.float32, make_layout((64, 128)), data_format='nd').reinterpret(layout=make_layout((self.projection_row_block, 128)), data_format='nd')
                f_half = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((64, 128)), data_format='nd').reinterpret(layout=make_layout((self.projection_row_block, 128)), data_format='nd')
                with vf(mode='simd'):
                    full, _ = update_mask(VL, elem_bits=32)
                    zero = vdups(0.0, dtypes.float32, mask=full)
                    for segment in range(self.projection_row_block * 128 // VL):
                        vstore(acc_half, segment * VL, zero, full)
                vec_sync_all()
                mem_copy(tile_slice(norm_exchange_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)), (subblock_idx, 0)), acc_half)
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 3, mode=0)
                mem_copy(acc_half, tile_slice(norm_exchange_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)), (subblock_idx, 0)))
                vec_sync_all()
                with vf(mode='simd'):
                    full, _ = update_mask(VL, elem_bits=32)
                    for segment in range(self.projection_row_block * 128 // VL):
                        offset = segment * VL
                        value = vcast(vload(acc_half, offset), dtypes.bfloat16, mask=full)
                        vstore_pack(f_half, offset, value, full, pack_mode=PackMode.B32_TO_B16)
                vec_sync_all()
                mem_copy(tile_slice(fa_workspace_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)), (subblock_idx, 0)), f_half)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                fused = BetaZSharedStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                fused.project(hidden_gm, output_gate_weight_gm, beta_weight_gm, tile_slice(output_gate_workspace_gm, (128, 128), (0, 5)), beta_workspace_gm, subblock_idx)
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                onchip_rewind(reset_sync_id=True)
                projection_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                f_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.row_count, 128)), data_format='nz')
                fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (5, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(tile_slice(decay_workspace_gm, (128, 128), (0, 5)), projection_stage.l0c.next_read().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format))
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 0, mode=0)

    @jit
    def _frontend_large(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.row_count = hidden_gm.shape[0]
        self.projection_row_block = self.row_count // 2
        self.recurrent_wave_rows = self.row_count // self.recurrent_wave_count
        batches_per_subblock = self.batch_tile // 2
        block_idx = get_block_idx()
        block_num = get_block_num()
        subblock_idx = get_subblock_id()
        n_tiles = self.qkv_block_count
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = group_idx * 9 + local_idx if local_idx < 9 else 18 + group_idx * 3 + local_idx - 9 if local_idx < 12 else 24 + group_idx if local_idx == 12 else 26 + group_idx * 3 + local_idx - 13
        if block_idx == self.beta_block:
            beta_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl, tile_width=BETA_TILE)
            beta_stage.project_to_gm(hidden_gm, beta_weight_gm, beta_workspace_gm, 0, k_tiles)
        else:
            onchip_rewind(reset_sync_id=True)
            projection_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
            low_rank_stage = LowRankDecayStage_TP4MB8(projection_stage, self.num_heads)
            conv_stage = ConvSiluStage_TP4MB8(self.seq_len, self.projection_row_block)
            selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)), data_format='nd')
            for n_idx in range(block_idx, n_tiles, block_num):
                projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, n_idx, k_tiles)
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        value_head = projection_head - projection * self.num_heads
                        channel_tile = projection * self.num_heads + value_head
                        conv_stage.load_weight(tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                            history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                            if cache_index != 0:
                                state_view = conv_state_gm[cache_index, None, None]
                                for history_row in range(CONV_KERNEL - 1):
                                    mem_copy(tile_slice(selected_history, (1, TILE), (local_batch * (CONV_KERNEL - 1) + history_row, 0)), tile_slice(state_view, (1, TILE), (history_offset + history_row, channel_tile)))
                projection_stage.acquire_result()
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            if cache_index == 0:
                                conv_stage.zero_sequence(local_batch)
                            else:
                                history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                                conv_stage.install_history(history_view)
                                state_view = conv_state_gm[cache_index, None, None]
                                for cache_row in range(2):
                                    mem_copy(tile_slice(state_view, (1, TILE), (cache_row, projection_head)), tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                                conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            if cache_index != 0:
                                state_view = conv_state_gm[cache_index, None, None]
                                for cache_token in range(self.seq_len):
                                    mem_copy(tile_slice(state_view, (1, TILE), (cache_token + 2, projection_head)), tile_slice(conv_stage.raw_bf16, (1, TILE), (local_batch * self.seq_len + cache_token, 0)))
                vec_sync_all()
                if n_idx < self.num_heads:
                    projection_stage.publish_source(tile_slice(q_workspace_gm, (128, TILE), (0, n_idx)), conv_stage.output_bf16, subblock_idx)
                elif n_idx < 2 * self.num_heads:
                    projection_stage.publish_source(tile_slice(k_workspace_gm, (128, TILE), (0, n_idx - self.num_heads)), conv_stage.output_bf16, subblock_idx)
                else:
                    projection_stage.publish_source(tile_slice(v_workspace_gm, (128, TILE), (0, n_idx - 2 * self.num_heads)), conv_stage.output_bf16, subblock_idx)
            if block_idx >= self.qkv_block_count and block_idx < self.beta_block:
                output_head = block_idx - self.qkv_block_count
                projection_stage.project(hidden_gm, output_gate_weight_gm, output_head, k_tiles)
                projection_stage.publish(tile_slice(output_gate_workspace_gm, (128, TILE), (0, output_head)), subblock_idx)
            if block_idx == self.low_rank_block:
                low_rank_stage.project(decay_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _execute_compact_s8(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = replay_decay_gm.shape[0] // BATCH_TILE
        self.seq_len = 8
        self.row_count = replay_decay_gm.shape[0] * self.seq_len
        self.projection_row_block = self.row_count // 2
        recurrent_items = replay_decay_gm.shape[0] * self.num_heads
        recurrent_lanes = min(48, 2 * self.block_num)
        recurrent_wave_count = ceil_div(recurrent_items, recurrent_lanes)
        self.recurrent_wave_rows = self.row_count // recurrent_wave_count
        if const_expr(self.block_num == 24):
            self._frontend_24_single_group(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        else:
            self._frontend_large(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        state_row_block = TILE
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = group_idx * 12 + local_idx if local_idx < 12 else 24 + group_idx * 4 + local_idx - 12
        recurrent_active = block_idx < recurrent_lanes // 2
        recurrent_stage = RecurrentKDAStage(state_row_block, self.num_heads, state_key_unroll=KDA_STATE_KEY_UNROLL, state_update_unroll=KDA_STATE_UPDATE_UNROLL)
        output_gate_stage = OutputGateStage()
        output_projection_stage = _TiledOutputProjectionStage_TP4MB8(self.output_tile_width, self.recurrent_wave_rows, kc=OPROJ_KS * 2 if self.output_weight_resident else OPROJ_KC, tiles_per_core=self.output_tiles_per_core, resident_input=False, resident_weight=self.output_weight_resident, tile_stride=24 if self.block_num == 24 else 1, l0c_depth=2 if self.block_num == 24 else 1)
        if const_expr(self.output_weight_resident):
            output_projection_stage.prefetch_weight(o_proj_weight_gm)
        if recurrent_active:
            recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
            output_gate_stage.load_gamma(output_norm_weight_gm)
        for wave in range(recurrent_wave_count):
            item_start = wave * recurrent_lanes + block_idx * 2 + subblock_idx
            item_count = 1
            if recurrent_active:
                run_recurrent_wave_TP4MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, item_start, item_start + item_count, replay_decay_gm.shape[0], self.seq_len, self.num_heads, state_row_block, scale_value, lower_bound, rms_norm_eps, nb_group_batch=self.recurrent_wave_rows // self.seq_len)
            publish_batch_group_vector_grid_to_cube(3 + wave * 2, 4 + wave * 2)
            output_projection_stage.project(out_gm, q_workspace_gm, o_proj_weight_gm, self.num_heads, wave)

    @jit
    def _run_backend_stream(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        batch_size = replay_decay_gm.shape[0]
        total = batch_size * 6
        slot_capacity = 2 * get_block_num()
        slot_count = ceil_div(total, slot_capacity)
        chunk_rows = 8 * self.seq_len
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        recurrent_stage = RecurrentKDAStage(TILE, self.num_heads, state_key_unroll=KDA_STATE_KEY_UNROLL, state_update_unroll=KDA_STATE_UPDATE_UNROLL)
        output_gate_stage = OutputGateStage()
        if const_expr(self.block_num == 8):
            output_projection_stage = _TiledOutputProjectionStage_TP4MB8(self.output_tile_width, chunk_rows, kc=384, tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=True, resident_weight=False, tile_stride=1, l0c_depth=2)
        elif const_expr(self.block_num == 16 or self.block_num == 24):
            output_projection_stage = _TiledOutputProjectionStage_TP4MB8(self.output_tile_width, chunk_rows, kc=384, tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=False, resident_weight=False, tile_stride=self.block_num, l0c_depth=2)
        else:
            output_projection_stage = _TiledOutputProjectionStage_TP4MB8(self.output_tile_width, chunk_rows, kc=384, tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=False, resident_weight=True, tile_stride=1, l0c_depth=1)
        output_projection_stage.prefetch_weight(o_proj_weight_gm)
        recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
        output_gate_stage.load_gamma(output_norm_weight_gm)
        first_item = block_idx * 2 + subblock_idx
        if first_item < total:
            prefetch_recurrent_item_TP4MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, first_item, batch_size, self.seq_len, 6, TILE, nb_group_batch=chunk_rows // self.seq_len)
            prefetch_recurrent_state_TP4MB8(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, first_item, batch_size, self.seq_len, 6, TILE, nb_group_batch=chunk_rows // self.seq_len)
        for slot in range(slot_count):
            item = slot * slot_capacity + block_idx * 2 + subblock_idx
            if item < total:
                run_recurrent_wave_TP4MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, item, item + 1, batch_size, self.seq_len, 6, TILE, scale_value, lower_bound, rms_norm_eps, defer_final_snapshot=True, first_inputs_prefetched=True, first_state_prefetched=True, next_item_stride=2 * self.block_num, nb_group_batch=chunk_rows // self.seq_len)
            completed_before = slot * slot_capacity if slot * slot_capacity < total else total
            completed_after = (slot + 1) * slot_capacity if (slot + 1) * slot_capacity < total else total
            ready_before = completed_before // 48
            ready_after = completed_after // 48
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                output_projection_stage.project(out_gm, q_workspace_gm, o_proj_weight_gm, k_tiles=6, row_tile=chunk)
            onchip_rewind(reset_sync_id=True)

    @jit
    def _execute_task_pool_s8(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = replay_decay_gm.shape[0] // BATCH_TILE
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        self.recurrent_wave_rows = 64
        n384_task_count = self.batch_groups * 8
        use_n384 = n384_task_count * 4 >= self.block_num * 3
        use_32core_g2_tail = self.batch_groups == 2 and self.block_num == 32
        if use_n384:
            onchip_rewind(reset_sync_id=True)
            self._frontend_adaptive_n384(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            self._frontend_adaptive_auxiliary(decay_workspace_gm, beta_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm)
        elif use_32core_g2_tail:
            onchip_rewind(reset_sync_id=True)
            self._frontend_tail(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        else:
            onchip_rewind(reset_sync_id=True)
            self._frontend_flat_m128(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self._run_backend_stream(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)

    @jit
    def execute(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        execution_args = (out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)
        batch_groups = replay_decay_gm.shape[0] // BATCH_TILE
        frontend_panel_tasks = batch_groups * (self.qkv_block_count + self.output_gate_block_count)
        if const_expr(self.block_num >= 24) and frontend_panel_tasks <= self.block_num:
            self._execute_compact_s8(*execution_args)
        else:
            self._execute_task_pool_s8(*execution_args)

class _Projection384Operations_TP4MB8:
    """Projection operations shared by stages with independent buffer layouts."""
    projection_fp32: object

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (self.rows, PROJECTION_KC), (m_group, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
            mem_copy(b_l1_slot, tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                mem_copy(l0a_slot, tile_slice(a_l1_slot, (self.rows, PROJECTION_KS), (0, ks_idx)))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b_slot, tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx)))
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b_slot, tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx)))
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b_slot, tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx)))
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.projection_half0

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.projection_half1

    @jit
    def acquire_result2(self):
        self.projection_fp32 = self.projection_half2

    @jit
    def cast_result(self):
        with vf(mode='simd'):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(self.rows // 2 * TILE // VL):
                offset = segment * VL
                value = vcast(vload(self.projection_fp32, offset), dtypes.bfloat16, mask=full)
                vstore_pack(self.projection_bf16, offset, value, full, pack_mode=PackMode.B32_TO_B16)

    @jit
    def publish(self, workspace_gm, m_group, output_head, subblock_idx, source):
        if const_expr(self.allow_tail):
            start = m_group * self.rows + subblock_idx * (self.rows // 2)
            valid = workspace_gm.shape[0] - start
            if valid > self.rows // 2:
                valid = self.rows // 2
            if valid > 0:
                mem_copy(workspace_gm[start:start + valid, output_head * TILE:(output_head + 1) * TILE], source[0:valid, None])
        else:
            self.publish_full(workspace_gm, m_group, output_head, subblock_idx, source)

    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, (self.rows, TILE), (m_group, output_head))
        out_half = tile_slice(whole_tile, make_tiler((self.rows // 2, TILE), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)

class _BaseProjection384_TP4MB8(_Projection384Operations_TP4MB8):
    """MxN384 projection that reuses each hidden panel for three outputs."""

    def __init__(self, rows=128, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        self.rows = int(rows)
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((self.rows, PROJECTION_KC))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.rows, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_b_l1_layout = make_layout((3 * TILE, PROJECTION_KC))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((self.rows, PROJECTION_KS))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.rows, PROJECTION_KS)), depth=2, data_format='nz')
        self._mc2_l0b_layout = make_layout((TILE, PROJECTION_KS))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.rows, TILE)), depth=1, data_format='nz').next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.rows, TILE)), depth=1, data_format='nz').next_write()
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.rows, TILE)), depth=1, data_format='nz').next_write()
        self.projection_half0 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.rows // 2, TILE)), depth=1, data_format='nd').next_write()
        self.projection_half1 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.rows // 2, TILE)), depth=1, data_format='nd').next_write()
        self.projection_half2 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.rows // 2, TILE)), depth=1, data_format='nd').next_write()
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((self.rows // 2, TILE)), data_format='nd')
        self.projection_fp32: object

class _BaseProjection256_TP4MB8(_Projection384Operations_TP4MB8):
    """Two N128 accumulators, including the M256 L0C capacity boundary."""

    def __init__(self, rows, allow_tail=False):
        self.rows = int(rows)
        self.allow_tail = bool(allow_tail)
        self.input_l2_cache_ctl = 0
        self.weight_l2_cache_ctl = 4
        self._mc2_a_l1_layout = make_layout((rows, 256))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((rows, 256)), depth=2, data_format='nz')
        self._mc2_b_l1_layout = make_layout((256, 256))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256, 256)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((rows, 64))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((rows, 64)), depth=2, data_format='nz')
        self._mc2_l0b_layout = make_layout((128, 64))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 64)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 128)), depth=1, data_format='nz').next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 128)), depth=1, data_format='nz').next_write()
        self._mc2_half_layout = make_layout((rows // 2, 128))
        self._mc2_half_format = 'nd'
        self.half = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((rows // 2, 128)), depth=1, data_format='nd')
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((rows // 2, 128)), data_format='nd')

    @jit
    def matmul_hidden2(self, x, w, group, macro):
        for kc in range(28):
            a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
            b = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
            if const_expr(self.allow_tail):
                valid = x.shape[0] - group * self.rows
                if valid > self.rows:
                    valid = self.rows
                mem_copy(a[0:valid, None], x[group * self.rows:group * self.rows + valid, kc * 256:(kc + 1) * 256], options=copy_options(l2_cache_ctl=0))
            else:
                mem_copy(a, tile_slice(x, (self.rows, 256), (group, kc)), options=copy_options(l2_cache_ctl=0))
            mem_copy(b, tile_slice(w, (256, 256), (macro, kc)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks in range(4):
                l0a = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                mem_copy(l0a, tile_slice(a, (self.rows, 64), (0, ks)))
                l0b = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b, tile_slice(b, (128, 64), (0, ks)))
                matmul(self.l0c0, l0a, l0b, init=kc == 0 and ks == 0)
                l0b = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b, tile_slice(b, (128, 64), (1, ks)))
                matmul(self.l0c1, l0a, l0b, init=kc == 0 and ks == 0)

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.half.next_write().reinterpret(layout=self._mc2_half_layout, data_format=self._mc2_half_format)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.half.next_write().reinterpret(layout=self._mc2_half_layout, data_format=self._mc2_half_format)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))

class OutputProjectionStage_TP4MB8:
    """Shared output projection with compile-time tile mapping and buffer sizes."""

    def __init__(self, tile_width: int=128, row_count: int=TILE, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0, store_l2_cache_ctl: int=0, tiles_per_core: int=2, *, kc: int=OPROJ_KC, resident_input: bool=False, resident_weight: bool=False, tile_stride: int=1, l0c_depth: int=1, row_capacity: int=64, num_heads: int=6, allow_tail: bool=False):
        self.allow_tail = bool(allow_tail)
        self.num_heads = int(num_heads)
        self.tiles_per_core = int(tiles_per_core)
        self.tile_width = int(tile_width)
        self.row_count = row_count
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.store_l2_cache_ctl = int(store_l2_cache_ctl)
        self.kc = int(kc)
        self.resident_input = resident_input
        self.resident_weight = resident_weight
        self.tile_stride = int(tile_stride)
        self.row_capacity = int(row_capacity)
        self.ks = OPROJ_KS
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.resident_weight_rows, self.num_heads * TILE)), data_format='nz')
        else:
            self._mc2_b_l1_layout = make_layout((self.tile_width, self.kc))
            self._mc2_b_l1_format = 'nz'
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, self.kc)), depth=2, data_format='nz')
        self._mc2_a_l1_layout = make_layout((self.row_count, self.num_heads * TILE if self.resident_input else self.kc))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity, self.num_heads * TILE if self.resident_input else self.kc)), depth=1 if self.resident_input else 2, data_format='nz')
        self._mc2_l0a_layout = make_layout((self.row_count, self.ks))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity, self.ks)), depth=2, data_format='nz')
        self._mc2_l0b_layout = make_layout((self.tile_width, self.ks))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, self.ks)), depth=2, data_format='nz')
        self._mc2_l0c_layout = make_layout((self.row_count, self.tile_width))
        self._mc2_l0c_format = 'nz'
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity, self.tile_width)), depth=l0c_depth, data_format='nz')

    @jit
    def prefetch_weight(self, weight_gm: Tensor):
        """Keep this AIC's complete output-width-by-K768 Weight-NZ shard in L1."""
        if const_expr(self.resident_weight):
            resident_shards = ceil_div(weight_gm.shape[0], self.resident_weight_rows)
            if get_block_idx() < resident_shards:
                mem_copy(self.b_l1, tile_slice(weight_gm, (self.resident_weight_rows, self.num_heads * TILE), (get_block_idx(), 0)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def project(self, out_gm: Tensor, gated_workspace_gm: Tensor, weight_gm: Tensor, k_tiles: int, row_tile: int):
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        first_tile = get_block_idx() * self.tiles_per_core
        for local_tile in range(self.tiles_per_core):
            output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
                for kc_idx in range(k_tiles * TILE // self.kc):
                    a_panel = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
                    for piece in range(4):
                        logical_piece = row_tile * 4 + piece
                        source_piece = logical_piece % 4 * 2 + logical_piece // 4
                        mem_copy(tile_slice(a_panel, (32, self.kc), (piece, 0)), tile_slice(gated_workspace_gm, (32, self.kc), (source_piece, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                    b_panel = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
                    mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                        mem_copy(l0a_slot, tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks_idx)))
                        l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                        mem_copy(l0b_slot, tile_slice(b_panel, (self.tile_width, self.ks), (0, ks_idx)))
                        matmul(accumulator, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if self.mc2_pack_rows > 0:
                    mem_copy(tile_slice(out_gm, (self.row_capacity, self.tile_width), (row_tile, output_tile)), accumulator, options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))
                else:
                    for piece in range(4):
                        logical_piece = row_tile * 4 + piece
                        destination = logical_piece % 4 * 2 + logical_piece // 4
                        mem_copy(tile_slice(out_gm, (32, self.tile_width), (destination, output_tile)), tile_slice(accumulator, (32, self.tile_width), (piece, 0)), options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))

class BetaProjectionStage_TP4MB8(_ProjectionOperations_TP4MB8):

    def __init__(self, rows, input_l2_cache_ctl=0, weight_l2_cache_ctl=0, tile_width=16, row_capacity=128):
        self.row_count = int(rows)
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((rows, 128))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((rows, 128)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((rows, 64))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((rows, 64)), depth=2, data_format='nz')
        self._mc2_l0b_layout = make_layout((tile_width, 64))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((tile_width, 64)), depth=2, data_format='nz')
        self._mc2_l0c_layout = make_layout((rows, tile_width))
        self._mc2_l0c_format = 'nz'
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, tile_width)), depth=2, data_format='nz')

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
        beta_l1 = Buffer(MemLoc.L1, weight_gm.dtype, make_layout((self.tile_width, HIDDEN_SIZE)), data_format='nz').reinterpret(layout=weight_gm.layout, data_format='nz', physical_layout=weight_gm.physical_layout)
        mem_copy(beta_l1, weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc_idx in range(k_tiles):
            a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
            mem_copy(a, tile_slice(hidden_gm, (self.row_capacity, 128), (0, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            for ks_idx in range(2):
                l0a = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                l0b = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0a, tile_slice(a, (self.row_capacity, 64), (0, ks_idx)))
                mem_copy(l0b, tile_slice(beta_l1, (self.tile_width, 64), (0, kc_idx * 2 + ks_idx)))
                matmul(accumulator, l0a, l0b, init=kc_idx == 0 and ks_idx == 0)

class FaResident_TP4MB8(BetaProjectionStage_TP4MB8):

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
        wb = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, HIDDEN_SIZE)), data_format='nz')
        mem_copy(wb, weight_gm, options=copy_options(l2_cache_ctl=0))
        for kc in range(k_tiles):
            a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
            mem_copy(a, tile_slice(hidden_gm, (self.row_count, 128), (0, kc)))
            for ks in range(2):
                la = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                lb = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(la, tile_slice(a, (self.row_count, 64), (0, ks)))
                mem_copy(lb, tile_slice(wb, (self.tile_width, 64), (0, kc * 2 + ks)))
                matmul(accumulator, la, lb, init=kc == 0 and ks == 0)

class TPSchedule_TP4MB8(_GridSchedule_TP4MB8):

    def __init__(self, num_heads, rows, auxiliary_rows, publish_rows, config):
        super().__init__(32, HIDDEN_SIZE, num_heads)
        self.main_rows = rows
        self.auxiliary_rows = auxiliary_rows
        self.publish_rows = publish_rows
        self.config = config
        self.seq_len = 8

    @jit
    def _consume_n384_panel(self, projection_stage: _BaseProjection384_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    if cache_index == 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                        conv_stage.install_history(history_view)
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)), tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                        conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(tile_slice(state_view[None, 2:2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)), tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

    @jit
    def _prefetch_n256_panel(self, conv_stage: ConvSiluStage_TP4MB8, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index != 0:
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def frontend_main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc):
        groups = ceil_div(x.shape[0], self.main_rows) if const_expr(self.config.ragged_main) else x.shape[0] // self.main_rows
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            batches = self.main_rows // 16
            for task in range(get_block_idx(), task_count, 32):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection256_TP4MB8(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.config.main_weight_l2_cache_ctl
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.main_rows // 2)
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((2 * batches * 3, 128)), data_format='nd')
                batch_base = group * (self.main_rows // 8) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.num_heads // 2)
                h0 = tile_slice(history, (batches * 3, 128), (0, 0))
                h1 = tile_slice(history, (batches * 3, 128), (1, 0))
                self._prefetch_n256_panel(convolution, h0, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 0)
                self._prefetch_n256_panel(convolution, h1, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 1)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, h0, tile_slice(convolution.weight, (4, 128), (0, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2)
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, h1, tile_slice(convolution.weight, (4, 128), (1, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2 + 1)
        elif const_expr(self.config.main_width == 384):
            task_count = groups * (4 * self.num_heads // 3)
            for task in range(get_block_idx(), task_count, CORE_NUM):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection384_TP4MB8(self.main_rows, 0, self.config.main_weight_l2_cache_ctl)
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.main_rows // 2)
                batches = self.main_rows // 16
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * batches * 3, TILE)), data_format='nd')
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(projection, convolution, history, q, k, v, gate, conv, conv_indices, conv_accepted, wc, group, macro, group * (self.main_rows // 8) + subblock * batches, batches, subblock)
        else:
            for task in range(get_block_idx(), groups * 4 * self.num_heads, CORE_NUM):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage_TP4MB8(self.main_rows, 0, self.config.main_weight_l2_cache_ctl, row_capacity=self.main_rows)
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.main_rows // 2)
                self._run_qkvg_task(projection, convolution, tile_slice(x, (self.main_rows, HIDDEN_SIZE), (group, 0)), tile_slice(q, (self.main_rows, self.num_heads * TILE), (group, 0)), tile_slice(k, (self.main_rows, self.num_heads * TILE), (group, 0)), tile_slice(v, (self.main_rows, self.num_heads * TILE), (group, 0)), tile_slice(gate, (self.main_rows, self.num_heads * TILE), (group, 0)), wqkv, wz, conv, conv_indices, conv_accepted, wc, 0 if head < 3 * self.num_heads else 1, head if head < 3 * self.num_heads else head - 3 * self.num_heads, group * (self.main_rows // 8), self.main_rows // 8, subblock, 56)

    @jit
    def frontend_auxiliary_partitioned(self, decay, beta, fa, x, wa, wb, wbeta):
        groups = x.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * (1 + 128 // self.config.fa_width), 32):
            onchip_rewind(reset_sync_id=True)
            group = task % groups
            part = task // groups
            hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
            if part == 0:
                stage = BetaProjectionStage_TP4MB8(self.auxiliary_rows, 0, 0, tile_width=(self.num_heads + 15) // 16 * 16, row_capacity=self.auxiliary_rows)
                stage.project_to_gm(hidden, wbeta, tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
            else:
                if const_expr(self.config.fa_width <= 32):
                    stage = FaResident_TP4MB8(self.auxiliary_rows, 0, 0, tile_width=self.config.fa_width, row_capacity=self.auxiliary_rows)
                else:
                    stage = ProjectionStage_TP4MB8(self.auxiliary_rows, 0, 0, tile_width=self.config.fa_width, row_capacity=self.auxiliary_rows)
                stage.project_to_gm(hidden, tile_slice(wa, (self.config.fa_width, HIDDEN_SIZE), (part - 1, 0)), tile_slice(fa, (self.auxiliary_rows, self.config.fa_width), (group, part - 1)), 0, 56)
            vec_sync_all()

    @jit
    def frontend_auxiliary(self, decay, beta, fa, x, wa, wb, wbeta):
        groups = x.shape[0] // self.auxiliary_rows
        if groups * (1 + 128 // self.config.fa_width) <= CORE_NUM:
            self._frontend_auxiliary_concurrent(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self._frontend_auxiliary_separate(decay, beta, fa, x, wa, wb, wbeta)

    @jit
    def _frontend_auxiliary_concurrent(self, decay, beta, fa, x, wa, wb, wbeta):
        if const_expr(self.config.fa_width != 128):
            self.frontend_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for task in range(get_block_idx(), 2 * groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                group = task % groups
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                if task < groups:
                    stage = BetaProjectionStage_TP4MB8(self.auxiliary_rows, 0, 4, tile_width=(self.num_heads + 15) // 16 * 16, row_capacity=self.auxiliary_rows)
                    stage.project_to_gm(hidden, wbeta, tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
                    vec_sync_all()
                else:
                    stage = ProjectionStage_TP4MB8(self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows)
                    if const_expr(self.config.split_fb):
                        stage.project_to_gm(hidden, wa, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)), 0, 56)
                        vec_sync_all()
                    else:
                        low_rank = LowRankDecayStage_TP4MB8(stage, self.num_heads)
                        low_rank.project(tile_slice(decay, (self.auxiliary_rows, self.num_heads * TILE), (group, 0)), hidden, wa, wb, 56, subblock)

    @jit
    def _frontend_auxiliary_separate(self, decay, beta, fa, x, wa, wb, wbeta):
        if const_expr(self.config.fa_width != 128):
            self.frontend_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = BetaProjectionStage_TP4MB8(self.auxiliary_rows, 0, 4, tile_width=(self.num_heads + 15) // 16 * 16, row_capacity=self.auxiliary_rows)
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                stage.project_to_gm(hidden, wbeta, tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
                vec_sync_all()
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = ProjectionStage_TP4MB8(self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows)
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                if const_expr(self.config.split_fb):
                    stage.project_to_gm(hidden, wa, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)), 0, 56)
                    vec_sync_all()
                else:
                    low_rank = LowRankDecayStage_TP4MB8(stage, self.num_heads)
                    low_rank.project(tile_slice(decay, (self.auxiliary_rows, self.num_heads * TILE), (group, 0)), hidden, wa, wb, 56, subblock)

    @jit
    def frontend_fb(self, decay, fa, wb):
        groups = fa.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * self.num_heads, CORE_NUM):
            group = task // self.num_heads
            head = task % self.num_heads
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage_TP4MB8(self.auxiliary_rows, 0, 0, row_capacity=self.auxiliary_rows)
            a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.auxiliary_rows, TILE)), depth=1, data_format='nz').next_write()
            b = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
            mem_copy(a, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)))
            mem_copy(b, tile_slice(wb, (TILE, TILE), (head, 0)))
            stage.matmul_resident(a, b)
            stage.publish_result(tile_slice(decay, (self.auxiliary_rows, TILE), (group, head)))
            vec_sync_all()

    @jit
    def _configure_recurrent(self, _recurrent_stage):
        """Static schedules use the policies installed by the stage constructor."""
        return

    @jit
    def backend(self, out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps):
        total = replay_decay.shape[0] * self.num_heads
        slots = ceil_div(total, 64)
        recurrent = RecurrentStage(128, self.num_heads, self.config)
        self._configure_recurrent(recurrent)
        output_gate = OutputGateStage()
        resident = self.config.resident_output_weight and self.num_heads == 6
        kc = 384 if self.publish_rows <= 64 else 256
        if self.publish_rows == 256 and resident:
            kc = 128
        output = OutputProjectionStage_TP4MB8(256, self.publish_rows, kc=kc, tiles_per_core=1, resident_weight=resident, row_capacity=self.publish_rows, num_heads=self.num_heads, allow_tail=self.config.ragged_output)
        output.mc2_pack_rows = self.mc2_pack_rows
        if const_expr(self.config.phase != 'recurrent'):
            output.prefetch_weight(wo)
        if const_expr(self.config.phase != 'oproj'):
            recurrent.load_gate_params(alog, bias)
            output_gate.load_gamma(gamma)
        if const_expr(self.config.phase == 'oproj'):
            for chunk in range(ceil_div(q.shape[0], self.publish_rows)):
                output.project(out, q, wo, self.num_heads, chunk)
        else:
            first = get_block_idx() * 2 + get_subblock_id()
            if first < total:
                prefetch_recurrent_item_TP4MB8(recurrent, output_gate, q, k, v, decay, gate, beta, first, replay_decay.shape[0], 8, self.num_heads, 128, nb_group_batch=self.publish_rows // 8)
                prefetch_recurrent_state_TP4MB8(recurrent, initial, replay_k, replay_decay, first, replay_decay.shape[0], 8, self.num_heads, 128, nb_group_batch=self.publish_rows // 8)
            for slot in range(slots):
                item = slot * 64 + first
                if item < total:
                    run_recurrent_wave_TP4MB8(recurrent, output_gate, q, k, v, decay, gate, beta, initial, replay_u, replay_k, replay_decay, item, item + 1, replay_decay.shape[0], 8, self.num_heads, 128, scale, lower, eps, defer_final_snapshot=True, first_inputs_prefetched=True, first_state_prefetched=True, next_item_stride=64, nb_group_batch=self.publish_rows // 8)
                before = slot * 64
                after = (slot + 1) * 64 if (slot + 1) * 64 < total else total
                jobs = self.publish_rows // 8 * self.num_heads
                ready_before = before // jobs
                ready_after = after // jobs
                if const_expr(self.config.ragged_output):
                    if after == total:
                        ready_after = ceil_div(after, jobs)
                if const_expr(self.config.phase != 'recurrent'):
                    publish_vector_grid_to_cube(3, 4, ack_flag=5)
                if const_expr(self.config.phase not in ('recurrent', 'backend_no_output')):
                    for chunk in range(ready_before, ready_after):
                        output.project(out, q, wo, self.num_heads, chunk)
                        _mc2_mb8_publish(self.mc2_flags, chunk)
                onchip_rewind(reset_sync_id=True)

def _validate_mega_hidden_TP4MB8(hidden_states, beta_weight):
    if hidden_states.ndim != 3 or hidden_states.shape[1] != 8:
        raise ValueError('mega_recurrent_kda_replayssm requires S=8 and hidden_states [B,8,7168]')
    if beta_weight.ndim != 2:
        raise ValueError('hidden_states must be [B,8,7168], beta weight [N,7168]')
    b, s, h = map(int, hidden_states.shape)
    n = int(beta_weight.shape[0])
    if n not in (6, 12, 24):
        raise ValueError('TP4/8/16 requires N=24/12/6')
    tp = 96 // n
    if h != 7168 or b % tp or (not tp <= b <= (512 if n == 6 else 32 * tp)):
        raise ValueError('requires S8,H7168; extended TP4/8/16 model_batch=1..32')
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
        raise ValueError('hidden_states must be contiguous BF16')
    if beta_weight.shape[1] != 7168:
        raise ValueError('beta weight must have H=7168')
    return (b, s, h, n)

class _Core32ProjectionOperations_TP4MB8(_Projection384Operations_TP4MB8):
    """Projection operations shared by stages with independent buffer layouts."""

    @jit
    def _copy_projection_weight(self, dst, src):
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
            mem_copy(a_l1_slot, tile_slice(hidden_gm, make_tiler((self.rows, PROJECTION_KC), alignment=(16, 16)), (m_group, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
            self._copy_projection_weight(b_l1_slot, tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)))
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                mem_copy(l0a_slot, tile_slice(a_l1_slot, (128, 128), (0, ks_idx * PROJECTION_KS // 128))[0:self.rows, None])
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b_slot, tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx)))
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b_slot, tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx)))
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b_slot, tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx)))
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, make_tiler((self.rows, TILE), alignment=(16, 16)), (m_group, output_head))
        out_half = tile_slice(whole_tile, make_tiler((self.rows // 2, TILE), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)

    @jit
    def matmul_hidden2(self, x, w, group, macro):
        for kc in range(28):
            a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
            b = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
            if const_expr(self.allow_tail):
                valid = x.shape[0] - group * self.rows
                if valid > self.rows:
                    valid = self.rows
                mem_copy(a[0:valid, None], x[group * self.rows:group * self.rows + valid, kc * 256:(kc + 1) * 256], options=copy_options(l2_cache_ctl=0))
            else:
                mem_copy(a, tile_slice(x, make_tiler((self.rows, 256), alignment=(16, 16)), (group, kc)), options=copy_options(l2_cache_ctl=0))
            self._copy_projection_weight(b, tile_slice(w, (256, 256), (macro, kc)))
            for ks in range(4):
                l0a = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                mem_copy(l0a, tile_slice(a, (256, 64), (0, ks * 64 // 64))[0:self.rows, None])
                l0b = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b, tile_slice(b, (128, 64), (0, ks)))
                matmul(self.l0c0, l0a, l0b, init=kc == 0 and ks == 0)
                l0b = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                mem_copy(l0b, tile_slice(b, (128, 64), (1, ks)))
                matmul(self.l0c1, l0a, l0b, init=kc == 0 and ks == 0)

class _Core32Projection384_TP4MB8(_Core32ProjectionOperations_TP4MB8):
    """Logical M32/64/128 with fixed M128 on-chip capacities."""

    def __init__(self, rows=128, input_l2_cache_ctl=0, weight_l2_cache_ctl=0):
        self.rows = rows
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((self.rows, PROJECTION_KC))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_b_l1_layout = make_layout((3 * TILE, PROJECTION_KC))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((self.rows, PROJECTION_KS))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((128, PROJECTION_KS)), depth=2, data_format='nz')
        self._mc2_l0b_layout = make_layout((TILE, PROJECTION_KS))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, TILE)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.rows, TILE)), data_format='nz')
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, TILE)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.rows, TILE)), data_format='nz')
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128, TILE)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.rows, TILE)), data_format='nz')
        self.projection_half0 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((128 // 2, TILE)), depth=1, data_format='nd').next_write().reinterpret(layout=make_layout((self.rows // 2, TILE)), data_format='nd')
        self.projection_half1 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((128 // 2, TILE)), depth=1, data_format='nd').next_write().reinterpret(layout=make_layout((self.rows // 2, TILE)), data_format='nd')
        self.projection_half2 = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((128 // 2, TILE)), depth=1, data_format='nd').next_write().reinterpret(layout=make_layout((self.rows // 2, TILE)), data_format='nd')
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((128 // 2, TILE)), data_format='nd').reinterpret(layout=make_layout((self.rows // 2, TILE)), data_format='nd')
        self.projection_fp32: object

class _Core32Projection256_TP4MB8(_Core32ProjectionOperations_TP4MB8):
    """Logical M32/64/128/256 with fixed M256 capacities and masked tails."""

    def __init__(self, rows, allow_tail=False):
        self.rows = rows
        self.allow_tail = bool(allow_tail)
        self.input_l2_cache_ctl = 0
        self.weight_l2_cache_ctl = 4
        self._mc2_a_l1_layout = make_layout((rows, 256))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256, 256)), depth=2, data_format='nz')
        self._mc2_b_l1_layout = make_layout((256, 256))
        self._mc2_b_l1_format = 'nz'
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256, 256)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((rows, 64))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((256, 64)), depth=2, data_format='nz')
        self._mc2_l0b_layout = make_layout((128, 64))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 64)), depth=2, data_format='nz')
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((256, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((rows, 128)), data_format='nz')
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((256, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((rows, 128)), data_format='nz')
        self._mc2_half_layout = make_layout((rows // 2, 128))
        self._mc2_half_format = 'nd'
        self.half = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((256 // 2, 128)), depth=1, data_format='nd')
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((256 // 2, 128)), data_format='nd').reinterpret(layout=make_layout((rows // 2, 128)), data_format='nd')

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.half.next_write().reinterpret(layout=self._mc2_half_layout, data_format=self._mc2_half_format)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.half.next_write().reinterpret(layout=self._mc2_half_layout, data_format=self._mc2_half_format)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))

class _ProjectionScheduleOperations_TP4MB8(TPSchedule_TP4MB8):
    """Shared constructor and Conv prefetches for both projection schedules."""

    def __init__(self, heads, rows, width):
        config = Schedule(main_rows=rows, main_width=width, ragged_main=width == 256, split_fb=True, ragged_output=True)
        super().__init__(heads, rows, 32, 64, config)
        self.heads = heads
        self.projection_groups = 4 * heads // 3
        self.row_capacity = rows

    @jit
    def _prefetch_n384_panel(self, conv_stage: ConvSiluStage_TP4MB8, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index != 0:
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _prefetch_n256_panel(self, conv_stage: ConvSiluStage_TP4MB8, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index != 0:
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _consume_n384_triplet(self, projection_stage: _Projection384Operations_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx):
        history0 = selected_history[0 * (batches_per_subblock * (CONV_KERNEL - 1)):(0 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)), 0 * TILE:(0 + 1) * TILE]
        history1 = selected_history[1 * (batches_per_subblock * (CONV_KERNEL - 1)):(1 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)), 0 * TILE:(0 + 1) * TILE]
        history2 = selected_history[2 * (batches_per_subblock * (CONV_KERNEL - 1)):(2 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)), 0 * TILE:(0 + 1) * TILE]
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(conv_stage, history0, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 0)
        self._prefetch_n384_panel(conv_stage, history1, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 1)
        self._prefetch_n384_panel(conv_stage, history2, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 2)
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(projection_stage, conv_stage, history0, weight0, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 0)
        projection_stage.acquire_result1()
        self._consume_n384_panel(projection_stage, conv_stage, history1, weight1, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 1)
        projection_stage.acquire_result2()
        self._consume_n384_panel(projection_stage, conv_stage, history2, weight2, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 2)

    @jit
    def _consume_n384_panel(self, projection_stage: _Projection384Operations_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    if cache_index == 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                        conv_stage.install_history(history_view)
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)), tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                        conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(tile_slice(state_view[None, 2:2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)), tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

class _Core32ProjectionSchedule_TP4MB8(_ProjectionScheduleOperations_TP4MB8):

    @jit
    def main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, n, logical_rows, enabled=True):
        self.enabled = enabled
        self.main_rows = logical_rows
        self.num_heads = self.heads
        self.frontend_main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc)

    @jit
    def frontend_main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc):
        groups = ceil_div(x.shape[0], self.main_rows) if const_expr(self.config.ragged_main) else x.shape[0] // self.main_rows
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            if not self.enabled:
                task_count = 0
            batches = self.main_rows // 16
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _Core32Projection256_TP4MB8(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.row_capacity // 2)
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * (self.row_capacity // 16) * 3, TILE)), data_format='nd').reinterpret(layout=make_layout((2 * batches * 3, 128)), data_format='nd')
                batch_base = group * (self.main_rows // 8) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.num_heads // 2)
                h0 = history[0 * (batches * 3):(0 + 1) * (batches * 3), 0 * 128:(0 + 1) * 128]
                h1 = history[1 * (batches * 3):(1 + 1) * (batches * 3), 0 * 128:(0 + 1) * 128]
                self._prefetch_n256_panel(convolution, h0, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 0)
                self._prefetch_n256_panel(convolution, h1, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 1)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, h0, tile_slice(convolution.weight, (4, 128), (0, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2)
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, h1, tile_slice(convolution.weight, (4, 128), (1, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2 + 1)
        elif const_expr(self.config.main_width == 384):
            task_count = groups * self.projection_groups
            if not self.enabled:
                task_count = 0
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _Core32Projection384_TP4MB8(self.main_rows, 0, self.config.main_weight_l2_cache_ctl)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.row_capacity // 2)
                batches = self.main_rows // 16
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * (self.row_capacity // 16) * 3, TILE)), data_format='nd').reinterpret(layout=make_layout((3 * batches * 3, TILE)), data_format='nd')
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(projection, convolution, history, q, k, v, gate, conv, conv_indices, conv_accepted, wc, group, macro, group * (self.main_rows // 8) + subblock * batches, batches, subblock)
        else:
            for task in range(get_block_idx(), groups * 4 * self.num_heads, get_block_num()):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage_TP4MB8(self.main_rows, 0, self.config.main_weight_l2_cache_ctl, row_capacity=self.main_rows)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.row_capacity // 2)
                self._run_qkvg_task(projection, convolution, tile_slice(x, make_tiler((self.main_rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)), tile_slice(q, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(k, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(v, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(gate, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), wqkv, wz, conv, conv_indices, conv_accepted, wc, 0 if head < 3 * self.num_heads else 1, head if head < 3 * self.num_heads else head - 3 * self.num_heads, group * (self.main_rows // 8), self.main_rows // 8, subblock, 56)

class _PhaseSchedule_TP4MB8(TPSchedule_TP4MB8):
    """Keep measured output geometry while sharing runtime cache controls."""

    @jit
    def _configure_recurrent(self, _recurrent_stage):
        _recurrent_stage.store_policy = self.store_policy
        _recurrent_stage.load_policy = self.load_policy

def plan_TP4MB8(model_batch, tp, cores):
    if (model_batch, tp, cores) != (8, 4, 32):
        raise ValueError('Fixed TP4/MB8/32 AIC only')
    return dict(main_m=128, main_n=384, weight_policy=4)

class _Fixed32Stages_TP4MB8:

    def __init__(self):
        self.main384 = _Core32ProjectionSchedule_TP4MB8(24, 128, 384)
        self.aux0 = TPSchedule_TP4MB8(24, 128, 32, 64, Schedule(fa_width=64))
        self.aux1 = TPSchedule_TP4MB8(24, 128, 32, 64, Schedule(fa_width=128))
        self.back2 = _PhaseSchedule_TP4MB8(24, 128, 64, 128, Schedule(publish_rows=128, ragged_output=True))

class MegaRecurrentKDAReplaySSMKernel_TP4MB8:

    def __init__(self):
        self.stage = _Fixed32Stages_TP4MB8()

    @kernel
    def kernel(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv24, wa, wb24, wbeta24, wz24, gamma, wo24, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, comm_pack_rows, comm_flags, final_output, comm_done):
        if get_block_idx() == 0:
            cube_store_bypass(comm_done.ptr((0,)), 0)
        stage = self.stage
        stage.main384.main_policy = dtypes.int32(4)
        stage.main384.main(q, k, v, gate, x, wqkv24, wz24, conv, conv_indices, conv_accepted, wc, 24, 128, True)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        stage.aux1.frontend_auxiliary(decay, beta, fa, x, wa, wb24, wbeta24)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        stage.aux0.frontend_fb(decay, fa, wb24)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        stage.back2.mc2_pack_rows = 32
        stage.back2.mc2_flags = comm_flags
        stage.back2.store_policy = dtypes.int32(4)
        stage.back2.load_policy = dtypes.int32(2)
        stage.back2.backend(out, q, k, v, decay, gate, beta, gamma, wo24, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps)
        global_sync_all()
        if get_block_idx() == 0:
            cube_busy_wait(comm_done[0], dtypes.int32(1))
            cube_busy_wait(comm_done[2], dtypes.int32(0))
            for publication in range(2):
                cube_store_bypass(comm_flags.ptr((publication, 0)), 0)
        global_sync_all()

    @host
    def run(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv24, wa, wb24, wbeta24, wz24, gamma, wo24, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, launch_cores, comm_pack_rows, comm_flags, final_output, comm_done):
        self.kernel[32](out, q, k, v, decay, gate, beta, fa, norm, x, wqkv24, wa, wb24, wbeta24, wz24, gamma, wo24, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, comm_pack_rows, comm_flags, final_output, comm_done)

def specification_TP4MB8():
    """Fixed TP4/MB8/32 AIC; only cache pool extents are dynamic."""
    n = 24
    b = 32
    rows = 8 * b
    p = 128 * n
    beta_width = 16 * ((n + 15) // 16)
    conv_pool = cannbotdsl.Dim('conv_pool')
    tokens = cannbotdsl.Dim('conv_tokens', min=10)
    bf, fp = (dtypes.bfloat16, dtypes.float32)
    return (TensorSpec((rows, HIDDEN_SIZE), bf), *(TensorSpec((rows, p), bf) for _ in range(5)), TensorSpec((rows, beta_width), bf), TensorSpec((rows, 128), bf), TensorSpec((128, 128), fp), TensorSpec((rows, HIDDEN_SIZE), bf), *(TensorSpec((3 * 128 * h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), TensorSpec((128, HIDDEN_SIZE), bf, storage_format='nz'), *(TensorSpec((128 * h, 128), bf, storage_format='nz') for h in (n,)), *(TensorSpec((h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), *(TensorSpec((128 * h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), TensorSpec((128,), fp), *(TensorSpec((HIDDEN_SIZE, 128 * heads), bf, storage_format='nz') for heads in (n,)), TensorSpec((n,), fp), TensorSpec((n, 128), fp), TensorSpec((b, n, 128, 128), fp), TensorSpec((b, 8, n, 128), dtypes.float16), TensorSpec((b, 8, n, 128), dtypes.float16), TensorSpec((b, 8, n, 128), fp), TensorSpec((conv_pool, tokens, 3 * p), bf), TensorSpec((b,), dtypes.int32), TensorSpec((b,), dtypes.int32), TensorSpec((3, n, 4, 128), bf), fp, fp, fp, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, TensorSpec((64, 16), dtypes.int32), TensorSpec((64, HIDDEN_SIZE), bf), TensorSpec((16,), dtypes.int32))
_COMPILED_FNS_TP4MB8 = {}
_LAUNCHES_TP4MB8 = {}

def compiled_entry_TP4MB8(device):
    device = torch.device(device)
    if device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    key = ('megakda_replayssm_unified_dynamic_logical_m', device)
    if key not in _COMPILED_FNS_TP4MB8:
        op = MegaRecurrentKDAReplaySSMKernel_TP4MB8()
        _COMPILED_FNS_TP4MB8[key] = cannbotdsl.compile(op.run, *specification_TP4MB8())
    return _COMPILED_FNS_TP4MB8[key]

def _require_core_stream_TP4MB8(ref, cores):
    if cores not in VALID_CORES:
        raise ValueError('_mc2 requires exactly 32 AIC and 64 AIV')
    info = cannbotdsl.get_platform_info(stream=torch.npu.current_stream(ref.device))
    if int(info.cube_core_num) < cores or int(info.vector_core_num) < 2 * cores:
        raise ValueError(f'stream needs at least {cores} AIC and {2 * cores} AIV')

def _invoke_multicore_launch_TP4MB8(launch, output, call, scalars, geometry):
    b, s, h = map(int, call.hidden_states.shape)
    n = int(call.beta_weight.shape[0])
    weights = (call.qkv_weight, call.decay_a_weight, call.decay_b_weight, call.beta_weight, call.output_gate_weight, call.output_norm_weight, call.output_weight, call.a_log, call.dt_bias)
    scale, lower, eps, cores = scalars
    launch.fn(output, *launch.workspace_views, launch.norm_exchange, call.hidden_states.view(b * s, h), *weights, call.recurrent_state, call.replay_u, call.replay_k, call.replay_decay, call.conv_state, call.conv_indices, call.conv_accepted, _pack_conv_weights(call.conv_weight, n), scale, lower, eps, *geometry, cores, call.pack_rows, call.comm_flags, call.final_output, call.comm_done)

def _prepare_mega_launch_TP4MB8(hidden_states, b, s, n):
    key = (n, b, hidden_states.device)
    launch = _LAUNCHES_TP4MB8.get(key)
    if launch is None:
        widths = (n * 128,) * 5 + ((n + 15) // 16 * 16, 128)
        workspace = torch.empty(b * s * sum(widths), dtype=torch.bfloat16, device=hidden_states.device)
        launch = _CompiledLaunch_Generic(compiled_entry_TP4MB8(hidden_states.device), workspace, _mega_workspace_views(workspace, b * s, widths), torch.empty(128, 128, dtype=torch.float32, device=hidden_states.device))
        _LAUNCHES_TP4MB8[key] = launch
    return launch

class _ReplayCall_TP4MB8(NamedTuple):
    """Host inputs in the unchanged ReplaySSM public argument order."""
    hidden_states: torch.Tensor
    qkv_weight: torch.Tensor
    decay_a_weight: torch.Tensor
    decay_b_weight: torch.Tensor
    beta_weight: torch.Tensor
    output_gate_weight: torch.Tensor
    output_norm_weight: torch.Tensor
    output_weight: torch.Tensor
    conv_weight: torch.Tensor
    conv_state: torch.Tensor
    recurrent_state: torch.Tensor
    replay_u: torch.Tensor
    replay_k: torch.Tensor
    replay_decay: torch.Tensor
    conv_indices: torch.Tensor
    conv_accepted: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    scale: float
    lower_bound: float
    rms_norm_eps: float
    comm_world: int = 8
    pack_world: int = 1
    pack_rows: int = 0
    comm_flags: torch.Tensor = None
    final_output: torch.Tensor = None
    comm_done: torch.Tensor = None

def _validate_replay_call_TP4MB8(call):
    if tuple(call.hidden_states.shape) != (32, 8, 7168) or int(call.beta_weight.shape[0]) != 24 or call.comm_world != 4:
        raise ValueError('Fixed TP4/MB8/S8/N24 producer only')
    if call.pack_rows not in (0, 32) or call.comm_flags is None:
        raise ValueError('Require B4 packing and a fresh flag root')
    shape = _validate_mega_hidden_TP4MB8(call.hidden_states, call.beta_weight)
    batch_size, seq_len, hidden_size, num_heads = shape
    _validate_replay_weights(call.hidden_states, hidden_size, num_heads, call.qkv_weight, call.decay_a_weight, call.decay_b_weight, call.beta_weight, call.output_gate_weight, call.output_norm_weight, call.output_weight, call.conv_weight)
    _validate_replay_state(call.hidden_states, batch_size, seq_len, num_heads, call.conv_state, call.recurrent_state, (call.replay_u, call.replay_k, call.replay_decay), call.a_log, call.dt_bias)
    scalar_values = _validate_runtime_scalars(call.scale, call.lower_bound, call.rms_norm_eps)
    index_tensors = (('conv_state_indices', call.conv_indices), ('conv_num_accepted_tokens', call.conv_accepted))
    _validate_replay_indices(call.hidden_states.device, batch_size, index_tensors)
    launch_cores = _device_block_num_TP4MB8(call.hidden_states)
    return (shape, (*scalar_values, launch_cores))

def _device_block_num_TP4MB8(ref):
    if ref.device.type != 'npu':
        raise ValueError('An NPU tensor is required')
    _require_core_stream_TP4MB8(ref, 32)
    return 32

@jit
def _mc2_publish(flags, chunk):
    cube_sync_block_arrive(PIPE.FIXPIPE, 14, mode=0)
    cube_sync_block_wait(PIPE.S, 14, mode=0)
    if get_block_idx() == 0:
        cube_store_bypass(flags.ptr((chunk, 0)), 1)

class _GridSchedule_TP4MB16:
    """Compile-time branch configuration with one shared KDA wave schedule."""

    def __init__(self, block_num: int, hidden_size: int, num_heads: int):
        self.state_store_l2_cache_ctl = 0
        self.block_num = block_num
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.projection_groups = 8
        self.batch_tile = BATCH_TILE
        self.qkv_block_count = 3 * num_heads
        self.output_gate_block_count = num_heads
        self.beta_block = self.qkv_block_count + num_heads
        self.low_rank_block = self.beta_block + 1
        self.recurrent_wave_count = 2
        self.output_tiles_per_core = {8: 7, 16: 2, 24: 2, 28: 1, 32: 1}[block_num]
        self.output_tile_width = {8: 128, 16: 256, 24: 256, 28: 256, 32: 256}[block_num]
        activation_channel_bytes = 2 * 64 * OPROJ_KC * 2
        self.output_weight_resident = self.output_tile_width * self.output_tiles_per_core * num_heads * TILE * 2 + activation_channel_bytes <= cannbotdsl.get_mem_size('l1')
        self.projection_input_l2_cache_ctl = 0
        self.projection_weight_l2_cache_ctl = 4
        self.output_input_l2_cache_ctl = 0
        self.output_weight_l2_cache_ctl = 0
        self.output_store_l2_cache_ctl = 0
        self.batch_groups: object
        self.seq_len: object
        self.row_count: object
        self.projection_row_block: object
        self.recurrent_wave_rows: object

    @jit
    def _run_qkvg_task(self, projection_stage: ProjectionStage_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, hidden_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, qkv_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind, projection_head, batch_start, batch_count, subblock_idx, k_tiles):
        """Run one complete QKV+Conv or gate projection task."""
        if projection_kind == 0:
            projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, projection_head, k_tiles)
            batches_per_subblock = batch_count // 2
            selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)), data_format='nd')
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    projection = candidate_head // self.num_heads
                    value_head = candidate_head - projection * self.num_heads
                    conv_stage.load_weight(tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                        history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                        if cache_index != 0:
                            state_view = conv_state_gm[cache_index, None, None]
                            for history_row in range(CONV_KERNEL - 1):
                                mem_copy(tile_slice(selected_history, (1, TILE), (local_batch * (CONV_KERNEL - 1) + history_row, 0)), tile_slice(state_view, (1, TILE), (history_offset + history_row, candidate_head)))
            projection_stage.acquire_result()
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index == 0:
                            conv_stage.zero_sequence(local_batch)
                        else:
                            history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                            conv_stage.install_history(history_view)
                            state_view = conv_state_gm[cache_index, None, None]
                            for cache_row in range(2):
                                mem_copy(tile_slice(state_view, (1, TILE), (cache_row, candidate_head)), tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                            conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index != 0:
                            state_view = conv_state_gm[cache_index, None, None]
                            for cache_token in range(self.seq_len):
                                mem_copy(tile_slice(state_view, (1, TILE), (cache_token + 2, candidate_head)), tile_slice(conv_stage.raw_bf16, (1, TILE), (local_batch * self.seq_len + cache_token, 0)))
            vec_sync_all()
            if projection_head < self.num_heads:
                projection_stage.publish_source(tile_slice(q_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)), conv_stage.output_bf16, subblock_idx)
            elif projection_head < 2 * self.num_heads:
                projection_stage.publish_source(tile_slice(k_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head - self.num_heads)), conv_stage.output_bf16, subblock_idx)
            else:
                projection_stage.publish_source(tile_slice(v_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head - 2 * self.num_heads)), conv_stage.output_bf16, subblock_idx)
        else:
            projection_stage.project(hidden_gm, output_gate_weight_gm, projection_head, k_tiles)
            projection_stage.publish(tile_slice(output_gate_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)), subblock_idx)
        vec_sync_all()

    @jit
    def _run_frontend_main_task(self, projection_stage: ProjectionStage_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, low_rank_stage: LowRankDecayStage_TP4MB8, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind, projection_head, batch_start, batch_count, subblock_idx, k_tiles):
        rows = projection_stage.row_capacity
        row_tile = batch_start // batch_count
        hidden_tile = make_tiler((rows, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((rows, self.num_heads * TILE), alignment=(16, 16))
        if projection_kind < 2:
            self._run_qkvg_task(projection_stage, conv_stage, tile_slice(hidden_gm, hidden_tile, (row_tile, 0)), tile_slice(q_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(k_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(v_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(output_gate_workspace_gm, qkv_tile, (row_tile, 0)), qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind, projection_head, batch_start, batch_count, subblock_idx, k_tiles)
        else:
            low_rank_stage.project(tile_slice(decay_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(hidden_gm, hidden_tile, (row_tile, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _prefetch_n384_panel(self, conv_stage: ConvSiluStage_TP4MB8, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index != 0:
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _consume_n384_panel(self, projection_stage: _ResidentN384ProjectionStage_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                if cache_index == 0:
                    conv_stage.zero_sequence(local_batch)
                else:
                    history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                    conv_stage.install_history(history_view)
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)), tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                    conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    mem_copy(tile_slice(state_view[None, 2:2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)), tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

    @jit
    def _consume_n384_triplet(self, projection_stage: _ResidentN384ProjectionStage_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx):
        history0 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (0, 0))
        history1 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (1, 0))
        history2 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (2, 0))
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(conv_stage, history0, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 0)
        self._prefetch_n384_panel(conv_stage, history1, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 1)
        self._prefetch_n384_panel(conv_stage, history2, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 2)
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(projection_stage, conv_stage, history0, weight0, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 0)
        projection_stage.acquire_result1()
        self._consume_n384_panel(projection_stage, conv_stage, history1, weight1, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 1)
        projection_stage.acquire_result2()
        self._consume_n384_panel(projection_stage, conv_stage, history2, weight2, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 2)

    @jit
    def _frontend_adaptive_n384(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        """Balance every group's eight M128xN384 tasks across the launch grid."""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        task_count = self.batch_groups * self.projection_groups
        batches_per_subblock = BATCH_TILE // 2
        for task_idx in range(block_idx, task_count, block_num):
            n_macro = task_idx // self.batch_groups
            m_group = task_idx - n_macro * self.batch_groups
            batch_base = m_group * BATCH_TILE + subblock_idx * batches_per_subblock
            onchip_rewind(reset_sync_id=True)
            if n_macro == 7 and task_count <= block_num:
                projection_stage = GateDecayProjectionStage_TP4MB8(self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                projection_stage.matmul_hidden3_fa(hidden_gm, output_gate_weight_gm, fa_weight_gm, m_group, k_tiles)
                projection_stage.publish_gate(output_gate_workspace_gm, m_group, subblock_idx)
                projection_stage.project_fb(decay_workspace_gm, fb_weight_gm, m_group, subblock_idx)
            else:
                projection_stage = _ResidentN384ProjectionStage_TP4MB8(self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                conv_stage = ConvSiluStage_TP4MB8(self.seq_len, TILE // 2)
                selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * batches_per_subblock * (CONV_KERNEL - 1), TILE)), data_format='nd')
                if n_macro < 6:
                    projection_stage.matmul_hidden3(hidden_gm, qkv_weight_gm, m_group, n_macro, k_tiles)
                else:
                    projection_stage.matmul_hidden3(hidden_gm, output_gate_weight_gm, m_group, n_macro - 6, k_tiles)
                self._consume_n384_triplet(projection_stage, conv_stage, selected_history, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx)

    @jit
    def _frontend_adaptive_auxiliary(self, decay_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor):
        """Place Beta and multi-wave decay tasks on the lightest AICs."""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        task_count = self.batch_groups * 8
        extra_task_cores = task_count % block_num
        aux_start = block_num - 8 if extra_task_cores == 0 else extra_task_cores
        aux_slot = (block_idx - aux_start + block_num) % block_num
        auxiliary_count = self.batch_groups if task_count <= block_num else 2 * self.batch_groups
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        for auxiliary_idx in range(aux_slot, auxiliary_count, block_num):
            onchip_rewind(reset_sync_id=True)
            if auxiliary_idx < self.batch_groups:
                m_group = auxiliary_idx
                beta_stage = ProjectionStage_TP4MB8(row_count=TILE, row_capacity=TILE, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
                beta_stage.project_to_gm(tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)), beta_weight_gm, tile_slice(beta_workspace_gm, (TILE, BETA_TILE), (m_group, 0)), 0, k_tiles)
                vec_sync_all()
            else:
                m_group = auxiliary_idx - self.batch_groups
                projection_stage = ProjectionStage_TP4MB8(row_count=TILE, row_capacity=TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
                low_rank_stage = LowRankDecayStage_TP4MB8(projection_stage, self.num_heads)
                low_rank_stage.project(tile_slice(decay_workspace_gm, (TILE, self.num_heads * TILE), (m_group, 0)), tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _frontend_tail(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        """Exact host-model task order; cores progress without a grid barrier."""
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        groups = replay_decay_gm.shape[0] // 16
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        frontend_weight_l2_cache_ctl = 1
        full_qkv_count = 32 if groups == 2 else groups * 18
        full_gate_count = 0 if groups == 2 else 7 if groups == 3 else 20
        full_stage = ProjectionStage_TP4MB8(row_count=128, row_capacity=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
        full_conv = ConvSiluStage_TP4MB8(8, 64, row_capacity=64)
        full_decay = LowRankDecayStage_TP4MB8(full_stage, self.num_heads)
        for local_round in range(groups - 1):
            ordinal = local_round * 32 + block_idx
            projection_kind = 0
            logical = ordinal
            if ordinal >= full_qkv_count:
                projection_kind = 1
                logical = ordinal - full_qkv_count
                if logical >= full_gate_count:
                    projection_kind = 2
                    logical = logical - full_gate_count
            projection_head = logical // groups
            group = logical % groups
            self._run_frontend_main_task(full_stage, full_conv, full_decay, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind, projection_head, group * 16, 16, subblock_idx, k_tiles)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        if groups == 2 or (groups == 3 and block_idx < 12):
            half_stage = ProjectionStage_TP4MB8(row_count=64, row_capacity=64, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            half_conv = ConvSiluStage_TP4MB8(8, 32, row_capacity=32)
            half_decay = LowRankDecayStage_TP4MB8(half_stage, self.num_heads)
            projection_kind = 1
            logical = block_idx // 2 + 7
            if groups == 2:
                if block_idx < 8:
                    projection_kind = 0
                    logical = block_idx // 2 + 32
                elif block_idx < 28:
                    logical = (block_idx - 8) // 2
                else:
                    projection_kind = 2
                    logical = (block_idx - 28) // 2
            projection_head = logical // groups
            group = logical % groups
            batch_start = group * 16 + block_idx % 2 * 8
            self._run_frontend_main_task(half_stage, half_conv, half_decay, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind, projection_head, batch_start, 8, subblock_idx, k_tiles)
            cube_sync_all()
            vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        quarter_core = 0 if groups == 2 else 12 if groups == 3 else 8
        quarter_count = 8 if groups == 2 else 20 if groups == 3 else 16
        if block_idx >= quarter_core and block_idx < quarter_core + quarter_count:
            quarter_stage = ProjectionStage_TP4MB8(row_count=32, row_capacity=32, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            piece = block_idx - quarter_core
            first_gate = 10 if groups == 2 else 13 if groups == 3 else 20
            logical = first_gate + piece // 4
            projection_head = logical // groups
            group = logical % groups
            row_tile = group * 4 + piece % 4
            quarter_stage.project(tile_slice(hidden_gm, (32, self.hidden_size), (row_tile, 0)), output_gate_weight_gm, projection_head, k_tiles)
            quarter_stage.publish(tile_slice(output_gate_workspace_gm, (32, TILE), (row_tile, projection_head)), subblock_idx)
            cube_sync_all()
            vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        beta_group = -1
        if groups == 2:
            if block_idx >= 8 and block_idx < 10:
                beta_group = block_idx - 8
        elif groups == 3:
            if block_idx >= 12 and block_idx <= 20 and (block_idx % 4 == 0):
                beta_group = (block_idx - 12) // 4
        elif block_idx >= 24 and block_idx < 28:
            beta_group = block_idx - 24
        if beta_group >= 0:
            beta_stage = ProjectionStage_TP4MB8(row_count=128, row_capacity=128, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            beta_stage.project_to_gm(tile_slice(hidden_gm, (128, self.hidden_size), (beta_group, 0)), beta_weight_gm, tile_slice(beta_workspace_gm, (128, BETA_TILE), (beta_group, 0)), 0, k_tiles)

    @jit
    def _frontend_flat_m128(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        block_num = self.block_num
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        groups = replay_decay_gm.shape[0] // BATCH_TILE
        task_count = groups * 24
        round_count = ceil_div(task_count, block_num)
        hidden_tile = make_tiler((128, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((128, self.num_heads * TILE), alignment=(16, 16))
        beta_tile = make_tiler((128, BETA_TILE), alignment=(16, 16))
        projection_stage = ProjectionStage_TP4MB8(row_count=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl, row_capacity=128)
        conv_stage = ConvSiluStage_TP4MB8(self.seq_len, 64, row_capacity=64)
        for local_round in range(round_count):
            task = local_round * block_num + block_idx
            if task < task_count:
                group = task // 24
                projection = task - group * 24
                batch_start = group * 16
                self._run_qkvg_task(projection_stage, conv_stage, tile_slice(hidden_gm, hidden_tile, (group, 0)), tile_slice(q_workspace_gm, qkv_tile, (group, 0)), tile_slice(k_workspace_gm, qkv_tile, (group, 0)), tile_slice(v_workspace_gm, qkv_tile, (group, 0)), tile_slice(output_gate_workspace_gm, qkv_tile, (group, 0)), qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind=0 if projection < 18 else 1, projection_head=projection if projection < 18 else projection - 18, batch_start=batch_start, batch_count=16, subblock_idx=subblock_idx, k_tiles=k_tiles)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        aux_kind = -1
        aux_group = 0
        tail_tasks = task_count % get_block_num()
        aux_start = 2 if tail_tasks == 0 else tail_tasks + 2
        beta_gap = groups if tail_tasks == 0 else 0
        beta_start = aux_start + groups + beta_gap
        if block_idx >= aux_start and block_idx < aux_start + groups:
            aux_kind = 0
            aux_group = block_idx - aux_start
        elif block_idx >= beta_start and block_idx < beta_start + groups:
            aux_kind = 1
            aux_group = block_idx - beta_start
        if aux_kind == 0:
            auxiliary_stage = ProjectionStage_TP4MB8(row_count=128, row_capacity=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
            low_rank_stage = LowRankDecayStage_TP4MB8(auxiliary_stage, self.num_heads)
            low_rank_stage.project(tile_slice(decay_workspace_gm, qkv_tile, (aux_group, 0)), tile_slice(hidden_gm, hidden_tile, (aux_group, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)
        elif aux_kind == 1:
            beta_stage = ProjectionStage_TP4MB8(row_count=128, row_capacity=128, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
            beta_stage.project_to_gm(tile_slice(hidden_gm, hidden_tile, (aux_group, 0)), beta_weight_gm, tile_slice(beta_workspace_gm, beta_tile, (aux_group, 0)), 0, k_tiles)

    @jit
    def _frontend_24_single_group(self, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm):
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if block_idx < 18:
            vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
            projection_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
            conv_stage = ConvSiluStage_TP4MB8(self.seq_len, self.projection_row_block)
            self._run_qkvg_task(projection_stage, conv_stage, hidden_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, 0, block_idx, 0, BATCH_TILE, subblock_idx, k_tiles)
            vec_sync_block_wait(PIPE.S, 0, mode=0)
            vec_sync_block_wait(PIPE.S, 3, mode=0)
            vec_sync_block_wait(PIPE.S, 4, mode=0)
        else:
            onchip_rewind(reset_sync_id=True)
            if block_idx < 23:
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 1, mode=2)
                cube_sync_block_wait(PIPE.S, 1, mode=2)
                projection_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                first_kc = (block_idx - 18) * 6 if block_idx < 21 else 18 + (block_idx - 21) * 5
                kc_count = 6 if block_idx < 21 else 5
                accumulator = projection_stage.l0c.next_write().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format)
                for local_kc in range(kc_count):
                    kc = first_kc + local_kc
                    a_slot = projection_stage.a_l1.next_write().reinterpret(layout=projection_stage._mc2_a_l1_layout, data_format=projection_stage._mc2_a_l1_format)
                    b_slot = projection_stage.b_l1.next_write().reinterpret(layout=projection_stage._mc2_b_l1_layout, data_format=projection_stage._mc2_b_l1_format)
                    mem_copy(a_slot, tile_slice(hidden_gm, (128, 256), (0, kc)), options=copy_options(l2_cache_ctl=self.projection_input_l2_cache_ctl))
                    mem_copy(b_slot, tile_slice(fa_weight_gm, (128, 256), (0, kc)), options=copy_options(l2_cache_ctl=self.projection_weight_l2_cache_ctl))
                    for ks in range(2):
                        a_input = projection_stage.l0a.next_write().reinterpret(layout=projection_stage._mc2_l0a_layout, data_format=projection_stage._mc2_l0a_format)
                        b_input = projection_stage.l0b.next_write().reinterpret(layout=projection_stage._mc2_l0b_layout, data_format=projection_stage._mc2_l0b_format)
                        mem_copy(a_input, tile_slice(a_slot, (128, 128), (0, ks)))
                        mem_copy(b_input, tile_slice(b_slot, (128, 128), (0, ks)))
                        matmul(accumulator, a_input, b_input, init=local_kc == 0 and ks == 0)
                mem_copy(norm_exchange_gm, projection_stage.l0c.next_read().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format), options=copy_options(atomic_add=True))
                cube_sync_block_arrive(PIPE.FIXPIPE, 2, mode=2)
                vec_sync_block_wait(PIPE.S, 2, mode=2)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                projection_stage.project(hidden_gm, output_gate_weight_gm, block_idx - 18, k_tiles)
                projection_stage.publish(tile_slice(output_gate_workspace_gm, (128, 128), (0, block_idx - 18)), subblock_idx)
                vec_sync_all()
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                f_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.row_count, 128)), data_format='nz')
                fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (block_idx - 18, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(tile_slice(decay_workspace_gm, (128, 128), (0, block_idx - 18)), projection_stage.l0c.next_read().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format))
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 3, mode=0)
            else:
                acc_half = Buffer(MemLoc.UB, dtypes.float32, make_layout((64, 128)), data_format='nd').reinterpret(layout=make_layout((self.projection_row_block, 128)), data_format='nd')
                f_half = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((64, 128)), data_format='nd').reinterpret(layout=make_layout((self.projection_row_block, 128)), data_format='nd')
                with vf(mode='simd'):
                    full, _ = update_mask(VL, elem_bits=32)
                    zero = vdups(0.0, dtypes.float32, mask=full)
                    for segment in range(self.projection_row_block * 128 // VL):
                        vstore(acc_half, segment * VL, zero, full)
                vec_sync_all()
                mem_copy(tile_slice(norm_exchange_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)), (subblock_idx, 0)), acc_half)
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 3, mode=0)
                mem_copy(acc_half, tile_slice(norm_exchange_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)), (subblock_idx, 0)))
                vec_sync_all()
                with vf(mode='simd'):
                    full, _ = update_mask(VL, elem_bits=32)
                    for segment in range(self.projection_row_block * 128 // VL):
                        offset = segment * VL
                        value = vcast(vload(acc_half, offset), dtypes.bfloat16, mask=full)
                        vstore_pack(f_half, offset, value, full, pack_mode=PackMode.B32_TO_B16)
                vec_sync_all()
                mem_copy(tile_slice(fa_workspace_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)), (subblock_idx, 0)), f_half)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                fused = BetaZSharedStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                fused.project(hidden_gm, output_gate_weight_gm, beta_weight_gm, tile_slice(output_gate_workspace_gm, (128, 128), (0, 5)), beta_workspace_gm, subblock_idx)
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                onchip_rewind(reset_sync_id=True)
                projection_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                f_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.row_count, 128)), data_format='nz')
                fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (5, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(tile_slice(decay_workspace_gm, (128, 128), (0, 5)), projection_stage.l0c.next_read().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format))
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 0, mode=0)

    @jit
    def _frontend_large(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.row_count = hidden_gm.shape[0]
        self.projection_row_block = self.row_count // 2
        self.recurrent_wave_rows = self.row_count // self.recurrent_wave_count
        batches_per_subblock = self.batch_tile // 2
        block_idx = get_block_idx()
        block_num = get_block_num()
        subblock_idx = get_subblock_id()
        n_tiles = self.qkv_block_count
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = group_idx * 9 + local_idx if local_idx < 9 else 18 + group_idx * 3 + local_idx - 9 if local_idx < 12 else 24 + group_idx if local_idx == 12 else 26 + group_idx * 3 + local_idx - 13
        if block_idx == self.beta_block:
            beta_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl, tile_width=BETA_TILE)
            beta_stage.project_to_gm(hidden_gm, beta_weight_gm, beta_workspace_gm, 0, k_tiles)
        else:
            onchip_rewind(reset_sync_id=True)
            projection_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
            low_rank_stage = LowRankDecayStage_TP4MB8(projection_stage, self.num_heads)
            conv_stage = ConvSiluStage_TP4MB8(self.seq_len, self.projection_row_block)
            selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)), data_format='nd')
            for n_idx in range(block_idx, n_tiles, block_num):
                projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, n_idx, k_tiles)
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        value_head = projection_head - projection * self.num_heads
                        channel_tile = projection * self.num_heads + value_head
                        conv_stage.load_weight(tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                            history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                            if cache_index != 0:
                                state_view = conv_state_gm[cache_index, None, None]
                                for history_row in range(CONV_KERNEL - 1):
                                    mem_copy(tile_slice(selected_history, (1, TILE), (local_batch * (CONV_KERNEL - 1) + history_row, 0)), tile_slice(state_view, (1, TILE), (history_offset + history_row, channel_tile)))
                projection_stage.acquire_result()
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            if cache_index == 0:
                                conv_stage.zero_sequence(local_batch)
                            else:
                                history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                                conv_stage.install_history(history_view)
                                state_view = conv_state_gm[cache_index, None, None]
                                for cache_row in range(2):
                                    mem_copy(tile_slice(state_view, (1, TILE), (cache_row, projection_head)), tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                                conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            if cache_index != 0:
                                state_view = conv_state_gm[cache_index, None, None]
                                for cache_token in range(self.seq_len):
                                    mem_copy(tile_slice(state_view, (1, TILE), (cache_token + 2, projection_head)), tile_slice(conv_stage.raw_bf16, (1, TILE), (local_batch * self.seq_len + cache_token, 0)))
                vec_sync_all()
                if n_idx < self.num_heads:
                    projection_stage.publish_source(tile_slice(q_workspace_gm, (128, TILE), (0, n_idx)), conv_stage.output_bf16, subblock_idx)
                elif n_idx < 2 * self.num_heads:
                    projection_stage.publish_source(tile_slice(k_workspace_gm, (128, TILE), (0, n_idx - self.num_heads)), conv_stage.output_bf16, subblock_idx)
                else:
                    projection_stage.publish_source(tile_slice(v_workspace_gm, (128, TILE), (0, n_idx - 2 * self.num_heads)), conv_stage.output_bf16, subblock_idx)
            if block_idx >= self.qkv_block_count and block_idx < self.beta_block:
                output_head = block_idx - self.qkv_block_count
                projection_stage.project(hidden_gm, output_gate_weight_gm, output_head, k_tiles)
                projection_stage.publish(tile_slice(output_gate_workspace_gm, (128, TILE), (0, output_head)), subblock_idx)
            if block_idx == self.low_rank_block:
                low_rank_stage.project(decay_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _execute_compact_s8(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = replay_decay_gm.shape[0] // BATCH_TILE
        self.seq_len = 8
        self.row_count = replay_decay_gm.shape[0] * self.seq_len
        self.projection_row_block = self.row_count // 2
        recurrent_items = replay_decay_gm.shape[0] * self.num_heads
        recurrent_lanes = min(48, 2 * self.block_num)
        recurrent_wave_count = ceil_div(recurrent_items, recurrent_lanes)
        self.recurrent_wave_rows = self.row_count // recurrent_wave_count
        if const_expr(self.block_num == 24):
            self._frontend_24_single_group(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        else:
            self._frontend_large(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        state_row_block = TILE
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = group_idx * 12 + local_idx if local_idx < 12 else 24 + group_idx * 4 + local_idx - 12
        recurrent_active = block_idx < recurrent_lanes // 2
        recurrent_stage = RecurrentKDAStage(state_row_block, self.num_heads, state_key_unroll=KDA_STATE_KEY_UNROLL, state_update_unroll=KDA_STATE_UPDATE_UNROLL)
        output_gate_stage = OutputGateStage()
        output_projection_stage = _TiledOutputProjectionStage_TP4MB8(self.output_tile_width, self.recurrent_wave_rows, kc=OPROJ_KS * 2 if self.output_weight_resident else OPROJ_KC, tiles_per_core=self.output_tiles_per_core, resident_input=False, resident_weight=self.output_weight_resident, tile_stride=24 if self.block_num == 24 else 1, l0c_depth=2 if self.block_num == 24 else 1)
        if const_expr(self.output_weight_resident):
            output_projection_stage.prefetch_weight(o_proj_weight_gm)
        if recurrent_active:
            recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
            output_gate_stage.load_gamma(output_norm_weight_gm)
        for wave in range(recurrent_wave_count):
            item_start = wave * recurrent_lanes + block_idx * 2 + subblock_idx
            item_count = 1
            if recurrent_active:
                run_recurrent_wave_Generic(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, item_start, item_start + item_count, replay_decay_gm.shape[0], self.seq_len, self.num_heads, state_row_block, scale_value, lower_bound, rms_norm_eps, nb_group_batch=self.recurrent_wave_rows // self.seq_len)
            publish_batch_group_vector_grid_to_cube(3 + wave * 2, 4 + wave * 2)
            output_projection_stage.project(out_gm, q_workspace_gm, o_proj_weight_gm, self.num_heads, wave)

    @jit
    def _run_backend_stream(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        batch_size = replay_decay_gm.shape[0]
        total = batch_size * 6
        slot_capacity = 2 * get_block_num()
        slot_count = ceil_div(total, slot_capacity)
        chunk_rows = 8 * self.seq_len
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        recurrent_stage = RecurrentKDAStage(TILE, self.num_heads, state_key_unroll=KDA_STATE_KEY_UNROLL, state_update_unroll=KDA_STATE_UPDATE_UNROLL)
        output_gate_stage = OutputGateStage()
        if const_expr(self.block_num == 8):
            output_projection_stage = _TiledOutputProjectionStage_TP4MB8(self.output_tile_width, chunk_rows, kc=384, tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=True, resident_weight=False, tile_stride=1, l0c_depth=2)
        elif const_expr(self.block_num == 16 or self.block_num == 24):
            output_projection_stage = _TiledOutputProjectionStage_TP4MB8(self.output_tile_width, chunk_rows, kc=384, tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=False, resident_weight=False, tile_stride=self.block_num, l0c_depth=2)
        else:
            output_projection_stage = _TiledOutputProjectionStage_TP4MB8(self.output_tile_width, chunk_rows, kc=384, tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=False, resident_weight=True, tile_stride=1, l0c_depth=1)
        output_projection_stage.prefetch_weight(o_proj_weight_gm)
        recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
        output_gate_stage.load_gamma(output_norm_weight_gm)
        first_item = block_idx * 2 + subblock_idx
        if first_item < total:
            prefetch_recurrent_item_Generic(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, first_item, batch_size, self.seq_len, 6, TILE, nb_group_batch=chunk_rows // self.seq_len)
            prefetch_recurrent_state_Generic(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, first_item, batch_size, self.seq_len, 6, TILE, nb_group_batch=chunk_rows // self.seq_len)
        for slot in range(slot_count):
            item = slot * slot_capacity + block_idx * 2 + subblock_idx
            if item < total:
                run_recurrent_wave_Generic(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, item, item + 1, batch_size, self.seq_len, 6, TILE, scale_value, lower_bound, rms_norm_eps, defer_final_snapshot=True, first_inputs_prefetched=True, first_state_prefetched=True, next_item_stride=2 * self.block_num, nb_group_batch=chunk_rows // self.seq_len)
            completed_before = slot * slot_capacity if slot * slot_capacity < total else total
            completed_after = (slot + 1) * slot_capacity if (slot + 1) * slot_capacity < total else total
            ready_before = completed_before // 48
            ready_after = completed_after // 48
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                output_projection_stage.project(out_gm, q_workspace_gm, o_proj_weight_gm, k_tiles=6, row_tile=chunk)
            onchip_rewind(reset_sync_id=True)

    @jit
    def _execute_task_pool_s8(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = replay_decay_gm.shape[0] // BATCH_TILE
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        self.recurrent_wave_rows = 64
        n384_task_count = self.batch_groups * 8
        use_n384 = n384_task_count * 4 >= self.block_num * 3
        use_32core_g2_tail = self.batch_groups == 2 and self.block_num == 32
        if use_n384:
            onchip_rewind(reset_sync_id=True)
            self._frontend_adaptive_n384(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            self._frontend_adaptive_auxiliary(decay_workspace_gm, beta_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm)
        elif use_32core_g2_tail:
            onchip_rewind(reset_sync_id=True)
            self._frontend_tail(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        else:
            onchip_rewind(reset_sync_id=True)
            self._frontend_flat_m128(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self._run_backend_stream(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)

    @jit
    def execute(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        execution_args = (out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)
        batch_groups = replay_decay_gm.shape[0] // BATCH_TILE
        frontend_panel_tasks = batch_groups * (self.qkv_block_count + self.output_gate_block_count)
        if const_expr(self.block_num >= 24) and frontend_panel_tasks <= self.block_num:
            self._execute_compact_s8(*execution_args)
        else:
            self._execute_task_pool_s8(*execution_args)

class OutputProjectionStage_TP4MB16:
    """Shared output projection with compile-time tile mapping and buffer sizes."""

    def __init__(self, tile_width: int=128, row_count: int=TILE, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0, store_l2_cache_ctl: int=0, tiles_per_core: int=2, *, kc: int=OPROJ_KC, resident_input: bool=False, resident_weight: bool=False, tile_stride: int=1, l0c_depth: int=1, row_capacity: int=64, num_heads: int=6, allow_tail: bool=False):
        self.allow_tail = bool(allow_tail)
        self.num_heads = int(num_heads)
        self.tiles_per_core = int(tiles_per_core)
        self.tile_width = int(tile_width)
        self.row_count = row_count
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.store_l2_cache_ctl = int(store_l2_cache_ctl)
        self.kc = int(kc)
        self.resident_input = resident_input
        self.resident_weight = resident_weight
        self.tile_stride = int(tile_stride)
        self.row_capacity = int(row_capacity)
        self.ks = OPROJ_KS
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.resident_weight_rows, self.num_heads * TILE)), data_format='nz')
        else:
            self._mc2_b_l1_layout = make_layout((self.tile_width, self.kc))
            self._mc2_b_l1_format = 'nz'
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, self.kc)), depth=2, data_format='nz')
        self._mc2_a_l1_layout = make_layout((self.row_count, self.num_heads * TILE if self.resident_input else self.kc))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity, self.num_heads * TILE if self.resident_input else self.kc)), depth=1 if self.resident_input else 2, data_format='nz')
        self._mc2_l0a_layout = make_layout((self.row_count, self.ks))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity, self.ks)), depth=2, data_format='nz')
        self._mc2_l0b_layout = make_layout((self.tile_width, self.ks))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, self.ks)), depth=2, data_format='nz')
        self._mc2_l0c_layout = make_layout((self.row_count, self.tile_width))
        self._mc2_l0c_format = 'nz'
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity, self.tile_width)), depth=l0c_depth, data_format='nz')

    @jit
    def prefetch_weight(self, weight_gm: Tensor):
        """Keep this AIC's complete output-width-by-K768 Weight-NZ shard in L1."""
        if const_expr(self.resident_weight):
            resident_shards = ceil_div(weight_gm.shape[0], self.resident_weight_rows)
            if get_block_idx() < resident_shards:
                mem_copy(self.b_l1, tile_slice(weight_gm, (self.resident_weight_rows, self.num_heads * TILE), (get_block_idx(), 0)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def project(self, out_gm: Tensor, gated_workspace_gm: Tensor, weight_gm: Tensor, k_tiles: int, row_tile: int):
        """Compute each AIC's assigned output tiles."""
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        wave_end = wave_start + self.row_count
        if const_expr(self.allow_tail):
            if wave_end > out_gm.shape[0]:
                wave_end = out_gm.shape[0]
        valid = wave_end - wave_start
        gated_wave = gated_workspace_gm[wave_start:wave_end, None]
        out_wave = out_gm[wave_start:wave_end, None]
        if const_expr(self.resident_input):
            resident_a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
            mem_copy(resident_a, tile_slice(gated_wave, (self.row_capacity, self.num_heads * TILE), (0, 0)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
        first_tile = get_block_idx() * self.tiles_per_core
        for local_tile in range(self.tiles_per_core):
            if const_expr(self.resident_input):
                output_tile = get_block_idx() * self.tiles_per_core + local_tile
            elif const_expr(self.tile_stride != 1):
                output_tile = get_block_idx() + local_tile * self.tile_stride
            else:
                output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
                for kc_idx in range(k_tiles * TILE // self.kc):
                    if const_expr(self.resident_input):
                        a_panel = tile_slice(resident_a, (self.row_capacity, self.kc), (0, kc_idx))
                    else:
                        a_panel = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
                        if const_expr(self.allow_tail):
                            mem_copy(a_panel[0:valid, None], gated_wave[None, kc_idx * self.kc:(kc_idx + 1) * self.kc], options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                        else:
                            mem_copy(a_panel, tile_slice(gated_wave, (self.row_capacity, self.kc), (0, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                    if const_expr(self.resident_weight):
                        b_panel = tile_slice(self.b_l1, (self.tile_width, self.kc), (local_tile, kc_idx))
                    else:
                        b_panel = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
                        mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                        mem_copy(l0a_slot, tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks_idx)))
                        l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                        mem_copy(l0b_slot, tile_slice(b_panel, (self.tile_width, self.ks), (0, ks_idx)))
                        matmul(accumulator, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if const_expr(self.allow_tail):
                    if valid < self.row_count:
                        for row in range(valid // 32):
                            mem_copy(tile_slice(out_wave, (32, self.tile_width), (row, output_tile)), tile_slice(accumulator, (32, self.tile_width), (row, 0)), options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))
                    else:
                        mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator, options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))
                else:
                    mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator, options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))

class TPSchedule_TP4MB16(_GridSchedule_TP4MB16):

    def __init__(self, num_heads, rows, auxiliary_rows, publish_rows, config):
        super().__init__(32, HIDDEN_SIZE, num_heads)
        self.main_rows = rows
        self.auxiliary_rows = auxiliary_rows
        self.publish_rows = publish_rows
        self.config = config
        self.seq_len = 8

    @jit
    def _consume_n384_panel(self, projection_stage: _BaseProjection384_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    if cache_index == 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                        conv_stage.install_history(history_view)
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)), tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                        conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(tile_slice(state_view[None, 2:2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)), tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

    @jit
    def _prefetch_n256_panel(self, conv_stage: ConvSiluStage_TP4MB8, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index != 0:
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def frontend_main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc):
        groups = ceil_div(x.shape[0], self.main_rows) if const_expr(self.config.ragged_main) else x.shape[0] // self.main_rows
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            batches = self.main_rows // 16
            for task in range(get_block_idx(), task_count, 32):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection256_TP4MB8(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.config.main_weight_l2_cache_ctl
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.main_rows // 2)
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((2 * batches * 3, 128)), data_format='nd')
                batch_base = group * (self.main_rows // 8) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.num_heads // 2)
                h0 = tile_slice(history, (batches * 3, 128), (0, 0))
                h1 = tile_slice(history, (batches * 3, 128), (1, 0))
                self._prefetch_n256_panel(convolution, h0, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 0)
                self._prefetch_n256_panel(convolution, h1, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 1)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, h0, tile_slice(convolution.weight, (4, 128), (0, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2)
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, h1, tile_slice(convolution.weight, (4, 128), (1, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2 + 1)
        elif const_expr(self.config.main_width == 384):
            task_count = groups * (4 * self.num_heads // 3)
            for task in range(get_block_idx(), task_count, CORE_NUM):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection384_TP4MB8(self.main_rows, 0, self.config.main_weight_l2_cache_ctl)
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.main_rows // 2)
                batches = self.main_rows // 16
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * batches * 3, TILE)), data_format='nd')
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(projection, convolution, history, q, k, v, gate, conv, conv_indices, conv_accepted, wc, group, macro, group * (self.main_rows // 8) + subblock * batches, batches, subblock)
        else:
            for task in range(get_block_idx(), groups * 4 * self.num_heads, CORE_NUM):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage_TP4MB8(self.main_rows, 0, self.config.main_weight_l2_cache_ctl, row_capacity=self.main_rows)
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.main_rows // 2)
                self._run_qkvg_task(projection, convolution, tile_slice(x, (self.main_rows, HIDDEN_SIZE), (group, 0)), tile_slice(q, (self.main_rows, self.num_heads * TILE), (group, 0)), tile_slice(k, (self.main_rows, self.num_heads * TILE), (group, 0)), tile_slice(v, (self.main_rows, self.num_heads * TILE), (group, 0)), tile_slice(gate, (self.main_rows, self.num_heads * TILE), (group, 0)), wqkv, wz, conv, conv_indices, conv_accepted, wc, 0 if head < 3 * self.num_heads else 1, head if head < 3 * self.num_heads else head - 3 * self.num_heads, group * (self.main_rows // 8), self.main_rows // 8, subblock, 56)

    @jit
    def frontend_auxiliary_partitioned(self, decay, beta, fa, x, wa, wb, wbeta):
        groups = x.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * (1 + 128 // self.config.fa_width), 32):
            onchip_rewind(reset_sync_id=True)
            group = task % groups
            part = task // groups
            hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
            if part == 0:
                stage = BetaProjectionStage_TP4MB8(self.auxiliary_rows, 0, 0, tile_width=(self.num_heads + 15) // 16 * 16, row_capacity=self.auxiliary_rows)
                stage.project_to_gm(hidden, wbeta, tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
            else:
                if const_expr(self.config.fa_width <= 32):
                    stage = FaResident_TP4MB8(self.auxiliary_rows, 0, 0, tile_width=self.config.fa_width, row_capacity=self.auxiliary_rows)
                else:
                    stage = ProjectionStage_TP4MB8(self.auxiliary_rows, 0, 0, tile_width=self.config.fa_width, row_capacity=self.auxiliary_rows)
                stage.project_to_gm(hidden, tile_slice(wa, (self.config.fa_width, HIDDEN_SIZE), (part - 1, 0)), tile_slice(fa, (self.auxiliary_rows, self.config.fa_width), (group, part - 1)), 0, 56)
            vec_sync_all()

    @jit
    def frontend_auxiliary(self, decay, beta, fa, x, wa, wb, wbeta):
        groups = x.shape[0] // self.auxiliary_rows
        if groups * (1 + 128 // self.config.fa_width) <= CORE_NUM:
            self._frontend_auxiliary_concurrent(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self._frontend_auxiliary_separate(decay, beta, fa, x, wa, wb, wbeta)

    @jit
    def _frontend_auxiliary_concurrent(self, decay, beta, fa, x, wa, wb, wbeta):
        if const_expr(self.config.fa_width != 128):
            self.frontend_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for task in range(get_block_idx(), 2 * groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                group = task % groups
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                if task < groups:
                    stage = BetaProjectionStage_TP4MB8(self.auxiliary_rows, 0, 4, tile_width=(self.num_heads + 15) // 16 * 16, row_capacity=self.auxiliary_rows)
                    stage.project_to_gm(hidden, wbeta, tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
                    vec_sync_all()
                else:
                    stage = ProjectionStage_TP4MB8(self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows)
                    if const_expr(self.config.split_fb):
                        stage.project_to_gm(hidden, wa, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)), 0, 56)
                        vec_sync_all()
                    else:
                        low_rank = LowRankDecayStage_TP4MB8(stage, self.num_heads)
                        low_rank.project(tile_slice(decay, (self.auxiliary_rows, self.num_heads * TILE), (group, 0)), hidden, wa, wb, 56, subblock)

    @jit
    def _frontend_auxiliary_separate(self, decay, beta, fa, x, wa, wb, wbeta):
        if const_expr(self.config.fa_width != 128):
            self.frontend_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = BetaProjectionStage_TP4MB8(self.auxiliary_rows, 0, 4, tile_width=(self.num_heads + 15) // 16 * 16, row_capacity=self.auxiliary_rows)
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                stage.project_to_gm(hidden, wbeta, tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
                vec_sync_all()
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = ProjectionStage_TP4MB8(self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows)
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                if const_expr(self.config.split_fb):
                    stage.project_to_gm(hidden, wa, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)), 0, 56)
                    vec_sync_all()
                else:
                    low_rank = LowRankDecayStage_TP4MB8(stage, self.num_heads)
                    low_rank.project(tile_slice(decay, (self.auxiliary_rows, self.num_heads * TILE), (group, 0)), hidden, wa, wb, 56, subblock)

    @jit
    def frontend_fb(self, decay, fa, wb):
        groups = fa.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * self.num_heads, CORE_NUM):
            group = task // self.num_heads
            head = task % self.num_heads
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage_TP4MB8(self.auxiliary_rows, 0, 0, row_capacity=self.auxiliary_rows)
            a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.auxiliary_rows, TILE)), depth=1, data_format='nz').next_write()
            b = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1, data_format='nz').next_write()
            mem_copy(a, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)))
            mem_copy(b, tile_slice(wb, (TILE, TILE), (head, 0)))
            stage.matmul_resident(a, b)
            stage.publish_result(tile_slice(decay, (self.auxiliary_rows, TILE), (group, head)))
            vec_sync_all()

    @jit
    def _configure_recurrent(self, _recurrent_stage):
        """Static schedules use the policies installed by the stage constructor."""
        return

    @jit
    def backend(self, out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps):
        total = replay_decay.shape[0] * self.num_heads
        slots = ceil_div(total, 64)
        recurrent = RecurrentStage(128, self.num_heads, self.config)
        self._configure_recurrent(recurrent)
        output_gate = OutputGateStage()
        resident = self.config.resident_output_weight and self.num_heads == 6
        kc = 384 if self.publish_rows <= 64 else 256
        if self.publish_rows == 256 and resident:
            kc = 128
        output = OutputProjectionStage_TP4MB16(256, self.publish_rows, kc=kc, tiles_per_core=1, resident_weight=resident, row_capacity=self.publish_rows, num_heads=self.num_heads, allow_tail=self.config.ragged_output)
        if const_expr(self.config.phase != 'recurrent'):
            output.prefetch_weight(wo)
        if const_expr(self.config.phase != 'oproj'):
            recurrent.load_gate_params(alog, bias)
            output_gate.load_gamma(gamma)
        if const_expr(self.config.phase == 'oproj'):
            for chunk in range(ceil_div(q.shape[0], self.publish_rows)):
                output.project(out, q, wo, self.num_heads, chunk)
        else:
            first = get_block_idx() * 2 + get_subblock_id()
            if first < total:
                prefetch_recurrent_item_Generic(recurrent, output_gate, q, k, v, decay, gate, beta, first, replay_decay.shape[0], 8, self.num_heads, 128, nb_group_batch=self.publish_rows // 8)
                prefetch_recurrent_state_Generic(recurrent, initial, replay_k, replay_decay, first, replay_decay.shape[0], 8, self.num_heads, 128, nb_group_batch=self.publish_rows // 8)
            for slot in range(slots):
                item = slot * 64 + first
                if item < total:
                    run_recurrent_wave_Generic(recurrent, output_gate, q, k, v, decay, gate, beta, initial, replay_u, replay_k, replay_decay, item, item + 1, replay_decay.shape[0], 8, self.num_heads, 128, scale, lower, eps, defer_final_snapshot=True, first_inputs_prefetched=True, first_state_prefetched=True, next_item_stride=64, nb_group_batch=self.publish_rows // 8)
                before = slot * 64
                after = (slot + 1) * 64 if (slot + 1) * 64 < total else total
                jobs = self.publish_rows // 8 * self.num_heads
                ready_before = before // jobs
                ready_after = after // jobs
                if const_expr(self.config.ragged_output):
                    if after == total:
                        ready_after = ceil_div(after, jobs)
                if const_expr(self.config.phase != 'recurrent'):
                    publish_vector_grid_to_cube(3, 4, ack_flag=5)
                if const_expr(self.config.phase not in ('recurrent', 'backend_no_output')):
                    for chunk in range(ready_before, ready_after):
                        output.project(out, q, wo, self.num_heads, chunk)
                onchip_rewind(reset_sync_id=True)

class _ProjectionScheduleOperations_TP4MB16(TPSchedule_TP4MB16):
    """Shared constructor and Conv prefetches for both projection schedules."""

    def __init__(self, heads, rows, width):
        config = Schedule(main_rows=rows, main_width=width, ragged_main=width == 256, split_fb=True, ragged_output=True)
        super().__init__(heads, rows, 32, 64, config)
        self.heads = heads
        self.projection_groups = 4 * heads // 3
        self.row_capacity = rows

    @jit
    def _prefetch_n384_panel(self, conv_stage: ConvSiluStage_TP4MB8, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index != 0:
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _prefetch_n256_panel(self, conv_stage: ConvSiluStage_TP4MB8, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index != 0:
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _consume_n384_triplet(self, projection_stage: _Projection384Operations_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx):
        history0 = selected_history[0 * (batches_per_subblock * (CONV_KERNEL - 1)):(0 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)), 0 * TILE:(0 + 1) * TILE]
        history1 = selected_history[1 * (batches_per_subblock * (CONV_KERNEL - 1)):(1 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)), 0 * TILE:(0 + 1) * TILE]
        history2 = selected_history[2 * (batches_per_subblock * (CONV_KERNEL - 1)):(2 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)), 0 * TILE:(0 + 1) * TILE]
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(conv_stage, history0, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 0)
        self._prefetch_n384_panel(conv_stage, history1, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 1)
        self._prefetch_n384_panel(conv_stage, history2, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 2)
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(projection_stage, conv_stage, history0, weight0, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 0)
        projection_stage.acquire_result1()
        self._consume_n384_panel(projection_stage, conv_stage, history1, weight1, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 1)
        projection_stage.acquire_result2()
        self._consume_n384_panel(projection_stage, conv_stage, history2, weight2, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 2)

    @jit
    def _consume_n384_panel(self, projection_stage: _Projection384Operations_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    if cache_index == 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                        conv_stage.install_history(history_view)
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)), tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                        conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(tile_slice(state_view[None, 2:2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)), tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

class _Core32ProjectionSchedule_TP4MB16(_ProjectionScheduleOperations_TP4MB16):

    @jit
    def main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, n, logical_rows, enabled=True):
        self.enabled = enabled
        self.main_rows = logical_rows
        self.num_heads = self.heads
        self.frontend_main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc)

    @jit
    def frontend_main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc):
        groups = ceil_div(x.shape[0], self.main_rows) if const_expr(self.config.ragged_main) else x.shape[0] // self.main_rows
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            if not self.enabled:
                task_count = 0
            batches = self.main_rows // 16
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _Core32Projection256_TP4MB8(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.row_capacity // 2)
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * (self.row_capacity // 16) * 3, TILE)), data_format='nd').reinterpret(layout=make_layout((2 * batches * 3, 128)), data_format='nd')
                batch_base = group * (self.main_rows // 8) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.num_heads // 2)
                h0 = history[0 * (batches * 3):(0 + 1) * (batches * 3), 0 * 128:(0 + 1) * 128]
                h1 = history[1 * (batches * 3):(1 + 1) * (batches * 3), 0 * 128:(0 + 1) * 128]
                self._prefetch_n256_panel(convolution, h0, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 0)
                self._prefetch_n256_panel(convolution, h1, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 1)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, h0, tile_slice(convolution.weight, (4, 128), (0, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2)
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, h1, tile_slice(convolution.weight, (4, 128), (1, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2 + 1)
        elif const_expr(self.config.main_width == 384):
            task_count = groups * self.projection_groups
            if not self.enabled:
                task_count = 0
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _Core32Projection384_TP4MB8(self.main_rows, 0, self.config.main_weight_l2_cache_ctl)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.row_capacity // 2)
                batches = self.main_rows // 16
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * (self.row_capacity // 16) * 3, TILE)), data_format='nd').reinterpret(layout=make_layout((3 * batches * 3, TILE)), data_format='nd')
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(projection, convolution, history, q, k, v, gate, conv, conv_indices, conv_accepted, wc, group, macro, group * (self.main_rows // 8) + subblock * batches, batches, subblock)
        else:
            for task in range(get_block_idx(), groups * 4 * self.num_heads, get_block_num()):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage_TP4MB8(self.main_rows, 0, self.config.main_weight_l2_cache_ctl, row_capacity=self.main_rows)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.row_capacity // 2)
                self._run_qkvg_task(projection, convolution, tile_slice(x, make_tiler((self.main_rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)), tile_slice(q, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(k, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(v, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(gate, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), wqkv, wz, conv, conv_indices, conv_accepted, wc, 0 if head < 3 * self.num_heads else 1, head if head < 3 * self.num_heads else head - 3 * self.num_heads, group * (self.main_rows // 8), self.main_rows // 8, subblock, 56)

def plan_TP4MB16(model_batch, tp, cores):
    if (model_batch, tp, cores) != (16, 4, 32):
        raise ValueError('Fixed TP4/MB16/32 AIC only')
    return dict(main_m=128, main_n=384, weight_policy=4)

class _DelayedGateProjection_TP4MB16(_ProjectionOperations_TP4MB8):
    """Complete gate projection with no cast-only Vector buffers."""

    def __init__(self, row_count: int=TILE, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0, tile_width: int=TILE, row_capacity: int=128):
        self.row_count = row_count
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self._mc2_a_l1_layout = make_layout((self.row_count, PROJECTION_KC))
        self._mc2_a_l1_format = 'nz'
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity, PROJECTION_KC)), depth=2, data_format='nz')
        if self.tile_width != BETA_TILE:
            self._mc2_b_l1_layout = make_layout((self.tile_width, PROJECTION_KC))
            self._mc2_b_l1_format = 'nz'
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, PROJECTION_KC)), depth=2, data_format='nz')
        self._mc2_l0a_layout = make_layout((self.row_count, PROJECTION_KS))
        self._mc2_l0a_format = 'nz'
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity, PROJECTION_KS)), depth=2, data_format='nz')
        self._mc2_l0b_layout = make_layout((self.tile_width, PROJECTION_KS))
        self._mc2_l0b_format = 'nz'
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, PROJECTION_KS)), depth=2, data_format='nz')
        self._mc2_l0c_layout = make_layout((self.row_count, self.tile_width))
        self._mc2_l0c_format = 'nz'
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity, self.tile_width)), depth=2, data_format='nz')

class _mc2PairedOutputProjectionStage(OutputProjectionStage_TP4MB16):
    """Original output M/N/K tiles with paired B4 gathers into existing L1."""

    def __init__(self, tile_width, row_count, *, kc, tiles_per_core, resident_weight, row_capacity, num_heads):
        super().__init__(tile_width, row_count, kc=kc, tiles_per_core=tiles_per_core, resident_weight=resident_weight, row_capacity=row_capacity, num_heads=num_heads)
        self.mc2_pack_world = 1
        self.mc2_pack_rows = 0

    @jit
    def project(self, out_gm: Tensor, gated_workspace_gm: Tensor, weight_gm: Tensor, k_tiles: int, row_tile: int):
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        pieces = self.row_count // 32
        tp = 96 // self.num_heads
        first_tile = get_block_idx() * self.tiles_per_core
        for local_tile in range(self.tiles_per_core):
            output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
                for kc_idx in range(k_tiles * TILE // self.kc):
                    a_panel = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
                    for piece in range(pieces):
                        logical_piece = row_tile * pieces + piece
                        rank = logical_piece % tp
                        half = logical_piece // tp
                        source_piece = rank * 4 + half
                        mem_copy(tile_slice(a_panel, (32, self.kc), (piece, 0)), tile_slice(gated_workspace_gm, (32, self.kc), (source_piece, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                    b_panel = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
                    mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = self.l0a.next_write().reinterpret(layout=self._mc2_l0a_layout, data_format=self._mc2_l0a_format)
                        mem_copy(l0a_slot, tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks_idx)))
                        l0b_slot = self.l0b.next_write().reinterpret(layout=self._mc2_l0b_layout, data_format=self._mc2_l0b_format)
                        mem_copy(l0b_slot, tile_slice(b_panel, (self.tile_width, self.ks), (0, ks_idx)))
                        matmul(accumulator, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if self.mc2_pack_world > 1:
                    mem_copy(tile_slice(out_gm, (self.row_capacity, self.tile_width), (row_tile, output_tile)), accumulator, options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))
                else:
                    for piece in range(pieces):
                        logical_piece = row_tile * pieces + piece
                        source_piece = logical_piece % tp * 4 + logical_piece // tp
                        mem_copy(tile_slice(out_gm, (32, self.tile_width), (source_piece, output_tile)), tile_slice(accumulator, (32, self.tile_width), (piece, 0)), options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))

class _mc2BalancedGateProjection(_DelayedGateProjection_TP4MB16):
    """Original M128 Gate tile with four paired B4 input/output pieces."""

    @jit
    def project_paired_to_gm(self, hidden_gm, weight_gm, gate_gm, head, logical_tile, k_tiles, tp):
        accumulator = self.l0c.next_write().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a = self.a_l1.next_write().reinterpret(layout=self._mc2_a_l1_layout, data_format=self._mc2_a_l1_format)
            for piece in range(4):
                logical_piece = logical_tile * 4 + piece
                source_piece = logical_piece % tp * 4 + logical_piece // tp
                mem_copy(tile_slice(a, (32, PROJECTION_KC), (piece, 0)), tile_slice(hidden_gm, (32, PROJECTION_KC), (source_piece, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b = self.b_l1.next_write().reinterpret(layout=self._mc2_b_l1_layout, data_format=self._mc2_b_l1_format)
            mem_copy(b, tile_slice(weight_gm, (self.tile_width, PROJECTION_KC), (head, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            self._accumulate_panel(accumulator, a, b, 0, kc_idx == 0)
        result = self.l0c.next_read().reinterpret(layout=self._mc2_l0c_layout, data_format=self._mc2_l0c_format)
        for piece in range(4):
            logical_piece = logical_tile * 4 + piece
            source_piece = logical_piece % tp * 4 + logical_piece // tp
            mem_copy(tile_slice(gate_gm, (32, self.tile_width), (source_piece, head)), tile_slice(result, (32, self.tile_width), (piece, 0)))

class _DelayedProjectionSchedule_TP4MB16:
    """Overlap gate projection and recurrence for complete large row blocks."""

    def __init__(self, heads):
        self.heads = heads
        self.zrows = 128
        self.publish_rows = 256 if heads == 12 else 128
        self.window_rows = self.publish_rows
        self.minimum_rows = 4 * self.publish_rows
        self.main = _Core32ProjectionSchedule_TP4MB16(heads, 128, 384)
        self.main.projection_groups = heads
        self.aux = TPSchedule_TP4MB16(heads, 128, 32 if heads == 24 else 64, 128, Schedule(publish_rows=128))

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
        self.main.main_policy = dtypes.int32(0)
        self.main.main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, self.heads, 128)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.aux.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.aux.frontend_fb(decay, fa, wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        context = _RawRecurrentContext(q, k, v, decay, beta, initial, replay_u, replay_k, replay_decay, scale, lower)
        for chunk in range(x.shape[0] // self.publish_rows):
            config = Schedule(state_load_l2_cache_ctl=4 if self.heads == 12 else 2)
            recurrent = RecurrentStage(128, self.heads, config)
            output_gate = OutputGateStage()
            raw = Buffer(MemLoc.UB, dtypes.float32, make_layout((ceil_div(self.publish_rows // 8 * self.heads, 64) * 8, 128)), data_format='nd')
            gate_context = _RawGateContext(q, gate, raw, eps)
            zstage = _mc2BalancedGateProjection(self.zrows, 0, 0, row_capacity=self.zrows)
            recurrent.load_gate_params(alog, bias)
            output_gate.load_gamma(gamma)
            pieces = self.publish_rows // 32
            tp = 96 // self.heads
            gate_rows = self.publish_rows // self.zrows
            for ztask in range(get_block_idx(), gate_rows * self.heads, get_block_num()):
                head = ztask // gate_rows
                rowpart = ztask % gate_rows
                zstage.project_paired_to_gm(x, wz, gate, head, chunk * gate_rows + rowpart, 56, tp)
            first = get_block_idx() * 2 + get_subblock_id()
            for item in range(first, self.publish_rows // 8 * self.heads, 64):
                logical_batch = chunk * (self.publish_rows // 8) + item % (self.publish_rows // 8)
                batch = logical_batch // 4 % tp * 16 + logical_batch // (4 * tp) * 4 + logical_batch % 4
                head = item // (self.publish_rows // 8)
                _run_raw_recurrent_item(recurrent, context, batch, head, raw, item)
            cube_sync_block_arrive(PIPE.FIXPIPE, 0, mode=0)
            cube_sync_block_wait(PIPE.S, 0, mode=0)
            cube_sync_block_arrive(PIPE.FIXPIPE, 1, mode=2)
            vec_sync_block_wait(PIPE.S, 1, mode=2)
            for item in range(first, self.publish_rows // 8 * self.heads, 64):
                logical_batch = chunk * (self.publish_rows // 8) + item % (self.publish_rows // 8)
                batch = logical_batch // 4 % tp * 16 + logical_batch // (4 * tp) * 4 + logical_batch % 4
                head = item // (self.publish_rows // 8)
                _store_raw_gated_item(output_gate, gate_context, batch, head, item)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            onchip_rewind(reset_sync_id=True)
            output = _mc2PairedOutputProjectionStage(256, self.publish_rows, kc=256, tiles_per_core=1, resident_weight=False, row_capacity=self.publish_rows, num_heads=self.heads)
            output.mc2_pack_world = self.mc2_pack_world
            output.mc2_pack_rows = self.mc2_pack_rows
            output.project(out, q, wo, self.heads, chunk)
            last_piece = (chunk + 1) * pieces - 1
            publication = last_piece % tp * 4 + last_piece // tp
            _mc2_publish(self.mc2_flags, chunk)
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=True)

class MegaRecurrentKDAReplaySSMKernel_TP4MB16:

    def __init__(self):
        self.stage = _DelayedProjectionSchedule_TP4MB16(24)

    @kernel
    def kernel(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv24, wa, wb24, wbeta24, wz24, gamma, wo24, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, comm_world, comm_pack_world, comm_pack_rows, comm_flags, final_output, comm_done):
        if get_block_idx() == 0:
            cube_store_bypass(comm_done.ptr((0,)), 0)
        self.stage.mc2_world = 4
        self.stage.mc2_pack_world = 4
        self.stage.mc2_pack_rows = 32
        self.stage.mc2_flags = comm_flags
        self.stage.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv24, wa, wb24, wbeta24, wz24, gamma, wo24, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
        global_sync_all()
        if get_block_idx() == 0:
            cube_busy_wait(comm_done[0], dtypes.int32(1))
            cube_busy_wait(comm_done[2], dtypes.int32(0))
            for publication in range(4):
                cube_store_bypass(comm_flags.ptr((publication, 0)), 0)
        global_sync_all()

    @host
    def run(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv24, wa, wb24, wbeta24, wz24, gamma, wo24, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, launch_cores, comm_world, comm_pack_world, comm_pack_rows, comm_flags, final_output, comm_done):
        self.kernel[32](out, q, k, v, decay, gate, beta, fa, norm, x, wqkv24, wa, wb24, wbeta24, wz24, gamma, wo24, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, comm_world, comm_pack_world, comm_pack_rows, comm_flags, final_output, comm_done)

def specification_TP4MB16():
    """Fixed TP4/MB16/32 AIC; only cache pool extents are dynamic."""
    n = 24
    b = 64
    rows = 8 * b
    p = 128 * n
    beta_width = 16 * ((n + 15) // 16)
    conv_pool = cannbotdsl.Dim('conv_pool')
    tokens = cannbotdsl.Dim('conv_tokens', min=10)
    bf, fp = (dtypes.bfloat16, dtypes.float32)
    return (TensorSpec((rows, HIDDEN_SIZE), bf), *(TensorSpec((rows, p), bf) for _ in range(5)), TensorSpec((rows, beta_width), bf), TensorSpec((rows, 128), bf), TensorSpec((128, 128), fp), TensorSpec((rows, HIDDEN_SIZE), bf), *(TensorSpec((3 * 128 * h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), TensorSpec((128, HIDDEN_SIZE), bf, storage_format='nz'), *(TensorSpec((128 * h, 128), bf, storage_format='nz') for h in (n,)), *(TensorSpec((h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), *(TensorSpec((128 * h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), TensorSpec((128,), fp), *(TensorSpec((HIDDEN_SIZE, 128 * heads), bf, storage_format='nz') for heads in (n,)), TensorSpec((n,), fp), TensorSpec((n, 128), fp), TensorSpec((b, n, 128, 128), fp), TensorSpec((b, 8, n, 128), dtypes.float16), TensorSpec((b, 8, n, 128), dtypes.float16), TensorSpec((b, 8, n, 128), fp), TensorSpec((conv_pool, tokens, 3 * p), bf), TensorSpec((b,), dtypes.int32), TensorSpec((b,), dtypes.int32), TensorSpec((3, n, 4, 128), bf), fp, fp, fp, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, TensorSpec((64, 16), dtypes.int32), TensorSpec((128, HIDDEN_SIZE), bf), TensorSpec((16,), dtypes.int32))
_COMPILED_FNS_TP4MB16 = {}
_LAUNCHES_TP4MB16 = {}

def compiled_entry_TP4MB16(device):
    device = torch.device(device)
    if device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    key = ('megakda_replayssm_unified_dynamic_logical_m', device)
    if key not in _COMPILED_FNS_TP4MB16:
        op = MegaRecurrentKDAReplaySSMKernel_TP4MB16()
        _COMPILED_FNS_TP4MB16[key] = cannbotdsl.compile(op.run, *specification_TP4MB16())
    return _COMPILED_FNS_TP4MB16[key]

def _invoke_multicore_launch_TP4MB16(launch, output, call, scalars, geometry):
    b, s, h = map(int, call.hidden_states.shape)
    n = int(call.beta_weight.shape[0])
    weights = (call.qkv_weight, call.decay_a_weight, call.decay_b_weight, call.beta_weight, call.output_gate_weight, call.output_norm_weight, call.output_weight, call.a_log, call.dt_bias)
    scale, lower, eps, cores = scalars
    launch.fn(output, *launch.workspace_views, launch.norm_exchange, call.hidden_states.view(b * s, h), *weights, call.recurrent_state, call.replay_u, call.replay_k, call.replay_decay, call.conv_state, call.conv_indices, call.conv_accepted, _pack_conv_weights(call.conv_weight, n), scale, lower, eps, *geometry, cores, call.comm_world, call.pack_world, call.pack_rows, call.comm_flags, call.final_output, call.comm_done)

def _prepare_mega_launch_TP4MB16(hidden_states, b, s, n):
    key = (n, b, hidden_states.device)
    launch = _LAUNCHES_TP4MB16.get(key)
    if launch is None:
        widths = (n * 128,) * 5 + ((n + 15) // 16 * 16, 128)
        workspace = torch.empty(b * s * sum(widths), dtype=torch.bfloat16, device=hidden_states.device)
        launch = _CompiledLaunch_Generic(compiled_entry_TP4MB16(hidden_states.device), workspace, _mega_workspace_views(workspace, b * s, widths), torch.empty(128, 128, dtype=torch.float32, device=hidden_states.device))
        _LAUNCHES_TP4MB16[key] = launch
    return launch

class _ReplayCall_TP4MB16(NamedTuple):
    """Host inputs in the unchanged ReplaySSM public argument order."""
    hidden_states: torch.Tensor
    qkv_weight: torch.Tensor
    decay_a_weight: torch.Tensor
    decay_b_weight: torch.Tensor
    beta_weight: torch.Tensor
    output_gate_weight: torch.Tensor
    output_norm_weight: torch.Tensor
    output_weight: torch.Tensor
    conv_weight: torch.Tensor
    conv_state: torch.Tensor
    recurrent_state: torch.Tensor
    replay_u: torch.Tensor
    replay_k: torch.Tensor
    replay_decay: torch.Tensor
    conv_indices: torch.Tensor
    conv_accepted: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    scale: float
    lower_bound: float
    rms_norm_eps: float
    comm_world: int = 1
    pack_world: int = 1
    pack_rows: int = 0
    comm_flags: torch.Tensor = None
    final_output: torch.Tensor = None
    comm_done: torch.Tensor = None

def _validate_replay_call_TP4MB16(call):
    if tuple(call.hidden_states.shape) != (64, 8, 7168) or int(call.beta_weight.shape[0]) != 24 or call.comm_world != 4:
        raise ValueError('Latest-source B4 quarter producer requires TP4/MB16, B64/S8/N24, comm_world=4')
    shape = _validate_mega_hidden_TP4MB8(call.hidden_states, call.beta_weight)
    batch_size, seq_len, hidden_size, num_heads = shape
    _validate_replay_weights(call.hidden_states, hidden_size, num_heads, call.qkv_weight, call.decay_a_weight, call.decay_b_weight, call.beta_weight, call.output_gate_weight, call.output_norm_weight, call.output_weight, call.conv_weight)
    _validate_replay_state(call.hidden_states, batch_size, seq_len, num_heads, call.conv_state, call.recurrent_state, (call.replay_u, call.replay_k, call.replay_decay), call.a_log, call.dt_bias)
    scalar_values = _validate_runtime_scalars(call.scale, call.lower_bound, call.rms_norm_eps)
    index_tensors = (('conv_state_indices', call.conv_indices), ('conv_num_accepted_tokens', call.conv_accepted))
    _validate_replay_indices(call.hidden_states.device, batch_size, index_tensors)
    launch_cores = _device_block_num_TP4MB8(call.hidden_states)
    return (shape, (*scalar_values, launch_cores))

class _CompiledLaunch_TP8MB8:
    __slots__ = ('fn', 'workspace', 'workspace_views', 'norm_exchange', 'packed_gated')

    def __init__(self, fn, workspace: torch.Tensor, workspace_views: tuple[torch.Tensor, ...], norm_exchange: torch.Tensor):
        self.fn = fn
        self.workspace = workspace
        self.workspace_views = workspace_views
        self.norm_exchange = norm_exchange

@jit
def _recurrent_item_index_TP8MB8(item, batch_size: int, num_heads: int, nb_group_batch: int):
    """Order heads before batches within each complete OProj publication block.

    The last block uses its actual batch count, so no padded task can read or
    overwrite another request's state. Publication counters remain task ordinals.
    """
    group_tasks = nb_group_batch * num_heads
    group_start = item // group_tasks * nb_group_batch
    group_batch = batch_size - group_start
    if group_batch > nb_group_batch:
        group_batch = nb_group_batch
    offset = item % group_tasks
    batch = group_start + offset % group_batch
    head = offset // group_batch
    natural_batch = batch % 8 * (batch_size // 8) + batch // 8
    return natural_batch * num_heads + head

@jit
def prefetch_recurrent_item_TP8MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, item, batch_size: int, seq_len: int, num_heads: int, row_block: int, nb_group_batch: int=1):
    """Issue token-0 inputs for one complete batch/head item."""
    batch_index, value_head = idx2crd(_recurrent_item_index_TP8MB8(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
    base = batch_index * seq_len
    recurrent_stage.prefetch_inputs(tile_slice(k_workspace_gm, (1, TILE), (base, value_head)), tile_slice(q_workspace_gm, (1, TILE), (base, value_head)), tile_slice(decay_workspace_gm, (1, TILE), (base, value_head)), tile_slice(v_workspace_gm, (1, row_block), (base, value_head)), tile_slice(beta_workspace_gm, (1, 1), (base, value_head)))
    output_gate_stage.issue_gate(tile_slice(output_gate_workspace_gm, (1, row_block), (base, value_head)))

@jit
def prefetch_recurrent_state_TP8MB8(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, item, batch_size: int, seq_len: int, num_heads: int, row_block: int, nb_group_batch: int=1):
    """Read the immutable checkpoint for one batch/head item."""
    batch_index, value_head = idx2crd(_recurrent_item_index_TP8MB8(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
    recurrent_stage.load_state(tile_slice(initial_state_gm[batch_index, value_head, None, None], (row_block, TILE), (0, 0)))

@jit
def run_recurrent_wave_TP8MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, item_start, item_end, batch_size: int, seq_len: int, num_heads: int, row_block: int, scale_value: float, lower_bound: float, rms_norm_eps: float, defer_final_snapshot: bool=False, first_inputs_prefetched: bool=False, first_state_prefetched: bool=False, next_item_stride: int=0, nb_group_batch: int=1):
    """Run NB tasks and carry the same order into token/state prefetch."""
    for item in range(item_start, item_end):
        batch_index, value_head = idx2crd(_recurrent_item_index_TP8MB8(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
        base = batch_index * seq_len
        if not const_expr(first_inputs_prefetched):
            prefetch_recurrent_item_TP8MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)
        if not const_expr(first_state_prefetched):
            recurrent_stage.load_state(tile_slice(initial_state_gm[batch_index, value_head, None, None], (row_block, TILE), (0, 0)))
        for token in range(seq_len):
            recurrent_stage.normalize_qk(scale_value)
            recurrent_stage.publish_replay_k(tile_slice(replay_k_gm[batch_index, token, None, None], (1, TILE), (value_head, 0)))
            recurrent_stage.activate_g_beta(lower_bound, value_head)
            recurrent_stage.publish_replay_decay(tile_slice(replay_decay_gm[batch_index, token, None, None], (1, TILE), (value_head, 0)))
            if token + 1 < seq_len:
                next_row = base + token + 1
                recurrent_stage.prefetch_inputs(tile_slice(k_workspace_gm, (1, TILE), (next_row, value_head)), tile_slice(q_workspace_gm, (1, TILE), (next_row, value_head)), tile_slice(decay_workspace_gm, (1, TILE), (next_row, value_head)), tile_slice(v_workspace_gm, (1, row_block), (next_row, value_head)), tile_slice(beta_workspace_gm, (1, 1), (next_row, value_head)))
                output_gate_stage.issue_gate(tile_slice(output_gate_workspace_gm, (1, row_block), (next_row, value_head)))
            recurrent_stage.compute_delta()
            recurrent_stage.publish_replay_u(tile_slice(replay_u_gm[batch_index, token, None, None], (1, row_block), (value_head, 0)))
            recurrent_stage.update_state()
            output_gate_stage.apply_and_store(tile_slice(q_workspace_gm, (1, row_block), (base + token, value_head)), rms_norm_eps, recurrent_stage.out)
            if next_item_stride > 0:
                if token + 1 == seq_len:
                    next_item = item + next_item_stride
                    if next_item < batch_size * num_heads:
                        prefetch_recurrent_item_TP8MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, next_item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)
                        prefetch_recurrent_state_TP8MB8(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, next_item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)

@jit
def _mc2_run_recurrent_wave_packed(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, item_start, item_end, batch_size: int, seq_len: int, num_heads: int, row_block: int, scale_value: float, lower_bound: float, rms_norm_eps: float, packed_gated_gm, defer_final_snapshot: bool=False, first_inputs_prefetched: bool=False, first_state_prefetched: bool=False, next_item_stride: int=0, nb_group_batch: int=1, checkpoint_prefetched: bool=False):
    """Run NB tasks and carry the same order into token/state prefetch."""
    for item in range(item_start, item_end):
        batch_index, value_head = idx2crd(_recurrent_item_index_TP8MB8(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
        base = batch_index * seq_len
        packed_base = (item // (nb_group_batch * num_heads) * nb_group_batch + item % nb_group_batch) * seq_len
        if not const_expr(first_inputs_prefetched):
            prefetch_recurrent_item_TP8MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)
        if const_expr(checkpoint_prefetched):
            recurrent_stage.state = recurrent_stage.state_ring.next_read()
        elif not const_expr(first_state_prefetched):
            recurrent_stage.load_state(tile_slice(initial_state_gm[batch_index, value_head, None, None], (row_block, TILE), (0, 0)))
        for token in range(seq_len):
            recurrent_stage.normalize_qk(scale_value)
            recurrent_stage.publish_replay_k(tile_slice(replay_k_gm[batch_index, token, None, None], (1, TILE), (value_head, 0)))
            recurrent_stage.activate_g_beta(lower_bound, value_head)
            recurrent_stage.publish_replay_decay(tile_slice(replay_decay_gm[batch_index, token, None, None], (1, TILE), (value_head, 0)))
            if token + 1 < seq_len:
                next_row = base + token + 1
                recurrent_stage.prefetch_inputs(tile_slice(k_workspace_gm, (1, TILE), (next_row, value_head)), tile_slice(q_workspace_gm, (1, TILE), (next_row, value_head)), tile_slice(decay_workspace_gm, (1, TILE), (next_row, value_head)), tile_slice(v_workspace_gm, (1, row_block), (next_row, value_head)), tile_slice(beta_workspace_gm, (1, 1), (next_row, value_head)))
                output_gate_stage.issue_gate(tile_slice(output_gate_workspace_gm, (1, row_block), (next_row, value_head)))
            if const_expr(checkpoint_prefetched):
                if token == seq_len - 2 and next_item_stride > 0:
                    next_item = item + next_item_stride
                    if next_item < batch_size * num_heads:
                        next_batch, next_head = idx2crd(_recurrent_item_index_TP8MB8(next_item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
                        next_state = recurrent_stage.state_ring.next_write()
                        mem_copy(next_state, tile_slice(initial_state_gm[next_batch, next_head, None, None], (row_block, TILE), (0, 0)), options=copy_options(l2_cache_ctl=recurrent_stage.load_policy))
            recurrent_stage.compute_delta()
            recurrent_stage.publish_replay_u(tile_slice(replay_u_gm[batch_index, token, None, None], (1, row_block), (value_head, 0)))
            recurrent_stage.update_state()
            output_gate_stage.apply_and_store(tile_slice(packed_gated_gm, (1, row_block), (packed_base + token, value_head)), rms_norm_eps, recurrent_stage.out)
            if next_item_stride > 0:
                if token + 1 == seq_len:
                    next_item = item + next_item_stride
                    if next_item < batch_size * num_heads:
                        prefetch_recurrent_item_TP8MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, next_item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)
                        if not const_expr(checkpoint_prefetched):
                            prefetch_recurrent_state_TP8MB8(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, next_item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)

class _GridSchedule_TP8MB8:
    """Compile-time branch configuration with one shared KDA wave schedule."""

    def __init__(self, block_num: int, hidden_size: int, num_heads: int):
        self.state_store_l2_cache_ctl = 0
        self.block_num = block_num
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.projection_groups = 8
        self.batch_tile = BATCH_TILE
        self.qkv_block_count = 3 * num_heads
        self.output_gate_block_count = num_heads
        self.beta_block = self.qkv_block_count + num_heads
        self.low_rank_block = self.beta_block + 1
        self.recurrent_wave_count = 2
        self.output_tiles_per_core = {8: 7, 16: 2, 24: 2, 28: 1, 32: 1}[block_num]
        self.output_tile_width = {8: 128, 16: 256, 24: 256, 28: 256, 32: 256}[block_num]
        activation_channel_bytes = 2 * 64 * OPROJ_KC * 2
        self.output_weight_resident = self.output_tile_width * self.output_tiles_per_core * num_heads * TILE * 2 + activation_channel_bytes <= cannbotdsl.get_mem_size('l1')
        self.projection_input_l2_cache_ctl = 0
        self.projection_weight_l2_cache_ctl = 4
        self.output_input_l2_cache_ctl = 0
        self.output_weight_l2_cache_ctl = 0
        self.output_store_l2_cache_ctl = 0
        self.batch_groups: object
        self.seq_len: object
        self.row_count: object
        self.projection_row_block: object
        self.recurrent_wave_rows: object

    @jit
    def _run_qkvg_task(self, projection_stage: ProjectionStage_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, hidden_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, qkv_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind, projection_head, batch_start, batch_count, subblock_idx, k_tiles):
        """Run one complete QKV+Conv or gate projection task."""
        if projection_kind == 0:
            projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, projection_head, k_tiles)
            batches_per_subblock = batch_count // 2
            selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)), data_format='nd')
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    projection = candidate_head // self.num_heads
                    value_head = candidate_head - projection * self.num_heads
                    conv_stage.load_weight(tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                        history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                        if cache_index != 0:
                            state_view = conv_state_gm[cache_index, None, None]
                            for history_row in range(CONV_KERNEL - 1):
                                mem_copy(tile_slice(selected_history, (1, TILE), (local_batch * (CONV_KERNEL - 1) + history_row, 0)), tile_slice(state_view, (1, TILE), (history_offset + history_row, candidate_head)))
            projection_stage.acquire_result()
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index == 0:
                            conv_stage.zero_sequence(local_batch)
                        else:
                            history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                            conv_stage.install_history(history_view)
                            state_view = conv_state_gm[cache_index, None, None]
                            for cache_row in range(2):
                                mem_copy(tile_slice(state_view, (1, TILE), (cache_row, candidate_head)), tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                            conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index != 0:
                            state_view = conv_state_gm[cache_index, None, None]
                            for cache_token in range(self.seq_len):
                                mem_copy(tile_slice(state_view, (1, TILE), (cache_token + 2, candidate_head)), tile_slice(conv_stage.raw_bf16, (1, TILE), (local_batch * self.seq_len + cache_token, 0)))
            vec_sync_all()
            if projection_head < self.num_heads:
                projection_stage.publish_source(tile_slice(q_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)), conv_stage.output_bf16, subblock_idx)
            elif projection_head < 2 * self.num_heads:
                projection_stage.publish_source(tile_slice(k_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head - self.num_heads)), conv_stage.output_bf16, subblock_idx)
            else:
                projection_stage.publish_source(tile_slice(v_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head - 2 * self.num_heads)), conv_stage.output_bf16, subblock_idx)
        else:
            projection_stage.project(hidden_gm, output_gate_weight_gm, projection_head, k_tiles)
            projection_stage.publish(tile_slice(output_gate_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)), subblock_idx)
        vec_sync_all()

    @jit
    def _run_frontend_main_task(self, projection_stage: ProjectionStage_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, low_rank_stage: LowRankDecayStage_TP4MB8, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind, projection_head, batch_start, batch_count, subblock_idx, k_tiles):
        rows = projection_stage.row_capacity
        row_tile = batch_start // batch_count
        hidden_tile = make_tiler((rows, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((rows, self.num_heads * TILE), alignment=(16, 16))
        if projection_kind < 2:
            self._run_qkvg_task(projection_stage, conv_stage, tile_slice(hidden_gm, hidden_tile, (row_tile, 0)), tile_slice(q_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(k_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(v_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(output_gate_workspace_gm, qkv_tile, (row_tile, 0)), qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind, projection_head, batch_start, batch_count, subblock_idx, k_tiles)
        else:
            low_rank_stage.project(tile_slice(decay_workspace_gm, qkv_tile, (row_tile, 0)), tile_slice(hidden_gm, hidden_tile, (row_tile, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _prefetch_n384_panel(self, conv_stage: ConvSiluStage_TP4MB8, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index != 0:
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _consume_n384_panel(self, projection_stage: _ResidentN384ProjectionStage_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                if cache_index == 0:
                    conv_stage.zero_sequence(local_batch)
                else:
                    history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                    conv_stage.install_history(history_view)
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)), tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                    conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    mem_copy(tile_slice(state_view[None, 2:2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)), tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

    @jit
    def _consume_n384_triplet(self, projection_stage: _ResidentN384ProjectionStage_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx):
        history0 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (0, 0))
        history1 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (1, 0))
        history2 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (2, 0))
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(conv_stage, history0, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 0)
        self._prefetch_n384_panel(conv_stage, history1, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 1)
        self._prefetch_n384_panel(conv_stage, history2, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 2)
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(projection_stage, conv_stage, history0, weight0, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 0)
        projection_stage.acquire_result1()
        self._consume_n384_panel(projection_stage, conv_stage, history1, weight1, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 1)
        projection_stage.acquire_result2()
        self._consume_n384_panel(projection_stage, conv_stage, history2, weight2, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 2)

    @jit
    def _frontend_adaptive_n384(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        """Balance every group's eight M128xN384 tasks across the launch grid."""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        task_count = self.batch_groups * self.projection_groups
        batches_per_subblock = BATCH_TILE // 2
        for task_idx in range(block_idx, task_count, block_num):
            n_macro = task_idx // self.batch_groups
            m_group = task_idx - n_macro * self.batch_groups
            batch_base = m_group * BATCH_TILE + subblock_idx * batches_per_subblock
            onchip_rewind(reset_sync_id=True)
            if n_macro == 7 and task_count <= block_num:
                projection_stage = GateDecayProjectionStage_TP4MB8(self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                projection_stage.matmul_hidden3_fa(hidden_gm, output_gate_weight_gm, fa_weight_gm, m_group, k_tiles)
                projection_stage.publish_gate(output_gate_workspace_gm, m_group, subblock_idx)
                projection_stage.project_fb(decay_workspace_gm, fb_weight_gm, m_group, subblock_idx)
            else:
                projection_stage = _ResidentN384ProjectionStage_TP4MB8(self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                conv_stage = ConvSiluStage_TP4MB8(self.seq_len, TILE // 2)
                selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * batches_per_subblock * (CONV_KERNEL - 1), TILE)), data_format='nd')
                if n_macro < 6:
                    projection_stage.matmul_hidden3(hidden_gm, qkv_weight_gm, m_group, n_macro, k_tiles)
                else:
                    projection_stage.matmul_hidden3(hidden_gm, output_gate_weight_gm, m_group, n_macro - 6, k_tiles)
                self._consume_n384_triplet(projection_stage, conv_stage, selected_history, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx)

    @jit
    def _frontend_adaptive_auxiliary(self, decay_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor):
        """Place Beta and multi-wave decay tasks on the lightest AICs."""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        task_count = self.batch_groups * 8
        extra_task_cores = task_count % block_num
        aux_start = block_num - 8 if extra_task_cores == 0 else extra_task_cores
        aux_slot = (block_idx - aux_start + block_num) % block_num
        auxiliary_count = self.batch_groups if task_count <= block_num else 2 * self.batch_groups
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        for auxiliary_idx in range(aux_slot, auxiliary_count, block_num):
            onchip_rewind(reset_sync_id=True)
            if auxiliary_idx < self.batch_groups:
                m_group = auxiliary_idx
                beta_stage = ProjectionStage_TP4MB8(row_count=TILE, row_capacity=TILE, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
                beta_stage.project_to_gm(tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)), beta_weight_gm, tile_slice(beta_workspace_gm, (TILE, BETA_TILE), (m_group, 0)), 0, k_tiles)
                vec_sync_all()
            else:
                m_group = auxiliary_idx - self.batch_groups
                projection_stage = ProjectionStage_TP4MB8(row_count=TILE, row_capacity=TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
                low_rank_stage = LowRankDecayStage_TP4MB8(projection_stage, self.num_heads)
                low_rank_stage.project(tile_slice(decay_workspace_gm, (TILE, self.num_heads * TILE), (m_group, 0)), tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _frontend_tail(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        """Exact host-model task order; cores progress without a grid barrier."""
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        groups = replay_decay_gm.shape[0] // 16
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        frontend_weight_l2_cache_ctl = 1
        full_qkv_count = 32 if groups == 2 else groups * 18
        full_gate_count = 0 if groups == 2 else 7 if groups == 3 else 20
        full_stage = ProjectionStage_TP4MB8(row_count=128, row_capacity=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
        full_conv = ConvSiluStage_TP4MB8(8, 64, row_capacity=64)
        full_decay = LowRankDecayStage_TP4MB8(full_stage, self.num_heads)
        for local_round in range(groups - 1):
            ordinal = local_round * 32 + block_idx
            projection_kind = 0
            logical = ordinal
            if ordinal >= full_qkv_count:
                projection_kind = 1
                logical = ordinal - full_qkv_count
                if logical >= full_gate_count:
                    projection_kind = 2
                    logical = logical - full_gate_count
            projection_head = logical // groups
            group = logical % groups
            self._run_frontend_main_task(full_stage, full_conv, full_decay, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind, projection_head, group * 16, 16, subblock_idx, k_tiles)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        if groups == 2 or (groups == 3 and block_idx < 12):
            half_stage = ProjectionStage_TP4MB8(row_count=64, row_capacity=64, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            half_conv = ConvSiluStage_TP4MB8(8, 32, row_capacity=32)
            half_decay = LowRankDecayStage_TP4MB8(half_stage, self.num_heads)
            projection_kind = 1
            logical = block_idx // 2 + 7
            if groups == 2:
                if block_idx < 8:
                    projection_kind = 0
                    logical = block_idx // 2 + 32
                elif block_idx < 28:
                    logical = (block_idx - 8) // 2
                else:
                    projection_kind = 2
                    logical = (block_idx - 28) // 2
            projection_head = logical // groups
            group = logical % groups
            batch_start = group * 16 + block_idx % 2 * 8
            self._run_frontend_main_task(half_stage, half_conv, half_decay, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind, projection_head, batch_start, 8, subblock_idx, k_tiles)
            cube_sync_all()
            vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        quarter_core = 0 if groups == 2 else 12 if groups == 3 else 8
        quarter_count = 8 if groups == 2 else 20 if groups == 3 else 16
        if block_idx >= quarter_core and block_idx < quarter_core + quarter_count:
            quarter_stage = ProjectionStage_TP4MB8(row_count=32, row_capacity=32, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            piece = block_idx - quarter_core
            first_gate = 10 if groups == 2 else 13 if groups == 3 else 20
            logical = first_gate + piece // 4
            projection_head = logical // groups
            group = logical % groups
            row_tile = group * 4 + piece % 4
            quarter_stage.project(tile_slice(hidden_gm, (32, self.hidden_size), (row_tile, 0)), output_gate_weight_gm, projection_head, k_tiles)
            quarter_stage.publish(tile_slice(output_gate_workspace_gm, (32, TILE), (row_tile, projection_head)), subblock_idx)
            cube_sync_all()
            vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        beta_group = -1
        if groups == 2:
            if block_idx >= 8 and block_idx < 10:
                beta_group = block_idx - 8
        elif groups == 3:
            if block_idx >= 12 and block_idx <= 20 and (block_idx % 4 == 0):
                beta_group = (block_idx - 12) // 4
        elif block_idx >= 24 and block_idx < 28:
            beta_group = block_idx - 24
        if beta_group >= 0:
            beta_stage = ProjectionStage_TP4MB8(row_count=128, row_capacity=128, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            beta_stage.project_to_gm(tile_slice(hidden_gm, (128, self.hidden_size), (beta_group, 0)), beta_weight_gm, tile_slice(beta_workspace_gm, (128, BETA_TILE), (beta_group, 0)), 0, k_tiles)

    @jit
    def _frontend_flat_m128(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        block_num = self.block_num
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        groups = replay_decay_gm.shape[0] // BATCH_TILE
        task_count = groups * 24
        round_count = ceil_div(task_count, block_num)
        hidden_tile = make_tiler((128, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((128, self.num_heads * TILE), alignment=(16, 16))
        beta_tile = make_tiler((128, BETA_TILE), alignment=(16, 16))
        projection_stage = ProjectionStage_TP4MB8(row_count=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl, row_capacity=128)
        conv_stage = ConvSiluStage_TP4MB8(self.seq_len, 64, row_capacity=64)
        for local_round in range(round_count):
            task = local_round * block_num + block_idx
            if task < task_count:
                group = task // 24
                projection = task - group * 24
                batch_start = group * 16
                self._run_qkvg_task(projection_stage, conv_stage, tile_slice(hidden_gm, hidden_tile, (group, 0)), tile_slice(q_workspace_gm, qkv_tile, (group, 0)), tile_slice(k_workspace_gm, qkv_tile, (group, 0)), tile_slice(v_workspace_gm, qkv_tile, (group, 0)), tile_slice(output_gate_workspace_gm, qkv_tile, (group, 0)), qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind=0 if projection < 18 else 1, projection_head=projection if projection < 18 else projection - 18, batch_start=batch_start, batch_count=16, subblock_idx=subblock_idx, k_tiles=k_tiles)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        aux_kind = -1
        aux_group = 0
        tail_tasks = task_count % get_block_num()
        aux_start = 2 if tail_tasks == 0 else tail_tasks + 2
        beta_gap = groups if tail_tasks == 0 else 0
        beta_start = aux_start + groups + beta_gap
        if block_idx >= aux_start and block_idx < aux_start + groups:
            aux_kind = 0
            aux_group = block_idx - aux_start
        elif block_idx >= beta_start and block_idx < beta_start + groups:
            aux_kind = 1
            aux_group = block_idx - beta_start
        if aux_kind == 0:
            auxiliary_stage = ProjectionStage_TP4MB8(row_count=128, row_capacity=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
            low_rank_stage = LowRankDecayStage_TP4MB8(auxiliary_stage, self.num_heads)
            low_rank_stage.project(tile_slice(decay_workspace_gm, qkv_tile, (aux_group, 0)), tile_slice(hidden_gm, hidden_tile, (aux_group, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)
        elif aux_kind == 1:
            beta_stage = ProjectionStage_TP4MB8(row_count=128, row_capacity=128, tile_width=BETA_TILE, input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
            beta_stage.project_to_gm(tile_slice(hidden_gm, hidden_tile, (aux_group, 0)), beta_weight_gm, tile_slice(beta_workspace_gm, beta_tile, (aux_group, 0)), 0, k_tiles)

    @jit
    def _frontend_24_single_group(self, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm):
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if block_idx < 18:
            vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
            projection_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
            conv_stage = ConvSiluStage_TP4MB8(self.seq_len, self.projection_row_block)
            self._run_qkvg_task(projection_stage, conv_stage, hidden_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, 0, block_idx, 0, BATCH_TILE, subblock_idx, k_tiles)
            vec_sync_block_wait(PIPE.S, 0, mode=0)
            vec_sync_block_wait(PIPE.S, 3, mode=0)
            vec_sync_block_wait(PIPE.S, 4, mode=0)
        else:
            onchip_rewind(reset_sync_id=True)
            if block_idx < 23:
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 1, mode=2)
                cube_sync_block_wait(PIPE.S, 1, mode=2)
                projection_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                first_kc = (block_idx - 18) * 6 if block_idx < 21 else 18 + (block_idx - 21) * 5
                kc_count = 6 if block_idx < 21 else 5
                accumulator = projection_stage.l0c.next_write().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format)
                for local_kc in range(kc_count):
                    kc = first_kc + local_kc
                    a_slot = projection_stage.a_l1.next_write().reinterpret(layout=projection_stage._mc2_a_l1_layout, data_format=projection_stage._mc2_a_l1_format)
                    b_slot = projection_stage.b_l1.next_write().reinterpret(layout=projection_stage._mc2_b_l1_layout, data_format=projection_stage._mc2_b_l1_format)
                    mem_copy(a_slot, tile_slice(hidden_gm, (128, 256), (0, kc)), options=copy_options(l2_cache_ctl=self.projection_input_l2_cache_ctl))
                    mem_copy(b_slot, tile_slice(fa_weight_gm, (128, 256), (0, kc)), options=copy_options(l2_cache_ctl=self.projection_weight_l2_cache_ctl))
                    for ks in range(2):
                        a_input = projection_stage.l0a.next_write().reinterpret(layout=projection_stage._mc2_l0a_layout, data_format=projection_stage._mc2_l0a_format)
                        b_input = projection_stage.l0b.next_write().reinterpret(layout=projection_stage._mc2_l0b_layout, data_format=projection_stage._mc2_l0b_format)
                        mem_copy(a_input, tile_slice(a_slot, (128, 128), (0, ks)))
                        mem_copy(b_input, tile_slice(b_slot, (128, 128), (0, ks)))
                        matmul(accumulator, a_input, b_input, init=local_kc == 0 and ks == 0)
                mem_copy(norm_exchange_gm, projection_stage.l0c.next_read().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format), options=copy_options(atomic_add=True))
                cube_sync_block_arrive(PIPE.FIXPIPE, 2, mode=2)
                vec_sync_block_wait(PIPE.S, 2, mode=2)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                projection_stage.project(hidden_gm, output_gate_weight_gm, block_idx - 18, k_tiles)
                projection_stage.publish(tile_slice(output_gate_workspace_gm, (128, 128), (0, block_idx - 18)), subblock_idx)
                vec_sync_all()
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                f_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.row_count, 128)), data_format='nz')
                fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (block_idx - 18, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(tile_slice(decay_workspace_gm, (128, 128), (0, block_idx - 18)), projection_stage.l0c.next_read().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format))
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 3, mode=0)
            else:
                acc_half = Buffer(MemLoc.UB, dtypes.float32, make_layout((64, 128)), data_format='nd').reinterpret(layout=make_layout((self.projection_row_block, 128)), data_format='nd')
                f_half = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((64, 128)), data_format='nd').reinterpret(layout=make_layout((self.projection_row_block, 128)), data_format='nd')
                with vf(mode='simd'):
                    full, _ = update_mask(VL, elem_bits=32)
                    zero = vdups(0.0, dtypes.float32, mask=full)
                    for segment in range(self.projection_row_block * 128 // VL):
                        vstore(acc_half, segment * VL, zero, full)
                vec_sync_all()
                mem_copy(tile_slice(norm_exchange_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)), (subblock_idx, 0)), acc_half)
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 3, mode=0)
                mem_copy(acc_half, tile_slice(norm_exchange_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)), (subblock_idx, 0)))
                vec_sync_all()
                with vf(mode='simd'):
                    full, _ = update_mask(VL, elem_bits=32)
                    for segment in range(self.projection_row_block * 128 // VL):
                        offset = segment * VL
                        value = vcast(vload(acc_half, offset), dtypes.bfloat16, mask=full)
                        vstore_pack(f_half, offset, value, full, pack_mode=PackMode.B32_TO_B16)
                vec_sync_all()
                mem_copy(tile_slice(fa_workspace_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)), (subblock_idx, 0)), f_half)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                fused = BetaZSharedStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                fused.project(hidden_gm, output_gate_weight_gm, beta_weight_gm, tile_slice(output_gate_workspace_gm, (128, 128), (0, 5)), beta_workspace_gm, subblock_idx)
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                onchip_rewind(reset_sync_id=True)
                projection_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                f_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write().reinterpret(layout=make_layout((self.row_count, 128)), data_format='nz')
                fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1, data_format='nz').next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (5, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                mem_copy(tile_slice(decay_workspace_gm, (128, 128), (0, 5)), projection_stage.l0c.next_read().reinterpret(layout=projection_stage._mc2_l0c_layout, data_format=projection_stage._mc2_l0c_format))
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 0, mode=0)

    @jit
    def _frontend_large(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.row_count = hidden_gm.shape[0]
        self.projection_row_block = self.row_count // 2
        self.recurrent_wave_rows = self.row_count // self.recurrent_wave_count
        batches_per_subblock = self.batch_tile // 2
        block_idx = get_block_idx()
        block_num = get_block_num()
        subblock_idx = get_subblock_id()
        n_tiles = self.qkv_block_count
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = group_idx * 9 + local_idx if local_idx < 9 else 18 + group_idx * 3 + local_idx - 9 if local_idx < 12 else 24 + group_idx if local_idx == 12 else 26 + group_idx * 3 + local_idx - 13
        if block_idx == self.beta_block:
            beta_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl, tile_width=BETA_TILE)
            beta_stage.project_to_gm(hidden_gm, beta_weight_gm, beta_workspace_gm, 0, k_tiles)
        else:
            onchip_rewind(reset_sync_id=True)
            projection_stage = ProjectionStage_TP4MB8(self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
            low_rank_stage = LowRankDecayStage_TP4MB8(projection_stage, self.num_heads)
            conv_stage = ConvSiluStage_TP4MB8(self.seq_len, self.projection_row_block)
            selected_history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE)), data_format='nd')
            for n_idx in range(block_idx, n_tiles, block_num):
                projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, n_idx, k_tiles)
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        value_head = projection_head - projection * self.num_heads
                        channel_tile = projection * self.num_heads + value_head
                        conv_stage.load_weight(tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                            history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                            if cache_index != 0:
                                state_view = conv_state_gm[cache_index, None, None]
                                for history_row in range(CONV_KERNEL - 1):
                                    mem_copy(tile_slice(selected_history, (1, TILE), (local_batch * (CONV_KERNEL - 1) + history_row, 0)), tile_slice(state_view, (1, TILE), (history_offset + history_row, channel_tile)))
                projection_stage.acquire_result()
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            if cache_index == 0:
                                conv_stage.zero_sequence(local_batch)
                            else:
                                history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                                conv_stage.install_history(history_view)
                                state_view = conv_state_gm[cache_index, None, None]
                                for cache_row in range(2):
                                    mem_copy(tile_slice(state_view, (1, TILE), (cache_row, projection_head)), tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                                conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            if cache_index != 0:
                                state_view = conv_state_gm[cache_index, None, None]
                                for cache_token in range(self.seq_len):
                                    mem_copy(tile_slice(state_view, (1, TILE), (cache_token + 2, projection_head)), tile_slice(conv_stage.raw_bf16, (1, TILE), (local_batch * self.seq_len + cache_token, 0)))
                vec_sync_all()
                if n_idx < self.num_heads:
                    projection_stage.publish_source(tile_slice(q_workspace_gm, (128, TILE), (0, n_idx)), conv_stage.output_bf16, subblock_idx)
                elif n_idx < 2 * self.num_heads:
                    projection_stage.publish_source(tile_slice(k_workspace_gm, (128, TILE), (0, n_idx - self.num_heads)), conv_stage.output_bf16, subblock_idx)
                else:
                    projection_stage.publish_source(tile_slice(v_workspace_gm, (128, TILE), (0, n_idx - 2 * self.num_heads)), conv_stage.output_bf16, subblock_idx)
            if block_idx >= self.qkv_block_count and block_idx < self.beta_block:
                output_head = block_idx - self.qkv_block_count
                projection_stage.project(hidden_gm, output_gate_weight_gm, output_head, k_tiles)
                projection_stage.publish(tile_slice(output_gate_workspace_gm, (128, TILE), (0, output_head)), subblock_idx)
            if block_idx == self.low_rank_block:
                low_rank_stage.project(decay_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _execute_compact_s8(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = replay_decay_gm.shape[0] // BATCH_TILE
        self.seq_len = 8
        self.row_count = replay_decay_gm.shape[0] * self.seq_len
        self.projection_row_block = self.row_count // 2
        recurrent_items = replay_decay_gm.shape[0] * self.num_heads
        recurrent_lanes = min(48, 2 * self.block_num)
        recurrent_wave_count = ceil_div(recurrent_items, recurrent_lanes)
        self.recurrent_wave_rows = self.row_count // recurrent_wave_count
        if const_expr(self.block_num == 24):
            self._frontend_24_single_group(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        else:
            self._frontend_large(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        state_row_block = TILE
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = group_idx * 12 + local_idx if local_idx < 12 else 24 + group_idx * 4 + local_idx - 12
        recurrent_active = block_idx < recurrent_lanes // 2
        recurrent_stage = RecurrentKDAStage(state_row_block, self.num_heads, state_key_unroll=KDA_STATE_KEY_UNROLL, state_update_unroll=KDA_STATE_UPDATE_UNROLL)
        output_gate_stage = OutputGateStage()
        output_projection_stage = _TiledOutputProjectionStage_TP4MB8(self.output_tile_width, self.recurrent_wave_rows, kc=OPROJ_KS * 2 if self.output_weight_resident else OPROJ_KC, tiles_per_core=self.output_tiles_per_core, resident_input=False, resident_weight=self.output_weight_resident, tile_stride=24 if self.block_num == 24 else 1, l0c_depth=2 if self.block_num == 24 else 1)
        if const_expr(self.output_weight_resident):
            output_projection_stage.prefetch_weight(o_proj_weight_gm)
        if recurrent_active:
            recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
            output_gate_stage.load_gamma(output_norm_weight_gm)
        for wave in range(recurrent_wave_count):
            item_start = wave * recurrent_lanes + block_idx * 2 + subblock_idx
            item_count = 1
            if recurrent_active:
                run_recurrent_wave_TP8MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, item_start, item_start + item_count, replay_decay_gm.shape[0], self.seq_len, self.num_heads, state_row_block, scale_value, lower_bound, rms_norm_eps, nb_group_batch=self.recurrent_wave_rows // self.seq_len)
            publish_batch_group_vector_grid_to_cube(3 + wave * 2, 4 + wave * 2)
            output_projection_stage.project(out_gm, q_workspace_gm, o_proj_weight_gm, self.num_heads, wave)

    @jit
    def _run_backend_stream(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        batch_size = replay_decay_gm.shape[0]
        total = batch_size * 6
        slot_capacity = 2 * get_block_num()
        slot_count = ceil_div(total, slot_capacity)
        chunk_rows = 8 * self.seq_len
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        recurrent_stage = RecurrentKDAStage(TILE, self.num_heads, state_key_unroll=KDA_STATE_KEY_UNROLL, state_update_unroll=KDA_STATE_UPDATE_UNROLL)
        output_gate_stage = OutputGateStage()
        if const_expr(self.block_num == 8):
            output_projection_stage = _TiledOutputProjectionStage_TP4MB8(self.output_tile_width, chunk_rows, kc=384, tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=True, resident_weight=False, tile_stride=1, l0c_depth=2)
        elif const_expr(self.block_num == 16 or self.block_num == 24):
            output_projection_stage = _TiledOutputProjectionStage_TP4MB8(self.output_tile_width, chunk_rows, kc=384, tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=False, resident_weight=False, tile_stride=self.block_num, l0c_depth=2)
        else:
            output_projection_stage = _TiledOutputProjectionStage_TP4MB8(self.output_tile_width, chunk_rows, kc=384, tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=False, resident_weight=True, tile_stride=1, l0c_depth=1)
        output_projection_stage.prefetch_weight(o_proj_weight_gm)
        recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
        output_gate_stage.load_gamma(output_norm_weight_gm)
        first_item = block_idx * 2 + subblock_idx
        if first_item < total:
            prefetch_recurrent_item_TP8MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, first_item, batch_size, self.seq_len, 6, TILE, nb_group_batch=chunk_rows // self.seq_len)
            prefetch_recurrent_state_TP8MB8(recurrent_stage, initial_state_gm, replay_k_gm, replay_decay_gm, first_item, batch_size, self.seq_len, 6, TILE, nb_group_batch=chunk_rows // self.seq_len)
        for slot in range(slot_count):
            item = slot * slot_capacity + block_idx * 2 + subblock_idx
            if item < total:
                run_recurrent_wave_TP8MB8(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, item, item + 1, batch_size, self.seq_len, 6, TILE, scale_value, lower_bound, rms_norm_eps, defer_final_snapshot=True, first_inputs_prefetched=True, first_state_prefetched=True, next_item_stride=2 * self.block_num, nb_group_batch=chunk_rows // self.seq_len)
            completed_before = slot * slot_capacity if slot * slot_capacity < total else total
            completed_after = (slot + 1) * slot_capacity if (slot + 1) * slot_capacity < total else total
            ready_before = completed_before // 48
            ready_after = completed_after // 48
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                output_projection_stage.project(out_gm, q_workspace_gm, o_proj_weight_gm, k_tiles=6, row_tile=chunk)
            onchip_rewind(reset_sync_id=True)

    @jit
    def _execute_task_pool_s8(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = replay_decay_gm.shape[0] // BATCH_TILE
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        self.recurrent_wave_rows = 64
        n384_task_count = self.batch_groups * 8
        use_n384 = n384_task_count * 4 >= self.block_num * 3
        use_32core_g2_tail = self.batch_groups == 2 and self.block_num == 32
        if use_n384:
            onchip_rewind(reset_sync_id=True)
            self._frontend_adaptive_n384(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            self._frontend_adaptive_auxiliary(decay_workspace_gm, beta_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm)
        elif use_32core_g2_tail:
            onchip_rewind(reset_sync_id=True)
            self._frontend_tail(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        else:
            onchip_rewind(reset_sync_id=True)
            self._frontend_flat_m128(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self._run_backend_stream(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)

    @jit
    def execute(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor, initial_state_gm: Tensor, replay_u_gm: Tensor, replay_k_gm: Tensor, replay_decay_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        execution_args = (out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, replay_u_gm, replay_k_gm, replay_decay_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)
        batch_groups = replay_decay_gm.shape[0] // BATCH_TILE
        frontend_panel_tasks = batch_groups * (self.qkv_block_count + self.output_gate_block_count)
        if const_expr(self.block_num >= 24) and frontend_panel_tasks <= self.block_num:
            self._execute_compact_s8(*execution_args)
        else:
            self._execute_task_pool_s8(*execution_args)

class OutputProjectionStage_TP8MB8:
    """Shared output projection with compile-time tile mapping and buffer sizes."""

    def __init__(self, tile_width: int=128, row_count: int=TILE, input_l2_cache_ctl: int=0, weight_l2_cache_ctl: int=0, store_l2_cache_ctl: int=0, tiles_per_core: int=2, *, kc: int=OPROJ_KC, resident_input: bool=False, resident_weight: bool=False, tile_stride: int=1, l0c_depth: int=1, row_capacity: int=64, num_heads: int=6, allow_tail: bool=False):
        self.allow_tail = bool(allow_tail)
        self.num_heads = int(num_heads)
        self.tiles_per_core = int(tiles_per_core)
        self.tile_width = int(tile_width)
        self.row_count = row_count
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.store_l2_cache_ctl = int(store_l2_cache_ctl)
        self.kc = int(kc)
        self.resident_input = resident_input
        self.resident_weight = resident_weight
        self.tile_stride = int(tile_stride)
        self.row_capacity = int(row_capacity)
        self.ks = OPROJ_KS
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.resident_weight_rows, self.num_heads * TILE)))
        else:
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, self.kc)), depth=2)
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity * (self.num_heads * TILE if self.resident_input else self.kc),)), depth=1 if self.resident_input else 2, data_format='nd')
        self.a_l1_shape = (self.row_count, self.num_heads * TILE if self.resident_input else self.kc)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity * self.ks,)), depth=2, data_format='nd')
        self.l0a_shape = (self.row_count, self.ks)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, self.ks)), depth=2)
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity * self.tile_width,)), depth=l0c_depth, data_format='nd')
        self.l0c_shape = (self.row_count, self.tile_width)

    @jit
    def prefetch_weight(self, weight_gm: Tensor):
        """Keep this AIC's complete output-width-by-K768 Weight-NZ shard in L1."""
        if const_expr(self.resident_weight):
            resident_shards = ceil_div(weight_gm.shape[0], self.resident_weight_rows)
            if get_block_idx() < resident_shards:
                mem_copy(self.b_l1, tile_slice(weight_gm, (self.resident_weight_rows, self.num_heads * TILE), (get_block_idx(), 0)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def project(self, out_gm: Tensor, gated_workspace_gm: Tensor, weight_gm: Tensor, k_tiles: int, row_tile: int):
        """Compute each AIC's assigned output tiles."""
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        wave_end = wave_start + self.row_count
        if const_expr(self.allow_tail):
            if wave_end > out_gm.shape[0]:
                wave_end = out_gm.shape[0]
        valid = wave_end - wave_start
        gated_wave = gated_workspace_gm[wave_start:wave_end, None]
        out_wave = out_gm[wave_start:wave_end, None]
        if const_expr(self.resident_input):
            resident_a = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
            mem_copy(resident_a, tile_slice(gated_wave, (self.row_capacity, self.num_heads * TILE), (0, 0)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
        first_tile = get_block_idx() * self.tiles_per_core
        for local_tile in range(self.tiles_per_core):
            if const_expr(self.resident_input):
                output_tile = get_block_idx() * self.tiles_per_core + local_tile
            elif const_expr(self.tile_stride != 1):
                output_tile = get_block_idx() + local_tile * self.tile_stride
            else:
                output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = self.l0c.next_write().reinterpret(layout=make_layout(self.l0c_shape), data_format='nz')
                for kc_idx in range(k_tiles * TILE // self.kc):
                    if const_expr(self.resident_input):
                        a_panel = tile_slice(resident_a, (self.row_capacity, self.kc), (0, kc_idx))
                    else:
                        a_panel = self.a_l1.next_write().reinterpret(layout=make_layout(self.a_l1_shape), data_format='nz')
                        if const_expr(self.allow_tail):
                            mem_copy(a_panel[0:valid, None], gated_wave[None, kc_idx * self.kc:(kc_idx + 1) * self.kc], options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                        else:
                            mem_copy(a_panel, tile_slice(gated_wave, (self.row_capacity, self.kc), (0, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                    if const_expr(self.resident_weight):
                        b_panel = tile_slice(self.b_l1, (self.tile_width, self.kc), (local_tile, kc_idx))
                    else:
                        b_panel = self.b_l1.next_write()
                        mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = self.l0a.next_write().reinterpret(layout=make_layout(self.l0a_shape), data_format='nz')
                        l0a_slot_source_6 = tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks_idx))
                        l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_6.shape))]
                        mem_copy(l0a_slot, l0a_slot_source_6)
                        l0b_slot = self.l0b.next_write()
                        l0b_slot_source_15 = tile_slice(b_panel, (self.tile_width, self.ks), (0, ks_idx))
                        l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_15.shape))]
                        mem_copy(l0b_slot, l0b_slot_source_15)
                        matmul(accumulator, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if const_expr(self.allow_tail):
                    if valid < self.row_count:
                        for row in range(valid // 32):
                            mem_copy(tile_slice(out_wave, (32, self.tile_width), (row, output_tile)), tile_slice(accumulator, (32, self.tile_width), (row, 0)), options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))
                    else:
                        mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator, options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))
                else:
                    mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator, options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))

class TPSchedule_TP8MB8(_GridSchedule_TP8MB8):

    def __init__(self, num_heads, rows, auxiliary_rows, publish_rows, config):
        super().__init__(32, HIDDEN_SIZE, num_heads)
        self.main_rows = rows
        self.auxiliary_rows = auxiliary_rows
        self.publish_rows = publish_rows
        self.config = config
        self.seq_len = 8

    @jit
    def _consume_n384_panel(self, projection_stage: _BaseProjection384_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    if cache_index == 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                        conv_stage.install_history(history_view)
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)), tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                        conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(tile_slice(state_view[None, 2:2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)), tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

    @jit
    def _prefetch_n256_panel(self, conv_stage: ConvSiluStage_TP4MB8, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index != 0:
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def frontend_main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc):
        groups = ceil_div(x.shape[0], self.main_rows) if const_expr(self.config.ragged_main) else x.shape[0] // self.main_rows
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            batches = self.main_rows // 16
            for task in range(get_block_idx(), task_count, 32):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection256_TP4MB8(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.config.main_weight_l2_cache_ctl
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.main_rows // 2)
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((2 * batches * 3, 128)))
                batch_base = group * (self.main_rows // 8) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.num_heads // 2)
                h0 = tile_slice(history, (batches * 3, 128), (0, 0))
                h1 = tile_slice(history, (batches * 3, 128), (1, 0))
                self._prefetch_n256_panel(convolution, h0, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 0)
                self._prefetch_n256_panel(convolution, h1, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 1)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, h0, tile_slice(convolution.weight, (4, 128), (0, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2)
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, h1, tile_slice(convolution.weight, (4, 128), (1, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2 + 1)
        elif const_expr(self.config.main_width == 384):
            task_count = groups * (4 * self.num_heads // 3)
            for task in range(get_block_idx(), task_count, CORE_NUM):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection384_TP4MB8(self.main_rows, 0, self.config.main_weight_l2_cache_ctl)
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.main_rows // 2)
                batches = self.main_rows // 16
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * batches * 3, TILE)))
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(projection, convolution, history, q, k, v, gate, conv, conv_indices, conv_accepted, wc, group, macro, group * (self.main_rows // 8) + subblock * batches, batches, subblock)
        else:
            for task in range(get_block_idx(), groups * 4 * self.num_heads, CORE_NUM):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage_TP4MB8(self.main_rows, 0, self.config.main_weight_l2_cache_ctl, row_capacity=self.main_rows)
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.main_rows // 2)
                self._run_qkvg_task(projection, convolution, tile_slice(x, (self.main_rows, HIDDEN_SIZE), (group, 0)), tile_slice(q, (self.main_rows, self.num_heads * TILE), (group, 0)), tile_slice(k, (self.main_rows, self.num_heads * TILE), (group, 0)), tile_slice(v, (self.main_rows, self.num_heads * TILE), (group, 0)), tile_slice(gate, (self.main_rows, self.num_heads * TILE), (group, 0)), wqkv, wz, conv, conv_indices, conv_accepted, wc, 0 if head < 3 * self.num_heads else 1, head if head < 3 * self.num_heads else head - 3 * self.num_heads, group * (self.main_rows // 8), self.main_rows // 8, subblock, 56)

    @jit
    def frontend_auxiliary_partitioned(self, decay, beta, fa, x, wa, wb, wbeta):
        groups = x.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * (1 + 128 // self.config.fa_width), 32):
            onchip_rewind(reset_sync_id=True)
            group = task % groups
            part = task // groups
            hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
            if part == 0:
                stage = BetaProjectionStage_TP4MB8(self.auxiliary_rows, 0, 0, tile_width=(self.num_heads + 15) // 16 * 16, row_capacity=self.auxiliary_rows)
                stage.project_to_gm(hidden, wbeta, tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
            else:
                if const_expr(self.config.fa_width <= 32):
                    stage = FaResident_TP4MB8(self.auxiliary_rows, 0, 0, tile_width=self.config.fa_width, row_capacity=self.auxiliary_rows)
                else:
                    stage = ProjectionStage_TP4MB8(self.auxiliary_rows, 0, 0, tile_width=self.config.fa_width, row_capacity=self.auxiliary_rows)
                stage.project_to_gm(hidden, tile_slice(wa, (self.config.fa_width, HIDDEN_SIZE), (part - 1, 0)), tile_slice(fa, (self.auxiliary_rows, self.config.fa_width), (group, part - 1)), 0, 56)
            vec_sync_all()

    @jit
    def frontend_auxiliary(self, decay, beta, fa, x, wa, wb, wbeta):
        groups = x.shape[0] // self.auxiliary_rows
        if groups * (1 + 128 // self.config.fa_width) <= CORE_NUM:
            self._frontend_auxiliary_concurrent(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self._frontend_auxiliary_separate(decay, beta, fa, x, wa, wb, wbeta)

    @jit
    def _frontend_auxiliary_concurrent(self, decay, beta, fa, x, wa, wb, wbeta):
        if const_expr(self.config.fa_width != 128):
            self.frontend_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for task in range(get_block_idx(), 2 * groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                group = task % groups
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                if task < groups:
                    stage = BetaProjectionStage_TP4MB8(self.auxiliary_rows, 0, self.config.auxiliary_weight_l2_cache_ctl, tile_width=(self.num_heads + 15) // 16 * 16, row_capacity=self.auxiliary_rows)
                    stage.project_to_gm(hidden, wbeta, tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
                    vec_sync_all()
                else:
                    stage = ProjectionStage_TP4MB8(self.auxiliary_rows, 0, self.config.auxiliary_weight_l2_cache_ctl, row_capacity=self.auxiliary_rows)
                    if const_expr(self.config.split_fb):
                        stage.project_to_gm(hidden, wa, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)), 0, 56)
                        vec_sync_all()
                    else:
                        low_rank = LowRankDecayStage_TP4MB8(stage, self.num_heads)
                        low_rank.project(tile_slice(decay, (self.auxiliary_rows, self.num_heads * TILE), (group, 0)), hidden, wa, wb, 56, subblock)

    @jit
    def _frontend_auxiliary_separate(self, decay, beta, fa, x, wa, wb, wbeta):
        if const_expr(self.config.fa_width != 128):
            self.frontend_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = BetaProjectionStage_TP4MB8(self.auxiliary_rows, 0, self.config.auxiliary_weight_l2_cache_ctl, tile_width=(self.num_heads + 15) // 16 * 16, row_capacity=self.auxiliary_rows)
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                stage.project_to_gm(hidden, wbeta, tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
                vec_sync_all()
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = ProjectionStage_TP4MB8(self.auxiliary_rows, 0, self.config.auxiliary_weight_l2_cache_ctl, row_capacity=self.auxiliary_rows)
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                if const_expr(self.config.split_fb):
                    stage.project_to_gm(hidden, wa, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)), 0, 56)
                    vec_sync_all()
                else:
                    low_rank = LowRankDecayStage_TP4MB8(stage, self.num_heads)
                    low_rank.project(tile_slice(decay, (self.auxiliary_rows, self.num_heads * TILE), (group, 0)), hidden, wa, wb, 56, subblock)

    @jit
    def frontend_fb(self, decay, fa, wb):
        groups = fa.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * self.num_heads, CORE_NUM):
            group = task // self.num_heads
            head = task % self.num_heads
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage_TP4MB8(self.auxiliary_rows, 0, 0, row_capacity=self.auxiliary_rows)
            a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.auxiliary_rows, TILE)), depth=1).next_write()
            b = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1).next_write()
            mem_copy(a, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)))
            mem_copy(b, tile_slice(wb, (TILE, TILE), (head, 0)))
            stage.matmul_resident(a, b)
            stage.publish_result(tile_slice(decay, (self.auxiliary_rows, TILE), (group, head)))
            vec_sync_all()

    @jit
    def _configure_recurrent(self, _recurrent_stage):
        """Static schedules use the policies installed by the stage constructor."""
        return

    @jit
    def backend(self, out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps):
        total = replay_decay.shape[0] * self.num_heads
        slots = ceil_div(total, 64)
        recurrent = RecurrentStage(128, self.num_heads, self.config, state_buffer_depth=2 if self.num_heads == 12 else 1)
        self._configure_recurrent(recurrent)
        output_gate = OutputGateStage()
        resident = self.config.resident_output_weight and self.num_heads == 6
        kc = self.config.output_kc or (384 if self.publish_rows <= 64 else 256)
        if self.publish_rows == 256 and resident:
            kc = 128
        output = OutputProjectionStage_TP8MB8(256, self.publish_rows, kc=kc, tiles_per_core=1, resident_weight=resident, row_capacity=self.publish_rows, num_heads=self.num_heads, allow_tail=self.config.ragged_output)
        output.prefetch_weight(wo)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        if first < total:
            prefetch_recurrent_item_TP8MB8(recurrent, output_gate, q, k, v, decay, gate, beta, first, replay_decay.shape[0], 8, self.num_heads, 128, nb_group_batch=self.publish_rows // 8)
            prefetch_recurrent_state_TP8MB8(recurrent, initial, replay_k, replay_decay, first, replay_decay.shape[0], 8, self.num_heads, 128, nb_group_batch=self.publish_rows // 8)
        for slot in range(slots):
            item = slot * 64 + first
            if item < total:
                _mc2_run_recurrent_wave_packed(recurrent, output_gate, q, k, v, decay, gate, beta, initial, replay_u, replay_k, replay_decay, item, item + 1, replay_decay.shape[0], 8, self.num_heads, 128, scale, lower, eps, self.mc2_gated, defer_final_snapshot=True, first_inputs_prefetched=True, first_state_prefetched=True, next_item_stride=64, nb_group_batch=self.publish_rows // 8, checkpoint_prefetched=self.num_heads == 12)
            before = slot * 64
            after = (slot + 1) * 64 if (slot + 1) * 64 < total else total
            jobs = self.publish_rows // 8 * self.num_heads
            ready_before = before // jobs
            ready_after = after // jobs
            if const_expr(self.config.ragged_output):
                if after == total:
                    ready_after = ceil_div(after, jobs)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            for chunk in range(ready_before, ready_after):
                output.project(out, self.mc2_gated, wo, self.num_heads, chunk)
                _mc2_mb8_publish(self.mc2_flags, chunk)
            onchip_rewind(reset_sync_id=True)

class _ProjectionScheduleOperations_TP8MB8(TPSchedule_TP8MB8):
    """Shared constructor and Conv prefetches for both projection schedules."""

    def __init__(self, heads, rows, width):
        config = Schedule(main_rows=rows, main_width=width, ragged_main=width == 256, split_fb=True, ragged_output=True)
        super().__init__(heads, rows, 32, 64, config)
        self.heads = heads
        self.projection_groups = 4 * heads // 3
        self.row_capacity = rows

    @jit
    def _prefetch_n384_panel(self, conv_stage: ConvSiluStage_TP4MB8, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index != 0:
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _prefetch_n256_panel(self, conv_stage: ConvSiluStage_TP4MB8, selected_history, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base, batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)), tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index != 0:
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)), tile_slice(state_view[None, history_offset:history_offset + CONV_KERNEL - 1, None], (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _consume_n384_triplet(self, projection_stage: _Projection384Operations_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx):
        history0 = selected_history[0 * (batches_per_subblock * (CONV_KERNEL - 1)):(0 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)), 0 * TILE:(0 + 1) * TILE]
        history1 = selected_history[1 * (batches_per_subblock * (CONV_KERNEL - 1)):(1 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)), 0 * TILE:(0 + 1) * TILE]
        history2 = selected_history[2 * (batches_per_subblock * (CONV_KERNEL - 1)):(2 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)), 0 * TILE:(0 + 1) * TILE]
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(conv_stage, history0, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 0)
        self._prefetch_n384_panel(conv_stage, history1, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 1)
        self._prefetch_n384_panel(conv_stage, history2, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, n_macro, batch_base, batches_per_subblock, 2)
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(projection_stage, conv_stage, history0, weight0, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 0)
        projection_stage.acquire_result1()
        self._consume_n384_panel(projection_stage, conv_stage, history1, weight1, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 1)
        projection_stage.acquire_result2()
        self._consume_n384_panel(projection_stage, conv_stage, history2, weight2, q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, 2)

    @jit
    def _consume_n384_panel(self, projection_stage: _Projection384Operations_TP4MB8, conv_stage: ConvSiluStage_TP4MB8, selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    if cache_index == 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                        conv_stage.install_history(history_view)
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)), tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                        conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(tile_slice(state_view[None, 2:2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)), tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

class _Core32ProjectionSchedule_TP8MB8(_ProjectionScheduleOperations_TP8MB8):

    @jit
    def main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, n, logical_rows, enabled=True):
        self.enabled = enabled
        self.main_rows = logical_rows
        self.num_heads = self.heads
        self.frontend_main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc)

    @jit
    def frontend_main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc):
        groups = ceil_div(x.shape[0], self.main_rows) if const_expr(self.config.ragged_main) else x.shape[0] // self.main_rows
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            if not self.enabled:
                task_count = 0
            batches = self.main_rows // 16
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _Core32Projection256_TP4MB8(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.row_capacity // 2)
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * (self.row_capacity // 16) * 3 * TILE,))).view(2 * batches * 3, 128)
                batch_base = group * (self.main_rows // 8) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.num_heads // 2)
                h0 = history[0 * (batches * 3):(0 + 1) * (batches * 3), 0 * 128:(0 + 1) * 128]
                h1 = history[1 * (batches * 3):(1 + 1) * (batches * 3), 0 * 128:(0 + 1) * 128]
                self._prefetch_n256_panel(convolution, h0, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 0)
                self._prefetch_n256_panel(convolution, h1, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 1)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, h0, tile_slice(convolution.weight, (4, 128), (0, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2)
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, h1, tile_slice(convolution.weight, (4, 128), (1, 0)), q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2 + 1)
        elif const_expr(self.config.main_width == 384):
            task_count = groups * self.projection_groups
            if not self.enabled:
                task_count = 0
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _Core32Projection384_TP4MB8(self.main_rows, 0, self.config.main_weight_l2_cache_ctl)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.row_capacity // 2)
                batches = self.main_rows // 16
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * (self.row_capacity // 16) * 3 * TILE,))).view(3 * batches * 3, TILE)
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(projection, convolution, history, q, k, v, gate, conv, conv_indices, conv_accepted, wc, group, macro, group * (self.main_rows // 8) + subblock * batches, batches, subblock)
        else:
            for task in range(get_block_idx(), groups * 4 * self.num_heads, get_block_num()):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage_TP4MB8(self.main_rows, 0, self.config.main_weight_l2_cache_ctl, row_capacity=self.main_rows)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage_TP4MB8(8, self.main_rows // 2, self.row_capacity // 2)
                self._run_qkvg_task(projection, convolution, tile_slice(x, make_tiler((self.main_rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)), tile_slice(q, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(k, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(v, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), tile_slice(gate, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)), wqkv, wz, conv, conv_indices, conv_accepted, wc, 0 if head < 3 * self.num_heads else 1, head if head < 3 * self.num_heads else head - 3 * self.num_heads, group * (self.main_rows // 8), self.main_rows // 8, subblock, 56)

class _PhaseSchedule_TP8MB8(TPSchedule_TP8MB8):
    """Keep measured output geometry while sharing runtime cache controls."""

    @jit
    def _configure_recurrent(self, _recurrent_stage):
        _recurrent_stage.store_policy = self.store_policy
        _recurrent_stage.load_policy = self.load_policy

def plan_TP8MB8(model_batch, tp, cores):
    if (model_batch, tp, cores) != (8, 8, 32):
        raise ValueError('Fixed TP8/MB8/32 AIC only')
    return dict(main_m=128, main_n=384, weight_policy=1)

class _Fixed32Stages_TP8MB8:

    def __init__(self):
        self.main384 = _Core32ProjectionSchedule_TP8MB8(12, 128, 384)
        self.aux0 = TPSchedule_TP8MB8(12, 128, 32, 64, _OriginalProducerSchedule(fa_width=32))
        self.aux1 = TPSchedule_TP8MB8(12, 128, 64, 64, _OriginalProducerSchedule(fa_width=64))
        self.back2 = _PhaseSchedule_TP8MB8(12, 128, 64, 64, _OriginalProducerSchedule(publish_rows=64, ragged_output=True, output_kc=256))

class MegaRecurrentKDAReplaySSMKernel_TP8MB8:

    def __init__(self):
        self.stage = _Fixed32Stages_TP8MB8()

    @kernel
    def kernel(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv12, wa, wb12, wbeta12, wz12, gamma, wo12, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, comm_pack_rows, comm_flags, final_output, comm_done, packed_gated):
        if get_block_idx() == 0:
            cube_store_bypass(comm_done.ptr((0,)), 0)
        self.stage.back2.mc2_pack_rows = 8
        self.stage.back2.mc2_flags = comm_flags
        self.stage.back2.mc2_gated = packed_gated
        stage = self.stage
        stage.main384.main_policy = dtypes.int32(1)
        stage.main384.main(q, k, v, gate, x, wqkv12, wz12, conv, conv_indices, conv_accepted, wc, 12, 128, True)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        stage.aux1.frontend_auxiliary(decay, beta, fa, x, wa, wb12, wbeta12)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        stage.aux1.frontend_fb(decay, fa, wb12)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        stage.back2.store_policy = dtypes.int32(4)
        stage.back2.load_policy = dtypes.int32(2)
        stage.back2.backend(out, q, k, v, decay, gate, beta, gamma, wo12, alog, bias, initial, replay_u, replay_k, replay_decay, scale, lower, eps)
        global_sync_all()
        if get_block_idx() == 0:
            cube_busy_wait(comm_done[0], dtypes.int32(1))
            cube_busy_wait(comm_done[2], dtypes.int32(0))
            for publication in range(replay_decay.shape[0] // 8):
                cube_store_bypass(comm_flags.ptr((publication, 0)), 0)
        global_sync_all()

    @host
    def run(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv12, wa, wb12, wbeta12, wz12, gamma, wo12, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, launch_cores, comm_pack_rows, comm_flags, final_output, comm_done, packed_gated):
        self.kernel[32](out, q, k, v, decay, gate, beta, fa, norm, x, wqkv12, wa, wb12, wbeta12, wz12, gamma, wo12, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, comm_pack_rows, comm_flags, final_output, comm_done, packed_gated)

def specification_TP8MB8():
    """Fixed TP8/MB8/32 AIC; only cache pool extents are dynamic."""
    n = 12
    b = 64
    rows = 8 * b
    p = 128 * n
    beta_width = 16 * ((n + 15) // 16)
    conv_pool = cannbotdsl.Dim('conv_pool')
    tokens = cannbotdsl.Dim('conv_tokens', min=10)
    bf, fp = (dtypes.bfloat16, dtypes.float32)
    return (TensorSpec((rows, HIDDEN_SIZE), bf), *(TensorSpec((rows, p), bf) for _ in range(5)), TensorSpec((rows, beta_width), bf), TensorSpec((rows, 128), bf), TensorSpec((128, 128), fp), TensorSpec((rows, HIDDEN_SIZE), bf), *(TensorSpec((3 * 128 * h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), TensorSpec((128, HIDDEN_SIZE), bf, storage_format='nz'), *(TensorSpec((128 * h, 128), bf, storage_format='nz') for h in (n,)), *(TensorSpec((h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), *(TensorSpec((128 * h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), TensorSpec((128,), fp), *(TensorSpec((HIDDEN_SIZE, 128 * heads), bf, storage_format='nz') for heads in (n,)), TensorSpec((n,), fp), TensorSpec((n, 128), fp), TensorSpec((b, n, 128, 128), fp), TensorSpec((b, 8, n, 128), dtypes.float16), TensorSpec((b, 8, n, 128), dtypes.float16), TensorSpec((b, 8, n, 128), fp), TensorSpec((conv_pool, tokens, 3 * p), bf), TensorSpec((b,), dtypes.int32), TensorSpec((b,), dtypes.int32), TensorSpec((3, n, 4, 128), bf), fp, fp, fp, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, TensorSpec((64, 16), dtypes.int32), TensorSpec((64, HIDDEN_SIZE), bf), TensorSpec((16,), dtypes.int32), TensorSpec((rows, p), bf))
_COMPILED_FNS_TP8MB8 = {}
_LAUNCHES_TP8MB8 = {}

def compiled_entry_TP8MB8(device):
    device = torch.device(device)
    if device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    key = ('megakda_replayssm_unified_dynamic_logical_m', device)
    if key not in _COMPILED_FNS_TP8MB8:
        op = MegaRecurrentKDAReplaySSMKernel_TP8MB8()
        _COMPILED_FNS_TP8MB8[key] = cannbotdsl.compile(op.run, *specification_TP8MB8())
    return _COMPILED_FNS_TP8MB8[key]

def _invoke_multicore_launch_TP8MB8(launch, output, call, scalars, geometry):
    b, s, h = map(int, call.hidden_states.shape)
    n = int(call.beta_weight.shape[0])
    weights = (call.qkv_weight, call.decay_a_weight, call.decay_b_weight, call.beta_weight, call.output_gate_weight, call.output_norm_weight, call.output_weight, call.a_log, call.dt_bias)
    scale, lower, eps, cores = scalars
    launch.fn(output, *launch.workspace_views, launch.norm_exchange, call.hidden_states.view(b * s, h), *weights, call.recurrent_state, call.replay_u, call.replay_k, call.replay_decay, call.conv_state, call.conv_indices, call.conv_accepted, _pack_conv_weights(call.conv_weight, n), scale, lower, eps, *geometry, cores, call.pack_rows, call.comm_flags, call.final_output, call.comm_done, launch.packed_gated)

def _prepare_mega_launch_TP8MB8(hidden_states, b, s, n):
    key = (n, b, hidden_states.device)
    launch = _LAUNCHES_TP8MB8.get(key)
    if launch is None:
        widths = (n * 128,) * 5 + ((n + 15) // 16 * 16, 128)
        workspace = torch.empty(b * s * sum(widths), dtype=torch.bfloat16, device=hidden_states.device)
        launch = _CompiledLaunch_TP8MB8(compiled_entry_TP8MB8(hidden_states.device), workspace, _mega_workspace_views(workspace, b * s, widths), torch.empty(128, 128, dtype=torch.float32, device=hidden_states.device))
        launch.packed_gated = torch.empty((b * s, n * 128), dtype=torch.bfloat16, device=hidden_states.device)
        _LAUNCHES_TP8MB8[key] = launch
    return launch

def _validate_replay_call_TP8MB8(call):
    if tuple(call.hidden_states.shape) != (64, 8, 7168) or int(call.beta_weight.shape[0]) != 12 or call.comm_world != 8:
        raise ValueError('Fixed TP8/MB8/S8/N12 producer only')
    if call.pack_rows != 8 or call.comm_flags is None:
        raise ValueError('Require B1 packing and a fresh flag root')
    shape = _validate_mega_hidden_TP4MB8(call.hidden_states, call.beta_weight)
    batch_size, seq_len, hidden_size, num_heads = shape
    _validate_replay_weights(call.hidden_states, hidden_size, num_heads, call.qkv_weight, call.decay_a_weight, call.decay_b_weight, call.beta_weight, call.output_gate_weight, call.output_norm_weight, call.output_weight, call.conv_weight)
    _validate_replay_state(call.hidden_states, batch_size, seq_len, num_heads, call.conv_state, call.recurrent_state, (call.replay_u, call.replay_k, call.replay_decay), call.a_log, call.dt_bias)
    scalar_values = _validate_runtime_scalars(call.scale, call.lower_bound, call.rms_norm_eps)
    index_tensors = (('conv_state_indices', call.conv_indices), ('conv_num_accepted_tokens', call.conv_accepted))
    _validate_replay_indices(call.hidden_states.device, batch_size, index_tensors)
    launch_cores = _device_block_num_TP4MB8(call.hidden_states)
    return (shape, (*scalar_values, launch_cores))

def plan_TP8MB16(model_batch, tp, cores):
    if (model_batch, tp, cores) != (16, 8, 32):
        raise ValueError('Fixed TP8/MB16/32 AIC only')
    return dict(main_m=128, main_n=384, weight_policy=4)

class MegaRecurrentKDAReplaySSMKernel_TP8MB16:

    def __init__(self):
        self.stage = _DelayedProjectionSchedule_TP4MB16(12)

    @kernel
    def kernel(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv12, wa, wb12, wbeta12, wz12, gamma, wo12, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, comm_world, comm_pack_world, comm_pack_rows, comm_flags, final_output, comm_done):
        if get_block_idx() == 0:
            cube_store_bypass(comm_done.ptr((0,)), 0)
        self.stage.mc2_world = 8
        self.stage.mc2_pack_world = 8
        self.stage.mc2_pack_rows = 32
        self.stage.mc2_flags = comm_flags
        self.stage.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv12, wa, wb12, wbeta12, wz12, gamma, wo12, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy)
        global_sync_all()
        if get_block_idx() == 0:
            cube_busy_wait(comm_done[0], dtypes.int32(1))
            cube_busy_wait(comm_done[2], dtypes.int32(0))
            for publication in range(4):
                cube_store_bypass(comm_flags.ptr((publication, 0)), 0)
        global_sync_all()

    @host
    def run(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv12, wa, wb12, wbeta12, wz12, gamma, wo12, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, launch_cores, comm_world, comm_pack_world, comm_pack_rows, comm_flags, final_output, comm_done):
        self.kernel[32](out, q, k, v, decay, gate, beta, fa, norm, x, wqkv12, wa, wb12, wbeta12, wz12, gamma, wo12, alog, bias, initial, replay_u, replay_k, replay_decay, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, comm_world, comm_pack_world, comm_pack_rows, comm_flags, final_output, comm_done)

def specification_TP8MB16():
    """Fixed TP8/MB16/32 AIC; only cache pool extents are dynamic."""
    n = 12
    b = 128
    rows = 8 * b
    p = 128 * n
    beta_width = 16 * ((n + 15) // 16)
    conv_pool = cannbotdsl.Dim('conv_pool')
    tokens = cannbotdsl.Dim('conv_tokens', min=10)
    bf, fp = (dtypes.bfloat16, dtypes.float32)
    return (TensorSpec((rows, HIDDEN_SIZE), bf), *(TensorSpec((rows, p), bf) for _ in range(5)), TensorSpec((rows, beta_width), bf), TensorSpec((rows, 128), bf), TensorSpec((128, 128), fp), TensorSpec((rows, HIDDEN_SIZE), bf), *(TensorSpec((3 * 128 * h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), TensorSpec((128, HIDDEN_SIZE), bf, storage_format='nz'), *(TensorSpec((128 * h, 128), bf, storage_format='nz') for h in (n,)), *(TensorSpec((h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), *(TensorSpec((128 * h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), TensorSpec((128,), fp), *(TensorSpec((HIDDEN_SIZE, 128 * heads), bf, storage_format='nz') for heads in (n,)), TensorSpec((n,), fp), TensorSpec((n, 128), fp), TensorSpec((b, n, 128, 128), fp), TensorSpec((b, 8, n, 128), dtypes.float16), TensorSpec((b, 8, n, 128), dtypes.float16), TensorSpec((b, 8, n, 128), fp), TensorSpec((conv_pool, tokens, 3 * p), bf), TensorSpec((b,), dtypes.int32), TensorSpec((b,), dtypes.int32), TensorSpec((3, n, 4, 128), bf), fp, fp, fp, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, TensorSpec((64, 16), dtypes.int32), TensorSpec((128, HIDDEN_SIZE), bf), TensorSpec((16,), dtypes.int32))
_COMPILED_FNS_TP8MB16 = {}
_LAUNCHES_TP8MB16 = {}

def compiled_entry_TP8MB16(device):
    device = torch.device(device)
    if device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    key = ('megakda_replayssm_unified_dynamic_logical_m', device)
    if key not in _COMPILED_FNS_TP8MB16:
        op = MegaRecurrentKDAReplaySSMKernel_TP8MB16()
        _COMPILED_FNS_TP8MB16[key] = cannbotdsl.compile(op.run, *specification_TP8MB16())
    return _COMPILED_FNS_TP8MB16[key]

def _prepare_mega_launch_TP8MB16(hidden_states, b, s, n):
    key = (n, b, hidden_states.device)
    launch = _LAUNCHES_TP8MB16.get(key)
    if launch is None:
        widths = (n * 128,) * 5 + ((n + 15) // 16 * 16, 128)
        workspace = torch.empty(b * s * sum(widths), dtype=torch.bfloat16, device=hidden_states.device)
        launch = _CompiledLaunch_Generic(compiled_entry_TP8MB16(hidden_states.device), workspace, _mega_workspace_views(workspace, b * s, widths), torch.empty(128, 128, dtype=torch.float32, device=hidden_states.device))
        _LAUNCHES_TP8MB16[key] = launch
    return launch

def _validate_replay_call_TP8MB16(call):
    if tuple(call.hidden_states.shape) != (128, 8, 7168) or int(call.beta_weight.shape[0]) != 12 or call.comm_world != 8:
        raise ValueError('Latest-source B4 quarter producer requires TP8/MB16, B128/S8/N12, comm_world=8')
    shape = _validate_mega_hidden_TP4MB8(call.hidden_states, call.beta_weight)
    batch_size, seq_len, hidden_size, num_heads = shape
    _validate_replay_weights(call.hidden_states, hidden_size, num_heads, call.qkv_weight, call.decay_a_weight, call.decay_b_weight, call.beta_weight, call.output_gate_weight, call.output_norm_weight, call.output_weight, call.conv_weight)
    _validate_replay_state(call.hidden_states, batch_size, seq_len, num_heads, call.conv_state, call.recurrent_state, (call.replay_u, call.replay_k, call.replay_decay), call.a_log, call.dt_bias)
    scalar_values = _validate_runtime_scalars(call.scale, call.lower_bound, call.rms_norm_eps)
    index_tensors = (('conv_state_indices', call.conv_indices), ('conv_num_accepted_tokens', call.conv_accepted))
    _validate_replay_indices(call.hidden_states.device, batch_size, index_tensors)
    launch_cores = _device_block_num_TP4MB8(call.hidden_states)
    return (shape, (*scalar_values, launch_cores))
from math import gcd
import ctypes, datetime, itertools, json
import torch.distributed as dist
from cannbotdsl.ops.distributed import _hccl
import hashlib
import importlib
import os
from pathlib import Path
DSL_VERSION = '0.8.0'
MEASURED = {(4, 8): (4, 112, 128), (4, 16): (4, 112, 128), (8, 8): (1, 28, 64), (8, 16): (4, 112, 256)}

def select_plan(tp, mb):
    if type(tp) is not int or tp != 8 or type(mb) is not int or mb != 8:
        raise ValueError('This release supports TP8 per-rank B8 only')
    return dict(tp=tp, mb=mb, heads=12, batch=tp * mb, module=f'tp8_mb{mb}_single_mc2', layout='chunk-major', local_chunk=1, chunks=mb, fanout=28, publish_rows=64, publications=mb, flags_shape=[64, 16], CCU_tasks_per_call=mb + 2, full_RS_input_bytes=tp * mb * 8 * 7168 * 2, full_RS_output_bytes=mb * 8 * 7168 * 2, tuning_status='B8_R25_SINGLE_ROUND_SOURCE_VALIDATED_PACKAGE_PENDING', historical_schedule_hardware_validated=False, current_revision_hardware_validated=False, all_TP_ranks_required=True)

def acquire_mesh(comm, group, memory, tag):
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    global_ranks = dist.get_process_group_ranks(group)
    layer = _hccl.get_rank_graph_layers(comm)[0]
    fn = _hccl._libhccl_fwk.HcclRankGraphGetEndpointInfo
    fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_hccl.EndpointDesc), ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p]
    fn.restype = ctypes.c_int

    def die(endpoint, owner):
        result = ctypes.c_uint32()
        status = fn(comm, owner, ctypes.byref(endpoint), 1, ctypes.sizeof(result), ctypes.byref(result))
        if status:
            raise RuntimeError(('HcclRankGraphGetEndpointInfo(DIE_ID)', status))
        return result.value

    def endpoint_key(endpoint):
        size = 4 if endpoint.commAddr.type in (0, 2) else 16
        return [endpoint.protocol, endpoint.commAddr.type, bytes(endpoint.commAddr.raws)[:size].hex()]
    links_by_peer = {}
    metadata = []
    for peer in range(world):
        if peer == rank:
            continue
        links, _ = _hccl.get_links(comm, layer, rank, peer)
        supported = []
        for borrowed_link in links:
            link = _hccl.CommLink.from_buffer_copy(bytes(borrowed_link))
            if link.linkAttr.linkProtocol != _hccl.COMM_PROTOCOL_UBC_CTP:
                continue
            a = die(link.srcEndpointDesc, rank)
            source, destination = (endpoint_key(link.srcEndpointDesc), endpoint_key(link.dstEndpointDesc))
            supported.append((a, source, destination, link))
            metadata.append([peer, a, source, destination])
        if not supported:
            raise RuntimeError(('No public CCU UBC_CTP peer link', rank, peer))
        links_by_peer[peer] = supported
    store = dist.distributed_c10d._get_default_store()
    prefix = 'MC2-CCU-dies-' + tag + '-' + ','.join(map(str, global_ranks))
    keys = [prefix + '-' + str(r) for r in range(world)]
    store.set(keys[rank], json.dumps(metadata))
    store.wait(keys, datetime.timedelta(seconds=120))
    metadata_all = [json.loads(store.get(k)) for k in keys]
    possible = [sorted({row[1] for row in rows}) for rows in metadata_all]
    selected = None

    def paired(r, peer, rdie, pdie, source=None, destination=None):
        return any((row[0] == peer and row[1] == rdie and (source is None or row[2] == source) and (destination is None or row[3] == destination) and any((other[0] == r and other[1] == pdie and (other[2] == row[3]) and (other[3] == row[2]) for other in metadata_all[peer])) for row in metadata_all[r]))
    for assignment in itertools.product(*possible):
        if all((all((paired(r, peer, assignment[r], assignment[peer]) for peer in range(world) if peer != r)) for r in range(world))):
            selected = assignment
            break
    if selected is None:
        raise RuntimeError('No mutually compatible one-die CCU mesh; need explicit multi-die program')
    descriptions = (_hccl.HcclChannelDesc * (world - 1))()
    index = 0
    for peer in range(world):
        if peer == rank:
            continue
        a, source, destination, link = next(((a, source, destination, link) for a, source, destination, link in links_by_peer[peer] if a == selected[rank] and paired(rank, peer, a, selected[peer], source, destination)))
        desc = descriptions[index]
        _hccl.init_channel_desc(desc)
        desc.remote_rank = peer
        desc.channel_protocol = _hccl.COMM_PROTOCOL_UBC_CTP
        desc.notify_num = 3
        desc.local_endpoint = link.srcEndpointDesc
        desc.remote_endpoint = link.dstEndpointDesc
        assert endpoint_key(desc.local_endpoint) == source and endpoint_key(desc.remote_endpoint) == destination
        desc.mem_handles = None
        desc.mem_handle_num = 0
        index += 1
    channels = (ctypes.c_uint64 * (world - 1))()
    print('MC2_CHANNEL_MESH_ACQUIRE_START', rank, world, flush=True)
    status = _hccl._libhccl_fwk.HcclChannelAcquire(comm, 5, descriptions, world - 1, channels)
    if status:
        raise RuntimeError(('HcclChannelAcquire full CCU mesh', rank, status))
    print('MC2_CHANNEL_MESH_ACQUIRE_PASS', rank, world, flush=True)
    return (list(channels), selected[rank], dict(local_rank=rank, rank_dies=list(selected), links=metadata_all, acquire_mode='full mesh; explicit CCU token; no cached-channel memory update'))
PACKAGE = Path(__file__).resolve().parent
_BOUND = {}
_NEXT = 1
_READONLY = (1,2,3,4,5,6,7,8,16,17)
_SCHEMA = torch.library.Library('megakda_replayssm_pr6_b4b8_ccu_v2', 'DEF')
_SCHEMA.define('run(Tensor hidden, Tensor(a!) conv, Tensor checkpoint, Tensor(b!) replay_u, Tensor(c!) replay_k, Tensor(d!) replay_decay, Tensor conv_indices, Tensor conv_accepted, int plan_id) -> Tensor')

def _dispatch(hidden,conv,checkpoint,replay_u,replay_k,replay_decay,conv_indices,conv_accepted,plan_id):
    binding=_BOUND[plan_id]
    values=list(binding.arguments)
    if tuple(values[i].data_ptr() for i in _READONLY)!=binding._readonly_roots:
        raise ValueError('Bound readonly storage changed')
    if tuple(t.data_ptr() for t in (binding.packed_full,binding.flags,binding.done))!=binding._buffer_roots:
        raise ValueError('Bound CCU buffer storage changed')
    values[0]=hidden
    for i,value in zip((9,10,11,12,13,14,15),(conv,checkpoint,replay_u,replay_k,replay_decay,conv_indices,conv_accepted)):
        values[i]=value
    output = torch.empty((binding.mb * 8, 7168), dtype=torch.bfloat16, device=hidden.device)
    binding._execute(tuple(values),output)
    binding.output = output
    binding.reduced_columns = output
    return output

_IMPL = torch.library.Library('megakda_replayssm_pr6_b4b8_ccu_v2','IMPL','PrivateUse1')
_IMPL.impl('run',_dispatch)
_META = torch.library.Library('megakda_replayssm_pr6_b4b8_ccu_v2','IMPL','Meta')
_META.impl('run',lambda hidden,*args:hidden.new_empty((hidden.shape[0],7168)))

def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _checked_file(root, name, expected):
    path = root / name
    if not path.is_file() or _sha(path) != expected:
        raise RuntimeError(f'Artifact is absent or its hash changed: {path}')
    return path

def _register_tuner_scope(comm, packaged_tuner):
    """Limit the optional package tuner to this caller-owned MC2 RS group."""
    selected = os.environ.get('HCCL_TUNER_PLUGIN')
    if not selected or Path(selected).resolve() != packaged_tuner:
        return None
    library = ctypes.CDLL(str(packaged_tuner))
    library.mc2_tuner_require_comm.argtypes = [ctypes.c_void_p]
    library.mc2_tuner_require_comm.restype = ctypes.c_int
    library.mc2_tuner_release_comm.argtypes = [ctypes.c_void_p]
    library.mc2_tuner_release_comm.restype = ctypes.c_int
    if library.mc2_tuner_require_comm(comm):
        raise RuntimeError('Could not register the MC2 ReduceScatter tuner scope')
    return library


class _SharedCommunication:
    def __init__(self, binding, library, path, tuner_library):
        self.group = binding.group
        group = self.group
        self.device, self.rank, self.tp, self.mb = binding.device, binding.rank, binding.tp, binding.mb
        self.batch, self.spec = binding.batch, dict(binding.spec)
        self.users = set()
        self.failure = None
        self.ready = False
        self.plan = None
        self._tuner_scope = None
        self.flags = torch.zeros((64, 16), dtype=torch.int32, device=self.device)
        self.done = torch.zeros(16, dtype=torch.int32, device=self.device)
        self.done[4] = self.rank
        self.packed_full = torch.empty((self.batch * 8, 7168), dtype=torch.bfloat16, device=self.device)
        self.output = torch.empty((self.mb * 8, 7168), dtype=torch.bfloat16, device=self.device)
        self.reduced_columns = self.output
        self.comm_stream = torch.npu.Stream()
        self.data_stream = torch.npu.Stream()
        comm_name = group._get_backend(torch.device('npu')).get_hccl_comm_name(self.device.index)
        self.comm = _hccl.get_comm_handle(comm_name)
        self.memory_tag = f'MegaKDA_TP{self.tp}_MB{self.mb}_COMM{_NEXT}'
        self.memory = _hccl.register_mem(self.comm, self.memory_tag, self.packed_full.data_ptr(), self.packed_full.numel() * 2)
        self.channels, die, self.topology = acquire_mesh(self.comm, group, self.memory, self.memory_tag)
        self.CCU_binary_sha256 = library['binary_sha256']
        self.CCU_source_sha256 = library['source_sha256']
        self.lib = ctypes.CDLL(str(path))
        self.lib.mc2_column_error.restype = ctypes.c_char_p
        self.lib.mc2_column_prepare.argtypes = [ctypes.c_void_p] + [ctypes.c_uint32] * 7 + [ctypes.POINTER(ctypes.c_uint64)] + [ctypes.c_uint64] * 4
        self.lib.mc2_column_prepare.restype = ctypes.c_void_p
        self.lib.mc2_column_set_target.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self.lib.mc2_column_set_target.restype = ctypes.c_int
        for name in ('mc2_column_launch_ready', 'mc2_column_launch_data', 'mc2_column_launch_finish'):
            function = getattr(self.lib, name)
            function.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            function.restype = ctypes.c_int
        channel_array = (ctypes.c_uint64 * len(self.channels))(*self.channels)
        self.lib.mc2_column_resources.argtypes = [ctypes.c_void_p]
        self.lib.mc2_column_resources.restype = ctypes.c_char_p
        self.plan = self.lib.mc2_column_prepare(self.comm, self.rank, self.tp, self.mb, self.spec['publish_rows'], self.spec['chunks'], self.tp, die, channel_array, self.packed_full.data_ptr(), self.output.data_ptr(), self.flags.data_ptr(), self.done.data_ptr())
        if not self.plan:
            raise RuntimeError(self.lib.mc2_column_error().decode())
        self._tuner_scope = _register_tuner_scope(self.comm, tuner_library)
        self.ready = True
        self.resource_report = json.loads(self.lib.mc2_column_resources(self.plan).decode())
        for tensor in (self.flags, self.done, self.packed_full, self.output):
            tensor.record_stream(self.comm_stream)
            tensor.record_stream(self.data_stream)

    def close(self):
        if self.plan:
            self.lib.mc2_column_free.argtypes = [ctypes.c_void_p]
            self.lib.mc2_column_free(self.plan)
            self.plan = None
        if self._tuner_scope is not None:
            self._tuner_scope.mc2_tuner_release_comm(self.comm)
            self._tuner_scope = None


_COMMUNICATION_BINDINGS = {}
_COMMUNICATION_FIELDS = ('flags', 'done', 'packed_full', 'output', 'reduced_columns',
    'comm_stream', 'data_stream', 'comm', 'memory_tag', 'memory', 'channels', 'topology',
    'CCU_binary_sha256', 'CCU_source_sha256', 'lib', 'plan', 'resource_report')

def _communication_binding(binding, library, path, tuner_library):
    communication_key = (binding.group.group_name, binding.device, tuple(binding.arguments[0].shape))
    shared = _COMMUNICATION_BINDINGS.get(communication_key)
    if shared is None:
        # Retain partial allocations after failure until explicit group cleanup;
        # retrying initialization must not consume another set of HCCL resources.
        shared = _SharedCommunication.__new__(_SharedCommunication)
        shared.group, shared.failure, shared.ready = binding.group, None, False
        shared.plan, shared._tuner_scope = None, None
        _COMMUNICATION_BINDINGS[communication_key] = shared
        try:
            shared.__init__(binding, library, path, tuner_library)
        except Exception as exc:
            shared.failure = str(exc)
            raise
    elif shared.group is not binding.group:
        raise RuntimeError('Retire and clear the old communication group before reusing its name')
    if shared.failure is not None:
        raise RuntimeError('MC2 communication initialization previously failed; clear bindings and destroy the group before retrying: ' + shared.failure)
    if not shared.ready:
        raise RuntimeError('Serialize the first eager communication warmup on this group')
    if shared.CCU_binary_sha256 != library['binary_sha256']:
        raise RuntimeError('Use one communication library per group; retire graphs and clear the group before changing it')
    return shared

class MegaKDAReplaySSM_Single_mc2:
    """One registered op, one MIX kernel, internal CCU data/control tasks.

    This publication supports only TP8, per-rank B8, M64/B1 and eight complete data chunks.

    Pass the original 18 tensors followed by explicit scale, lower_bound,
    rms_norm_eps (use the caller's model value, e.g. 1e-5). Weights must already use FRACTAL_NZ and
    Conv weights must use [3,N,4,128]. The TP group must have a warmed native
    CCU-MS instance, e.g. run the native baseline ReduceScatter once first.

    The caller supplies a stream with 32 AIC / 64 AIV. The full input is
    [TP*MB,8,7168], N=12; the result is [8,8,7168]. No other TP/batch or smaller
    core-count fallback is provided. This class does not launch AllGather.
    """

    def __init__(self, arguments, group, *, native_dir=None, fanout=None):
        global _NEXT
        from importlib.metadata import version
        if version('cannbot-dsl').split('+')[0] != DSL_VERSION:
            raise RuntimeError('This source distribution requires cannbot-dsl ' + DSL_VERSION)
        self.arguments = tuple(arguments)
        if len(self.arguments) != 21:
            raise ValueError('Pass 18 tensors and all three explicit model scalars')
        self.group = group
        self.tp = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.batch = int(self.arguments[0].shape[0])
        if self.batch % self.tp:
            raise ValueError('The full input batch must be divisible by the TP group size')
        self.mb = self.batch // self.tp
        self.spec = select_plan(self.tp, self.mb)
        self._check_hidden(self.arguments[0])
        self._check_conv(self.arguments)
        self.device = self.arguments[0].device
        self.local_chunk = self.spec['local_chunk']
        expected_fanout = self.spec['fanout']
        if fanout is not None and fanout != expected_fanout:
            raise ValueError('Use the selected measured/default fanout; arbitrary tuning is not a public option')
        self.fanout = expected_fanout
        self.CCU_tasks_per_call = self.spec['CCU_tasks_per_call']
        self.b4_direct = True
        self.variant = self.spec['module'] + '_f' + str(self.fanout)
        native_dir = (PACKAGE / '_mc2' if native_dir is None else Path(native_dir)).resolve()
        packaged_native = (native_dir / 'communication_receipt.json').is_file()
        receipt_name = 'communication_receipt.json' if packaged_native else 'build_receipt.json'
        receipt = json.loads((native_dir / receipt_name).read_text())
        if receipt['dsl_version'].split('+')[0] != DSL_VERSION:
            raise RuntimeError('Rebuild natives with the source distribution DSL version')
        tuner = receipt['tuner']
        _checked_file(PACKAGE, tuner['source'], tuner['source_sha256'])
        _checked_file(PACKAGE, tuner['header'], tuner['header_sha256'])
        tuner_library = _checked_file(native_dir, tuner['binary'], tuner['binary_sha256'])
        artifact = next((row for row in receipt['kernels'] if row['variant'] == self.spec['module']))
        source = _checked_file(PACKAGE, artifact['source'], artifact['source_sha256'])
        self.spec['single_op_source_sha256'] = artifact['source_sha256']
        self.module = _KERNELS[self.spec['module']]
        mode = 'registered-Native' if packaged_native else 'explicit-native-directory'
        if getattr(self.module, '_mc2_BINARY_LOADING_MODE', mode) != mode:
            raise RuntimeError('Use one MC2 binary-loading mode per process')
        if packaged_native:
            if os.environ.get('CANNBOTDSL_NATIVE_BINARY_MODE') != 'require':
                raise RuntimeError('Packaged MC2 requires CANNBOTDSL_NATIVE_BINARY_MODE=require')
            _checked_file(PACKAGE / '_native', 'manifest.json', receipt['native_manifest_sha256'])
            self.native = self.module.compiled_entry(self.device)
        else:
            binary = _checked_file(native_dir, artifact['binary'], artifact['binary_sha256'])
            _checked_file(native_dir, artifact['metadata'], artifact['metadata_sha256'])
            self.native = cannbotdsl.load(str(binary))
            self.module.compiled_cache['megakda_replayssm_unified_dynamic_logical_m', self.device] = self.native
        self.module._mc2_BINARY_LOADING_MODE = mode
        self.spec['native_loading_mode'] = mode
        library = next(row for row in receipt['CCU_libraries'] if row['fanout'] == 28
                       and row['layout'] == self.spec['layout'] and row['local_chunk'] == self.local_chunk)
        _checked_file(PACKAGE, library['source'], library['source_sha256'])
        path = _checked_file(native_dir, library['binary'], library['binary_sha256'])
        shared = _communication_binding(self, library, path, tuner_library)
        self._communication = shared
        for name in _COMMUNICATION_FIELDS:
            setattr(self, name, getattr(shared, name))
        self.call = self._call(self.arguments)
        shape, self.scalars = self.module._validate_replay_call(self.call)
        self._validated_roots = self._signature(self.arguments)
        self.launch = self.module._prepare_mega_launch(self.arguments[0], *shape[:2], shape[3])
        selected = self.module.plan(self.mb, self.tp, 32)
        self.geometry = (selected['main_m'], selected['main_n'], selected.get('weight_policy', 4))
        self.plan_id = _NEXT
        _NEXT += 1
        self._readonly_roots = tuple(self.arguments[i].data_ptr() for i in _READONLY)
        self._buffer_roots = tuple(t.data_ptr() for t in (self.packed_full,self.flags,self.done))
        _BOUND[self.plan_id] = self
        shared.users.add(self.plan_id)
        for tensor in (self.flags, self.done, self.packed_full, self.output):
            tensor.record_stream(self.comm_stream)
            tensor.record_stream(self.data_stream)
        torch.npu.synchronize()

    def _call(self, arguments, output=None):
        if self.spec['layout'] == 'natural-rank-major':
            return self.module._ReplayCall(*arguments, comm_flags=self.flags, comm_done=self.done)
        return self.module._ReplayCall(*arguments, comm_world=self.tp, pack_world=self.tp, pack_rows=self.local_chunk * 8, comm_flags=self.flags, final_output=self.output if output is None else output, comm_done=self.done)

    @staticmethod
    def _signature(arguments):
        return tuple(((t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device, t.storage_offset()) for t in arguments[:18])) + arguments[18:]

    def _check_conv(self, arguments):
        conv = arguments[8]
        if tuple(conv.shape) != (3, 96 // self.tp, 4, 128) or not conv.is_contiguous():
            raise ValueError('Prepack Conv weights to contiguous [3,N,4,128] before binding; no per-call repack is part of this single MIX')

    def _check_hidden(self, hidden):
        if tuple(hidden.shape) != (self.batch, 8, 7168) or hidden.dtype != torch.bfloat16 or (not hidden.is_contiguous()):
            raise ValueError('Hidden input must be contiguous BF16 [TP*MB,8,7168]')
        if hidden.device != self.arguments[0].device:
            raise ValueError('Hidden input must stay on the bound device')

    def _execute(self, arguments, output):
        self._check_hidden(arguments[0])
        self._check_conv(arguments)
        if (tuple(output.shape) != (self.mb * 8, 7168) or output.dtype != torch.bfloat16
                or output.device != self.device or not output.is_contiguous()):
            raise ValueError('Output must be a contiguous local BF16 shard on the bound device')
        call = self._call(arguments, output)
        roots = self._signature(arguments)
        if roots != self._validated_roots:
            _, self.scalars = self.module._validate_replay_call(call)
            self._validated_roots = roots
        current = torch.npu.current_stream(self.device)
        for index in (0, 9, 10, 11, 12, 13, 14, 15):
            arguments[index].record_stream(current)
        output.record_stream(self.data_stream)
        if self.lib.mc2_column_set_target(self.plan, output.data_ptr()):
            raise RuntimeError(self.lib.mc2_column_error().decode())
        self.comm_stream.wait_stream(current)
        self.data_stream.wait_stream(current)
        for function, stream in ((self.lib.mc2_column_launch_ready, self.comm_stream), (self.lib.mc2_column_launch_data, self.data_stream)):
            if function(self.plan, stream.npu_stream):
                raise RuntimeError(self.lib.mc2_column_error().decode())
        self.data_stream.wait_stream(self.comm_stream)
        if self.lib.mc2_column_launch_finish(self.plan, self.data_stream.npu_stream):
            raise RuntimeError(self.lib.mc2_column_error().decode())
        self.module._invoke_multicore_launch(self.launch, self.packed_full, call, self.scalars, self.geometry)
        current.wait_stream(self.data_stream)
        return output

    def __call__(self, hidden=None):
        arguments = self.arguments if hidden is None else (hidden, *self.arguments[1:])
        return self.run(arguments)

    def run(self, arguments):
        """Use another layer's 18 tensors and explicit scalars, same TP/MB shape.

        Hidden, checkpoint, indices and accepted counts may be graph-produced
        tensors; each dispatch validates and uses the tensors it receives. Keep
        input allocations alive for every graph that captures them. Calls
        share private workspace and therefore must be serialized.
        """
        if self.plan_id not in _BOUND:
            raise RuntimeError('This binding is closed')
        arguments = tuple(arguments)
        if len(arguments) != 21:
            raise ValueError('Pass 18 tensors and three explicit scalars')
        if arguments[18:] != self.arguments[18:] or any(arguments[i] is not self.arguments[i] for i in _READONLY):
            raise ValueError('Use a separate layer binding for other readonly inputs or scalars')
        output = torch.ops.megakda_replayssm_pr6_b4b8_ccu_v2.run(arguments[0],arguments[9],arguments[10],arguments[11],arguments[12],arguments[13],arguments[14],arguments[15],self.plan_id)
        return output.view(self.mb, 8, 7168)

    def natural_full_output(self):
        """Validation helper; excluded from the operator and timed windows."""
        if self.spec['layout'] == 'natural-rank-major':
            return self.packed_full.view(self.batch, 8, 7168)
        return self.packed_full.view(self.mb // self.local_chunk, self.tp, self.local_chunk, 8, 7168).transpose(0, 1).reshape(self.batch, 8, 7168)

    def close(self):
        if self.plan_id in _BOUND:
            torch.npu.synchronize()
            _BOUND.pop(self.plan_id)
            self._communication.users.discard(self.plan_id)
            self.plan = None
_GROUP_BINDINGS = {}

def _group_binding(arguments, group):
    if group is None:
        raise ValueError('Pass the caller-owned CCU-MS ReduceScatter group explicitly')
    hidden = arguments[0]
    key = (group.group_name, hidden.device, int(hidden.shape[0]), id(arguments[1]))
    binding = _GROUP_BINDINGS.get(key)
    if binding is not None and binding.group is not group:
        raise RuntimeError('Process group name reused while an old MC2 binding is alive; retire old graphs and clear their bindings first')
    if binding is None:
        if torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing():
            raise RuntimeError('Warm up mega_recurrent_kda_replayssm_mc2 with this group, batch and layer eagerly before graph capture')
        binding = MegaKDAReplaySSM_Single_mc2(arguments, group)
        _GROUP_BINDINGS[key] = binding
    return binding

def clear_mega_recurrent_kda_replayssm_mc2_cache(group):
    """After retiring all graphs, release cached resources before destroying group.

    This does not destroy the caller-owned process group. All ranks must retire
    the same users before cleanup; cleanup must not run during graph capture.
    """
    if torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing():
        raise RuntimeError('Retire graphs before clearing MC2 group resources')
    for binding in list(_BOUND.values()):
        if binding.group is group:
            binding.close()
    for key, binding in list(_GROUP_BINDINGS.items()):
        if binding.group is group:
            del _GROUP_BINDINGS[key]
    for key, shared in list(_COMMUNICATION_BINDINGS.items()):
        if shared.group is group:
            shared.close()
            del _COMMUNICATION_BINDINGS[key]

def mega_recurrent_kda_replayssm_mc2(hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight, beta_projection_weight, output_gate_projection_weight, output_norm_weight, output_projection_weight, conv1d_weight, conv_state, recurrent_state, replay_u, replay_k, replay_decay, conv_state_indices, conv_num_accepted_tokens, A_log, dt_bias, scale, lower_bound, rms_norm_eps=1e-05, *, group):
    """Run ReplaySSM and a complete CCU-MS ReduceScatter in one MIX operation.

    The 21 mathematical arguments follow mega_recurrent_kda_replayssm. Pass the
    existing ``group`` used for the fragment's ReduceScatter. Eager warmup on all
    ranks prepares private CCU resources once per group/device/batch; layer weights have separate mathematical bindings;
    graph calls reuse them. Input is [TP*MB,8,7168]; output is [MB,8,7168].
    Conv/replay buffers are written, checkpoint is read-only. Commit and AG
    remain in the caller; do not apply another RS to the returned shard.
    Each call returns a fresh graph-managed output tensor.
    Serialize calls and retain input roots until their graphs have retired.
    """
    arguments = (hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight, beta_projection_weight, output_gate_projection_weight, output_norm_weight, output_projection_weight, conv1d_weight, conv_state, recurrent_state, replay_u, replay_k, replay_decay, conv_state_indices, conv_num_accepted_tokens, A_log, dt_bias, scale, lower_bound, rms_norm_eps)
    return _group_binding(arguments, group).run(arguments)

@export('mega_recurrent_kda_replayssm_mc2')
def export_mega_recurrent_kda_replayssm_mc2():
    for name in ('tp8_mb8_single_mc2',):
        variant = _KERNELS[name]
        handle = cannbotdsl.compile(variant.MegaRecurrentKDAReplaySSMKernel().run, *variant.specification())
        handle.close()

def specification_TP8MB4():
    """Fixed TP8/MB8/32 AIC; only cache pool extents are dynamic."""
    n = 12
    b = 32
    rows = 8 * b
    p = 128 * n
    beta_width = 16 * ((n + 15) // 16)
    conv_pool = cannbotdsl.Dim('conv_pool')
    tokens = cannbotdsl.Dim('conv_tokens', min=10)
    bf, fp = (dtypes.bfloat16, dtypes.float32)
    return (TensorSpec((rows, HIDDEN_SIZE), bf), *(TensorSpec((rows, p), bf) for _ in range(5)), TensorSpec((rows, beta_width), bf), TensorSpec((rows, 128), bf), TensorSpec((128, 128), fp), TensorSpec((rows, HIDDEN_SIZE), bf), *(TensorSpec((3 * 128 * h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), TensorSpec((128, HIDDEN_SIZE), bf, storage_format='nz'), *(TensorSpec((128 * h, 128), bf, storage_format='nz') for h in (n,)), *(TensorSpec((h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), *(TensorSpec((128 * h, HIDDEN_SIZE), bf, storage_format='nz') for h in (n,)), TensorSpec((128,), fp), *(TensorSpec((HIDDEN_SIZE, 128 * heads), bf, storage_format='nz') for heads in (n,)), TensorSpec((n,), fp), TensorSpec((n, 128), fp), TensorSpec((b, n, 128, 128), fp), TensorSpec((b, 8, n, 128), dtypes.float16), TensorSpec((b, 8, n, 128), dtypes.float16), TensorSpec((b, 8, n, 128), fp), TensorSpec((conv_pool, tokens, 3 * p), bf), TensorSpec((b,), dtypes.int32), TensorSpec((b,), dtypes.int32), TensorSpec((3, n, 4, 128), bf), fp, fp, fp, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, TensorSpec((64, 16), dtypes.int32), TensorSpec((32, HIDDEN_SIZE), bf), TensorSpec((16,), dtypes.int32), TensorSpec((rows, p), bf))

def compiled_entry_TP8MB4(device):
    device = torch.device(device)
    if device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    key = ('megakda_replayssm_unified_dynamic_logical_m', device)
    if key not in _COMPILED_FNS_TP8MB4:
        op = MegaRecurrentKDAReplaySSMKernel_TP8MB8()
        _COMPILED_FNS_TP8MB4[key] = cannbotdsl.compile(op.run, *specification_TP8MB4())
    return _COMPILED_FNS_TP8MB4[key]

def _prepare_mega_launch_TP8MB4(hidden_states, b, s, n):
    key = (n, b, hidden_states.device)
    launch = _LAUNCHES_TP8MB4.get(key)
    if launch is None:
        widths = (n * 128,) * 5 + ((n + 15) // 16 * 16, 128)
        workspace = torch.empty(b * s * sum(widths), dtype=torch.bfloat16, device=hidden_states.device)
        launch = _CompiledLaunch_TP8MB8(compiled_entry_TP8MB4(hidden_states.device), workspace, _mega_workspace_views(workspace, b * s, widths), torch.empty(128, 128, dtype=torch.float32, device=hidden_states.device))
        launch.packed_gated = torch.empty((b * s, n * 128), dtype=torch.bfloat16, device=hidden_states.device)
        _LAUNCHES_TP8MB4[key] = launch
    return launch

def _validate_replay_call_TP8MB4(call):
    if tuple(call.hidden_states.shape) != (32, 8, 7168) or int(call.beta_weight.shape[0]) != 12 or call.comm_world != 8:
        raise ValueError('Fixed TP8/MB8/S8/N12 producer only')
    if call.pack_rows != 8 or call.comm_flags is None:
        raise ValueError('Require B1 packing and a fresh flag root')
    shape = _validate_mega_hidden_TP4MB8(call.hidden_states, call.beta_weight)
    batch_size, seq_len, hidden_size, num_heads = shape
    _validate_replay_weights(call.hidden_states, hidden_size, num_heads, call.qkv_weight, call.decay_a_weight, call.decay_b_weight, call.beta_weight, call.output_gate_weight, call.output_norm_weight, call.output_weight, call.conv_weight)
    _validate_replay_state(call.hidden_states, batch_size, seq_len, num_heads, call.conv_state, call.recurrent_state, (call.replay_u, call.replay_k, call.replay_decay), call.a_log, call.dt_bias)
    scalar_values = _validate_runtime_scalars(call.scale, call.lower_bound, call.rms_norm_eps)
    index_tensors = (('conv_state_indices', call.conv_indices), ('conv_num_accepted_tokens', call.conv_accepted))
    _validate_replay_indices(call.hidden_states.device, batch_size, index_tensors)
    launch_cores = _device_block_num_TP4MB8(call.hidden_states)
    return (shape, (*scalar_values, launch_cores))

def plan_TP8MB4(model_batch, tp, cores):
    if (model_batch, tp, cores) != (4, 8, 32):
        raise ValueError('Fixed TP8/MB8/32 AIC only')
    return dict(main_m=128, main_n=384, weight_policy=1)
_COMPILED_FNS_TP8MB4 = {}
_LAUNCHES_TP8MB4 = {}
_KERNELS = {'tp8_mb8_single_mc2': SimpleNamespace(MegaRecurrentKDAReplaySSMKernel=MegaRecurrentKDAReplaySSMKernel_TP8MB8, specification=specification_TP8MB8, compiled_entry=compiled_entry_TP8MB8, _prepare_mega_launch=_prepare_mega_launch_TP8MB8, _validate_replay_call=_validate_replay_call_TP8MB8, _ReplayCall=_ReplayCall_TP4MB8, _invoke_multicore_launch=_invoke_multicore_launch_TP8MB8, _pack_conv_weights=_pack_conv_weights, plan=plan_TP8MB8, compiled_cache=_COMPILED_FNS_TP8MB8)}

@dataclasses.dataclass(frozen=True)
class _OriginalProducerSchedule:
    """Compile-time geometry and cache policies for each TP and batch."""
    ragged_output: bool = False
    ragged_main: bool = False
    main_rows: int = 128
    auxiliary_rows: int = 0
    main_width: int = 384
    split_fb: bool = True
    publish_rows: int = 64
    resident_output_weight: bool = True
    state_update_unroll: int = 2
    main_weight_l2_cache_ctl: int = 4
    state_store_l2_cache_ctl: int = 4
    state_load_l2_cache_ctl: int = 2
    fa_width: int = 128
    auxiliary_weight_l2_cache_ctl: int = 4
    output_kc: int = 0

    def __post_init__(self):
        if self.fa_width not in (32, 64, 128):
            raise ValueError('unsupported Fa partition width')
        if self.fa_width != 128 and (not self.split_fb):
            raise ValueError('partitioned Fa requires split_fb')
        if self.main_weight_l2_cache_ctl not in (0, 4):
            raise ValueError('main_weight_l2_cache_ctl must be 0 or 4')
        if self.auxiliary_weight_l2_cache_ctl not in (0, 4):
            raise ValueError('auxiliary_weight_l2_cache_ctl must be 0 or 4')
        if self.output_kc not in (0, 128, 256, 384):
            raise ValueError('output_kc must be 0,128,256 or384')
        if self.state_store_l2_cache_ctl not in (0, 4):
            raise ValueError('state_store_l2_cache_ctl must be 0 or 4')
        if self.state_load_l2_cache_ctl not in (0, 2, 4):
            raise ValueError('state_load_l2_cache_ctl must be 0, 2 or 4')
        if self.ragged_main and self.main_width != 256:
            raise ValueError('ragged_main requires N256')
        if self.main_width not in (128, 256, 384):
            raise ValueError('main_width must be 128,256,384')
        if self.main_rows not in (32, 64, 128, 256):
            raise ValueError('main_rows must be 32,64,128,256')
        if self.main_rows == 256 and self.main_width != 256:
            raise ValueError('M256 requires the N256 projection stage')
        if self.auxiliary_rows not in (0, 16, 32, 64, 128):
            raise ValueError('auxiliary_rows must be 0,16,32,64,128')
        if self.publish_rows not in (16, 32, 64, 128, 256):
            raise ValueError('publish_rows must be 16,32,64,128,256')
        if self.state_update_unroll not in (1, 2, 4):
            raise ValueError('state_update_unroll must be 1,2,4')
