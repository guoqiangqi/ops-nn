# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You may not use this file except in
# compliance with the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS,
# WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT
# LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
# PURPOSE. See LICENSE in the root of the software repository for the full text.

"""The single eager/ACL Graph entry for fused routed + shared Kimi3 MegaMoE."""


from dataclasses import dataclass, replace
import copyreg
import os
import struct
import sys
import threading
import types

import torch

from cannbotdsl import CmpOp, Tensor, TensorSpec, compile as cannbotdsl_compile, const_expr, dtypes, host, jit, kernel
from cannbotdsl.ops import scalar
from cannbotdsl.ops.arch import get_ctrl, set_ctrl, is_aic, get_subblock_dim, get_subblock_id, get_block_idx
from cannbotdsl.ops.sync import PIPE, cube_sync_all, cube_sync_block_arrive, cube_sync_block_wait, cube_sync_intra_arrive, global_sync_all, vec_sync_all, vec_sync_block_arrive, vec_sync_block_wait, vec_sync_intra_wait
from cannbotdsl.types._numeric import Int32

def _ensure_src_package():
    """Recreate the sibling ``src`` package when this module is imported flat."""
    pkg = sys.modules.get("src")
    if pkg is not None and getattr(pkg, "__file__", None) is not None:
        return
    if pkg is None:
        pkg = types.ModuleType("src")
        sys.modules["src"] = pkg
    directory = os.path.dirname(os.path.abspath(__file__))
    path = list(getattr(pkg, "__path__", None) or [])
    if directory not in path:
        path.append(directory)
    pkg.__path__ = path


# Make the synthetic src package available early so siblings resolve ``from src.X`` while this module loads.
_ensure_src_package()
# Alias this module as ``src.mega_moe`` when imported flat so circular imports do not re-execute it.
sys.modules.setdefault("src.mega_moe", sys.modules[__name__])

from src.api082_compat import channel_rewind, clear_fp8_saturation_ctrl, dense_workspace_input

from src.ep_comm import (
    CONTEXT_ABI_MAJOR_OFFSET,
    CONTEXT_ABI_MINOR_OFFSET,
    CONTEXT_EP_ADDRESS_OFFSET,
    CONTEXT_EP_BUFFER_BYTES_OFFSET,
    CONTEXT_EP_WORLD_SIZE_OFFSET,
    CONTEXT_EPOCH_ADDRESS_OFFSET,
    CONTEXT_ERROR_ADDRESS_OFFSET,
    CONTEXT_FLAGS_OFFSET,
    CONTEXT_MAGIC_OFFSET,
    CONTEXT_REQUIRED_FLAGS,
    CONTEXT_STRUCT_BYTES_OFFSET,
    CONTEXT_TP_ADDRESS_OFFSET,
    CONTEXT_TP_BUFFER_BYTES_OFFSET,
    CONTEXT_TP_WORLD_SIZE_OFFSET,
    EP_PROVIDER_CONTEXT_BYTES,
    TP_COMM_CONTEXT_BYTES,
    UNIFIED_CONTEXT_ABI_MAJOR,
    UNIFIED_CONTEXT_ABI_MINOR,
    UNIFIED_CONTEXT_BYTES,
    UNIFIED_CONTEXT_MAGIC,
    UnifiedContextAddressView,
    _UNIFIED_BARRIER_FLAG_IDS,
    acquire_generation,
)
from src.mega_moe_matmul import format50_expert_bytes
from src.mega_moe_tiling import (
    AUTO_BLOCK_DIM,
    COMBINE_PARTITION,
    CONTROL_CACHE_LINE_BYTES,
    PROVIDER_PREFIX_BYTES,
    SITU_QUAD_COLUMNS,
    UnifiedWorkspaceLayout,
    WORKSPACE_ALIGNMENT,
    WORKSPACE_REGIONS,
    WorkspaceRegion,
    WorkspaceSubregion,
    _SUPPORTED_EP_WORLD_SIZES,
    active_combine_workers,
    align_up,
    default_wave_m_groups,
    GMM1_MIN_LOGICAL_TILES_PER_CORE,
    MEASURED_WAVE_M_GROUPS,
    plan_down_streamk,
    plan_router_streamk,
    plan_waves,
    production_m_capacity,
    quads_per_mgroup,
    resolve_block_dim,
    token_owner,
    validate_block_dim,
    wave_quad_jobs,
    wave_rows,
)
from src.routed import ProductionRoutedStages, _ROUTER_STREAMK_AIC_TO_AIV_FLAG, _DOWN_STREAMK_AIC_FENCE_FLAG, _DOWN_STREAMK_AIC_TO_AIV_FLAG
from src.front_vector_roles import FrontVectorRoles, WaveDispatchScratch
from src.shared_expert import (
    SharedExpertConfig,
    SharedExpertWindowLayout,
    shared_dense_output_tiles,
    stage_add_routed_shared,
    stage_shared_all_gather,
    stage_shared_all_gather_aiv0,
    shared_all_gather_receive,
    stage_shared_down_publish_early,
    stage_shared_down_publish_early_retire,
    stage_shared_down_tiles,
    stage_shared_gate_up,
    stage_shared_reduce_scatter_tiles,
    stage_shared_situ,
    stage_shared_situ_aiv1,
)


# Production Kimi3 hyperparameters; dynamic shapes cover only token count and topology.
_KIMI3_HIDDEN = 7168
_KIMI3_LATENT = 3584
_KIMI3_INTERMEDIATE = 3072
_KIMI3_SHARED_EXPERTS = 2

# Unified kernel ABI: public inputs, full entry argument list and phase names.
KERNEL_PUBLIC_INPUTS = (
    "x", "wg", "w_latent_down", "w_latent_down_scale",
    "w_latent_up", "w_latent_up_scale", "w1", "w2", "sw1", "sw2",
    "norm_weight", "bias", "descale_w1", "descale_w2", "context",
)
KERNEL_ENTRY_ARGUMENTS = KERNEL_PUBLIC_INPUTS + ("y", "workspace")

EXECUTION_PHASES = (
    "fork_routed_and_shared",
    "routed_router_and_latent_down__shared_all_gather",
    "routed_dispatch_and_experts__shared_gate_up_situ_down",
    "routed_combine_norm_latent_up__shared_reduce_scatter",
    "join_add_and_publish_y",
)

# Host/device context descriptor packing.
_CONTEXT_STRUCT = struct.Struct("<IHHIIIIQQQQQQ7Q")
assert _CONTEXT_STRUCT.size == UNIFIED_CONTEXT_BYTES

# DSL default values and allowed enumerations.
DEFAULT_BLOCK_DIM = AUTO_BLOCK_DIM
DEFAULT_COMBINE_WORKERS = 8
ROUTED_GMM_IMPLS = ("standalone",)


def _restore_torch_op(namespace, name, overload):
    """Resolve a dispatcher reference after loading an npugraph_ex graph."""
    return getattr(getattr(getattr(torch.ops, namespace), name), overload)


def _reduce_torch_op(op):
    # Older serializers pickle the unpickleable pybind handle, so persist only the op name.
    namespace, name = op._schema.name.split("::", 1)
    return _restore_torch_op, (namespace, name, op._overloadname)


# Preserve any existing reducer; this registration covers dispatcher references only.
copyreg.dispatch_table.setdefault(torch._ops.OpOverload, _reduce_torch_op)


def _tensor_address(name: str, value: torch.Tensor) -> int:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.numel() == 0 or not value.is_contiguous():
        raise ValueError(f"{name} must be non-empty and contiguous")
    return int(value.data_ptr())


def _validate_root_byte_carrier(name: str, value: torch.Tensor, size: int):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.dtype != torch.uint8:
        raise TypeError(f"{name} must be a uint8 byte carrier")
    if tuple(value.shape) != (size,):
        raise ValueError(f"{name} must have shape [{size}]")
    if tuple(value.stride()) != (1,) or not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous with stride (1,)")
    if value.storage_offset() != 0:
        raise ValueError(f"{name} must be an allocation-root view")
    if value.untyped_storage().nbytes() != size:
        raise ValueError(f"{name} storage must be exactly {size} bytes")


def _validate_root_state_owner(name, value, dtype, shape):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.dtype != dtype or tuple(value.shape) != shape:
        raise ValueError(f"{name} owner must be {dtype}{list(shape)}")
    if not value.is_contiguous() or value.storage_offset() != 0:
        raise ValueError(f"{name} owner must be a contiguous allocation root")
    expected_bytes = value.numel() * value.element_size()
    if value.untyped_storage().nbytes() != expected_bytes:
        raise ValueError(f"{name} owner storage size mismatch")


def _validate_host_visible_nested_contexts(ep_context, tp_context, *, ep_world_size, tp_world_size, ep_buffer_bytes, tp_buffer_bytes,):
    """Validate nested headers/all active roots when carriers are CPU-visible."""
    if ep_context.device.type == "cpu":
        ep_i32 = ep_context.view(torch.int32)
        ep_i64 = ep_context.view(torch.int64)
        ep_rank = int(ep_i32[0])
        ep_rank_size = int(ep_i32[1])
        if not 0 <= ep_rank < ep_world_size or ep_rank_size != ep_world_size:
            raise ValueError("EP nested rank/rankSize does not match master")
        for peer in range(ep_world_size):
            address = int(ep_i64[2 + peer])
            if address <= 0:
                raise ValueError(f"EP nested peer {peer} buffer address is zero")
            if address % 512:
                raise ValueError(f"EP nested peer {peer} buffer address is not 512B aligned")
            if address > (1 << 64) - 1 - ep_buffer_bytes:
                raise OverflowError(f"EP nested peer {peer} window exceeds uint64")
    if tp_context.device.type == "cpu":
        tp_i32 = tp_context.view(torch.int32)
        tp_i64 = tp_context.view(torch.int64)
        tp_rank = int(tp_i32[0])
        tp_rank_size = int(tp_i32[1])
        if not 0 <= tp_rank < tp_world_size or tp_rank_size != tp_world_size:
            raise ValueError("TP nested rank/rankSize does not match master")
        for peer in range(tp_world_size):
            address = int(tp_i64[65 + peer])
            if address <= 0:
                raise ValueError(f"TP nested peer {peer} buffer address is zero")
            if address % 512:
                raise ValueError(f"TP nested peer {peer} buffer address is not 512B aligned")
            if address > (1 << 64) - 1 - tp_buffer_bytes:
                raise OverflowError(f"TP nested peer {peer} window exceeds uint64")


def build_unified_context_carrier(
    ep_context: torch.Tensor,
    tp_context: torch.Tensor,
    epoch: torch.Tensor,
    error: torch.Tensor,
    *,
    ep_world_size: int,
    tp_world_size: int,
    ep_buffer_bytes: int,
    tp_buffer_bytes: int,
    required_tp_buffer_bytes: int,
) -> torch.Tensor:
    """Pack the graph-visible master descriptor and upload it with its owners."""

    _validate_root_byte_carrier("ep_context", ep_context, EP_PROVIDER_CONTEXT_BYTES)
    _validate_root_byte_carrier("tp_context", tp_context, TP_COMM_CONTEXT_BYTES)
    tensors = (ep_context, tp_context, epoch, error)
    if any(value.device != ep_context.device for value in tensors[1:]):
        raise ValueError("unified context owners must be on the same device")
    _validate_root_state_owner("epoch", epoch, torch.int32, (1,))
    _validate_root_state_owner("error", error, torch.int32, (16,))
    if ep_world_size not in (2, 4, 8, 16, 32, 64, 128):
        raise ValueError("unified context requires EP2/4/8/16/32/64/128")
    if tp_world_size not in (2, 4, 8):
        raise ValueError("unified context requires TP2/4/8")
    if (isinstance(required_tp_buffer_bytes, bool) or not isinstance(required_tp_buffer_bytes, int) or required_tp_buffer_bytes <= 0):
        raise ValueError("required TP buffer bytes must be a positive integer")
    # Reject caller-declared capacity disagreeing with the registration rather than faulting remotely.
    for name, carrier, declared in (("EP", ep_context, ep_buffer_bytes), ("TP", tp_context, tp_buffer_bytes),):
        registered = getattr(carrier, "_mega_moe_registered_buffer_bytes", None)
        if registered is not None and int(registered) != declared:
            raise ValueError(f"{name} declared buffer capacity {declared} does not match " f"registered capacity {int(registered)}")
    for name, value in (("ep_buffer_bytes", ep_buffer_bytes), ("tp_buffer_bytes", tp_buffer_bytes),):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        if value > (1 << 64) - 1:
            raise OverflowError(f"{name} exceeds uint64")
    if (ep_buffer_bytes < 60 * 1024 or tp_buffer_bytes < required_tp_buffer_bytes):
        raise ValueError("EP buffer must cover the 60 KiB provider prefix and TP buffer " f"must be at least {required_tp_buffer_bytes} bytes")
    _validate_host_visible_nested_contexts(
        ep_context, tp_context,
        ep_world_size=ep_world_size, tp_world_size=tp_world_size,
        ep_buffer_bytes=ep_buffer_bytes, tp_buffer_bytes=tp_buffer_bytes,
    )

    # Host-side checks mirror device validation: addresses non-zero and capacities cover the layout.
    ep_address = _tensor_address("ep_context", ep_context)
    tp_address = _tensor_address("tp_context", tp_context)
    epoch_address = _tensor_address("epoch", epoch)
    error_address = _tensor_address("error", error)
    if ep_address == 0 or tp_address == 0 or epoch_address == 0 or error_address == 0:
        raise ValueError("unified context owner address must be non-zero")

    flags = CONTEXT_REQUIRED_FLAGS
    packed = _CONTEXT_STRUCT.pack(
        UNIFIED_CONTEXT_MAGIC,
        UNIFIED_CONTEXT_ABI_MAJOR,
        UNIFIED_CONTEXT_ABI_MINOR,
        UNIFIED_CONTEXT_BYTES,
        flags,
        ep_world_size,
        tp_world_size,
        ep_address,
        tp_address,
        ep_buffer_bytes,
        tp_buffer_bytes,
        epoch_address,
        error_address,
        0, 0, 0, 0, 0, 0, 0,
    )
    carrier = torch.tensor(list(packed), dtype=torch.uint8, device=ep_context.device)
    # Retaining input owners keeps the API safe if only ``context`` is held until launch.
    carrier._mega_moe_context_owners = tensors
    return carrier


def _phase_fence():
    global_sync_all(flag_ids=_UNIFIED_BARRIER_FLAG_IDS)


@jit
def _phase_boundary(reset_sync_id: bool = True):
    """Complete every role, then safely reuse on-chip buffers and IDs."""
    _phase_fence()
    channel_rewind(reset_sync_id=reset_sync_id)


@jit
def _startup_vector_boundary():
    """All64 V only; no C dependency and no allocation/sync-ID reset."""
    vec_sync_all()
    vec_sync_block_arrive(PIPE.MTE3, 14, mode=0)
    vec_sync_block_wait(PIPE.S, 14, mode=0)


class _SharedWorkspaceViews:

    def __init__(self, workspace, layout: UnifiedWorkspaceLayout):
        self.gathered = dense_workspace_input(workspace, layout, 'shared_gathered')
        self.gate_up = layout.view(workspace, 'shared_gate_up')
        self.activated = dense_workspace_input(workspace, layout, 'shared_activated')
        self.output = layout.view(workspace, 'shared_output')


class RoutedPriorityUnifiedPipeline:
    """Inline phase composer used as ``mega_moe_kimi3_kernel.pipeline``."""

    def __init__(self, config, routed_stages):
        if config.block_dim % config.tp_world_size or config.hidden % (config.block_dim // config.tp_world_size):
            raise ValueError('push AG requires equal destination workers and divisible columns')
        self.config = config
        self.routed = routed_stages
        self.front_roles = FrontVectorRoles(routed_stages.front, routed_stages.dispatch)
        self.shared = SharedExpertConfig(
            tokens=config.tokens, hidden=config.hidden,
            intermediate_per_expert=config.intermediate,
            shared_experts=config.shared_experts,
            tp_world_size=config.tp_world_size,
            block_dim=config.block_dim, beta=config.situ_beta,
            linear_beta=config.situ_linear_beta,
            shared_sync_protocol=config.shared_sync_protocol,
        )
        self.shared_window = SharedExpertWindowLayout(self.shared)
        self.workspace_layout = UnifiedWorkspaceLayout.from_config(config, workspace_bytes=config.workspace_bytes)
        self.minimum_ep_buffer_bytes = self.workspace_layout.required_ep_window_bytes

    @jit
    def __call__(self, config, x, wg, w_latent_down, w_latent_down_scale,
                 w_latent_up, w_latent_up_scale, w1, w2, sw1, sw2,
                 norm_weight, bias, descale_w1, descale_w2, context, y,
                 workspace):
        self._run_production(x, wg, w_latent_down, w_latent_down_scale,
                             w_latent_up, w_latent_up_scale, w1, w2, sw1,
                             sw2, norm_weight, bias, descale_w1,
                             descale_w2, context, y, workspace)

    @jit
    def _run_production(self, x, wg, w_latent_down, w_latent_down_scale,
                        w_latent_up, w_latent_up_scale, w1, w2, sw1, sw2,
                        norm_weight, bias, descale_w1, descale_w2, context,
                        y, workspace):
        """Normal data path; host owns context construction and validation."""
        # 0.8.2 vcast(saturate=True) does not configure CTRL bit48.
        # Restore the old generated kernel contract, preserving all
        # unrelated state. This setting belongs to each AIV only.
        fp8_saved_ctrl = dtypes.int64(0)
        if not is_aic():
            fp8_saved_ctrl = get_ctrl()
            set_ctrl(clear_fp8_saturation_ctrl(fp8_saved_ctrl))
        if is_aic():
            self.routed.router_aic(x, wg, workspace)
            cube_sync_all()

        master = UnifiedContextAddressView(context)
        master.advance_epoch()
        self.routed.initialize_error_aiv(workspace)
        views = _SharedWorkspaceViews(workspace, self.workspace_layout)
        routed_error = self.routed.views(workspace).error
        shared_input_ready = self.routed.views(workspace).shared_input_ready
        tp = master.tp_context()
        ep = master.provider_context()
        sequence = Int32(0)
        if is_aic():
            # One V->C initialization round follows the same local C producers.
            # The later metadata13 round remains;no events cross an ID reset.
            cube_sync_block_wait(PIPE.S, 13, mode=2)
            sequence = master.acquire_epoch()
        else:
            # All64 V workers must retire clears and publish the owner epoch.
            # C projections use only X/W and private GM and are independent.
            _startup_vector_boundary()
            vec_sync_block_arrive(PIPE.MTE3, 13, mode=2)
            sequence = master.acquire_epoch()
            # The kept all64V initialization join already retired every clear.
            # acquire_epoch is read-only;no second startup producer is present.
        tp.sequence = sequence
        # C, V0 and V1 execute independent instruction streams. C-only
        # rewinds precede the V branches lexically and never reset sync IDs.
        # Their actual memory/lease separation is checked in generated code.
        # An explicit leaf view permits interval slices for the two AG lanes.
        control = self.routed.views(workspace).dispatch_token_done
        if is_aic():
            # Startup13 consumes both V roles after all current-launch clears.
            # Entrance q/scale quorum cannot consume an old nonzero counter.
            self.routed.latent_down_aic(x, w_latent_down, w_latent_down_scale, workspace)
            cube_sync_block_arrive(PIPE.FIXPIPE, _DOWN_STREAMK_AIC_FENCE_FLAG, mode=0)
            cube_sync_block_wait(PIPE.S, _DOWN_STREAMK_AIC_FENCE_FLAG, mode=0)
            cube_sync_intra_arrive(PIPE.FIXPIPE, _DOWN_STREAMK_AIC_TO_AIV_FLAG)
            cube_sync_intra_arrive(PIPE.FIXPIPE, _DOWN_STREAMK_AIC_TO_AIV_FLAG + 16)
            cube_sync_all()
            channel_rewind(reset_sync_id=False)
            # Shared GMM1 waits only for this launch's completed local gather.
            gathered_ready = acquire_generation(shared_input_ready.ptr(0), Int32(self.config.block_dim), self.routed.wave_ready_poll_limit, cmp=CmpOp.GE)
            if not gathered_ready:
                scalar.cube_store_bypass(routed_error.ptr(1), Int32(35))
                scalar.cube_store_bypass(routed_error.ptr(0), Int32(3))
            stage_shared_gate_up(shared_all_gather_receive(tp, self.shared_window), sw1, views.gate_up, config=self.shared, synchronize=False)
            # All shared GMM1 FIX producers must finish before any shared SiTU.
            # This C-only join does not wait for Dispatch or the V role tails.
            cube_sync_block_arrive(PIPE.FIXPIPE, 5, mode=0)
            cube_sync_block_wait(PIPE.S, 5, mode=0)
            # Both local V roles attest to complete, current front metadata.
            cube_sync_block_wait(PIPE.S, 13, mode=2)
            # Retire the metadata rendezvous and notify both paired V roles.
            cube_sync_block_arrive(PIPE.FIXPIPE, 15, mode=2)
        elif get_subblock_dim() == 2:
            worker = get_block_idx()
            base = self.config.tokens * 16
            if get_subblock_id() == 0:
                self.routed.hidden_mxquant_aiv0(x, workspace)
                # All private quant DMA/UB users retire; paired Router6/Down
                # endpoints may be pending, so keep every fixed sync ID.
                vec_sync_all()
                channel_rewind(reset_sync_id=False)
                stage_shared_all_gather_aiv0(
                    tp, x, views.gathered, config=self.shared, layout=self.shared_window,
                    sequence=sequence, input_done=control[base + 64:base + 80,],
                    remote_acquired=control[base + 80:base + 96,], error=routed_error,
                    destination_done=control[base + 112:base + 112 + self.config.tp_world_size * 16,])
                # Every one of the32 workers retires its own final gather DMA.
                vec_sync_all()
                scalar.atomic_add(shared_input_ready.ptr(0), Int32(1))
            # One common callsite consumes both mirror endpoints, independently
            # in the two V instruction streams. V1 reaches it before V0's AG.
            vec_sync_intra_wait(PIPE.MTE2, _ROUTER_STREAMK_AIC_TO_AIV_FLAG)
            route_counts_ready = Int32(0)
            if get_subblock_id() == 1:
                self.front_roles.topk32(bias, self.routed.views(workspace).router_logits,
                                        self.routed.views(workspace).topk_weights,
                                        self.routed.views(workspace).topk_ids,
                                        control, routed_error, worker=worker)
                self.front_roles.build_routes32(ep, self.routed.views(workspace).topk_ids,
                                                control, routed_error, sequence, worker=worker)
                # Scalar-only current-epoch prefix preparation needs no Down
                # payload or private UB;keep the original drain/rewind below.
                route_counts_ready = self.front_roles.prepare_dispatch_counts32(
                    ep, self.routed.views(workspace).groups, self.routed.views(workspace).source_counts,
                    control, routed_error, sequence, worker=worker)
            # V0 waits before latent reads; V1 retires its mirror after routing.
            vec_sync_intra_wait(PIPE.MTE2, _DOWN_STREAMK_AIC_TO_AIV_FLAG)
            # Both fixed Router/Down endpoints are consumed before this local
            # drain. AG/TopK/route private UB is retired; its automatic counters
            # may be reused. This is V-local, without adding a C/grid join.
            # Fixed block13/15 messages retain their reviewed explicit IDs.
            vec_sync_all()
            channel_rewind()
            if get_subblock_id() == 0:
                self.front_roles.publish_latent_tokens(ep, self.routed.views(workspace).routed_latent,
                                                       control, routed_error, sequence, worker=worker)
                # Every V1 publishes a vote only AFTER finish_dispatch32 returns;
                # keep this GM wait on V, without adding C-side GM polling.
                metadata_ready = acquire_generation(control.ptr(base + 96), Int32(self.config.block_dim), self.routed.wave_ready_poll_limit, cmp=CmpOp.GE)
                if not metadata_ready:
                    scalar.vec_store_bypass(routed_error.ptr(0), Int32(2))
                vec_sync_block_arrive(PIPE.MTE3, 13, mode=2)
            else:
                self.front_roles.finish_dispatch32(
                    ep, self.routed.views(workspace).groups, self.routed.views(workspace).source_counts,
                    control, routed_error, sequence, worker=worker, counts_ready=route_counts_ready)
                # finish_done is only a prefix-store count. This separate
                # cache-line vote also retires every possible failed-owner
                # group clear BEFORE C or another V1 may consume those groups.
                vec_sync_all()
                scalar.atomic_add(control.ptr(base + 96), Int32(1))
                metadata_retired = acquire_generation(control.ptr(base + 96), Int32(self.config.block_dim), self.routed.wave_ready_poll_limit, cmp=CmpOp.GE)
                if not metadata_retired:
                    scalar.vec_store_bypass(routed_error.ptr(0), Int32(2))
                # Publish metadata before pulling rows. C and V0 may advance;
                # this V1 still owns Dispatch, then shared SiTU and activation.
                vec_sync_block_arrive(PIPE.MTE3, 13, mode=2)
        # Both V roles completed metadata or the publication rendezvous.
        # Preserve FIX15 while reusing the retired front scratch for Dispatch.
        channel_rewind(reset_sync_id=False)
        m_groups = self.routed.load_expert_group_count(workspace, self.front_roles.expert_m_groups)
        # The seed and steady intervals share only their private Dispatch UB.
        # Both retire ping/pong before SiTU or any later reuse.
        dispatch_scratch = WaveDispatchScratch(self.front_roles)
        dispatch_state = self.routed.dispatch_first_expert_wave(
            ep, workspace, m_groups, self.front_roles, dispatch_scratch)
        if get_subblock_dim() == 2:
            # AIV1 retires first-wave Dispatch before reusing UB for shared SiTU.
            vec_sync_block_wait(PIPE.MTE2, 15, mode=2)
            vec_sync_all()
        # Never reset sync IDs while another role may still own an event.
        # Shared C L1 is retired by FIX5; each V reuses only retired local UB.
        channel_rewind(reset_sync_id=False)

        # FIX5/paired15 made shared GMM1 visible. AIV1 finishes SiTU before taking
        # expert activations; AIV0 can begin weight prologue independently.
        if get_subblock_dim() == 2 and get_subblock_id() == 1:
            stage_shared_situ_aiv1(views.gate_up, views.activated, config=self.shared)
            vec_sync_all()
            scalar.atomic_add(shared_input_ready.ptr(8), Int32(1))
        cube_sync_all()
        channel_rewind(reset_sync_id=False)
        shared_gate_up_tasks = shared_dense_output_tiles(
            self.shared.gathered_tokens, self.shared.gate_up_width, self.shared.block_dim, self.shared.hidden)
        pending_gmm1, pending_gmm2 = self.routed.expert_pipelined_stages(
            ep, sequence, w1, w2, descale_w1, descale_w2, workspace,
            front_roles=self.front_roles, first_routed_block=shared_gate_up_tasks % self.config.block_dim,
            m_groups=m_groups, dispatch_state=dispatch_state, dispatch_scratch=dispatch_scratch,
        )
        # AICs issue shared Down while AIVs return routed tiles; each AIV drains its UB users first.
        vec_sync_all()
        channel_rewind(reset_sync_id=False)
        if is_aic():
            shared_ready = acquire_generation(shared_input_ready.ptr(8), Int32(self.config.block_dim), self.routed.wave_ready_poll_limit, cmp=CmpOp.GE)
            if not shared_ready:
                cube_sync_all()

        shared_down_tasks = shared_dense_output_tiles(self.shared.gathered_tokens, self.shared.hidden, self.shared.block_dim, self.shared.local_intermediate,)
        stage_shared_down_tiles(tp, views.activated, sw2, config=self.shared, layout=self.shared_window, task_begin=0, task_end=shared_down_tasks,)
        # Remote data retires before the per-rank completion epoch.
        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, 14, mode=0)
        vec_sync_block_wait(PIPE.S, 14, mode=0)
        self.routed.lifecycle_barrier_aiv(ep, sequence, workspace, 1, require_success=True)
        # AIV-only join leaves shared Cube work free to execute.
        vec_sync_block_arrive(PIPE.MTE3, 14, mode=0)
        vec_sync_block_wait(PIPE.S, 14, mode=0)
        # The same block0 AIV publishes shared Down READY after the C-only
        # FIX join. Its paired mirror is retired before any UB reuse.
        norm_completed = self.routed.combine_norm_aiv(ep, norm_weight, workspace)
        stage_shared_down_publish_early(tp, layout=self.shared_window, sequence=sequence)
        stage_shared_down_publish_early_retire()
        vec_sync_all()
        # Word 12 is in the startup-cleared shared readiness allocation.
        # The earlier gather/activation owners have retired before this tail.
        norm_ready_count = shared_input_ready.ptr(12)
        if norm_completed != 0:
            scalar.atomic_add(norm_ready_count, norm_completed)
        channel_rewind(reset_sync_id=False)
        latent_up_b = self.routed.latent_up_mx.prefetch_first_b(w_latent_up)

        # Each reduction worker reuses only its retired private UB. The kept
        # AIV-only join follows the block0 owner's current TP READY checks.
        stage_shared_reduce_scatter_tiles(
            tp, views.output, config=self.shared,
            layout=self.shared_window, sequence=sequence,
            barrier_flag_ids=_UNIFIED_BARRIER_FLAG_IDS, error=routed_error,
        )
        # The routed result needs the Norm output and no shared-SRS output.
        if is_aic():
            norm_ready = acquire_generation(norm_ready_count, Int32(self.config.tokens),
                                            self.routed.wave_ready_poll_limit, cmp=CmpOp.GE)
            if norm_ready:
                self.routed.latent_up_aic(w_latent_up, w_latent_up_scale, workspace, prefetched_b=latent_up_b)
            else:
                scalar.cube_store_bypass(routed_error.ptr(0), Int32(3))
        routed_output = self.routed.views(workspace).routed_output
        _phase_boundary(reset_sync_id=False)
        stage_add_routed_shared(
            routed_output, views.output, y, tokens=self.shared.tokens,
            hidden=self.shared.hidden, block_dim=self.shared.block_dim,
            synchronize=False,
        )
        self.routed.retire_wave_epilogue(pending_gmm1, pending_gmm2)
        # Add consumes already joined outputs and writes disjoint Y tiles.
        # Retire this AIV before restoring CTRL; kernel completion joins exits.
        if not is_aic():
            vec_sync_all()
            set_ctrl(fp8_saved_ctrl)


# DSL config, kernel entry, and host launch layer


@dataclass(frozen=True)
class MegaMoeKimi3DslConfig:
    """Compile-time specialization captured by ``MegaMoeKimi3.run``."""

    tokens: int
    workspace_bytes: int
    n_activated_experts: int = 16
    route_scale: float = 1.0
    norm_eps: float = 1.0e-6
    situ_beta: float = 1.702
    situ_linear_beta: float = 1.4
    ep_world_size: int = 32
    ep_ccl_buffer_size: int = 72 * 1024 * 1024
    tp_world_size: int = 8
    tp_ccl_buffer_size: int = 8 * 1024 * 1024
    block_dim: int = DEFAULT_BLOCK_DIM
    hidden: int = 7168
    latent: int = 3584
    intermediate: int = 3072
    routed_experts: int = 896
    shared_experts: int = 2
    # Protocol options are immutable cache-key inputs, never env vars; zero selects the default.
    wave_m_groups: int = 0
    combine_workers: int = DEFAULT_COMBINE_WORKERS
    shared_sync_protocol: str = "barrier"
    # The complete standalone tile body is the production implementation.
    routed_gmm_impl: str = "standalone"
    # Public W2 preserves its N,K logical axes and K-axis MX scale groups.
    # w2_layout selects the compiled weight carrier contract: nk_format50
    # consumes the framework FRACTAL_NZ C0-variant carrier (e.g.
    # FRACTAL_NZ_C0_16, the fp4 weight-cast product) zero-copy through the
    # PR-528 import_fractal_nz ND alias, flattened to the flat
    # (local, format50_expert_bytes) ABI; nk_blaze consumes the prepare-time
    # blaze_pack panel-NZ byte carrier.  The launch entry validates the
    # delivered carrier format and only ever dispatches nk_format50.
    w2_layout: str = "nk_format50"
    # Tile hints are normalized to standalone geometry before workspace sizing.
    expert_tile_n: int = 64
    # Maximum M hint for the older backends; effective M for standalone.
    expert_tile_m: int = 64

    def __post_init__(self):
        if self.w2_layout not in ("nk_format50", "nk_blaze"):
            raise ValueError("w2_layout must be 'nk_format50' or 'nk_blaze'")
        if not 8 <= self.tokens <= 256:
            raise ValueError("tokens must be in [8, 256]")
        if self.workspace_bytes <= 0 or self.workspace_bytes % WORKSPACE_ALIGNMENT:
            raise ValueError("workspace_bytes must be positive and 512-byte aligned")
        if self.n_activated_experts != 16:
            raise ValueError("n_activated_experts must be 16")
        if self.ep_world_size not in (2, 4, 8, 16, 32, 64, 128):
            raise ValueError("ep_world_size must be one of 2, 4, 8, 16, 32, 64, 128")
        if self.routed_experts % self.ep_world_size:
            raise ValueError("ep_world_size must divide routed_experts")
        if self.tp_world_size not in (2, 4, 8):
            raise ValueError("tp_world_size must be one of 2, 4, 8")
        # Resolve automatic values before workspace sizing and JIT specialization.
        object.__setattr__(self, "block_dim", resolve_block_dim(self.block_dim))
        if not 1 <= self.combine_workers <= self.block_dim:
            raise ValueError("combine_workers must be in [1, block_dim]")
        if self.wave_m_groups < 0:
            raise ValueError("wave_m_groups must be non-negative")
        if self.shared_sync_protocol != "barrier":
            raise ValueError("shared_sync_protocol must be 'barrier'")
        if not isinstance(self.routed_gmm_impl, str):
            raise TypeError("routed_gmm_impl must be str")
        if self.routed_gmm_impl not in ROUTED_GMM_IMPLS:
            raise ValueError(f"routed_gmm_impl must be one of {ROUTED_GMM_IMPLS}; legacy is removed")
        if self.expert_tile_n not in (16, 32, 64, 128, 256):
            raise ValueError("expert_tile_n must be one of 16, 32, 64, 128, 256")
        if ((2 * self.intermediate) % self.expert_tile_n or self.latent % self.expert_tile_n):
            raise ValueError("expert_tile_n must divide routed GMM N")
        if self.routed_gmm_impl == "standalone":
            if self.expert_tile_m <= 0 or self.expert_tile_m % 16:
                raise ValueError("standalone expert_tile_m must be positive and 16-aligned")
            if self.latent % 256 or self.intermediate % 256:
                raise ValueError("standalone GMM requires latent/intermediate divisible by 256")
            # Standalone captures the full N256/K256 schedule; store effective geometry so workspace and codegen agree.
            object.__setattr__(self, "expert_tile_n", 256)
            # Standalone uses this explicit scheduling capacity. Resource checks
            # in StandaloneGmmConfig validate its actual FP8/MX L1/L0 footprint;
            # the older full-K decode selector must not silently replace it.
            if self.expert_tile_m > 256:
                raise ValueError("standalone expert_tile_m must not exceed 256")
        # Every input to the wave-size formula is now validated.
        if self.wave_m_groups == 0:
            object.__setattr__(
                self, "wave_m_groups",
                default_wave_m_groups(block_dim=self.block_dim, intermediate=self.intermediate, latent=self.latent, expert_tile_n=self.expert_tile_n,),
            )
        # T2 proves only the 60 KiB EP prefix; T3 supplies the routed payload capacity.
        if self.ep_ccl_buffer_size < 60 * 1024:
            raise ValueError("EP buffer must cover the 60 KiB provider prefix")
        if self.ep_ccl_buffer_size < self.required_ep_window_bytes:
            raise ValueError("EP buffer is smaller than the routed communication window: " f"need {self.required_ep_window_bytes} bytes")
        if self.tp_ccl_buffer_size < self.shared_tp_window_bytes:
            raise ValueError("TP buffer is smaller than SharedExpertWindowLayout: " f"need {self.shared_tp_window_bytes} bytes")

    @property
    def local_experts(self) -> int:
        return self.routed_experts // self.ep_world_size

    @property
    def router_experts(self) -> int:
        """Hardware-padded router width; logical routed experts stay unchanged."""
        return ((self.routed_experts + 63) // 64) * 64

    @property
    def shared_local_intermediate(self) -> int:
        return self.shared_experts * self.intermediate // self.tp_world_size

    @property
    def shared_tp_window_bytes(self) -> int:
        return SharedExpertWindowLayout.required_bytes_for(self.tokens, self.hidden, self.tp_world_size,)

    @property
    def active_all_gather_workers(self) -> int:
        return 0

    @property
    def required_ep_window_bytes(self) -> int:
        """Proven routed v3 provider allocation for the production topology."""
        return UnifiedWorkspaceLayout.from_config(self).required_ep_window_bytes

    @property
    def required_workspace_bytes(self) -> int:
        """Canonical allocation size for this specialization."""
        return UnifiedWorkspaceLayout.from_config(self).total_bytes

    @property
    def active_combine_workers(self) -> int:
        return active_combine_workers(self.combine_workers, self.tokens, self.block_dim)

    @property
    def wave_rows(self) -> int:
        """Row capacity of one ring slot, using the configured M-tile upper bound."""
        return wave_rows(expert_tile_m=self.expert_tile_m, wave_m_groups=self.wave_m_groups,)


@kernel
class mega_moe_kimi3_kernel:
    """The sole routed-plus-shared device entry."""

    def __init__(self, config: MegaMoeKimi3DslConfig, pipeline):
        self.config = config
        self.pipeline = pipeline

    def __call__(
        self,
        x: Tensor,
        wg: Tensor,
        w_latent_down: Tensor,
        w_latent_down_scale: Tensor,
        w_latent_up: Tensor,
        w_latent_up_scale: Tensor,
        w1: Tensor,
        w2: Tensor,
        sw1: Tensor,
        sw2: Tensor,
        norm_weight: Tensor,
        bias: Tensor,
        descale_w1: Tensor,
        descale_w2: Tensor,
        context: Tensor,
        y: Tensor,
        workspace: Tensor,
    ):
        self.pipeline(
            self.config,
            x,
            wg,
            w_latent_down,
            w_latent_down_scale,
            w_latent_up,
            w_latent_up_scale,
            w1,
            w2,
            sw1,
            sw2,
            norm_weight,
            bias,
            descale_w1,
            descale_w2,
            context,
            y,
            workspace,
        )


class MegaMoeKimi3:
    """Host launch layer mirroring ``attention_residual.AttnRes``."""

    def __init__(self, config: MegaMoeKimi3DslConfig, pipeline=None, *, routed_stages=None, compile_only_pipeline: bool = False,):
        if not isinstance(config, MegaMoeKimi3DslConfig):
            raise TypeError("config must be MegaMoeKimi3DslConfig")
        if pipeline is not None and routed_stages is not None:
            raise ValueError("pass pipeline or routed_stages, not both")
        if routed_stages is not None:
            pipeline = RoutedPriorityUnifiedPipeline(config, routed_stages)
        elif pipeline is None:
            pipeline = RoutedPriorityUnifiedPipeline(config, ProductionRoutedStages(config))
        elif not compile_only_pipeline:
            raise ValueError("raw pipeline injection is compile/test-only; set " "compile_only_pipeline=True explicitly")
        if not callable(pipeline):
            raise TypeError("pipeline must be one callable @jit body")
        self.config = config
        self._kernel_cls = mega_moe_kimi3_kernel
        self._kernel_args = (config, pipeline)

    def build_context_carrier(self, ep_context, tp_context, epoch, error):
        """Build the owner-safe context using this specialization's limits."""
        return build_unified_context_carrier(
            ep_context, tp_context, epoch, error,
            ep_world_size=self.config.ep_world_size,
            tp_world_size=self.config.tp_world_size,
            ep_buffer_bytes=self.config.ep_ccl_buffer_size,
            tp_buffer_bytes=self.config.tp_ccl_buffer_size,
            required_tp_buffer_bytes=self.config.shared_tp_window_bytes,
        )

    @host
    def run(
        self,
        x,
        wg,
        w_latent_down,
        w_latent_down_scale,
        w_latent_up,
        w_latent_up_scale,
        w1,
        w2,
        sw1,
        sw2,
        norm_weight,
        bias,
        descale_w1,
        descale_w2,
        context,
        y,
        workspace,
    ):
        op = self._kernel_cls(*self._kernel_args)
        # Grid is exactly block_dim; skipping barrier blocks would deadlock, so the host enforces it.
        op[self.config.block_dim](
            x,
            wg,
            w_latent_down,
            w_latent_down_scale,
            w_latent_up,
            w_latent_up_scale,
            w1,
            w2,
            sw1,
            sw2,
            norm_weight,
            bias,
            descale_w1,
            descale_w2,
            context,
            y,
            workspace,
        )


def mega_moe_kimi3_aot_specs(config: MegaMoeKimi3DslConfig):
    """Return ``cb.compile(op.run, ...)`` descriptors in the exact @host argument order."""

    local = config.local_experts
    shared_local = config.shared_local_intermediate
    if config.w2_layout == "nk_blaze":
        # nk_blaze is the prepare-time blaze_pack panel-NZ carrier on the
        # flat (local, n*k/2) uint8 ND ABI shape.
        from src.mega_moe_matmul import blaze_expert_bytes

        w1_spec = TensorSpec((local, blaze_expert_bytes(2 * config.intermediate, config.latent)), dtypes.uint8,)
        w2_spec = TensorSpec((local, blaze_expert_bytes(config.latent, config.intermediate)), dtypes.uint8,)
    else:
        w1_spec = TensorSpec((local, format50_expert_bytes(2 * config.intermediate, config.latent)), dtypes.uint8,)
        w2_spec = TensorSpec((local, format50_expert_bytes(config.latent, config.intermediate)), dtypes.uint8,)
    specs = (
        TensorSpec((config.tokens, config.hidden), dtypes.bfloat16),
        TensorSpec((config.router_experts, config.hidden), dtypes.bfloat16),
        # Down and Up retain original FP8 [K,N] NZ bytes and paired E8M0 scales.
        # Up retains the original E4M3 NZ byte carrier plus paired E8M0 scales.
        TensorSpec((config.hidden, config.latent), dtypes.uint8, storage_format="nz"),
        TensorSpec((config.hidden // 64, config.latent, 2), dtypes.float8_e8m0),
        TensorSpec((config.latent, config.hidden), dtypes.uint8, storage_format="nz"),
        TensorSpec((config.latent // 64, config.hidden, 2), dtypes.float8_e8m0),
        w1_spec,
        w2_spec,
        TensorSpec((config.hidden, 2 * shared_local), dtypes.bfloat16, storage_format="nz",),
        TensorSpec((shared_local, config.hidden), dtypes.bfloat16, storage_format="nz",),
        TensorSpec((config.latent,), dtypes.float32),
        TensorSpec((config.router_experts,), dtypes.float32),
        TensorSpec((local, 2 * config.intermediate, config.latent // 64, 2), dtypes.float8_e8m0,),
        TensorSpec((local, config.latent, config.intermediate // 64, 2), dtypes.float8_e8m0,),
        TensorSpec((UNIFIED_CONTEXT_BYTES,), dtypes.uint8),
        TensorSpec((config.tokens, config.hidden), dtypes.bfloat16),
        TensorSpec((config.workspace_bytes,), dtypes.uint8),
    )
    if len(specs) != len(KERNEL_ENTRY_ARGUMENTS):
        # Scalar tiling lives in config; the entry takes exactly these 17 Tensor arguments.
        raise RuntimeError("MegaMoeKimi3 @host descriptor count drift")
    return specs


_COMPILED_KERNELS = {}
_COMPILED_KERNEL_LOCK = threading.Lock()


def _compiled_kernel(config):
    # Keep native handles alive for replaying graphs; evicting one invalidates an existing capture.
    with _COMPILED_KERNEL_LOCK:
        if config not in _COMPILED_KERNELS:
            op = MegaMoeKimi3(config)
            _COMPILED_KERNELS[config] = cannbotdsl_compile(op.run, *mega_moe_kimi3_aot_specs(config))
        return _COMPILED_KERNELS[config]


def _check_inputs(x, wg, w_latent_down, w_latent_down_scale, w_latent_up, w_latent_up_scale, w1, w2, sw1, sw2, norm_weight, bias, descale_w1, descale_w2, context, *, ep_world_size, tp_world_size):
    """Tensor shape/dtype/device checks shared by eager and Meta."""
    torch._check(x.dim() == 2, lambda : 'x must be [tokens, hidden]')
    torch._check(w_latent_down.dim() == 2, lambda : 'w_latent_down must be [hidden, latent] ([K, N])')
    torch._check(w1.dim() == 3, lambda : 'w1 must be packed [num_per_rank, N, K/2] (framework FRACTAL_NZ C0-variant (format 50) carrier)')
    torch._check(w1.dim() == w2.dim(), lambda : 'w1 and w2 must use the same rank')
    torch._check(descale_w1.dim() == 4, lambda : 'descale_w1 must have rank 4')
    (tokens, hidden) = x.shape
    latent = w_latent_down.shape[1]
    intermediate = descale_w1.shape[1] // 2
    local_experts = w1.shape[0]
    torch._check(tokens >= 8, lambda : 'tokens must be in [8, 256]')
    torch._check(tokens <= 256, lambda : 'tokens must be in [8, 256]')
    torch._check(hidden == _KIMI3_HIDDEN, lambda : f'dim must be {_KIMI3_HIDDEN}')
    torch._check(latent == _KIMI3_LATENT, lambda : f'latent_dim must be {_KIMI3_LATENT}')
    torch._check(intermediate == _KIMI3_INTERMEDIATE, lambda : f'inter_dim must be {_KIMI3_INTERMEDIATE}')
    if ep_world_size not in _SUPPORTED_EP_WORLD_SIZES:
        raise ValueError(f'unsupported EP world size {ep_world_size}')
    torch._check(local_experts > 0, lambda : 'routed weight carriers must contain at least one local expert')
    # Router and scale shapes below are derived from the delivered expert
    # count; MegaMoeKimi3DslConfig validates the complete launch topology.
    shared_local = _KIMI3_SHARED_EXPERTS * intermediate // tp_world_size
    router_experts = (local_experts * ep_world_size + 63) // 64 * 64
    scales = (torch.float8_e8m0fnu, torch.uint8)
    for (name, tensor, shape, dtypes) in (('x', x, (tokens, hidden), (torch.bfloat16,)), ('wg', wg, (router_experts, hidden), (torch.bfloat16,)), ('w_latent_down', w_latent_down, (hidden, latent), (torch.float8_e4m3fn,)), ('w_latent_up', w_latent_up, (latent, hidden), (torch.float8_e4m3fn,)), ('sw1', sw1, (hidden, 2 * shared_local), (torch.bfloat16,)), ('sw2', sw2, (shared_local, hidden), (torch.bfloat16,)), ('norm_weight', norm_weight, (latent,), (torch.float32,)), ('bias', bias, (router_experts,), (torch.float32,)), ('descale_w1', descale_w1, (local_experts, 2 * intermediate, latent // 64, 2), scales), ('descale_w2', descale_w2, (local_experts, latent, intermediate // 64, 2), scales), ('context', context, (128,), (torch.uint8,))):
        torch._check(tensor.dim() == len(shape), lambda : f'{name} has an invalid rank')
        for (actual, expected) in zip(tensor.shape, shape):
            torch._check(actual == expected, lambda : f'{name} has an invalid shape')
        if tensor.dtype not in dtypes:
            raise ValueError(f'{name} must have dtype in {dtypes}')
        if tensor.device != x.device or not tensor.is_contiguous():
            raise ValueError(f'{name} must be contiguous and on the same device as x')
    for (name, tensor, n_dim, k_half, dtypes) in (('w1', w1, 2 * intermediate, latent // 2, (torch.int8, torch.uint8, torch.float8_e4m3fn)), ('w2', w2, latent, intermediate // 2, (torch.int8, torch.uint8, torch.float8_e4m3fn))):
        torch._check(tensor.shape[0] == local_experts, lambda : f'{name} has an invalid expert count')
        torch._check(tensor.dim() == 3, lambda : f'{name} must be the packed [{local_experts}, {n_dim}, {k_half}] carrier')
        torch._check(tuple(tensor.shape[1:]) == (n_dim, k_half), lambda : f'{name} must be [{local_experts}, {n_dim}, {k_half}]')
        if tensor.dtype not in dtypes:
            raise ValueError(f'{name} must have dtype in {dtypes}')
        if tensor.device != x.device or not tensor.is_contiguous():
            raise ValueError(f'{name} must be contiguous and on the same device as x')
    for (name, scale, n, k) in (('w_latent_down_scale', w_latent_down_scale, latent, hidden), ('w_latent_up_scale', w_latent_up_scale, hidden, latent)):
        torch._check(scale.dim() == 3, lambda : f'{name} must have rank 3')
        torch._check(tuple(scale.shape) in ((n, k // 64, 2), (k // 64, n, 2)), lambda : f'{name} must be [N,K/64,2] or framework [K/64,N,2]')
        if scale.dtype not in scales or scale.device != x.device:
            raise ValueError(f'{name} must be E8M0 or uint8 on the same device as x')
    return (tokens, hidden, latent, intermediate, local_experts)


def _adapt_latent_down_weight(weight, scale):
    """Down uses the same original FP8 NZ carrier contract as Up."""
    return _adapt_latent_weight(weight, scale)


def _adapt_latent_weight(weight, scale):
    """Supply the existing MX kernel's NZ E4M3 byte carrier, never dequantize."""
    import torch_npu

    if torch_npu.get_npu_format(weight) != 29:
        # The framework mxfp8 processing is the only supported delivery and
        # must hand over the [K, N] FRACTAL_NZ carrier (the model side
        # validates this at load time).  Reinterpreting a non-NZ E4M3 tensor
        # here would silently build a wrong-geometry carrier for the new
        # [K, N] ABI, so reject it loudly instead of casting.
        raise RuntimeError(
            "FP8 latent weights require the framework [K, N] FRACTAL_NZ "
            "(format 29) carrier; got storage format "
            f"{torch_npu.get_npu_format(weight)}"
        )
    # Zero-copy path (M2): framework mxfp8 Linear processing already
    # delivers the [K, N] FRACTAL_NZ carrier and the paired
    # [K/64, N, 2] scale layout, so only re-view the bytes/dtype.
    if scale.dtype != torch.float8_e8m0fnu:
        scale = scale.view(torch.float8_e8m0fnu)
    return weight.view(torch.uint8), scale


def _fractal_nz_c0_variant(fmt):
    """Return the fractal width of a FRACTAL_NZ C0-variant format, else None.

    ``fmt`` is whatever ``torch_npu.get_npu_format`` returns on this
    torch_npu version: a ``torch_npu.Format`` member or its name (private
    formats are reported by name).  Plain FRACTAL_NZ and every non-NZ
    format return None.
    """
    import torch_npu

    formats = getattr(torch_npu, "Format", None)
    if formats is None:
        return None
    for member_name in dir(formats):
        if not member_name.startswith("FRACTAL_NZ_C0_"):
            continue
        member = getattr(formats, member_name)
        width = int(member_name.rsplit("_", 1)[1])
        if fmt == member or fmt == member_name:
            return width
    return None


def _adapt_routed_weights(w1, w2, layout="nk_format50"):
    import torch_npu

    from src.format50_owner080 import physical_view

    def unwrap(weight):
        # Dynamo/aot_autograd may hand graph-captured weights to the op as
        # nn.Parameter (a Tensor subclass); import_fractal_nz requires an
        # exact torch.Tensor, so unwrap before any format handling.
        if isinstance(weight, torch.nn.Parameter):
            weight = weight.detach()
        return weight

    if layout == "nk_format50":
        # C0-variant NZ carrier (FRACTAL_NZ_C0_16, delivered by the
        # framework fp4 weight cast): its physical bytes are byte-identical
        # to format50_pack output (docs/HANDOVER-format50-c016-carrier.md),
        # so bind zero-copy through the NPU-owned physical alias and flatten the
        # physical frame (E, K'/16, N/16, 16, 16) to the flat
        # (local, format50_expert_bytes) ABI the nk_format50 kernel reads.
        def convert_one(name, weight):
            weight = unwrap(weight)
            if weight.dtype != torch.uint8:
                weight = weight.view(torch.uint8)
            delivered = torch_npu.get_npu_format(weight)
            if _fractal_nz_c0_variant(delivered) != 16:
                raise ValueError(f"{name} requires a FRACTAL_NZ_C0_16 carrier; got {delivered!r}")
            bound = physical_view(weight)
            if torch_npu.get_npu_format(bound) != 2 or bound.data_ptr() != weight.data_ptr():
                raise RuntimeError(f"{name}: physical alias must be independent ND metadata at the original address")
            return bound

        return convert_one("w1", w1), convert_one("w2", w2)

    if layout == "nk_blaze":
        # Zero-copy: the caller supplies the prepare-time blaze_pack carrier
        # (panel-NZ packed bytes) as a plain contiguous ND uint8 tensor with
        # the logical [E, N, K/2] axes; only assert ND storage and flatten.
        def check_one(name, weight):
            source_format = torch_npu.get_npu_format(weight)
            if source_format != 2:
                raise ValueError(f"{name} must use ND storage for the blaze carrier, " f"got format {source_format}")
            if weight.dtype != torch.uint8:
                weight = weight.view(torch.uint8)
            return weight.reshape(weight.shape[0], -1)

        return check_one("w1", w1), check_one("w2", w2)

    raise ValueError(
        f"unsupported launch weight layout {layout!r}; supported layouts: "
        "'nk_format50' (framework FRACTAL_NZ C0-variant carrier, zero-copy, "
        "auto-dispatched by the launch entry) and 'nk_blaze' (explicit "
        "prepare-time blaze_pack opt-in)"
    )


def _as_provider_tensor(value, name="tensor"):
    # The DSL host ABI requires concrete DLPack types; detach only Parameters.
    value = value.detach() if isinstance(value, torch.nn.Parameter) else value
    if type(value) is not torch.Tensor:
        raise TypeError(
            f"{name} must be a plain torch.Tensor or torch.nn.Parameter for the DSL ABI; "
            f"got {type(value).__module__}.{type(value).__qualname__}. "
            "Tensor subclasses require an explicit adapter preserving their semantics."
        )
    return value


def _launch_mega_moe_kimi3(
    x, wg, w_latent_down, w_latent_down_scale,
    w_latent_up, w_latent_up_scale, w1, w2, sw1, sw2,
    norm_weight, bias, descale_w1, descale_w2, context,
    n_activated_experts: int, route_scale: float, norm_eps: float,
    situ_beta: float, situ_linear_beta: float, ep_world_size: int,
    ep_ccl_buffer_size: int, tp_world_size: int, tp_ccl_buffer_size: int,
) -> torch.Tensor:
    """Launch the fused routed/shared operator and return BF16 [T, H]."""
    options = dict(
        n_activated_experts=n_activated_experts,
        ep_world_size=ep_world_size, tp_world_size=tp_world_size,
        ep_ccl_buffer_size=ep_ccl_buffer_size,
        tp_ccl_buffer_size=tp_ccl_buffer_size,
        route_scale=route_scale, norm_eps=norm_eps,
        situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
    )
    tokens, hidden, latent, intermediate, local_experts = _check_inputs(
        x, wg, w_latent_down, w_latent_down_scale,
        w_latent_up, w_latent_up_scale, w1, w2, sw1, sw2,
        norm_weight, bias, descale_w1, descale_w2, context,
        ep_world_size=ep_world_size, tp_world_size=tp_world_size,
    )
    if x.device.type != "npu":
        raise ValueError("mega_moe requires NPU tensors")
    # Routed weights must arrive as framework FRACTAL_NZ C0-variant carriers
    # (e.g. FRACTAL_NZ_C0_16, the framework fp4 weight-cast product); their
    # physical bytes are byte-identical to format50_pack output
    # (docs/HANDOVER-format50-c016-carrier.md), so the nk_format50 kernel
    # binds them zero-copy through an operator-local NPU from_blob ND alias,
    # flattened to the flat (local, format50_expert_bytes) ABI.  Any other
    # delivery (plain FRACTAL_NZ, raw K-paired ND nibbles, plain ND uint8)
    # is rejected here on the first call -- before any compile, conversion,
    # or weight copy -- so mis-delivered weights fail fast instead of
    # silently doubling resident weight memory.
    import torch_npu

    def _require_c0_variant(name, weight):
        delivered = torch_npu.get_npu_format(weight)
        if _fractal_nz_c0_variant(delivered) is None:
            raise ValueError(
                f"{name} must be delivered as a framework FRACTAL_NZ "
                f"C0-variant carrier (e.g. FRACTAL_NZ_C0_16, the framework "
                f"fp4 weight-cast product); got storage format {delivered!r}. "
                f"The launch entry performs no runtime weight conversion and "
                f"keeps no weight copies."
            )

    _require_c0_variant("w1", w1)
    _require_c0_variant("w2", w2)
    weight_layout = "nk_format50"
    with torch.npu.device(x.device):
        draft = MegaMoeKimi3DslConfig(
            tokens=int(tokens), hidden=int(hidden), latent=int(latent),
            intermediate=int(intermediate), routed_experts=int(local_experts) * ep_world_size,
            n_activated_experts=n_activated_experts,
            shared_experts=_KIMI3_SHARED_EXPERTS,
            w2_layout=weight_layout,
            workspace_bytes=512, ep_world_size=ep_world_size, tp_world_size=tp_world_size,
            ep_ccl_buffer_size=ep_ccl_buffer_size, tp_ccl_buffer_size=tp_ccl_buffer_size,
            route_scale=route_scale, norm_eps=norm_eps,
            situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
        )
        config = replace(draft, workspace_bytes=draft.required_workspace_bytes)
        compiled = _compiled_kernel(config)
        import torch_npu
        # Convert input contents every call; pointer-keyed caches would silently reuse stale data.
        packed_w1, packed_w2 = _adapt_routed_weights(w1, w2, weight_layout)
        down, down_scale = _adapt_latent_down_weight(w_latent_down, w_latent_down_scale)
        up, up_scale = _adapt_latent_weight(w_latent_up, w_latent_up_scale)
        norm_nd = torch_npu.npu_format_cast(norm_weight, 2)
        output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        workspace = torch.empty((config.workspace_bytes,), dtype=torch.uint8, device=x.device)
        provider_args = (x, wg, down, down_scale, up, up_scale, packed_w1, packed_w2,
                         sw1, sw2, norm_nd, bias,
                         descale_w1.view(torch.float8_e8m0fnu),
                         descale_w2.view(torch.float8_e8m0fnu), context, output, workspace)
        compiled(*(_as_provider_tensor(value, name) for name, value in zip(_PROVIDER_ARGUMENT_NAMES, provider_args)))
    return output


from cannbotdsl.aot import export


def _aot_env_ints(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    """Parse a comma-separated positive-integer list from the environment."""
    raw = os.environ.get(name)
    if not raw:
        return default
    values = tuple(int(v.strip()) for v in raw.split(",") if v.strip())
    if not values:
        raise ValueError(f"{name} contains no integers: {raw!r}")
    return values


def _production_config(cards: int, tokens: int = 8, w2_layout: str = "nk_format50"):
    """Specialization for ``cards`` EP cards at ``tokens`` rows.

    Defaults to ``nk_format50``: the framework FRACTAL_NZ C0-variant carrier
    (the fp4 weight-cast product, whose physical bytes match
    format50_pack output) consumed zero-copy end to end.  The launch entry
    only accepts C0-variant deliveries and dispatches this layout
    automatically; ``nk_blaze`` (prepare-time panel-NZ) remains an explicit
    opt-in.
    """
    if cards not in _SUPPORTED_EP_WORLD_SIZES:
        raise ValueError(f"cards must be one of {_SUPPORTED_EP_WORLD_SIZES}")
    config_type = MegaMoeKimi3DslConfig
    tp_world_size = min(cards, 8)
    from src.mega_moe_matmul import routed_experts_total
    provisional = config_type(
        tokens=tokens, hidden=_KIMI3_HIDDEN, intermediate=_KIMI3_INTERMEDIATE,
        workspace_bytes=512, latent=_KIMI3_LATENT,
        routed_experts=routed_experts_total(cards),
        shared_experts=_KIMI3_SHARED_EXPERTS,
        w2_layout=w2_layout,
        ep_world_size=cards, tp_world_size=tp_world_size,
        ep_ccl_buffer_size=1024 * 1024 * 1024,
        tp_ccl_buffer_size=128 * 1024 * 1024, block_dim=0,
        route_scale=1.0, norm_eps=1e-6,
        situ_beta=1.702, situ_linear_beta=1.4,
    )
    return replace(provisional, workspace_bytes=provisional.required_workspace_bytes, ep_ccl_buffer_size=provisional.required_ep_window_bytes,)


# Holds exported AOT handles so their native compiled kernels stay alive.
_EXPORTED_HANDLES = []


@export("mega_moe_kimi3")
def _export_mega_moe_kimi3():
    """AOT-compile the production fused kernels.

    Defaults to EP32 (production topology) at BS8 and BS128 (decode rows
    8 and 32 per rank); both dimensions can be overridden for packaging
    via MEGAMOE_AOT_CARDS / MEGAMOE_AOT_TOKENS.
    """
    # Build-time only: package exactly the validated public configurations.
    # Runtime dispatch still derives topology/expert count from actual inputs.
    config_manifest = os.environ.get("MEGAMOE_AOT_CONFIGS")
    if config_manifest:
        import json
        from pathlib import Path
        cases = json.loads(Path(config_manifest).read_text())
        if not isinstance(cases, list) or not cases:
            raise ValueError("MEGAMOE_AOT_CONFIGS must contain a nonempty config list")
        seen = set()
        for values in cases:
            config = MegaMoeKimi3DslConfig(**values)
            if config.workspace_bytes != config.required_workspace_bytes:
                raise ValueError("AOT manifest must contain the exact canonical workspace size")
            if config in seen:
                raise ValueError("duplicate AOT configuration")
            seen.add(config)
            op = MegaMoeKimi3(config)
            _EXPORTED_HANDLES.append(cannbotdsl_compile(op.run, *mega_moe_kimi3_aot_specs(config)))
        return

    cards_list = _aot_env_ints("MEGAMOE_AOT_CARDS", (32,))
    unsupported = set(cards_list) - set(_SUPPORTED_EP_WORLD_SIZES)
    if unsupported:
        raise ValueError(f"MEGAMOE_AOT_CARDS contains unsupported EP sizes {unsupported}; " f"supported sizes are {_SUPPORTED_EP_WORLD_SIZES}")
    tokens_list = _aot_env_ints("MEGAMOE_AOT_TOKENS", (8, 32))
    invalid_tokens = tuple(t for t in tokens_list if not 8 <= t <= 256)
    if invalid_tokens:
        raise ValueError(f"MEGAMOE_AOT_TOKENS must stay within [8, 256], got {invalid_tokens}")

    for cards in cards_list:
        for tokens in tokens_list:
            op = MegaMoeKimi3(_production_config(cards, tokens=tokens))
            _EXPORTED_HANDLES.append(cannbotdsl_compile(op.run, *mega_moe_kimi3_aot_specs(op.config)))


_GRAPH_LIBRARY = torch.library.Library("cannbotdsl_mega_moe", "DEF")
_GRAPH_LIBRARY.define(
    "mega_moe(Tensor x, Tensor wg, Tensor w_latent_down, Tensor w_latent_down_scale, "
    "Tensor w_latent_up, Tensor w_latent_up_scale, "
    "Tensor w1, Tensor w2, Tensor sw1, Tensor sw2, Tensor norm_weight, Tensor bias, "
    "Tensor descale_w1, Tensor descale_w2, Tensor context, "
    "int n_activated_experts, float route_scale, float norm_eps, float situ_beta, "
    "float situ_linear_beta, int ep_world_size, int ep_ccl_buffer_size, "
    "int tp_world_size, int tp_ccl_buffer_size) -> Tensor"
)


@torch.library.impl(_GRAPH_LIBRARY, "mega_moe", "Meta")
def _mega_moe_kimi3_meta(
    x, wg, w_latent_down, w_latent_down_scale,
    w_latent_up, w_latent_up_scale, w1, w2, sw1, sw2,
    norm_weight, bias, descale_w1, descale_w2, context,
    n_activated_experts, route_scale, norm_eps, situ_beta, situ_linear_beta,
    ep_world_size, ep_ccl_buffer_size, tp_world_size, tp_ccl_buffer_size,
):
    _check_inputs(
        x, wg, w_latent_down, w_latent_down_scale,
        w_latent_up, w_latent_up_scale, w1, w2, sw1, sw2,
        norm_weight, bias, descale_w1, descale_w2, context,
        ep_world_size=ep_world_size, tp_world_size=tp_world_size,
    )
    return torch.empty_like(x, device="meta")


@torch.library.impl(_GRAPH_LIBRARY, "mega_moe", "PrivateUse1")
def _mega_moe_kimi3_privateuse1(*args, **kwargs):
    return _launch_mega_moe_kimi3(*args, **kwargs)


_mega_moe_kimi3_op = torch.ops.cannbotdsl_mega_moe.mega_moe.default
# Reuse the registered ABI names so diagnostics identify the actual argument.
_PROVIDER_ARGUMENT_NAMES = tuple(arg.name for arg in _mega_moe_kimi3_op._schema.arguments[:15]) + ("output", "workspace")

# Descriptor bytes are read-only; register the external effect so AOT threads an ordering token.
try:
    if hasattr(torch.library, "_register_effectful_op"):
        torch.library._register_effectful_op(_mega_moe_kimi3_op, torch._library.effects.EffectType.ORDERED, lib=_GRAPH_LIBRARY,)
    else:
        # PyTorch 2.9 exposes this under higher_order_ops; FX DCE needs the side-effect marker.
        from torch._higher_order_ops.effects import _EffectType, _register_effectful_op
        from torch.fx.node import has_side_effect
        _register_effectful_op(_mega_moe_kimi3_op, _EffectType.ORDERED)
        has_side_effect(_mega_moe_kimi3_op)
except Exception as exc:
    import warnings
    warnings.warn(f"Failed to register mega_moe as effectful op: {exc}")


def mega_moe(
    x, wg, w_latent_down, w_latent_down_scale,
    w_latent_up, w_latent_up_scale, w1, w2, sw1, sw2,
    norm_weight, bias, descale_w1, descale_w2, context,
    n_activated_experts: int, route_scale: float, norm_eps: float,
    situ_beta: float, situ_linear_beta: float, ep_world_size: int,
    ep_ccl_buffer_size: int, tp_world_size: int, tp_ccl_buffer_size: int,
) -> torch.Tensor:
    """Run fused routed/shared MegaMoE, returning BF16 [T, H]."""
    return _mega_moe_kimi3_op(
        x, wg, w_latent_down, w_latent_down_scale,
        w_latent_up, w_latent_up_scale, w1, w2, sw1, sw2,
        norm_weight, bias, descale_w1, descale_w2, context,
        ep_world_size=ep_world_size, tp_world_size=tp_world_size,
        ep_ccl_buffer_size=ep_ccl_buffer_size, tp_ccl_buffer_size=tp_ccl_buffer_size,
        n_activated_experts=n_activated_experts, route_scale=route_scale, norm_eps=norm_eps,
        situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
    )


__all__ = [
    # Context ABI
    "EP_PROVIDER_CONTEXT_BYTES",
    "EXECUTION_PHASES",
    "CONTEXT_ABI_MAJOR_OFFSET",
    "CONTEXT_ABI_MINOR_OFFSET",
    "CONTEXT_EP_ADDRESS_OFFSET",
    "CONTEXT_EP_BUFFER_BYTES_OFFSET",
    "CONTEXT_EP_WORLD_SIZE_OFFSET",
    "CONTEXT_EPOCH_ADDRESS_OFFSET",
    "CONTEXT_ERROR_ADDRESS_OFFSET",
    "CONTEXT_FLAGS_OFFSET",
    "CONTEXT_MAGIC_OFFSET",
    "CONTEXT_REQUIRED_FLAGS",
    "CONTEXT_STRUCT_BYTES_OFFSET",
    "CONTEXT_TP_ADDRESS_OFFSET",
    "CONTEXT_TP_BUFFER_BYTES_OFFSET",
    "CONTEXT_TP_WORLD_SIZE_OFFSET",
    "KERNEL_ENTRY_ARGUMENTS",
    "KERNEL_PUBLIC_INPUTS",
    "TP_COMM_CONTEXT_BYTES",
    "UNIFIED_CONTEXT_ABI_MAJOR",
    "UNIFIED_CONTEXT_ABI_MINOR",
    "UNIFIED_CONTEXT_BYTES",
    "UNIFIED_CONTEXT_MAGIC",
    "UnifiedContextFields",
    "build_unified_context_carrier",
    # Pipeline
    "RoutedPriorityUnifiedPipeline",
    # DSL config / kernel / host launch
    "DEFAULT_BLOCK_DIM",
    "MegaMoeKimi3",
    "MegaMoeKimi3DslConfig",
    "ROUTED_GMM_IMPLS",
    "mega_moe_kimi3_aot_specs",
    "mega_moe_kimi3_kernel",
    # Public API
    "mega_moe",
]
