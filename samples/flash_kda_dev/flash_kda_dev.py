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
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_num
from cannbotdsl.ops.sync import onchip_rewind
import torch
from .flash_kda_dev_metadata import ABI_VERSION, HEADER_ABI_VERSION, HEADER_CORE_NUM, HEADER_MAGIC, HEADER_STATUS, HEADER_TEMPLATE, HEADER_WORDS, MAGIC, MAX_AIC_CORES, STATUS_OK, TEMPLATE_PERSISTENT, TEMPLATE_WARPED, TEMPLATE_STAGED, WORKSPACE_SLOTS
from . import flash_kda_dev_staged as _staged_template
from .flash_kda_dev_staged import allocate_qk_exchange_workspace, allocate_stage1_workspace, run_staged_flash_kda, run_warped_flash_kda
from .flash_kda_dev_persistent import run_persistent_flash_kda
CHUNK_SIZE = 64
SUPPORTED_HEAD_DIM = 128
compile_cache = getattr(aot, 'compile_cache', lru_cache(maxsize=1))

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

    def __call__(self, gm_K: Tensor, gm_V: Tensor, gm_Q: Tensor, gm_beta: Tensor, gm_g: Tensor, gm_qk_exchange: Tensor, gm_A_log: Tensor, gm_dt_bias: Tensor, gm_k_restored: Tensor, gm_gamma: Tensor, gm_q_decayed: Tensor, gm_w: Tensor, gm_Mqk: Tensor, gm_U: Tensor, gm_O: Tensor, gm_state_in: Tensor, gm_state_out: Tensor, gm_identity16: Tensor, gm_metadata: Tensor, scale_value: float, lower_bound: float):
        block_num = get_block_num()
        if gm_metadata[HEADER_MAGIC] == MAGIC and gm_metadata[HEADER_ABI_VERSION] == ABI_VERSION and (gm_metadata[HEADER_STATUS] == STATUS_OK) and (gm_metadata[HEADER_CORE_NUM] == block_num) and (gm_metadata[HEADER_TEMPLATE] == TEMPLATE_STAGED or gm_metadata[HEADER_TEMPLATE] == TEMPLATE_PERSISTENT or gm_metadata[HEADER_TEMPLATE] == TEMPLATE_WARPED):
            selected_template = gm_metadata[HEADER_TEMPLATE]
            if selected_template == TEMPLATE_STAGED:
                onchip_rewind(reset_sync_id=True)
                run_staged_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound)
            elif selected_template == TEMPLATE_WARPED:
                onchip_rewind(reset_sync_id=True)
                run_warped_flash_kda(gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma, gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value, lower_bound)
            else:
                onchip_rewind(reset_sync_id=True)
                run_persistent_flash_kda(gm_Q, gm_K, gm_V, gm_g, gm_beta, gm_state_in, gm_A_log, gm_dt_bias, gm_identity16, gm_qk_exchange, gm_O, gm_state_out, gm_metadata, scale_value, lower_bound)

class FlashKDADev:
    """Compiled AICore entry used by :func:`flash_kda`."""

    @host
    def run(self, K: Tensor, V: Tensor, Q: Tensor, beta: Tensor, g: Tensor, qk_exchange: Tensor, A_log: Tensor, dt_bias: Tensor, kr: Tensor, gamma: Tensor, qd: Tensor, w: Tensor, mqk: Tensor, u: Tensor, out: Tensor, state_in: Tensor, state_out: Tensor, identity: Tensor, metadata: Tensor, scale: float, lower_bound: float, core_num: int):
        op = flash_kda_dev_kernel()
        op[core_num](K, V, Q, beta, g, qk_exchange, A_log, dt_bias, kr, gamma, qd, w, mqk, u, out, state_in, state_out, identity, metadata, scale, lower_bound)

def _sequence_spec(dtype, physical_batches, length, heads, width, stride_prefix):
    stride_0 = cannbotdsl.Dim(f'{stride_prefix}_S0')
    stride_1 = cannbotdsl.Dim(f'{stride_prefix}_S1')
    stride_2 = cannbotdsl.Dim(f'{stride_prefix}_S2')
    return cannbotdsl.TensorSpec((physical_batches, heads, length, width), dtype, stride=(stride_0, stride_1, stride_2, 1))

def _compile_dev_entry(entry):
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
    beta_spec = _sequence_spec(dtypes.float32, physical_batches, storage_length, n_v, 1, 'BETA')
    output_spec = _sequence_spec(dtypes.bfloat16, physical_batches, output_length, n_v, SUPPORTED_HEAD_DIM, 'OUT')
    state_spec = fake((batch, n_v, SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM), dtypes.float32)
    return cannbotdsl.compile(entry().run, qk_spec, v_spec, qk_spec, beta_spec, _sequence_spec(dtypes.float32, physical_batches, storage_length, n_v, SUPPORTED_HEAD_DIM, 'G'), fake((core_num, 2, 2, CHUNK_SIZE), dtypes.float32), fake((n_v,), dtypes.float32), fake((n_v, SUPPORTED_HEAD_DIM), dtypes.float32), fake((scratch_tokens, SUPPORTED_HEAD_DIM), dtypes.bfloat16), fake((gamma_rows, 1), dtypes.float32), fake((scratch_tokens, SUPPORTED_HEAD_DIM), dtypes.bfloat16), fake((scratch_tokens, SUPPORTED_HEAD_DIM), dtypes.bfloat16), fake((scratch_tokens, CHUNK_SIZE), dtypes.bfloat16), fake((scratch_tokens, SUPPORTED_HEAD_DIM), dtypes.bfloat16), output_spec, state_spec, state_spec, fake((16, 16), dtypes.float16), fake((metadata_capacity,), dtypes.int32), dtypes.float32, dtypes.float32, dtypes.int64)

@compile_cache
def _compile_flash_kda_dev():
    return _compile_dev_entry(FlashKDADev)


def flash_kda_dev(q, k, v, g, beta, scale, initial_state, a_log, dt_bias,
                  lower_bound, layout_qkv, metadata):
    """Run C64 FlashKDA on prepared BF16 Q/K and FP32 gate prefix/beta."""
    from .prepared_consumer import flash_kda_dev as run_prepared

    return run_prepared(q, k, v, g, beta, initial_state, a_log, dt_bias,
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
flash_kda = flash_kda_dev
flash_kda_dev_op = torch.ops.cannbotdsl_dev_flash_kda.flash_kda_dev
flash_kda_op = flash_kda_dev_op
__all__ = ["flash_kda_dev", "flash_kda_dev_op", "flash_kda", "flash_kda_op"]


@aot.export("dev_flash_kda")
def export_flash_kda():
    _compile_flash_kda_dev()


def clear_caches():
    _compile_flash_kda_dev.cache_clear()
