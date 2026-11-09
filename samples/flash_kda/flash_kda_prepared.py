# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# fmt: off

"""Explicit prepared-input consumer; raw FlashKDA entry points retain their ABI."""

from functools import lru_cache
import cannbotdsl
import torch
from cannbotdsl import Tensor, aot
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from .flash_kda_staged import run_staged_flash_kda
from .flash_kda_metadata import TEMPLATE_STAGED, flash_kda_metadata

compile_cache = getattr(aot, "compile_cache", lru_cache(maxsize=1))

@kernel(
    profile=cannbotdsl.ProfileSpec(
        name="flash_kda_prepared", op_type="FlashKDA",
        inputs=("gm_K", "gm_V", "gm_Q", "gm_beta", "gm_g", "gm_A_log", "gm_dt_bias", "gm_state_in", "gm_metadata",),
        outputs=("gm_O",), inouts=("gm_state_out",),
    ),
)
class prepared_flash_kda_kernel:
    def __call__(
        self,
        gm_K: Tensor,
        gm_V: Tensor,
        gm_Q: Tensor,
        gm_beta: Tensor,
        gm_g: Tensor,
        gm_qk_exchange: Tensor,
        gm_A_log: Tensor,
        gm_dt_bias: Tensor,
        gm_k_restored: Tensor,
        gm_gamma: Tensor,
        gm_q_decayed: Tensor,
        gm_w: Tensor,
        gm_Mqk: Tensor,
        gm_U: Tensor,
        gm_O: Tensor,
        gm_state_in: Tensor,
        gm_state_out: Tensor,
        gm_identity16: Tensor,
        gm_metadata: Tensor,
        scale_value: float,
        lower_bound: float,
    ):
        run_staged_flash_kda(
            gm_K, gm_V, gm_Q, gm_beta, gm_g, gm_qk_exchange, gm_A_log, gm_dt_bias, gm_k_restored, gm_gamma,
            gm_q_decayed, gm_w, gm_Mqk, gm_U, gm_O, gm_state_in, gm_state_out, gm_identity16, gm_metadata, scale_value,
            lower_bound, True,
        )


class PreparedFlashKDA:
    """Compiled AICore entry used by :func:`staged_flash_kda`."""

    @host
    def run(
        self,
        K: Tensor,
        V: Tensor,
        Q: Tensor,
        beta: Tensor,
        g: Tensor,
        qk_exchange: Tensor,
        A_log: Tensor,
        dt_bias: Tensor,
        kr: Tensor,
        gamma: Tensor,
        qd: Tensor,
        w: Tensor,
        mqk: Tensor,
        u: Tensor,
        out: Tensor,
        state_in: Tensor,
        state_out: Tensor,
        identity: Tensor,
        metadata: Tensor,
        scale: float,
        lower_bound: float,
        core_num: int,
    ):
        op = prepared_flash_kda_kernel()
        op[core_num](
            K, V, Q, beta, g, qk_exchange, A_log, dt_bias, kr, gamma, qd, w, mqk, u, out, state_in, state_out, identity,
            metadata, scale, lower_bound,
        )


@compile_cache
def _compile_flash_kda_prepared():
    from .flash_kda import _compile_staged_entry
    return _compile_staged_entry(PreparedFlashKDA, prepared_inputs=True)


def flash_kda_prepared_metadata(
    q: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor,
    layout_qkv: str,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build staged metadata for normalized Q/K and prepared FP32 gate/beta."""
    return flash_kda_metadata(q, v, initial_state, layout_qkv, cu_seqlens, template="staged")


def flash_kda_prepared(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cumsum: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    layout_qkv: str,
    metadata: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Consume KDA Prolog outputs without normalizing or activating them again.

    Q/K/V are contiguous BF16 in BSND/BNSD/TND. g_cumsum has the V shape,
    is FP32, and resets at every 64-token chunk and sequence boundary.
    beta is FP32 BSN/BNS/TN, already sigmoid-activated. scale is applied
    once in the KDA computation. Use flash_kda_prepared_metadata.
    Returns the same (out BF16, final_state FP32) as flash_kda.
    """
    from .flash_kda import _flash_kda_impl
    heads = initial_state.shape[1]
    unused_alpha = torch.empty(heads, dtype=torch.float32, device=q.device)
    unused_bias = torch.empty((heads, 128), dtype=torch.float32, device=q.device)
    return _flash_kda_impl(q, k, v, g_cumsum, beta, scale, initial_state,
        unused_alpha, unused_bias, 0.0, layout_qkv, metadata,
        internal_template=TEMPLATE_STAGED, prepared_inputs=True)


@aot.export("flash_kda_prepared")
def export_flash_kda_prepared():
    _compile_flash_kda_prepared()


_GRAPH_LIBRARY = torch.library.Library("cannbotdsl_flash_kda_prepared", "DEF")
_GRAPH_LIBRARY.define(
    "flash_kda_prepared(Tensor q, Tensor k, Tensor v, Tensor g_cumsum, Tensor beta, "
    "float scale, Tensor initial_state, str layout_qkv, Tensor metadata) -> (Tensor, Tensor)")


@torch.library.impl(_GRAPH_LIBRARY, "flash_kda_prepared", "Meta")
def _prepared_meta(q, k, v, g_cumsum, beta, scale, initial_state, layout_qkv, metadata):
    from .flash_kda import _flash_kda_meta_impl
    heads = initial_state.shape[1]
    alpha = torch.empty(heads, dtype=torch.float32, device="meta")
    bias = torch.empty((heads, 128), dtype=torch.float32, device="meta")
    return _flash_kda_meta_impl(q, k, v, g_cumsum, beta, scale, initial_state,
        alpha, bias, 0.0, layout_qkv, metadata)


@torch.library.impl(_GRAPH_LIBRARY, "flash_kda_prepared", "PrivateUse1")
def _prepared_npu(*args, **kwargs):
    return flash_kda_prepared(*args, **kwargs)
