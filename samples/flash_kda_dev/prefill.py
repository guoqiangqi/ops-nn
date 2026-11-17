"""Compose the existing KDA Prolog with the prepared C64 Dev consumer."""

from importlib import import_module
import math

import torch

from .flash_kda_dev import flash_kda_dev
from .flash_kda_metadata_dev import flash_kda_metadata_dev

__all__ = ["flash_kda_dev_prefill"]


def flash_kda_dev_prefill(
    hidden_states,
    qkv_weight,
    conv_weight,
    f_a_weight,
    f_b_weight,
    b_weight,
    conv_state,
    a_log,
    dt_bias,
    cache_indices,
    cu_seqlens,
    initial_state,
    *,
    scale,
    initial_state_mode=None,
    lower_bound=-5.0,
    template="auto",
):
    """Run TND prefill and return output, recurrent state and the updated Conv cache.

    Both operators run on the current stream and use the same cu_seqlens.
    Gate prefixes reset every 64 tokens within each request. The consumer
    applies the original Q score scale. Prolog updates conv_state in place.
    """
    if template not in ("auto", "staged", "persistent", "warped"):
        raise ValueError("template must be auto, staged, persistent, or warped")
    if not math.isfinite(float(scale)):
        raise ValueError("scale must be finite")
    if cu_seqlens is None or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("TND requires cu_seqlens [B+1]")
    expected_state = (cu_seqlens.numel() - 1, a_log.numel(), 128, 128)
    if (
        tuple(initial_state.shape) != expected_state
        or initial_state.dtype != torch.float32
        or not initial_state.is_contiguous()
        or initial_state.device != hidden_states.device
        or initial_state.device.type not in ("npu", "privateuseone")
    ):
        raise ValueError(
            f"initial_state must be contiguous FP32 {expected_state} on the input NPU device"
        )
    # Resolve the sibling sample within the same package root as this helper.
    prefix = __package__.rpartition(".")[0]
    prolog = import_module(f"{prefix + '.' if prefix else ''}kda_prolog.kda_prolog").kda_prolog
    q, k, v, gate_prefix, beta, updated_conv = prolog(
        hidden_states, qkv_weight, conv_weight, f_a_weight, f_b_weight, b_weight,
        conv_state, a_log, dt_bias, cache_indices, cu_seqlens,
        initial_state_mode=initial_state_mode, lower_bound=lower_bound,
        chunk_size=64, layout="TND",
    )
    metadata = flash_kda_metadata_dev(q, v, initial_state, "TND", cu_seqlens, template=template)
    out, final_state = flash_kda_dev(
        q, k, v, gate_prefix, beta, scale, initial_state,
        a_log, dt_bias, lower_bound, "TND", metadata,
    )
    return out, final_state, updated_conv
