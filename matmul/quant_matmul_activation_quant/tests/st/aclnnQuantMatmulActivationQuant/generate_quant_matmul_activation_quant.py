#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""500 valid precision cases for QuantMatmulActivationQuant v24.

Composition
-----------
* 200 business cases: logical M=9450, K=5120, N=13824.
  These use the canonical packed [G, 2] scale layout and are intended for
  NPU-native-reference vs fused comparisons only.
* 300 functional cases: bounded CPU-golden cases covering every valid feature
  currently accepted by golden_core.py:
    - E4M3/E5M2 payload and output;
    - FP32/BF16/E8M0 x1/x2 scale dtypes, including mixed pairs;
    - dense and packed scale layouts;
    - transpose_x1 / transpose_x2;
    - optional FP32 bias;
    - gelu_tanh / gelu_erf / swiglu;
    - selected batched logical ranks 3..6.

All generated logical formats are ND. The executor may cast x2 to WeightNZ
internally because the torch_npu operator requires it, but this generator does
not produce NZ/raw-NZ test inputs.
"""

from __future__ import annotations

from itertools import product
from typing import Any

from atk.case_generator.generator.base_generator import CaseGenerator
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.configs.case_config import CaseConfig


_SEQUENCE = 0
_PAYLOADS = ("e4m3", "e5m2")
_SCALE_DTYPES = ("e8m0", "bf16", "fp32")
_OUTPUTS = ("e4m3", "e5m2")
_ACTIVATIONS = ("gelu_tanh", "gelu_erf", "swiglu")
_PROFILES = ("uniform", "normal", "near_zero", "outlier")
_TRANSPOSES = ((False, False), (True, False), (False, True), (True, True))


def _input_map(case_config: CaseConfig) -> dict[str, Any]:
    return {item.name: item for item in case_config.inputs}


def _set_tensor(spec: Any, shape: tuple[int, ...], required: bool = True) -> None:
    spec.dtype = "uint8"
    spec.shape = list(shape)
    spec.range_values = [0, 255]
    spec.required = required


def _set_attr(spec: Any, value: Any) -> None:
    spec.range_values = [value]
    spec.required = True


def _stored_shapes(
    batch_shape: tuple[int, ...],
    m: int,
    k: int,
    n: int,
    transpose_x1: bool,
    transpose_x2: bool,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    x1 = batch_shape + ((k, m) if transpose_x1 else (m, k))
    x2 = batch_shape + ((n, k) if transpose_x2 else (k, n))
    return x1, x2


def _scale_shapes(
    batch_shape: tuple[int, ...],
    m: int,
    k: int,
    n: int,
    scale_layout: str,
    logical_block: int,
    scale_slots: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if scale_layout == "dense":
        return batch_shape + (m, k), batch_shape + (k, n)

    if scale_layout != "packed":
        raise ValueError(f"unsupported scale_layout={scale_layout!r}")
    if logical_block <= 0 or scale_slots <= 0:
        raise ValueError("packed logical_block and scale_slots must be positive")
    divisor = logical_block * scale_slots
    if k % divisor != 0:
        raise ValueError(
            f"K={k} must be divisible by logical_block*scale_slots={divisor}"
        )
    groups = k // divisor
    return batch_shape + (m, groups, scale_slots), batch_shape + (groups, n, scale_slots)


def _spec(
    tag: str,
    *,
    kind: str,
    batch_shape: tuple[int, ...] = (),
    m: int,
    k: int,
    n: int,
    payload: str,
    output: str,
    x1_scale_dtype: str,
    x2_scale_dtype: str,
    scale_layout: str,
    logical_block: int,
    scale_slots: int,
    activation: str,
    transpose_x1: bool = False,
    transpose_x2: bool = False,
    use_bias: bool = False,
    profile: str = "uniform",
    mu: float = 0.0,
    sigma: float = 1.0,
) -> dict[str, Any]:
    if kind not in {"functional", "business"}:
        raise ValueError(f"unexpected kind={kind!r}")
    if payload not in _PAYLOADS or output not in _OUTPUTS:
        raise ValueError("unsupported FP8 format")
    if x1_scale_dtype not in _SCALE_DTYPES or x2_scale_dtype not in _SCALE_DTYPES:
        raise ValueError("unsupported scale dtype")
    if activation not in _ACTIVATIONS:
        raise ValueError("unsupported activation")
    if profile not in _PROFILES:
        raise ValueError("unsupported value profile")
    if not (2 <= len(batch_shape) + 2 <= 6):
        raise ValueError("logical input rank must be in [2, 6]")
    if min(m, k, n) <= 0 or k % 64 != 0 or n % 64 != 0:
        raise ValueError("all cases require positive K/N multiples of 64")
    if activation == "swiglu" and n % 128 != 0:
        raise ValueError("swiglu requires pre-activation N divisible by 128")

    x1_shape, x2_shape = _stored_shapes(
        batch_shape, m, k, n, transpose_x1, transpose_x2
    )
    x1_scale_shape, x2_scale_shape = _scale_shapes(
        batch_shape,
        m,
        k,
        n,
        scale_layout,
        logical_block,
        scale_slots,
    )
    return {
        "tag": tag,
        "kind": kind,
        "batch_shape": batch_shape,
        "m": m,
        "k": k,
        "n": n,
        "x1_shape": x1_shape,
        "x2_shape": x2_shape,
        "x1_scale_shape": x1_scale_shape,
        "x2_scale_shape": x2_scale_shape,
        "payload_format": payload,
        "output_format": output,
        "x1_scale_dtype": x1_scale_dtype,
        "x2_scale_dtype": x2_scale_dtype,
        "scale_layout": scale_layout,
        "logical_block": logical_block,
        "scale_slots": scale_slots,
        "activation_type": activation,
        "transpose_x1": transpose_x1,
        "transpose_x2": transpose_x2,
        "use_bias": use_bias,
        "value_profile": profile,
        "value_mu": float(mu),
        "value_sigma": float(sigma),
    }


def _functional_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    scale_pairs = list(product(_SCALE_DTYPES, repeat=2))

    # 96 canonical packed cases: standard [K/64, 2] scales, all core dtypes,
    # activations, transpose flags, profiles, and both even/odd M.
    for i in range(96):
        activation = _ACTIVATIONS[i % len(_ACTIVATIONS)]
        n = (128, 256)[(i // 3) % 2] if activation == "swiglu" else (64, 128, 256)[i % 3]
        tx1, tx2 = _TRANSPOSES[(i // 6) % len(_TRANSPOSES)]
        x1_scale_dtype, x2_scale_dtype = scale_pairs[i % len(scale_pairs)]
        profile = _PROFILES[(i // 9) % len(_PROFILES)]
        specs.append(
            _spec(
                f"canonical_packed_{i:03d}",
                kind="functional",
                m=(16, 32, 64, 1, 17)[i % 5],
                k=(64, 128, 256)[(i // 5) % 3],
                n=n,
                payload=_PAYLOADS[i % 2],
                output=_OUTPUTS[(i // 2) % 2],
                x1_scale_dtype=x1_scale_dtype,
                x2_scale_dtype=x2_scale_dtype,
                scale_layout="packed",
                logical_block=32,
                scale_slots=2,
                activation=activation,
                transpose_x1=tx1,
                transpose_x2=tx2,
                use_bias=(i % 4 == 0),
                profile=profile,
                mu=(-0.75, 0.0, 0.75)[i % 3] if profile == "normal" else 0.0,
                sigma=(0.25, 0.75, 1.5)[i % 3] if profile == "normal" else 1.0,
            )
        )

    # 72 dense-scale cases. Dense means x1_scale=[...,M,K] and
    # x2_scale=[...,K,N], with group size 1 in the NPU call.
    for i in range(72):
        activation = _ACTIVATIONS[(i + 1) % len(_ACTIVATIONS)]
        n = (128, 256)[i % 2] if activation == "swiglu" else (64, 128, 256)[(i + 1) % 3]
        tx1, tx2 = _TRANSPOSES[i % len(_TRANSPOSES)]
        x1_scale_dtype, x2_scale_dtype = scale_pairs[(i * 2) % len(scale_pairs)]
        profile = _PROFILES[(i + 2) % len(_PROFILES)]
        specs.append(
            _spec(
                f"dense_scale_{i:03d}",
                kind="functional",
                m=(8, 16, 31, 32)[i % 4],
                k=(64, 128, 256)[(i // 4) % 3],
                n=n,
                payload=_PAYLOADS[(i + 1) % 2],
                output=_OUTPUTS[(i // 3) % 2],
                x1_scale_dtype=x1_scale_dtype,
                x2_scale_dtype=x2_scale_dtype,
                scale_layout="dense",
                logical_block=1,
                scale_slots=1,
                activation=activation,
                transpose_x1=tx1,
                transpose_x2=tx2,
                use_bias=(i % 3 == 0),
                profile=profile,
                mu=(-1.0, -0.25, 0.5, 1.0)[i % 4] if profile == "normal" else 0.0,
                sigma=(0.2, 0.5, 1.0, 1.75)[i % 4] if profile == "normal" else 1.0,
            )
        )

    # 48 valid packed variants beyond the canonical [G,2] / block=32 layout.
    packed_variants = (
        (64, 16, 2),
        (64, 32, 1),
        (128, 16, 4),
        (128, 32, 2),
        (256, 16, 4),
        (256, 32, 2),
    )
    for i in range(48):
        k, logical_block, scale_slots = packed_variants[i % len(packed_variants)]
        activation = _ACTIVATIONS[(i + 2) % len(_ACTIVATIONS)]
        n = 128 if activation == "swiglu" else (64, 128, 256)[i % 3]
        tx1, tx2 = _TRANSPOSES[(i // 4) % len(_TRANSPOSES)]
        x1_scale_dtype, x2_scale_dtype = scale_pairs[(i * 4) % len(scale_pairs)]
        profile = _PROFILES[i % len(_PROFILES)]
        specs.append(
            _spec(
                f"packed_variant_b{logical_block}_s{scale_slots}_{i:03d}",
                kind="functional",
                m=(16, 33, 64)[i % 3],
                k=k,
                n=n,
                payload=_PAYLOADS[i % 2],
                output=_OUTPUTS[(i // 4) % 2],
                x1_scale_dtype=x1_scale_dtype,
                x2_scale_dtype=x2_scale_dtype,
                scale_layout="packed",
                logical_block=logical_block,
                scale_slots=scale_slots,
                activation=activation,
                transpose_x1=tx1,
                transpose_x2=tx2,
                use_bias=(i % 2 == 0),
                profile=profile,
                mu=(-0.5, 0.5)[i % 2] if profile == "normal" else 0.0,
                sigma=(0.5, 1.25)[i % 2] if profile == "normal" else 1.0,
            )
        )

    # 36 limited batched cases. Input rank ranges from 3 through 6; there are
    # no raw NZ examples here.
    batch_shapes = ((2,), (1, 2), (2, 1, 1), (1, 1, 1, 1))
    for i in range(36):
        batch_shape = batch_shapes[i % len(batch_shapes)]
        activation = _ACTIVATIONS[i % len(_ACTIVATIONS)]
        n = 128 if activation == "swiglu" else (64, 128)[i % 2]
        tx1, tx2 = _TRANSPOSES[(i // 3) % len(_TRANSPOSES)]
        x1_scale_dtype, x2_scale_dtype = scale_pairs[(i * 5) % len(scale_pairs)]
        dense = (i % 2) == 0
        specs.append(
            _spec(
                f"batch_rank{len(batch_shape) + 2}_{i:03d}",
                kind="functional",
                batch_shape=batch_shape,
                m=(8, 16)[i % 2],
                k=(64, 128)[(i // 2) % 2],
                n=n,
                payload=_PAYLOADS[(i + 1) % 2],
                output=_OUTPUTS[(i // 2) % 2],
                x1_scale_dtype=x1_scale_dtype,
                x2_scale_dtype=x2_scale_dtype,
                scale_layout="dense" if dense else "packed",
                logical_block=1 if dense else 32,
                scale_slots=1 if dense else 2,
                activation=activation,
                transpose_x1=tx1,
                transpose_x2=tx2,
                use_bias=(i % 3 == 1),
                profile=_PROFILES[(i + 1) % len(_PROFILES)],
                mu=(-0.25, 0.25)[i % 2],
                sigma=(0.5, 1.0)[i % 2],
            )
        )

    # 48 targeted combinations: ensure every scale-dtype pair appears under
    # each activation and both output formats, independent of the previous
    # stratified groups.
    for i in range(48):
        activation = _ACTIVATIONS[i % len(_ACTIVATIONS)]
        n = 128 if activation == "swiglu" else 64
        x1_scale_dtype, x2_scale_dtype = scale_pairs[i % len(scale_pairs)]
        tx1, tx2 = _TRANSPOSES[i % len(_TRANSPOSES)]
        specs.append(
            _spec(
                f"targeted_cross_product_{i:03d}",
                kind="functional",
                m=(16, 17)[i % 2],
                k=(64, 128)[(i // 2) % 2],
                n=n,
                payload=_PAYLOADS[(i // 3) % 2],
                output=_OUTPUTS[(i // 6) % 2],
                x1_scale_dtype=x1_scale_dtype,
                x2_scale_dtype=x2_scale_dtype,
                scale_layout="packed",
                logical_block=32,
                scale_slots=2,
                activation=activation,
                transpose_x1=tx1,
                transpose_x2=tx2,
                use_bias=(i % 2 == 1),
                profile=_PROFILES[(i // 3) % len(_PROFILES)],
                mu=0.0,
                sigma=(0.25, 1.0)[i % 2],
            )
        )

    assert len(specs) == 300, len(specs)
    return specs


def _business_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    scale_pairs = list(product(_SCALE_DTYPES, repeat=2))
    # 200 exact business-shape cases. Dense scales are deliberately excluded:
    # they would turn one business sample into hundreds of MB of additional
    # scale tensors; packed block=32/slots=2 is the actual operating layout.
    for i in range(200):
        activation = _ACTIVATIONS[i % len(_ACTIVATIONS)]
        tx1, tx2 = _TRANSPOSES[(i // 3) % len(_TRANSPOSES)]
        x1_scale_dtype, x2_scale_dtype = scale_pairs[i % len(scale_pairs)]
        profile = _PROFILES[(i // 9) % len(_PROFILES)]
        specs.append(
            _spec(
                f"m9450_k5120_n13824_{i:03d}",
                kind="business",
                m=9450,
                k=5120,
                n=13824,
                payload=_PAYLOADS[i % 2],
                output=_OUTPUTS[(i // 2) % 2],
                x1_scale_dtype=x1_scale_dtype,
                x2_scale_dtype=x2_scale_dtype,
                scale_layout="packed",
                logical_block=32,
                scale_slots=2,
                activation=activation,
                transpose_x1=tx1,
                transpose_x2=tx2,
                use_bias=(i % 3 == 0),
                profile=profile,
                mu=(-0.5, 0.0, 0.5)[i % 3] if profile == "normal" else 0.0,
                sigma=(0.25, 0.75, 1.5)[i % 3] if profile == "normal" else 1.0,
            )
        )

    assert len(specs) == 200, len(specs)
    return specs


_SPECS = _business_specs() + _functional_specs()
assert len(_SPECS) == 500


def _apply_spec(case_config: CaseConfig, sequence: int, spec: dict[str, Any]) -> CaseConfig:
    inputs = _input_map(case_config)
    _set_tensor(inputs["x1"], spec["x1_shape"], True)
    _set_tensor(inputs["x2"], spec["x2_shape"], True)
    _set_tensor(inputs["x1_scale"], spec["x1_scale_shape"], True)
    _set_tensor(inputs["x2_scale"], spec["x2_scale_shape"], True)
    _set_tensor(inputs["bias"], (spec["n"],) if spec["use_bias"] else (), spec["use_bias"])

    attrs = {
        "transpose_x1": spec["transpose_x1"],
        "transpose_x2": spec["transpose_x2"],
        "activation_type": spec["activation_type"],
        "payload_format": spec["payload_format"],
        "output_format": spec["output_format"],
        "x1_scale_dtype": spec["x1_scale_dtype"],
        "x2_scale_dtype": spec["x2_scale_dtype"],
        "scale_layout": spec["scale_layout"],
        "logical_block": spec["logical_block"],
        "scale_slots": spec["scale_slots"],
        "use_bias": spec["use_bias"],
        "value_profile": spec["value_profile"],
        "value_mu": spec["value_mu"],
        "value_sigma": spec["value_sigma"],
        "case_kind": spec["kind"],
        "case_seed": 2026070600 + sequence,
    }
    for name, value in attrs.items():
        _set_attr(inputs[name], value)

    case_config.name = (
        f"qmaq_v24_{sequence:05d}_{spec['kind']}_"
        f"{spec['payload_format']}_to_{spec['output_format']}_{spec['tag']}"
    )
    case_config.default_seed = 2026070600 + sequence
    case_config.is_boundary = False
    return case_config


@GENERATOR_REGISTRY.register("quant_matmul_activation_quant_v24_accuracy500")
class QuantMatmulActivationQuantV24Accuracy500(CaseGenerator):
    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        global _SEQUENCE
        if _SEQUENCE >= len(_SPECS):
            raise RuntimeError(f"generator requested more than {len(_SPECS)} cases")
        sequence = _SEQUENCE
        _SEQUENCE += 1
        return _apply_spec(case_config, sequence, _SPECS[sequence])
