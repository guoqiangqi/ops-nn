"""ATK executor for the v25 500-case all-three-path precision suite.

This file uses the current local golden_core.py as the sole CPU reference.
All 500 finite, valid cases traverse the same three routes:
CPU golden -> decomposed NPU reference -> fused NPU operator.
No contract tests, raw physical NZ tests, or invalid attributes appear in this suite.

Input cases are logically ND. x2 is converted to WeightNZ only inside the NPU
native/fused invocation because torch_npu requires that execution format.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from atk.common.log import Logger
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


LOGGER = Logger().get_logger()

E4M3 = torch.float8_e4m3fn
E5M2 = getattr(torch, "float8_e5m2", None)
E8M0 = torch.float8_e8m0fnu
FP32 = torch.float32
BF16 = torch.bfloat16
UINT8 = torch.uint8
WEIGHT_NZ_FORMAT = 29


def _load_golden():
    path = Path(__file__).resolve().with_name("golden_core.py")
    if not path.is_file():
        raise FileNotFoundError(f"missing authoritative golden_core.py: {path}")
    spec = importlib.util.spec_from_file_location("qmaq_golden_core_v25", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.quant_matmul_activation_quant_golden


CPU_GOLDEN = _load_golden()


def _scalar(value: Any) -> Any:
    if isinstance(value, torch.Tensor) and value.dim() == 0:
        return value.item()
    return value


def _shape(value: torch.Tensor) -> tuple[int, ...]:
    return tuple(int(item) for item in value.shape)


def _payload_dtype(name: str) -> torch.dtype:
    if name == "e4m3":
        return E4M3
    if name == "e5m2" and E5M2 is not None:
        return E5M2
    raise RuntimeError(f"unsupported/unavailable payload format: {name!r}")


def _scale_dtype(name: str) -> torch.dtype:
    mapping = {"e8m0": E8M0, "bf16": BF16, "fp32": FP32}
    try:
        return mapping[name]
    except KeyError as exc:
        raise ValueError(f"unsupported scale dtype {name!r}") from exc


def _to_npu(value: torch.Tensor | None) -> torch.Tensor | None:
    if value is None or value.device.type == "npu":
        return value
    return value.npu()


def _to_weight_nz_x2(x2: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    import torch_npu

    return torch_npu.npu_format_cast(
        _to_npu(x2),
        WEIGHT_NZ_FORMAT,
        customize_dtype=dtype,
        input_dtype=dtype,
    )


def _read_attrs(input_data: InputDataset) -> dict[str, Any]:
    kwargs = input_data.kwargs
    attrs = {
        "transpose_x1": bool(_scalar(kwargs["transpose_x1"])),
        "transpose_x2": bool(_scalar(kwargs["transpose_x2"])),
        "activation_type": str(_scalar(kwargs["activation_type"])),
        "payload_format": str(_scalar(kwargs["payload_format"])),
        "output_format": str(_scalar(kwargs["output_format"])),
        "x1_scale_dtype": str(_scalar(kwargs["x1_scale_dtype"])),
        "x2_scale_dtype": str(_scalar(kwargs["x2_scale_dtype"])),
        "scale_layout": str(_scalar(kwargs["scale_layout"])),
        "logical_block": int(_scalar(kwargs["logical_block"])),
        "scale_slots": int(_scalar(kwargs["scale_slots"])),
        "use_bias": bool(_scalar(kwargs["use_bias"])),
        "value_profile": str(_scalar(kwargs["value_profile"])),
        "value_mu": float(_scalar(kwargs["value_mu"])),
        "value_sigma": float(_scalar(kwargs["value_sigma"])),
        "case_kind": str(_scalar(kwargs["case_kind"])),
        "case_seed": int(_scalar(kwargs["case_seed"])),
    }
    if attrs["case_kind"] not in {"functional", "business"}:
        raise ValueError(f"unexpected case_kind={attrs['case_kind']!r}")
    return attrs


def _logical_layout(
    input_data: InputDataset, attrs: dict[str, Any]
) -> tuple[tuple[int, ...], int, int, int]:
    x1_shape = _shape(input_data.kwargs["x1"])
    x2_shape = _shape(input_data.kwargs["x2"])
    if not (2 <= len(x1_shape) <= 6 and 2 <= len(x2_shape) <= 6):
        raise ValueError(f"x1/x2 stored rank must be in [2,6], got {x1_shape}/{x2_shape}")
    if x1_shape[:-2] != x2_shape[:-2]:
        raise ValueError("stored x1/x2 batch shapes must match")

    batch_shape = x1_shape[:-2]
    m, k = (x1_shape[-1], x1_shape[-2]) if attrs["transpose_x1"] else x1_shape[-2:]
    k2, n = (x2_shape[-1], x2_shape[-2]) if attrs["transpose_x2"] else x2_shape[-2:]
    if min(m, k, k2, n) <= 0 or k != k2:
        raise ValueError(
            f"invalid logical layout: batch={batch_shape}, M/K/N={m}/{k}/{n}, K2={k2}"
        )
    if k % 64 != 0 or n % 64 != 0:
        raise ValueError("this valid precision suite requires K/N divisible by 64")
    if attrs["activation_type"] == "swiglu" and n % 128 != 0:
        raise ValueError("swiglu requires pre-activation N divisible by 128")
    return batch_shape, int(m), int(k), int(n)


def _expected_scale_shapes(
    batch_shape: tuple[int, ...],
    m: int,
    k: int,
    n: int,
    attrs: dict[str, Any],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if attrs["scale_layout"] == "dense":
        if attrs["logical_block"] != 1 or attrs["scale_slots"] != 1:
            raise ValueError("dense layout requires logical_block=1, scale_slots=1")
        return batch_shape + (m, k), batch_shape + (k, n)

    if attrs["scale_layout"] != "packed":
        raise ValueError(f"unsupported scale_layout={attrs['scale_layout']!r}")
    block = attrs["logical_block"]
    slots = attrs["scale_slots"]
    if block <= 0 or slots <= 0 or k % (block * slots) != 0:
        raise ValueError("invalid packed scale layout")
    groups = k // (block * slots)
    return batch_shape + (m, groups, slots), batch_shape + (groups, n, slots)


def _generator(seed: int, offset: int) -> torch.Generator:
    result = torch.Generator(device="cpu")
    result.manual_seed(int(seed) + int(offset))
    return result


def _make_payload_values(
    shape: tuple[int, ...],
    attrs: dict[str, Any],
    offset: int,
) -> torch.Tensor:
    profile = attrs["value_profile"]
    generator = _generator(attrs["case_seed"], offset)
    if profile == "uniform":
        values = torch.empty(shape, dtype=FP32).uniform_(-2.0, 2.0, generator=generator)
    elif profile == "normal":
        values = torch.empty(shape, dtype=FP32).normal_(
            mean=attrs["value_mu"],
            std=max(attrs["value_sigma"], 1e-6),
            generator=generator,
        )
    elif profile == "near_zero":
        values = torch.empty(shape, dtype=FP32).uniform_(-1.0e-3, 1.0e-3, generator=generator)
    elif profile == "outlier":
        values = torch.empty(shape, dtype=FP32).uniform_(-1.0, 1.0, generator=generator)
        flat = values.reshape(-1)
        if flat.numel():
            flat[::1009] *= 32.0
    else:
        raise ValueError(f"unsupported value profile {profile!r}")
    return values


def _make_scale_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    seed: int,
    offset: int,
) -> torch.Tensor:
    """Finite positive scales. E8M0 receives exact powers of two."""
    generator = _generator(seed, offset)
    exponent = torch.empty(shape, dtype=FP32).uniform_(-3.0, 3.0, generator=generator)
    if dtype == E8M0:
        return torch.exp2(torch.round(exponent)).to(E8M0)

    # Include non-power-of-two values for FP32/BF16 scale paths.
    mantissa = torch.empty(shape, dtype=FP32).uniform_(0.75, 1.5, generator=generator)
    values = torch.exp2(exponent) * mantissa
    return values.to(dtype)


def _materialize(
    input_data: InputDataset,
    attrs: dict[str, Any],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    tuple[int, ...],
    int,
    int,
    int,
]:
    batch_shape, m, k, n = _logical_layout(input_data, attrs)
    x1_shape = _shape(input_data.kwargs["x1"])
    x2_shape = _shape(input_data.kwargs["x2"])
    expected_x1_scale, expected_x2_scale = _expected_scale_shapes(
        batch_shape, m, k, n, attrs
    )
    got_x1_scale = _shape(input_data.kwargs["x1_scale"])
    got_x2_scale = _shape(input_data.kwargs["x2_scale"])
    if got_x1_scale != expected_x1_scale or got_x2_scale != expected_x2_scale:
        raise ValueError(
            "case scale-shape mismatch: "
            f"got x1/x2={got_x1_scale}/{got_x2_scale}, "
            f"expected={expected_x1_scale}/{expected_x2_scale}"
        )

    payload_dtype = _payload_dtype(attrs["payload_format"])
    x1 = _make_payload_values(x1_shape, attrs, 11).to(payload_dtype)
    x2 = _make_payload_values(x2_shape, attrs, 29).to(payload_dtype)
    x1_scale = _make_scale_tensor(
        expected_x1_scale,
        _scale_dtype(attrs["x1_scale_dtype"]),
        seed=attrs["case_seed"],
        offset=43,
    )
    x2_scale = _make_scale_tensor(
        expected_x2_scale,
        _scale_dtype(attrs["x2_scale_dtype"]),
        seed=attrs["case_seed"],
        offset=61,
    )

    bias = None
    if attrs["use_bias"]:
        bias = torch.empty((n,), dtype=FP32).uniform_(
            -0.5, 0.5, generator=_generator(attrs["case_seed"], 79)
        )
    return x1, x2, bias, x1_scale, x2_scale, batch_shape, m, k, n


def _output_dtype(attrs: dict[str, Any]) -> torch.dtype:
    return _payload_dtype(attrs["output_format"])


def _activation_cpu_contract(x: torch.Tensor, activation: str) -> torch.Tensor:
    # This mirrors golden_core: FP32 activation, then BF16 cast.
    if activation == "gelu_tanh":
        coefficient = math.sqrt(2.0 / math.pi)
        result = 0.5 * x * (
            1.0 + torch.tanh(coefficient * (x + 0.044715 * x.pow(3)))
        )
    elif activation == "gelu_erf":
        result = 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))
    elif activation == "swiglu":
        gate, up = x.chunk(2, dim=-1)
        result = gate * torch.sigmoid(gate) * up
    else:
        raise ValueError(f"unsupported activation={activation!r}")
    return result.to(BF16)


def _npu_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    import torch_npu

    # Keep the operation order consistent with golden_core: activation in FP32,
    # then one BF16 cast immediately before dynamic MX quantization.
    if activation == "gelu_tanh":
        result = torch_npu.npu_gelu(x, approximate="tanh")
    elif activation == "gelu_erf":
        result = F.gelu(x, approximate="none")
    elif activation == "swiglu":
        gate, up = x.chunk(2, dim=-1)
        result = gate * torch.sigmoid(gate) * up
    else:
        raise ValueError(f"unsupported activation={activation!r}")
    return result.to(BF16)


def _cpu_reference(x1, x2, bias, x1_scale, x2_scale, attrs):
    return CPU_GOLDEN(
        x1,
        x2,
        x2_scale,
        x1_scale=x1_scale,
        bias=bias,
        output_dtype=_output_dtype(attrs),
        group_sizes=[1, 1, attrs["logical_block"]],
        activation_type=attrs["activation_type"],
        quant_mode="mx",
        round_mode="rint",
        scale_alg=0,
        dst_type_max=0.0,
        transpose_x1=attrs["transpose_x1"],
        transpose_x2=attrs["transpose_x2"],
        x1_format="ND",
        x2_format="ND",
    )


def _npu_reference(x1, x2, bias, x1_scale, x2_scale, attrs):
    import torch_npu

    payload_dtype = x1.dtype
    x1_npu = _to_npu(x1)
    x2_nz = _to_weight_nz_x2(x2, payload_dtype)
    x1_scale_npu = _to_npu(x1_scale)
    x2_scale_npu = _to_npu(x2_scale)
    bias_npu = _to_npu(bias)
    torch.npu.synchronize()

    matmul = torch_npu.npu_quant_matmul(
        x1_npu,
        x2_nz,
        x2_scale_npu,
        pertoken_scale=x1_scale_npu,
        bias=bias_npu,
        output_dtype=FP32,
        x2_dtype=payload_dtype,
        scale_dtype=x2_scale.dtype,
        pertoken_scale_dtype=x1_scale.dtype,
        group_sizes=[1, 1, attrs["logical_block"]],
        transpose_x1=attrs["transpose_x1"],
        transpose_x2=attrs["transpose_x2"],
    )
    torch.npu.synchronize()
    activated = _npu_activation(matmul, attrs["activation_type"])
    torch.npu.synchronize()
    y, y_scale = torch_npu.npu_dynamic_mx_quant(
        activated,
        dst_type=_output_dtype(attrs),
    )
    torch.npu.synchronize()
    return y, y_scale


def _fused(x1, x2, bias, x1_scale, x2_scale, attrs):
    import torch_npu

    payload_dtype = x1.dtype
    x1_npu = _to_npu(x1)
    x2_nz = _to_weight_nz_x2(x2, payload_dtype)
    x1_scale_npu = _to_npu(x1_scale)
    x2_scale_npu = _to_npu(x2_scale)
    bias_npu = _to_npu(bias)
    torch.npu.synchronize()

    y, y_scale = torch_npu.npu_quant_matmul_activation_quant(
        x1_npu,
        x2_nz,
        x2_scale_npu,
        x1scale=x1_scale_npu,
        bias=bias_npu,
        output_dtype=_output_dtype(attrs),
        x1_dtype=payload_dtype,
        x2_dtype=payload_dtype,
        x1scale_dtype=x1_scale.dtype,
        x2scale_dtype=x2_scale.dtype,
        group_sizes=[1, 1, attrs["logical_block"]],
        activation_type=attrs["activation_type"],
        quant_mode="mx",
        round_mode="rint",
        scale_alg=0,
        dst_type_max=0.0,
        transpose_x1=attrs["transpose_x1"],
        transpose_x2=attrs["transpose_x2"],
    )
    torch.npu.synchronize()
    return y, y_scale


def _finish(
    y: torch.Tensor,
    y_scale: torch.Tensor,
    *,
    batch_shape: tuple[int, ...],
    m: int,
    n: int,
    attrs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    output_n = n // 2 if attrs["activation_type"] == "swiglu" else n
    expected_y = batch_shape + (m, output_n)
    expected_scale = batch_shape + (m, output_n // 64, 2)
    if _shape(y) != expected_y:
        raise RuntimeError(f"unexpected y shape: got {_shape(y)}, expected {expected_y}")
    if _shape(y_scale) != expected_scale:
        raise RuntimeError(
            f"unexpected y_scale shape: got {_shape(y_scale)}, expected {expected_scale}"
        )
    if y.dtype != _output_dtype(attrs) or y_scale.dtype != E8M0:
        raise RuntimeError(
            f"unexpected output dtypes: y={y.dtype}, y_scale={y_scale.dtype}"
        )
    return y.detach().contiguous().view(UINT8).cpu(), y_scale.detach().contiguous().view(UINT8).cpu()


def _log_case(case_id: int, route: str, attrs: dict[str, Any], x1, x2, x1_scale, x2_scale) -> None:
    LOGGER.info(
        "case=%s route=%s kind=%s payload=%s output=%s scale=%s/%s "
        "layout=%s block=%s slots=%s act=%s tx=%s/%s bias=%s "
        "x1=%s x2=%s s1=%s s2=%s",
        case_id,
        route,
        attrs["case_kind"],
        attrs["payload_format"],
        attrs["output_format"],
        attrs["x1_scale_dtype"],
        attrs["x2_scale_dtype"],
        attrs["scale_layout"],
        attrs["logical_block"],
        attrs["scale_slots"],
        attrs["activation_type"],
        attrs["transpose_x1"],
        attrs["transpose_x2"],
        attrs["use_bias"],
        _shape(x1),
        _shape(x2),
        _shape(x1_scale),
        _shape(x2_scale),
    )


@register("execute_quant_matmul_activation_quant_v25")
class QuantMatmulActivationQuantV25Api(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        del with_output
        attrs = _read_attrs(input_data)
        case_id = int(self.task_result.case_config.id)
        backend = str(self.device).lower()
        node = str(self.name).lower()
        route = f"{backend}/{node}"

        values = _materialize(input_data, attrs)
        x1, x2, bias, x1_scale, x2_scale, batch_shape, m, _k, n = values
        _log_case(case_id, route, attrs, x1, x2, x1_scale, x2_scale)

        if backend == "cpu" and node == "cpu_golden":
            # All 500 valid cases, including the 200 exact business-shape
            # samples, traverse the authoritative CPU golden route.
            y, y_scale = _cpu_reference(x1, x2, bias, x1_scale, x2_scale, attrs)
        elif backend == "npu" and node == "npu_golden":
            y, y_scale = _npu_reference(x1, x2, bias, x1_scale, x2_scale, attrs)
        elif backend == "npu" and node == "kernel":
            y, y_scale = _fused(x1, x2, bias, x1_scale, x2_scale, attrs)
        else:
            raise RuntimeError(
                f"unsupported route backend={backend!r}, node={node!r}, "
                f"kind={attrs['case_kind']!r}"
            )

        return _finish(
            y,
            y_scale,
            batch_shape=batch_shape,
            m=m,
            n=n,
            attrs=attrs,
        )
