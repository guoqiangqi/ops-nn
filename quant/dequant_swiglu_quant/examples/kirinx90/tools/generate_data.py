#!/usr/bin/env python3
"""Generate a deterministic DequantSwigluQuant dynamic-quant fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


ROWS = 96
HALF_WIDTH = 1536
FULL_WIDTH = HALF_WIDTH * 2
X_NAME = "int32_input_x_dequant_swiglu_quant.bin"
WEIGHT_SCALE_NAME = "float32_input_weight_scale_dequant_swiglu_quant.bin"
ACTIVATION_SCALE_NAME = "float32_input_activation_scale_dequant_swiglu_quant.bin"
QUANT_SCALE_NAME = "float32_input_quant_scale_dequant_swiglu_quant.bin"
Y_NAME = "int8_y_golden_dequant_swiglu_quant.bin"
SCALE_NAME = "float32_scale_golden_dequant_swiglu_quant.bin"


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def pack(code: str, values: list[float | int]) -> bytes:
    return struct.pack(f"<{len(values)}{code}", *values)


def record(
    name: str,
    payload: bytes,
    dtype: str,
    shape: list[int],
    *,
    verification: dict | None = None,
) -> dict:
    item = {
        "path": name,
        "dtype": dtype,
        "shape": shape,
        "format": "ND",
        "byte_order": "little",
        "size": len(payload),
        "sha256": digest(payload),
    }
    if verification is not None:
        item["verification"] = verification
    return item


def calculate_constant() -> tuple[list[int], list[float]]:
    activated = 1.0 / (1.0 + math.exp(-1.0))
    fused = activated * 1.0
    scale = abs(fused) / 127.0
    quantized = min(127, max(-128, int(round(fused / scale))))
    return [quantized] * (ROWS * HALF_WIDTH), [scale] * ROWS


def generate(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=False)
    y, scales = calculate_constant()
    payloads = {
        X_NAME: pack("i", [1] * (ROWS * FULL_WIDTH)),
        WEIGHT_SCALE_NAME: pack("f", [1.0] * FULL_WIDTH),
        ACTIVATION_SCALE_NAME: pack("f", [1.0] * ROWS),
        QUANT_SCALE_NAME: pack("f", [1.0] * HALF_WIDTH),
        Y_NAME: pack("b", y),
        SCALE_NAME: pack("f", scales),
    }
    for name, payload in payloads.items():
        (output_dir / name).write_bytes(payload)

    exact = {
        "mode": "exact",
        "dtype": "bytes",
        "rtol": 0.0,
        "atol": 0.0,
        "nan_equal": False,
    }
    float32 = {
        "mode": "allclose",
        "dtype": "float32",
        "rtol": 1e-4,
        "atol": 1e-4,
        "nan_equal": False,
    }
    metadata = {
        "schema_version": 1,
        "operator": "DequantSwigluQuant",
        "fixture": {
            "x_shape": [ROWS, FULL_WIDTH],
            "weight_scale_shape": [1, FULL_WIDTH],
            "activation_scale_shape": [ROWS, 1],
            "quant_scale_shape": [1, HALF_WIDTH],
            "output_shapes": [[ROWS, HALF_WIDTH], [ROWS]],
            "activate_left": False,
            "activate_dim": -1,
            "swiglu_mode": 0,
            "quant_mode": "dynamic",
            "round_mode": "rint",
            "dst_type": "int8",
        },
        "input0": record(
            X_NAME, payloads[X_NAME], "int32", [ROWS, FULL_WIDTH]
        ),
        "input1": record(
            WEIGHT_SCALE_NAME,
            payloads[WEIGHT_SCALE_NAME],
            "float32",
            [1, FULL_WIDTH],
        ),
        "input2": record(
            ACTIVATION_SCALE_NAME,
            payloads[ACTIVATION_SCALE_NAME],
            "float32",
            [ROWS, 1],
        ),
        "input3": record(
            QUANT_SCALE_NAME,
            payloads[QUANT_SCALE_NAME],
            "float32",
            [1, HALF_WIDTH],
        ),
        "golden0": record(
            Y_NAME,
            payloads[Y_NAME],
            "int8",
            [ROWS, HALF_WIDTH],
            verification=exact,
        ),
        "golden1": record(
            SCALE_NAME,
            payloads[SCALE_NAME],
            "float32",
            [ROWS],
            verification=float32,
        ),
        "generation": {
            "method": "independent-python-dequant-swiglu-dynamic-quant",
            "fixture_policy": (
                "unit inputs and scales make every quantized output exactly 127"
            ),
        },
        "provenance": {
            "repository": "https://gitcode.com/cann/ops-nn.git",
            "ref": "v9.0.0",
            "commit": "0413e303e6cd1986b592c3e039f2579ac0f10b62",
            "contract_source": (
                "quant/dequant_swiglu_quant/tests/ut/op_host/"
                "test_dequant_swiglu_quant_tiling.cpp:"
                "dequant_swiglu_quant_tiling_30013"
            ),
            "formula_source": (
                "quant/dequant_swiglu_quant/op_kernel/"
                "dequant_swiglu_quant_dynamic_base.hpp"
            ),
            "precision_source": (
                "project-approved exact int8 and float32 "
                "rtol=atol=0.0001"
            ),
        },
    }
    (output_dir / "data_manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    print(json.dumps(generate(arguments.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
