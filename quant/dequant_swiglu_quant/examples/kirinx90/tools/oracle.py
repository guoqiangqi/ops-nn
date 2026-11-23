#!/usr/bin/env python3
"""Independently verify the DequantSwigluQuant fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


ROWS = 96
HALF_WIDTH = 1536
FULL_WIDTH = 3072
INPUTS = [
    ("int32_input_x_dequant_swiglu_quant.bin", "i", ROWS * FULL_WIDTH),
    ("float32_input_weight_scale_dequant_swiglu_quant.bin", "f", FULL_WIDTH),
    ("float32_input_activation_scale_dequant_swiglu_quant.bin", "f", ROWS),
    ("float32_input_quant_scale_dequant_swiglu_quant.bin", "f", HALF_WIDTH),
]
GOLDENS = [
    "int8_y_golden_dequant_swiglu_quant.bin",
    "float32_scale_golden_dequant_swiglu_quant.bin",
]


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def unpack(payload: bytes, code: str, count: int, name: str) -> list:
    if len(payload) != count * struct.calcsize(code):
        raise ValueError(f"{name} has the wrong size")
    return [item[0] for item in struct.iter_unpack(f"<{code}", payload)]


def compute(values: list[list]) -> list[bytes]:
    x, weight_scale, activation_scale, quant_scale = values
    quantized: list[int] = []
    output_scales: list[float] = []
    for row in range(ROWS):
        row_offset = row * FULL_WIDTH
        fused: list[float] = []
        for column in range(HALF_WIDTH):
            linear = (
                float(x[row_offset + column])
                * float(weight_scale[column])
                * float(activation_scale[row])
            )
            activated_input = (
                float(x[row_offset + HALF_WIDTH + column])
                * float(weight_scale[HALF_WIDTH + column])
                * float(activation_scale[row])
            )
            swish = activated_input / (1.0 + math.exp(-activated_input))
            fused.append(linear * swish * float(quant_scale[column]))
        scale = max(abs(value) for value in fused) / 127.0
        if scale == 0.0 or not math.isfinite(scale):
            raise ValueError("invalid dynamic quantization scale")
        output_scales.append(scale)
        quantized.extend(
            min(127, max(-128, int(round(value / scale)))) for value in fused
        )
    return [
        struct.pack(f"<{len(quantized)}b", *quantized),
        struct.pack(f"<{ROWS}f", *output_scales),
    ]


def verify(data_dir: Path) -> dict:
    payloads = [(data_dir / name).read_bytes() for name, _, _ in INPUTS]
    values = [
        unpack(payload, code, count, name)
        for payload, (name, code, count) in zip(payloads, INPUTS)
    ]
    actual = [(data_dir / name).read_bytes() for name in GOLDENS]
    expected = compute(values)
    mismatches = [
        name
        for name, observed, wanted in zip(GOLDENS, actual, expected)
        if observed != wanted
    ]
    if mismatches:
        raise ValueError("golden mismatch: " + ", ".join(mismatches))
    return {
        "schema_version": 1,
        "status": "PASS",
        "input_sha256s": [digest(payload) for payload in payloads],
        "golden_sha256s": [digest(payload) for payload in actual],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--json", action="store_true", required=True)
    arguments = parser.parse_args()
    try:
        result = verify(arguments.data_dir)
    except Exception as error:
        print(json.dumps({"schema_version": 1, "status": "FAIL", "error": str(error)}))
        raise SystemExit(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
