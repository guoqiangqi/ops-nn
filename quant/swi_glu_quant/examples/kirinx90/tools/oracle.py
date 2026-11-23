#!/usr/bin/env python3
"""Independently verify the SwiGluQuant dynamic int8 fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


ROWS = 3
HALF_WIDTH = 16
FULL_WIDTH = 32
INPUTS = [
    ("float16_input_x_swi_glu_quant.bin", "e", ROWS * FULL_WIDTH),
    ("float32_input_smooth_scales_swi_glu_quant.bin", "f", 2 * HALF_WIDTH),
    ("float32_input_offsets_swi_glu_quant.bin", "f", 2 * HALF_WIDTH),
    ("int32_input_group_index_swi_glu_quant.bin", "i", 2),
]
Y_NAME = "int8_y_golden_swi_glu_quant.bin"
SCALE_NAME = "float32_scale_golden_swi_glu_quant.bin"


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def unpack(payload: bytes, code: str, count: int, name: str) -> list:
    if len(payload) != count * struct.calcsize(code):
        raise ValueError(f"{name} has the wrong size")
    return [item[0] for item in struct.iter_unpack(f"<{code}", payload)]


def verify(data_dir: Path) -> dict:
    payloads = [(data_dir / name).read_bytes() for name, _, _ in INPUTS]
    x, smooth, offsets, group_index = [
        unpack(payload, code, count, name)
        for payload, (name, code, count) in zip(payloads, INPUTS)
    ]
    if offsets != [0.0] * (2 * HALF_WIDTH) or group_index != [1, 3]:
        raise ValueError("optional input fixture changed")

    quantized = []
    scales = []
    for row in range(ROWS):
        group = 0 if row < group_index[0] else 1
        fused = []
        row_offset = row * FULL_WIDTH
        for column in range(HALF_WIDTH):
            left = float(x[row_offset + column])
            right = float(x[row_offset + HALF_WIDTH + column])
            swish = left / (1.0 + math.exp(-left))
            fused.append(swish * right * float(smooth[group * HALF_WIDTH + column]))
        row_max = max(abs(value) for value in fused)
        if row_max == 0.0:
            raise ValueError("zero dynamic quantization scale")
        scale = 127.0 / row_max
        scales.append(scale)
        quantized.extend(
            min(127, max(-128, int(round(value * scale)))) for value in fused
        )
    expected_y = struct.pack(f"<{len(quantized)}b", *quantized)
    expected_scale = struct.pack(f"<{ROWS}f", *scales)
    y_payload = (data_dir / Y_NAME).read_bytes()
    scale_payload = (data_dir / SCALE_NAME).read_bytes()
    if y_payload != expected_y or scale_payload != expected_scale:
        raise ValueError("golden does not match SwiGLU plus dynamic quantization")
    return {
        "schema_version": 1,
        "status": "PASS",
        "input_sha256s": [digest(payload) for payload in payloads],
        "golden_sha256s": [digest(y_payload), digest(scale_payload)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--json", action="store_true", required=True)
    args = parser.parse_args()
    try:
        result = verify(args.data_dir)
    except Exception as error:
        print(json.dumps({"schema_version": 1, "status": "FAIL", "error": str(error)}))
        raise SystemExit(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
