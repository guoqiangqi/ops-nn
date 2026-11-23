#!/usr/bin/env python3
"""Independently verify FakeQuantAffineCachemask fixture goldens."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct


ELEMENTS = 32
QUANT_MIN = -200
QUANT_MAX = 200
X_NAME = "float32_input_x_fake_quant_affine_cachemask.bin"
SCALE_NAME = "float32_input_scale_fake_quant_affine_cachemask.bin"
ZERO_POINT_NAME = "int32_input_zero_point_fake_quant_affine_cachemask.bin"
Y_GOLDEN_NAME = "float32_y_golden_fake_quant_affine_cachemask.bin"
MASK_GOLDEN_NAME = "bool_mask_golden_fake_quant_affine_cachemask.bin"


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def unpack(payload: bytes, fmt: str, count: int, label: str) -> list:
    item_size = struct.calcsize(fmt)
    if len(payload) != count * item_size:
        raise ValueError(f"{label} must be {count * item_size} bytes")
    return [value[0] for value in struct.iter_unpack(f"<{fmt}", payload)]


def verify(data_dir: Path) -> dict:
    input_paths = [data_dir / X_NAME, data_dir / SCALE_NAME, data_dir / ZERO_POINT_NAME]
    golden_paths = [data_dir / Y_GOLDEN_NAME, data_dir / MASK_GOLDEN_NAME]
    input_payloads = [path.read_bytes() for path in input_paths]
    golden_payloads = [path.read_bytes() for path in golden_paths]
    x = unpack(input_payloads[0], "f", ELEMENTS, "x")
    scale = unpack(input_payloads[1], "f", ELEMENTS, "scale")
    zero_point = unpack(input_payloads[2], "i", ELEMENTS, "zero_point")
    expected_y = []
    expected_mask = []
    for value, factor, zero in zip(x, scale, zero_point):
        qval = round(value / factor) + zero
        expected_y.append((max(QUANT_MIN, min(QUANT_MAX, qval)) - zero) * factor)
        expected_mask.append(QUANT_MIN <= qval <= QUANT_MAX)
    expected_payloads = [
        struct.pack(f"<{ELEMENTS}f", *expected_y),
        bytes(expected_mask),
    ]
    if golden_payloads != expected_payloads:
        raise ValueError("goldens do not match the official fake-quant formula")
    return {
        "schema_version": 1,
        "status": "PASS",
        "input_sha256s": [sha256(payload) for payload in input_payloads],
        "golden_sha256s": [sha256(payload) for payload in golden_payloads],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    arguments = parser.parse_args()
    try:
        result = verify(arguments.data_dir)
    except Exception as error:
        if arguments.json:
            print(json.dumps({"schema_version": 1, "status": "FAIL", "error": str(error)}))
        raise SystemExit(str(error))
    print(json.dumps(result, indent=2 if arguments.json else None))


if __name__ == "__main__":
    main()
