#!/usr/bin/env python3
"""Independently verify GroupQuant fixture goldens without writing files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct


X_NAME = "float32_input_x_group_quant.bin"
SCALE_NAME = "float32_input_scale_group_quant.bin"
GROUP_INDEX_NAME = "int32_input_group_index_group_quant.bin"
OFFSET_NAME = "float32_input_offset_group_quant.bin"
GOLDEN_NAME = "int8_golden_group_quant.bin"


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def unpack(payload: bytes, fmt: str, count: int, label: str) -> list:
    item_size = struct.calcsize(fmt)
    if len(payload) != count * item_size:
        raise ValueError(f"{label} must be {count * item_size} bytes")
    return [value[0] for value in struct.iter_unpack(f"<{fmt}", payload)]


def verify(data_dir: Path) -> dict:
    input_paths = [
        data_dir / X_NAME,
        data_dir / SCALE_NAME,
        data_dir / GROUP_INDEX_NAME,
        data_dir / OFFSET_NAME,
    ]
    golden_path = data_dir / GOLDEN_NAME
    input_payloads = [path.read_bytes() for path in input_paths]
    golden_payload = golden_path.read_bytes()
    x = unpack(input_payloads[0], "f", 24, "x")
    scale = unpack(input_payloads[1], "f", 16, "scale")
    group_index = unpack(input_payloads[2], "i", 4, "group_index")
    offset = unpack(input_payloads[3], "f", 1, "offset")[0]
    if group_index != sorted(group_index) or group_index[-1] != 6:
        raise ValueError("group_index must be non-decreasing and end at x.shape[0]")
    expected = []
    group = 0
    for row in range(6):
        while row >= group_index[group]:
            group += 1
        for column in range(4):
            quantized = round(x[row * 4 + column] * scale[group * 4 + column] + offset)
            expected.append(max(-128, min(127, quantized)))
    expected_payload = struct.pack("<24b", *expected)
    if golden_payload != expected_payload:
        raise ValueError("golden does not match the official grouped quant formula")
    return {
        "schema_version": 1,
        "status": "PASS",
        "input_sha256s": [sha256(payload) for payload in input_payloads],
        "golden_sha256s": [sha256(golden_payload)],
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
