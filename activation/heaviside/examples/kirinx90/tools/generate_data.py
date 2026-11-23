#!/usr/bin/env python3
"""Generate and verify a deterministic Heaviside float32 fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct


SHAPE = [2, 4]
ELEMENT_COUNT = 8
INPUT_VALUES = [-2.0, -1.0, 0.0, 0.0, 0.5, 1.0, 2.0, -0.25]
VALUES_VALUES = [10.0, 20.0, 0.25, -3.0, 50.0, 60.0, 70.0, 80.0]
INPUT_NAME = "float32_input_heaviside.bin"
VALUES_NAME = "float32_values_heaviside.bin"
GOLDEN_NAME = "float32_golden_heaviside.bin"
OUTPUT_NAME = "float32_output_heaviside.bin"
MANIFEST_NAME = "data_manifest.json"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def pack_float32(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def unpack_float32(payload: bytes, label: str) -> list[float]:
    expected_size = ELEMENT_COUNT * 4
    if len(payload) != expected_size:
        raise ValueError(
            f"{label} must contain {ELEMENT_COUNT} float32 values "
            f"({expected_size} bytes), got {len(payload)} bytes"
        )
    return [item[0] for item in struct.iter_unpack("<f", payload)]


def heaviside(inputs: list[float], values: list[float]) -> list[float]:
    if len(inputs) != ELEMENT_COUNT or len(values) != ELEMENT_COUNT:
        raise ValueError("Heaviside fixture requires exactly 8 values per input")
    return [
        0.0 if item < 0.0 else replacement if item == 0.0 else 1.0
        for item, replacement in zip(inputs, values)
    ]


def file_record(path: str, payload: bytes) -> dict:
    return {
        "path": path,
        "dtype": "float32",
        "shape": SHAPE,
        "format": "ND",
        "byte_order": "little",
        "size": len(payload),
        "sha256": sha256_bytes(payload),
    }


def generate(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    input_payload = pack_float32(INPUT_VALUES)
    values_payload = pack_float32(VALUES_VALUES)
    stored_input = unpack_float32(input_payload, "input")
    stored_values = unpack_float32(values_payload, "values")
    golden_payload = pack_float32(heaviside(stored_input, stored_values))

    (output_dir / INPUT_NAME).write_bytes(input_payload)
    (output_dir / VALUES_NAME).write_bytes(values_payload)
    (output_dir / GOLDEN_NAME).write_bytes(golden_payload)

    metadata = {
        "schema_version": 1,
        "operator": "Heaviside",
        "fixture": {
            "shape": SHAPE,
            "dtype": "float32",
            "format": "ND",
            "input_values": INPUT_VALUES,
            "values_values": VALUES_VALUES,
        },
        "input": file_record(INPUT_NAME, input_payload),
        "values": file_record(VALUES_NAME, values_payload),
        "golden": {
            **file_record(GOLDEN_NAME, golden_payload),
            "comparison": {"method": "byte-exact"},
        },
        "generation": {
            "method": "official-piecewise-formula",
            "formula": "0 if input < 0, values if input == 0, otherwise 1",
        },
        "provenance": {
            "repository": "https://gitcode.com/cann/ops-nn.git",
            "ref": "v9.0.0",
            "commit": "0413e303e6cd1986b592c3e039f2579ac0f10b62",
            "contract_source": (
                "activation/heaviside/tests/ut/op_host/"
                "test_heaviside_tiling.cpp:HeavisideTilingData_01"
            ),
            "formula_source": "activation/heaviside/README.md",
        },
    }
    (output_dir / MANIFEST_NAME).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def verify_output(
    input_path: Path,
    values_path: Path,
    golden_path: Path,
    output_path: Path,
) -> dict:
    inputs = unpack_float32(input_path.read_bytes(), "input")
    values = unpack_float32(values_path.read_bytes(), "values")
    expected_payload = pack_float32(heaviside(inputs, values))
    if golden_path.read_bytes() != expected_payload:
        raise ValueError("golden does not match independent Heaviside recomputation")
    if output_path.read_bytes() != expected_payload:
        raise ValueError(
            "output does not match independent Heaviside byte-exact oracle"
        )
    return {
        "element_count": ELEMENT_COUNT,
        "comparison": {"method": "byte-exact"},
        "input_sha256": sha256_bytes(input_path.read_bytes()),
        "values_sha256": sha256_bytes(values_path.read_bytes()),
        "golden_sha256": sha256_bytes(golden_path.read_bytes()),
        "output_sha256": sha256_bytes(output_path.read_bytes()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(generate(arguments.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
