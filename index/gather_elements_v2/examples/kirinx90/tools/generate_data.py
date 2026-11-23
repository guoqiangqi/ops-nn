#!/usr/bin/env python3
"""Generate and verify a deterministic GatherElementsV2 float32 fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct


SHAPE = [3, 4096, 7]
BATCHES, GATHER_SIZE, WIDTH = SHAPE
ELEMENT_COUNT = BATCHES * GATHER_SIZE * WIDTH
BYTE_SIZE = ELEMENT_COUNT * 4
DIM = 1
INPUT_NAME = "float32_input_gather_elements_v2.bin"
INDEX_NAME = "int32_index_gather_elements_v2.bin"
GOLDEN_NAME = "float32_golden_gather_elements_v2.bin"
OUTPUT_NAME = "float32_output_gather_elements_v2.bin"
MANIFEST_NAME = "data_manifest.json"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def input_value(batch: int, gather_index: int, column: int) -> float:
    flat_index = (batch * GATHER_SIZE + gather_index) * WIDTH + column
    return float(flat_index)


def gather_index(batch: int, row: int, column: int) -> int:
    return (row * 37 + batch * 101 + column * 17) % GATHER_SIZE


def build_values() -> tuple[list[float], list[int], list[float]]:
    inputs = [
        input_value(batch, row, column)
        for batch in range(BATCHES)
        for row in range(GATHER_SIZE)
        for column in range(WIDTH)
    ]
    indices = [
        gather_index(batch, row, column)
        for batch in range(BATCHES)
        for row in range(GATHER_SIZE)
        for column in range(WIDTH)
    ]
    golden = [
        input_value(batch, gather_index(batch, row, column), column)
        for batch in range(BATCHES)
        for row in range(GATHER_SIZE)
        for column in range(WIDTH)
    ]
    return inputs, indices, golden


def pack_float32(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def pack_int32(values: list[int]) -> bytes:
    return struct.pack(f"<{len(values)}i", *values)


def unpack_float32(payload: bytes, label: str) -> list[float]:
    if len(payload) != BYTE_SIZE:
        raise ValueError(f"{label} must contain {BYTE_SIZE} bytes, got {len(payload)}")
    return [item[0] for item in struct.iter_unpack("<f", payload)]


def unpack_int32(payload: bytes, label: str) -> list[int]:
    if len(payload) != BYTE_SIZE:
        raise ValueError(f"{label} must contain {BYTE_SIZE} bytes, got {len(payload)}")
    return [item[0] for item in struct.iter_unpack("<i", payload)]


def file_record(path: str, payload: bytes, dtype: str) -> dict:
    return {
        "path": path,
        "dtype": dtype,
        "shape": SHAPE,
        "format": "ND",
        "byte_order": "little",
        "size": len(payload),
        "sha256": sha256_bytes(payload),
    }


def generate(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs, indices, golden = build_values()
    input_payload = pack_float32(inputs)
    index_payload = pack_int32(indices)
    golden_payload = pack_float32(golden)

    (output_dir / INPUT_NAME).write_bytes(input_payload)
    (output_dir / INDEX_NAME).write_bytes(index_payload)
    (output_dir / GOLDEN_NAME).write_bytes(golden_payload)

    metadata = {
        "schema_version": 1,
        "operator": "GatherElementsV2",
        "fixture": {
            "shape": SHAPE,
            "dim": DIM,
            "input_dtype": "float32",
            "index_dtype": "int32",
            "output_dtype": "float32",
            "format": "ND",
            "index_formula": "(row * 37 + batch * 101 + column * 17) % 4096",
        },
        "input": file_record(INPUT_NAME, input_payload, "float32"),
        "index": file_record(INDEX_NAME, index_payload, "int32"),
        "golden": {
            **file_record(GOLDEN_NAME, golden_payload, "float32"),
            "comparison": {"method": "byte-exact"},
        },
        "generation": {
            "method": "independent-dim1-gather",
            "formula": "y[b,r,c] = x[b,index[b,r,c],c]",
        },
        "provenance": {
            "repository": "https://gitcode.com/cann/ops-nn.git",
            "ref": "v9.0.0",
            "commit": "0413e303e6cd1986b592c3e039f2579ac0f10b62",
            "contract_source": (
                "index/gather_elements_v2/tests/ut/op_host/"
                "test_gather_elements_v2_tiling.cpp:"
                "gather_elements_v2_tiling_1_fp32_small"
            ),
            "definition_source": (
                "index/gather_elements_v2/op_host/"
                "gather_elements_v2_def.cpp"
            ),
        },
    }
    (output_dir / MANIFEST_NAME).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def verify_output(
    input_path: Path,
    index_path: Path,
    golden_path: Path,
    output_path: Path,
) -> dict:
    inputs = unpack_float32(input_path.read_bytes(), "input")
    indices = unpack_int32(index_path.read_bytes(), "index")
    expected_indices = build_values()[1]
    if indices != expected_indices:
        raise ValueError("index does not match the deterministic fixture")
    expected_values = [
        inputs[(batch * GATHER_SIZE + index) * WIDTH + column]
        for (batch, row, column), index in zip(
            (
                (batch, row, column)
                for batch in range(BATCHES)
                for row in range(GATHER_SIZE)
                for column in range(WIDTH)
            ),
            indices,
        )
    ]
    expected_payload = pack_float32(expected_values)
    if golden_path.read_bytes() != expected_payload:
        raise ValueError("golden does not match independent dim=1 gather")
    if output_path.read_bytes() != expected_payload:
        raise ValueError(
            "output does not match independent GatherElementsV2 byte-exact oracle"
        )
    return {
        "element_count": ELEMENT_COUNT,
        "dim": DIM,
        "comparison": {"method": "byte-exact"},
        "input_sha256s": [
            sha256_bytes(input_path.read_bytes()),
            sha256_bytes(index_path.read_bytes()),
        ],
        "golden_sha256s": [sha256_bytes(golden_path.read_bytes())],
        "output_sha256": sha256_bytes(output_path.read_bytes()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(generate(arguments.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
