#!/usr/bin/env python3
"""Generate an X90 float16 variant of the official SwiGluQuant example."""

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
X_NAME = "float16_input_x_swi_glu_quant.bin"
SMOOTH_NAME = "float32_input_smooth_scales_swi_glu_quant.bin"
OFFSETS_NAME = "float32_input_offsets_swi_glu_quant.bin"
GROUP_NAME = "int32_input_group_index_swi_glu_quant.bin"
Y_NAME = "int8_y_golden_swi_glu_quant.bin"
SCALE_NAME = "float32_scale_golden_swi_glu_quant.bin"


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
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    if verification is not None:
        item["verification"] = verification
    return item


def generate(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=False)
    activated = 1.0 / (1.0 + math.exp(-1.0))
    # The aclnnSwiGluQuant API contract and kernel both use the multiplier
    # 127 / row_max(abs(Y_tmp)).  The top-level README currently shows the
    # reciprocal formula, which does not match the kernel implementation.
    scale = 127.0 / activated
    payloads = {
        X_NAME: struct.pack(f"<{ROWS * FULL_WIDTH}e", *([1.0] * (ROWS * FULL_WIDTH))),
        SMOOTH_NAME: struct.pack(f"<{2 * HALF_WIDTH}f", *([1.0] * (2 * HALF_WIDTH))),
        OFFSETS_NAME: struct.pack(f"<{2 * HALF_WIDTH}f", *([0.0] * (2 * HALF_WIDTH))),
        GROUP_NAME: struct.pack("<2i", 1, 3),
        Y_NAME: struct.pack(f"<{ROWS * HALF_WIDTH}b", *([127] * (ROWS * HALF_WIDTH))),
        SCALE_NAME: struct.pack(f"<{ROWS}f", *([scale] * ROWS)),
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
    allclose = {
        "mode": "allclose",
        "dtype": "float32",
        "rtol": 1e-4,
        "atol": 1e-4,
        "nan_equal": False,
    }
    manifest = {
        "schema_version": 1,
        "operator": "SwiGluQuant",
        "fixture": {
            "x_shape": [ROWS, FULL_WIDTH],
            "smooth_scales_shape": [2, HALF_WIDTH],
            "offsets_shape": [2, HALF_WIDTH],
            "group_index": [1, 3],
            "output_shapes": [[ROWS, HALF_WIDTH], [ROWS]],
            "activate_left": False,
            "quant_mode": "dynamic",
            "dst_type": "int8",
        },
        "input_x": record(X_NAME, payloads[X_NAME], "float16", [ROWS, FULL_WIDTH]),
        "input_smooth_scales": record(
            SMOOTH_NAME, payloads[SMOOTH_NAME], "float32", [2, HALF_WIDTH]
        ),
        "input_offsets": record(
            OFFSETS_NAME, payloads[OFFSETS_NAME], "float32", [2, HALF_WIDTH]
        ),
        "input_group_index": record(
            GROUP_NAME, payloads[GROUP_NAME], "int32", [2]
        ),
        "golden_y": record(
            Y_NAME, payloads[Y_NAME], "int8", [ROWS, HALF_WIDTH], verification=exact
        ),
        "golden_scale": record(
            SCALE_NAME, payloads[SCALE_NAME], "float32", [ROWS], verification=allclose
        ),
        "generation": {
            "method": "independent-python-swiglu-dynamic-symmetric-quant",
            "fixture_policy": "unit inputs make every int8 output exactly 127",
        },
        "provenance": {
            "repository": "https://gitcode.com/cann/ops-nn.git",
            "ref": "v9.0.0",
            "commit": "0413e303e6cd1986b592c3e039f2579ac0f10b62",
            "definition_source": "quant/swi_glu_quant/op_host/swi_glu_quant_def.cpp",
            "example_source": "quant/swi_glu_quant/examples/test_aclnn_swi_glu_quant.cpp",
            "formula_source": "quant/swi_glu_quant/docs/aclnnSwiGluQuant.md",
        },
    }
    (output_dir / "data_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(generate(args.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
