#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Generate a deterministic ops-test-kit case for a physical Direct FZG filter."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[4]
PACKER_PATH = REPO_ROOT / "case" / "ncdhw-fz.py"


def _load_fzg_packer():
    spec = importlib.util.spec_from_file_location("ops_nn_ncdhw_fzg", PACKER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load Direct FZG converter from {PACKER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _save_array(output_dir, name, array):
    path = output_dir / f"{name}.npy"
    np.save(path, array)
    return str(path)


def _write_csv(output_dir, binaries):
    csv_path = output_dir / "ttk_kernel_extend_conv_transpose_direct_fzg.csv"
    fields = (
        "testcase_name",
        "op_name",
        "input_dtypes",
        "input_shapes",
        "input_formats",
        "input_ori_shapes",
        "input_ori_formats",
        "input_logical_shapes",
        "input_logical_formats",
        "output_dtypes",
        "output_shapes",
        "output_formats",
        "output_ori_shapes",
        "output_ori_formats",
        "attributes",
        "precision_tolerances",
        "absolute_precision",
        "soc_series",
        "manual_input_binaries",
        "manual_input_logical_binaries",
    )
    row = {
        "testcase_name": "extend_conv_transpose_direct_fzg_fp16_tail_group",
        "op_name": "extend_conv_transpose",
        "input_dtypes": repr(("int32", "float16", "float16", "float16", "uint64")),
        "input_shapes": repr(((5,), (1, 24, 1, 5, 5), (2, 1, 16, 16), None, None)),
        "input_formats": repr(("ND", "NCDHW", "FRACTAL_Z", "ND", "ND")),
        "input_ori_shapes": repr(((5,), (1, 24, 1, 5, 5), (8, 24, 1, 1), None, None)),
        "input_ori_formats": repr(("ND", "NCDHW", "NCHW", "ND", "ND")),
        "input_logical_shapes": repr(
            ((5,), (1, 24, 1, 5, 5), (24, 8, 1, 1, 1), None, None)
        ),
        "input_logical_formats": repr(("ND", "NCDHW", "NCDHW", "ND", "ND")),
        "output_dtypes": repr(("float16",)),
        "output_shapes": repr(((1, 24, 1, 5, 5),)),
        "output_formats": repr(("NCDHW",)),
        "output_ori_shapes": repr(((1, 24, 1, 5, 5),)),
        "output_ori_formats": repr(("NCDHW",)),
        "attributes": repr(
            {
                "input_size": [1, 24, 1, 5, 5],
                "strides": [1, 1, 1, 1, 1],
                "pads": [0, 0, 0, 0, 0, 0],
                "dilations": [1, 1, 1, 1, 1],
                "groups": 3,
                "data_format": "NCDHW",
                "output_padding": [0, 0, 0, 0, 0],
                "offset_x": 0,
                "fusion_mode": 0,
                "y_quant_mode": 0,
            }
        ),
        "precision_tolerances": repr(((0.001, 0.001),)),
        "absolute_precision": "1e-8",
        "soc_series": "Ascend950",
        "manual_input_binaries": repr(
            (
                binaries["input_size"],
                binaries["x"],
                binaries["filter_fzg"],
                None,
                None,
            )
        ),
        "manual_input_logical_binaries": repr(
            (
                None,
                None,
                binaries["filter_ncdhw"],
                None,
                None,
            )
        ),
    }
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
    return csv_path


def generate(output_dir):
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    input_size = np.asarray([1, 24, 1, 5, 5], dtype=np.int32)
    x = (
        (((np.arange(600, dtype=np.int32) % 17) - 8) / 16.0)
        .astype(np.float16)
        .reshape(1, 24, 1, 5, 5)
    )
    filter_ncdhw = (((np.arange(192, dtype=np.int32) % 13) - 6) / 32.0).astype(
        np.float16
    )
    filter_ncdhw = filter_ncdhw.reshape(24, 8, 1, 1, 1)

    packer = _load_fzg_packer()
    filter_fzg, metadata = packer.ncdhw_to_fzg(filter_ncdhw, groups=3)
    expected_shape = (2, 1, 16, 16)
    if filter_fzg.shape != expected_shape:
        raise AssertionError(
            f"Direct FZG shape is {filter_fzg.shape}, expected {expected_shape}"
        )
    decoded = packer.fzg_to_ncdhw(filter_fzg, metadata)
    if decoded.tobytes() != filter_ncdhw.tobytes():
        raise AssertionError("Direct FZG pack/unpack round-trip is not byte-exact")

    binaries = {
        "input_size": _save_array(output_dir, "input_size", input_size),
        "x": _save_array(output_dir, "x", x),
        "filter_fzg": _save_array(output_dir, "filter_fzg", filter_fzg),
        "filter_ncdhw": _save_array(output_dir, "filter_ncdhw", filter_ncdhw),
    }
    (output_dir / "filter_fzg_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    csv_path = _write_csv(output_dir, binaries)
    print(f"generated Direct FZG shape {filter_fzg.shape} in {output_dir}")
    print(csv_path)
    return csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/ops_nn_extend_conv_transpose_direct_fzg"),
        help="directory for generated .npy files, metadata, and the TTK CSV",
    )
    args = parser.parse_args()
    generate(args.output_dir)


if __name__ == "__main__":
    main()
