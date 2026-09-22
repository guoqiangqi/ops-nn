#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate one deterministic AfcV475102 case and its ATC single-op JSON.

This script is intentionally independent of EasyASC and torch.  NumPy is used
only on server A to create the packed inputs and an independent float64 golden.
Server B consumes the raw files with the stdlib-only ctypes runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


KC = 1024
MT = 64
GROUP = 32
KG = 4
NBC = KC // 32


def codebook() -> np.ndarray:
    table = np.empty(32, np.float32)
    for index in range(16):
        table[index] = 0.01 + index * 0.002
        table[16 + index] = -6.0 + index * 0.8
    return table


def make_case(k_size: int, m_size: int, planes: int, seed: int) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    qw = rng.integers(0, 2**32, size=(k_size // 32, 4, m_size), dtype=np.uint64).astype(np.uint32)
    side = rng.integers(0, 256, size=(k_size // GROUP, m_size), dtype=np.uint8)
    x = (rng.standard_normal(k_size) * 0.1).astype(np.float16)
    return qw, side, x


def dequant_reference(
    qw: np.ndarray, side: np.ndarray, x: np.ndarray, k_size: int, m_size: int, planes: int
) -> np.ndarray:
    table = codebook()
    side_index = side.astype(np.int64)
    scale2 = table[side_index & 0x0F]
    low2 = table[16 + (side_index >> 4)] * scale2
    scale_k = np.repeat(scale2, GROUP, axis=0).astype(np.float64)
    low_k = np.repeat(low2, GROUP, axis=0).astype(np.float64)
    weight = 1.5 * scale_k + low_k
    q = qw.astype(np.uint32)
    for plane in range(planes):
        bits = np.stack(
            [((q[:, plane, :] >> np.uint32(bit)) & np.uint32(1)) for bit in range(32)], axis=1
        )
        weight += (scale_k / (1 << plane)) * (2.0 * bits.reshape(k_size, m_size) - 1.0)
    return x.astype(np.float64) @ weight


def side_tables(planes: int) -> np.ndarray:
    table = codebook()
    side_index = np.arange(256)
    scale2 = table[side_index & 0x0F].astype(np.float64)
    low2 = table[16 + (side_index >> 4)].astype(np.float64) * scale2
    low = low2 - scale2 * (0.5 - 2.0 ** (1 - planes))
    scale = scale2 * 2.0 ** (2 - planes)
    return np.stack([scale, low]).astype(np.float32)


def unpack_levels(qw: np.ndarray, planes: int) -> np.ndarray:
    nblocks, _, m_size = qw.shape
    q = qw.astype(np.uint32)
    levels = np.zeros((nblocks, 32, m_size), np.int64)
    for plane in range(planes):
        for bit in range(32):
            levels[:, bit, :] |= (
                ((q[:, plane, :] >> np.uint32(bit)) & 1).astype(np.int64) << (planes - 1 - plane)
            )
    return levels.reshape(nblocks * 32, m_size)


def pack_2bit_weights(levels: np.ndarray) -> np.ndarray:
    m_size, k_size = levels.shape
    nch = k_size // KC
    ntile = m_size // MT
    packed = np.zeros((ntile * nch, MT * KC // 4), np.uint8)
    for tile in range(ntile):
        for chunk in range(nch):
            dense = levels[tile * MT : (tile + 1) * MT, chunk * KC : (chunk + 1) * KC].astype(np.uint8)
            nz = dense.reshape(MT, KC // 32, 32).transpose(1, 0, 2).reshape(-1)
            segment = nz.reshape(-1, 1024)
            value = (
                segment[:, :256]
                | (segment[:, 256:512] << 2)
                | (segment[:, 512:768] << 4)
                | (segment[:, 768:1024] << 6)
            )
            packed[tile * nch + chunk] = value.reshape(-1)
    return np.ascontiguousarray(packed)


def prepare_inputs(
    k_size: int, m_size: int, planes: int, seed: int, activation_bits: int
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, int]]:
    qw, side, x = make_case(k_size, m_size, planes, seed)
    reference = dequant_reference(qw, side, x, k_size, m_size, planes)
    levels = unpack_levels(qw, planes)
    qwp = pack_2bit_weights(np.ascontiguousarray(levels.T.astype(np.int8)))

    limit = (1 << (activation_bits - 1)) - 1
    x_blocks = x.reshape(k_size // 32, 32).astype(np.float32)
    x_scale = np.maximum(np.abs(x_blocks).max(1), 1e-12) / limit
    x_quant = np.rint(x_blocks / x_scale[:, None]).clip(-limit, limit).astype(np.int8)
    x_sum = x_blocks.sum(1)

    nch = k_size // KC
    ntile = m_size // MT
    xd8 = np.zeros((nch * NBC, KC), np.int8)
    for chunk in range(nch):
        for block in range(NBC):
            xd8[chunk * NBC + block, block * 32 : block * 32 + 32] = x_quant[chunk * NBC + block]

    # The MC62 kernel consumes each four-chunk group in [kblock,row,c0] order.
    xd8_nz = np.empty_like(xd8)
    for group in range(nch // KG):
        dense = xd8[group * KG * NBC : (group + 1) * KG * NBC]
        packed = dense.reshape(KG * NBC, KC // 32, 32).transpose(1, 0, 2).reshape(-1)
        xd8_nz[group * KG * NBC : (group + 1) * KG * NBC] = packed.reshape(KG * NBC, KC)

    tables = side_tables(planes)
    scale = (tables[0][side].astype(np.float32) * x_scale[:, None]).astype(np.float16)
    low = tables[1][side].astype(np.float16)
    xsum = np.repeat(x_sum[:, None], 8, axis=1).astype(np.float32)
    inputs = {
        "qwp": qwp.astype(np.uint8),
        "xd8": np.ascontiguousarray(xd8_nz.astype(np.int8)),
        "sT": np.ascontiguousarray(scale.astype("<f2")),
        "loT": np.ascontiguousarray(low.astype("<f2")),
        "xs": np.ascontiguousarray(xsum.astype("<f4")),
    }
    attrs = {"nch": nch, "ntile": ntile, "ngrp": nch // KG}
    return inputs, np.asarray(reference, dtype="<f4").reshape(1, m_size), attrs


def write_case(output: Path, k_size: int, m_size: int, planes: int, seed: int, activation_bits: int) -> None:
    if planes != 2:
        raise SystemExit("AfcV475102 is a W2 kernel; --planes must be 2")
    if k_size <= 0 or k_size % (KC * KG) != 0:
        raise SystemExit(f"--k must be a positive multiple of {KC * KG}")
    if m_size <= 0 or m_size % MT != 0:
        raise SystemExit(f"--m must be a positive multiple of {MT}")
    if activation_bits != 8:
        raise SystemExit("AfcV475102 is an A8W2 kernel; --activation-bits must be 8")

    output.mkdir(parents=True, exist_ok=True)
    inputs, reference, attrs = prepare_inputs(k_size, m_size, planes, seed, activation_bits)
    dtypes = {
        "qwp": "uint8",
        "xd8": "int8",
        "sT": "float16",
        "loT": "float16",
        "xs": "float32",
    }
    order = ["qwp", "xd8", "sT", "loT", "xs"]
    input_meta = []
    for name in order:
        filename = f"input_{name}.bin"
        inputs[name].tofile(output / filename)
        input_meta.append(
            {"name": name, "file": filename, "dtype": dtypes[name], "shape": list(inputs[name].shape)}
        )
    reference.tofile(output / "reference_out.bin")

    metadata = {
        "op": "AfcV475102",
        "soc_version": "MC62CM12AA",
        "format": "ND",
        "inputs": input_meta,
        "output": {"name": "out", "dtype": "float32", "shape": list(reference.shape)},
        "attrs": attrs,
        "case": {"k": k_size, "m": m_size, "planes": planes, "seed": seed, "activation_bits": activation_bits},
        "reference": "reference_out.bin",
        "relative_tolerance": 0.006,
    }
    (output / "case.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    single_op = [
        {
            "op": metadata["op"],
            "input_desc": [
                {"format": "ND", "shape": entry["shape"], "type": entry["dtype"]} for entry in input_meta
            ],
            "output_desc": [{"format": "ND", "shape": list(reference.shape), "type": "float32"}],
            "attr": [
                {"name": "nch", "type": "int", "value": attrs["nch"]},
                {"name": "ntile", "type": "int", "value": attrs["ntile"]},
                {"name": "ngrp", "type": "int", "value": attrs["ngrp"]},
            ],
        }
    ]
    (output / "singleop.json").write_text(json.dumps(single_op, indent=2) + "\n", encoding="utf-8")

    manifest = []
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "SHA256SUMS":
            manifest.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (output / "SHA256SUMS").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--planes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--activation-bits", type=int, default=8)
    args = parser.parse_args()
    write_case(args.output, args.k, args.m, args.planes, args.seed, args.activation_bits)


if __name__ == "__main__":
    main()
