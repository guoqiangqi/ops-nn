#!/usr/bin/env python3
# --------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
#
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------

import os
import struct
import logging
import numpy as np

# 配置日志
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

BLOCK_DIM = 8
N_TOTAL = BLOCK_DIM * 64
IN_FEAT = 64
HIDDEN = 256
NUM_LAYERS = 3

INPUT_DIR = "./input"
OUTPUT_DIR = "./output"


def gelu(x):
    """GELU activation function"""
    return 0.5 * x * (1.0 + np.tanh(0.79788456 * (x + 0.044715 * x**3)))


def golden(x, weights, biases):
    """Golden reference implementation"""
    cur = x.astype(np.float32)
    for layer_idx in range(NUM_LAYERS - 1):
        cur = gelu(
            cur @ weights[layer_idx].astype(np.float32).T
            + biases[layer_idx].astype(np.float32)
        )
    cur = cur @ weights[-1].astype(np.float32).T + biases[-1].astype(np.float32)
    return cur.astype(np.float16)


def tiling():
    """Calculate tiling parameters"""
    kub = 448 * 1024
    max_in_dim = max(IN_FEAT, HIDDEN)

    tile_k = min(IN_FEAT, 256)
    tile_k = max(tile_k, 16)
    tile_k = ((tile_k + 15) // 16) * 16

    tile_n = ((HIDDEN + 15) // 16) * 16

    fixed_buf_bytes = (tile_k * HIDDEN + HIDDEN + HIDDEN) * 2
    if fixed_buf_bytes < kub:
        tile_m = (kub - fixed_buf_bytes) // ((max_in_dim + HIDDEN) * 2)
    else:
        tile_m = 16
    tile_m = max(16, min(128, tile_m))
    tile_m = ((tile_m + 15) // 16) * 16

    return tile_m, tile_n, tile_k


def main():
    """Main function to generate test data"""
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    np.random.seed(42)

    x = (np.random.randn(N_TOTAL, IN_FEAT) * 0.5).astype(np.float16)

    in_dims = [IN_FEAT] + [HIDDEN] * (NUM_LAYERS - 1)
    weights = []
    biases = []
    for layer_idx in range(NUM_LAYERS):
        w = (np.random.randn(HIDDEN, in_dims[layer_idx]) * 0.02).astype(np.float16)
        b = np.zeros(HIDDEN, dtype=np.float16)
        weights.append(w)
        biases.append(b)

    ref = golden(x, weights, biases)

    flat_w = np.concatenate([w.T.reshape(-1).astype(np.float16) for w in weights])
    flat_b = np.concatenate([b.astype(np.float16) for b in biases])

    tile_m, tile_n, tile_k = tiling()
    logger.info(
        f"[Tiling] totalN={N_TOTAL}, inFeat={IN_FEAT}, hidden={HIDDEN}, "
        f"numLayers={NUM_LAYERS}, tileM={tile_m}, tileN={tile_n}, tileK={tile_k}, "
        f"firstInDim={IN_FEAT}"
    )

    with open(os.path.join(INPUT_DIR, "tiling.bin"), "wb") as f:
        f.write(
            struct.pack(
                "8I",
                N_TOTAL,
                IN_FEAT,
                HIDDEN,
                NUM_LAYERS,
                tile_m,
                tile_n,
                tile_k,
                IN_FEAT,
            )
        )

    x.tofile(os.path.join(INPUT_DIR, "input_x.bin"))
    flat_w.tofile(os.path.join(INPUT_DIR, "input_weights.bin"))
    flat_b.tofile(os.path.join(INPUT_DIR, "input_biases.bin"))
    ref.tofile(os.path.join(OUTPUT_DIR, "golden.bin"))

    logger.info(
        f"[Data]   x={x.shape} {x.nbytes}B  "
        f"weights={flat_w.shape} {flat_w.nbytes}B  "
        f"biases={flat_b.shape} {flat_b.nbytes}B  "
        f"golden={ref.shape} {ref.nbytes}B"
    )
    logger.info("[Done]   input/ and output/ directories populated.")


if __name__ == "__main__":
    main()
