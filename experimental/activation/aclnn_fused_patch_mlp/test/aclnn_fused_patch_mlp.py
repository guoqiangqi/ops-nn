#!/usr/bin/env python3
import os
import struct
import numpy as np

BLOCK_DIM  = 8
N          = BLOCK_DIM * 64
IN_FEAT    = 64
HIDDEN     = 256
NUM_LAYERS = 3

INPUT_DIR  = "./input"
OUTPUT_DIR = "./output"


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.79788456 * (x + 0.044715 * x ** 3)))


def golden(x, weights, biases):
    cur = x.astype(np.float32)
    for i in range(NUM_LAYERS - 1):
        cur = gelu(cur @ weights[i].astype(np.float32).T + biases[i].astype(np.float32))
    cur = cur @ weights[-1].astype(np.float32).T + biases[-1].astype(np.float32)
    return cur.astype(np.float16)


def tiling():
    kUB = 448 * 1024
    maxIn = max(IN_FEAT, HIDDEN)

    tileK = min(IN_FEAT, 256)
    tileK = max(tileK, 16)
    tileK = ((tileK + 15) // 16) * 16

    tileN = ((HIDDEN + 15) // 16) * 16

    fixed = (tileK * HIDDEN + HIDDEN + HIDDEN) * 2
    tileM = (kUB - fixed) // ((maxIn + HIDDEN) * 2) if fixed < kUB else 16
    tileM = max(16, min(128, tileM))
    tileM = ((tileM + 15) // 16) * 16

    return tileM, tileN, tileK


def main():
    os.makedirs(INPUT_DIR,  exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    np.random.seed(42)

    x = (np.random.randn(N, IN_FEAT) * 0.5).astype(np.float16)

    in_dims = [IN_FEAT] + [HIDDEN] * (NUM_LAYERS - 1)
    weights = [(np.random.randn(HIDDEN, in_dims[l]) * 0.02).astype(np.float16)
               for l in range(NUM_LAYERS)]
    biases  = [np.zeros(HIDDEN, dtype=np.float16) for _ in range(NUM_LAYERS)]

    ref = golden(x, weights, biases)

    flat_w = np.concatenate([w.T.reshape(-1).astype(np.float16) for w in weights])
    flat_b = np.concatenate([b.astype(np.float16) for b in biases])

    tileM, tileN, tileK = tiling()
    print(f"[Tiling] totalN={N}, inFeat={IN_FEAT}, hidden={HIDDEN}, "
          f"numLayers={NUM_LAYERS}, tileM={tileM}, tileN={tileN}, tileK={tileK}, firstInDim={IN_FEAT}")

    with open(os.path.join(INPUT_DIR, "tiling.bin"), "wb") as f:
        f.write(struct.pack("8I", N, IN_FEAT, HIDDEN, NUM_LAYERS, tileM, tileN, tileK, IN_FEAT))

    x.tofile(os.path.join(INPUT_DIR,  "input_x.bin"))
    flat_w.tofile(os.path.join(INPUT_DIR,  "input_weights.bin"))
    flat_b.tofile(os.path.join(INPUT_DIR,  "input_biases.bin"))
    ref.tofile(os.path.join(OUTPUT_DIR, "golden.bin"))

    print(f"[Data]   x={x.shape} {x.nbytes}B  "
          f"weights={flat_w.shape} {flat_w.nbytes}B  "
          f"biases={flat_b.shape} {flat_b.nbytes}B  "
          f"golden={ref.shape} {ref.nbytes}B")
    print("[Done]   input/ and output/ directories populated.")


if __name__ == "__main__":
    main()
