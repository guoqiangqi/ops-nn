#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_因子值.csv shape 幅度收敛后处理

背景：
  generate_factor_values.py 按 [1, 2G] 对数分段随机生成 shape（保约束关系），
  但量级不可执行（如 BT=1.8e9 × V=77428 的 softmaxOptional 会 OOM）。
  ST 实际执行需要实用规模的 shape。

策略（保持 05_约束定义.yaml 全部关系不变）：
  - BT 从实用池采样：含 spec 锚点（1/13/8192）与常规规模
  - H  从实用池采样：含 spec 锚点（4）
  - V  从实用池采样：全部 ≥ 128（spec symbols V range），含 spec 锚点 128
  - 派生 shape 严格按 05 约束重算：
      input=[BT,H], weight=[V,H], targetMask=[BT//8+1],
      maskedTarget=[BT], logitsMax=[BT], sumExp=[BT],
      softmax=[BT,V], inputGradOut=[BT,H], weightGradOut=[V,H]

用法：
  python3 postprocess_factor_values.py <07_因子值.csv> [--seed 42]
"""
import argparse
import random

import pandas as pd

BT_POOL = [1, 2, 3, 8, 13, 16, 32, 64, 65, 128, 256, 512, 1000, 1024, 2048, 4096, 8192]
H_POOL = [2, 4, 8, 16, 64, 128, 256, 512, 1024, 4096]
V_POOL = [128, 129, 256, 512, 1024, 2048, 4096, 8192, 16384]


def fmt(v):
    return "[" + ", ".join(str(x) for x in v) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    df = pd.read_csv(args.csv)
    n = len(df)

    bts = [rng.choice(BT_POOL) for _ in range(n)]
    hs = [rng.choice(H_POOL) for _ in range(n)]
    vs = [rng.choice(V_POOL) for _ in range(n)]

    df["grad.shape"] = [fmt([bt]) for bt in bts]
    df["input.shape"] = [fmt([bt, h]) for bt, h in zip(bts, hs)]
    df["weight.shape"] = [fmt([v, h]) for v, h in zip(vs, hs)]
    df["targetMask.shape"] = [fmt([bt // 8 + 1]) for bt in bts]
    df["maskedTarget.shape"] = [fmt([bt]) for bt in bts]
    df["logitsMaxOptional.shape"] = [fmt([bt]) for bt in bts]
    df["sumExpLogitsOptional.shape"] = [fmt([bt]) for bt in bts]
    df["softmaxOptional.shape"] = [fmt([bt, v]) for bt, v in zip(bts, vs)]
    df["inputGradOut.shape"] = [fmt([bt, h]) for bt, h in zip(bts, hs)]
    df["weightGradOut.shape"] = [fmt([v, h]) for v, h in zip(vs, hs)]

    df.to_csv(args.csv, index=False)
    print(f"[OK] shape 幅度收敛完成: {args.csv} ({n} 行)")
    print(f"     BT 池: {BT_POOL}")
    print(f"     H  池: {H_POOL}")
    print(f"     V  池: {V_POOL}")


if __name__ == "__main__":
    main()
