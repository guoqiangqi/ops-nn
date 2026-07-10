#!/usr/bin/env python3
"""Generate NLLLoss test cases with torch golden for the aclnn-direct NPU test.

For each case we emit raw input bytes (in the case dtype) and float32 golden
(out + total_weight) computed by torch.ops.aten.nll_loss_forward (fp32 reference).
A manifest.txt drives the C++ runner.
"""
import os
import struct
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

XDT = {"float": (torch.float32, "float"), "fp16": (torch.float16, "fp16"), "bf16": (torch.bfloat16, "bf16")}
TDT = {"int64": torch.int64, "int32": torch.int32, "uint8": torch.uint8}
RED = {"none": 0, "mean": 1, "sum": 2}  # aten Reduction enum


def raw_bytes(t):
    """Raw little-endian bytes of a torch tensor in its own dtype."""
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16).cpu().numpy().tobytes()
    return t.contiguous().cpu().numpy().tobytes()


def gen_case(idx, name, N, C, xkey, tkey, redkey, ign, hasW, seed):
    g = torch.Generator().manual_seed(seed)
    xdtype = XDT[xkey][0]
    tdtype = TDT[tkey]
    # inputs
    xf = (torch.rand(N, C, generator=g) * 4 - 2)  # [-2, 2]
    x = xf.to(xdtype)
    # target values in [0, C-1], optionally force some == ign to hit ignore path
    tgt = torch.randint(0, C, (N,), generator=g)
    if name.endswith("ignall") and ign is not None and 0 <= ign < C:
        tgt[:] = ign  # every sample ignored -> total_weight == 0
    elif ign is not None and 0 <= ign < C and N >= 2:
        tgt[0] = ign  # ensure at least one ignored sample when ign is a valid class
    target = tgt.to(tdtype)
    if hasW:
        wf = (torch.rand(C, generator=g) * 1.0 + 0.1)  # [0.1, 1.1]
    else:
        wf = torch.ones(C)  # aclnn always requires a weight tensor; ones == "no weight"
    w = wf.to(xdtype)

    # golden in fp32 via aten (upcast exact for fp16/bf16)
    x32 = x.to(torch.float32)
    w32 = wf.to(torch.float32)
    tl = target.to(torch.int64)
    out_g, tw_g = torch.ops.aten.nll_loss_forward(x32, tl, w32, RED[redkey], ign if ign is not None else -100)
    out_g = out_g.to(torch.float32).contiguous()
    tw_g = tw_g.to(torch.float32).contiguous()
    # torch-align: all-ignored mean gives nan -> spec says 0
    note = ""
    if torch.isnan(out_g).any():
        out_g = torch.nan_to_num(out_g, nan=0.0)
        note = "nan->0(all-ignored)"

    with open(os.path.join(DATA, f"{idx}_x.bin"), "wb") as f:
        f.write(raw_bytes(x))
    with open(os.path.join(DATA, f"{idx}_t.bin"), "wb") as f:
        f.write(raw_bytes(target))
    with open(os.path.join(DATA, f"{idx}_w.bin"), "wb") as f:
        f.write(raw_bytes(w))
    with open(os.path.join(DATA, f"{idx}_gout.bin"), "wb") as f:
        f.write(out_g.numpy().astype("<f4").tobytes())
    with open(os.path.join(DATA, f"{idx}_gtw.bin"), "wb") as f:
        f.write(tw_g.numpy().astype("<f4").tobytes())

    outN = N if redkey == "none" else 1
    return f"{idx} {name} {N} {C} {xkey} {tkey} {redkey} {ign if ign is not None else -100} {1 if hasW else 0} {outN} {note}"


CASES = [
    # name, N, C, xdt, tdt, reduction, ignore_index, hasWeight, seed
    ("f_i64_none_single", 1, 8, "float", "int64", "none", -100, 1, 11),
    ("f_i64_mean_single", 1, 8, "float", "int64", "mean", -100, 1, 12),
    ("f_i64_none_multi", 4096, 16, "float", "int64", "none", -100, 1, 13),
    ("f_i64_sum_multi", 4096, 16, "float", "int64", "sum", -100, 1, 14),
    ("f_i64_mean_multi", 4096, 16, "float", "int64", "mean", -100, 1, 15),
    ("f_i64_none_ignhit", 100, 10, "float", "int64", "none", 3, 1, 16),
    ("f_i64_mean_ignhit", 100, 10, "float", "int64", "mean", 3, 1, 17),
    ("f_i64_sum_ignhit", 100, 10, "float", "int64", "sum", 3, 1, 18),
    ("f_i32_none_multi", 777, 12, "float", "int32", "none", -100, 1, 19),
    ("f_i32_mean_multi", 777, 12, "float", "int32", "mean", 5, 1, 20),
    ("f_i64_none_noW", 300, 7, "float", "int64", "none", -100, 0, 21),
    ("f_i64_mean_noW", 300, 7, "float", "int64", "mean", -100, 0, 22),
    ("f_i64_none_bndry", 251, 5, "float", "int64", "none", -100, 1, 23),  # odd N crosses cores unaligned
    ("f_i64_mean_bignc", 20000, 64, "float", "int64", "mean", 7, 1, 24),
    # dtype extension (best effort)
    ("h_i64_none_multi", 1000, 16, "fp16", "int64", "none", -100, 1, 31),
    ("h_i64_mean_multi", 1000, 16, "fp16", "int64", "mean", 4, 1, 32),
    ("bf_i64_mean_multi", 1000, 16, "bf16", "int64", "mean", 4, 1, 33),
    ("bf_u8_sum_multi", 500, 7, "bf16", "uint8", "sum", -100, 1, 34),
    ("bf_i64_none_multi", 500, 8, "bf16", "int64", "none", -100, 1, 35),
    # ignore-all -> total_weight 0, mean -> 0
    ("f_i64_mean_ignall", 64, 6, "float", "int64", "mean", 2, 1, 36),
]


def main():
    lines = []
    for i, c in enumerate(CASES):
        name, N, C, xk, tk, rk, ign, hasW, seed = c
        # ignore-all: force every target to ign
        if name == "f_i64_mean_ignall":
            # regenerate with all targets == ign handled inside via override below
            pass
        line = gen_case(i, name, N, C, xk, tk, rk, ign, hasW, seed)
        lines.append(line)
    with open(os.path.join(DATA, "manifest.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"generated {len(lines)} cases into {DATA}")
    for l in lines:
        print("  ", l)


if __name__ == "__main__":
    main()
