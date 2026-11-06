#!/usr/bin/env python3
# 修正 Conv3D 旧版 err 日志中的错误五维坐标(n/c/d/h 列错位, h 列为 d*H+h 混合值)
# 用法:
#   单文件:  python3 fix_err_coord.py err.run1.v750.log [-o 输出] [--n 4 --c 128 --d 16 --h 224 --w 224]
#   批量:    python3 fix_err_coord.py <目录>     (处理目录下所有 err*.log, 排除 *_fixed.log)
#            python3 fix_err_coord.py            (无参数 = 当前目录批量)
# 原理: 旧日志第一列 idx 本身正确, 由 idx 正算真实坐标;
#       同时用错误坐标列反算 idx 做交叉校验, 不一致的行写入 <输出>.mismatch
import argparse
import glob
import os
import sys


def true_coord(idx, C, D, H, W):
    n, rem = divmod(idx, C * D * H * W)
    c, rem = divmod(rem, D * H * W)
    d, rem = divmod(rem, H * W)
    h, w = divmod(rem, W)
    return n, c, d, h, w


def idx_from_wrong(c_, d_, h_, w_, C, D, H, W):
    # 旧错误列与真实坐标的对应: c'=真实n, d'=真实c, h'=真实d*H+真实h, w'=真实w
    real_d, real_h = divmod(h_, H)
    return (((c_ * C + d_) * D + real_d) * H + real_h) * W + w_


def process_file(path, out_path, shape):
    C, D, H, W = shape
    mismatch_path = out_path + ".mismatch"
    total = fixed = mismatch = 0
    with open(path) as fin, open(out_path, "w") as fout, open(mismatch_path, "w") as fbad:
        for line in fin:
            if line.startswith("#") or not line.strip():
                fout.write(line)
                continue
            cols = line.rstrip("\n").split(",")
            if len(cols) < 6 or not cols[0].lstrip("-").isdigit():
                fout.write(line)
                continue
            total += 1
            idx = int(cols[0])
            n_, c_, d_, h_, w_ = (int(x) for x in cols[1:6])
            # 交叉校验: 错误坐标反算 idx 应与第一列一致
            if idx_from_wrong(c_, d_, h_, w_, C, D, H, W) != idx:
                mismatch += 1
                fbad.write(line)
            n, c, d, h, w = true_coord(idx, C, D, H, W)
            fout.write(",".join([str(idx), str(n), str(c), str(d), str(h), str(w)] + cols[6:]) + "\n")
            fixed += 1
        fout.write("# [fixed] coordinates recalculated from idx (shape C=%d D=%d H=%d W=%d); "
                   "total=%d fixed=%d mismatch=%d\n" % (C, D, H, W, total, fixed, mismatch))
    print("%s -> %s: %d lines, %d fixed, %d mismatch" % (path, out_path, total, fixed, mismatch))
    if mismatch > 0:
        print("WARNING: %s has %d mismatch lines (see %s)" % (path, mismatch, mismatch_path), file=sys.stderr)
    return mismatch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?", default=".", help="err 日志文件或目录(默认当前目录, 批量处理 err*.log)")
    ap.add_argument("-o", "--output", default=None, help="输出文件(仅单文件模式; 批量模式固定为 <输入>_fixed.log)")
    ap.add_argument("--n", type=int, default=4, help="输出 shape 的 N(默认 4)")
    ap.add_argument("--c", type=int, default=128, help="输出 shape 的 C(默认 128)")
    ap.add_argument("--d", type=int, default=16, help="输出 shape 的 D(默认 16)")
    ap.add_argument("--h", type=int, default=224, help="输出 shape 的 H(默认 224)")
    ap.add_argument("--w", type=int, default=224, help="输出 shape 的 W(默认 224)")
    args = ap.parse_args()
    shape = (args.c, args.d, args.h, args.w)

    if os.path.isdir(args.input):
        files = sorted(f for f in glob.glob(os.path.join(args.input, "err*.log"))
                       if not f.endswith("_fixed.log"))
        if not files:
            print("no err*.log found in %s" % args.input, file=sys.stderr)
            sys.exit(1)
        print("batch mode: %d err log(s) in %s" % (len(files), args.input))
        bad = 0
        for f in files:
            out = f.rsplit(".", 1)[0] + "_fixed.log"
            bad += process_file(f, out, shape)
        print("batch done: %d file(s), total mismatch lines = %d" % (len(files), bad))
        sys.exit(1 if bad > 0 else 0)
    else:
        if not os.path.isfile(args.input):
            print("file not found: %s" % args.input, file=sys.stderr)
            sys.exit(1)
        out_path = args.output if args.output else args.input.rsplit(".", 1)[0] + "_fixed.log"
        bad = process_file(args.input, out_path, shape)
        sys.exit(1 if bad > 0 else 0)


if __name__ == "__main__":
    main()
