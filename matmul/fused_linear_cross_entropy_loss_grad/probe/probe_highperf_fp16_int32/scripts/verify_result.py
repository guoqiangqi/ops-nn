# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details on how to use this file.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# probe_highperf_fp16_int32 精度验证
# 用法：python3 verify_result.py <BT> <V> <H>
#
# 判定（spec.yaml numerical_tolerance.float16 / REQUIREMENTS §4.5）：
#   逐元素 |actual − golden| ≤ atol + rtol*|golden|，且 matched_ratio ≥ 0.99、
#   max_abs_error ≤ 0.1（required_matched_ratio/max_abs_error_limit 为整体判定量）
#   两输出（inputGradOut/weightGradOut）分别判定
# 收敛证据：int32 与 int64 版本输出 bitwise 一致 ⟹ int32 可零开销扩展为 int64 语义读取
# ============================================================================

import sys

import numpy as np

RTOL = 1.953125e-3   # 2^-9
ATOL = 1.953125e-3   # 2^-9
REQUIRED_RATIO = 0.99
MAX_ABS_LIMIT = 0.1


def check_one(name, actual, golden):
    diff = np.abs(actual.astype(np.float64) - golden.astype(np.float64))
    tol = ATOL + RTOL * np.abs(golden.astype(np.float64))
    matched = diff <= tol
    ratio = matched.mean()
    maxAbs = diff.max() if diff.size else 0.0
    ok = (ratio >= REQUIRED_RATIO) and (maxAbs <= MAX_ABS_LIMIT)
    print(f"  [{name}] matched_ratio={ratio:.6f} (>= {REQUIRED_RATIO}), "
          f"max_abs_error={maxAbs:.6e} (<= {MAX_ABS_LIMIT}) -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        bad = np.where(~matched)[0]
        if bad.size:
            i = bad[0]
            print(f"    first mismatch idx={i}: actual={actual[i]}, golden={golden[i]}, diff={diff[i]:.6e}")
    return ok, ratio, maxAbs


def main():
    if len(sys.argv) < 4:
        print("Usage: python3 verify_result.py <BT> <V> <H>")
        sys.exit(1)
    bt, v, h = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])

    goldenIg = np.fromfile("output/golden_input_grad_f16.bin", dtype=np.float16)
    goldenWg = np.fromfile("output/golden_weight_grad_f16.bin", dtype=np.float16)
    if goldenIg.size != bt * h or goldenWg.size != v * h:
        print(f"ERROR: golden size mismatch ig={goldenIg.size}(expect {bt*h}) wg={goldenWg.size}(expect {v*h})")
        sys.exit(1)

    allOk = True
    converge = True
    summary = []
    for ver in ("int32", "int64"):
        print(f"[{ver}] vs golden:")
        ig = np.fromfile(f"output/{ver}/input_grad_f16.bin", dtype=np.float16)
        wg = np.fromfile(f"output/{ver}/weight_grad_f16.bin", dtype=np.float16)
        if ig.size != bt * h or wg.size != v * h:
            print(f"ERROR: {ver} output size mismatch ig={ig.size} wg={wg.size}")
            allOk = False
            continue
        okIg, rIg, mIg = check_one("inputGradOut", ig, goldenIg)
        okWg, rWg, mWg = check_one("weightGradOut", wg, goldenWg)
        allOk &= (okIg and okWg)
        summary.append((ver, okIg, rIg, mIg, okWg, rWg, mWg))

    # ---- U 物化 GM workspace 检查（主线数据流中间量：GEMM 输入面 fp16 舍入契约）----
    goldenU = np.fromfile("output/golden_u_f16.bin", dtype=np.float16)
    if goldenU.size == bt * v:
        for ver in ("int32", "int64"):
            uNpu = np.fromfile(f"output/{ver}/u_ws_f16.bin", dtype=np.float16)
            if uNpu.size == bt * v:
                dU = np.abs(uNpu.astype(np.float64) - goldenU.astype(np.float64))
                tolU = ATOL + RTOL * np.abs(goldenU.astype(np.float64))
                rU = (dU <= tolU).mean()
                mU = dU.max()
                okU = (rU >= 1.0 - 1e-9) and (mU <= MAX_ABS_LIMIT)
                print(f"  [Uws {ver}] matched_ratio={rU:.6f}, max_abs_error={mU:.6e} -> "
                      f"{'PASS' if okU else 'FAIL'}")
                allOk &= okU
        u32b = np.fromfile("output/int32/u_ws_f16.bin", dtype=np.float16).tobytes()
        u64b = np.fromfile("output/int64/u_ws_f16.bin", dtype=np.float16).tobytes()
        uEq = u32b == u64b
        print(f"  [Uws convergence] int32 vs int64 bitwise identical: {uEq}")
        converge &= bool(uEq)

    # ---- TilingKey 收敛证据：int32 vs int64 输出 bitwise 一致 ----
    ig32 = np.fromfile("output/int32/input_grad_f16.bin", dtype=np.float16)
    wg32 = np.fromfile("output/int32/weight_grad_f16.bin", dtype=np.float16)
    ig64 = np.fromfile("output/int64/input_grad_f16.bin", dtype=np.float16)
    wg64 = np.fromfile("output/int64/weight_grad_f16.bin", dtype=np.float16)
    igBitEq = ig32.tobytes() == ig64.tobytes()
    wgBitEq = wg32.tobytes() == wg64.tobytes()
    print(f"[convergence] int32 vs int64 bitwise identical: inputGradOut={igBitEq}, weightGradOut={wgBitEq}")
    converge = bool(igBitEq and wgBitEq)
    if not converge:
        print("  WARNING: dtype 读取路径存在数值差异（收敛结论需人工评估）")

    if allOk and converge:
        print("RESULT: PASS  (int32 读取策略可复用：零开销扩展 int64 语义成立，TilingKey 8→4 收敛可行)")
        sys.exit(0)
    else:
        print(f"RESULT: FAIL  (allOk={allOk}, converge={converge})")
        sys.exit(1)


if __name__ == "__main__":
    main()
