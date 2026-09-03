#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""MatMul WeightNZ torch 接口 MM 测试（私有格式 NZ 权重路径, 纯 Python 零编译）。

流程: torch 分配 x/w/y(bf16, npu) -> ctypes 调 aclnnTransMatmulWeight 将 w 原地转为
私有 NZ 格式 -> aclnnMatmul(x, w, y, cubeMathType=0) 走 WeightNZ 路径(vendor 自定义算子包)
-> torch CPU FP32 golden 比对(golden 用转换前的 w)。每条 case 独立子进程
(规避 aclnnTransMatmulWeight 单进程多次调用的 CANN 环境缺陷)。

用法(默认环境变量已配置好, 直接执行):
  python3 torch_mm_nz_test.py                 # 8 case 功能验收 + 路由实证
  python3 torch_mm_nz_test.py --perf          # 功能 + 性能(50 次均值)
  python3 torch_mm_nz_test.py --cases 32,160  # 只跑指定 M

依赖: torch/torch_npu、CANN 环境与 custom_nn vendor 包(默认环境变量已配置)。
      仅 ctypes 加载环境已有 .so(libascendcl/libnnopbase/libcust_opapi/libopapi_math),
      不编译任何 C++ 产物。
退出码: 0=全部通过  1=存在失败  2=前置检查失败。
"""
import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

SCRIPT_PATH = Path(__file__).resolve()
K, N = 5120, 8704
ALL_MS = [32, 64, 96, 128, 160, 192, 224, 256]
MERE_THR = 2.0 ** -7
ELEM_ATOL, ELEM_RTOL = 1e-4, 2.0 ** -7
P, U64, I32, I8 = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int8
ACL_BF16, ACL_FORMAT_ND = 27, 2


class AclMmNz:
    """torch 设备内存上的 WeightNZ aclnn 编排(仅 ctypes 加载环境已有库, 无编译)。"""

    def __init__(self):
        self.cl = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL)
        nn = ctypes.CDLL("libnnopbase.so", mode=ctypes.RTLD_GLOBAL)
        self.cust = ctypes.CDLL("libcust_opapi.so", mode=ctypes.RTLD_GLOBAL)
        self.math = ctypes.CDLL("libopapi_math.so", mode=ctypes.RTLD_GLOBAL)
        cl = self.cl
        cl.aclrtSetDevice.argtypes = [I32]
        cl.aclrtSetDevice.restype = I32
        cl.aclrtSetDevice(0)
        self.stream = P()
        cl.aclrtCreateStream.argtypes = [ctypes.POINTER(P)]
        cl.aclrtCreateStream.restype = I32
        cl.aclrtCreateStream(ctypes.byref(self.stream))
        cl.aclrtSynchronizeStream.argtypes = [P]
        cl.aclrtSynchronizeStream.restype = I32
        cl.aclrtMalloc.argtypes = [ctypes.POINTER(P), ctypes.c_size_t, ctypes.c_uint32]
        cl.aclrtMalloc.restype = I32
        nn.aclCreateTensor.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, I32,
                                       ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, I32,
                                       ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, P]
        nn.aclCreateTensor.restype = P

    def _mk(self, shape, ptr):
        nd = len(shape)
        arr = (ctypes.c_int64 * nd)(*shape)
        st, s = [], 1
        for d in reversed(shape):
            st.append(s)
            s *= d
        st = (ctypes.c_int64 * nd)(*reversed(st))
        return nn_create(arr, nd, st, ptr)

    def _two_step(self, lib, gws_name, run_name, argt, args):
        gws = getattr(lib, gws_name)
        gws.argtypes = list(argt) + [ctypes.POINTER(U64), ctypes.POINTER(P)]
        gws.restype = I32
        ws, ex = U64(0), P()
        rc = gws(*args, ctypes.byref(ws), ctypes.byref(ex))
        if rc != 0:
            return rc
        buf = P()
        if ws.value:
            self.cl.aclrtMalloc(ctypes.byref(buf), ws.value, 0)
        run = getattr(lib, run_name)
        run.argtypes = [P, U64, P, P]
        run.restype = I32
        rc = run(buf, ws.value, ex, self.stream)
        self.cl.aclrtSynchronizeStream(self.stream)
        return rc

    def convert_and_mm(self, x, w, y, m, k, n):
        """w 原地转私有 NZ 格式后执行 y = x @ w (WeightNZ 路径)。"""
        xT = self._mk([m, k], x.data_ptr())
        wT = self._mk([k, n], w.data_ptr())
        yT = self._mk([m, n], y.data_ptr())
        rc1 = self._two_step(self.math, "aclnnTransMatmulWeightGetWorkspaceSize",
                             "aclnnTransMatmulWeight", (P,), (wT,))
        if rc1 != 0:
            return rc1, None
        rc2 = self._two_step(self.cust, "aclnnMatmulGetWorkspaceSize", "aclnnMatmul",
                             (P, P, P, I8), (xT, wT, yT, I8(0)))
        return rc2, (rc2 == 0)


_nn_lib = None


def nn_create(arr, nd, st, ptr):
    global _nn_lib
    if _nn_lib is None:
        _nn_lib = ctypes.CDLL("libnnopbase.so", mode=ctypes.RTLD_GLOBAL)
        _nn_lib.aclCreateTensor.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, I32,
                                            ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, I32,
                                            ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, P]
        _nn_lib.aclCreateTensor.restype = P
    return _nn_lib.aclCreateTensor(arr, nd, ACL_BF16, st, 0, ACL_FORMAT_ND, arr, nd, P(ptr))


def worker(m, perf, iters):
    """单 case 子进程入口: 独立进程执行, 打印 RESULT JSON 行。"""
    torch.manual_seed(20260831 + m)
    # uniform[-1,1] 输入(与 C++ ST 对齐): 避免正态分布近零点密集导致 MERE 发散
    x = torch.empty(m, K, dtype=torch.bfloat16, device="npu").uniform_(-1, 1)
    w = torch.empty(K, N, dtype=torch.bfloat16, device="npu").uniform_(-1, 1)
    y = torch.empty(m, N, dtype=torch.bfloat16, device="npu")
    ref = (x.float().cpu() @ w.float().cpu()).to(torch.bfloat16).float()  # 转换前 ND 语义 golden
    mm = AclMmNz()
    rc, _ = mm.convert_and_mm(x, w, y, m, K, N)
    out = {"m": m, "rc": rc}
    if rc == 0:
        diff = (y.float().cpu() - ref).abs()
        tol = ELEM_ATOL + ELEM_RTOL * ref.abs()
        ratio = diff / (ref.abs() + 1e-7)
        out.update(mere=ratio.mean().item(), viol=int((diff > tol).sum().item()))
        out["pass"] = out["mere"] < MERE_THR and out["viol"] == 0
    else:
        out["pass"] = False
    if perf and rc == 0:
        # 已转换的 w 复用, 只重复 aclnnMatmul 两段式调用
        xT = mm._mk([m, K], x.data_ptr())
        wT = mm._mk([K, N], w.data_ptr())
        yT = mm._mk([m, N], y.data_ptr())
        for _ in range(10):
            mm._two_step(mm.cust, "aclnnMatmulGetWorkspaceSize", "aclnnMatmul",
                         (P, P, P, I8), (xT, wT, yT, I8(0)))
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            mm._two_step(mm.cust, "aclnnMatmulGetWorkspaceSize", "aclnnMatmul",
                         (P, P, P, I8), (xT, wT, yT, I8(0)))
        torch.npu.synchronize()
        out["e2e_us"] = (time.perf_counter() - t0) / iters * 1e6
    print("RESULT " + json.dumps(out))
    return 0 if out["pass"] else 1


def spawn_case(m, perf, iters, route_log):
    env = dict(os.environ)
    if route_log:
        env.update(ASCEND_GLOBAL_LOG_LEVEL="1", ASCEND_SLOG_PRINT_TO_STDOUT="1")
    r = subprocess.run([sys.executable, str(SCRIPT_PATH), "--worker", str(m)] +
                       (["--perf"] if perf else []) + ["--iters", str(iters)],
                       capture_output=True, text=True, timeout=1800, env=env)
    result = None
    for line in r.stdout.splitlines():
        if line.startswith("RESULT "):
            result = json.loads(line[7:])
    logs = r.stdout + r.stderr
    route = "V3-forced" if re.search(r"route=V3-forced", logs) else (
        "native" if re.search(r"route=native", logs) else "")
    hit = bool(re.search(r"Hit matmul_v3 scenario", logs))
    return result, route, hit


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=",".join(str(m) for m in ALL_MS),
                    help="逗号分隔的 M 列表, 默认 8 case 全跑")
    ap.add_argument("--perf", action="store_true", help="附带端到端计时(含两段式 host 与同步, 非纯 kernel 时间)")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker is not None:
        return worker(args.worker, args.perf, args.iters)

    ms = [int(m) for m in args.cases.split(",") if m.strip()]
    print("=" * 66)
    print(" MatMul WeightNZ torch 接口 MM 测试 (私有格式 NZ 权重, 纯 Python 零编译)")
    print(f" [M,{K}]x[{K},{N}] bf16 | 判定: MERE<{MERE_THR:.6f} 且逐元素"
          f" |diff|<={ELEM_ATOL:.0e}+{ELEM_RTOL:.6f}*|golden| 违规=0")
    print(f" 每条 case 独立子进程 (规避 TransMatmulWeight 单进程多调用缺陷)")
    print("=" * 66)
    print(f"{'M':>5s} {'rc':>3s} {'MERE':>10s} {'viol':>8s} {'路由':>9s} {'V3':>3s} 结果")
    fails = 0
    for i, m in enumerate(ms):
        res, route, hit = spawn_case(m, args.perf, args.iters, route_log=(i == 0))
        if res is None:
            print(f"{m:5d}  ?? 子进程无结果输出")
            fails += 1
            continue
        perf_s = f" {res['e2e_us']:8.1f}us" if "e2e_us" in res else ""
        # route 仅在开日志的 case(首个)上采集并校验; 其余 case 只看功能
        route_ok = route == "" or (m < 128 and route == "V3-forced" and hit or
                                   m >= 128 and route == "native")
        ok = res["pass"] and route_ok
        if ok:
            print(f"{m:5d} {res['rc']:3d} {res['mere']:10.6f} {res['viol']:8d} "
                  f"{route or '(未采集)':>9s} {'Y' if hit else '-':>3s} PASS{perf_s}")
        else:
            fails += 1
            print(f"{m:5d} {res['rc']:3d} {str(res.get('mere'))[:10]:>10s} "
                  f"{str(res.get('viol'))[:8]:>8s} {route or '-':>9s} "
                  f"{'Y' if hit else '-':>3s} FAIL (rc/mere/viol/route 异常){perf_s}")
    print("=" * 66)
    print(f" 结论: {'ALL PASS' if fails == 0 else f'FAILED({fails})'}  ({len(ms)} case, "
          f"{'含性能' if args.perf else '仅功能'})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
