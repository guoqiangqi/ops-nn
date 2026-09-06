#!/usr/bin/env python3
"""FfnWorkerBatching NPU 侧性能取数 + 与 A100 竞品 baseline 对齐算 G/N。

竞品 baseline（`05_test_result/performance/` 的明细）是 A100 上 torch 的 eager 分解，
每例 17 次 kernel launch（argsort + gather + histogram）；NPU 侧是**一个融合 kernel**。
G/N = 竞品耗时 / NPU 耗时，量的就是融合收益。

NPU 取数用驱动的 `--repeat N`：先跑一次做 warmup，再重复 N 次取均值（stream 同步后计时）。

用法:
    python3 run_perf.py --bin <test_aclnn_ffn_v> --baseline <竞品 case_summary.csv> [--repeat 20]
"""
import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

# NPU 侧取**设备侧 kernel 时间**(msprof op_summary 的 Task Duration),
# 才与竞品 baseline 的 kernel_total_us 同口径。
# ⚠️ 用驱动内 wall-clock 重复循环测是错的:aclnn 两段式 API 的 executor 被首次调用消费,
#    重复调用测到的是固定开销(实测每例恒 ~544000us,与 shape 无关,比真值大 3 万倍)。
# ⚠️ msprof 导出依赖 _ctypes,buildtools 的 python 该模块是坏的,PATH 里必须把可用 python 放前面。
import glob, shutil, tempfile
DTYPE2TD = {"fp16": 0, "bf16": 1, "int8": 2}


def parse_shape(s):
    """竞品 shape 形如 '[8192,4096]' → (Y, H)。"""
    m = re.findall(r"\d+", s or "")
    return (int(m[0]), int(m[1])) if len(m) >= 2 else (None, None)


def factor(Y, k_pref=(9, 8, 4, 3, 2, 1)):
    """把 Y 分解成 A*BS*K:K 取常见 topK+1,BS 取 8 的倍数,A 补齐。"""
    for K in k_pref:
        if Y % K:
            continue
        rest = Y // K
        for BS in (8, 16, 32, 4, 2, 1):
            if rest % BS == 0 and rest // BS <= 1024:
                return rest // BS, BS, K
    return Y, 1, 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--baseline", default="", help="竞品 case_summary.csv")
    ap.add_argument("--out", default="perf_result.csv")
    ap.add_argument("--python-bin", dest="python_bin", default="/root/miniconda3/bin",
                    help="msprof 导出所需的可用 python 所在目录(buildtools 的 _ctypes 是坏的)")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 例(调试用)")
    ap.add_argument("--cases", default="", help="外部用例集 JSON,只取 NPU 侧耗时")
    ap.add_argument("--geir", action="store_true",
                    help="被测的是 GE 图驱动:它按 FFN_* 环境变量取参,不吃命令行,故用包装脚本拉起")
    ap.add_argument("--from-scenarios", action="store_true",
                    help="不吃竞品 baseline,改为对 run_scenarios.scenarios() 的用例集逐例取 NPU 耗时"
                         "(供 invoke_path 档的 npu_perf_us 列;竞品数由 GPU 腿单独出)")
    ap.add_argument("--cann", default="/home/developer/Ascend/cann-9.1.0")
    ap.add_argument("--vendor", default="custom_transformer")
    a = ap.parse_args()

    v = f"{a.cann}/opp/vendors/{a.vendor}"
    _lib = [f"{a.cann}/lib64", f"{v}/op_api/lib",
            "/usr/local/Ascend/driver/lib64/driver", "/usr/local/Ascend/driver/lib64"]
    if "--geir" in sys.argv:      # GE 建图要起 TBE 内嵌解释器,配套 libpython 必须在最前
        _lib.insert(0, "/opt/buildtools/python-3.12.9/lib")
    env = {**os.environ, "ASCEND_CUSTOM_OPP_PATH": v, "LD_LIBRARY_PATH": ":".join(_lib)}

    if a.cases:
        # 吃外部用例集(JSON: [[tag, params], ...]),用于网络形态之外的泛化集与 invoke_path 集。
        # 竞品耗时由 A100 侧另跑,这里只取 NPU 侧,G/N 在合表时算。
        import json
        base = [{"case_id": tag, "shape": f"[{q['a'] * q['bs'] * q['k']},{q['h']}]",
                 "dtype": {0: "fp16", 1: "bf16", 2: "int8"}[q["token_dtype"]],
                 "kernel_total_us_avg": "1", "_p": q}
                for tag, q in json.load(open(a.cases, encoding="utf-8"))]
    elif a.from_scenarios:
        sys.path.insert(0, str(Path(__file__).parent))
        from run_scenarios import scenarios
        base = [{"case_id": tag, "shape": f"[{p['a'] * p['bs'] * p['k']},{p['h']}]",
                 "dtype": {0: "fp16", 1: "bf16", 2: "int8"}[p["token_dtype"]],
                 "kernel_total_us_avg": "1",          # 占位:本模式只取 NPU 侧,G/N 由外部合竞品腿算
                 "_p": p} for tag, p in scenarios(False)]
    else:
        base = list(csv.DictReader(open(a.baseline, encoding="utf-8-sig")))
    if a.limit:
        base = base[:a.limit]

    rows, ok, skip = [], 0, 0
    for b in base:
        Y, H = parse_shape(b.get("shape"))
        td = DTYPE2TD.get((b.get("dtype") or "").strip().lower())
        gpu_us = float(b.get("kernel_total_us_avg") or 0)
        if not Y or not H or td is None or gpu_us <= 0:
            skip += 1
            continue
        if b.get("_p"):
            q = b["_p"]
            A, BS, K = q["a"], q["bs"], q["k"]
            if a.geir:
                # GE 图驱动读 FFN_* 环境变量,msprof 只接受一个可执行,故落一个包装脚本
                # 文件名必须纯 ASCII:msprof 对 --application 的 appName 有字符限制,
                #                 用例名里带中文会被判 invalid appName。
                wrap = Path(tempfile.gettempdir()) / f"geir_perf_{abs(hash(b['case_id'])) % 10**8}.sh"
                wrap.write_text(
                    "#!/bin/bash\n"
                    f"export FFN_A={A} FFN_M={q['m']} FFN_BS={BS} FFN_K={K} FFN_H={q['h']} "
                    f"FFN_E={q['e']} FFN_TD={q['token_dtype']} FFN_NS={q['need_schedule']}\n"
                    f"exec {a.bin} 0\n")
                wrap.chmod(0o755)
                app = str(wrap)
            else:
                app = (f"{a.bin} --a {A} --m {q['m']} --bs {BS} --k {K} --h {q['h']} --e {q['e']} "
                       f"--token_dtype {q['token_dtype']} --need_schedule {q['need_schedule']}")
        else:
            A, BS, K = factor(Y)
            app = (f"{a.bin} --a {A} --bs {BS} --k {K} --h {H} --e 8 "
                   f"--token_dtype {td} --need_schedule 0")
        npu_us = None
        with tempfile.TemporaryDirectory() as prof:
            penv = {**env, "PATH": a.python_bin + ":" + env.get("PATH", "")}
            try:
                subprocess.run([f"{a.cann}/bin/msprof", f"--application={app}",
                                f"--output={prof}"], capture_output=True, text=True,
                               timeout=900, env=penv)
                subprocess.run([f"{a.cann}/bin/msprof", "--export=on", f"--output={prof}"],
                               capture_output=True, text=True, timeout=900, env=penv)
                for f in glob.glob(f"{prof}/**/op_summary*.csv", recursive=True):
                    for x in csv.DictReader(open(f, encoding="utf-8-sig")):
                        # GE 图里是节点名 ffn_worker_batching(小写),aclnn 里是算子类型 FfnWorkerBatching,故大小写不敏感
                        if "ffn" in (x.get("Op Name") or "").lower():
                            npu_us = float(x["Task Duration(us)"])
                            break
                    if npu_us:
                        break
            except subprocess.TimeoutExpired:
                pass
        # 量级合理性:批跑时曾偶发拿到缺失或陈旧的 op_summary(同一例单跑稳定 ±1.2%,
        # 批跑里出过 NPU_FAIL 与 1306612us)。故按等效带宽兜一道——超出硬件可能或慢得离谱
        # 就地判为取数失败(记 NPU_FAIL),由调用方重跑该例——宁可显式失败,也不让脏值静默进交付件。
        if npu_us is not None and Y and H:
            gb = Y * H * 2 * 2 / 1e9
            bw = gb / (npu_us / 1e6) if npu_us > 0 else 0
            if bw > 4000 or (gb > 0.01 and bw < 0.5):
                print(f"  [复测] {b['case_id']} 首测 {npu_us:.3f}us 等效带宽 {bw:.0f}GB/s 不合理")
                npu_us = None
        if npu_us is None:
            rows.append([b["case_id"], f"{Y}x{H}", b.get("dtype"), A, BS, K,
                         f"{gpu_us:.3f}", "", "", "NPU_FAIL"])
            skip += 1
            continue
        rows.append([b["case_id"], f"{Y}x{H}", b.get("dtype"), A, BS, K,
                     f"{gpu_us:.3f}", f"{npu_us:.3f}", f"{gpu_us / npu_us:.3f}", "OK"])
        ok += 1
        print(f"  {b['case_id']:10s} {Y}x{H:<6} {b.get('dtype'):5s} "
              f"GPU {gpu_us:9.3f}us  NPU {npu_us:9.3f}us  G/N {gpu_us / npu_us:7.3f}")

    gn = sorted(float(x[8]) for x in rows if x[9] == "OK")
    med = gn[len(gn) // 2] if gn else 0
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "shape(Y×H)", "dtype", "A", "BS", "K",
                    "竞品_us(A100)", "NPU_us", "G/N", "状态"])
        w.writerows(rows)
    print(f"\n合计 {len(rows)} 例:取数成功 {ok} / 跳过或失败 {skip}"
          f"{f';G/N 中位 {med:.2f}(范围 {gn[0]:.2f}~{gn[-1]:.2f})' if gn else ''}  ->  {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
