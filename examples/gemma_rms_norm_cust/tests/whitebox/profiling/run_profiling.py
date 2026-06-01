#!/usr/bin/env python3
"""Per-case msprof profiling driver for gemma_rms_norm_cust whitebox suite.

For each runnable case (expect_failure=false) launches `msprof op` once wrapping
profile_harness, which itself issues n_launches kernel launches (idx 0 = warmup,
discarded; idx 1..n-1 = measure). Per launch we parse OpBasicInfo.csv (Task
Duration, Block Dim) and PipeUtilization.csv (aiv ratios averaged across active
blocks). Median over measure launches → one row per case. Error cases are listed
with dur=N/A. Output: whitebox_final_report.md in lamb_apply_weight_assign format.
"""
import csv
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
WB = os.path.dirname(HERE)
HARNESS = os.path.join(HERE, "build", "profile_harness")
CASES_JSON = os.path.join(WB, "cases.json")
REPORT = os.path.join(WB, "whitebox_final_report.md")
PROF_ROOT = os.path.join(HERE, "prof_runs")  # 700-perm parent
N_LAUNCHES = 6  # 1 warmup + 5 measure

DTYPE_MAP = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16"}


def shape_csv(s):
    if not s:
        return "-"
    return ",".join(str(d) for d in s)


def find_launch_dirs(opprof_root):
    """Return {idx:int -> dir} for the single kernel subdir under OPPROF_*."""
    out = {}
    for opprof in os.listdir(opprof_root):
        p = os.path.join(opprof_root, opprof)
        if not (opprof.startswith("OPPROF_") and os.path.isdir(p)):
            continue
        for kdir in os.listdir(p):
            kp = os.path.join(p, kdir)
            if not os.path.isdir(kp):
                continue
            for idx in os.listdir(kp):
                ip = os.path.join(kp, idx)
                if idx.isdigit() and os.path.isdir(ip):
                    out[int(idx)] = ip
    return out


def parse_basic(d):
    f = next((x for x in os.listdir(d) if x.startswith("OpBasicInfo") and x.endswith(".csv")), None)
    if not f:
        return None
    with open(os.path.join(d, f)) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    r = rows[0]
    dur_s, blk_s = r.get("Task Duration(us)", "NA"), r.get("Block Dim", "NA")
    if dur_s in ("NA", "", None) or blk_s in ("NA", "", None):
        return None
    try:
        return {"dur": float(dur_s), "blk": int(blk_s)}
    except ValueError:
        return None


def parse_pipe(d):
    """Average aiv ratios + aiv_time across active blocks."""
    f = next((x for x in os.listdir(d) if x.startswith("PipeUtilization") and x.endswith(".csv")), None)
    if not f:
        return None
    with open(os.path.join(d, f)) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None

    def col(r, k):
        try:
            return float(r[k])
        except (KeyError, ValueError, TypeError):
            return 0.0

    n = len(rows)
    return {
        "aiv": sum(col(r, "aiv_time(us)") for r in rows) / n,
        "vec": sum(col(r, "aiv_vec_ratio") for r in rows) / n * 100,
        "scalar": sum(col(r, "aiv_scalar_ratio") for r in rows) / n * 100,
        "mte2": sum(col(r, "aiv_mte2_ratio") for r in rows) / n * 100,
        "mte3": sum(col(r, "aiv_mte3_ratio") for r in rows) / n * 100,
    }


def profile_case(case_id, c):
    eps = c.get("epsilon", 1e-6)
    args = [
        HARNESS,
        DTYPE_MAP[c["dtype"]],
        shape_csv(c["x_shape"]),
        shape_csv(c["gamma_shape"]),
        repr(float(eps)),
        str(N_LAUNCHES),
    ]
    is_empty = (not c["x_shape"]) or any(d == 0 for d in c["x_shape"])

    # Probe 1: run harness directly (no msprof) to reliably capture crash / exit code.
    # msprof swallows the wrapped binary's stderr, so ACL errors are invisible there.
    probe = [HARNESS, args[1], args[2], args[3], args[4], "1"]
    try:
        pp = subprocess.run(probe, cwd=HERE, capture_output=True, text=True, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        return {"anomaly": "timeout"}
    m = re.search(r"ACL error (\d+)", (pp.stdout or "") + (pp.stderr or ""))
    if m:
        return {"anomaly": "crash", "err": m.group(1)}
    if pp.returncode != 0:
        return {"anomaly": "crash", "err": str(pp.returncode)}
    if is_empty:
        return {"anomaly": "empty_shortcircuit"}

    out_dir = os.path.join(PROF_ROOT, case_id)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, mode=0o700)
    cmd = [
        "msprof", "op",
        "--warm-up=0", "--launch-count=10",
        "--aic-metrics=PipeUtilization,BasicInfo",
        "--output=" + out_dir,
    ] + args
    try:
        subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=300, check=False)
    except subprocess.TimeoutExpired:
        shutil.rmtree(out_dir, ignore_errors=True)
        return {"anomaly": "timeout"}

    dirs = find_launch_dirs(out_dir)
    measure = sorted(i for i in dirs if i >= 1)  # discard idx 0 warmup
    rows = []
    for i in measure:
        b = parse_basic(dirs[i])
        p = parse_pipe(dirs[i])
        if b and p:
            rows.append({**b, **p})
    shutil.rmtree(out_dir, ignore_errors=True)
    if not rows:
        return {"anomaly": "no_data"}

    def med(k):
        return statistics.median(r[k] for r in rows)

    return {
        "blk": int(statistics.median(r["blk"] for r in rows)),
        "dur": med("dur"),
        "aiv": med("aiv"),
        "vec": med("vec"),
        "mte2": med("mte2"),
        "mte3": med("mte3"),
        "scalar": med("scalar"),
    }


def dominant(res):
    pipes = {"VEC": res["vec"], "MTE2": res["mte2"], "MTE3": res["mte3"], "SCALAR": res["scalar"]}
    return max(pipes, key=pipes.get)


def bound(res):
    m = res["mte2"]
    if m > 80:
        return "MTE2 BOUND"
    if 70 <= m <= 80 and m == max(res["vec"], res["mte2"], res["mte3"], res["scalar"]):
        return "MTE2 BOUND (weak)"
    if res["vec"] == max(res["vec"], res["mte2"], res["mte3"], res["scalar"]):
        return "VEC bound"
    return "mixed / no clear bound"


def main():
    with open(CASES_JSON) as fh:
        data = json.load(fh)
    cases = data if isinstance(data, list) else data["cases"]

    os.makedirs(PROF_ROOT, mode=0o700, exist_ok=True)

    gcount = defaultdict(int)
    results = []  # (case_id, case, res_or_None)
    runnable_total = sum(1 for c in cases if not c.get("expect_failure"))
    done = 0
    for c in cases:
        g = c.get("_group", "grp")
        gcount[g] += 1
        case_id = f"{g}_{gcount[g]:03d}"
        if c.get("expect_failure"):
            results.append((case_id, c, None))
            continue
        done += 1
        sys.stderr.write(f"[{done}/{runnable_total}] {case_id} {c['dtype']} {c['x_shape']}\n")
        sys.stderr.flush()
        res = profile_case(case_id, c)
        results.append((case_id, c, res))

    write_report(results, cases)


def write_report(results, cases):
    runnable = [(cid, c, r) for cid, c, r in results if not c.get("expect_failure")]
    errs = [(cid, c, r) for cid, c, r in results if c.get("expect_failure")]
    good = [(cid, c, r) for cid, c, r in runnable if r and "anomaly" not in r]
    crashes = [(cid, c, r) for cid, c, r in runnable if r and r.get("anomaly") == "crash"]
    empties = [(cid, c, r) for cid, c, r in runnable if r and r.get("anomaly") == "empty_shortcircuit"]
    anomalies = [(cid, c, r) for cid, c, r in runnable
                 if not r or (r.get("anomaly") and r["anomaly"] not in ("crash", "empty_shortcircuit"))]

    # sort table: dtype -> scale -> elem_count
    scale_ord = {"small": 0, "medium": 1, "large": 2}

    def sort_key(t):
        cid, c, r = t
        return (c.get("dtype", ""), scale_ord.get(c.get("scale", ""), 9), c.get("elem_count", 0))

    table_rows = sorted(runnable, key=sort_key)

    lines = []
    lines.append("# Whitebox Final Report")
    lines.append("")
    lines.append("> 本报告对 gemma_rms_norm_cust 算子（broadcast+reduce 复合）的 whitebox "
                 f"{len(cases)} 个用例（{len(runnable)} runnable + {len(errs)} error case）")
    lines.append("> 在真实 NPU（Ascend950PR / arch35 / regbase）上以**每用例独立 msprof 启动**方式采集 kernel 性能数据。")
    lines.append("")
    lines.append("## 1. 总体结果")
    lines.append("")
    lines.append(f"- 总用例数：**{len(cases)}**")
    lines.append(f"- Runnable（expect_failure=false）：**{len(runnable)}**")
    lines.append(f"- Error cases（expect_failure=true，跳过 profiling）：**{len(errs)}**")
    lines.append(f"- 成功采集到 kernel 性能数据的用例：**{len(good)}/{len(runnable)}**")
    lines.append(f"- ⛔ **kernel CRASH（ACL 507035）的用例：{len(crashes)}/{len(runnable)}**")
    lines.append(f"- 空 tensor aclnn 短路（无 kernel，预期）：{len(empties)}")
    lines.append(f"- 其他 anomaly（no_data/timeout）：{len(anomalies)}")
    lines.append("")
    if crashes:
        lines.append("> ⛔ **重大正确性发现**：v4 kernel 在 **{}/{} 个 runnable 用例上 device 崩溃（ACL 507035，AICORE 执行异常）**。"
                     "详见 §9 崩溃分析。`verify/RESULT.md` 的 8-case PASS 为**假绿**——其 fp32/fp16/bf16 用例全部使用 R∈{{16,32}}"
                     "（lane 对齐且极小），恰好避开两类崩溃触发条件。".format(len(crashes), len(runnable)))
        lines.append("")

    # group distribution
    lines.append("## 2. 用例分布")
    lines.append("")
    lines.append("| Group | 用例数 | dtype 分布 |")
    lines.append("|---|---:|---|")
    gstats = defaultdict(lambda: [0, Counter()])
    for cid, c, r in results:
        g = c.get("_group", "grp")
        gstats[g][0] += 1
        gstats[g][1][c.get("dtype", "n/a")] += 1
    for g in sorted(gstats):
        n, dc = gstats[g]
        dd = ", ".join(f"{k}:{v}" for k, v in sorted(dc.items()))
        lines.append(f"| {g} | {n} | {dd} |")
    lines.append("")

    # path coverage
    dt = Counter(c["dtype"] for cid, c, r in runnable)
    lines.append("## 3. 路径与场景覆盖")
    lines.append("")
    lines.append(f"- **dtype**：{', '.join(f'{k}×{v}' for k,v in sorted(dt.items()))}（runnable）；error 路径覆盖非法 dtype/shape 拒收")
    lines.append("- **RANK 模板**：rank4（rank∈{1,2,3,4}）+ rank8（rank∈{5,6,7,8}），TilingKey v4 = RANK∈{4,8}×isTailR∈{0,1}")
    lines.append("- **scale**：small <100K / medium 1M–20M / large 20M–50M")
    lines.append("- **data_range**：normal / zero / near_zero / extreme / with_inf / with_nan")
    lines.append("- **disputed_main**：部分轴 bcast / 同 shape / 全 scalar 边界")
    lines.append("- **epsilon_sweep**：epsilon=0.0 等边界")
    lines.append(f"- **error_cases**：{len(errs)} 个拒收路径（dtype/broadcast/rank 非法）")
    lines.append("")

    # method
    lines.append("## 4. msprof 采集方法")
    lines.append("")
    lines.append("**核心策略：每个 runnable case 独立启动一次 msprof，OPPROF 目录中的所有 launches 都属于同一个 case。**")
    lines.append("")
    lines.append("具体流程：")
    lines.append("")
    lines.append("1. 对每个 runnable case 执行：")
    lines.append("   ```bash")
    lines.append("   msprof op --warm-up=0 --launch-count=10 \\")
    lines.append("     --aic-metrics=PipeUtilization,BasicInfo \\")
    lines.append("     --output=<700-perm-dir> \\")
    lines.append("     ./build/profile_harness <dtype> <x_shape_csv> <gamma_shape_csv> <eps> 6")
    lines.append("   ```")
    lines.append("   harness 自身做 1 warmup + 5 measure → msprof 捕获 6 launches。")
    lines.append("2. 解析 `OPPROF_*/<bin_subdir>/<idx>/`：")
    lines.append("   - `OpBasicInfo.csv` → `Task Duration(us)` 和 `Block Dim`")
    lines.append("   - `PipeUtilization.csv` → `aiv_{vec,scalar,mte2,mte3}_ratio` / `aiv_time(us)`（按活跃 block 取均值）")
    lines.append("3. 丢弃 launch `idx==0`（warmup），对其余 launches 取**中位数**（n_measure=5）。")
    lines.append("4. 每 case 跑完即清理临时 prof 目录避免磁盘填满。")
    lines.append("")

    # full table
    lines.append(f"## 5. {len(cases)} case 完整 profiling 表")
    lines.append("")
    lines.append("排序：dtype → scale → elem_count。error case 标 dur=N/A。")
    lines.append("")
    lines.append("| case_id | group | dtype | x_shape | gamma_shape | elem_count | scale | blk | dur_us | aiv_us | vec% | mte2% | mte3% | scalar% | 主流水 |")
    lines.append("|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")

    # interleave error cases by elem position too; just append errors sorted by elem
    def fmt_run(cid, c, r):
        xs = shape_csv(c["x_shape"]).replace(",", "×")
        gs = shape_csv(c["gamma_shape"]).replace(",", "×")
        ec = c.get("elem_count", "")
        sc = c.get("scale", "")
        if not r or "anomaly" in r:
            a = r.get("anomaly", "no_data") if r else "no_data"
            mark = {"crash": "⛔ CRASH 507035", "empty_shortcircuit": "∅ empty(短路)",
                    "no_data": "⚠ no_data", "timeout": "⚠ timeout"}.get(a, f"⚠ {a}")
            return (f"| {cid} | {c.get('_group','')} | {c['dtype']} | {xs} | {gs} | {ec} | {sc} "
                    f"| N/A | N/A | N/A | N/A | N/A | N/A | N/A | {mark} |")
        return (f"| {cid} | {c.get('_group','')} | {c['dtype']} | {xs} | {gs} | {ec} | {sc} "
                f"| {r['blk']} | {r['dur']:.2f} | {r['aiv']:.2f} | {r['vec']:.1f} | {r['mte2']:.1f} "
                f"| {r['mte3']:.1f} | {r['scalar']:.1f} | {dominant(r)} |")

    for cid, c, r in table_rows:
        lines.append(fmt_run(cid, c, r))
    for cid, c, r in sorted(errs, key=lambda t: t[1].get("elem_count", 0)):
        xs = shape_csv(c["x_shape"]).replace(",", "×")
        gs = shape_csv(c["gamma_shape"]).replace(",", "×")
        note = c.get("_desc", c.get("note", ""))
        lines.append(f"| {cid} | {c.get('_group','')} | {c['dtype']} | {xs} | {gs} "
                     f"| {c.get('elem_count','')} | small | N/A | N/A | N/A | N/A | N/A | N/A | N/A | — {note} |")
    lines.append("")

    # block_dim distribution by scale
    lines.append("## 6. block_dim 分布（按 scale）")
    lines.append("")
    lines.append("| scale | n | blk 分布 (Counter) | dur_us 范围 |")
    lines.append("|---|---:|---|---|")
    by_scale = defaultdict(list)
    for cid, c, r in good:
        by_scale[c.get("scale", "?")].append(r)
    for sc in sorted(by_scale, key=lambda s: scale_ord.get(s, 9)):
        rs = by_scale[sc]
        blkc = Counter(x["blk"] for x in rs)
        blkstr = ", ".join(f"blk={k}: {v}" for k, v in sorted(blkc.items()))
        durs = [x["dur"] for x in rs]
        lines.append(f"| {sc} | {len(rs)} | {blkstr} | {min(durs):.2f} – {max(durs):.2f} us |")
    lines.append("")

    # dominant pipe distribution
    lines.append("## 7. 主流水分布")
    lines.append("")
    lines.append("| scale | MTE2 | VEC | MTE3 | SCALAR |")
    lines.append("|---|---:|---:|---:|---:|")
    pipe_tot = Counter()
    for sc in sorted(by_scale, key=lambda s: scale_ord.get(s, 9)):
        cc = Counter(dominant(x) for x in by_scale[sc])
        pipe_tot.update(cc)
        lines.append(f"| {sc} | {cc['MTE2']} | {cc['VEC']} | {cc['MTE3']} | {cc['SCALAR']} |")
    lines.append(f"| **TOTAL** | {pipe_tot['MTE2']} | {pipe_tot['VEC']} | {pipe_tot['MTE3']} | {pipe_tot['SCALAR']} |")
    lines.append("")

    # bound判定
    lines.append("## 8. Bound 类型判定")
    lines.append("")
    lines.append("依据各 pipeline ratio：")
    lines.append("")
    lines.append("- mte2_ratio > 80% → **MTE2 BOUND**")
    lines.append("- mte2_ratio 70–80% 且为最大 → **MTE2 BOUND (weak)**")
    lines.append("- vec_ratio 最大 → **VEC bound**")
    lines.append("- 其他 → mixed / no clear bound")
    lines.append("")
    lines.append("| Bound | 全量 | small | medium | large |")
    lines.append("|---|---:|---:|---:|---:|")
    bound_scale = defaultdict(lambda: Counter())
    bound_tot = Counter()
    for cid, c, r in good:
        b = bound(r)
        bound_scale[b][c.get("scale", "?")] += 1
        bound_tot[b] += 1
    for b in sorted(bound_tot, key=lambda x: -bound_tot[x]):
        sc = bound_scale[b]
        lines.append(f"| {b} | {bound_tot[b]} | {sc['small']} | {sc['medium']} | {sc['large']} |")
    lines.append("")

    # crash analysis
    lines.append("## 9. ⛔ Kernel 崩溃分析（ACL 507035）")
    lines.append("")

    def R_of(c):
        xs, gs = c["x_shape"], c["gamma_shape"]
        n = len(xs) - len(gs)
        r = 1
        for d in xs[n:]:
            r *= d
        return r

    lines.append(f"v4 kernel 在 **{len(crashes)}/{len(runnable)}** 个 runnable 用例上 device 崩溃。"
                 "经定向二分（profile_harness 直跑），崩溃**确定性**且呈两类独立触发模式：")
    lines.append("")
    lines.append("| 模式 | 触发条件 | 适用 dtype | 实测 | 疑似根因 |")
    lines.append("|---|---|---|---|---|")
    lines.append("| **M1 R 非 lane 对齐** | `R % lane != 0`（lane: fp32=8 / fp16·bf16=16） | 全部 | fp32 R=100/257/511 崩；fp16/bf16 R=17 崩；R 对齐则此模式不触发 | R 尾块未按 `CeilAlign(rValid, lane)` padding → ReduceSum 越界（对应 ISSUE-R4 / trap-006，device 实证）|")
    lines.append("| **M2 R 对齐但过大** | fp32：`R≥392`（实测 384 OK→392 崩）；bf16：`R≥~57344`（49152 OK→57344 崩）；fp16：本用例集 max R=44544 **未触发** | fp32 阈值极低；b16 阈值高 | fp32 R=768/1024 崩；bf16 R=57344/65536/89088 崩；bf16 R≤49152 OK；fp16 全 OK | fp32：单 chunk reduce tmp/cache buffer 在 R>384 越界（fp32 专属）；bf16：R≥~57344 ⇒ rLoopCnt≥~10 ⇒ cacheCount 触顶 5（ISSUE-R3 host 守卫未拦 → device 崩） |")
    lines.append("")
    lines.append("**为何 fp32 阈值（384）远低于 b16（~49152）**：fp32 无 cast，理应容量更大，实测反而 384 即崩 → 指向 fp32 专属 tiling/buffer 分配 bug（非纯容量），需 Phase 4-5 复核 reduce tmpBuf 在 fp32 下的 `rChunk`/`aChunk` 计算。fp32 安全窗口（lane 对齐 ∧ R≤384）在真实 RMSNorm 隐藏维（≥512）下几乎不可达，故本用例集 47/48 个 fp32 用例崩溃，仅 `disputed_main_009`（R=64）幸存。")
    lines.append("")
    lines.append("**verify 假绿溯源**：`verify/RESULT.md` 8 case 全部 R∈{16,32}（lane 对齐 ✓ 且 ≤384 ✓ 且单 chunk ✓），同时避开 M1 与 M2，故 8/8 PASS 不能代表 kernel 正确。")
    lines.append("")
    lines.append("崩溃用例清单（按 dtype/R）：")
    lines.append("")
    lines.append("| case_id | dtype | x_shape | R | 模式 |")
    lines.append("|---|---|---|---:|---|")
    for cid, c, r in sorted(crashes, key=lambda t: (t[1]["dtype"], R_of(t[1]))):
        R = R_of(c)
        lane = 8 if c["dtype"] == "float32" else 16
        mode = "M1" if R % lane != 0 else "M2"
        xs = shape_csv(c["x_shape"]).replace(",", "×")
        lines.append(f"| {cid} | {c['dtype']} | {xs} | {R} | {mode} |")
    lines.append("")

    if anomalies:
        lines.append("## 10. 其他异常用例（no_data/timeout）")
        lines.append("")
        for cid, c, r in anomalies:
            flag = r.get("anomaly", "no_data") if r else "no_data"
            lines.append(f"- `{cid}` {c['dtype']} {c['x_shape']} → {flag}")
        lines.append("")

    with open(REPORT, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    sys.stderr.write(f"\nReport written: {REPORT}\n")
    sys.stderr.write(f"good={len(good)} anomalies={len(anomalies)} errors={len(errs)}\n")


if __name__ == "__main__":
    main()
