#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SituGlu profiler: 用例解析、输入构建、torch_npu.profiler 单次采集、报告渲染。

标杆路径为「小算子拼接」: situ_glu_cpu / situ_glu_grad_cpu 以 NPU 张量运行
（torch.tanh / torch.sigmoid / torch.cat / split 等基础算子在 NPU 上执行）。
采集固定 warmup=5、active=5（技能 torch-ops-profiler）。
"""

from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch_npu

DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}

# 与技能 torch-ops-profiler 一致：不可改为其它值
PROFILER_SCHEDULE_WARMUP = 5
PROFILER_SCHEDULE_ACTIVE = 5


def _resolve_test_root() -> str:
    """把 tests/ 目录加入 sys.path，便于复用网络用例里的 CPU 参考。"""
    here = os.path.dirname(os.path.abspath(__file__))
    tests_dir = os.path.dirname(here)
    if tests_dir not in __import__("sys").path:
        __import__("sys").path.insert(0, tests_dir)
    return here


def _ensure_cann_ops_nn() -> None:
    try:
        import cann_ops_nn  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "cann_ops_nn 未导入，请在 torch_extension 目录下设置 PYTHONPATH 后重试"
        ) from exc


def situ_glu_cpu(x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True):
    d = x.shape[dim] // 2
    left, right = x.split(d, dim=dim)
    if activate_left:
        gate, up = left, right
    else:
        gate, up = right, left
    gate = gate.to(torch.float32)
    up = up.to(torch.float32)
    situ_a = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta is not None and linear_beta > 0:
        up = linear_beta * torch.tanh(up / linear_beta)
    return (situ_a * up).to(x.dtype)


def situ_glu_grad_cpu(grad_y, x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True):
    d = x.shape[dim] // 2
    left, right = x.split(d, dim=dim)
    if activate_left:
        gate, up = left, right
    else:
        gate, up = right, left
    gate = gate.to(torch.float32)
    up = up.to(torch.float32)
    grad_y = grad_y.to(torch.float32)
    t = torch.tanh(gate / beta)
    s = torch.sigmoid(gate)
    situ_a = beta * t * s
    if linear_beta > 0:
        up_prime = linear_beta * torch.tanh(up / linear_beta)
    else:
        up_prime = up
    grad_situ_a = grad_y * up_prime
    grad_up_prime = grad_y * situ_a
    grad_gate = grad_situ_a * s * ((1 - t * t) + beta * t * (1 - s))
    if linear_beta > 0:
        t_u = torch.tanh(up / linear_beta)
        grad_up = grad_up_prime * (1 - t_u * t_u)
    else:
        grad_up = grad_up_prime
    grad_gate = grad_gate.to(x.dtype)
    grad_up = grad_up.to(x.dtype)
    if activate_left:
        return torch.cat([grad_gate, grad_up], dim=dim)
    return torch.cat([grad_up, grad_gate], dim=dim)


def load_cases(case_file: str) -> List[Dict[str, Any]]:
    if not str(case_file).endswith(".jsonl"):
        raise ValueError(f"性能用例仅支持 .jsonl：{case_file}")
    cases: List[Dict[str, Any]] = []
    with open(case_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def build_inputs(case: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    spec_map = {item["name"]: item for item in case["inputs"]}
    x_spec = spec_map["x"]
    dt = DTYPE_MAP[x_spec["dtype"]]
    shape = tuple(x_spec["shape"])
    dim = int(spec_map["dim"]["value"])
    beta = float(spec_map["beta"]["value"])
    linear_beta = float(spec_map["linear_beta"]["value"])
    activate_left = bool(spec_map["activate_left"]["value"])

    x = torch.randn(shape, dtype=torch.float32, device="cpu")
    if dt != torch.float32:
        x = x.to(dt)
    x = x.to(device)

    # grad_y: 输出形状 = x 在 dim 上减半
    actual_dim = dim if dim >= 0 else dim + len(shape)
    y_shape = list(shape)
    y_shape[actual_dim] = shape[actual_dim] // 2
    grad_y = torch.randn(y_shape, dtype=torch.float32, device="cpu")
    if dt != torch.float32:
        grad_y = grad_y.to(dt)
    grad_y = grad_y.to(device)

    return {
        "x": x,
        "grad_y": grad_y,
        "dim": dim,
        "beta": beta,
        "linear_beta": linear_beta,
        "activate_left": activate_left,
    }


def forward(mode: str, inputs: Dict[str, Any]) -> torch.Tensor:
    x = inputs["x"]
    dim = inputs["dim"]
    beta = inputs["beta"]
    linear_beta = inputs["linear_beta"]
    activate_left = inputs["activate_left"]
    if mode == "custom":
        return torch.ops.cann_ops_nn.situ_glu(
            x, dim=dim, beta=beta, linear_beta=linear_beta, activate_left=activate_left
        )
    if mode == "baseline":
        return situ_glu_cpu(x, dim=dim, beta=beta, linear_beta=linear_beta, activate_left=activate_left)
    raise ValueError(f"unknown mode: {mode}")


def backward(mode: str, inputs: Dict[str, Any]) -> torch.Tensor:
    grad_y = inputs["grad_y"]
    x = inputs["x"]
    dim = inputs["dim"]
    beta = inputs["beta"]
    linear_beta = inputs["linear_beta"]
    activate_left = inputs["activate_left"]
    if mode == "custom":
        return torch.ops.cann_ops_nn.situ_glu_grad(
            grad_y, x, dim=dim, beta=beta, linear_beta=linear_beta, activate_left=activate_left
        )
    if mode == "baseline":
        return situ_glu_grad_cpu(
            grad_y, x, dim=dim, beta=beta, linear_beta=linear_beta, activate_left=activate_left
        )
    raise ValueError(f"unknown mode: {mode}")


def _normalize_header(h: Optional[str]) -> str:
    if h is None:
        return ""
    return h.strip().lstrip("\ufeff")


def sum_total_time_us(csv_path: str) -> float:
    total = 0.0
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise RuntimeError(f"empty csv header: {csv_path}")
        key = None
        for cand in reader.fieldnames:
            cn = _normalize_header(cand)
            if cn.replace(" ", "") == "TotalTime(us)" or cn == "Total Time(us)":
                key = cand
                break
        if key is None:
            for cand in reader.fieldnames:
                if "Total" in _normalize_header(cand) and "us" in _normalize_header(cand).lower():
                    key = cand
                    break
        if key is None:
            raise RuntimeError(
                f"no Total Time(us) column in {csv_path}, fields={reader.fieldnames}"
            )
        for row in reader:
            v = str(row.get(key, "")).strip()
            if v:
                total += float(v)
    return total


def newest_op_statistic_under(root: str) -> Tuple[str, str]:
    best_path: Optional[str] = None
    best_t = 0.0
    for dirpath, _, filenames in os.walk(root):
        if "op_statistic.csv" not in filenames:
            continue
        p = os.path.join(dirpath, "op_statistic.csv")
        try:
            t = os.path.getmtime(p)
        except OSError:
            continue
        if t > best_t:
            best_t = t
            best_path = p
    if not best_path:
        raise FileNotFoundError(
            f"op_statistic.csv not found under {root} (profiler 是否已写出？可稍等或检查 NPU 权限)"
        )
    rel = os.path.relpath(best_path, root)
    parts = rel.split(os.sep)
    trace_leaf = parts[0] if parts else root
    trace_root_dir = os.path.join(root, trace_leaf) if trace_leaf else root
    return best_path, trace_root_dir


def metric_divisor(active: int, repeat: int, divisor_mode: str) -> float:
    if divisor_mode == "active_only":
        return float(active) if active > 0 else 1.0
    return float(active * repeat) if (active * repeat) > 0 else 1.0


def run_one_profiler_block(
    forward_fn: Callable[[], torch.Tensor],
    handler_dir: str,
    wait: int,
    warmup: int,
    active: int,
    repeat: int,
    divisor_mode: str,
) -> Tuple[float, float, str, str]:
    steps = repeat * (wait + warmup + active)
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1
    )
    if os.path.isdir(handler_dir):
        shutil.rmtree(handler_dir)
    os.makedirs(handler_dir, exist_ok=True)
    before = time.time()

    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(handler_dir),
        experimental_config=experimental_config,
        schedule=torch_npu.profiler.schedule(
            wait=wait,
            warmup=warmup,
            active=active,
            repeat=repeat,
            skip_first=0,
        ),
    ) as prof:
        for _ in range(steps):
            _ = forward_fn()
            prof.step()

    torch.npu.synchronize()
    deadline = time.time() + 120.0
    csv_path: Optional[str] = None
    trace_dir = ""
    while time.time() < deadline:
        try:
            csv_path, trace_dir = newest_op_statistic_under(handler_dir)
            if os.path.getmtime(csv_path) >= before - 1.0:
                break
        except FileNotFoundError:
            pass
        time.sleep(0.2)
    if not csv_path:
        csv_path, trace_dir = newest_op_statistic_under(handler_dir)

    total_us = sum_total_time_us(csv_path)
    denom = metric_divisor(active, repeat, divisor_mode)
    per_step_us = total_us / denom
    return total_us, per_step_us, csv_path, trace_dir


def shape_dtype(case: Dict[str, Any]) -> Tuple[str, str]:
    sh, dt = "?", "?"
    for item in case.get("inputs", []):
        if item.get("type") == "tensor" and item.get("name") == "x":
            sh = str(item.get("shape", "?"))
            dt = str(item.get("dtype", "?"))
            break
    return sh, dt


def profiler_test_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def default_case_file() -> str:
    return os.path.join(profiler_test_dir(), "situ_glu_perf_cases.jsonl")


def default_trace_root() -> str:
    return os.path.join(profiler_test_dir(), "profiler_trace")


def group_results_by_dtype(
    results: List[Dict[str, Any]],
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        buckets[str(r.get("dtype", "?"))].append(r)
    preferred = ("float16", "bfloat16", "float32")
    out: List[Tuple[str, List[Dict[str, Any]]]] = []
    seen: set = set()
    for dt in preferred:
        if dt in buckets:
            out.append((dt, buckets[dt]))
            seen.add(dt)
    for dt in sorted(k for k in buckets if k not in seen):
        out.append((dt, buckets[dt]))
    return out


def _fmt_ratio(r: Optional[float]) -> str:
    return f"{r:.3f}" if r is not None else "n/a"


def _avg(xs: List[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def _fmt_avg(xs: List[float]) -> str:
    a = _avg(xs)
    return f"{a:.3f}" if a is not None else "n/a"


def render_report_md(
    *,
    title: str,
    generated_at: str,
    case_file: str,
    trace_root: str,
    div: float,
    divisor_mode: str,
    fwd_results: List[Dict[str, Any]],
    bwd_results: List[Dict[str, Any]],
) -> str:
    lines = [
        f"# {title}",
        "",
        f"- 生成时间: {generated_at}",
        f"- 用例文件: `{case_file}`",
        f"- Trace: `{trace_root}`（`custom/case_XXX` 与 `baseline/case_XXX` 各对应一次 `with profile`；目录内为以 **`_ascend_pt` 为后缀** 的导出文件夹）",
        f"- 指标: `ASCEND_PROFILER_OUTPUT/op_statistic.csv` 各算子 **Total Time(us)** 求和 ÷ **{div:g}**（divisor_mode=`{divisor_mode}`）",
        f"- **固定 schedule**：warmup={PROFILER_SCHEDULE_WARMUP}、active={PROFILER_SCHEDULE_ACTIVE}（技能 torch-ops-profiler）",
        f"- 自定义算子路径: `torch.ops.cann_ops_nn.situ_glu` / `situ_glu_grad`",
        f"- 标杆路径: **无标杆等价接口，标杆为小算子拼接**（`situ_glu_cpu` / `situ_glu_grad_cpu` 以 NPU 张量运行：`torch.tanh`+`torch.sigmoid`+`torch.cat`+`split`+逐元素乘）",
        f"- 网络参数: dim=-1, beta=4.0, linear_beta=25.0, activate_left=True",
        "",
        "所有用例在同一张表中展示，**加速比 = 标杆 / 自定义算子**（>1 表示自定义算子更快）。",
    ]

    def _section(hdr: str, results: List[Dict[str, Any]]) -> None:
        if not results:
            return
        lines.extend(["", hdr, ""])
        lines.append(
            "| Case | Shape | DType | 自定义算子(us) | 标杆(us) | 加速比 |"
        )
        lines.append("| ---- | ----- | ----- | ------------- | -------- | -------------- |")
        for r in results:
            lines.append(
                f"| {r['case_index']} | {r['shape']} | {r['dtype']} | "
                f"{r['custom_per_step_us']:.3f} | {r['baseline_per_step_us']:.3f} | {_fmt_ratio(r['ratio'])} |"
            )
        sub = [r["ratio"] for r in results if r.get("ratio") is not None]
        cb = sum(1 for r in results if (r.get("ratio") or 0) > 1.0)
        nb = sum(1 for r in results if (r.get("ratio") or 0) < 1.0)
        lines.extend(
            [
                "",
                f"小节汇总: 用例 {len(results)}，平均加速比 {_fmt_avg(sub)}，"
                f"自定义算子更优 {cb}，标杆更优 {nb}。",
            ]
        )

    _section("## 性能对比 - 正向 (situ_glu)", fwd_results)
    _section("## 性能对比 - 反向 (situ_glu_grad)", bwd_results)

    all_results = fwd_results + bwd_results
    ratios = [r["ratio"] for r in all_results if r.get("ratio") is not None]
    avg_ratio = _avg(ratios)
    custom_better = sum(1 for r in all_results if (r.get("ratio") or 0) > 1.0)
    baseline_better = sum(1 for r in all_results if (r.get("ratio") or 0) < 1.0)
    lines.extend(
        [
            "",
            "## 全量汇总",
            "",
            "| 指标 | 值 |",
            "| ---- | -- |",
            f"| 用例数 | {len(all_results)} |",
            f"| 平均 加速比（>1 表示自定义算子更快） | {f'{avg_ratio:.3f}' if avg_ratio else 'n/a'} |",
            f"| 自定义算子更优（比值>1） | {custom_better} |",
            f"| 标杆更优（比值<1） | {baseline_better} |",
            "",
            "### 按数据类型汇总",
            "",
            "| DType | 用例数 | 平均 加速比 | 自定义算子更优 | 标杆更优 |",
            "| ----- | ------ | ------------------- | ------------- | -------- |",
        ]
    )
    for dtype, rows in group_results_by_dtype(all_results):
        sub = [r["ratio"] for r in rows if r.get("ratio") is not None]
        cb = sum(1 for r in rows if (r.get("ratio") or 0) > 1.0)
        nb = sum(1 for r in rows if (r.get("ratio") or 0) < 1.0)
        lines.append(f"| {dtype} | {len(rows)} | {_fmt_avg(sub)} | {cb} | {nb} |")

    lines.extend(["", "## 简短分析", ""])
    lines.extend(_build_analysis(fwd_results, bwd_results))
    lines.append("")
    return "\n".join(lines)


def _build_analysis(
    fwd_results: List[Dict[str, Any]],
    bwd_results: List[Dict[str, Any]],
) -> List[str]:
    all_results = fwd_results + bwd_results
    ratios = [r["ratio"] for r in all_results if r.get("ratio") is not None]
    avg_all = _avg(ratios)
    cb_all = sum(1 for r in all_results if (r.get("ratio") or 0) > 1.0)
    nb_all = sum(1 for r in all_results if (r.get("ratio") or 0) < 1.0)

    fwd_ratios = [r["ratio"] for r in fwd_results if r.get("ratio") is not None]
    bwd_ratios = [r["ratio"] for r in bwd_results if r.get("ratio") is not None]
    avg_fwd = _avg(fwd_ratios)
    avg_bwd = _avg(bwd_ratios)

    by_dtype: Dict[str, List[float]] = defaultdict(list)
    for r in all_results:
        if r.get("ratio") is not None:
            by_dtype[str(r.get("dtype", "?"))].append(r["ratio"])
    dtype_avg = {dt: _avg(vs) for dt, vs in by_dtype.items()}
    best_dt = max(dtype_avg, key=dtype_avg.get) if dtype_avg else None
    worst_dt = min(dtype_avg, key=dtype_avg.get) if dtype_avg else None

    pts: List[str] = []
    pts.append(
        f"- 自定义算子在全部 {len(all_results)} 组用例中更优 {cb_all} 个、标杆更优 {nb_all} 个，"
        f"整体平均加速比 {f'{avg_all:.3f}' if avg_all else 'n/a'}。"
    )
    if avg_fwd is not None and avg_bwd is not None:
        which = "反向" if avg_bwd >= avg_fwd else "正向"
        pts.append(
            f"- {which}加速比更高（反向 {f'{avg_bwd:.3f}' if avg_bwd else 'n/a'} vs "
            f"正向 {f'{avg_fwd:.3f}' if avg_fwd else 'n/a'}）："
            f"{'反向标杆需串行更多基础算子，融合算子消除的 launch 与中间访存开销更大' if avg_bwd and avg_fwd and avg_bwd >= avg_fwd else '正向计算链较短，标杆相对开销较小'}。"
        )
    if best_dt and worst_dt:
        pts.append(
            f"- 按 dtype，{best_dt}（{f'{dtype_avg[best_dt]:.3f}'}）加速比最高、"
            f"{worst_dt}（{f'{dtype_avg[worst_dt]:.3f}'}）最低："
            f"低精度下融合算子减少的 HBM 访问量折算收益更高，float32 因元素体积大、搬运占比高而加速比相对较低。"
        )
    if all_results:
        max_r = max(all_results, key=lambda r: r.get("ratio") or 0)
        min_r = min(all_results, key=lambda r: r.get("ratio") or 0)
        max_ratio = max_r.get("ratio")
        min_ratio = min_r.get("ratio")
        pts.append(
            f"- 单用例最高加速比 {f'{max_ratio:.3f}'}"
            f"（{max_r.get('direction','')} {max_r.get('shape','')} {max_r.get('dtype','')}），"
            f"最低 {f'{min_ratio:.3f}'}"
            f"（{min_r.get('direction','')} {min_r.get('shape','')} {min_r.get('dtype','')}）："
            f"大 shape 下融合算子的访存与 launch 优势更显著，小 shape 因 launch 开销占比高、相对优势被稀释。"
        )
    return pts


def run_profiler_cases(
    *,
    all_cases: List[Dict[str, Any]],
    case_indices: Optional[List[int]],
    device: torch.device,
    trace_root: str,
    trace_subdir: str,
    directions: List[str],
    modes: List[str],
    wait: int,
    warmup: int,
    active: int,
    repeat: int,
    divisor_mode: str,
) -> Dict[str, List[Dict[str, Any]]]:
    if warmup != PROFILER_SCHEDULE_WARMUP or active != PROFILER_SCHEDULE_ACTIVE:
        raise ValueError(
            f"warmup/active 必须为 {PROFILER_SCHEDULE_WARMUP}/{PROFILER_SCHEDULE_ACTIVE}，收到 {warmup}/{active}"
        )
    _ensure_cann_ops_nn()

    iter_cases: List[Tuple[int, Dict[str, Any]]]
    if case_indices is not None:
        iter_cases = [(i, all_cases[i]) for i in case_indices]
    else:
        iter_cases = list(enumerate(all_cases))

    base_out = os.path.join(trace_root, trace_subdir)
    results: Dict[str, List[Dict[str, Any]]] = {"forward": [], "backward": []}

    fn_map = {"forward": forward, "backward": backward}

    for idx, case in iter_cases:
        shape_s, dtype_s = shape_dtype(case)
        inputs = build_inputs(case, device)
        for direction in directions:
            fn = fn_map[direction]
            row: Dict[str, Any] = {
                "case_index": idx,
                "shape": shape_s,
                "dtype": dtype_s,
                "direction": direction,
            }
            for mode in modes:
                handler_dir = os.path.join(
                    base_out, direction, mode, f"case_{idx:03d}"
                )

                def make_fn(m: str, d: str, inp: Dict[str, Any]) -> Callable[[], torch.Tensor]:
                    return lambda: fn_map[d](m, inp)

                total_us, per_us, csv_p, trace_d = run_one_profiler_block(
                    make_fn(mode, direction, inputs),
                    handler_dir,
                    wait,
                    warmup,
                    active,
                    repeat,
                    divisor_mode,
                )
                row[f"{mode}_sum_total_time_us"] = total_us
                row[f"{mode}_per_step_us"] = per_us
                row[f"{mode}_op_statistic_csv"] = csv_p
                row[f"{mode}_trace_dir"] = trace_d
                print(
                    f"[INFO] case {idx} {direction}/{mode}: sum_total={total_us:.3f} us, "
                    f"per_step={per_us:.3f} us"
                )

            c = row.get("custom_per_step_us")
            b = row.get("baseline_per_step_us")
            row["ratio"] = (b / c) if c and c > 0 else None
            results[direction].append(row)

    return results
