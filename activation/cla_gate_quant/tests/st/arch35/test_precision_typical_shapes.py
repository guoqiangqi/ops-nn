#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
cla_gate_quant 精度测试 —— 典型 shape 全场景

用例 shape 来自同目录 `典型shape.csv`
（列: T,N,D,size_MB,类别,range_name,out_low,out_high,gate_low,gate_high,备注），
其余入参自动组合:

    axis         : dual(双轴)   / single(单轴)
    quant        : fp8(35=e5m2, 36=e4m3fn) / fp4(40=e2m1, 41=e1m2)
    input dtype  : bfloat16 / float16
    scale_alg    : fp8 -> {0,1};   fp4 -> {0}
    round_mode   : fp8 -> {rint};  fp4 -> {rint, floor, round}

其中 scale_alg / round_mode 的可选值按 dst_type 自动裁剪（依据 TTK general CSV
里实际存在的组合），因此不会产生非法组合。

不带任何参数时 = 跑全部场景（单轴+双轴 × FP8+FP4）。

对每个用例:
  1. 融合算子实现:
       cann_ops_nn.cla_gate_quant(...)
  2. 非融合的 NPU 小算子参考:
       sigmoid(gate) 加权 -> reshape [T,-1] -> npu_dynamic_mx_quant(_with_dual_axis)
  两份输出逐字节比较（row_data / row_scale / col_data / col_scale）。

测试结束后会生成结果 CSV，默认带时间戳，避免覆盖历史记录：
  cla_gate_quant_precision_<shape文件>_<YYYYmmdd_HHMMSS>.csv
结果 CSV 每行一个用例，包含状态、耗时、shape、通路参数、失败输出、mismatch
摘要、首次差异详情以及本次运行的汇总字段，方便保存记录和直接阅读/筛选。
也可以用 --report 指定固定路径，或传一个目录自动在目录内生成时间戳文件。

用法示例:
  # 全场景（默认）
  python test_precision_typical_shapes.py

  # 只看要跑多少用例，不执行
  python test_precision_typical_shapes.py --dry-run

  # 单轴 + FP4
  python test_precision_typical_shapes.py --axis single --quant fp4

  # 双轴 + FP8 + 只用 bf16
  python test_precision_typical_shapes.py --axis dual --quant fp8 --input-dtype bf16

  # 先小规模试跑
  python test_precision_typical_shapes.py --shape-limit 5 --limit 20

  # 只要 rint 取整，减小用例量
  python test_precision_typical_shapes.py --round-mode rint

  # 只跑 tiny range
  python test_precision_typical_shapes.py --range-name tiny

  # 只跑特殊值 block range
  python test_precision_typical_shapes.py \
    --range-name special_block_mix,special_gate

  # 只跑指定 case 名
  python test_precision_typical_shapes.py \
    --case-name ClaGateQuant_dual_bfloat16_e5m2_alg0_rint_T1_N64_D128
"""

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# torch / torch_npu / cann_ops_nn 只在真正执行用例时才导入，
# 这样 --dry-run（查看用例矩阵）不依赖 NPU 运行环境。
torch = None
torch_npu = None
cann_ops_nn = None


def _import_runtime():
    """延迟导入重量级运行依赖。"""
    global torch, torch_npu, cann_ops_nn
    if torch is not None:
        return
    import torch as _torch  # noqa: PLC0415
    import torch_npu as _torch_npu  # noqa: PLC0415
    import cann_ops_nn as _cann_ops_nn  # noqa: PLC0415
    torch, torch_npu, cann_ops_nn = _torch, _torch_npu, _cann_ops_nn


# --------------------------------------------------------------------------- #
# dtype / dst_type 映射
# --------------------------------------------------------------------------- #
FP8_DST_TYPES = (35, 36)          # 35: e5m2, 36: e4m3fn
FP4_DST_TYPES = (40, 41)          # 40: e2m1fn_x2, 41: e1m2fn_x2
DST_NAME = {35: "e5m2", 36: "e4m3fn", 40: "e2m1", 41: "e1m2"}

# 每个 dst_type 实际支持的 (scale_alg, round_mode)。
# 结论来自 ttk_kernel_cla_gate_quant_general.csv 中真实出现的组合:
#   FP8 : scale_alg 0/1, round_mode rint
#   FP4 : scale_alg 0,   round_mode rint/floor/round
SUPPORTED_ATTRS = {
    35: {"scale_alg": (0, 1), "round_mode": ("rint",)},
    36: {"scale_alg": (0, 1), "round_mode": ("rint",)},
    40: {"scale_alg": (0,), "round_mode": ("rint", "floor", "round")},
    41: {"scale_alg": (0,), "round_mode": ("rint", "floor", "round")},
}

INPUT_DTYPE_MAP = {"bf16": "bfloat16", "fp16": "float16"}

# shape CSV 没有 range 列时的默认输入范围（例如 典型shape.csv）。
# 泛化shape.csv 会自带 range_name / out_low / out_high / gate_low / gate_high。
DEFAULT_RANGES = {
    "out": (-2.0, 2.0),
    "gate": (-8.0, 8.0),
}

# 特殊值池：inf / -inf / 0 / -0 / nan，以及少量有限值。
SPECIAL_VALUES = (
    float("inf"),
    float("-inf"),
    float("nan"),
    0.0,
    -0.0,
    1.0,
    -1.0,
)
# 量化 block 异常值：只使用 inf/-inf/nan。
ABNORMAL_VALUES = (
    float("inf"),
    float("-inf"),
    float("nan"),
)
# range_name=special_block_mix 时按 32x32 宏块混合注入单异常/多异常；
# range_name=special_gate 时只注入 gate 前 32 个元素。

# 元素数超过该值时给出内存告警（0 表示不告警）
LARGE_CASE_ELEMS = 1 << 29  # 约 5.4e8


def _float8_dtype(dst_type):
    if dst_type == 35:
        return getattr(torch, "float8_e5m2", None) or getattr(torch_npu, "float8_e5m2", None)
    if dst_type == 36:
        return getattr(torch, "float8_e4m3fn", None) or getattr(torch_npu, "float8_e4m3fn", None)
    raise ValueError("FP4 should use torch_npu FP4 enum integers")


def _dst_torch_dtype(dst_type):
    """TTK/GE dst_type -> torch/torch_npu dtype 对象（给 golden 用）。"""
    if dst_type in (35, 36):
        return _float8_dtype(dst_type)
    if dst_type == 40:
        # torch_npu FP4 packed dtype enum, not GE dst_type 40.
        return 296
    if dst_type == 41:
        return 297
    raise ValueError(f"unsupported dst_type: {dst_type}")


def _dst_scalar_type(dst_type):
    """TTK/GE dst_type -> PTA ScalarType int enum（给融合算子用）。"""
    mapping = {
        35: 23,   # torch.float8_e5m2
        36: 24,   # torch.float8_e4m3fn
        40: 296,  # torch_npu.float4_e2m1fn_x2
        41: 297,  # torch_npu.float4_e1m2fn_x2
    }
    if dst_type not in mapping:
        raise ValueError(f"unsupported dst_type: {dst_type}")
    return mapping[dst_type]


# --------------------------------------------------------------------------- #
# golden：非融合小算子参考实现
# --------------------------------------------------------------------------- #
def _merge_inputs(global_out, local_out, global_gate_logits, local_gate_logits):
    """sigmoid(gate) 加权 -> reshape [T, -1]，与算子内部逻辑一致。"""
    orig_dtype = global_out.dtype
    if global_gate_logits.dim() == global_out.dim():
        # [T,N,1] (或旧的 [S,B,N,1]) -> [T,N]
        global_gate_logits = global_gate_logits.squeeze(-1)
        local_gate_logits = local_gate_logits.squeeze(-1)

    global_scale = torch.sigmoid(global_gate_logits.to(torch.float32)).unsqueeze(-1)
    local_scale = torch.sigmoid(local_gate_logits.to(torch.float32)).unsqueeze(-1)
    merged = (
        global_out.to(torch.float32) * global_scale
        + local_out.to(torch.float32) * local_scale
    ).to(orig_dtype)
    return merged.reshape(merged.shape[0], -1)


def _small_op_dual_axis(global_out, local_out, global_gate_logits, local_gate_logits, *,
                        scale_alg=1, dst_type=36, round_mode="rint"):
    """双轴 golden: npu_dynamic_mx_quant_with_dual_axis。"""
    merged = _merge_inputs(global_out, local_out, global_gate_logits, local_gate_logits)
    return torch_npu.npu_dynamic_mx_quant_with_dual_axis(
        merged,
        round_mode=round_mode,
        dst_type=_dst_torch_dtype(dst_type),
        scale_alg=scale_alg,
    )


def _small_op_single_axis(global_out, local_out, global_gate_logits, local_gate_logits, *,
                          scale_alg=1, dst_type=36, round_mode="rint"):
    """单轴 golden: 只做行方向量化，col_data/col_scale 返回空张量。"""
    merged = _merge_inputs(global_out, local_out, global_gate_logits, local_gate_logits)
    row_data, row_scale = torch_npu.npu_dynamic_mx_quant(
        merged,
        round_mode=round_mode,
        dst_type=_dst_torch_dtype(dst_type),
        scale_alg=scale_alg,
    )
    torch.npu.synchronize()
    col_data = torch.empty((0,), dtype=row_data.dtype, device=row_data.device)
    col_scale = torch.empty((0,), dtype=row_scale.dtype, device=row_scale.device)
    return row_data, row_scale, col_data, col_scale


def _small_op(global_out, local_out, gg, lg, *, dual_axis, scale_alg, dst_type, round_mode):
    if dual_axis:
        return _small_op_dual_axis(global_out, local_out, gg, lg,
                                   scale_alg=scale_alg, dst_type=dst_type,
                                   round_mode=round_mode)
    return _small_op_single_axis(global_out, local_out, gg, lg,
                                 scale_alg=scale_alg, dst_type=dst_type,
                                 round_mode=round_mode)


# --------------------------------------------------------------------------- #
# 输入构造 / 结果比较
# --------------------------------------------------------------------------- #
def _rand_tensor(gen, shape, low, high, dtype):
    if low == high:
        return torch.full(shape, low, dtype=dtype)
    return (torch.rand(shape, generator=gen, dtype=torch.float32) * (high - low) + low).to(dtype)


def _special_tiled(count, values, dtype, offset=0):
    """生成 count 个循环排列的特殊值，不限制 32。"""
    count = int(count)
    if count <= 0:
        return None
    values = tuple(values)
    seq = np.roll(np.asarray(values, dtype=np.float64), offset % len(values))
    tiled = np.resize(seq, (count,))
    return torch.tensor(tiled, dtype=dtype)


def _special_block(count, dtype, values=SPECIAL_VALUES):
    """生成最多 32 个循环排列的特殊值，用于 gate 局部注入。"""
    return _special_tiled(min(int(count), 32), values, dtype)


def _inject_gate_special(tensor):
    """在 gate 展平后的前 32 个元素注入特殊值，其余元素保持有限随机。"""
    flat = tensor.reshape(-1)
    count = min(32, flat.numel())
    special = _special_block(count, tensor.dtype)
    if special is not None:
        flat[:count] = special
    return tensor


def _inject_block_mix(tensor, n, d):
    """在同一个 tensor 内混合注入单异常和多异常 32 block。

    对每个 32x32 的 row/col 宏块：
      * single cell : 排列注入 1 个异常，row/col block 都只有 1 个异常
      * multi  cell : 循环注入 count 个异常，row/col block 都有多个异常
    相邻宏块交替 single/multi，因此同一个 tensor 内同时存在
    “row/col 32 block 单异常”和“row/col 32 block 多异常”。
    """
    t_count = tensor.shape[0]
    k = n * d
    flat = tensor.reshape(t_count, k).reshape(-1)
    block = 32
    multi_counts = (2, 4, 8, 16, 32)

    for tb, t_start in enumerate(range(0, t_count, block)):
        row_len = min(block, t_count - t_start)
        rows = t_start + torch.arange(row_len)
        for kb, k_start in enumerate(range(0, k, block)):
            cell_index = tb + kb
            if cell_index % 2 == 0:
                # single cell：每行 1 个，列不重复时每列也 1 个。
                cols = k_start + ((torch.arange(row_len) + cell_index) % block)
                special = _special_tiled(row_len, ABNORMAL_VALUES, tensor.dtype, offset=cell_index)
                if special is not None:
                    flat[rows * k + cols] = special
            else:
                # multi cell：每行 count 个，每列 count 个。
                count = min(multi_counts[(cell_index // 2) % len(multi_counts)], block)
                for j in range(count):
                    cols = k_start + ((torch.arange(row_len) + cell_index + j) % block)
                    special = _special_tiled(row_len, ABNORMAL_VALUES, tensor.dtype, offset=cell_index + j)
                    if special is not None:
                        flat[rows * k + cols] = special
    return tensor


def _make_case_inputs(case, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype_name = case["input_dtype"]
    if dtype_name == "bfloat16":
        dtype = torch.bfloat16
    elif dtype_name == "float16":
        dtype = torch.float16
    else:
        raise ValueError(f"unsupported input dtype: {dtype_name}")

    t, n, d = case["T"], case["N"], case["D"]
    out_low, out_high = case.get("out_range", DEFAULT_RANGES["out"])
    gate_low, gate_high = case.get("gate_range", DEFAULT_RANGES["gate"])
    range_name = case.get("range_name", "default")

    global_out = _rand_tensor(gen, (t, n, d), out_low, out_high, dtype)
    local_out = _rand_tensor(gen, (t, n, d), out_low, out_high, dtype)
    global_gate = _rand_tensor(gen, (t, n), gate_low, gate_high, dtype)
    local_gate = _rand_tensor(gen, (t, n), gate_low, gate_high, dtype)

    if range_name == "special_block_mix":
        _inject_block_mix(global_out, n, d)
        _inject_block_mix(local_out, n, d)
    elif range_name == "special_gate":
        _inject_gate_special(global_gate)
        _inject_gate_special(local_gate)

    return global_out, local_out, global_gate, local_gate


def _tensor_bytes(tensor):
    return tensor.detach().cpu().view(torch.uint8).numpy().tobytes()


def _outputs_match(actual, golden, max_preview=10):
    names = ("row_data", "row_scale", "col_data", "col_scale")
    mismatches = {}
    for name, actual_t, golden_t in zip(names, actual, golden):
        if actual_t.shape != golden_t.shape:
            mismatches[name] = {"shape": (tuple(actual_t.shape), tuple(golden_t.shape))}
            continue

        actual_bytes = _tensor_bytes(actual_t)
        golden_bytes = _tensor_bytes(golden_t)
        if actual_bytes == golden_bytes:
            continue

        actual_arr = np.frombuffer(actual_bytes, dtype=np.uint8).reshape(actual_t.shape)
        golden_arr = np.frombuffer(golden_bytes, dtype=np.uint8).reshape(golden_t.shape)
        diff = actual_arr != golden_arr
        mismatch_count = int(np.sum(diff))
        total = int(actual_arr.size)
        first_indices = np.flatnonzero(diff.ravel())[:max_preview]
        first = []
        for flat in first_indices:
            index = tuple(int(x) for x in np.unravel_index(int(flat), actual_arr.shape))
            first.append({
                "index": index,
                "actual": int(actual_arr[index]),
                "golden": int(golden_arr[index]),
            })
        mismatches[name] = {
            "count": mismatch_count,
            "total": total,
            "rate": mismatch_count / total,
            "first": first,
        }
    return mismatches


def _format_mismatch_detail(detail):
    if isinstance(detail, str):
        return detail
    if "shape" in detail:
        actual_shape, golden_shape = detail["shape"]
        return f"shape {actual_shape} != {golden_shape}"
    parts = [f"count={detail['count']}/{detail['total']}", f"rate={detail['rate']:.6%}"]
    for item in detail.get("first", []):
        parts.append(f"@{item['index']} actual=0x{item['actual']:02x} golden=0x{item['golden']:02x}")
    return " ".join(parts)


def _mismatch_brief(mismatches):
    """把 mismatch dict 压成一行摘要，方便在 CSV 里快速浏览。"""
    parts = []
    for name, detail in mismatches.items():
        if isinstance(detail, dict) and "shape" in detail:
            actual_shape, golden_shape = detail["shape"]
            parts.append(f"{name}:shape{tuple(actual_shape)}!={tuple(golden_shape)}")
        elif isinstance(detail, dict):
            parts.append(f"{name}:{detail.get('count', '?')}/{detail.get('total', '?')}")
        else:
            parts.append(f"{name}:{detail}")
    return "; ".join(parts)


def _resolve_report_path(raw_report, script_dir, shape_file, run_id):
    """Resolve the result CSV path.

    If --report is not given, use a timestamped file so repeated runs do not
    overwrite earlier records.  If --report points to a directory, place the
    timestamped file inside it.
    """
    stem = Path(shape_file).stem or "shapes"
    default_name = f"cla_gate_quant_precision_{stem}_{run_id}.csv"
    raw_report = str(raw_report or "").strip()
    if not raw_report:
        return script_dir / default_name

    report_path = Path(raw_report)
    # 目录已存在，或用户传的是像目录一样没有后缀的路径：放时间戳文件进去。
    if report_path.is_dir() or (not report_path.exists() and report_path.suffix == ""):
        report_path.mkdir(parents=True, exist_ok=True)
        return report_path / default_name
    return report_path


# --------------------------------------------------------------------------- #
# shape / 用例构造
# --------------------------------------------------------------------------- #
def _parse_float(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def load_shapes(shape_file):
    """从 shape CSV 读取 shape 列表（兼容 BOM 与中文列名）。

    支持列：T,N,D,备注；泛化shape.csv 还包含 size_MB,类别 和泛化 range
    列 out_low/out_high/gate_low/gate_high/range_name。
    如果没有 range 列，则回退到 DEFAULT_RANGES。
    """
    shapes = []
    with open(shape_file, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row = {(k or "").strip(): (v.strip() if isinstance(v, str) else v)
                   for k, v in row.items()}
            if not row.get("T") or not row.get("N") or not row.get("D"):
                continue
            try:
                t, n, d = int(row["T"]), int(row["N"]), int(row["D"])
            except ValueError:
                continue

            out_low = _parse_float(row.get("out_low"))
            out_high = _parse_float(row.get("out_high"))
            gate_low = _parse_float(row.get("gate_low"))
            gate_high = _parse_float(row.get("gate_high"))
            if None in (out_low, out_high, gate_low, gate_high):
                out_range = DEFAULT_RANGES["out"]
                gate_range = DEFAULT_RANGES["gate"]
                range_name = row.get("range_name", "") or "default"
            else:
                out_range = (out_low, out_high)
                gate_range = (gate_low, gate_high)
                range_name = row.get("range_name", "") or "custom"

            shapes.append({
                "T": t, "N": n, "D": d,
                "note": row.get("备注", "") or "",
                "category": row.get("类别", "") or "",
                "size_MB": row.get("size_MB", "") or "",
                "range_name": range_name,
                "out_range": out_range,
                "gate_range": gate_range,
            })
    return shapes


def build_cases(shapes, axes, dst_types, dtype_names, alg_filter, round_filter):
    """按 shape × 参数矩阵展开用例。"""
    cases = []
    for sh in shapes:
        t, n, d = sh["T"], sh["N"], sh["D"]
        for axis in axes:
            dual = (axis == "dual")
            for dst_type in dst_types:
                attrs = SUPPORTED_ATTRS[dst_type]
                for dtype_name in dtype_names:
                    for alg in attrs["scale_alg"]:
                        if alg_filter is not None and alg not in alg_filter:
                            continue
                        for rm in attrs["round_mode"]:
                            if round_filter is not None and rm not in round_filter:
                                continue
                            cases.append({
                                "name": (f"ClaGateQuant_{axis}_{dtype_name}_"
                                         f"{DST_NAME[dst_type]}_alg{alg}_{rm}"
                                         f"_T{t}_N{n}_D{d}"),
                                "axis": axis,
                                "dual_axis_flag": dual,
                                "input_dtype": dtype_name,
                                "dst_type": dst_type,
                                "scale_alg": alg,
                                "round_mode": rm,
                                "T": t, "N": n, "D": d,
                                "note": sh["note"],
                                "category": sh.get("category", ""),
                                "size_MB": sh.get("size_MB", ""),
                                "range_name": sh.get("range_name", "default"),
                                "out_range": sh.get("out_range", DEFAULT_RANGES["out"]),
                                "gate_range": sh.get("gate_range", DEFAULT_RANGES["gate"]),
                            })
    return cases


def _describe(args, shapes, cases):
    print("=" * 100)
    print(f"CLA gate MX quant precision test  ({Path(args.shape_file).name})")
    print("=" * 100)
    print(f"shape file  : {args.shape_file}")
    print(f"category    : {args.category}")
    if args.case_name:
        print(f"case filter : {args.case_name}")
    if any(s.get("category") for s in shapes):
        category_counts = {}
        for shape in shapes:
            key = shape.get("category", "") or "(未分类)"
            category_counts[key] = category_counts.get(key, 0) + 1
        print(f"shape 类别  : {', '.join(f'{k}={v}' for k, v in category_counts.items())}")
    print(f"axis        : {', '.join(args.axis_list)}")
    print(f"quant       : {args.quant}")
    print(f"dst_type    : {', '.join(str(x) for x in args.dst_type_list)}")
    print(f"input dtype : {', '.join(args.dtype_list)}")
    print(f"scale_alg   : {args.scale_alg if args.scale_alg is not None else '按 dst_type 自动裁剪'}")
    print(f"round_mode  : {args.round_mode if args.round_mode is not None else '按 dst_type 自动裁剪'}")
    def _range_text(name, out_range, gate_range):
        if name == "special_block_mix":
            return f"{name}:out 32-block single+multi=inf/-inf/nan, gate{gate_range}"
        if name == "special_gate":
            return f"{name}:out{out_range}, gate first32=inf/-inf/nan/0/-0"
        return f"{name}:out{out_range}/gate{gate_range}"

    range_summary = {}
    for shape in shapes:
        key = shape.get("range_name", "default") or "default"
        range_summary.setdefault(key, (shape.get("out_range"), shape.get("gate_range")))
    if len(range_summary) == 1:
        (range_name, (out_range, gate_range)), = range_summary.items()
        print(f"ranges      : {_range_text(range_name, out_range, gate_range)}")
    elif range_summary:
        ranges_text = ", ".join(
            _range_text(name, out, gate) for name, (out, gate) in range_summary.items())
        print(f"ranges      : {len(range_summary)} 种: {ranges_text}")
    else:
        print(f"ranges      : out{DEFAULT_RANGES['out']}, gate{DEFAULT_RANGES['gate']}")
    print(f"shapes      : {len(shapes)}")
    print(f"total cases : {len(cases)}")
    print("=" * 100)


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ---- 场景开关（用户主要关心的两个维度）----
    parser.add_argument("--axis", choices=("single", "dual", "all"), default="all",
                        help="单轴/双轴/全部，默认 all")
    parser.add_argument("--quant", choices=("fp8", "fp4", "all"), default="all",
                        help="量化输出类型 fp8/fp4/全部，默认 all")

    # ---- 其余入参（默认自动组合）----
    parser.add_argument("--input-dtype", choices=("bf16", "fp16", "all"), default="all",
                        help="输入 dtype，默认 all (bf16+fp16)")
    parser.add_argument("--dst-type", default="all",
                        help="进一步指定 dst_type，逗号分隔，如 36,40；默认 all")
    parser.add_argument("--scale-alg", default="all",
                        help="scale_alg: 0/1/all，默认 all（按 dst_type 自动裁剪）")
    parser.add_argument("--round-mode", default="all",
                        help="round_mode: rint/floor/round/all，默认 all（按 dst_type 自动裁剪）")

    # ---- 输入 / 运行控制 ----
    parser.add_argument("--shape-file",
                        default=str(script_dir / "典型shape.csv"),
                        help="shape 列表 CSV，默认同目录 典型shape.csv")
    parser.add_argument("--category", default="all",
                        help="按 shape CSV 的“类别”过滤，逗号分隔，如 N全量,T上界；all=全部")
    parser.add_argument("--range-name", default="all",
                        help="按 shape CSV 的 range_name 过滤，逗号分隔，如 standard,large,tiny；all=全部")
    parser.add_argument("--shape-limit", type=int, default=0,
                        help="只取前 N 个 shape（0=全部）")
    parser.add_argument("--limit", type=int, default=0,
                        help="只跑前 N 个用例（0=全部）")
    parser.add_argument("--case-name", default="",
                        help="只跑指定 case 名，多个用逗号分隔；先精确匹配，再子串匹配")
    parser.add_argument("--max-elems", type=int, default=0,
                        help="跳过元素数超过该值的用例（0=不限制）")
    parser.add_argument("--device", type=int, default=6, help="NPU device id")
    parser.add_argument("--seed", type=int, default=20260905, help="随机种子基数")
    parser.add_argument("--fail-fast", action="store_true", help="遇到第一个失败即停止")
    parser.add_argument("--quiet", action="store_true", help="只打印失败用例")
    parser.add_argument("--report", default="",
                        help="结果 CSV 路径；默认 <script_dir>/cla_gate_quant_precision_<shape>_<时间戳>.csv，"
                             "可传目录以自动生成时间戳文件名")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印用例矩阵和数量，不执行（不需要 NPU）")

    args = parser.parse_args()

    # ---- 解析选项 ----
    axes_map = {"single": ["single"], "dual": ["dual"], "all": ["dual", "single"]}
    args.axis_list = axes_map[args.axis]

    if args.quant == "fp8":
        allowed_dst = list(FP8_DST_TYPES)
    elif args.quant == "fp4":
        allowed_dst = list(FP4_DST_TYPES)
    else:
        allowed_dst = list(FP8_DST_TYPES) + list(FP4_DST_TYPES)

    if args.dst_type.strip().lower() == "all":
        dst_types = allowed_dst
    else:
        try:
            requested = [int(x) for x in args.dst_type.split(",") if x.strip()]
        except ValueError:
            raise SystemExit(f"[ERROR] --dst-type 需要逗号分隔的整数，收到: {args.dst_type}")
        bad = [x for x in requested if x not in SUPPORTED_ATTRS]
        if bad:
            raise SystemExit(f"[ERROR] 不支持的 dst_type: {bad}（支持 {sorted(SUPPORTED_ATTRS)}）")
        outside = [x for x in requested if x not in allowed_dst]
        if outside:
            raise SystemExit(f"[ERROR] dst_type {outside} 与 --quant {args.quant} 冲突")
        dst_types = requested
    args.dst_type_list = dst_types

    dtype_names = (["bfloat16", "float16"] if args.input_dtype == "all"
                   else [INPUT_DTYPE_MAP[args.input_dtype]])
    args.dtype_list = dtype_names

    def parse_alg(raw):
        if str(raw).lower() == "all":
            return None
        vals = []
        for x in str(raw).split(","):
            x = x.strip()
            if x == "":
                continue
            try:
                vals.append(int(x))
            except ValueError:
                raise SystemExit(f"[ERROR] --scale-alg 需要整数，收到: {raw}")
        return vals

    def parse_round(raw):
        if str(raw).lower() == "all":
            return None
        vals = [x.strip() for x in str(raw).split(",") if x.strip()]
        unknown = [v for v in vals if v not in ("rint", "floor", "round")]
        if unknown:
            raise SystemExit(f"[ERROR] 不支持的 round_mode: {unknown}")
        return vals

    alg_filter = parse_alg(args.scale_alg)
    round_filter = parse_round(args.round_mode)

    # ---- 读取 shape 并展开用例 ----
    shapes = load_shapes(args.shape_file)
    if not shapes:
        raise SystemExit(f"[ERROR] 未从 {args.shape_file} 读到任何 shape")
    if args.category.strip().lower() != "all":
        wanted = {x.strip() for x in args.category.split(",") if x.strip()}
        shapes = [s for s in shapes if s.get("category", "") in wanted]
        if not shapes:
            raise SystemExit(f"[ERROR] --category={args.category} 没有匹配到任何 shape")
    if args.range_name.strip().lower() != "all":
        wanted = {x.strip() for x in args.range_name.split(",") if x.strip()}
        shapes = [s for s in shapes if s.get("range_name", "") in wanted]
        if not shapes:
            raise SystemExit(f"[ERROR] --range-name={args.range_name} 没有匹配到任何 shape")
    if args.shape_limit > 0:
        shapes = shapes[:args.shape_limit]

    cases = build_cases(shapes, args.axis_list, dst_types, dtype_names, alg_filter, round_filter)

    if args.case_name.strip():
        wanted = [x.strip() for x in args.case_name.split(",") if x.strip()]
        exact = [c for c in cases if c["name"] in wanted]
        if exact:
            cases = exact
        else:
            cases = [c for c in cases if any(w in c["name"] for w in wanted)]
        if not cases:
            raise SystemExit(f"[ERROR] --case-name={args.case_name} 没有匹配到任何用例")

    # 元素数过滤 / 告警
    for c in cases:
        c["elems"] = c["T"] * c["N"] * c["D"]
    if args.max_elems > 0:
        skipped = [c for c in cases if c["elems"] > args.max_elems]
        cases = [c for c in cases if c["elems"] <= args.max_elems]
        if skipped:
            print(f"[WARN] --max-elems={args.max_elems} 跳过 {len(skipped)} 个过大用例")
    if args.limit > 0:
        cases = cases[:args.limit]
    if not cases:
        raise SystemExit("[ERROR] 当前筛选条件下没有用例，请放宽 --axis/--quant/--limit 等参数")

    _describe(args, shapes, cases)
    if any(c["elems"] > LARGE_CASE_ELEMS for c in cases):
        big = max(c["elems"] for c in cases)
        print(f"[WARN] 最大用例 {big:,} 元素，golden 会在 FP32 下额外展开，注意显存")
    if len(cases) > 1000:
        print(f"[WARN] 用例数较多({len(cases)})，可用 --shape-limit/--limit/--round-mode 缩小规模")

    if args.dry_run:
        print("\n用例示例(前 5 条):")
        for c in cases[:5]:
            print("  " + c["name"])
        print(f"\n(dry-run) 共 {len(cases)} 个用例，未执行。")
        return 0

    # ---- 执行 ----
    _import_runtime()
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"

    run_start = time.perf_counter()
    run_time = datetime.now()
    run_id = run_time.strftime("%Y%m%d_%H%M%S")
    run_time_str = run_time.strftime("%Y-%m-%d %H:%M:%S")
    report_path = _resolve_report_path(args.report, script_dir, args.shape_file, run_id)
    report_rows = []

    failures = []
    for idx, case in enumerate(cases, 1):
        case_start = time.perf_counter()
        seed = args.seed + idx * 1000
        global_out, local_out, global_gate, local_gate = _make_case_inputs(case, seed)
        go = global_out.to(device)
        lo = local_out.to(device)
        gg = global_gate.to(device)
        lg = local_gate.to(device)

        status, detail = "PASS", ""
        failed_outputs, mismatch_brief = "", ""
        try:
            fused = cann_ops_nn.cla_gate_quant(
                go, lo, gg, lg,
                round_mode=case["round_mode"],
                scale_alg=case["scale_alg"],
                dst_type=_dst_scalar_type(case["dst_type"]),
                input_attn_layout="TND",
                dual_axis_flag=case["dual_axis_flag"],
            )
            golden = _small_op(
                go, lo, gg, lg,
                dual_axis=case["dual_axis_flag"],
                scale_alg=case["scale_alg"],
                dst_type=case["dst_type"],
                round_mode=case["round_mode"],
            )
            torch.npu.synchronize()
            mismatches = _outputs_match(fused, golden, max_preview=10)
            if mismatches:
                status = "FAIL"
                failed_outputs = ",".join(mismatches.keys())
                mismatch_brief = _mismatch_brief(mismatches)
                detail = "; ".join(f"{k}: {_format_mismatch_detail(v)}"
                                   for k, v in mismatches.items())
                failures.append((case, mismatches))
                print(f"[FAIL] ({idx}/{len(cases)}) {case['name']} "
                      f"mismatched={list(mismatches.keys())}")
                for name, d in mismatches.items():
                    print(f"       {name}: {_format_mismatch_detail(d)}")
            elif not args.quiet:
                print(f"[PASS] ({idx}/{len(cases)}) {case['name']}")
        except Exception as exc:  # noqa: BLE001
            status, detail = "ERROR", f"exception: {exc}"
            failed_outputs = "EXCEPTION"
            failures.append((case, detail))
            print(f"[ERROR] ({idx}/{len(cases)}) {case['name']}: {exc}")

        case_range_name = case.get("range_name", "")
        if case_range_name == "special_block_mix":
            out_range_display = "special(32-block single+multi:inf/-inf/nan)"
            gate_range_display = (
                f"{case.get('gate_range', DEFAULT_RANGES['gate'])[0]},"
                f"{case.get('gate_range', DEFAULT_RANGES['gate'])[1]}")
        elif case_range_name == "special_gate":
            out_range_display = (
                f"{case.get('out_range', DEFAULT_RANGES['out'])[0]},"
                f"{case.get('out_range', DEFAULT_RANGES['out'])[1]}")
            gate_range_display = "special(first32:inf/-inf/nan/0/-0)"
        else:
            out_range_display = (
                f"{case.get('out_range', DEFAULT_RANGES['out'])[0]},"
                f"{case.get('out_range', DEFAULT_RANGES['out'])[1]}")
            gate_range_display = (
                f"{case.get('gate_range', DEFAULT_RANGES['gate'])[0]},"
                f"{case.get('gate_range', DEFAULT_RANGES['gate'])[1]}")

        report_rows.append({
            "run_id": run_id,
            "run_time": run_time_str,
            "device": device,
            "shape_file": str(args.shape_file),
            "seed": seed,
            "index": idx,
            "case": case["name"],
            "status": status,
            "elapsed_ms": f"{(time.perf_counter() - case_start) * 1000.0:.3f}",
            "axis": case["axis"],
            "dual_axis_flag": case["dual_axis_flag"],
            "input_dtype": case["input_dtype"],
            "dst_type": case["dst_type"],
            "dst_name": DST_NAME[case["dst_type"]],
            "scale_alg": case["scale_alg"],
            "round_mode": case["round_mode"],
            "T": case["T"], "N": case["N"], "D": case["D"],
            "K": case["N"] * case["D"],
            "elems": case["elems"],
            "range_name": case.get("range_name", ""),
            "out_range": out_range_display,
            "gate_range": gate_range_display,
            "category": case.get("category", ""),
            "size_MB": case.get("size_MB", ""),
            "note": case["note"],
            "failed_outputs": failed_outputs,
            "mismatch_brief": mismatch_brief,
            "detail": detail,
        })

        del go, lo, gg, lg, global_out, local_out, global_gate, local_gate
        if failures and args.fail_fast:
            print("[INFO] --fail-fast 生效，提前退出")
            break

    # ---- 报告 ----
    total = len(report_rows)
    pass_count = sum(1 for row in report_rows if row["status"] == "PASS")
    fail_count = sum(1 for row in report_rows if row["status"] == "FAIL")
    error_count = sum(1 for row in report_rows if row["status"] == "ERROR")
    run_elapsed_s = f"{time.perf_counter() - run_start:.3f}"
    for row in report_rows:
        row.update({
            "run_total": total,
            "run_pass": pass_count,
            "run_fail": fail_count,
            "run_error": error_count,
            "run_elapsed_s": run_elapsed_s,
        })

    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(report_rows[0].keys()))
            writer.writeheader()
            writer.writerows(report_rows)
        print(f"[INFO] 结果已写入: {report_path}")
        print(f"[INFO] 汇总: total={total}, PASS={pass_count}, FAIL={fail_count}, ERROR={error_count}, "
              f"elapsed={run_elapsed_s}s")
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] 写报告失败: {exc}")

    print("=" * 100)
    if failures:
        print(f"Failed {len(failures)}/{total} cases.")
        for case, reason in failures[:50]:
            if isinstance(reason, str):
                print(f"  - {case['name']}: {reason}")
            else:
                print(f"  - {case['name']}: mismatched_outputs={list(reason.keys())}")
        if len(failures) > 50:
            print(f"  ... 其余 {len(failures) - 50} 条见报告 CSV")
        return 1
    print(f"All {total} cases passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
