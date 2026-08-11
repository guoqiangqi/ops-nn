#!/usr/bin/env python3
"""Run deterministic fmm_with_scale_add shape-generalization tests on Ascend 950."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch_npu

from cann_ops_nn_custom.ops.matmul.fused_mat_mul import fused_mat_mul


SHAPE_COUNT = 200
FUSED_OP_TYPE = "fmm_with_scale_add"
RELATIVE_ERROR_THRESHOLD = 1e-3
BAD_POINT_RATIO_THRESHOLD = 1e-3
DTYPES = (("bf16", torch.bfloat16), ("fp16", torch.float16))
SCALARS = (
    (None, None),
    (0.5, -1.25),
    (-0.75, 0.5),
    (None, 1.0),
    (1.0, None),
    (1.25, 0.25),
)
DATA_PATTERNS = ("random", "zero_x3", "one_x3", "constant_x3")


@dataclass(frozen=True)
class ShapeCase:
    case_id: int
    category: str
    batch: int
    m: int
    k: int
    n: int
    data_pattern: str
    alpha: float | None
    beta: float | None

    @property
    def x1_shape(self) -> tuple[int, int, int]:
        return (self.batch, self.m, self.k)

    @property
    def x2_shape(self) -> tuple[int, int, int]:
        return (self.batch, self.k, self.n)

    @property
    def x3_shape(self) -> tuple[int, int, int]:
        return (self.batch, self.m, self.n)


def _generated_candidates(
    count: int,
    batches: list[int],
    ms: list[int],
    ks: list[int],
    ns: list[int],
    strides: tuple[int, int, int] = (3, 5, 7),
) -> list[tuple[int, int, int, int]]:
    candidates = []
    for index in range(count):
        candidates.append(
            (
                batches[index % len(batches)],
                ms[(index * strides[0] + 1) % len(ms)],
                ks[(index * strides[1] + 2) % len(ks)],
                ns[(index * strides[2] + 3) % len(ns)],
            )
        )
    return candidates


def generate_shape_cases() -> list[ShapeCase]:
    cases: list[ShapeCase] = []
    seen: set[tuple[int, int, int, int]] = set()

    def take(category: str, candidates: list[tuple[int, int, int, int]]) -> None:
        category_count = 0
        for batch, m, k, n in candidates:
            shape = (batch, m, k, n)
            if min(shape) <= 0 or shape in seen:
                continue
            seen.add(shape)
            case_id = len(cases) + 1
            local_index = category_count
            if category == "square" and local_index % 4 == 0:
                data_pattern = "shared_x2_x3"
            else:
                data_pattern = DATA_PATTERNS[(case_id - 1) % len(DATA_PATTERNS)]
            alpha, beta = SCALARS[(case_id - 1) % len(SCALARS)]
            cases.append(
                ShapeCase(case_id, category, batch, m, k, n, data_pattern, alpha, beta)
            )
            category_count += 1
            if category_count == 20:
                return
        raise RuntimeError(
            f"category {category} produced only {category_count} unique shapes"
        )

    tiny_dims = [1, 2, 3, 4, 5, 7, 8, 9, 11, 13, 15, 16, 17, 23, 31, 32, 33]
    take(
        "tiny",
        _generated_candidates(100, [1, 2, 3, 4], tiny_dims, tiny_dims, tiny_dims),
    )

    square_sizes = [
        2,
        3,
        4,
        7,
        8,
        15,
        16,
        17,
        31,
        32,
        33,
        63,
        64,
        65,
        127,
        128,
        129,
        255,
        256,
        512,
        768,
        1024,
    ]
    take(
        "square",
        [(1 + index % 3, size, size, size) for index, size in enumerate(square_sizes)],
    )

    boundaries = [
        15,
        16,
        17,
        31,
        32,
        33,
        63,
        64,
        65,
        127,
        128,
        129,
        255,
        256,
        257,
        511,
        512,
        513,
        769,
        1023,
        1024,
        1025,
    ]
    take(
        "alignment_boundary",
        _generated_candidates(
            100, [1, 2, 4], boundaries, boundaries, boundaries, (1, 5, 11)
        ),
    )

    primes = [
        3,
        5,
        7,
        11,
        13,
        19,
        29,
        37,
        47,
        61,
        79,
        97,
        127,
        193,
        257,
        383,
        509,
        769,
        1021,
        1531,
        2053,
        4093,
    ]
    take(
        "prime_irregular",
        _generated_candidates(100, [1, 2, 3, 5], primes, primes, primes, (5, 7, 11)),
    )

    take(
        "skinny_m",
        _generated_candidates(
            120,
            [1, 2, 4],
            [1, 2, 3, 4, 5, 7],
            [16, 31, 64, 127, 256, 511, 1024, 4096, 16384],
            [8, 17, 33, 65, 129, 257, 511, 1024],
            (1, 5, 7),
        ),
    )

    take(
        "skinny_k",
        _generated_candidates(
            120,
            [1, 2, 4],
            [16, 31, 64, 127, 256, 511, 1024],
            [1, 2, 3, 4, 5, 7, 8, 15],
            [16, 33, 64, 129, 257, 511, 1024],
            (5, 1, 7),
        ),
    )

    take(
        "skinny_n",
        _generated_candidates(
            120,
            [1, 2, 4],
            [16, 31, 64, 127, 256, 511, 1024],
            [16, 33, 64, 129, 257, 511, 1024, 4096],
            [1, 2, 3, 4, 5, 7, 8, 15],
            (5, 7, 1),
        ),
    )

    tall_wide = [
        (1, 257, 64, 8),
        (2, 511, 33, 15),
        (1, 512, 127, 16),
        (1, 769, 31, 17),
        (2, 1024, 64, 8),
        (1, 1536, 17, 33),
        (1, 2048, 31, 16),
        (1, 3072, 16, 15),
        (1, 4096, 8, 7),
        (2, 513, 129, 31),
        (1, 8, 64, 257),
        (2, 15, 33, 511),
        (1, 16, 127, 512),
        (1, 17, 31, 769),
        (2, 8, 64, 1024),
        (1, 33, 17, 1536),
        (1, 16, 31, 2048),
        (1, 15, 16, 3072),
        (1, 7, 8, 4096),
        (2, 31, 129, 513),
    ]
    take("tall_wide", tall_wide)

    extreme_axis = [
        (1, 4, 7168, 4),
        (1, 8, 8192, 17),
        (2, 4, 16384, 8),
        (1, 4, 24576, 16),
        (1, 7, 28672, 9),
        (1, 8, 32768, 8),
        (1, 4, 65536, 4),
        (2, 16, 4096, 33),
        (1, 64, 7168, 65),
        (1, 127, 4096, 31),
        (1, 4, 8, 7168),
        (1, 8, 17, 16384),
        (2, 4, 16, 24576),
        (1, 7, 8, 28672),
        (1, 8, 4, 65536),
        (1, 7168, 4, 8),
        (1, 16384, 8, 4),
        (2, 24576, 4, 4),
        (1, 28672, 7, 8),
        (1, 65536, 4, 4),
    ]
    take("extreme_axis", extreme_axis)

    multi_batch_dims = [
        8,
        15,
        16,
        17,
        31,
        32,
        33,
        63,
        64,
        65,
        97,
        127,
        128,
        129,
        193,
        255,
        256,
        257,
    ]
    take(
        "multi_batch",
        _generated_candidates(
            140,
            [2, 3, 4, 5, 7, 8, 16],
            multi_batch_dims,
            multi_batch_dims,
            multi_batch_dims,
            (3, 7, 11),
        ),
    )

    if len(cases) != SHAPE_COUNT or len(seen) != SHAPE_COUNT:
        raise RuntimeError(
            f"expected {SHAPE_COUNT} unique shapes, got {len(cases)} cases and {len(seen)} shapes"
        )
    return cases


def make_inputs(
    case: ShapeCase, dtype: torch.dtype, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x1 = torch.randn(case.x1_shape, dtype=torch.float32, generator=generator).to(dtype)
    x2 = torch.randn(case.x2_shape, dtype=torch.float32, generator=generator).to(dtype)
    if case.data_pattern == "shared_x2_x3":
        if case.x2_shape != case.x3_shape:
            raise RuntimeError(
                f"case {case.case_id} cannot share x2/x3 with different shapes"
            )
        x3 = x2.clone()
    elif case.data_pattern == "zero_x3":
        x3 = torch.zeros(case.x3_shape, dtype=dtype)
    elif case.data_pattern == "one_x3":
        x3 = torch.ones(case.x3_shape, dtype=dtype)
    elif case.data_pattern == "constant_x3":
        x3 = torch.full(case.x3_shape, 0.125, dtype=dtype)
    else:
        x3 = torch.randn(case.x3_shape, dtype=torch.float32, generator=generator).to(
            dtype
        )
    return x1, x2, x3


def cpu_golden(
    x1: torch.Tensor,
    x2: torch.Tensor,
    x3: torch.Tensor,
    alpha: float | None,
    beta: float | None,
) -> torch.Tensor:
    x1_numpy = x1.float().numpy()
    x2_numpy = x2.float().numpy()
    x3_numpy = x3.float().numpy()
    alpha_value = 1.0 if alpha is None else alpha
    beta_value = 1.0 if beta is None else beta
    golden = alpha_value * np.matmul(x1_numpy, x2_numpy) + beta_value * x3_numpy
    return torch.from_numpy(golden.astype(np.float32, copy=False)).to(x1.dtype)


def precision_stats(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, object]:
    actual_flat = actual.float().flatten()
    expected_flat = expected.float().flatten()
    abs_diff = (actual_flat - expected_flat).abs()
    expected_abs = expected_flat.abs()
    relative_error = torch.where(
        expected_abs == 0,
        torch.where(abs_diff == 0, 0.0, float("inf")),
        abs_diff / expected_abs,
    )
    bad_point_count = int(
        torch.count_nonzero(relative_error > RELATIVE_ERROR_THRESHOLD).item()
    )
    total_point_count = actual_flat.numel()
    bad_point_ratio = bad_point_count / total_point_count
    return {
        "max_abs": float(abs_diff.max().item()),
        "max_relative_error": float(relative_error.max().item()),
        "bad_point_count": bad_point_count,
        "total_point_count": total_point_count,
        "bad_point_ratio": bad_point_ratio,
        "precision_pass": bad_point_ratio <= BAD_POINT_RATIO_THRESHOLD,
    }


def run_case(
    case: ShapeCase, dtype_name: str, dtype: torch.dtype, device: str
) -> dict[str, object]:
    started = time.perf_counter()
    seed = 20260805 + case.case_id * 97 + (0 if dtype_name == "bf16" else 1)
    result: dict[str, object] = {
        "case_id": case.case_id,
        "category": case.category,
        "dtype": dtype_name,
        "status": "ERROR",
    }
    try:
        x1, x2, x3 = make_inputs(case, dtype, seed)
        expected = cpu_golden(x1, x2, x3, case.alpha, case.beta)
        x1_npu = x1.to(device)
        x2_npu = x2.to(device)
        x3_npu = x3.to(device)
        alpha_npu = (
            None
            if case.alpha is None
            else torch.tensor(case.alpha, dtype=torch.float32, device=device)
        )
        beta_npu = (
            None
            if case.beta is None
            else torch.tensor(case.beta, dtype=torch.float32, device=device)
        )
        actual = fused_mat_mul(
            x1_npu,
            x2_npu,
            x3=x3_npu,
            alpha=alpha_npu,
            beta=beta_npu,
            fused_op_type=FUSED_OP_TYPE,
        )
        torch_npu.npu.synchronize()
        actual = actual.cpu()

        shape_ok = tuple(actual.shape) == case.x3_shape
        dtype_ok = actual.dtype == dtype
        stats = precision_stats(actual, expected)
        passed = bool(shape_ok and dtype_ok and stats["precision_pass"])
        result.update(stats)
        result.update(
            {
                "status": "PASS" if passed else "FAIL",
                "shape_ok": shape_ok,
                "dtype_ok": dtype_ok,
                "actual_shape": list(actual.shape),
                "actual_dtype": str(actual.dtype),
            }
        )
    except Exception as error:  # Continue so the report captures every shape.
        result["error"] = str(error)
    finally:
        result["elapsed_seconds"] = time.perf_counter() - started
    return result


def _format_ratio(value: object) -> str:
    return "-" if value is None else f"{float(value):.8f}"


def write_reports(
    report_dir: Path,
    cases: list[ShapeCase],
    results: list[dict[str, object]],
    elapsed_seconds: float,
    device_name: str,
) -> tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "fused_matmul_generalization_200_shapes.json"
    markdown_path = report_dir / "fused_matmul_generalization_200_shapes.md"
    result_by_key = {
        (int(item["case_id"]), str(item["dtype"])): item for item in results
    }

    payload = {
        "operator": "fused_mat_mul",
        "fused_op_type": FUSED_OP_TYPE,
        "device": device_name,
        "shape_count": len(cases),
        "dtype_count": len(DTYPES),
        "test_count": len(results),
        "formula": "alpha * (x1 @ x2) + beta * x3; omitted alpha/beta mean 1.0",
        "relative_error_threshold": RELATIVE_ERROR_THRESHOLD,
        "bad_point_ratio_threshold": BAD_POINT_RATIO_THRESHOLD,
        "elapsed_seconds": elapsed_seconds,
        "environment": {
            "torch": torch.__version__,
            "torch_npu": getattr(torch_npu, "__version__", "unknown"),
            "ascend_custom_opp_path": os.getenv("ASCEND_CUSTOM_OPP_PATH", ""),
        },
        "shapes": [
            {
                **asdict(case),
                "x1_shape": list(case.x1_shape),
                "x2_shape": list(case.x2_shape),
                "x3_shape": list(case.x3_shape),
            }
            for case in cases
        ],
        "results": results,
    }
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# fused_mat_mul fmm_with_scale_add 200 Shape 泛化测试报告",
        "",
        "## 测试概况",
        "",
        f"- 设备：`{device_name}`",
        f"- 唯一 shape 数量：`{len(cases)}`",
        "- dtype：`BF16`、`FP16`",
        f"- NPU 测试总数：`{len(results)}`",
        f"- 总耗时：`{elapsed_seconds:.2f}s`",
        f"- 精度标准：单点相对误差 `abs(npu-golden)/abs(golden) > {RELATIVE_ERROR_THRESHOLD}` 的点占比不超过 `{BAD_POINT_RATIO_THRESHOLD}`",
        '- 算子入口：`cann_ops_nn_custom.ops.matmul.fused_mat_mul.fused_mat_mul(..., fused_op_type=\\"fmm_with_scale_add\\")`',
        "- Golden：输入先量化为目标 dtype，CPU/NumPy FP32 累加，最后转换为目标输出 dtype",
        "",
        "## 总体结果",
        "",
        "| dtype | PASS | FAIL | ERROR | 最大坏点比例 |",
        "|---|---:|---:|---:|---:|",
    ]
    for dtype_name, _ in DTYPES:
        dtype_results = [item for item in results if item["dtype"] == dtype_name]
        pass_count = sum(item["status"] == "PASS" for item in dtype_results)
        fail_count = sum(item["status"] == "FAIL" for item in dtype_results)
        error_count = sum(item["status"] == "ERROR" for item in dtype_results)
        ratios = [
            float(item["bad_point_ratio"])
            for item in dtype_results
            if "bad_point_ratio" in item
        ]
        max_ratio = max(ratios, default=float("nan"))
        lines.append(
            f"| {dtype_name.upper()} | {pass_count} | {fail_count} | {error_count} | {max_ratio:.8f} |"
        )

    total_pass = sum(item["status"] == "PASS" for item in results)
    total_fail = sum(item["status"] == "FAIL" for item in results)
    total_error = sum(item["status"] == "ERROR" for item in results)
    contract_failures = [
        item
        for item in results
        if item["status"] != "ERROR"
        and (not item.get("shape_ok", False) or not item.get("dtype_ok", False))
    ]
    precision_failures = [
        item
        for item in results
        if item["status"] == "FAIL"
        and item.get("shape_ok", False)
        and item.get("dtype_ok", False)
    ]
    lines.extend(
        [
            "",
            "## 结论",
            "",
            f"- 总体通过：`{total_pass}/{len(results)}`（`{total_pass / len(results):.2%}`）。",
            f"- 运行错误：`{total_error}`；输出 shape/dtype 错误：`{len(contract_failures)}`。",
            f"- 严格精度 FAIL：`{len(precision_failures)}`；其他 FAIL：`{total_fail - len(precision_failures)}`。",
            "- 精度 FAIL 保持原始判定结果，未通过修改阈值或增加绝对误差兜底规避。",
        ]
    )
    if precision_failures:
        bf16_failures = [item for item in precision_failures if item["dtype"] == "bf16"]
        fp16_failures = [item for item in precision_failures if item["dtype"] == "fp16"]
        bf16_max_abs = max(
            (float(item["max_abs"]) for item in bf16_failures), default=0.0
        )
        fp16_max_abs = max(
            (float(item["max_abs"]) for item in fp16_failures), default=0.0
        )
        lines.extend(
            [
                f"- BF16 精度 FAIL：`{len(bf16_failures)}`，失败 case 最大绝对误差 `{bf16_max_abs:.10g}`。",
                f"- FP16 精度 FAIL：`{len(fp16_failures)}`，失败 case 最大绝对误差 `{fp16_max_abs:.10g}`。",
            ]
        )

    lines.extend(
        [
            "",
            "## 分类结果",
            "",
            "| 分类 | shape 数 | BF16 PASS | FP16 PASS | BF16 最大坏点比例 | FP16 最大坏点比例 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    categories = list(dict.fromkeys(case.category for case in cases))
    for category in categories:
        category_cases = [case for case in cases if case.category == category]
        values = []
        for dtype_name, _ in DTYPES:
            dtype_results = [
                result_by_key[(case.case_id, dtype_name)] for case in category_cases
            ]
            pass_count = sum(item["status"] == "PASS" for item in dtype_results)
            ratios = [
                float(item["bad_point_ratio"])
                for item in dtype_results
                if "bad_point_ratio" in item
            ]
            values.extend((pass_count, max(ratios, default=float("nan"))))
        lines.append(
            f"| {category} | {len(category_cases)} | {values[0]} | {values[2]} | {values[1]:.8f} | {values[3]:.8f} |"
        )

    failed_results = [item for item in results if item["status"] != "PASS"]
    lines.extend(["", "## 失败详情", ""])
    if not failed_results:
        lines.append("全部测试通过。")
    else:
        lines.extend(
            [
                "| Case | dtype | 分类 | x1 | x2 | x3 | 状态 | 最大绝对误差 | 最大相对误差 | 坏点数/总点数 | 坏点比例/错误 |",
                "|---:|---|---|---|---|---|---|---:|---:|---:|---|",
            ]
        )
        case_by_id = {case.case_id: case for case in cases}
        for item in failed_results:
            case = case_by_id[int(item["case_id"])]
            detail = item.get(
                "error", _format_ratio(item.get("bad_point_ratio"))
            ).replace("\n", " ")
            lines.append(
                f"| {case.case_id:03d} | {str(item['dtype']).upper()} | {case.category} | {case.x1_shape} | "
                f"{case.x2_shape} | {case.x3_shape} | {item['status']} | {item.get('max_abs', '-')} | "
                f"{item.get('max_relative_error', '-')} | "
                f"{item.get('bad_point_count', '-')}/{item.get('total_point_count', '-')} | {detail} |"
            )

    lines.extend(
        [
            "",
            "## 全部 Shape 明细",
            "",
            "| Case | 分类 | x1 | x2 | x3/y | 数据 | alpha | beta | BF16 | BF16 坏点比例 | FP16 | FP16 坏点比例 |",
            "|---:|---|---|---|---|---|---:|---:|---|---:|---|---:|",
        ]
    )
    for case in cases:
        bf16 = result_by_key[(case.case_id, "bf16")]
        fp16 = result_by_key[(case.case_id, "fp16")]
        lines.append(
            f"| {case.case_id:03d} | {case.category} | {case.x1_shape} | {case.x2_shape} | {case.x3_shape} | "
            f"{case.data_pattern} | {case.alpha if case.alpha is not None else 'None'} | "
            f"{case.beta if case.beta is not None else 'None'} | {bf16['status']} | "
            f"{_format_ratio(bf16.get('bad_point_ratio'))} | {fp16['status']} | "
            f"{_format_ratio(fp16.get('bad_point_ratio'))} |"
        )

    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return markdown_path, json_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "test_reports",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="print the 200 shapes without running NPU tests",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cases = generate_shape_cases()
    category_counts = {
        category: sum(case.category == category for case in cases)
        for category in dict.fromkeys(case.category for case in cases)
    }
    print("shape_count=", len(cases), "category_counts=", category_counts)
    if args.list_only:
        for case in cases:
            print(
                f"{case.case_id:03d} {case.category:20s} x1={case.x1_shape} x2={case.x2_shape} x3={case.x3_shape}"
            )
        return 0

    torch_npu.npu.set_device(int(args.device.split(":")[-1]))
    try:
        device_name = torch_npu.npu.get_device_name(int(args.device.split(":")[-1]))
    except Exception:
        device_name = args.device

    results: list[dict[str, object]] = []
    total_tests = len(cases) * len(DTYPES)
    started = time.perf_counter()
    for dtype_index, (dtype_name, dtype) in enumerate(DTYPES):
        for case in cases:
            result = run_case(case, dtype_name, dtype, args.device)
            results.append(result)
            completed = dtype_index * len(cases) + case.case_id
            if result["status"] != "PASS" or completed % 10 == 0:
                pass_count = sum(item["status"] == "PASS" for item in results)
                print(
                    f"[{completed:03d}/{total_tests}] case={case.case_id:03d} dtype={dtype_name} "
                    f"category={case.category} status={result['status']} pass={pass_count}"
                )
            if completed % 25 == 0:
                gc.collect()
                torch_npu.npu.empty_cache()

    elapsed_seconds = time.perf_counter() - started
    markdown_path, json_path = write_reports(
        args.report_dir, cases, results, elapsed_seconds, device_name
    )
    pass_count = sum(item["status"] == "PASS" for item in results)
    print(
        f"completed={len(results)} passed={pass_count} failed={len(results) - pass_count}"
    )
    print(f"markdown_report={markdown_path}")
    print(f"json_report={json_path}")
    return 0 if pass_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
