#!/usr/bin/env python3
import argparse
from dataclasses import dataclass
from typing import Callable

import torch
import torch_npu  # noqa: F401
import cann_ops_nn

FLOAT8_E5M2 = 291
FLOAT8_E4M3FN = 292
MX_QUANT_MODE = 1
BLOCK_SIZE = 32
TARGET_COMPARE = ("alg1_lb1e-4", 1, 1e-4)


@dataclass
class Case:
    name: str
    dtype_name: str
    make_input: Callable
    clamp_limit: float = -1.0
    with_weight: bool = False


def raw_bytes(tensor):
    cpu_tensor = tensor.detach().cpu().contiguous()
    return torch.tensor(list(cpu_tensor.untyped_storage()), dtype=torch.uint8)


def first_mismatch(a, b, limit=8):
    idx = torch.nonzero(a != b).reshape(-1)
    if idx.numel() == 0:
        return ""
    idx = idx[:limit]
    return (
        f" idx={idx.tolist()}"
        f" sgq={a[idx].tolist()}"
        f" dyn={b[idx].tolist()}"
    )


def make_weight(x):
    rows = int(x.numel() // x.shape[-1])
    return torch.linspace(0.5, 1.25, rows, device=x.device, dtype=torch.float32).reshape(
        *x.shape[:-1]
    )


def compute_mid(x, weight, clamp_limit):
    hidden = x.shape[-1] // 2
    x0 = x[..., :hidden].float()
    x1 = x[..., hidden:].float()
    if clamp_limit is not None and float(clamp_limit) != -1.0:
        limit = float(clamp_limit)
        x0 = torch.minimum(x0, torch.tensor(limit, device=x.device, dtype=x0.dtype))
        x1 = torch.minimum(
            torch.maximum(x1, torch.tensor(-limit, device=x.device, dtype=x1.dtype)),
            torch.tensor(limit, device=x.device, dtype=x1.dtype),
        )
    mid = torch.nn.functional.silu(x0) * x1
    if weight is not None:
        mid = mid * weight.reshape(*x.shape[:-1], 1).float()
    return mid.contiguous()


def dtype_from_name(name):
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    raise ValueError(f"unsupported dtype name: {name}")


def randn_x(dtype, shape, scale=1.0, seed=0, device="npu"):
    torch.manual_seed(seed)
    return (torch.randn(*shape, device=device, dtype=dtype) * scale).contiguous()


def mixed_zero_blocks(dtype, rows=2, hidden=128, seed=0, device="npu"):
    torch.manual_seed(seed)
    x0 = torch.randn(rows, hidden, device=device, dtype=dtype) * 2.0
    x1 = torch.randn(rows, hidden, device=device, dtype=dtype) * 2.0
    x0[:, 0:32] = 0
    x1[:, 0:32] = 0
    x0[:, 64:96] = 0
    x1[:, 64:96] = 0
    return torch.cat([x0, x1], dim=-1).contiguous()


def near_eps_x(dtype, rows=2, hidden=128, seed=0, device="npu"):
    torch.manual_seed(seed)
    x0 = (torch.randn(rows, hidden, device=device, dtype=dtype) * 0.004 + 0.02).contiguous()
    x1 = (torch.randn(rows, hidden, device=device, dtype=dtype) * 0.004 + 0.02).contiguous()
    return torch.cat([x0, x1], dim=-1).contiguous()


def build_cases():
    return [
        Case(
            "zero_fp16",
            "fp16",
            lambda dtype: torch.zeros(1, 256, device="npu", dtype=dtype),
        ),
        Case(
            "random_fp16",
            "fp16",
            lambda dtype: randn_x(dtype, (4, 256), scale=2.0, seed=1001),
        ),
        Case(
            "very_small_fp16",
            "fp16",
            lambda dtype: randn_x(dtype, (2, 256), scale=1e-3, seed=1002),
        ),
        Case(
            "near_eps_fp16",
            "fp16",
            lambda dtype: near_eps_x(dtype, rows=2, hidden=128, seed=1003),
        ),
        Case(
            "mixed_zero_blocks_fp16",
            "fp16",
            lambda dtype: mixed_zero_blocks(dtype, rows=2, hidden=128, seed=1004),
        ),
        Case(
            "wide_random_fp16",
            "fp16",
            lambda dtype: randn_x(dtype, (3, 512), scale=2.0, seed=1005),
        ),
        Case(
            "rank3_random_fp16",
            "fp16",
            lambda dtype: randn_x(dtype, (2, 2, 256), scale=2.0, seed=1006),
        ),
        Case(
            "clamp_fp16",
            "fp16",
            lambda dtype: randn_x(dtype, (4, 256), scale=4.0, seed=1007),
            clamp_limit=1.0,
        ),
        Case(
            "weight_fp16",
            "fp16",
            lambda dtype: randn_x(dtype, (4, 256), scale=2.0, seed=1008),
            with_weight=True,
        ),
        Case(
            "zero_bf16",
            "bf16",
            lambda dtype: torch.zeros(1, 256, device="npu", dtype=dtype),
        ),
        Case(
            "random_bf16",
            "bf16",
            lambda dtype: randn_x(dtype, (4, 256), scale=2.0, seed=2001),
        ),
        Case(
            "very_small_bf16",
            "bf16",
            lambda dtype: randn_x(dtype, (2, 256), scale=1e-3, seed=2002),
        ),
        Case(
            "mixed_zero_blocks_bf16",
            "bf16",
            lambda dtype: mixed_zero_blocks(dtype, rows=2, hidden=128, seed=2003),
        ),
    ]


def compare_one(case, dst_type, dynamic_configs):
    dtype = dtype_from_name(case.dtype_name)
    x = case.make_input(dtype)
    weight = make_weight(x) if case.with_weight else None
    mid = compute_mid(x, weight, case.clamp_limit)

    y_s, s_s, _ = cann_ops_nn.swiglu_group_quant(
        x,
        weight=weight,
        dst_type=dst_type,
        quant_mode=MX_QUANT_MODE,
        block_size=BLOCK_SIZE,
        round_scale=True,
        clamp_limit=case.clamp_limit,
        output_origin=False,
    )
    torch.npu.synchronize()
    y_s_b = raw_bytes(y_s)
    s_s_b = raw_bytes(s_s)

    rows = int(x.numel() // x.shape[-1])
    blocks = (x.shape[-1] // 2 + BLOCK_SIZE - 1) // BLOCK_SIZE
    print(
        f"\nCASE {case.name:24s} dst={dst_type} dtype={case.dtype_name} "
        f"shape={tuple(x.shape)} rows={rows} blocks={blocks} "
        f"weight={case.with_weight} clamp={case.clamp_limit}"
    )

    target_ok = True
    for label, scale_alg, low_bound in dynamic_configs:
        y_d, s_d = torch.ops.npu.npu_dynamic_mx_quant(
            mid,
            dst_type=dst_type,
            block_size=BLOCK_SIZE,
            scale_alg=scale_alg,
            max_low_bound=low_bound,
        )
        torch.npu.synchronize()
        y_d_b = raw_bytes(y_d)
        s_d_b = raw_bytes(s_d)
        y_diff = int((y_s_b != y_d_b).sum().item())
        s_diff = int((s_s_b != s_d_b).sum().item())
        ok = y_diff == 0 and s_diff == 0
        print(
            f"  {label:13s} ok={str(ok):5s} "
            f"y_diff={y_diff:5d}/{y_s_b.numel():5d} "
            f"scale_diff={s_diff:3d}/{s_s_b.numel():3d}"
            f"{first_mismatch(s_s_b, s_d_b) if s_diff else ''}"
        )
        if label == TARGET_COMPARE[0]:
            target_ok = ok
    return target_ok


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare swiglu_group_quant MXFP8 output with npu_dynamic_mx_quant."
        )
    )
    parser.add_argument("--device", type=int, default=0, help="NPU device index after visibility filtering.")
    parser.add_argument(
        "--dst",
        choices=("e4m3", "e5m2", "both"),
        default="both",
        help="Destination FP8 type to test.",
    )
    parser.add_argument(
        "--cases",
        default="all",
        help="Comma-separated case-name filter, or 'all'.",
    )
    parser.add_argument(
        "--target-only",
        action="store_true",
        help="Only compare scale_alg=1,max_low_bound=1e-4.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    torch.npu.set_device(args.device)

    dynamic_configs = [TARGET_COMPARE] if args.target_only else [
        ("alg0_lb0", 0, 0.0),
        ("alg1_lb0", 1, 0.0),
        TARGET_COMPARE,
    ]
    dst_types = []
    if args.dst in ("e4m3", "both"):
        dst_types.append(("E4M3FN", FLOAT8_E4M3FN))
    if args.dst in ("e5m2", "both"):
        dst_types.append(("E5M2", FLOAT8_E5M2))

    selected = set() if args.cases == "all" else set(args.cases.split(","))
    cases = [case for case in build_cases() if args.cases == "all" or case.name in selected]
    if not cases:
        available = ", ".join(case.name for case in build_cases())
        raise RuntimeError(f"No cases selected. Available cases: {available}")

    failures = []
    for dst_name, dst_type in dst_types:
        print(f"\n===== DST {dst_name} =====")
        for case in cases:
            ok = compare_one(case, dst_type, dynamic_configs)
            if not ok:
                failures.append((dst_name, case.name))

    print("\n===== SUMMARY =====")
    if failures:
        print(f"TARGET {TARGET_COMPARE[0]} FAILURES: {len(failures)}")
        for dst_name, case_name in failures:
            print(f"  {dst_name}: {case_name}")
        return 1
    print(f"TARGET {TARGET_COMPARE[0]} all matched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
