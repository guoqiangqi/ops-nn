#!/usr/bin/env python3
import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path


ROOT = Path("/home/tyt")
OP_DIR = ROOT / "cann/ops-nn/activation/elu"
ATK_DIR = ROOT / "atk/aclnnElu"
PERF_JSON = ATK_DIR / "all_aclnnElu_Perf.json"
RUNNER_SRC = OP_DIR / "examples/atk_elu_runner.cpp"
RUNNER_BIN = OP_DIR / "examples/atk_elu_runner"
SUPPORTED_TENSOR_DTYPES = {"fp16", "fp32", "bf16"}
SUPPORTED_SCALAR_DTYPES = {"fp16", "fp32", "fp64", "bf16"}


def detect_toolkit_root():
    for path in (
        Path("/usr/local/Ascend/cann-9.0.0"),
        Path("/usr/local/Ascend/ascend-toolkit/latest"),
        Path("/usr/local/Ascend/ascend-toolkit"),
    ):
        if path.exists():
            return path
    raise FileNotFoundError("cannot find Ascend toolkit root")


def detect_vendor_root():
    override = os.environ.get("ELU_ATK_VENDOR_ROOT")
    if override:
        path = Path(override)
        if path.exists():
            return path
    candidates = [
        Path("/usr/local/Ascend/cann-9.0.0/vendors/custom_nn"),
        Path("/usr/local/Ascend/cann-9.0.0/opp/vendors/custom_nn"),
        ROOT / "cann/ops-nn/build_out/_CPack_Packages/Linux/External/cann-ops-nn-custom_linux-aarch64.run/packages/vendors/custom_nn",
        ROOT / "cann/ops-nn/build_out/packages/vendors/custom_nn",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("cannot find custom_nn vendor package; build/install elu package first")


def make_env_script():
    toolkit_root = detect_toolkit_root()
    vendor_root = detect_vendor_root()
    lines = []
    if (toolkit_root / "bin/setenv.bash").exists():
        lines.append(f"source {toolkit_root}/bin/setenv.bash >/dev/null 2>&1")
    elif (toolkit_root / "set_env.sh").exists():
        lines.append(f"source {toolkit_root}/set_env.sh >/dev/null 2>&1")
    else:
        raise FileNotFoundError(f"no toolkit env script under {toolkit_root}")
    if (vendor_root / "bin/set_env.bash").exists():
        lines.append(f"source {vendor_root}/bin/set_env.bash >/dev/null 2>&1")
    else:
        lines.append(f"export ASCEND_CUSTOM_OPP_PATH={vendor_root}")
        lines.append(
            f"export LD_LIBRARY_PATH={vendor_root}/op_api/lib:{vendor_root}/op_proto/lib/linux/aarch64:"
            f"{vendor_root}/op_tiling/lib/linux/aarch64:${{LD_LIBRARY_PATH}}"
        )
    lines.append(f"export ASCEND_CUSTOM_OPP_PATH={vendor_root}:${{ASCEND_CUSTOM_OPP_PATH#*:}}")
    lines.append("export CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH%%:*}")
    lines.append("export INCLUDE_PATH=${ASCEND_HOME_PATH}/include")
    lines.append("export EAGER_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64")
    return "\n".join(lines)


def build_runner():
    env_script = make_env_script()
    cmd = rf"""
{env_script}
g++ {RUNNER_SRC} \
  -I {OP_DIR}/op_api \
  -I ${{CUSTOM_OPP_PATH}}/op_api/include \
  -I ${{INCLUDE_PATH}} \
  -I ${{INCLUDE_PATH}}/aclnnop \
  -L ${{CUSTOM_OPP_PATH}}/op_api/lib \
  -L ${{EAGER_LIBRARY_PATH}} \
  -lcust_opapi -lascendcl -lnnopbase \
  -O2 -std=c++17 -o {RUNNER_BIN} \
  -Wl,-rpath=${{CUSTOM_OPP_PATH}}/op_api/lib
"""
    subprocess.run(["bash", "-lc", cmd], check=True)


def shape_to_arg(shape):
    if not shape:
        return "-"
    return ",".join(str(v) for v in shape)


def tensor_spec_to_arg(spec):
    if isinstance(spec, list) and spec:
        return str(spec[0])
    if isinstance(spec, dict) and spec.get("name") == "nd":
        mean = spec.get("mean", [-3, 3])
        std = spec.get("std", [1, 5])
        return f"nd:{mean[0]}:{mean[1]}:{std[0]}:{std[1]}"
    return "nd:-3:3:1:5"


def scalar_value_to_arg(spec, case_id, slot):
    if isinstance(spec, list) and spec:
        return str(spec[0])
    if isinstance(spec, dict) and spec.get("name") == "nd":
        mean = spec.get("mean", [-3, 3])
        std = spec.get("std", [1, 5])
        low = float(mean[0]) - float(std[1])
        high = float(mean[1]) + float(std[1])
        span = max(high - low, 1.0)
        steps = 997
        value = low + ((case_id * 17 + slot * 131) % steps) / (steps - 1) * span
        return f"{value}"
    return "1.0"


def is_supported_case(item):
    inputs = {x["name"]: x for x in item["inputs"]}
    tensor_dtype = inputs["self"]["dtype"]
    alpha_dtype = inputs["alpha"]["dtype"]
    scale_dtype = inputs["scale"]["dtype"]
    input_scale_dtype = inputs["inputScale"]["dtype"]
    return (
        tensor_dtype in SUPPORTED_TENSOR_DTYPES
        and alpha_dtype in SUPPORTED_SCALAR_DTYPES
        and scale_dtype in SUPPORTED_SCALAR_DTYPES
        and input_scale_dtype in SUPPORTED_SCALAR_DTYPES
    )


def run_case(item, warmup, repeat):
    inputs = {x["name"]: x for x in item["inputs"]}
    env_script = make_env_script()
    cmd = rf"""
{env_script}
{RUNNER_BIN} "{shape_to_arg(inputs['self']['shape'])}" "{inputs['self']['dtype']}" "{tensor_spec_to_arg(inputs['self']['range_values'])}" \
  "{inputs['alpha']['dtype']}" "{scalar_value_to_arg(inputs['alpha']['range_values'], item['id'], 1)}" \
  "{inputs['scale']['dtype']}" "{scalar_value_to_arg(inputs['scale']['range_values'], item['id'], 2)}" \
  "{inputs['inputScale']['dtype']}" "{scalar_value_to_arg(inputs['inputScale']['range_values'], item['id'], 3)}" \
  {warmup} {repeat} {1000 + item['id']} {item['id']}
"""
    result = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        return {
            "ok": False,
            "stderr": result.stderr.strip(),
            "stdout": result.stdout.strip(),
        }
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    payload["ok"] = True
    return payload


def select_cases(cases, args):
    selected = cases
    if args.supported_only:
        selected = [c for c in selected if is_supported_case(c)]
    if args.case_ids:
        wanted = set(args.case_ids)
        selected = [c for c in selected if c["id"] in wanted]
    if args.limit is not None:
        selected = selected[: args.limit]
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--supported-only", action="store_true", default=True)
    parser.add_argument("--all-cases", dest="supported_only", action="store_false")
    parser.add_argument("--case-ids", nargs="*", type=int)
    args = parser.parse_args()

    build_runner()
    all_cases = json.load(open(PERF_JSON))
    cases = select_cases(all_cases, args)
    results = []
    selected_ids = {c["id"] for c in cases}
    skipped = [c["id"] for c in all_cases if c["id"] not in selected_ids and not is_supported_case(c)]
    for item in cases:
        metrics = run_case(item, args.warmup, args.repeat)
        inputs = {x["name"]: x for x in item["inputs"]}
        record = {
            "id": item["id"],
            "shape": inputs["self"]["shape"],
            "tensor_dtype": inputs["self"]["dtype"],
            "alpha_dtype": inputs["alpha"]["dtype"],
            "scale_dtype": inputs["scale"]["dtype"],
            "input_scale_dtype": inputs["inputScale"]["dtype"],
            "ok": metrics.get("ok", False),
            "avg_us": metrics.get("avg_us"),
            "bad_count": metrics.get("bad_count"),
            "max_abs_diff": metrics.get("max_abs_diff"),
            "stderr": metrics.get("stderr", ""),
        }
        results.append(record)
        print(json.dumps(record, ensure_ascii=False))

    avg_list = [r["avg_us"] for r in results if r["ok"] and r["avg_us"] is not None]
    summary = {
        "cases": len(results),
        "supported_only": args.supported_only,
        "skipped_unsupported_case_ids": skipped,
        "run_all_pass": all(r["ok"] for r in results),
        "accuracy_all_pass": all(r["ok"] and r["bad_count"] == 0 for r in results),
        "avg_us_min": min(avg_list) if avg_list else None,
        "avg_us_median": statistics.median(avg_list) if avg_list else None,
        "avg_us_max": max(avg_list) if avg_list else None,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["run_all_pass"] and summary["accuracy_all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
