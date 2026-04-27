#!/usr/bin/env python3
import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path


ROOT = Path("/home/tyt")
OP_DIR = ROOT / "cann/ops-nn/activation/hard_swish"
ATK_DIR = ROOT / "atk/aclnnHardswish"
PERF_JSON = ATK_DIR / "all_aclnnHardswish_Perf.json"
RUNNER_SRC = OP_DIR / "examples/atk_hardswish_runner.cpp"
RUNNER_SHIM_SRC = OP_DIR / "examples/op_log_shim.cpp"
RUNNER_BIN = OP_DIR / "examples/atk_hardswish_runner"
SUPPORTED_TENSOR_DTYPES = {"fp16", "fp32", "bf16"}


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
    override = os.environ.get("HARDSWISH_ATK_VENDOR_ROOT")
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
    return None


def detect_build_lib_root():
    path = ROOT / "cann/ops-nn/build"
    if (path / "libopapi_nn.so").exists():
        return path
    return None


def make_env_script():
    toolkit_root = detect_toolkit_root()
    vendor_root = detect_vendor_root()
    build_lib_root = detect_build_lib_root()
    lines = []
    if (toolkit_root / "bin/setenv.bash").exists():
        lines.append(f"source {toolkit_root}/bin/setenv.bash >/dev/null 2>&1")
    elif (toolkit_root / "set_env.sh").exists():
        lines.append(f"source {toolkit_root}/set_env.sh >/dev/null 2>&1")
    else:
        raise FileNotFoundError(f"no toolkit env script under {toolkit_root}")
    if vendor_root is not None:
        lines.append(f"export ASCEND_CUSTOM_OPP_PATH={vendor_root}")
        lines.append(
            f"export LD_LIBRARY_PATH={vendor_root}/op_api/lib:{vendor_root}/op_proto/lib/linux/aarch64:"
            f"{vendor_root}/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:{vendor_root}/op_tiling/lib/linux/aarch64:"
            f"${{LD_LIBRARY_PATH}}"
        )
        lines.append(f"export ASCEND_CUSTOM_OPP_PATH={vendor_root}:${{ASCEND_CUSTOM_OPP_PATH#*:}}")
        lines.append("export CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH%%:*}")
    elif build_lib_root is not None:
        lines.append(f"export BUILD_LIB_ROOT={build_lib_root}")
        lines.append(f"export LD_LIBRARY_PATH={build_lib_root}:${{LD_LIBRARY_PATH}}")
        lines.append(f"export ASCEND_OPP_PATH={build_lib_root}/opp:${{ASCEND_OPP_PATH}}")
    else:
        raise FileNotFoundError("cannot find custom_nn vendor package or ops-nn build/libopapi_nn.so")
    lines.append("export INCLUDE_PATH=${ASCEND_HOME_PATH}/include")
    lines.append("export EAGER_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64")
    return "\n".join(lines)


def build_runner():
    env_script = make_env_script()
    vendor_root = detect_vendor_root()
    build_lib_root = detect_build_lib_root()
    if vendor_root is not None:
        cmd = rf"""
{env_script}
g++ {RUNNER_SRC} \
  {RUNNER_SHIM_SRC} \
  -I {OP_DIR}/op_host/op_api \
  -I ${{CUSTOM_OPP_PATH}}/op_api/include \
  -I ${{INCLUDE_PATH}} \
  -I ${{INCLUDE_PATH}}/aclnnop \
  -L ${{CUSTOM_OPP_PATH}}/op_api/lib \
  -L ${{EAGER_LIBRARY_PATH}} \
  -lcust_opapi -lascendcl -lnnopbase \
  -Wl,--allow-shlib-undefined \
  -O2 -std=c++17 -o {RUNNER_BIN} \
  -Wl,-rpath=${{CUSTOM_OPP_PATH}}/op_api/lib
"""
    else:
        cmd = rf"""
{env_script}
g++ {RUNNER_SRC} \
  -I {OP_DIR}/op_host/op_api \
  -I ${{INCLUDE_PATH}} \
  -I ${{INCLUDE_PATH}}/aclnnop \
  -L {build_lib_root} \
  -L ${{EAGER_LIBRARY_PATH}} \
  -lopapi_nn -lascendcl -lnnopbase \
  -O2 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 -o {RUNNER_BIN} \
  -Wl,-rpath={build_lib_root}
"""
    subprocess.run(["bash", "-lc", cmd], check=True)


def shape_to_arg(shape):
    if not shape:
        return "-"
    return ",".join(str(v) for v in shape)


def tensor_spec_to_arg(spec):
    if isinstance(spec, list) and len(spec) == 2:
        return f"range:{spec[0]}:{spec[1]}"
    if isinstance(spec, list) and spec:
        return f"range:{spec[0]}:{spec[0]}"
    if isinstance(spec, dict) and spec.get("name") == "nd":
        mean = spec.get("mean", [-3, 3])
        std = spec.get("std", [1, 5])
        return f"nd:{mean[0]}:{mean[1]}:{std[0]}:{std[1]}"
    return "range:-10:10"


def is_supported_case(item):
    return item["inputs"][0]["dtype"] in SUPPORTED_TENSOR_DTYPES


def run_case(item, warmup, repeat):
    tensor = item["inputs"][0]
    env_script = make_env_script()
    cmd = rf"""
{env_script}
{RUNNER_BIN} "{shape_to_arg(tensor['shape'])}" "{tensor['dtype']}" "{tensor_spec_to_arg(tensor['range_values'])}" \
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
        tensor = item["inputs"][0]
        record = {
            "id": item["id"],
            "shape": tensor["shape"],
            "tensor_dtype": tensor["dtype"],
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
    raise SystemExit(main())
