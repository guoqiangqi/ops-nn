#!/usr/bin/env python3
import argparse
import json
import statistics
import subprocess
from pathlib import Path


ROOT = Path("/home/tyt")
OP_DIR = ROOT / "cann/ops-nn/activation/threshold"
ATK_DIR = ROOT / "atk/aclnnThreshold"
PERF_JSON = ATK_DIR / "all_aclnnThreshold_Perf.json"
RUNNER_SRC = OP_DIR / "examples/atk_threshold_runner.cpp"
RUNNER_BIN = OP_DIR / "examples/atk_threshold_runner"


def detect_toolkit_root():
    for path in (
        Path("/usr/local/Ascend/cann-9.0.0"),
        Path("/usr/local/Ascend/ascend-toolkit/latest"),
        Path("/usr/local/Ascend/ascend-toolkit"),
    ):
        if path.exists():
            return path
    raise FileNotFoundError("cannot find Ascend toolkit root")


def make_env_script():
    toolkit_root = detect_toolkit_root()
    lines = []
    if (toolkit_root / "bin/setenv.bash").exists():
        lines.append(f"source {toolkit_root}/bin/setenv.bash >/dev/null 2>&1")
    elif (toolkit_root / "set_env.sh").exists():
        lines.append(f"source {toolkit_root}/set_env.sh >/dev/null 2>&1")
    else:
        raise FileNotFoundError(f"no toolkit env script under {toolkit_root}")
    lines.append("export INCLUDE_PATH=${ASCEND_HOME_PATH}/include")
    lines.append("export EAGER_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64")
    return "\n".join(lines)


def build_runner():
    env_script = make_env_script()
    cmd = rf"""
{env_script}
g++ {RUNNER_SRC} \
  -I ${{INCLUDE_PATH}} \
  -I ${{INCLUDE_PATH}}/aclnnop \
  -L ${{EAGER_LIBRARY_PATH}} \
  -lopapi -lascendcl -lnnopbase \
  -O2 -std=c++17 -o {RUNNER_BIN} \
  -Wl,-rpath=${{EAGER_LIBRARY_PATH}}
"""
    subprocess.run(["bash", "-lc", cmd], check=True)


def shape_to_arg(shape):
    if not shape:
        return "-"
    return ",".join(str(v) for v in shape)


def range_to_arg(spec):
    if isinstance(spec, list) and len(spec) == 2:
        return f"range:{spec[0]}:{spec[1]}"
    if isinstance(spec, list) and len(spec) == 1:
        return f"range:{spec[0]}:{spec[0]}"
    return "range:-10:10"


def run_case(item, warmup, repeat):
    inputs = {x["name"]: x for x in item["inputs"]}
    env_script = make_env_script()
    cmd = rf"""
{env_script}
{RUNNER_BIN} \
  "{shape_to_arg(inputs['self']['shape'])}" \
  "{inputs['self']['dtype']}" \
  "{range_to_arg(inputs['self']['range_values'])}" \
  "{range_to_arg(inputs['threshold']['range_values'])}" \
  "{range_to_arg(inputs['value']['range_values'])}" \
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
    parser.add_argument("--case-ids", nargs="*", type=int)
    args = parser.parse_args()

    build_runner()
    all_cases = json.load(open(PERF_JSON))
    cases = select_cases(all_cases, args)
    results = []
    for item in cases:
        metrics = run_case(item, args.warmup, args.repeat)
        tensor = next(x for x in item["inputs"] if x["name"] == "self")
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
