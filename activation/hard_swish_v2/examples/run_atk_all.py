#!/usr/bin/env python3
import json
import os
import statistics
import subprocess
from pathlib import Path


ROOT = Path("/home/tyt")
OP_DIR = ROOT / "cann/ops-nn/activation/hard_swish_v2"
ATK_DIR = ROOT / "atk/aclnnHardSwishV2"
LOG_DIR = OP_DIR / "logs"
RUNNER_SCRIPT = OP_DIR / "examples/run_atk_l0_perf.py"
RUNNER_BIN = OP_DIR / "examples/atk_hardswish_runner"
OFFICIAL_RUNNER_BIN = OP_DIR / "examples/atk_hardswish_official_runner"
ASCEND_ROOT = Path("/usr/local/Ascend/cann-9.0.0")

DATASETS = [
    ("Accu", ATK_DIR / "all_aclnnHardSwishV2_Accu.json", 0, 1),
    ("Network", ATK_DIR / "all_aclnnHardSwishV2_Network.json", 0, 1),
    ("Mem", ATK_DIR / "all_aclnnHardSwishV2_Mem.json", 0, 1),
    ("Extra", ATK_DIR / "all_aclnnHardSwishV2_extra.json", 0, 1),
    ("Boundary", ATK_DIR / "all_aclnnHardSwishV2_boundary.json", 0, 1),
    ("Abnormal", ATK_DIR / "all_aclnnHardSwishV2_abnormal.json", 0, 1),
    ("Perf", ATK_DIR / "all_aclnnHardSwishV2_Perf.json", 3, 10),
]
CHUNK_SIZE_BY_DATASET = {
    "Accu": 128,
    "Network": 32,
    "Mem": 8,
    "Extra": 64,
    "Boundary": 64,
    "Abnormal": 8,
    "Perf": 6,
}


def runtime_env_snippet(custom=True):
    lines = [f"source {ASCEND_ROOT}/bin/setenv.bash >/dev/null 2>&1"]
    if custom:
        vendor_root = Path("/home/cj/CANN/cann-9.0.0/opp/vendors/custom_nn_nn")
        lines.append(f"export CUST_LIBRARY_PATH={vendor_root}/op_api/lib")
        lines.append(f"export CUST_INCLUDE_PATH={vendor_root}/op_api/include")
        lines.append("export LD_LIBRARY_PATH=${CUST_LIBRARY_PATH}:$LD_LIBRARY_PATH")
    return "\n".join(lines)


def run_cmd(cmd, timeout=None):
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout, check=False)


def build_runner():
    # Reuse the perf script build path so include/lib selection stays aligned with the operator.
    cmd = rf"""
{runtime_env_snippet(custom=True)}
export HARDSWISH_ATK_VENDOR_ROOT=/home/cj/CANN/cann-9.0.0/opp/vendors/custom_nn_nn
export HARDSWISH_ATK_USE_BUILD_LIB=0
python3 {RUNNER_SCRIPT} --limit 0
"""
    result = run_cmd(cmd, timeout=300)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr or result.stdout)
    if not RUNNER_BIN.exists():
        raise FileNotFoundError(f"runner not built: {RUNNER_BIN}")


def build_official_runner():
    cmd = rf"""
source {ASCEND_ROOT}/bin/setenv.bash >/dev/null 2>&1
g++ {OP_DIR / 'examples/atk_hardswish_runner.cpp'} \
  -DUSE_OFFICIAL_ACLNN_HARDSWISH \
  -I ${{ASCEND_HOME_PATH}}/include \
  -I ${{ASCEND_HOME_PATH}}/include/aclnnop \
  -L ${{ASCEND_HOME_PATH}}/lib64 \
  -lopapi_nn -lascendcl -lnnopbase \
  -O2 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 -o {OFFICIAL_RUNNER_BIN}
"""
    result = run_cmd(cmd, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout)


def shape_to_arg(shape):
    if not shape:
        return "-"
    return ",".join(str(v) for v in shape)


def tensor_spec_to_arg(spec):
    if isinstance(spec, list) and len(spec) == 2:
        return f"range:{spec[0]}:{spec[1]}"
    if isinstance(spec, (int, float)):
        return f"range:{spec}:{spec}"
    if isinstance(spec, str):
        return spec
    if isinstance(spec, list) and spec:
        return str(spec[0])
    if isinstance(spec, dict) and spec.get("name") == "nd":
        mean = spec.get("mean", [-3, 3])
        std = spec.get("std", [1, 5])
        return f"nd:{mean[0]}:{mean[1]}:{std[0]}:{std[1]}"
    return "range:-10:10"


def load_existing(stdout_path):
    rows = {}
    if not stdout_path.exists():
        return rows
    for line in stdout_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if "id" in row:
            rows[row["id"]] = row
    return rows


def chunked(items, size):
    for i in range(0, len(items), size):
        yield i // size, items[i : i + size]


def write_spec(dataset_name, cases, chunk_index):
    spec_path = LOG_DIR / f"{dataset_name.lower()}_batch_{chunk_index:03d}.tsv"
    with spec_path.open("w", encoding="utf-8") as f:
        for item in cases:
            tensor = item["inputs"][0]
            f.write(
                f"{item['id']}\t{shape_to_arg(tensor['shape'])}\t{tensor['dtype']}\t"
                f"{tensor_spec_to_arg(tensor['range_values'])}\t{case_mode(dataset_name, item)}\n"
            )
    return spec_path


def run_case(item, warmup, repeat, mode):
    tensor = item["inputs"][0]
    cmd = rf"""
{runtime_env_snippet(custom=True)}
{RUNNER_BIN} "{shape_to_arg(tensor['shape'])}" "{tensor['dtype']}" "{tensor_spec_to_arg(tensor['range_values'])}" \
  {warmup} {repeat} {1000 + item['id']} {item['id']} {mode}
"""
    result = run_cmd(cmd, timeout=60)
    payload = {
        "id": item["id"],
        "shape": tensor["shape"],
        "tensor_dtype": tensor["dtype"],
        "mode": mode,
        "expected_error_msg": item.get("expected_error_msg"),
        "ok": False,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
        "returncode": result.returncode,
    }
    if result.stdout.strip():
        last = result.stdout.strip().splitlines()[-1]
        if last.startswith("{"):
            try:
                payload.update(json.loads(last))
            except Exception:
                pass
    if result.returncode == 0:
        payload["ok"] = True
    elif item.get("expected_error_msg"):
        text = "\n".join([payload["stdout"], payload["stderr"]])
        if str(item["expected_error_msg"]) in text:
            payload["ok"] = True
            payload["expected_error_matched"] = True
    return payload


def case_mode(dataset_name, item):
    if dataset_name != "Perf":
        return "workspace"
    shape = item["inputs"][0]["shape"]
    if any(dim == 0 for dim in shape):
        return "run"
    numel = 1
    for dim in shape:
        numel *= dim
        if numel > 10_000_000:
            return "workspace"
    return "run"


def run_dataset(dataset_name, dataset_path, warmup, repeat):
    cases = json.load(dataset_path.open())
    stdout_path = LOG_DIR / f"{dataset_name.lower()}.stdout.log"
    stderr_path = LOG_DIR / f"{dataset_name.lower()}.stderr.log"
    json_path = LOG_DIR / f"{dataset_name.lower()}.json"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing(stdout_path)
    rows = dict(existing)
    chunk_size = CHUNK_SIZE_BY_DATASET.get(dataset_name, 32)
    with stdout_path.open("a", encoding="utf-8") as out_f, stderr_path.open("a", encoding="utf-8") as err_f:
        for chunk_index, chunk_cases in chunked(cases, chunk_size):
            pending = [item for item in chunk_cases if rows.get(item["id"], {}).get("ok") is not True]
            if not pending:
                continue
            spec_path = write_spec(dataset_name, pending, chunk_index)
            cmd = rf"""
{runtime_env_snippet(custom=True)}
{RUNNER_BIN} --batch "{spec_path}" {warmup} {repeat}
"""
            result = run_cmd(cmd, timeout=900)
            batch_ids = set()
            for line in result.stdout.strip().splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    raw = json.loads(line)
                except Exception:
                    continue
                case_id = raw.get("case_id")
                if case_id is None:
                    continue
                item = next(x for x in pending if x["id"] == case_id)
                row = {
                    "id": case_id,
                    "shape": item["inputs"][0]["shape"],
                    "tensor_dtype": item["inputs"][0]["dtype"],
                    "mode": case_mode(dataset_name, item),
                    "expected_error_msg": item.get("expected_error_msg"),
                    "ok": True,
                    "stdout": line,
                    "stderr": "",
                    "returncode": 0,
                    **raw,
                }
                rows[case_id] = row
                batch_ids.add(case_id)
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()
            if result.returncode != 0 or len(batch_ids) != len(pending):
                if result.stderr:
                    err_f.write(result.stderr + "\n")
                for item in pending:
                    if item["id"] in batch_ids:
                        continue
                    row = run_case(item, warmup, repeat, case_mode(dataset_name, item))
                    out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if not row.get("ok"):
                        err_f.write(f"case {item['id']} returncode={row['returncode']}\n")
                        if row.get("stderr"):
                            err_f.write(row["stderr"] + "\n")
                    rows[item["id"]] = row
                out_f.flush()
                err_f.flush()
    by_id = rows
    ordered = [by_id.get(item["id"], {"id": item["id"], "ok": False}) for item in cases]
    summary = {
        "dataset": dataset_name,
        "cases_total": len(cases),
        "cases_ok": sum(1 for row in ordered if row.get("ok")),
        "cases_fail": sum(1 for row in ordered if not row.get("ok")),
        "workspace_only_cases": sum(1 for row in ordered if row.get("workspace_only") is True or row.get("mode") == "workspace"),
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
    }
    if dataset_name not in {"Boundary", "Abnormal"}:
        summary["cases_pass"] = sum(1 for row in ordered if row.get("ok") and row.get("bad_count", 0) == 0)
    json_path.write_text(json.dumps({"summary": summary, "cases": ordered}, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, ordered


def run_baseline_perf():
    cases = json.load((ATK_DIR / "all_aclnnHardSwishV2_Perf.json").open())
    build_official_runner()
    results = []
    for item in cases:
        tensor = item["inputs"][0]
        cmd = rf"""
source {ASCEND_ROOT}/bin/setenv.bash >/dev/null 2>&1
{OFFICIAL_RUNNER_BIN} "{shape_to_arg(tensor['shape'])}" "{tensor['dtype']}" "{tensor_spec_to_arg(tensor['range_values'])}" \
  3 10 {2000 + item['id']} {item['id']} run
"""
        result = run_cmd(cmd, timeout=300)
        if result.returncode != 0:
            raise RuntimeError(result.stderr or result.stdout)
        results.append({"id": item["id"], "baseline_us": json.loads(result.stdout.strip().splitlines()[-1])["avg_us"]})
    return {row["id"]: row["baseline_us"] for row in results}


def summarize_perf(perf_rows, baseline):
    results = []
    for row in perf_rows:
        base = baseline.get(row["id"])
        avg_us = row.get("avg_us")
        ratio = None if not base or avg_us is None else avg_us / base
        results.append(
            {
                "id": row["id"],
                "shape": row["shape"],
                "tensor_dtype": row["tensor_dtype"],
                "avg_us": avg_us,
                "baseline_us": base,
                "ratio_to_baseline": ratio,
                "ok": row.get("ok", False),
            }
        )
    out_path = LOG_DIR / "perf_baseline_latest.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    ratios = [row["ratio_to_baseline"] for row in results if row["ratio_to_baseline"] is not None]
    return {
        "count": len(ratios),
        "min": min(ratios) if ratios else None,
        "median": statistics.median(ratios) if ratios else None,
        "mean": statistics.mean(ratios) if ratios else None,
        "max": max(ratios) if ratios else None,
        "json": str(out_path),
    }


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    build_runner()
    dataset_summaries = []
    perf_rows = None
    for dataset_name, dataset_path, warmup, repeat in DATASETS:
        summary, rows = run_dataset(dataset_name, dataset_path, warmup, repeat)
        dataset_summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if dataset_name == "Perf":
            perf_rows = rows
    baseline = run_baseline_perf()
    perf_summary = summarize_perf(perf_rows or [], baseline)
    report = {
        "datasets": dataset_summaries,
        "perf_summary": perf_summary,
    }
    (LOG_DIR / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
