#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Merge custom.log and baseline.log (emitted by bench_nll_loss) into a single
# machine-readable perf_results.json. Matches cases by idx, computes
# speedup = baseline_avg_us / custom_avg_us per case, plus overall means.
import json
import sys


def parse_log(path):
    header = None
    cases = {}
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("BENCH|"):
                header = dict(
                    kv.split("=", 1) for kv in line[len("BENCH|"):].split("|") if "=" in kv
                )
            elif line.startswith("CASE|"):
                kv = dict(
                    item.split("=", 1) for item in line[len("CASE|"):].split("|") if "=" in item
                )
                cases[int(kv["idx"])] = kv
    return header, cases


def main():
    custom_log, baseline_log, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    custom_header, custom_cases = parse_log(custom_log)
    baseline_header, baseline_cases = parse_log(baseline_log)

    results = []
    speedups = []
    for idx in sorted(set(custom_cases) | set(baseline_cases)):
        cc = custom_cases.get(idx)
        bc = baseline_cases.get(idx)
        entry = {"idx": idx}
        meta = cc or bc
        entry["name"] = meta.get("name")
        entry["shape"] = f"N={meta.get('N')},C={meta.get('C')}"
        entry["N"] = int(meta.get("N"))
        entry["C"] = int(meta.get("C"))
        entry["dtype"] = meta.get("dtype")
        entry["reduction"] = meta.get("red")
        entry["ignore_index"] = int(meta.get("ign")) if meta.get("ign") else None

        cust_ok = cc is not None and cc.get("status") == "OK"
        base_ok = bc is not None and bc.get("status") == "OK"
        entry["custom_avg_us"] = round(float(cc["avg_us"]), 3) if cust_ok else None
        entry["custom_min_us"] = round(float(cc["min_us"]), 3) if cust_ok else None
        entry["custom_ws_bytes"] = int(cc["ws"]) if cust_ok else None
        entry["baseline_avg_us"] = round(float(bc["avg_us"]), 3) if base_ok else None
        entry["baseline_min_us"] = round(float(bc["min_us"]), 3) if base_ok else None
        entry["baseline_ws_bytes"] = int(bc["ws"]) if base_ok else None

        if cust_ok and base_ok and float(cc["avg_us"]) > 0.0:
            sp = float(bc["avg_us"]) / float(cc["avg_us"])
            entry["speedup"] = round(sp, 3)
            speedups.append(sp)
        else:
            entry["speedup"] = None
            entry["note"] = "custom_fail" if not cust_ok else ("baseline_fail" if not base_ok else "na")
        results.append(entry)

    overall = {
        "num_cases": len(results),
        "num_compared": len(speedups),
        "mean_speedup": round(sum(speedups) / len(speedups), 3) if speedups else None,
        "geomean_speedup": None,
        "mean_custom_avg_us": None,
        "mean_baseline_avg_us": None,
    }
    if speedups:
        prod = 1.0
        for s in speedups:
            prod *= s
        overall["geomean_speedup"] = round(prod ** (1.0 / len(speedups)), 3)
    cust_vals = [e["custom_avg_us"] for e in results if e["custom_avg_us"] is not None]
    base_vals = [e["baseline_avg_us"] for e in results if e["baseline_avg_us"] is not None]
    if cust_vals:
        overall["mean_custom_avg_us"] = round(sum(cust_vals) / len(cust_vals), 3)
    if base_vals:
        overall["mean_baseline_avg_us"] = round(sum(base_vals) / len(base_vals), 3)

    doc = {
        "method": "env-switch host wall-clock (steady_clock over "
                  "GetWorkspaceSize + aclnnNLLLoss + aclrtSynchronizeStream), "
                  "warmup=15 timed=50, includes host launch overhead, "
                  "identical in-harness inputs both sides",
        "device": "ascend910b (910B3), device 0",
        "custom_env": custom_header,
        "baseline_env": baseline_header,
        "speedup_definition": "baseline_avg_us / custom_avg_us (>1 means custom faster)",
        "cases": results,
        "overall": overall,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
