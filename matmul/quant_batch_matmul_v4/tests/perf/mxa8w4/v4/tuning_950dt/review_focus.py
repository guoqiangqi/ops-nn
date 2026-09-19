"""Review a completed CMCT bracket; a targeted cohort is not a full-suite result."""
import argparse
import collections
import hashlib
import json
import statistics
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def review(directory, historical):
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text())
    assert summary["all_full_outputs_exact"]
    reports = []
    for source in summary["sources"]:
        path = Path(source["path"])
        assert sha(path) == source["sha256"]
        report = json.loads(path.read_text())
        assert report["completed"] and report["all_pass"]
        assert len(report["cases"]) == summary["count"]
        reports.append(report)
    assert len(reports) == 3
    assert reports[0]["batch_plan"] == reports[1]["batch_plan"] == reports[2]["batch_plan"]
    old = {c["tag"]: c for c in json.loads(historical.read_text())["cases"]}
    rows = []
    for before, candidate, after in zip(*(r["cases"] for r in reports)):
        for key in ("tag", "m", "k", "n", "dtype", "layout", "bias", "seed",
                    "input_sha256", "actual_bits_sha256"):
            assert before[key] == candidate[key] == after[key], (candidate["tag"], key)
        b, c, a = [r["timing"]["summary"]["mean_us"] for r in (before, candidate, after)]
        ref = (b + a) / 2
        row = {k: candidate[k] for k in ("tag", "m", "k", "n", "dtype", "layout", "bias")}
        row.update(baseline_us=ref, candidate_us=c, before_us=b, after_us=a,
                   pct=100 * (c / ref - 1), delta_us=c - ref,
                   baseline_drift_pct=100 * (a / b - 1),
                   above_both_by3pct=c > 1.03 * max(b, a),
                   faster_than_both=c < min(b, a),
                   reporting_small_kn=candidate["k"] <= 1024 and candidate["n"] <= 1024)
        if candidate["tag"] in old:
            previous = old[candidate["tag"]]
            for key in ("m", "k", "n", "dtype", "layout", "bias", "seed",
                        "input_sha256", "actual_bits_sha256"):
                assert candidate[key] == previous[key], (candidate["tag"], key)
            old_us = previous["timing"]["summary"]["mean_us"]
            row.update(historical_c19_us=old_us, pct_vs_historical_c19=100 * (c / old_us - 1))
        rows.append(row)
    groups = collections.defaultdict(list)
    for row in rows:
        # M=256 belongs to both original cohorts. Retain their recorded tags.
        phase = "prefill" if row["tag"].startswith("PREFILL_") else (
            "decode" if row["tag"].startswith("DECODE_") else "guard")
        groups[(phase, row["layout"], row["bias"])].append(row)
    grouped = []
    for (phase, layout, bias), values in groups.items():
        grouped.append(dict(phase=phase, layout=layout, bias=bias, count=len(values),
                            total_pct=100 * (sum(x["candidate_us"] for x in values) /
                                             sum(x["baseline_us"] for x in values) - 1),
                            arithmetic_pct=statistics.mean(x["pct"] for x in values),
                            above3=sum(x["pct"] > 3 for x in values),
                            above_both_by3=sum(x["above_both_by3pct"] for x in values),
                            maximum_delta_us=max(x["delta_us"] for x in values)))
    return dict(candidate=summary["candidate"], protocol=summary["protocol"],
                scope="targeted cohort only; not representative of all 2400 cases",
                historical_comparison="cross-session; input/output hashes checked, addresses may differ",
                small_kn_definition="reporting convention K<=1024 and N<=1024; not the original 576 suite",
                count=len(rows), all_full_outputs_exact=True,
                main_pass=summary["main_pass"],
                above3=sum(x["pct"] > 3 for x in rows),
                above_both_by3=sum(x["above_both_by3pct"] for x in rows),
                baseline_drift_above3=sum(abs(x["baseline_drift_pct"]) > 3 for x in rows),
                groups=grouped, rows=sorted(rows, key=lambda x: x["delta_us"], reverse=True),
                sources=[dict(path=str(summary_path), sha256=sha(summary_path)),
                         dict(path=str(historical), sha256=sha(historical))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(args.directory, args.historical)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("candidate", "count", "main_pass", "above3",
                                            "above_both_by3", "baseline_drift_above3")}))
