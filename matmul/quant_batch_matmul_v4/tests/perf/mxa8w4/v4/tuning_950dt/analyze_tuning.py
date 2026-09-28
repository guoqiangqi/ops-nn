#!/usr/bin/env python3
"""Compare complete 300-case groups without mixing partial or incorrect runs."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime
from pathlib import Path

GROUPS = [f"{phase}_{layout}_{bias}" for phase in ("decode", "prefill")
          for layout in ("nd", "nz") for bias in ("nobias", "bias")]


def read_complete(path):
    data = json.loads(path.read_text())
    assert data["completed"] and data["all_pass"], f"Incomplete/incorrect run: {path}"
    assert len(data["cases"]) == 300, f"Not a complete 300-case group: {path}"
    assert len({c["tag"] for c in data["cases"]}) == 300, f"Duplicate case tags: {path}"
    for case in data["cases"]:
        assert case["pass_check"], (path, case["tag"])
        assert case["timing"]["summary"]["samples"] == 300, (path, case["tag"])
    return data


def summarize(rows):
    return {
        "count": len(rows),
        "total_time_change_pct": 100 * (sum(r["candidate_us"] for r in rows) /
                                       sum(r["cmct_us"] for r in rows) - 1),
        "arithmetic_mean_change_pct": statistics.mean(r["change_pct"] for r in rows),
        "geometric_mean_change_pct": 100 * (math.exp(statistics.mean(
            math.log(r["candidate_us"] / r["cmct_us"]) for r in rows)) - 1),
        "above_3pct": sum(r["change_pct"] > 3 for r in rows),
        "above_both_cmct_runs_by_3pct": sum(r["above_both_cmct_3pct"] for r in rows),
        "non_small_above_3pct": sum(r["change_pct"] > 3 and not r["small_kn"] for r in rows),
        "small_kn_above_5us": sum(r["small_kn"] and r["delta_us"] > 5 for r in rows),
        "above_5us_all_sizes": sum(r["delta_us"] > 5 for r in rows),
        "max_change_pct": max(r["change_pct"] for r in rows),
        "max_delta_us": max(r["delta_us"] for r in rows),
        "all_full_outputs_bit_exact": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True,
                        help="Directory containing GROUP.cmct_before.json and GROUP.cmct_after.json")
    parser.add_argument("--candidate", type=Path, required=True,
                        help="Directory containing GROUP.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--bracketed", action="store_true",
                        help="Require CMCT-before < candidate < CMCT-after acquisition start times")
    args = parser.parse_args()
    rows, groups, sources = [], {}, []
    for group in args.groups:
        paths = [args.baseline / f"{group}.cmct_before.json",
                 args.candidate / f"{group}.json",
                 args.baseline / f"{group}.cmct_after.json"]
        before, candidate, after = [read_complete(p) for p in paths]
        for data, path in zip((before, candidate, after), paths):
            assert data["group"] == group, path
            assert data["cases_sha256"] == candidate["cases_sha256"], path
            assert data["metadata"]["device_name"] == candidate["metadata"]["device_name"], path
            sources.append({"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "utc": data["metadata"]["utc"], "libraries": data["library_sha256"]})
        if args.bracketed:
            timestamps = [datetime.fromisoformat(d["metadata"]["utc"]) for d in (before, candidate, after)]
            assert timestamps[0] < timestamps[1] < timestamps[2], f"No fresh CMCT bracket: {group}"
        b = {c["tag"]: c for c in before["cases"]}
        e = {c["tag"]: c for c in after["cases"]}
        group_rows = []
        for c in candidate["cases"]:
            first, last = b[c["tag"]], e[c["tag"]]
            for key in ("m", "k", "n", "dtype", "bias", "layout", "phase", "seed", "input_sha256"):
                assert first[key] == c[key] == last[key], (group, c["tag"], key)
            assert first["actual_bits_sha256"] == c["actual_bits_sha256"] == last["actual_bits_sha256"], c["tag"]
            t0, t1, tc = [d["timing"]["summary"]["mean_us"] for d in (first, last, c)]
            ref = (t0 + t1) / 2
            row = {key: c[key] for key in ("tag", "phase", "layout", "bias", "m", "k", "n", "dtype")}
            row.update(group=group, cmct_before_us=t0, cmct_after_us=t1, cmct_us=ref, candidate_us=tc,
                       delta_us=tc-ref, change_pct=100*(tc/ref-1), cmct_drift_pct=100*(t1/t0-1),
                       above_both_cmct_3pct=tc > max(t0, t1)*1.03,
                       small_kn=c["k"] <= 1024 and c["n"] <= 1024,
                       cmct_cores="/".join(first["timing"]["block_nums"]),
                       candidate_cores="/".join(c["timing"]["block_nums"]))
            group_rows.append(row)
        groups[group] = summarize(group_rows)
        rows.extend(group_rows)
    result = {"protocol": "fresh_cmct_bracket" if args.bracketed else "across_session_screening",
              "complete_2400": len(rows) == 2400, "small_kn_definition": "K <= 1024 and N <= 1024",
              "groups": groups, "overall": summarize(rows), "sources": sources}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with (args.output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# 性能对比", "", "协议：" + ("重新夹测 CMCT。" if args.bracketed else
             "跨轮次初筛；不能替代最终 CMCT 夹测验收。"), "",
             "负值表示候选更快。总耗时变化、逐例算术平均和几何平均分别报告；不将平均收益作为最大回退达标的证明。", "",
             "|组|例数|总耗时变化|逐例算术平均|几何平均|>3%|非小KN >3%|小KN >5µs|",
             "|--|--:|--:|--:|--:|--:|--:|--:|"]
    for name, data in [*groups.items(), ("合计", result["overall"])]:
        lines.append(f"|{name}|{data['count']}|{data['total_time_change_pct']:+.3f}%|"
                     f"{data['arithmetic_mean_change_pct']:+.3f}%|{data['geometric_mean_change_pct']:+.3f}%|"
                     f"{data['above_3pct']}|{data['non_small_above_3pct']}|{data['small_kn_above_5us']}|")
    lines += ["", "此表的小 KN 定义为 K/N 均不超过 1024，与原 576 例测试集分别验收。", "",
              "完整输出均与两轮 CMCT 逐位一致。详细数据见 [comparison.csv](comparison.csv)。", "",
              "## 绝对回退最大的用例", "", "|用例|M/K/N|CMCT µs|候选 µs|差值 µs|变化|", "|--|--|--:|--:|--:|--:|"]
    for r in sorted(rows, key=lambda r: r["delta_us"], reverse=True)[:20]:
        lines.append(f"|{r['tag']}|{r['m']}/{r['k']}/{r['n']}|{r['cmct_us']:.3f}|{r['candidate_us']:.3f}|"
                     f"{r['delta_us']:+.3f}|{r['change_pct']:+.2f}%|")
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
