#!/usr/bin/env python3
"""泛化性能用例集精度测试: 读 index_put_perf_general_cases.jsonl, 逐例构造输入,
对比 torch.index_put 基准(NPU 侧走 custom_nn 的 aclnnIndexPutImpl), 输出逐例精度与汇总。

口径: MERE < thr 且 MARE < 10*thr; int8 逐位一致。
"""
import json
import os
import sys

import torch
import torch_npu

DEVICE = "npu:0"
THRESHOLD = {
    "int8": 0.0,
    "float16": 2**-10,
    "bfloat16": 2**-7,
    "float32": 2**-13,
}


def build_inputs(case, seed):
    torch.manual_seed(seed)
    m = {i["name"]: i for i in case["inputs"]}
    shape = m["self"]["shape"]
    dtype = getattr(torch, m["self"]["dtype"])
    idx_dtype = getattr(torch, m["indices"]["dtype"])
    form = m["indices"].get("index_form", "single")
    acc = bool(m["accumulate"]["value"])

    self_t = torch.randn(shape, dtype=torch.float32).to(dtype)
    if form == "single":
        k = min(shape[0], 131072)
        # 唯一索引: 避免重复索引写序不确定性
        idx = torch.randperm(shape[0])[:k].to(idx_dtype)
        indices = [idx]
        values = torch.randn(k, *shape[1:], dtype=torch.float32).to(dtype)
    else:  # multi
        k = min(min(shape[0], shape[1]), 256)
        i0 = torch.randperm(shape[0])[:k].to(idx_dtype)
        i1 = torch.randperm(shape[1])[:k].to(idx_dtype)
        indices = [i0, i1]
        values = torch.randn(k, *shape[2:], dtype=torch.float32).to(dtype)
    return self_t, indices, values, acc


def compute_metrics(npu, ref):
    npu_f = npu.cpu().float()
    ref_f = ref.float()
    abs_err = (npu_f - ref_f).abs()
    rel = abs_err / (ref_f.abs() + 1e-7)
    return abs_err.max().item(), abs_err.mean().item(), rel.max().item(), rel.mean().item()


def main():
    case_file = sys.argv[1] if len(sys.argv) > 1 else "index_put_perf_general_cases.jsonl"
    with open(case_file) as f:
        cases = [json.loads(l) for l in f if l.strip()]

    results = []
    for i, case in enumerate(cases):
        name = case.get("name", f"case{i}")
        m = {x["name"]: x for x in case["inputs"]}
        dtype = m["self"]["dtype"]
        thr = THRESHOLD[dtype]
        try:
            self_t, indices, values, acc = build_inputs(case, seed=i + 1)
            ref = torch.index_put(self_t, [idx if idx is not None else None for idx in indices],
                                  values, accumulate=acc)
            npu_out = torch.index_put(self_t.to(DEVICE),
                                      [idx.to(DEVICE) if idx is not None else None for idx in indices],
                                      values.to(DEVICE), accumulate=acc)
            max_abs, mean_abs, mare, mere = compute_metrics(npu_out, ref)
            if thr == 0.0:
                passed = max_abs == 0.0
            else:
                passed = (mere < thr) and (mare < 10 * thr)
        except Exception as e:
            max_abs = mean_abs = mare = mere = -1.0
            passed = False
            print(f"  [ERROR] {name}: {e}", file=sys.stderr)
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}: shape={m['self']['shape']} dtype={dtype} "
              f"acc={m['accumulate']['value']} form={m['indices'].get('index_form','single')} "
              f"| MERE={mere:.2e} MARE={mare:.2e} thr={thr:.2e} | {m['self']['shape']}")
        results.append({
            "name": name, "dtype": dtype, "accumulate": m["accumulate"]["value"],
            "index_form": m["indices"].get("index_form", "single"),
            "shape": list(m["self"]["shape"]),
            "max_abs_err": max_abs, "mean_abs_err": mean_abs, "MARE": mare, "MERE": mere,
            "threshold": thr, "passed": passed,
        })

    total = len(results)
    passed_n = sum(1 for r in results if r["passed"])
    print(f"\n{'=' * 70}\n  IndexPut 泛化用例精度 Summary\n"
          f"  Total: {total} | Passed: {passed_n} | Failed: {total - passed_n}\n{'=' * 70}")
    report_path = os.path.join(os.path.dirname(os.path.abspath(case_file)),
                               "index_put_general_precision_report.json")
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"report -> {report_path}")
    return 0 if passed_n == total else 1


if __name__ == "__main__":
    sys.exit(main())
