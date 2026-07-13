#!/usr/bin/env python3
"""
判断 failed 用例是否因 cumsum 累计误差导致。
用法: python check_cumsum_boundary.py <case_id> [<case_id> ...]
  --json  all_apply_top_k_top_p_double.json 路径 (默认同目录)
  --dev   设备输出 pt (output_0.pt)
  --ref   参考输出 pt (output_0.pt)
  --atk   atk_output 根目录 (自动找 pt)

示例:
  python check_cumsum_boundary.py 133 314 --atk /home/x50058518/atk_apply_topktopp_310p/atk_output
  python check_cumsum_boundary.py 133 --dev dev_133.pt --ref ref_133.pt --json all_apply_top_k_top_p_double.json
"""
import argparse, json, os, glob, sys
import torch


def find_pts(atk_dir, case_id):
    pattern = os.path.join(atk_dir, "**", str(case_id), "output_0.pt")
    pts = glob.glob(pattern, recursive=True)
    if not pts:
        return None, None
    # 按 mtime 降序排（最新的在前）
    pts.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    dev_pts = [p for p in pts if "pyaclnn" in p]
    ref_pts = [p for p in pts if "npu" in p]
    if dev_pts:
        print(f"  found {len(dev_pts)} dev pt(s):")
        for p in dev_pts:
            tag = "  <- using" if p == dev_pts[0] else ""
            print(f"    {p}{tag}")
    if ref_pts:
        print(f"  found {len(ref_pts)} ref pt(s):")
        for p in ref_pts:
            tag = "  <- using" if p == ref_pts[0] else ""
            print(f"    {p}{tag}")
    return (dev_pts[0] if dev_pts else None), (ref_pts[0] if ref_pts else None)


def load_tensor(path):
    t = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(t, dict):
        for k in ("output", "result", "data", "tensor"):
            if k in t:
                return load_tensor(t[k])
        return load_tensor(list(t.values())[0])
    if isinstance(t, (list, tuple)):
        return load_tensor(t[0])
    return t


def check_case(case_id, json_path, dev_pt, ref_pt, atk_dir):
    print(f"\n{'='*60}")
    print(f"Case {case_id}")
    print(f"{'='*60}")

    with open(json_path) as f:
        cases = json.load(f)
    case = None
    for c in cases:
        if c["id"] == case_id:
            case = c
            break
    if case is None:
        print(f"  [ERROR] case {case_id} not found in {json_path}")
        return False

    shape = case["inputs"][0]["shape"]
    dtype_str = case["inputs"][0]["dtype"]
    vocab = shape[1]
    batch = shape[0]
    print(f"  shape: {shape}  dtype: {dtype_str}  mode: {'B' if vocab > 8192 else 'A' if vocab > 1024 else 'C'}")

    if dev_pt is None or ref_pt is None:
        if atk_dir:
            dev_pt, ref_pt = find_pts(atk_dir, case_id)
    if dev_pt is None or ref_pt is None:
        print(f"  [ERROR] cannot find output_0.pt for case {case_id}")
        print(f"    try: --atk <atk_output_dir>  or  --dev <path> --ref <path>")
        return False

    print(f"  dev pt: {dev_pt}")
    print(f"  ref pt: {ref_pt}")

    dev = load_tensor(dev_pt).float()
    ref = load_tensor(ref_pt).float()

    diff = dev != ref
    diff_count = int(diff.sum().item())
    print(f"  total diff: {diff_count}")

    if diff_count == 0:
        print(f"  [PASS] no diff")
        return True

    naninf_dev = torch.isinf(dev) | torch.isnan(dev)
    naninf_ref = torch.isinf(ref) | torch.isnan(ref)
    naninf_diff = naninf_dev != naninf_ref
    naninf_count = int(naninf_diff.sum().item())
    print(f"  nan/inf mismatch: {naninf_count}")

    if naninf_count == 0:
        print(f"  [UNKNOWN] diff exists but no nan/inf mismatch (not cumsum boundary)")
        return False

    idx = diff.nonzero()
    print(f"  diff positions (first 10):")
    cumsum_boundary_count = 0
    for i in idx[:10]:
        b, v = i[0].item(), i[1].item()
        dv = dev[b, v].item()
        rv = ref[b, v].item()
        dev_is_inf = torch.isinf(torch.tensor(dv)).item()
        ref_is_inf = torch.isinf(torch.tensor(rv)).item()
        direction = "dev=-inf,ref=value" if dev_is_inf else "dev=value,ref=-inf" if ref_is_inf else "value diff"
        print(f"    [{b},{v}] dev={dv} ref={rv}  ({direction})")

    print(f"\n  --- cumsum boundary analysis ---")

    sorted_val, sorted_idx = torch.sort(
        ref.clamp(min=-65504).to(torch.float32), dim=-1, descending=False, stable=True
    )

    k = torch.tensor([case["inputs"][2]["range_values"][1]] * batch)
    kth_idx = sorted_val.size(1) - k
    kth_value = sorted_val.gather(1, kth_idx.unsqueeze(1))
    top_k_mask = sorted_val < kth_value
    sorted_val[top_k_mask] = float("-inf")
    softmax = sorted_val.softmax(dim=-1)
    cumsum = softmax.cumsum(dim=-1)

    p_vals = torch.linspace(0, 1, batch)
    if case["inputs"][1]["range_values"]:
        p_lo, p_hi = case["inputs"][1]["range_values"]
        p_vals = torch.tensor([p_lo + (p_hi - p_lo) * (i / max(batch - 1, 1)) for i in range(batch)])

    threshold = 1.0 - p_vals
    chunks = (vocab + 1023) // 1024

    for i in idx:
        b, v_orig = i[0].item(), i[1].item()
        j = (sorted_idx[b] == v_orig).nonzero().squeeze().item()
        cs = cumsum[b, j].item()
        thr = threshold[b].item()
        diff_val = cs - thr
        chunk_idx = j // 1024
        ulp = max(abs(cs), 1e-30) * 2**-23
        ulp_count = abs(diff_val) / ulp if ulp > 0 else float('inf')
        mask = (cs <= thr)

        is_boundary = abs(diff_val) < 1e-4
        reason = ""
        if is_boundary:
            cumsum_boundary_count += 1
            reason = f"CUMSUM BOUNDARY (diff={diff_val:.2e}, ~{ulp_count:.1f} ULP, chunk {chunk_idx}/{chunks})"
        else:
            reason = f"NOT BOUNDARY (diff={diff_val:.2e}, far from 1-p)"

        print(f"    [{b},{v_orig}] sorted_idx={j} cumsum={cs:.12f} 1-p={thr:.12f} "
              f"diff={diff_val:.2e} mask={mask} -> {reason}")

    print(f"\n  cumsum boundary flips: {cumsum_boundary_count}/{diff_count}")

    if cumsum_boundary_count == diff_count and diff_count <= 2:
        print(f"  [CONCLUSION] ALL diffs are cumsum boundary precision flips (<= {diff_count} element(s))")
        print(f"  -> This is a known top-p boundary precision issue, NOT a logic bug.")
        print(f"  -> Recommend: tolerate as per 'symmetric diff <= 1' policy.")
        return True
    elif cumsum_boundary_count > 0:
        print(f"  [CONCLUSION] {cumsum_boundary_count}/{diff_count} are cumsum boundary, rest may be logic bugs.")
        return False
    else:
        print(f"  [CONCLUSION] No cumsum boundary found -> likely a logic bug, investigate further.")
        return False


def main():
    parser = argparse.ArgumentParser(description="Check if failed cases are cumsum boundary precision flips")
    parser.add_argument("case_ids", type=int, nargs="+", help="failed case IDs")
    parser.add_argument("--json", default="all_apply_top_k_top_p_double.json", help="case json path")
    parser.add_argument("--dev", help="device output pt (single case)")
    parser.add_argument("--ref", help="reference output pt (single case)")
    parser.add_argument("--atk", help="atk_output root dir (auto-find pts)")
    args = parser.parse_args()

    json_path = args.json
    if not os.path.isabs(json_path):
        json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), json_path)

    results = {}
    for cid in args.case_ids:
        results[cid] = check_case(cid, json_path, args.dev, args.ref, args.atk)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for cid, ok in results.items():
        tag = "CUMSUM BOUNDARY (precision, not bug)" if ok else "NEEDS INVESTIGATION"
        print(f"  case {cid}: {tag}")


if __name__ == "__main__":
    main()
