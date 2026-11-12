"""Exhaustive requested attribute/presence matrix; no operator constraints pruned."""
import argparse
import itertools
import json
from collections import Counter
from pathlib import Path


def profiles(y):
    return {
        "aligned": ([16, 24, 8], [16*y, 24*y, 8*y], [8, 16, 8], [8*y, 16*y, 4*y]),
        "unaligned": ([9, 17, 7], [9*y+3, 17*y-1, 5*y+1], [7, 9, 3], [7*y-1, 13*y+1, 3*y-1]),
        "mixed_zero": ([0, 1, 8, 9, 17], [0, y-1, y, y+1, 2*y+3], [0, 1, 7, 3, 9], [0, 0, y-1, y+1, y+3]),
    }


def classify(s):
    p = s["presence"]
    if not p[0]:
        return 161001, "cuSqlenQ_null"
    if not p[1] and not p[3]:
        return 161002, "both_KV_lengths_null"
    if s["block_y"] == 32:
        return 161002, "blockY_32_rejected"
    if not s["is_causal"]:
        return 161002, "noncausal_rejected"
    return 0, "accuracy"


def atk_case(s):
    return {
        "id": s["id"], "default_seed": s["seed"], "name": "union_sparse_gen",
        "aclnn_name": "", "version": "v1", "api": "pytorch",
        "api_type": "executor_union_sparse_gen_generalization", "expected_error_msg": None,
        "backward": False, "standard": {"acc": {"single_bm": {}}, "perf": "not_key"},
        "outputs": None,
        "inputs": [{"name": "npu_marker", "type": "tensor", "required": True,
                    "dtype": "int32", "shape": [1], "range_values": [0, 0], "backward": False}],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = []
    for y, causal, residual, sorted_, presence, maxima in itertools.product(
        (4, 8, 16, 32, 128), (False, True), (0, 1), (False, True),
        itertools.product((False, True), repeat=4), itertools.product((False, True), repeat=2)
    ):
        for profile, (q, kv, sq, sk) in profiles(y).items():
            s = dict(id=len(specs), block_x=1, block_y=y, union_size=8,
                     is_causal=causal, residual_block_mode=residual,
                     is_input_idx_sorted=sorted_, layout_sparse_pattern=4,
                     presence=list(presence), maxima=list(maxima), profile=profile,
                     q_storage=q, kv_storage=kv, q_used=sq, kv_used=sk,
                     heads=2, top_k=9, seed=20261111 + y)
            eq = sq if presence[2] else q
            ek = sk if presence[3] else kv
            s["max_q_seqlen"] = max(eq) if maxima[0] else -1
            s["max_kv_seqlen"] = max(ek) if maxima[1] else -1
            status, reason = classify(s)
            s.update(contract_status=status, current_contract=reason,
                     suite="accuracy" if status == 0 else "interface",
                     user_expected_error=(not causal and residual == 1))
            specs.append(s)
    assert len(specs) == 7680
    for suite in ("accuracy", "interface"):
        (out / (suite + ".json")).write_text(json.dumps([atk_case(s) for s in specs if s["suite"] == suite], indent=2) + "\n")
    (out / "specs.json").write_text(json.dumps({str(s["id"]): s for s in specs}, indent=2) + "\n")
    # The first positive, each current rejection, and all profile types exercise the harness.
    smoke = []
    seen = set()
    for s in specs:
        key = (s["current_contract"], s["profile"])
        if key not in seen:
            smoke.append(atk_case(s))
            seen.add(key)
    (out / "smoke.json").write_text(json.dumps(smoke, indent=2) + "\n")
    print(json.dumps({"cases": len(specs), "suites": dict(Counter(s["suite"] for s in specs)),
                      "contracts": dict(Counter(s["current_contract"] for s in specs))}, indent=2))


if __name__ == "__main__":
    main()
