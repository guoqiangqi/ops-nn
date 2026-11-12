"""Python binding coverage for scalar attributes which cannot be nullptr."""
import argparse
import itertools
import json
from pathlib import Path
from gen_atk_union_sparse_gen_generalization import atk_case, profiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    out = Path(ap.parse_args().output_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = []
    for y, residual, sorted_, mode in itertools.product(
        (4, 8, 16, 128), (0, 1), (False, True),
        ("omit", "minus1", "zero", "exact", "loose", "none_q", "none_kv", "none_both",
         "below_q", "below_kv", "minus2_q", "minus2_kv")
    ):
        q, kv, sq, sk = profiles(y)["unaligned"]
        s = dict(id=len(specs), block_y=y, union_size=8, is_causal=True,
                 residual_block_mode=residual, is_input_idx_sorted=sorted_,
                 presence=[True]*4, q_storage=q, kv_storage=kv, q_used=sq, kv_used=sk,
                 heads=2, top_k=9, seed=20261111+y, profile="unaligned", max_mode=mode)
        maxima = {"max_q_seqlen": max(sq), "max_kv_seqlen": max(sk)}
        expected = 0
        if mode == "omit":
            maxima = {}
        elif mode in {"minus1", "zero"}:
            maxima = dict.fromkeys(maxima, -1 if mode == "minus1" else 0)
        elif mode == "loose":
            maxima = {k: v+1 for k, v in maxima.items()}
        elif mode.startswith("none_"):
            for key, side in (("max_q_seqlen", "q"), ("max_kv_seqlen", "kv")):
                if mode in {"none_"+side, "none_both"}:
                    maxima[key] = None
            expected = 1  # TypeError: comparison of None with integer.
        elif mode.startswith("below_") or mode.startswith("minus2_"):
            key = "max_q_seqlen" if mode.endswith("_q") else "max_kv_seqlen"
            maxima[key] = maxima[key]-1 if mode.startswith("below_") else -2
            expected = 2  # torch._check -> RuntimeError.
        s.update(maxima_kwargs=maxima, expected_exception=expected,
                 suite="binding_error" if expected else "binding_accuracy")
        specs.append(s)
    cases = [atk_case(s) for s in specs]
    for c in cases:
        c["api_type"] = "executor_union_sparse_gen_maxima"
    (out / "maxima.json").write_text(json.dumps(cases, indent=2)+"\n")
    (out / "maxima_specs.json").write_text(json.dumps({str(s["id"]):s for s in specs}, indent=2)+"\n")
    print(json.dumps({"total":len(specs), "accuracy":sum(not s["expected_exception"] for s in specs),
                      "expected_errors":sum(bool(s["expected_exception"]) for s in specs)}, indent=2))


if __name__ == "__main__":
    main()
