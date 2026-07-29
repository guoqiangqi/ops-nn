#!/usr/bin/env python3
"""Repair fused_sgd blackbox CSV output_tensor_indexes / tensor_view_shapes.

Root cause: the shared ascendc-st-design generate_test_cases.py materialises
in-place output tensors (params_out / grads_out / y) as *separate* tensor slots
in tensor_view_shapes with independently-sampled (garbage) shapes, and computes
output_tensor_indexes against a flattened tensor count. fused_sgd outputs are
IN-PLACE aliases of inputs (params_out<-params, grads_out<-grads, y<-x), so:
  * appended output slots must be removed from tensor_view_shapes/tensor_dtypes,
  * tensor_list_distribution must drop the appended output-list lengths,
  * output_tensor_indexes must reference the input operand slot positions:
        params -> slot 0, grads -> slot 1, x(momentum) -> slot 2 (iff x present).

The number of genuine INPUT flattened tensors equals len(input_data_ranges)
(input_data_ranges is populated for inputs only). We walk tensor_view_shapes
slot-by-slot until the cumulative flattened tensor count == that number; the
prefix are the real input slots, the remainder are the spurious output slots.

x (momentum) is present iff there are >=3 input slots AND slot 2 shape-aliases
slot 0 (params); grad_scale is a single [1]-ish tensor that does not shape-alias
params. This is a lossless, deterministic repair of the CSV.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path


def count_top_level_groups(raw: str) -> int:
    """Count top-level parenthesised groups of a TTK nested tuple string.

    Works without literal_eval so inf/nan/+0/-0 tokens do not break parsing.
    The outer wrapper is a single (...) whose direct children are the groups.
    """
    raw = raw.strip()
    if not raw or raw in {"()", "None", "nan", ""}:
        return 0
    assert raw[0] == "(" and raw[-1] == ")", raw[:40]
    inner = raw[1:-1]
    depth = 0
    groups = 0
    for ch in inner:
        if ch == "(" or ch == "[":
            if depth == 0 and ch == "(":
                groups += 1
            depth += 1
        elif ch == ")" or ch == "]":
            depth -= 1
    return groups


def split_top_level_groups(raw: str) -> list[str]:
    """Return the raw substrings of each top-level (...) group inside the wrapper."""
    raw = raw.strip()
    inner = raw[1:-1]
    out: list[str] = []
    depth = 0
    start = None
    for i, ch in enumerate(inner):
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start is not None:
                out.append(inner[start:i + 1])
                start = None
    return out


def parse_dist(raw: str) -> list[int]:
    raw = raw.strip()
    if not raw or raw in {"()", "", "None"}:
        return []
    body = raw[1:-1].rstrip(",")
    if not body.strip():
        return []
    return [int(x.strip()) for x in body.split(",") if x.strip() != ""]


def slot_shapes(group_raw: str) -> list[str]:
    """Split a group '([..],[..],...)' into its element substrings (tensors)."""
    body = group_raw[1:-1]
    out = []
    depth = 0
    start = None
    for i, ch in enumerate(body):
        if ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0 and start is not None:
                out.append(body[start:i + 1])
                start = None
    # single (non-list) tensors like "1553" -> whole non-empty tokens
    if not out:
        toks = [t.strip() for t in body.split(",") if t.strip() != ""]
        return toks
    return out


def flat_count(group_raw: str) -> int:
    return len(slot_shapes(group_raw))


def fix_row(row: dict) -> tuple[dict, dict]:
    tvs = row["tensor_view_shapes"]
    groups = split_top_level_groups(tvs)
    idr = row.get("input_data_ranges", "").strip()
    n_input_flat = count_top_level_groups(idr) if idr else None

    # Determine number of input slots by matching cumulative flattened count.
    n_input_slots = None
    if n_input_flat is not None and n_input_flat > 0:
        cum = 0
        for i, g in enumerate(groups):
            cum += flat_count(g)
            if cum == n_input_flat:
                n_input_slots = i + 1
                break

    if n_input_slots is None:
        # Fallback: boundary cases (026-031) have NO appended output slots; all
        # slots are inputs. Detect via output_tensor_indexes being out of range.
        n_input_slots = len(groups)

    input_groups = groups[:n_input_slots]

    # x (momentum) present iff >=3 input slots and slot2 shape-aliases params(slot0)
    params_shapes = slot_shapes(input_groups[0])
    x_present = (
        n_input_slots >= 3
        and slot_shapes(input_groups[2]) == params_shapes
    )

    out_idx = [0, 1] + ([2] if x_present else [])

    # Rebuild tensor_view_shapes from input slots only.
    new_tvs = "(" + "".join(g + "," for g in input_groups) + ")"

    # Rebuild tensor_dtypes: keep the first n_input_flat dtypes.
    dt_groups = split_top_level_dtype(row["tensor_dtypes"])
    kept_dt = dt_groups[:sum(flat_count(g) for g in input_groups)]
    new_dtypes = "(" + "".join(t + "," for t in kept_dt) + ")"

    # Rebuild tensor_list_distribution: input TensorLists = params, grads, x(if present).
    dist = parse_dist(row.get("tensor_list_distribution", ""))
    n_input_lists = 2 + (1 if x_present else 0)
    new_dist = dist[:n_input_lists]
    new_dist_s = "(" + "".join(f"{d}," for d in new_dist) + ")" if new_dist else ""

    changed = {
        "output_tensor_indexes": (row["output_tensor_indexes"],
                                   "(" + "".join(f"{i}," for i in out_idx) + ")"),
        "tensor_view_shapes": (len(groups), n_input_slots),
        "tensor_list_distribution": (row.get("tensor_list_distribution", ""), new_dist_s),
    }

    row["output_tensor_indexes"] = "(" + "".join(f"{i}," for i in out_idx) + ")"
    row["tensor_view_shapes"] = new_tvs
    row["tensor_dtypes"] = new_dtypes
    if new_dist_s:
        row["tensor_list_distribution"] = new_dist_s
    return row, changed


def split_top_level_dtype(raw: str) -> list[str]:
    raw = raw.strip()
    if not raw or raw in {"()", ""}:
        return []
    body = raw[1:-1]
    return [t.strip() for t in body.split(",") if t.strip() != ""]


def main(paths: list[str]) -> int:
    for p in paths:
        path = Path(p)
        rows = list(csv.DictReader(open(path, newline="")))
        fieldnames = list(rows[0].keys())
        summary = {2: 0, 3: 0}
        for row in rows:
            _, ch = fix_row(row)
            noi = row["output_tensor_indexes"].count(",")
            summary[noi] = summary.get(noi, 0) + 1
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"fixed {path.name}: rows={len(rows)} out_idx_len_dist={summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
