#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Generate fixed inputs + CPU golden for one injection case (uses tests/assets/golden_runner)."""
from __future__ import annotations
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(TESTS, "assets"))
import golden_runner as gr  # noqa: E402


def to_case(c, ranges=((0, 0.25), (0, 0.25), (0, 0.25))):
    return dict(id=c["id"], dtype=c["dtype"], y=list(c["y"]), f=list(c["filter"]),
                dy=list(c["dy"]), y_phys=list(c["y"]), dy_phys=list(c["dy"]),
                pads=list(c["pads"]), strides=list(c["strides"]),
                dilations=list(c["dilations"]), groups=int(c["groups"]),
                data_format=c["data_format"],
                input_formats=("ND", "NCDHW", "NCDHW"), output_formats=("NCDHW",),
                input_size=list(c["y"]), input_size_dtype=c.get("input_size_dtype", "int32"),
                ranges=[list(r) for r in ranges], rtol=1e-3, ptol=1e-3, atol=1e-8,
                dy_dtype=c["dtype"], enable_hf32=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", default=os.path.join(HERE, "cases.json"))
    ap.add_argument("--case", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    data = json.load(open(args.cases))
    for c in data["cases"]:
        if args.case and c["id"] != args.case:
            continue
        meta = gr.dump_case(to_case(c), args.out, do_golden=True)
        print(f"[gen] {c['id']} y={meta['y']} golden={meta['golden']['shape']} {meta['golden']['dtype']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
