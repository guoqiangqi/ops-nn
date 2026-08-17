#!/usr/bin/env python3
"""Generate the fixed 200-case ApplyCamePart3 cross-device performance set."""

import ast
import csv
from pathlib import Path


SHAPES = [
    (1024, 1024), (512, 1), (29, 3907), (10, 3907), (9944, 1),
    (1, 22840), (80, 1607), (6400, 32), (1, 7), (4097, 4097),
    (127, 127), (1, 24561), (1, 1), (7, 1), (31, 32), (32, 31),
    (63, 64), (64, 63), (65, 64), (64, 65), (128, 128), (129, 127),
    (63, 1024), (64, 1024), (65, 1024),
]
DTYPES = ("float16", "float32", "bfloat16")


def main():
    here = Path(__file__).resolve().parent
    source = here.parent / "st" / "arch35" / "ttk_kernel_apply_came_part3_st.csv"
    target = here / "ttk_kernel_apply_came_part3_perf_200.csv"
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        template = next(reader)

    rows = []
    for shape_index, (n, m) in enumerate(SHAPES):
        for variant in range(8):
            row = template.copy()
            dtype = DTYPES[(shape_index * 8 + variant) % len(DTYPES)]
            with_global = bool(variant & 1)
            use_first = bool(variant & 2)
            input_shapes = ((n, m), (n, m), (1,), (1,), (1,), (1,), (2,) if with_global else None)
            row["testcase_name"] = (
                f"ApplyCamePart3_perf_s{shape_index:02d}_v{variant}_{dtype}_"
                f"g{int(with_global)}_m{int(use_first)}"
            )
            row["input_ori_shapes"] = repr(input_shapes)
            row["input_shapes"] = repr(input_shapes)
            row["input_dtypes"] = repr(
                ("float32", dtype, "float32", "float32", "float32", "float32", "int64")
            )
            row["output_dtypes"] = repr((dtype, "float32", "float32", "float32"))
            outputs = ((n, m), (n,), (m,), (1,))
            row["output_ori_shapes"] = repr(outputs)
            row["output_shapes"] = repr(outputs)
            row["attributes"] = repr({"use_first_moment": use_first})
            row["remark"] = f"perf shape={n}x{m} global={with_global} first_moment={use_first}"
            rows.append(row)

    assert len(rows) == 200
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(target)


if __name__ == "__main__":
    main()
