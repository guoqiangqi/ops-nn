#!/usr/bin/env python3
"""Generate the fixed ApplyCamePart3 test-case CSV files."""

import csv
from pathlib import Path


BASE_SHAPES = [
    (1, 1), (1, 7), (7, 1), (31, 32), (32, 31), (63, 64),
    (64, 63), (64, 64), (65, 64), (64, 65), (127, 128), (128, 127),
    (128, 128), (129, 127), (127, 129), (512, 1), (1, 512),
    (9944, 1), (1, 22840), (10, 3907), (29, 3907), (80, 1607),
    (6400, 32), (1024, 1024), (4097, 4097),
]
BOUNDARIES = (
    1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96,
    97, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024,
    1025, 1607, 3907, 4097,
)
PERFORMANCE_SHAPES = [
    (1024, 1024), (512, 1), (29, 3907), (10, 3907), (9944, 1),
    (1, 22840), (80, 1607), (6400, 32), (1, 7), (4097, 4097),
    (127, 127), (1, 24561), (1, 1), (7, 1), (31, 32), (32, 31),
    (63, 64), (64, 63), (65, 64), (64, 65), (128, 128), (129, 127),
    (63, 1024), (64, 1024), (65, 1024),
]
DTYPES = ("float16", "float32", "bfloat16")
RANGES = (
    "((-1, 1), (-1, 1), (1e-06, 0.001), (0, 0.999), (0.1, 2), (0.001, 100), (1, 4096))",
    "((-0.001, 0.001), (-0.001, 0.001), (1e-12, 1e-06), (0, 0.5), (1e-06, 0.1), (0, 1e-06), (1, 4096))",
    "((-100, -0.1), (-10, -0.01), (1e-06, 0.1), (0.5, 0.9999), (0.1, 10), (1, 10000), (1, 8192))",
    "((0.1, 100), (0.01, 10), (1e-08, 0.01), (0, 0.999), (0.01, 1), (100, 1000000), (1, 8192))",
    "((-1, 1), (-1, 1), (1e-06, 0.001), (0.5, 0.5), (0, 0), (0, 0), (1, 4096))",
    "((-1, 1), (-1, 1), (1e-06, 0.001), (0.5, 0.5), (0, 0), (1, 100), (1, 4096))",
    "((-4, 4), (-4, 4), (0, 0), (0, 0), (0.5, 2), (0, 0), (1, 16384))",
    "((-4, 4), (-4, 4), (0.01, 0.1), (0.999, 1), (0.5, 2), (0.01, 1000), (1, 16384))",
)
PRECISION_SHAPE_INDEXES = {0, 1, 2, 3, 5, 8, 10, 12, 17, 19, 21, 22, 23}


def build_generalization_shapes():
    """Return 100 stable, unique shapes spanning aligned and tail cases."""
    shapes = list(BASE_SHAPES)
    seen = set(shapes)
    for offset in (0, 1, 3, 7, 11, 17, 23, 29, 5, 13, 19, 31):
        for index, n in enumerate(BOUNDARIES):
            m = BOUNDARIES[(index + offset) % len(BOUNDARIES)]
            for shape in ((n, m), (m, n)):
                if shape not in seen and shape[0] * shape[1] <= 4_500_000:
                    shapes.append(shape)
                    seen.add(shape)
                    if len(shapes) == 100:
                        return shapes
    raise RuntimeError("could not generate 100 unique shapes")


def tolerance(dtype):
    moment = 0.004 if dtype == "bfloat16" else 0.001 if dtype == "float16" else 0.0001
    return repr(((moment, moment), (0.0001, 0.0001), (0.0001, 0.0001), (0.0001, 0.0001)))


def write_cases(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_template(test_dir):
    path = test_dir / "st" / "arch35" / "ttk_kernel_apply_came_part3_st.csv"
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, next(reader)


def build_generalization_rows(template):
    rows = []
    for shape_index, (n, m) in enumerate(build_generalization_shapes()):
        for variant in range(8):
            row = template.copy()
            dtype = DTYPES[(shape_index * 8 + variant) % len(DTYPES)]
            with_global = bool(variant & 1)
            use_first = bool(variant & 2)
            inputs = ((n, m), (n, m), (1,), (1,), (1,), (1,), (2,) if with_global else None)
            outputs = ((n, m), (n,), (m,), (1,))
            row.update({
                "testcase_name": (
                    f"ApplyCamePart3_gen_s{shape_index:03d}_v{variant}_{dtype}_"
                    f"g{int(with_global)}_m{int(use_first)}"
                ),
                "input_ori_shapes": repr(inputs),
                "input_shapes": repr(inputs),
                "input_dtypes": repr(("float32", dtype, "float32", "float32", "float32", "float32", "int64")),
                "output_ori_shapes": repr(outputs),
                "output_shapes": repr(outputs),
                "output_dtypes": repr((dtype, "float32", "float32", "float32")),
                "attributes": repr({"use_first_moment": use_first}),
                "input_data_ranges": RANGES[variant],
                "precision_tolerances": tolerance(dtype),
                "absolute_precision": repr((0.0001, 0.0001, 0.0001, 0.0001)),
                "remark": (
                    f"generalization shape={n}x{m} regime={variant} "
                    f"global={with_global} first_moment={use_first}"
                ),
            })
            rows.append(row)
    assert len(rows) == 800
    return rows


def build_performance_rows(template):
    rows = []
    for shape_index, (n, m) in enumerate(PERFORMANCE_SHAPES):
        for variant in range(8):
            row = template.copy()
            dtype = DTYPES[(shape_index * 8 + variant) % len(DTYPES)]
            with_global = bool(variant & 1)
            use_first = bool(variant & 2)
            inputs = ((n, m), (n, m), (1,), (1,), (1,), (1,), (2,) if with_global else None)
            outputs = ((n, m), (n,), (m,), (1,))
            row.update({
                "testcase_name": (
                    f"ApplyCamePart3_perf_s{shape_index:02d}_v{variant}_{dtype}_"
                    f"g{int(with_global)}_m{int(use_first)}"
                ),
                "input_ori_shapes": repr(inputs),
                "input_shapes": repr(inputs),
                "input_dtypes": repr(("float32", dtype, "float32", "float32", "float32", "float32", "int64")),
                "output_ori_shapes": repr(outputs),
                "output_shapes": repr(outputs),
                "output_dtypes": repr((dtype, "float32", "float32", "float32")),
                "attributes": repr({"use_first_moment": use_first}),
                "remark": f"perf shape={n}x{m} global={with_global} first_moment={use_first}",
            })
            rows.append(row)
    assert len(rows) == 200
    return rows


def main():
    test_dir = Path(__file__).resolve().parent
    fields, template = load_template(test_dir)
    generalization_rows = build_generalization_rows(template)
    precision_rows = [
        row for index, row in enumerate(generalization_rows)
        if index // 8 in PRECISION_SHAPE_INDEXES
    ]
    geir_rows = [
        generalization_rows[shape_index * 8 + variant]
        for shape_index in range(25)
        for variant in (1, 6)
    ]
    performance_rows = build_performance_rows(template)
    assert len(precision_rows) == 104
    assert len(geir_rows) == 50

    outputs = (
        (test_dir / "generalization" / "ttk_kernel_apply_came_part3_generalization_800.csv", generalization_rows),
        (test_dir / "precision" / "ttk_kernel_apply_came_part3_precision_104.csv", precision_rows),
        (test_dir / "performance" / "ttk_kernel_apply_came_part3_perf_200.csv", performance_rows),
        (test_dir / "st" / "arch35" / "ttk_geir_apply_came_part3_50.csv", geir_rows),
    )
    for path, rows in outputs:
        write_cases(path, fields, rows)
        print(path)


if __name__ == "__main__":
    main()
