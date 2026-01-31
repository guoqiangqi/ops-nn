#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


HEADER = """# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""


def camel_to_snake(name: str) -> str:
    s1 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1)
    return s2.lower()


def split_option_tokens(option: str) -> List[str]:
    return [tok for tok in option.split() if tok]


def build_options_for_unit(
    auto_sync: Optional[bool],
    compile_options: Optional[Dict[str, List[str]]],
    unit: str,
) -> List[str]:
    options: List[str] = []
    if auto_sync is False:
        options.append("--cce-auto-sync=off")
    if compile_options and unit in compile_options:
        for opt in compile_options[unit]:
            options.extend(split_option_tokens(opt))
    return options


def load_ascendc_config(path: Path) -> Dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    by_name: Dict[str, dict] = {}
    for item in data:
        name = item.get("name")
        if not name:
            continue
        by_name[name] = item
    return by_name


def collect_op_kernel_dirs(root_dir: Path) -> List[Path]:
    op_kernel_dirs: List[Path] = []
    for path in root_dir.rglob("op_kernel"):
        if not path.is_dir():
            continue
        parts = set(path.parts)
        if "tests" in parts:
            continue
        op_kernel_dirs.append(path)
    return sorted(op_kernel_dirs)


def parse_kernel_overrides(op_dir: Path) -> Dict[str, str]:
    overrides: Dict[str, str] = {}
    for def_file in op_dir.glob("op_host/*_def.cpp"):
        var_to_opfile: Dict[str, str] = {}
        current_var: Optional[str] = None
        for line in def_file.read_text(encoding="utf-8").splitlines():
            match_var = re.search(r'^\s*([A-Za-z0-9_]+)\.', line)
            if match_var and match_var.group(1) != "this":
                current_var = match_var.group(1)
            match_opfile = re.search(
                r'([A-Za-z0-9_]+)?\.?ExtendCfgInfo\(\s*"opFile\.value"\s*,\s*"([^"]+)"\s*\)',
                line,
            )
            if match_opfile:
                var_name = match_opfile.group(1) or current_var
                if var_name:
                    var_to_opfile[var_name] = match_opfile.group(2).strip()
                continue
            match_soc = re.search(
                r'AddConfig\(\s*"?([A-Za-z0-9_]+)"?\s*,\s*([A-Za-z0-9_]+)\s*\)',
                line,
            )
            if match_soc:
                soc = match_soc.group(1)
                var_name = match_soc.group(2)
                opfile = var_to_opfile.get(var_name)
                if opfile:
                    overrides[soc] = opfile
    return overrides


def generate_cmake_for_op(
    op_kernel_dir: Path,
    entry: dict,
    kernel_overrides: Dict[str, str],
) -> str:
    op_dir_name = op_kernel_dir.parent.name
    op_type = entry.get("name", op_dir_name)
    compute_units = entry.get("compute_units") or []
    auto_sync_val = entry.get("auto_sync", True)
    compile_options = entry.get("compile_options")
    if not isinstance(compile_options, dict):
        compile_options = None

    kernel_files = sorted(p.name for p in op_kernel_dir.glob("*.cpp"))
    default_kernel_base = op_dir_name
    blocks: List[str] = []

    for kernel_file in kernel_files:
        kernel_base = Path(kernel_file).stem
        grouped_units: Dict[Tuple[str, ...], List[str]] = {}
        group_order: List[Tuple[str, ...]] = []
        for unit in compute_units:
            target_kernel = kernel_overrides.get(unit, default_kernel_base)
            if target_kernel != kernel_base:
                continue
            if isinstance(auto_sync_val, dict):
                unit_auto_sync = auto_sync_val.get(unit, True)
            else:
                unit_auto_sync = auto_sync_val
            options = build_options_for_unit(unit_auto_sync, compile_options, unit)
            key = tuple(options)
            if key not in grouped_units:
                grouped_units[key] = []
                group_order.append(key)
            grouped_units[key].append(unit)

        for key in group_order:
            units = grouped_units[key]
            options = list(key)
            lines = [
                "add_kernel_sources(",
                f"  OP_TYPE {op_type}",
            ]
            if kernel_file != f"{default_kernel_base}.cpp":
                lines.append(f"  KERNEL_FILE {kernel_file}")
            lines.append("  COMPUTE_UNIT " + " ".join(units))
            if options:
                lines.append("  OPTIONS " + " ".join(options))
            lines.append(")")
            blocks.append("\n".join(lines))

    return HEADER + "\n" + "\n\n".join(blocks) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate op_kernel CMakeLists.txt from ascendc_config.json"
    )
    parser.add_argument(
        "--config",
        default="scripts/kernel/binary_config/ascendc_config.json",
        help="Path to ascendc_config.json",
    )
    parser.add_argument(
        "--categories",
        default="loss",
        help="Comma-separated category dirs to scan (e.g. loss,norm)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    config_path = (repo_root / args.config).resolve()
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]

    if not config_path.is_file():
        print(f"[ERROR] config not found: {config_path}", file=sys.stderr)
        return 1
    if not categories:
        print("[ERROR] no categories specified", file=sys.stderr)
        return 1

    config_by_name = load_ascendc_config(config_path)
    config_by_snake = {camel_to_snake(k): v for k, v in config_by_name.items()}

    op_kernel_dirs: List[Path] = []
    for category in categories:
        category_dir = (repo_root / category).resolve()
        if not category_dir.is_dir():
            print(f"[WARN] category dir not found: {category_dir}, skip")
            continue
        op_kernel_dirs.extend(collect_op_kernel_dirs(category_dir))

    for op_kernel_dir in sorted(set(op_kernel_dirs)):
        op_dir_name = op_kernel_dir.parent.name
        entry = config_by_snake.get(op_dir_name)
        if not entry:
            print(f"[WARN] no ascendc_config entry for {op_dir_name}, skip")
            continue
        if not entry.get("compute_units"):
            print(f"[WARN] no compute_units for {op_dir_name}, skip")
            continue
        if not list(op_kernel_dir.glob("*.cpp")):
            print(f"[WARN] no kernel cpp under {op_kernel_dir}, skip")
            continue

        kernel_overrides = parse_kernel_overrides(op_kernel_dir.parent)
        content = generate_cmake_for_op(op_kernel_dir, entry, kernel_overrides)
        target_path = op_kernel_dir / "CMakeLists.txt"
        target_path.write_text(content, encoding="utf-8")
        print(f"[INFO] generated {target_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
