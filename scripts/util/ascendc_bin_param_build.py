#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Set

import const_var
import opdesc_parser


def write_generated_file(path, content):
    with os.fdopen(os.open(path, const_var.WFLAGS, const_var.WMODES), "w") as output:
        output.write(content)


class BinParamBuilder(opdesc_parser.OpDesc):
    def __init__(self, op_type: str):
        super().__init__(op_type)
        self.soc, self.out_path = "", ""
        self.tiling_keys, self.op_debug_config = set(), set()

    def set_soc_version(self, soc: str):
        self.soc = soc

    def set_out_path(self, out_path: str):
        self.out_path = out_path

    def set_tiling_key(self, tiling_key_info: Set):
        self.tiling_keys.update(tiling_key_info or ())

    def set_op_debug_config(self, op_debug_config):
        if op_debug_config:
            self.op_debug_config = op_debug_config

    def _io_parameters(self, direction, variant):
        parameters, required = [], []
        names = getattr(self, direction + "_name")
        dtypes = getattr(self, direction + "_dtype")
        formats = getattr(self, direction + "_fmt")
        kinds = getattr(self, direction + "_type")
        for index, name in enumerate(names):
            dtype, layout = (
                dtypes[index].split(",")[variant],
                formats[index].split(",")[variant],
            )
            kind = kinds[index]
            parameter = {
                "name": name[:-5],
                "index": index,
                "dtype": dtype,
                "format": layout,
                "paramType": kind,
                "shape": [-2],
                "format_match_mode": "FormatAgnostic",
            }
            parameters.append([parameter] if kind == "dynamic" else parameter)
            if kind in {"required", "dynamic"}:
                required.append((dtype, layout))
        return parameters, required

    def _variant_record(self, variant):
        inputs, input_keys = self._io_parameters("input", variant)
        outputs, output_keys = self._io_parameters("output", variant)
        node = {"bin_filename": "", "inputs": inputs, "outputs": outputs}
        if self.attr_list:
            node["attrs"] = [
                {
                    "name": name,
                    "dtype": self.attr_val[name]["type"].lower(),
                    "value": const_var.ATTR_DEF_VAL.get(
                        self.attr_val[name]["type"].lower()
                    ),
                }
                for name in self.attr_list
            ]
        return {"op_type": self.op_type, "op_list": [node]}, tuple(
            input_keys + output_keys
        )

    def gen_input_json(self):
        count = len(self.input_dtype[0].split(",")) if self.input_dtype else 1
        required_seen, fingerprints = set(), set()
        for variant in range(count):
            record, required = self._variant_record(variant)
            if required in required_seen:
                continue
            required_seen.add(required)
            encoded = json.dumps(record, indent="  ")
            # Preserve the existing filename fingerprint, not an integrity hash.
            digest = hashlib.md5(encoded.encode("utf-8")).hexdigest()
            while digest in fingerprints:
                encoded += "1"
                digest = hashlib.md5(encoded.encode("utf-8")).hexdigest()
            fingerprints.add(digest)
            binary = self.op_type + "_" + digest
            record["op_list"][0]["bin_filename"] = binary
            path = (Path(self.out_path) / (binary + "_param.json")).resolve()
            write_generated_file(path, json.dumps(record, indent="  "))
            self._write_build_cmd(str(path), binary, len(required_seen) - 1)

    def _compiler_command(self, param_file, hard_soc):
        options = [
            "--main_func=" + self.op_intf,
            "--input_param=" + param_file,
            "--soc_version=" + hard_soc,
            "--impl_mode=high_performance,optional",
            "--simplified_key_mode=0",
            "--op_mode=dynamic",
        ]
        if self.tiling_keys:
            options.append(
                "--tiling_key=" + ",".join(map(str, sorted(self.tiling_keys)))
            )
        if self.op_debug_config:
            options.append(
                "--op_debug_config=" + ",".join(sorted(self.op_debug_config))
            )
        return 'asc_opc "$1" "--output=$2" ' + " ".join(
            shlex.quote(option) for option in options
        )

    def _result_checks(self, binary):
        enabled = "1" if self.tiling_keys else "0"
        lines = [
            "compile_status=$?",
            'if [ "$compile_status" -ne 0 ]; then',
            '    printf "%s\n" "$res" >&2',
            "else",
            '    printf "%s\n" "$res"',
            "fi",
            "expected_tiling_miss=0",
            'if [ "$compile_status" -eq 1 ] && [ "' + enabled + '" -eq 1 ] &&',
            '   [[ "$res" == *"None of the given tiling keys are in the supported list"* ]]; then',
            "    expected_tiling_miss=1",
            "fi",
            'if [ "$compile_status" -ne 0 ] && [ "$expected_tiling_miss" -eq 0 ]; then',
            '    exit "$compile_status"',
            "fi",
            'if [ "$expected_tiling_miss" -eq 0 ]; then',
        ]
        for extension in [".json", ".o"]:
            artifact = '"$2"/' + shlex.quote(binary + extension)
            lines.append(
                f'    if [ ! -f {artifact} ]; then echo "missing output artifact"; exit 1; fi'
            )
        return lines + ["fi"]

    def _write_build_cmd(self, param_file: str, bin_file: str, index: int):
        hard_soc = const_var.conv_soc_ver(self.soc) or self.soc.capitalize()
        lines = ["#!/bin/bash", f'echo "[{hard_soc}] Generating {bin_file} ..."']
        if os.environ.get("ASCEND_GLOBAL_LOG_LEVEL") is None:
            lines.append(const_var.SET_PLOG_LEVEL_ERROR)
        if os.environ.get("ASCEND_SLOG_PRINT_TO_STDOUT") is None:
            lines.append(const_var.SET_PLOG_STDOUT)
        lines.extend(
            [
                const_var.SRC_ENV,
                "res=$(" + self._compiler_command(param_file, hard_soc) + " 2>&1)",
            ]
        )
        lines.extend(self._result_checks(bin_file))
        lines.append(f'echo "[{hard_soc}] Generating {bin_file} Done"')
        name = "-".join((self.op_type, self.op_file, str(index))) + ".sh"
        write_generated_file(
            (Path(self.out_path) / name).resolve(), "\n".join(lines) + "\n"
        )


def get_tiling_keys(tiling_keys: str) -> Set:
    keys = set()
    for raw in (tiling_keys or "").split(";"):
        token = raw.strip()
        if token.isdigit():
            keys.add(int(token))
            continue
        interval = re.search(r"(?<![^\s])(\d+)-(\d+)(?![^\s])", token)
        if interval:
            low, high = map(int, interval.groups())
            keys.update(range(low, high + 1))
    return keys


def trans_soc_verion(soc_ver: str):
    normalized = soc_ver.lower()
    return opdesc_parser.SOC_TO_SHORT_SOC_MAP.get(normalized, normalized)


def parse_op_debug_confg(opc_config_file: str, soc: str) -> Dict:
    tiling, debug = defaultdict(set), defaultdict(set)
    if not opc_config_file or not Path(opc_config_file).exists():
        return tiling, debug
    for line in Path(opc_config_file).read_text().splitlines():
        fields = line.strip().split("@")
        if len(fields) < 3 or not fields[0]:
            continue
        operator, devices = fields[:2]
        if devices and soc not in {
            trans_soc_verion(device) for device in devices.split(";")
        }:
            continue
        for option in fields[2:]:
            name, separator, value = option.partition("=")
            if separator and name == "--tiling_key":
                tiling[operator].update(get_tiling_keys(value))
            elif separator and name == "--op_debug_config":
                debug[operator].update(value.split(";") if value else ())
    return tiling, debug


def gen_bin_param_file(
    cfgfile: str, out_dir: str, soc: str, opc_config_file: str = "", ops: list = None
):
    if not Path(cfgfile).exists():
        print(
            f"INFO: {cfgfile} does not exists in this project, skip generating compile commands."
        )
        return
    tiling, debug = parse_op_debug_confg(opc_config_file, soc)
    for operator in opdesc_parser.get_op_desc(cfgfile, [], [], BinParamBuilder, ops):
        operator.set_soc_version(soc)
        operator.set_out_path(out_dir)
        for name in (operator.op_type, "ALL"):
            operator.set_op_debug_config(debug.get(name))
            operator.set_tiling_key(tiling.get(name))
        operator.gen_input_json()


def parse_args(argv):
    """Parse named CLI positions, retaining the existing namespace.argv field."""
    parser = argparse.ArgumentParser(
        prog=Path(argv[0]).name,
        description="Generate offline operator compilation inputs",
    )
    positions = (
        ("config_file", "Operator definition file"),
        ("output_dir", "Directory for generated files"),
        ("soc", "Target SoC name"),
    )
    for name, description in positions:
        parser.add_argument(name, help=description)
    for option in ("--opc-config-file", "--ops"):
        parser.add_argument(option, nargs="?", const="", default="")
    arguments = parser.parse_args(argv[1:])
    arguments.argv = [
        argv[0],
        arguments.config_file,
        arguments.output_dir,
        arguments.soc,
    ]
    return arguments


if __name__ == "__main__":
    arguments = parse_args(sys.argv)
    gen_bin_param_file(
        arguments.config_file,
        arguments.output_dir,
        arguments.soc,
        opc_config_file=arguments.opc_config_file,
        ops=[arguments.ops],
    )
