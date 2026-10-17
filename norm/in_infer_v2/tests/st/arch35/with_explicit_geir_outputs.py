#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Run INInferV2 TTK cases with actual graph-output selection, then restore TTK."""

import argparse
import fcntl
import hashlib
from pathlib import Path
import subprocess
import sys


TEMPLATE = Path("ttk/core_modules/geir/templates/geir_op_template.cpp.j2")
TEMPLATE_SHA256 = "eefc521ccce99ad8d86616d108def2969cea738ea796193d8749dd7816557cde"


def patch_template(original):
    before = original.decode()
    start = before.index("    // ---------- graph outputs ----------")
    end = before.index("    // ---------- session ----------", start)
    after = (
        before[:start]
        + """    // Review probe: connect only output ports declared in the CSV.
    vector<size_t> review_output_indices;
    for (size_t i = 0; i < outputs_cfg.size(); ++i) {
        if (!outputs_cfg.at(i).isNull()) review_output_indices.push_back(i);
    }
    if (review_output_indices.empty()) return FAILED;
    graph.SetInputs(data_ops);
    vector<pair<Operator, vector<size_t>>> review_graph_outputs;
    review_graph_outputs.push_back({op_inst, review_output_indices});
    graph.SetOutputs(review_graph_outputs);

"""
        + before[end:]
    )
    start = after.index("    int64_t num_outputs = (int64_t)output_tensors.size()")
    end = after.index("    if (!shape_meta.empty()) {", start)
    after = (
        after[:start]
        + """    // Enforce actual graph-output count, then preserve CSV slots in the wire
    // protocol with zero-byte placeholders for unconnected outputs only.
    if (!shape_meta.empty() || output_tensors.size() != review_output_indices.size()) {
        fprintf(stderr, "[TTK-REVIEW] unexpected graph output count: got=%zu expected=%zu\\n",
                output_tensors.size(), review_output_indices.size());
        delete session;
        finalize_all();
        return FAILED;
    }
    fprintf(stderr, "[TTK-REVIEW] actual graph output count=%zu\\n", output_tensors.size());
    int64_t num_outputs = (int64_t)outputs_cfg.size();
    fwrite(&num_outputs, 8, 1, data_out);
    size_t actual_output = 0;
    for (size_t oi = 0; oi < outputs_cfg.size(); ++oi) {
        if (outputs_cfg.at(oi).isNull()) {
            int64_t byte_count = 0;
            fwrite(&byte_count, 8, 1, data_out);
            continue;
        }
        Tensor& t = output_tensors.at(actual_output++);
        int64_t byte_count = (int64_t)t.GetSize();
        fwrite(&byte_count, 8, 1, data_out);
        fwrite(t.GetData(), 1, t.GetSize(), data_out);
    }
"""
        + after[end:]
    )
    return after.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ttk-root", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not any(x in command for x in ("--pc=1", "--process-count=1")):
        parser.error("provide a TTK command with an explicit --pc=1 after --")
    for index, option in enumerate(command):
        if (
            option.startswith(("--pc=", "--process-count="))
            and option.split("=", 1)[1] != "1"
        ):
            parser.error("TTK must use exactly one worker")
        if option in ("--pc", "--process-count") and command[index + 1 : index + 2] != [
            "1"
        ]:
            parser.error("TTK must use exactly one worker")
    ttk = args.ttk_root.resolve()
    template = ttk / TEMPLATE
    original = template.read_bytes()
    if hashlib.sha256(original).hexdigest() != TEMPLATE_SHA256:
        parser.error(
            "unsupported or modified TTK template; inspect the adapter before using another revision"
        )
    cache = ttk / "geir/ops"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "in_infer_v2.connection_test.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache_paths = [
            cache / ("in_infer_v2" + suffix) for suffix in (".cpp", "", ".stamp")
        ]
        backups = {
            p: (p.read_bytes(), p.stat().st_mode) for p in cache_paths if p.exists()
        }
        patched = patch_template(original)
        template.write_bytes(patched)
        try:
            result = subprocess.run(command, cwd=ttk)
        finally:
            if template.read_bytes() != patched:
                raise RuntimeError(
                    "concurrent TTK template edit detected; refusing to overwrite it"
                )
            template.write_bytes(original)
            for path in cache_paths:
                if path in backups:
                    content, mode = backups[path]
                    temporary = path.with_name(path.name + ".restore")
                    temporary.write_bytes(content)
                    temporary.chmod(mode)
                    temporary.replace(path)
                elif path.exists():
                    path.unlink()
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
