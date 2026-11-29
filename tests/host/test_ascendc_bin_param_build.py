# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def test_op_debug_config_order_is_stable_across_hash_seeds():
    root = Path(__file__).resolve().parents[2]
    util_path = root / "scripts" / "util"
    script = """
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import ascendc_bin_param_build as build

output_dir = Path(sys.argv[2])
_, debug_config = build.parse_op_debug_confg(sys.argv[3], "ascend950")
builder = build.BinParamBuilder("Demo")
builder.soc = "ascend950"
builder.out_path = str(output_dir)
builder.op_file = "demo.cpp"
builder.op_intf = "Demo"
builder.set_op_debug_config(debug_config["Demo"])
builder._write_build_cmd("params.json", "demo", 0)
generated = output_dir / "Demo-demo.cpp-0.sh"
command = next(line for line in generated.read_text().splitlines()
               if "--op_debug_config=" in line)
print(command.split("--op_debug_config=", 1)[1].split()[0].rstrip(")"))
"""

    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_path = Path(temp_dir)
        config = tmp_path / "compile.ini"
        config.write_text(
            "Demo@ascend950@--op_debug_config=oom;dump_cce;sanitizer\n",
            encoding="utf-8",
        )

        generated_options = []
        for hash_seed in ("0", "1", "2"):
            output_dir = tmp_path / hash_seed
            output_dir.mkdir()
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = hash_seed
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    script,
                    str(util_path),
                    str(output_dir),
                    str(config),
                ],
                capture_output=True,
                check=True,
                encoding="utf-8",
                env=env,
            )
            generated_options.append(result.stdout.strip())

        expected = "dump_cce,oom,sanitizer"
        assert generated_options == [expected, expected, expected]
