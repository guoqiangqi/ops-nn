# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU regression of the example's actual verifier with SDK ge::Tensor objects.

This compiles the unchanged VerifyOutputs function extracted from the example.
It does not initialize GE, load an operator provider, or execute an NPU kernel.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent

HARNESS = r"""
static std::vector<ge::Tensor> MakeOutputs(const float expected[3])
{
    std::vector<ge::Tensor> tensors;
    for (size_t i = 0; i < 3; ++i) {
        const float values[4] = {expected[i], expected[i], expected[i], expected[i]};
        const ge::TensorDesc desc(ge::Shape({4}), ge::FORMAT_ND, ge::DT_FLOAT);
        tensors.emplace_back(desc, reinterpret_cast<const uint8_t*>(values), sizeof(values));
    }
    return tensors;
}

int main()
{
    const float expected[3] = {1.0f, 2.0f, 3.0f};
    size_t checks = 0;
    size_t failures = 0;
    auto check = [&](const std::vector<ge::Tensor>& tensors, const float* reference, bool wanted) {
        ++checks;
        if (VerifyOutputs(tensors, reference) != wanted) {
            std::printf("CPU regression check %zu failed\n", checks);
            ++failures;
        }
    };
    check(MakeOutputs(expected), expected, true);
    for (size_t output = 0; output < 3; ++output) {
        for (size_t element = 0; element < 4; ++element) {
            for (float value : {expected[output] + 1.0f,
                                std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()}) {
                auto tensors = MakeOutputs(expected);
                float values[4] = {expected[output], expected[output], expected[output], expected[output]};
                values[element] = value;
                tensors[output].SetData(reinterpret_cast<const uint8_t*>(values), sizeof(values));
                check(tensors, expected, false);
            }
        }
        auto tensors = MakeOutputs(expected);
        float values[4] = {expected[output], expected[output], expected[output], expected[output]};
        values[3] += 1e-5f;
        tensors[output].SetData(reinterpret_cast<const uint8_t*>(values), sizeof(values));
        check(tensors, expected, true);
        tensors = MakeOutputs(expected);
        tensors[output] = ge::Tensor(ge::TensorDesc(ge::Shape({4}), ge::FORMAT_ND, ge::DT_FLOAT16),
                                    reinterpret_cast<const uint8_t*>(values), sizeof(values));
        check(tensors, expected, false);
        tensors = MakeOutputs(expected);
        tensors[output].SetData(reinterpret_cast<const uint8_t*>(values), sizeof(float));
        check(tensors, expected, false);
        tensors = MakeOutputs(expected);
        tensors[output] = ge::Tensor(ge::TensorDesc(ge::Shape({4}), ge::FORMAT_ND, ge::DT_FLOAT));
        check(tensors, expected, false);
        float nonfinite[3] = {expected[0], expected[1], expected[2]};
        nonfinite[output] = std::numeric_limits<float>::quiet_NaN();
        check(MakeOutputs(expected), nonfinite, false);
    }
    check({}, expected, false);
    auto tensors = MakeOutputs(expected);
    tensors.pop_back();
    check(tensors, expected, false);
    tensors = MakeOutputs(expected);
    tensors.push_back(tensors.front());
    check(tensors, expected, false);
    std::printf("{\"checks\":%zu,\"failures\":%zu}\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sdk",
        required=True,
        type=Path,
        help="CANN toolkit root containing include/ and lib64/",
    )
    parser.add_argument(
        "--example",
        type=Path,
        default=HERE.parents[1] / "examples/test_geir_adam_apply_one_assign.cpp",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="CPU receipt outside the source tree"
    )
    args = parser.parse_args()
    example = args.example.read_text()
    start = example.index("static bool VerifyOutputs(")
    end = example.index("\nint main(", start)
    verifier = example[start:end]
    source = (
        "#include <vector>\n#include <cmath>\n#include <cstdio>\n#include <cstring>\n"
        '#include <limits>\n#include "graph/tensor.h"\nusing namespace ge;\n'
        + verifier
        + HARNESS
    )
    sdk = args.sdk.resolve()
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(sdk / "lib64")
    with tempfile.TemporaryDirectory(prefix="adam-assign-example-cpu-") as tmp:
        cpp = Path(tmp) / "verify_outputs.cpp"
        exe = Path(tmp) / "verify_outputs"
        cpp.write_text(source)
        command = [
            "c++",
            "-std=c++17",
            "-D_GLIBCXX_USE_CXX11_ABI=0",
            "-Wall",
            "-Wextra",
            "-I" + str(sdk / "include"),
            str(cpp),
            "-L" + str(sdk / "lib64"),
            "-Wl,-rpath," + str(sdk / "lib64"),
            "-lgraph",
            "-lgraph_base",
            "-o",
            str(exe),
        ]
        compiled = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=60
        )
        result = {
            "example": str(args.example.resolve()),
            "SDK": str(sdk),
            "example_sha256": hashlib.sha256(args.example.read_bytes()).hexdigest(),
            "extracted_verifier_sha256": hashlib.sha256(verifier.encode()).hexdigest(),
            "compile_exit": compiled.returncode,
            "compile_output": compiled.stdout + compiled.stderr,
            "NPU_runs": 0,
            "GE_initialized": False,
            "real_SDK_Tensor_used": True,
        }
        if compiled.returncode == 0:
            executed = subprocess.run(
                [str(exe)], env=env, capture_output=True, text=True, timeout=30
            )
            result.update(
                execute_exit=executed.returncode,
                execute_output=executed.stdout + executed.stderr,
            )
            if executed.stdout.strip():
                result.update(json.loads(executed.stdout.splitlines()[-1]))
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        print(
            json.dumps(
                {k: v for k, v in result.items() if not k.endswith("_output")}, indent=2
            )
        )
        return result.get("execute_exit", compiled.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
