# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Serial GE matrix execution for TTK; audit fusion statistics after GEFinalize.

Every call compiles and executes its own graph with frozen inputs. A single
child process reuses GE initialization. Its official per-session/per-graph
statistics are flushed on shutdown and checked by audit_matrix.py.
"""

import atexit
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import uuid

import numpy as np
import torch

_STATE = None
_CATALOG = None
_EXPECTED = None
_COMPLETED = set()
_DTYPES = {0: torch.float32, 1: torch.float16, 27: torch.bfloat16}


def _catalog():
    global _CATALOG
    if _CATALOG is None:
        runner = Path(os.environ["RMSNORM_MATRIX_RUNNER"]).resolve(strict=True)
        result = subprocess.run(
            [str(runner), "--list"], check=True, capture_output=True, text=True
        )
        _CATALOG = {item["name"]: item for item in json.loads(result.stdout)}
    return _CATALOG


def shutdown():
    global _STATE
    if _STATE is None:
        return
    process, _, _ = _STATE
    _STATE = None
    if process.poll() is None:
        try:
            process.stdin.write("QUIT\n")
            process.stdin.flush()
            process.stdin.close()
            process.wait(timeout=45)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
    process.stdout.close()


atexit.register(shutdown)


def _expected():
    global _EXPECTED
    if _EXPECTED is None:
        with Path(os.environ["RMSNORM_MATRIX_CASES"]).open() as stream:
            attributes = [
                ast.literal_eval(row["attributes"]) for row in csv.DictReader(stream)
            ]
        keys = [
            (item["case_name"], item.get("values", "normal")) for item in attributes
        ]
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("matrix CSV must contain unique nonempty case/value pairs")
        _EXPECTED = set(keys)
    return _EXPECTED


def _server():
    global _STATE
    if _STATE is None:
        _expected()
        runner = Path(os.environ["RMSNORM_MATRIX_RUNNER"]).resolve(strict=True)
        root = Path(os.environ["RMSNORM_MATRIX_ARTIFACTS"]).resolve()
        server_root = root / ("server_" + str(os.getpid()) + "_" + uuid.uuid4().hex)
        server_root.mkdir(parents=True)
        environment = dict(
            os.environ,
            DUMP_GE_GRAPH="1",
            DUMP_GRAPH_LEVEL="1",
            TE_PARALLEL_COMPILER="8",
            MAX_COMPILE_CORE_NUMBER="8",
            JOBS="8",
            MAKEFLAGS="-j8",
            CMAKE_BUILD_PARALLEL_LEVEL="8",
        )
        environment.pop("DUMP_GRAPH_PATH", None)
        with (server_root / "startup.log").open("w") as log:
            process = subprocess.Popen(
                [str(runner), "--serve", str(server_root)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                cwd=server_root,
                env=environment,
                start_new_session=True,
            )
        (server_root / "process.json").write_text(
            json.dumps(
                {
                    "pid": process.pid,
                    "command": process.args,
                    "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
                    "pass_sha256": hashlib.sha256(
                        (runner.parent / "librms_norm_fusion.so").read_bytes()
                    ).hexdigest(),
                    "soc": environment["RMSNORM_TEST_SOC"],
                },
                indent=2,
            )
        )
        _STATE = process, server_root, runner
    return _STATE


def _inputs(x, gamma, case, values):
    x = x.detach().cpu().contiguous()
    gamma = gamma.detach().cpu().contiguous()
    if values in {"frozen_t1_small_r0", "frozen_t1_small_r1", "frozen_t1_small_r2"}:
        fixture = json.loads(
            (Path(__file__).parent / "fixtures/fp16_t1_small.json").read_text()
        )
        inputs = []
        for i, data in enumerate(fixture["data_hex"]):
            raw = bytes.fromhex(data)
            if hashlib.sha256(raw).hexdigest() != fixture["input_sha256"][i]:
                raise ValueError("frozen input checksum mismatch")
            tensor = torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).copy()).view(
                torch.float16
            )
            inputs.append(tensor.reshape(fixture["shapes"][i]))
        return inputs
    if values == "zeros":
        x = torch.zeros_like(x)
    elif values == "ones":
        x = torch.ones_like(x)
        gamma = torch.ones_like(gamma)
    elif values == "small":
        x = (x.float() * 0.0001).to(x.dtype)
    elif values == "large":
        x = (x.float() * 100).to(x.dtype)
    elif values != "normal":
        raise ValueError("unknown input distribution: " + values)
    inputs = [x, gamma]
    if case["extra"] == "epsilon":
        inputs.append(torch.tensor(1e-5, dtype=torch.float32))
    elif case["extra"] == "other_x":
        inputs.append((x.float() + 1).to(x.dtype))
    return inputs


def _execute(x, gamma, enabled, case_name, values):
    case = _catalog()[case_name]
    for tensor, shape, dtype in (
        (x, case["shape"], case["dtype"]),
        (gamma, case["gamma_shape"], case["gamma_dtype"]),
    ):
        if list(tensor.shape) != shape or tensor.dtype != _DTYPES[dtype]:
            raise ValueError("matrix input does not match catalog: " + case_name)
    process, server_root, runner = _server()
    directory = server_root / (
        case_name + ("_fused_" if enabled else "_baseline_") + uuid.uuid4().hex
    )
    directory.mkdir()
    fingerprints = []
    for i, tensor in enumerate(_inputs(x, gamma, case, values)):
        raw = tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        (directory / ("input" + str(i) + ".bin")).write_bytes(raw)
        fingerprints.append(hashlib.sha256(raw).hexdigest())
    manifest = {
        "case": case,
        "enabled": enabled,
        "values": values,
        "input_sha256": fingerprints,
        "runner": str(runner),
        "server": str(server_root),
    }
    (directory / "request.json").write_text(json.dumps(manifest, indent=2))
    if process.poll() is not None:
        shutdown()
        raise RuntimeError("GE matrix server exited: " + str(server_root))
    process.stdin.write(case_name + "\t" + str(enabled) + "\t" + str(directory) + "\n")
    process.stdin.flush()
    timeout = int(os.environ.get("RMSNORM_MATRIX_TIMEOUT", "240"))
    if not select.select([process.stdout], [], [], timeout)[0]:
        shutdown()
        raise RuntimeError("GE matrix request timed out: " + str(directory))
    response = process.stdout.readline().strip().split("\t")
    if len(response) != 3 or response[0] != "OK":
        raise RuntimeError("GE matrix execution failed: " + str(directory))
    manifest.update(session_id=int(response[1]), graph_id=int(response[2]))
    (directory / "execution.json").write_text(json.dumps(manifest, indent=2))
    outputs = []
    for output in json.loads((directory / "outputs.json").read_text()):
        dtype = _DTYPES[output["dtype"]]
        data = np.fromfile(
            directory / output["file"],
            dtype=np.float32 if dtype == torch.float32 else np.uint16,
        )
        tensor = torch.from_numpy(data).view(dtype).reshape(output["shape"])
        outputs.append(tensor.to(x.device))
    if not enabled:
        _COMPLETED.add((case_name, values))
        if len(_COMPLETED) % 32 == 0 or _COMPLETED == _expected():
            shutdown()
            if process.returncode != 0 or not (server_root / "finished").is_file():
                raise RuntimeError(
                    "GE finalization did not complete: " + str(server_root)
                )
    return tuple(outputs)


def fused(
    x: torch.Tensor, gamma: torch.Tensor, *, case_name: str, values: str = "normal"
):
    return _execute(x, gamma, 1, case_name, values)


def baseline(
    x: torch.Tensor, gamma: torch.Tensor, *, case_name: str, values: str = "normal"
):
    return _execute(x, gamma, 0, case_name, values)
