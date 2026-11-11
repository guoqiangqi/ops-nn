#!/usr/bin/env python3
"""Compare source selection and the online MatMulV3 selector on one idle 910C chip.

`--device` is the chip logic id from `npu-smi info -m`. On 910C each board
has two chips, so that id is not the NPU id used by the process table.

Pass the same vendor directory for both packages to compare one binary with
`MMV3_ONLINE_SELECTOR` unset and set. Two different directories still compare
a clean master package with a selector package.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CONDA_ENV = Path("/home/xianfei/miniconda3/envs/triton-project")
HOST_LIB = Path("op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so")
TILE_FIELDS = (
    "tilingEnableSplitCore", "tilingEnableFullLoad", "tilingEnableFixOpti",
    "singleCoreM", "singleCoreN", "singleCoreK", "baseM", "baseN", "baseK",
    "stepM", "stepN", "stepKa", "stepKb", "depthA1", "depthB1",
    "block_dim", "workspace_bytes", "nd2nzA", "nd2nzB", "tiling_key",
)


def use_triton_project(env):
    """CANN compiles through whichever python3 is first on PATH."""
    bin_dir = str(CONDA_ENV / "bin")
    if not (CONDA_ENV / "bin" / "python3").is_file():
        raise RuntimeError(f"triton-project Python is missing: {bin_dir}")
    parts = [p for p in env.get("PATH", "").split(":") if p and p != bin_dir]
    env["PATH"] = ":".join([bin_dir, *parts])
    env["CONDA_PREFIX"] = str(CONDA_ENV)
    env["CONDA_DEFAULT_ENV"] = "triton-project"
    return env


def source_cann(root):
    # Drop an inherited PYTHONPATH. set_env.sh prepends the CANN site-packages
    # onto whatever it finds, and a leftover path (for example wheels built for
    # another Python) shadows the triton-project numpy that TBE imports.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        ["bash", "-c", 'source "$1/set_env.sh" >/dev/null && env -0', "bash", str(root)],
        check=True, capture_output=True, env=env,
    )
    env = dict(os.fsdecode(x).split("=", 1) for x in result.stdout.split(b"\0") if x)
    return use_triton_project(env)


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def run_logged(command, env, directory, label):
    with (directory / f"{label}.stdout").open("w") as out, (
        directory / f"{label}.stderr"
    ).open("w") as err:
        result = subprocess.run(command, cwd=directory, env=env, stdout=out, stderr=err,
                                timeout=1200)
    if result.returncode:
        raise RuntimeError(f"{label} exited {result.returncode}. See {directory}")
    return (directory / f"{label}.stdout").read_text()


def parsed(script, *args, env):
    result = subprocess.run([sys.executable, str(HERE / script), *map(str, args)],
                            env=env, capture_output=True, text=True)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"{script} failed: {detail}")
    return json.loads(result.stdout)


def harness_event(output, args, shape, repetitions):
    # Kernel compile progress is written to stdout as dots with no newline, so
    # the harness JSON can share that line instead of starting it.
    marker = '{"kind":"matmul_v3_event"'
    start = output.rfind(marker)
    if start < 0:
        raise ValueError("MatMulV3 harness event missing")
    try:
        event = json.loads(output[start:].splitlines()[0])
    except ValueError as exc:
        raise ValueError("MatMulV3 harness event missing") from exc
    error = event["max_relative_error"]
    if (event["dtype"] != args.dtype or event["device"] != args.device or
            [event[key] for key in ("m", "n", "k")] != shape or
            event["repetitions"] != repetitions or not math.isfinite(error) or
            not 0 <= error <= .02):
        raise ValueError(f"Harness correctness or configuration mismatch: {event}")
    return event


def arm_env(cann_env, package, dtype, arm, audit):
    env = {k: v for k, v in cann_env.items()
           if not k.startswith(("MMV3_", "BENCH_")) and k != "LD_PRELOAD"}
    libs = str(package / "op_api/lib")
    if env.get("LD_LIBRARY_PATH"):
        libs += ":" + env["LD_LIBRARY_PATH"]
    env.update(
        ASCEND_CUSTOM_OPP_PATH=str(package), BENCH_CUSTOM_OPP_PATH=str(package),
        LD_LIBRARY_PATH=libs, MMV3_SKIP_LEGACY_OP_CACHE="1",
        IGNORE_INFER_ERROR="1", ASCEND_GLOBAL_LOG_LEVEL="1" if audit else "3",
    )
    if arm == "online":
        env["MMV3_ONLINE_SELECTOR"] = "1"
        if dtype == "bf16":
            env["MMV3_ONLINE_BF16_EXPERIMENT"] = "1"
        elif dtype == "fp16":
            env["MMV3_ONLINE_ROW_READ_PROFILE"] = "1"
    return env


def chip_location(env, device, directory):
    """Map an aclrt logic id to the (NPU, chip) pair in the process table."""
    output = run_logged(["npu-smi", "info", "-m"], env, directory, "devices")
    for line in output.splitlines():
        parts = line.split()
        if len(parts) < 4 or not parts[0].isdigit() or parts[2] == "-":
            continue
        if int(parts[2]) == device:
            return int(parts[0]), int(parts[1])
    raise RuntimeError(
        f"Logic device {device} is not in npu-smi info -m. See {directory}/devices.stdout")


def check_idle(env, device, directory):
    npu, chip = chip_location(env, device, directory)
    output = run_logged(["npu-smi", "info"], env, directory, "idle")
    section = output.split("Process id", 1)
    if len(section) != 2:
        raise RuntimeError(f"npu-smi process table missing. See {directory}/idle.stdout")
    if re.search(rf"\|\s*{npu}\s+{chip}\s*\|\s*\d+", section[1]):
        raise RuntimeError(
            f"Logic device {device} (NPU {npu} chip {chip}) is occupied. "
            f"See {directory}/idle.stdout")


def audit_or_profile(args, cann_env, package, arm, shape, directory, audited=None):
    directory.mkdir(parents=True)
    audit = audited is None
    env = arm_env(cann_env, package, args.dtype, arm, audit)
    check_idle(env, args.device, directory)
    reps = 1 if audit else args.repetitions
    m, n, k = shape
    command = [str(args.bench), "--dtype", args.dtype, "--device", str(args.device),
               "--m", str(m), "--n", str(n), "--k", str(k),
               "--warmup", str(0 if audit else args.warmup), "--repetitions", str(reps)]
    if not audit:
        command = ["msprof", f"--output={directory / 'profile'}",
                   "--task-time=on", "--ai-core=on", "env", *command]
    output = run_logged(command, env, directory, "benchmark")
    event = harness_event(output, args, shape, reps)
    if audit:
        tile = parsed("parse_tiling_log.py", "--pid", event["pid"], env=env)
        expected = args.master_source if arm == "master" else args.online_source
        if ([tile[f"{axis}Value"] for axis in "mnk"] != shape or
                not all(field in tile for field in TILE_FIELDS) or
                (expected and not tile.get("tiling_source", "").startswith(expected))):
            raise ValueError(f"Unexpected tiling in {directory}: {tile}")
        record = {"event": event, "tiling": tile}
    else:
        kind = ("KERNEL_AICORE" if audited["tilingEnableSplitCore"] == 0
                and not (audited["nd2nzA"] or audited["nd2nzB"]) else "MIX_AIC")
        profile = parsed("parse_profile.py", directory / "profile", "--last", reps,
                         "--kernel-type", kind, env=env)
        if profile["kernel_count"] != reps or not 0 < profile["median_us"] < math.inf:
            raise ValueError(f"Invalid profile in {directory}: {profile}")
        record = {"event": event, "profile": profile}
    save(directory / "result.json", record)
    return record


def shape_cases(parser, args):
    if args.shape:
        if args.indices:
            parser.error("--indices requires a dataset")
        cases = [(0, args.shape)]
    else:
        path = args.dataset or HERE / "datasets" / f"{args.dtype}.json"
        shapes = json.loads(path.read_text())
        try:
            indices = [int(x) for x in args.indices.split(",")] if args.indices else list(range(len(shapes)))
        except ValueError:
            parser.error("--indices must be comma-separated integers")
        if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= len(shapes) for i in indices):
            parser.error("--indices must contain distinct valid zero-based indices")
        cases = [(i, shapes[i]) for i in indices]
    if any(len(shape) != 3 or any(type(x) is not int or x <= 0 for x in shape)
           for _, shape in cases):
        parser.error("each shape must be a positive integer M N K triple")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), required=True)
    parser.add_argument("--device", type=int, required=True)
    for name in ("cann-root", "master-package", "online-package", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--bench", type=Path, default=HERE / "build/matmul_v3_bench")
    shape = parser.add_mutually_exclusive_group()
    shape.add_argument("--shape", type=int, nargs=3, metavar=("M", "N", "K"))
    shape.add_argument("--dataset", type=Path)
    parser.add_argument("--indices", help="comma-separated indices in the selected dataset")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--master-source", help="expected master tiling log path prefix")
    parser.add_argument("--online-source", help="expected online tiling log path prefix")
    parser.add_argument("--check-control", action="store_true",
                        help="verify the selector-disabled online package emits the master arm's tiling")
    args = parser.parse_args()
    if min(args.rounds, args.repetitions) < 1 or min(args.device, args.warmup) < 0:
        parser.error("require positive rounds/repetitions and nonnegative device/warmup")
    cases = shape_cases(parser, args)
    for name in ("cann_root", "master_package", "online_package", "bench", "out"):
        setattr(args, name, getattr(args, name).resolve())
    if not args.bench.is_file() or not os.access(args.bench, os.X_OK):
        parser.error(f"benchmark executable missing: {args.bench}")
    same_package = args.master_package == args.online_package
    packages = {"master": args.master_package, "online": args.online_package}
    hashes = {}
    for arm, package in packages.items():
        if not (package / HOST_LIB).is_file() or not (package / "op_api/lib").is_dir():
            parser.error(f"missing operator libraries in {package}")
        hashes[arm] = hashlib.sha256((package / HOST_LIB).read_bytes()).hexdigest()
    if not same_package and hashes["master"] == hashes["online"]:
        parser.error("distinct master and online packages have the same host-library SHA-256")
    cann_env = source_cann(args.cann_root)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "config.json", {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "same_package": same_package, "host_sha256": hashes, "cases": cases,
    })

    with (args.out / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("index", "dtype", "m", "n", "k", "master_mode", "online_mode",
                         "master_us", "online_us", "master_over_online", "tile_changed"))
        for index, shape in cases:
            base = args.out / f"{index:03d}_{'x'.join(map(str, shape))}"
            audits = {arm: audit_or_profile(args, cann_env, package, arm, shape, base / "audit" / arm)
                      for arm, package in packages.items()}
            tiles = {arm: data["tiling"] for arm, data in audits.items()}
            changed = any(tiles["master"][f] != tiles["online"][f] for f in TILE_FIELDS)
            if args.check_control:
                control = audit_or_profile(args, cann_env, packages["online"], "control",
                                           shape, base / "audit/control")["tiling"]
                if any(tiles["master"][f] != control[f] for f in TILE_FIELDS):
                    raise RuntimeError(f"Selector-disabled package differs from master for {shape}")
            samples = {arm: [] for arm in packages}
            for r in range(args.rounds):
                for arm in ("online", "master") if r % 2 else ("master", "online"):
                    record = audit_or_profile(args, cann_env, packages[arm], arm, shape,
                                              base / f"round{r}" / arm, tiles[arm])
                    samples[arm].append(record["profile"]["median_us"])
            master, online = (statistics.median(samples[arm]) for arm in packages)
            modes = [tiles[arm]["tilingEnableSplitCore"] for arm in packages]
            ratio = master / online
            writer.writerow((index, args.dtype, *shape, *modes, master, online, ratio, changed))
            stream.flush()
            print(f"{args.dtype} {shape} modes={modes} master={master:.3f} us "
                  f"online={online:.3f} us speedup={ratio:.4f}x", flush=True)


if __name__ == "__main__":
    main()
