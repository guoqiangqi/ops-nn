# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build selected sample operators into isolated native and wheel artifacts.

Sources are the repository's ``samples/`` tree: the catalog references them by
basename and the build flattens the selection into one directory, because the
native collector imports every module by filename from a single location.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 compatibility
    tomllib = None


PROJECT = Path(__file__).resolve().parent
NET_ROOT = PROJECT.parent
# Operator sources are the repository's samples, one directory per operator.
# The native collector imports every module by filename from a single
# directory, so the build flattens the selected sources into a staging tree;
# the index below maps each catalogued filename back to its real location.
OPS_ROOT = NET_ROOT.parent / "samples"
CATALOG_FILE = PROJECT / "operator_groups.toml"
_MEGAMOE_OPERATOR = "mega_moe_kimi3"
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
sys.dont_write_bytecode = True

_SOURCE_INDEX: dict[str, Path] | None = None


def source_index() -> dict[str, Path]:
    """Map each sample module's basename to its path.

    Prefer an operator's own directory over a development copy with the same
    filenames (flash_kda/flash_kda*.py versus flash_kda_dev/flash_kda*.py).
    Other basename collisions remain errors instead of silently shadowing code.
    """
    global _SOURCE_INDEX
    if _SOURCE_INDEX is None:
        index: dict[str, Path] = {}
        for path in sorted(OPS_ROOT.rglob("*.py")):
            if path.name == "__init__.py":
                continue
            if path.name in index:
                previous = index[path.name]
                candidates = [
                    candidate for candidate in (previous, path)
                    if candidate.stem == candidate.parent.name
                    or candidate.stem.startswith(candidate.parent.name + "_")
                ]
                if len(candidates) == 1:
                    index[path.name] = candidates[0]
                    continue
                raise ValueError(
                    f"ambiguous sample module {path.name!r}: "
                    f"{index[path.name]} and {path} both flatten to that name"
                )
            index[path.name] = path
        _SOURCE_INDEX = index
    return _SOURCE_INDEX


def load_catalog() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    if tomllib is not None:
        with CATALOG_FILE.open("rb") as stream:
            data = tomllib.load(stream)
    else:
        data = _parse_catalog_without_tomllib()

    operators = data.get("operators", {})
    groups = data.get("groups", {})
    if not isinstance(operators, dict):
        raise ValueError(f"{CATALOG_FILE} [operators] must be a table")
    if not isinstance(groups, dict):
        raise ValueError(f"{CATALOG_FILE} [groups] must be a table")

    normalized_operators: dict[str, list[str]] = {}
    for name, files in operators.items():
        if not SAFE_NAME.fullmatch(name) or not isinstance(files, list) or not files:
            raise ValueError(f"invalid operator entry: {name!r} = {files!r}")
        normalized_files: list[str] = []
        for filename in files:
            if not isinstance(filename, str):
                raise ValueError(f"operator {name!r} has a non-string source filename")
            path = Path(filename)
            if path.is_absolute() or ".." in path.parts or path.suffix != ".py":
                raise ValueError(
                    f"operator {name!r} has an unsafe source path: {filename!r}"
                )
            if path.name not in source_index():
                raise ValueError(
                    f"operator {name!r} source does not exist under {OPS_ROOT}: "
                    f"{filename!r}"
                )
            normalized_files.append(filename)
        normalized_operators[name] = normalized_files

    normalized_groups: dict[str, list[str]] = {}
    for group, names in groups.items():
        if not SAFE_NAME.fullmatch(group) or not isinstance(names, list) or not names:
            raise ValueError(f"invalid group entry: {group!r} = {names!r}")
        unknown = [name for name in names if name not in normalized_operators]
        if unknown:
            raise ValueError(
                f"group {group!r} contains unknown operators: {', '.join(unknown)}"
            )
        if len(names) != len(set(names)):
            raise ValueError(f"group {group!r} contains duplicate operators")
        normalized_groups[group] = list(names)

    return normalized_operators, normalized_groups


def _parse_catalog_without_tomllib() -> dict[str, dict[str, list[str]]]:
    """Parse the small, array-only catalog when running on Python 3.10."""
    data: dict[str, dict[str, list[str]]] = {"operators": {}, "groups": {}}
    section: str | None = None
    pending_key: str | None = None
    pending_value = ""
    for raw_line in CATALOG_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            if section not in data:
                raise ValueError(f"unsupported catalog section: {section!r}")
            continue
        if section is None:
            raise ValueError("catalog entry appears before a section header")
        if pending_key is None:
            if "=" not in line:
                raise ValueError(f"invalid catalog line: {raw_line!r}")
            pending_key, value = (part.strip() for part in line.split("=", 1))
            pending_value = value
        else:
            pending_value += " " + line
        if pending_value.endswith("]"):
            try:
                parsed = ast.literal_eval(pending_value)
            except (SyntaxError, ValueError) as error:
                raise ValueError(
                    f"invalid catalog array for {pending_key!r}"
                ) from error
            data[section][pending_key] = parsed
            pending_key = None
            pending_value = ""
    if pending_key is not None:
        raise ValueError(f"unterminated catalog array for {pending_key!r}")
    return data


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--group", help="build one group from operator_groups.toml")
    selection.add_argument(
        "--operators",
        "--operator",
        nargs="+",
        dest="operators",
        metavar="NAME",
        help="build one or more registered operator names",
    )
    parser.add_argument(
        "--list", action="store_true", help="list operators and groups, then exit"
    )
    parser.add_argument(
        "--target", choices=("dav-2201", "dav-3510"), default="dav-3510"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT / "output",
        help="root for final artifacts, separated by selection",
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=PROJECT / ".build",
        help="root for intermediate artifacts, separated by selection",
    )
    parser.add_argument(
        "--jobs",
        type=compile_jobs,
        default="auto",
        help="KDAG-only build processes: auto (resource-limited), or a positive integer; 1 keeps serial export",
    )
    parser.add_argument("--_flash-kda-worker", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def compile_jobs(value: str) -> int | str:
    if value == "auto":
        return value
    try:
        count = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "jobs must be auto or a positive integer"
        ) from error
    if count < 1:
        raise argparse.ArgumentTypeError("jobs must be auto or a positive integer")
    return count


def _read_text(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _cgroup_directories(controller: str) -> set[Path]:
    """Probe v1/v2 membership and ancestors, including namespace-mounted roots."""
    root = Path("/sys/fs/cgroup")
    bases = [root, root / controller]
    if controller == "cpu":
        bases.append(root / "cpu,cpuacct")
    result = set(bases)
    for line in _read_text(Path("/proc/self/cgroup")).splitlines():
        _, names, relative = line.split(":", 2)
        if names and controller not in names.split(","):
            continue
        for base in bases:
            current = base.joinpath(
                *(part for part in Path(relative).parts if part not in ("/", ".", ".."))
            )
            while current != base:
                result.add(current)
                current = current.parent
    return result


def native_build_resources() -> tuple[int, int | None]:
    """Bound CPU by affinity/quota and memory by host availability/cgroup headroom."""
    cpus = os.cpu_count() or 1
    try:
        cpus = min(cpus, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    for directory in _cgroup_directories("cpu"):
        limits = _read_text(directory / "cpu.max").split()
        if not limits:
            limits = [
                _read_text(directory / "cpu.cfs_quota_us"),
                _read_text(directory / "cpu.cfs_period_us"),
            ]
        try:
            quota, period = map(int, limits)
            if quota > 0 and period > 0:
                cpus = min(cpus, max(1, quota // period))
        except ValueError:
            pass
    available = None
    for line in _read_text(Path("/proc/meminfo")).splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
    for directory in _cgroup_directories("memory"):
        for limit_name, usage_name in [
            ("memory.max", "memory.current"),
            ("memory.limit_in_bytes", "memory.usage_in_bytes"),
        ]:
            try:
                limit = int(_read_text(directory / limit_name))
                used = int(_read_text(directory / usage_name))
            except ValueError:
                continue
            headroom = max(0, limit - used)
            available = headroom if available is None else min(available, headroom)
    return max(1, cpus), available


def native_compile_jobs(requested: int | str) -> int:
    cpus, memory = native_build_resources()
    # Leave room for compiler subprocesses and other users. Unknown memory is
    # deliberately conservative; --jobs 1 always retains the original route.
    memory_jobs = (
        max(1, (memory - 2 * 1024**3) // (4 * 1024**3)) if memory is not None else 1
    )
    resource_limit = min(32, cpus, memory_jobs)
    count = (
        min(resource_limit, max(1, cpus // 4))
        if requested == "auto"
        else min(resource_limit, requested)
    )
    print(
        f"KDAG compile processes: {count} (requested={requested}, available CPUs={cpus}, memory limit={memory_jobs})",
        flush=True,
    )
    return count


# Each determinism mode has 54 saved-cache and 54 recompute Providers.
# Stage plan_parts 0/1/2/4 and both modes stay within the existing 72 shards;
# the six parameter replay Providers are shared by both modes.
FLASH_KDA_NATIVE_PROVIDER_COUNT = 222


def flash_kda_compile_schedule(sources: Path, jobs: int) -> list[list[int]]:
    """LPT scheduling over the existing 72 shards, covering all 222 Providers."""
    source = sources / "flash_kda_grad.py"
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_backward_variants"
    )
    namespace = {}
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    variants = list(namespace["_backward_variants"]())
    if len(variants) != 36:
        raise ValueError(
            "KDAG Native schedule requires the 36 saved/36 recompute export contract"
        )
    weights = []
    for index, variant in enumerate(variants + variants):
        _, full, masked, _, staged, _, cube_causal = variant
        cost = 4 if full and masked else 2 if masked else 1
        # Mixed Cube-causal lowering is substantially heavier. Without this
        # distinction, two workers receive opposite halves of each pair and
        # all expensive Cube-causal variants can accumulate on one worker.
        if full and masked and cube_causal:
            cost *= 2
        if index >= 36:
            cost *= 2
        if staged:
            cost += 1
        # With shard count 72, shards 0-5 also export parameter replay 72-77.
        weights.append(2 * cost + (2 if index < 6 else 0))
    schedule, loads = [[] for _ in range(jobs)], [0] * jobs
    for index in sorted(range(72), key=lambda i: (-weights[i], i)):
        worker = min(range(jobs), key=lambda i: (loads[i], i))
        schedule[worker].append(index)
        loads[worker] += weights[index]
    return schedule


def run_flash_kda_worker(job_file: Path) -> int:
    job = json.loads(job_file.read_text())
    configure_intermediate_environment(Path(job["work"]))
    os.environ["CANNBOTDSL_CACHE_DIR"] = job["cache"]
    import torch

    torch.set_num_threads(1)
    from cannbotdsl.aot import build

    records = []
    for shard in job["shards"]:
        os.environ["CANNBOTDSL_FLASH_KDA_GRAD_EXPORT_SHARD"] = f"{shard}/72"
        started = time.monotonic()
        build(
            collectors=Path(job["sources"]),
            operators=["flash_kda_grad"],
            target=job["target"],
            output=Path(job["output"]) / str(shard),
        )
        records.append(dict(shard=shard, seconds=time.monotonic() - started))
        job_file.with_suffix(".result.json").write_text(json.dumps(records, indent=2))
        print(f"Completed KDAG Native shard {shard}/72", flush=True)
    return 0


def merge_flash_kda_native(parts: list[Path], output: Path) -> Path:
    """Verify every shard, then regenerate the SDK's standard package manifests."""
    header, index, files, sources = None, {}, {}, []
    requests = 0
    operator_path = "operators/flash_kda_grad/operator.json"
    for part in parts:
        manifest = json.loads((part / "manifest.json").read_text())
        current = {k: v for k, v in manifest.items() if k != "files"}
        if header is None:
            header = current
        if current != header or current["index"] != "index.json":
            raise ValueError("Incompatible KDAG Native shard manifest")
        if not {"index.json", operator_path} <= manifest["files"].keys():
            raise ValueError("Unlisted KDAG Native package inventory")
        for relative, digest in manifest["files"].items():
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Invalid KDAG Native artifact path")
            artifact = part / path
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Corrupted KDAG Native artifact: {artifact}")
            if relative not in ("index.json", operator_path):
                if relative in files:
                    raise ValueError(f"Duplicate KDAG Native artifact: {relative}")
                files[relative] = artifact
        shard_index = json.loads((part / "index.json").read_text())
        task = json.loads((part / operator_path).read_text())
        if (
            task["name"] != "flash_kda_grad"
            or task["variants"] != shard_index
            or set(task["artifacts"]) != set(shard_index)
            or task["requests"] != len(shard_index)
        ):
            raise ValueError("Inconsistent KDAG Native shard inventory")
        for key, entry in shard_index.items():
            if key in index:
                raise ValueError(f"Duplicate KDAG Provider: {key}")
            if entry["descriptor"] not in manifest["files"]:
                raise ValueError("Unlisted KDAG Native Provider descriptor")
            descriptor = json.loads((part / entry["descriptor"]).read_text())
            if (
                descriptor["binary_key"] != key
                or descriptor["target"] != header["target"]
            ):
                raise ValueError("Inconsistent KDAG Native Provider identity")
            for relative in (
                entry["descriptor"],
                descriptor["binary"],
                descriptor["sidecar"],
            ):
                if relative not in manifest["files"]:
                    raise ValueError("Unlisted KDAG Native Provider artifact")
            index[key] = entry
        requests += task["requests"]
        for source in task["sources"]:
            if source not in sources:
                sources.append(source)
    if (
        requests != FLASH_KDA_NATIVE_PROVIDER_COUNT
        or len(index) != FLASH_KDA_NATIVE_PROVIDER_COUNT
    ):
        raise ValueError(
            f"Incomplete KDAG Native export: requests={requests}, providers={len(index)}; "
            f"expected {FLASH_KDA_NATIVE_PROVIDER_COUNT}"
        )
    output.mkdir()
    for relative, source in files.items():
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    index = dict(sorted(index.items()))
    (output / "index.json").write_text(json.dumps(index, sort_keys=True))
    inventory_path = output / operator_path
    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    inventory_path.write_text(
        json.dumps(
            dict(
                name="flash_kda_grad",
                requests=requests,
                artifacts=list(index),
                variants=index,
                sources=sources,
            ),
            sort_keys=True,
        )
    )
    manifest = dict(
        header,
        files={
            str(f.relative_to(output)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(output.rglob("*"))
            if f.is_file()
        },
    )
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    return output


def build_flash_kda_parallel(
    sources: Path, output: Path, work: Path, target: str, jobs: int
) -> Path:
    schedule = flash_kda_compile_schedule(sources, jobs)
    worker_root = work / "native-workers"
    worker_root.mkdir(exist_ok=True)
    parts = output.parent.parent / "native-shards"
    parts.mkdir()
    processes, logs = [], []
    try:
        for worker, shards in enumerate(schedule):
            job_file = worker_root / f"worker-{worker}.json"
            job_file.write_text(
                json.dumps(
                    dict(
                        sources=str(sources),
                        work=str(worker_root / str(worker)),
                        cache=str(work / "cache"),
                        target=target,
                        output=str(parts),
                        shards=shards,
                    )
                )
            )
            log = (worker_root / f"worker-{worker}.log").open("w")
            logs.append(log)
            environment = dict(
                os.environ,
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                NUMEXPR_NUM_THREADS="1",
            )
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        str(PROJECT / "build.py"),
                        "--_flash-kda-worker",
                        str(job_file),
                    ],
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
        pending = set(range(len(processes)))
        while pending:
            for worker in list(pending):
                code = processes[worker].poll()
                if code is None:
                    continue
                if code:
                    raise RuntimeError(
                        f"KDAG Native worker {worker} exited {code}; see {worker_root / f'worker-{worker}.log'}"
                    )
                pending.remove(worker)
            if pending:
                time.sleep(0.1)
    except BaseException:
        # Workers own process groups so compiler children are also reclaimed.
        for process in processes:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        raise
    finally:
        for log in logs:
            log.close()
    return merge_flash_kda_native([parts / str(i) for i in range(72)], output)


def build_native(
    sources: Path,
    selected: list[str],
    output: Path,
    work: Path,
    target: str,
    requested_jobs: int | str,
) -> Path:
    from cannbotdsl.aot import build

    # Other operators and explicitly selected partial exports keep their route.
    partial = os.environ.get("CANNBOTDSL_FLASH_KDA_GRAD_EXPORT_SHARD", "0/1") != "0/1"
    if selected == ["flash_kda_grad"] and not partial:
        jobs = native_compile_jobs(requested_jobs)
        if jobs > 1:
            return build_flash_kda_parallel(sources, output, work, target, jobs)
    return build(collectors=sources, operators=selected, target=target, output=output)


def choose_operators(
    args: argparse.Namespace,
    operators: dict[str, list[str]],
    groups: dict[str, list[str]],
) -> tuple[list[str], Path]:
    if not operators:
        raise ValueError(
            "no operators are registered; add entries to "
            "net/native_package/operator_groups.toml before building"
        )
    if args.group:
        if args.group not in groups:
            raise ValueError(
                f"unknown group {args.group!r}; available groups: {', '.join(groups) or '(none)'}"
            )
        return groups[args.group], Path("groups") / args.group

    if args.operators:
        file_to_operator = {
            filename: operator
            for operator, filenames in operators.items()
            for filename in filenames
        }
        # An entry module can also be another operator's dependency.
        file_to_operator.update(
            (f"{operator}.py", operator)
            for operator, filenames in operators.items()
            if f"{operator}.py" in filenames
        )
        requested = [
            name if name in operators else file_to_operator.get(Path(name).name, name)
            for name in args.operators
        ]
        unknown = [name for name in requested if name not in operators]
        if unknown:
            raise ValueError(
                f"unknown operators: {', '.join(unknown)}; available operators: "
                f"{', '.join(operators)}"
            )
        selected = list(dict.fromkeys(requested))
        label = selected[0] if len(selected) == 1 else "__".join(selected)
        return selected, Path("operators") / label

    return list(operators), Path("all")


def print_catalog(
    operators: dict[str, list[str]], groups: dict[str, list[str]]
) -> None:
    print("Operators:")
    for name, files in operators.items():
        print(f"  {name}: {', '.join(files)}")
    print("Groups:")
    if not groups:
        print("  (none)")
    for group, names in groups.items():
        print(f"  {group}: {', '.join(names)}")


def configure_intermediate_environment(work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    temp_root = work / "tmp"
    temp_root.mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(temp_root)
    os.environ["CANNBOTDSL_CACHE_DIR"] = str(work / "cache")
    os.environ["PYTHONPYCACHEPREFIX"] = str(work / "pycache")
    os.environ["PIP_CACHE_DIR"] = str(work / "pip-cache")
    tempfile.tempdir = str(temp_root)


def selected_filenames(
    selected: list[str],
    operators: dict[str, list[str]],
) -> list[str]:
    """Source files to ship, de-duplicated and in a stable order."""
    return list(
        dict.fromkeys(
            filename for operator in selected for filename in operators[operator]
        )
    )


def materialize_flat_sources(
    destination: Path,
    selected: list[str],
    operators: dict[str, list[str]],
) -> None:
    """Copy the selected sources into one flat directory.

    Two consumers need this layout: the native collector imports each module by
    filename from a single directory, and the samples' sibling imports resolve
    either through the packaged ``ops`` package or as flat modules.
    """
    destination.mkdir(parents=True, exist_ok=True)
    index = source_index()
    for filename in selected_filenames(selected, operators):
        shutil.copy2(index[filename], destination / filename)


def stage_python_package(
    package: Path,
    selected: list[str],
    operators: dict[str, list[str]],
    sources: Path,
) -> None:
    package.mkdir()
    for name in ("pyproject.toml", "setup.py"):
        shutil.copy2(PROJECT / name, package / name)

    staged_ops = package / "src" / "ops"
    staged_ops.mkdir(parents=True)
    (staged_ops / "__init__.py").write_text(
        "from pathlib import Path\n"
        "from cannbotdsl.aot import register_directory\n"
        "\n"
        "register_directory(Path(__file__).resolve().parent / '_native')\n",
        encoding="utf-8",
    )
    for filename in selected_filenames(selected, operators):
        shutil.copy2(sources / filename, staged_ops / filename)


def stage_megamoe_format50_owner(work: Path, staged_ops: Path) -> None:
    sample = source_index()["mega_moe.py"].parent.parent
    subprocess.run(
        [
            sys.executable, str(sample / "build_format50_owner080.py"),
            "--build-dir", str(work / "megamoe-format50"),
            "--output-dir", str(staged_ops / "_native"),
        ],
        check=True,
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
    )


def build_aicpu_metadata(
    selected: list[str], output: Path, work: Path, target: str
) -> None:
    """Compile each metadata kernel separately to avoid same-name collisions."""
    from cannbotdsl.aicpu.toolchain import compile_aicpu_kernel

    if "flash_kda_grad" in selected:
        module = importlib.import_module("flash_kda_grad_metadata")
        module.build_packaged_aicpu(output / "flash_kda_grad_metadata", target)

    metadata = {
        "mqsmla": (
            "mixed_quant_sparse_flash_mla_metadata",
            "_mqsmla_metadata_kernel",
            "mqsmla_metadata_kernel.so",
        ),
        "qli": (
            "quant_lightning_indexer_metadata",
            "metadata_kernel",
            "metadata_kernel.so",
        ),
        "qsli": (
            "quant_sparse_lightning_indexer_metadata",
            "metadata_kernel",
            "qsli_metadata_kernel.so",
        ),
    }
    for operator in selected:
        if operator not in metadata:
            continue
        module_name, kernel_name, filename = metadata[operator]
        module = importlib.import_module(module_name)
        compiled = compile_aicpu_kernel(
            getattr(module, kernel_name),
            workdir=str(work / operator),
            launch_mode="interface",
            npu_arch=target,
        )
        output.mkdir(parents=True, exist_ok=True)
        shutil.copy2(compiled.so_path, output / filename)


def publish(final: Path, destination: Path, work: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        previous = Path(tempfile.mkdtemp(prefix="previous-output-", dir=work))
        shutil.move(destination, previous / "artifacts")
        print(f"Previous successful artifacts: {previous / 'artifacts'}")
    shutil.move(final, destination)


# MC2 communication resources accompany the standard Native publication.
_mc2_KERNEL_VARIANTS = ('tp8_mb8_single_mc2',)

_mc2_SOURCE_MODULE = 'mega_recurrent_kda_replayssm_mc2.py'
_MEGA_MC2_OPERATOR = 'mega_recurrent_kda_mc2'
_MEGA_MC2_RECEIPT = '_mc2/mega_recurrent_kda_mc2_communication.json'
_MEGA_MC2_FILES = (
    '_mc2/mega_recurrent_kda_mc2.so',
    '_mc2/libmegakda_mc2_rs_tuner.so',
    '_mc2_sources/mega_recurrent_kda_mc2.cpp',
    '_mc2_sources/tuner/megakda_mc2_rs_tuner.cpp',
    '_mc2_sources/tuner/hccl_tuner_plugin.h',
    '_native/manifest.json',
    '_native/operators/mega_recurrent_kda_mc2/operator.json',
    'mega_recurrent_kda_mc2.py',
    'mega_recurrent_kda_mc2_kernel.py',
    'mega_recurrent_kda_mc2_compute.py',
    'mega_recurrent_kda_mc2_common.py',
    'mega_recurrent_kda_mc2_frontend.py',
    'mega_recurrent_kda_mc2_backend.py',
    'mega_recurrent_kda_mc2_schedule.py',
)

def _mc2_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _mc2_toolkit_directory():
    """Resolve only configured CANN roots; do not probe a device or a system install."""
    for name in ('MC2_CANN_ROOT', 'ASCEND_HOME_PATH', 'ASCEND_TOOLKIT_HOME', 'CANN_HOME'):
        value = os.environ.get(name)
        if not value:
            continue
        configured = Path(value).resolve()
        for candidate in (configured, configured.parent):
            if (candidate / 'include').is_dir() and (candidate / 'lib64').is_dir():
                return candidate
    raise RuntimeError('Set MC2_CANN_ROOT to the personal CANN toolkit used for this build')


def _mc2_toolkit_includes(toolkit):
    includes = [
        toolkit / name for name in ('include', 'include/hcomm', 'include/hccl', 'include/hcomm/ccu')
    ]
    return includes + sorted(toolkit.glob('*-linux/pkg_inc/hcomm/ccu'))


def _stage_mc2_communication(source, staged_ops):
    source, staged_ops = (Path(source), Path(staged_ops))
    tree = ast.parse((source / _mc2_SOURCE_MODULE).read_text(encoding='utf-8'))
    expected = next((ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and any((isinstance(target, ast.Name) and target.id == 'DSL_VERSION' for target in node.targets))))
    installed = importlib.metadata.version('cannbot-dsl')
    if installed.split('+')[0] != expected:
        raise RuntimeError(f'MC2 sources require DSL {expected}; builder loaded {installed}')
    native_root = staged_ops / '_native'
    manifest = native_root / 'manifest.json'
    inventory = native_root / 'operators/mega_recurrent_kda_replayssm_mc2/operator.json'
    operator = json.loads(inventory.read_text())
    if len(operator['variants']) != len(_mc2_KERNEL_VARIANTS):
        raise RuntimeError('MC2 Native publication must contain exactly the scoped TP8/B8 entry')
    destination = staged_ops / '_mc2'
    resources = staged_ops / '_mc2_sources'
    if destination.exists() or resources.exists():
        raise FileExistsError('Keep MC2 package staging fresh')
    destination.mkdir()
    resources.mkdir()
    toolkit = _mc2_toolkit_directory()
    includes = _mc2_toolkit_includes(toolkit)
    receipt = dict(dsl_version=installed, native_manifest_sha256=_mc2_sha(manifest), kernels=[], CCU_libraries=[], hardware_acceptance_claimed=False)
    for name in _mc2_KERNEL_VARIANTS:
        path = staged_ops / _mc2_SOURCE_MODULE
        if _mc2_sha(path) != _mc2_sha(source / path.name):
            raise RuntimeError('Staged MC2 Python source changed: ' + path.name)
        receipt['kernels'].append(dict(source=path.name, variant=name, source_sha256=_mc2_sha(path), registered_native=True))
    choices = [(28, 1, 'chunk-major')]
    for fanout, chunk, layout in choices:
        original = source / 'mega_recurrent_kda_replayssm_mc2.cpp'
        copied = resources / original.name
        if not copied.exists():
            shutil.copy2(original, copied)
        binary = destination / (original.stem + f'_c{chunk}_f{fanout}.so')
        command = ['g++', '-std=c++17', '-O2', '-shared', '-fPIC', f'-DMC2_FANOUT={fanout}', f'-DMC2_CHUNK_ROWS={chunk}', str(original)]
        command += [f'-I{path}' for path in includes if path.is_dir()]
        command += [f"-L{toolkit / 'lib64'}", '-Wl,--no-as-needed', '-lhccl', '-lhcomm', '-lascendcl', '-ldl', f"-Wl,-rpath,{toolkit / 'lib64'}", '-o', str(binary)]
        subprocess.run(command, check=True)
        receipt['CCU_libraries'].append(dict(source=copied.relative_to(staged_ops).as_posix(), source_sha256=_mc2_sha(copied), binary=binary.name, binary_sha256=_mc2_sha(binary), fanout=fanout, local_chunk=chunk, layout=layout))
    tuner = source / 'tuner/mc2_ccu_ms_tuner.cpp'
    header = tuner.with_name('hccl_tuner_plugin.h')
    (resources / 'tuner').mkdir()
    for path in (tuner, header):
        shutil.copy2(path, resources / 'tuner' / path.name)
    binary = destination / 'libmc2_ccu_ms_tuner.so'
    subprocess.run(['g++', '-std=c++17', '-O2', '-shared', '-fPIC', '-pthread', f'-I{tuner.parent}', f"-I{toolkit / 'include'}", str(tuner), '-o', str(binary)], check=True)
    receipt['tuner'] = dict(source='_mc2_sources/tuner/' + tuner.name, source_sha256=_mc2_sha(tuner), header='_mc2_sources/tuner/' + header.name, header_sha256=_mc2_sha(header), binary=binary.name, binary_sha256=_mc2_sha(binary))
    (destination / 'communication_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print('MC2_STANDARD_NATIVE_COMMUNICATION_PACKAGE_STAGED', installed, flush=True)


def validate_mc2_package(staged_ops: Path) -> None:
    """Validate generated resources before a wheel is allowed to publish."""
    staged_ops = Path(staged_ops)
    receipt_path = staged_ops / '_mc2' / 'communication_receipt.json'
    if not receipt_path.is_file():
        raise RuntimeError(f'MC2 communication receipt missing: {receipt_path}')
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))

    def checked_file(relative, expected):
        relative = str(relative)
        parts = relative.split('/')
        if '\\' in relative or ':' in relative or any(p in ('', '.', '..') for p in parts):
            raise RuntimeError(f'Unsafe MC2 resource path: {relative!r}')
        resource = staged_ops.joinpath(*parts)
        if not resource.is_file() or _mc2_sha(resource) != expected:
            raise RuntimeError(f'MC2 resource missing or checksum mismatch: {relative}')

    checked_file('_native/manifest.json', receipt['native_manifest_sha256'])
    kernels = receipt['kernels']
    if {row['variant'] for row in kernels} != set(_mc2_KERNEL_VARIANTS) or len(kernels) != len(_mc2_KERNEL_VARIANTS):
        raise RuntimeError('MC2 communication receipt has an unexpected Native variant set')
    for row in kernels:
        if row['source'] != _mc2_SOURCE_MODULE:
            raise RuntimeError('MC2 receipt refers to an unexpected operator source')
        checked_file(row['source'], row['source_sha256'])
    libraries = receipt['CCU_libraries']
    if len(libraries) != 1 or (libraries[0]['fanout'], libraries[0]['local_chunk'], libraries[0]['layout']) != (28, 1, 'chunk-major'):
        raise RuntimeError('MC2 communication receipt has an unexpected CCU configuration')
    for row in libraries:
        checked_file(row['source'], row['source_sha256'])
        checked_file('_mc2/' + row['binary'], row['binary_sha256'])
    tuner = receipt['tuner']
    for key in ('source', 'header'):
        checked_file(tuner[key], tuner[key + '_sha256'])
    checked_file('_mc2/' + tuner['binary'], tuner['binary_sha256'])


def _stage_mega_mc2_communication(staged_ops: Path) -> None:
    toolkit = _mc2_toolkit_directory()
    destination = staged_ops / '_mc2'
    resources = staged_ops / '_mc2_sources'
    destination.mkdir(exist_ok=True)
    resources.mkdir(exist_ok=True)
    source = OPS_ROOT / _MEGA_MC2_OPERATOR / 'mega_recurrent_kda_mc2.cpp'
    shutil.copy2(source, resources / source.name)
    command = ['g++', '-std=c++17', '-O2', '-shared', '-fPIC', str(source)]
    command += [f'-I{path}' for path in _mc2_toolkit_includes(toolkit) if path.is_dir()]
    command += [f'-L{toolkit / "lib64"}', '-Wl,--no-as-needed', '-lhccl', '-lhcomm', '-lascendcl', '-ldl',
                '-o', str(destination / 'mega_recurrent_kda_mc2.so')]
    subprocess.run(command, check=True)

    tuner = source.parent / 'tuner' / 'megakda_mc2_rs_tuner.cpp'
    header = tuner.with_name('hccl_tuner_plugin.h')
    tuner_resources = resources / 'tuner'
    tuner_resources.mkdir(exist_ok=True)
    for path in (tuner, header):
        shutil.copy2(path, tuner_resources / path.name)
    tuner_binary = destination / 'libmegakda_mc2_rs_tuner.so'
    subprocess.run([
        'g++', '-std=c++17', '-O2', '-shared', '-fPIC', '-pthread', f'-I{header.parent}',
        f'-I{toolkit / "include"}', str(tuner), '-o', str(tuner_binary),
    ], check=True)

    files = {name: _mc2_sha(staged_ops / name) for name in _MEGA_MC2_FILES}
    receipt = {'files': files, 'dsl_version': importlib.metadata.version('cannbot-dsl')}
    (staged_ops / _MEGA_MC2_RECEIPT).write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')


def _validate_mega_mc2_package(staged_ops: Path) -> None:
    receipt = json.loads((staged_ops / _MEGA_MC2_RECEIPT).read_text(encoding='utf-8'))
    if set(receipt['files']) != set(_MEGA_MC2_FILES):
        raise RuntimeError('MegaKDA MC2 receipt has an unexpected file set')
    for name in _MEGA_MC2_FILES:
        resource = staged_ops / name
        if not resource.is_file() or _mc2_sha(resource) != receipt['files'][name]:
            raise RuntimeError(f'MegaKDA MC2 resource missing or checksum mismatch: {name}')
    native = staged_ops / '_native'
    manifest = json.loads((native / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['target'] != 'dav-3510' or manifest['index'] != 'index.json':
        raise RuntimeError('MegaKDA MC2 Native manifest must target dav-3510 and list index.json')

    def checked(relative):
        path = native / relative
        if not path.is_file() or _mc2_sha(path) != manifest['files'].get(relative):
            raise RuntimeError(f'MegaKDA MC2 Native resource missing, unlisted or changed: {relative}')
        return path

    index = json.loads(checked('index.json').read_text(encoding='utf-8'))
    operator_path = f'operators/{_MEGA_MC2_OPERATOR}'
    operator = json.loads(checked(f'{operator_path}/operator.json').read_text(encoding='utf-8'))
    variants = operator['variants']
    if (operator['name'] != _MEGA_MC2_OPERATOR or not isinstance(variants, dict) or len(variants) != 12
            or set(operator['artifacts']) != set(variants) or operator['requests'] != 12):
        raise RuntimeError('MegaKDA MC2 requires BF16, E4M3 and E5M2 Native producers for staged S4/S8 and compact S4/S8')
    for key, entry in variants.items():
        if not re.fullmatch(r'[0-9a-f]{64}', key):
            raise RuntimeError('Invalid MegaKDA MC2 Native binary key')
        prefix = f'{operator_path}/variants/{key}'
        descriptor_path = f'{prefix}/variant.json'
        if entry != index.get(key) or entry != {'descriptor': descriptor_path}:
            raise RuntimeError(f'Inconsistent MegaKDA MC2 Native index: {key}')
        descriptor = json.loads(checked(descriptor_path).read_text(encoding='utf-8'))
        if (descriptor['binary_key'] != key or descriptor['target'] != manifest['target']
                or descriptor['binary'] != f'{prefix}/provider.so'
                or descriptor['sidecar'] != f'{prefix}/provider.so.meta.json'):
            raise RuntimeError(f'Inconsistent MegaKDA MC2 Native provider descriptor: {key}')
        checked(descriptor['binary'])
        checked(descriptor['sidecar'])


def verify_wheel_contents(wheels: Path, staged_ops: Path, selected: list[str]) -> None:
    """Check actual ZIP payloads, not only setuptools package-data patterns."""
    if ('mega_recurrent_kda_replayssm_mc2' in selected
            or (Path(staged_ops) / _mc2_SOURCE_MODULE).is_file()):
        validate_mc2_package(staged_ops)
    if _MEGA_MC2_OPERATOR in selected or (staged_ops / f'{_MEGA_MC2_OPERATOR}.py').is_file():
        _validate_mega_mc2_package(staged_ops)
    artifacts = list(Path(wheels).glob('*.whl'))
    if len(artifacts) != 1:
        raise RuntimeError(f'Expected exactly one newly built wheel; found {len(artifacts)}')
    with zipfile.ZipFile(artifacts[0]) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise RuntimeError('Wheel contains duplicate ZIP entries')
        for resource in sorted(Path(staged_ops).rglob('*')):
            if not resource.is_file() or '__pycache__' in resource.parts:
                continue
            member = 'ops/' + resource.relative_to(staged_ops).as_posix()
            if member not in names or archive.read(member) != resource.read_bytes():
                raise RuntimeError(f'Wheel resource missing or changed: {member}')
    print('WHEEL_STAGED_RESOURCE_BYTES_VERIFIED', artifacts[0].name, flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args._flash_kda_worker:
        return run_flash_kda_worker(args._flash_kda_worker)
    try:
        operators, groups = load_catalog()
        if args.list:
            print_catalog(operators, groups)
            return 0
        selected, selection_path = choose_operators(args, operators, groups)
    except ValueError as error:
        raise SystemExit(f"configuration error: {error}") from error

    if "mega_recurrent_kda_replayssm_mc2" in selected and args.target != "dav-3510":
        raise SystemExit("TP8/B8 MC2 requires --target dav-3510 (Ascend 950)")
    if _MEGA_MC2_OPERATOR in selected and args.target != 'dav-3510':
        raise SystemExit('MegaKDA MC2 requires --target dav-3510 (Ascend 950)')
    if _MEGAMOE_OPERATOR in selected and args.target != "dav-3510":
        raise SystemExit("Kimi3 MegaMoE requires --target dav-3510 (Ascend 950)")

    output_root = args.output_root.resolve()
    work_root = args.work_root.resolve()
    output = output_root / selection_path
    work = work_root / selection_path
    for generated in (output_root, work_root):
        if generated == OPS_ROOT or OPS_ROOT in generated.parents:
            raise SystemExit(
                "output and work roots must be outside the operator sources"
            )
    if (
        output_root == work_root
        or output_root in work_root.parents
        or work_root in output_root.parents
    ):
        raise SystemExit("output and work roots must not overlap")

    configure_intermediate_environment(work)

    # Keep partial Native outputs and compiler diagnostics when a build fails.
    stage = Path(tempfile.mkdtemp(prefix="native-build-", dir=work))
    try:
        # Flatten the per-operator sample directories. The collector imports
        # modules by filename, and the samples' sibling imports resolve against
        # this directory; the staged wheel ships the same set.
        sources = stage / "sources"
        materialize_flat_sources(sources, selected, operators)
        if str(sources) not in sys.path:
            sys.path.insert(0, str(sources))

        package = stage / "package"
        stage_python_package(package, selected, operators, sources)

        final = stage / "final"
        final.mkdir()
        exported = build_native(
            sources, selected, final / "native", work, args.target, args.jobs
        )
        shutil.copytree(exported, package / "src" / "ops" / "_native")
        if "mega_recurrent_kda_replayssm_mc2" in selected:
            _stage_mc2_communication(
                OPS_ROOT / "mega_recurrent_kda_replayssm_mc2", package / "src" / "ops"
            )
            validate_mc2_package(package / "src" / "ops")
        if _MEGA_MC2_OPERATOR in selected:
            _stage_mega_mc2_communication(package / 'src' / 'ops')
            _validate_mega_mc2_package(package / 'src' / 'ops')
        if _MEGAMOE_OPERATOR in selected:
            stage_megamoe_format50_owner(work, package / "src" / "ops")
        build_aicpu_metadata(
            selected, final / "aicpu", stage / "aicpu-work", args.target
        )
        if (final / "aicpu").exists():
            shutil.copytree(final / "aicpu", package / "src" / "ops" / "_aicpu")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-index",
                "--no-build-isolation",
                "--wheel-dir",
                str(final / "wheels"),
                str(package),
            ],
            check=True,
            cwd=stage,
        )
        verify_wheel_contents(final / "wheels", package / "src" / "ops", selected)
        publish(final, output, work)
    finally:
        print(f"Build staging retained: {stage}", flush=True)

    print(f"Selection: {', '.join(selected)}")
    print(f"Final binaries: {output / 'native'}")
    print(f"Final wheels: {output / 'wheels'}")
    print(f"Intermediate files: {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
