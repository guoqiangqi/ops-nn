# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Adapt the user's standalone TP8 fragment to the merged B8/C1 MC2 K3 wheel.

Total AG batch is 64, per-rank batch is 8; S8/N12/D128/H7168.
From your repository root on 10239:
    python3 /path/probe_kda_tp8_replayssm_mc2.py --mode eager
Without torchrun, the script prepares the submitting shell and runs qrun-next.
--repo can select another repository root; run only one job at a time.
--help / --check-package use no NPU. Eight-rank torchrun workers require a reservation.
Commit overlaps AG as in the supplied fragment. MC2 replaces KDA+trailing RS.
Two independently seeded identical layers compare original KDA+CCU RS to MC2.
This is a native-reference integration test, not independent KDA CPU golden or
hardware Task/engine certification. Events include Commit, AG, KDA and RS.
The original zero-context/seed/weights/scalars and accepted-prefix evolution are
retained. Persistent AG storage and stable dt_bias satisfy the merged binding.
"""

import argparse
from datetime import timedelta
import json
import math
import os
import statistics
import time
import hashlib
import importlib.util
from pathlib import Path
import gc
import shlex
import shutil
import subprocess
import sys
import tempfile


# Shape/numeric constants from the local K3.1 text_config fixture cited above.
TP = 8
HIDDEN = 7168
TOTAL_HEADS = 96
HEADS = TOTAL_HEADS // TP
DIM = 128
CONV_KERNEL = 4
GATE_LOWER_BOUND = -5.0
RMS_EPS = 1e-5
# next_n=7 from config/kimi_k3_rank_32P_100k_1batch.yaml.
VERIFY = 8
SEED = 20261030


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-size", type=int, default=64,
                        help="AG 后总请求数；本合入版固定 64，每 rank B8")
    parser.add_argument("--mode", choices=("npugraph_ex", "eager"), default="npugraph_ex")
    parser.add_argument("--accepted-tokens", type=int, default=8,
                        help="每轮提交上一轮的前缀长度，范围 1..8；默认全部接受")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--check-rounds", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("probe-k3-results"))
    entry = parser.add_mutually_exclusive_group()
    entry.add_argument("--check-package", action="store_true", help="stdlib-only package audit; no NPU access")
    entry.add_argument("--launch", action="store_true", help="prepare environment and submit one qrun-next job on 10239")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="repository root; its install directory is added to PYTHONPATH")
    entry.add_argument("--preflight", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 3 <= args.check_rounds <= 10:
        parser.error("--check-rounds must be in [3, 10]")
    if args.batch_size != 64:
        parser.error("merged MC2 requires global AG batch=64, per-rank B8; original total B8 is unsupported")
    if not 1 <= args.accepted_tokens <= VERIFY:
        parser.error("--accepted-tokens must be in [1, 8]")
    if args.warmup < 3 or args.iterations < 1 or args.repeats < 1:
        parser.error("require --warmup >=3, --iterations >=1, --repeats >=1")
    return args



EXPECTED_MC2_SHA = "fabeec4d9ee870c4c6d2a8b9be150356e7ce15fb16a1fd464ed9a52129063f0a"


def configure_package():
    # No torch/ops import before setting the strict tuner and Native policy.
    from importlib.metadata import packages_distributions, version
    spec = importlib.util.find_spec("ops")
    roots = [] if spec is None else list(spec.submodule_search_locations or [])
    if len(roots) != 1:
        raise RuntimeError("install exactly one K3 wheel providing the ops package")
    root = Path(roots[0]).resolve()
    owners = packages_distributions().get("ops", [])
    context = f"Python={sys.executable}; loaded ops={root}; distributions={owners}"

    def fail(message):
        raise RuntimeError(
            message + "\n" + context + "\n"
            "Rebuild --group k3 --target dav-3510 with matching DSL 0.8.0, "
            "verify the generated wheel contains ops/_mc2/communication_receipt.json, "
            "and install that wheel with this Python. Check repo/install and PYTHONPATH "
            "if they select another ops package."
        )

    def digest(resource):
        if not resource.is_file():
            fail(f"Required package resource is missing: {resource}")
        return hashlib.sha256(resource.read_bytes()).hexdigest()

    def resource(relative):
        parts = str(relative).split('/')
        if '\\' in str(relative) or ':' in str(relative) or any(p in ('', '.', '..') for p in parts):
            fail(f"Unsafe package resource path: {relative!r}")
        return root.joinpath(*parts)

    receipt_path = root / "_mc2/communication_receipt.json"
    if not receipt_path.is_file():
        fail(f"The selected ops package lacks its MC2 communication receipt: {receipt_path}")
    source = root / "mega_recurrent_kda_replayssm_mc2.py"
    if not source.is_file() or digest(source) != EXPECTED_MC2_SHA:
        fail("K3 wheel must contain the PR24 restored fabeec MC2 source")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt["dsl_version"].split("+")[0] != "0.8.0":
        raise RuntimeError("MC2 requires DSL 0.8.0")
    if version("cannbot-dsl").split("+")[0] != "0.8.0":
        raise RuntimeError("install the matching DSL 0.8.0 wheel")
    manifest_path = root / "_native/manifest.json"
    if digest(manifest_path) != receipt["native_manifest_sha256"]:
        raise RuntimeError("Native manifest differs from communication receipt")
    for name in ("commit_recurrent_kda_replayssm", "mega_recurrent_kda_replayssm", "mega_recurrent_kda_replayssm_mc2"):
        if not (root / (name + ".py")).is_file() or not (root / "_native/operators" / name / "operator.json").is_file():
            raise RuntimeError(f"K3 package is missing {name} source or Native; rebuild --group k3")
    for row in receipt["kernels"] + receipt["CCU_libraries"]:
        if digest(resource(row["source"])) != row["source_sha256"]:
            raise RuntimeError("packaged MC2 source/resource mismatch")
    if len(receipt["kernels"]) != 1 or receipt["kernels"][0]["variant"] != "tp8_mb8_single_mc2":
        fail("Unexpected MC2 Native variant set")
    libraries = receipt["CCU_libraries"]
    if len(libraries) != 1 or (libraries[0]["fanout"], libraries[0]["local_chunk"], libraries[0]["layout"]) != (28, 1, "chunk-major"):
        fail("Unexpected MC2 CCU configuration")
    for row in libraries:
        if digest(resource("_mc2/" + row["binary"])) != row["binary_sha256"]:
            fail("packaged CCU library checksum mismatch")
    for key in ("source", "header"):
        if digest(resource(receipt["tuner"][key])) != receipt["tuner"][key + "_sha256"]:
            fail("strict CCU tuner source/header checksum mismatch")
    tuner = resource("_mc2/" + receipt["tuner"]["binary"])
    if digest(tuner) != receipt["tuner"]["binary_sha256"]:
        raise RuntimeError("strict CCU tuner checksum mismatch")
    required = {"TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "CANNBOTDSL_NATIVE_BINARY_MODE": "require",
                "CANNBOTDSL_NPU_ARCH": "dav-3510", "HCCL_OP_EXPANSION_MODE": "CCU_MS",
                "HCCL_USE_NEW_SELECTOR": "1", "HCCL_TUNER_PLUGIN": str(tuner)}
    for key, value in required.items():
        if key in os.environ and os.environ[key] != value:
            raise RuntimeError(f"conflicting {key}: required {value}")
        os.environ[key] = value
    return {"ops": str(root), "python": sys.executable, "distributions": owners,
            "communication_receipt": str(receipt_path),
            "mc2_source_sha256": digest(source), "tuner": str(tuner),
            "required_native_operators": 3, "package_audit_accessed_NPU": False}


def host_preflight(repo):
    if os.getuid() != 1034:
        raise RuntimeError("10239 requires the normal account UID 1034")
    if shutil.disk_usage(repo).free < 16 * 1024**3:
        raise RuntimeError("require fresh >=16 GiB disk space")
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    if int(mem["MemAvailable"].split()[0]) * 1024 < 16 * 1024**3:
        raise RuntimeError("require fresh >=16 GiB host MemAvailable")
    raw = subprocess.check_output(["qrun-next", "list", "--mine", "--active", "--json"], text=True)
    try:
        active = json.loads(raw)
    except json.JSONDecodeError:
        import ast
        active = ast.literal_eval(raw)
    if isinstance(active, dict):
        active = active.get("jobs", active.get("data", active))
    if active != []:
        raise RuntimeError("own active jobs exist or scheduler result is unknown; do not submit another job")
    print("FRESH_HOST_MEMORY_DISK_AND_OWN_ACTIVE_GATES_PASSED", flush=True)


def launch(args):
    if os.name != "posix" or os.getuid() != 1034:
        raise RuntimeError("--launch runs on 10239 under normal account UID 1034")
    repo = args.repo.resolve(strict=True)
    if not repo.is_relative_to(Path("/data/c00947090")):
        raise RuntimeError("10239 work/output must remain under /data/c00947090")
    script = Path(__file__).resolve()
    # Unique directory; preserve all earlier result and failure directories.
    out = Path(tempfile.mkdtemp(prefix="k3-tp8-mc2-probe.", dir=repo))
    python = sys.executable
    preflight = [python, str(script), "--preflight", "--repo", str(repo)]
    worker = [python, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8", str(script),
              "--mode", args.mode, "--batch-size", str(args.batch_size),
              "--accepted-tokens", str(args.accepted_tokens), "--warmup", str(args.warmup),
              "--iterations", str(args.iterations), "--repeats", str(args.repeats),
              "--check-rounds", str(args.check_rounds), "--output-dir", str(out)]
    command = ["qrun-next", "run", "--num-cards", "8", "--name", "K3-TP8-B8-MC2-fragment",
               "--timeout", "300", "--", *worker]
    shell = "\n".join([
        "set -euo pipefail", "cd /data/c00947090", "cd " + shlex.quote(str(repo)),
        "source /home/c00947090/Ascend/ascend-toolkit/set_env.sh",
        'export PYTHONPATH="$PWD/install${PYTHONPATH:+:$PYTHONPATH}"',
        "export TORCH_DEVICE_BACKEND_AUTOLOAD=0", "export CANNBOTDSL_NATIVE_BINARY_MODE=require",
        "export CANNBOTDSL_NPU_ARCH=dav-3510", shlex.join(preflight),
        shlex.join(command) + " 2>&1 | tee " + shlex.quote(str(out / "qrun.log")),
    ])
    print(f"Probe results: {out}", flush=True)
    subprocess.run(["bash", "-o", "pipefail", "-lc", shell], check=True)


def allocation(required):
    raw = os.environ.get('ASCEND_RT_VISIBLE_DEVICES', '')
    devices = [int(value.strip()) for value in raw.split(',') if value.strip()]
    if len(devices) != required or len(set(devices)) != required:
        raise RuntimeError(f'Expected {required} scheduler devices, received {raw!r}')
    return devices

def device_metadata(rank, devices):
    import ctypes
    acl = ctypes.CDLL('libascendcl.so')
    logic = ctypes.c_int32()
    translate = acl.aclrtGetLogicDevIdByUserDevId
    translate.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
    translate.restype = ctypes.c_int
    status = translate(rank, ctypes.byref(logic))
    assert status == 0, ('aclrtGetLogicDevIdByUserDevId', status)
    assert logic.value == devices[rank], ('scheduler_mapping_mismatch', rank, logic.value, devices)
    physical = ctypes.c_int32()
    translate = acl.aclrtGetPhyDevIdByUserDevId
    translate.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
    translate.restype = ctypes.c_int
    status = translate(rank, ctypes.byref(physical))
    assert status == 0, ('aclrtGetPhyDevIdByUserDevId', status)
    query = acl.aclrtGetDeviceInfo
    query.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
    query.restype = ctypes.c_int
    attrs = {}
    for name, attr in (('cube_cores', 102), ('vector_cores', 201), ('npu_arch', 601)):
        value = ctypes.c_int64()
        status = query(rank, attr, ctypes.byref(value))
        attrs[name] = {'status': status, 'value': value.value if status == 0 else None}
    import torch
    return {'user_device': rank, 'name': torch.npu.get_device_name(rank), 'global_logic_device': logic.value, 'physical_device': physical.value, 'attributes': attrs}

def main(args):
    cpu_only = args.check_package or args.preflight
    if args.launch or (not cpu_only and "WORLD_SIZE" not in os.environ):
        if os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
            raise RuntimeError("already inside a reservation: launch this worker with exactly eight torchrun ranks")
        launch(args)
        return
    package = configure_package()
    if args.preflight:
        host_preflight(args.repo)
        print(json.dumps(package, indent=2))
        return
    if args.check_package:
        print(json.dumps(package, indent=2))
        return
    allocated = allocation(TP)
    if int(os.environ.get("WORLD_SIZE", "0")) != TP:
        raise RuntimeError("launch exactly eight ranks inside qrun-next")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rank_id = int(os.environ["RANK"])
    report = args.output_dir.resolve() / f"native-rank{rank_id}.json"
    if report.exists():
        raise RuntimeError(f"preserve previous result: {report}; use a fresh --output-dir")
    os.environ["CANNBOTDSL_NATIVE_BINARY_REPORT"] = str(report)
    import torch
    import torch.distributed as dist
    import torch_npu
    from ops.commit_recurrent_kda_replayssm import commit_recurrent_kda_replayssm
    from ops.mega_recurrent_kda_replayssm import mega_recurrent_kda_replayssm
    from ops.mega_recurrent_kda_replayssm_mc2 import mega_recurrent_kda_replayssm_mc2
    import cannbotdsl
    if Path(importlib.util.find_spec("ops.mega_recurrent_kda_replayssm_mc2").origin).resolve().parent != Path(package["ops"]):
        raise RuntimeError("imported ops differs from the package audited before HCCL initialization")

    if int(os.environ.get("WORLD_SIZE", "0")) != TP:
        raise RuntimeError("launch exactly 8 ranks using torchrun")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    torch.npu.set_compile_mode(jit_compile=False)
    if local_rank != int(os.environ["RANK"]):
        raise RuntimeError("this probe requires one node with eight ranks")
    identity = device_metadata(local_rank, allocated)
    if identity["attributes"]["cube_cores"]["value"] != 32 or identity["attributes"]["vector_cores"]["value"] != 64:
        raise RuntimeError(f"expected 32 AIC / 64 AIV: {identity}")
    if torch.npu.mem_get_info()[0] < 12 * 1024**3:
        raise RuntimeError("require at least 12 GiB free device memory before initialization")
    main_stream = torch.npu.Stream()
    torch.npu.set_stream_limit(main_stream, cube_num=32, vector_num=64)
    torch.npu.set_stream(main_stream)
    quota = cannbotdsl.get_platform_info(stream=main_stream)
    if (int(quota.cube_core_num), int(quota.vector_core_num)) != (32, 64):
        raise RuntimeError("failed to select 32 AIC / 64 AIV main stream")
    torch.set_num_threads(2)
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {"hccl_buffer_size": 200, "hccl_op_expansion_mode": 5}
    dist.init_process_group("hccl", timeout=timedelta(minutes=8), pg_options=options)
    rank = dist.get_rank()
    batch = args.batch_size
    projection = HEADS * DIM

    # Real, distinct communicators. Same rank order / expansion modes as source.
    def make_group(expansion_mode):
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = {
            "hccl_buffer_size": int(os.environ.get("HCCL_BUFFSIZE", "200")),
            "hccl_op_expansion_mode": expansion_mode,
        }
        return dist.new_group(list(range(TP)), pg_options=options)

    ag_group = make_group(5)
    rs_group = make_group(5)  # strict CCU-MS for both reference and MC2

    class KDAProbe(torch.nn.Module):
        def __init__(self, fused):
            super().__init__()
            self.fused = fused
            self.operator = mega_recurrent_kda_replayssm_mc2 if fused else mega_recurrent_kda_replayssm
            self.register_buffer("gathered", torch.empty(batch, VERIFY, HIDDEN, dtype=torch.bfloat16, device=device))
            self.register_buffer("local_output", torch.empty(batch * VERIFY // TP, HIDDEN, dtype=torch.bfloat16, device=device))
            self.commit_stream = torch.npu.Stream()
            torch.npu.set_stream_limit(self.commit_stream, cube_num=32, vector_num=64)
            self.ready = torch.npu.Event()
            self.committed = torch.npu.Event()
            # Local shard seeds are distinct; the replicated decay-A leg is
            # identical on every rank. No global dense weights need allocating.
            generator = torch.Generator(device="cpu")
            for index, (name, shape) in enumerate((
                ("qkv_weight", (3 * projection, HIDDEN)),
                ("decay_a_weight", (DIM, HIDDEN)),
                ("decay_b_weight", (projection, DIM)),
                ("beta_weight", (HEADS, HIDDEN)),
                ("gate_weight", (projection, HIDDEN)),
                ("output_weight", (HIDDEN, projection)),
            )):
                generator.manual_seed(SEED + index + (0 if name == "decay_a_weight" else rank * 100))
                weight = torch.randn(shape, generator=generator) / math.sqrt(shape[1])
                # Allocate genuine [out, in] NZ roots once. Do not transpose a
                # previously cast NZ view or re-cast it (ReplaySSM graph ABI).
                weight = torch_npu.npu_format_cast(weight.to(device, torch.bfloat16), 29)
                self.register_buffer(name, weight)
                fmt = torch_npu.get_npu_format(weight)
                fmt_id = fmt.value if hasattr(fmt, "value") else int(fmt)
                if tuple(weight.shape) != shape or fmt_id != 29 or weight._base is not None:
                    raise RuntimeError(f"{name} must be an owning NZ [out, in] tensor")

            generator.manual_seed(SEED + 10000 + rank)
            conv = torch.empty(3 * projection, 1, CONV_KERNEL).uniform_(
                -1 / math.sqrt(CONV_KERNEL), 1 / math.sqrt(CONV_KERNEL), generator=generator)
            # KimiShortConvolution.build_conv_weight -> _mega_conv_weight.
            conv = conv.to(device, torch.bfloat16).squeeze(1).transpose(0, 1).contiguous()
            conv = conv.view(CONV_KERNEL, 3, HEADS, DIM).permute(1, 2, 0, 3).contiguous()
            self.register_buffer("conv_weight", conv)
            a_log = torch.empty(HEADS).uniform_(1, 16, generator=generator).log()
            self.register_buffer("a_log", a_log.to(device))
            self.register_buffer("dt_bias", torch.zeros(HEADS, DIM, device=device))
            self.register_buffer("norm_weight", torch.ones(DIM, device=device))
            self.register_buffer("conv_ids", torch.arange(1, batch + 1, dtype=torch.int32, device=device))
            # Conv block 0 is reserved; recurrent/replay records have no null row.
            self.register_buffer("conv_state", torch.zeros(
                batch + 1, CONV_KERNEL - 1 + VERIFY - 1, 3 * projection,
                dtype=torch.bfloat16, device=device))
            self.register_buffer("recurrent_state", torch.zeros(
                batch, HEADS, DIM, DIM, dtype=torch.float32, device=device))
            for name, dtype in (("replay_u", torch.float16), ("replay_k", torch.float16),
                                ("replay_decay", torch.float32)):
                self.register_buffer(name, torch.zeros(batch, VERIFY, HEADS, DIM,
                                                      dtype=dtype, device=device))

        def forward(self, hidden_states, conv_count, replay_count):
            # Inlined native npugraph_ex/eager branch of _decode_mega_kda.
            replay_count = replay_count.to(dtype=torch.int32).contiguous()
            replay_count.record_stream(self.commit_stream)
            self.ready.record()
            with torch.npu.stream(self.commit_stream):
                self.ready.wait()
                commit_recurrent_kda_replayssm(
                    self.recurrent_state, self.replay_u, self.replay_k,
                    self.replay_decay, replay_count,
                )
                self.committed.record()

            # all_gather_first_dim: rank-order request shards, then [B,S,H].
            # The merged public ABI binds hidden storage; AG writes this same root.
            dist.all_gather_into_tensor(self.gathered, hidden_states.contiguous(), group=ag_group)
            hidden_states = self.gathered
            self.committed.wait()
            output = self.operator(
                hidden_states,
                self.qkv_weight,
                self.decay_a_weight,
                self.decay_b_weight,
                self.beta_weight,
                self.gate_weight,
                self.norm_weight,
                self.output_weight,
                self.conv_weight,
                self.conv_state,
                self.recurrent_state,
                self.replay_u,
                self.replay_k,
                self.replay_decay,
                self.conv_ids,
                conv_count,
                self.a_log,
                self.dt_bias,  # already [HEADS,DIM]; preserve the bound Python object
                DIM**-0.5,
                float(GATE_LOWER_BOUND),
                float(RMS_EPS),
                **({"group": rs_group} if self.fused else {}),
            )
            if self.fused:
                return output.view(batch * VERIFY // TP, HIDDEN)  # already RS; no second collective
            # reduce_scatter_first_dim: sum head-shard partial projections.
            output = output.view(-1, hidden_states.shape[-1])
            dist.reduce_scatter_tensor(self.local_output, output.contiguous(), group=rs_group)
            return self.local_output

    with torch.inference_mode():
        layers = {"native": KDAProbe(False).eval(), "mc2": KDAProbe(True).eval()}
        generator = torch.Generator(device="cpu").manual_seed(SEED + 20000 + rank)
        hidden = torch.randn(batch // TP, VERIFY, HIDDEN, generator=generator)
        hidden = hidden * torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + RMS_EPS)
        hidden = hidden.to(device, torch.bfloat16)
        conv_count = torch.full((batch,), VERIFY, dtype=torch.int32, device=device)
        replay_count = torch.zeros(batch, dtype=torch.int32, device=device)
        state_names = ("conv_state", "recurrent_state", "replay_u", "replay_k", "replay_decay")

        # Materialize AG and a whole CCU-MS RS before constructing MC2 resources.
        gathered = hidden.new_empty(batch, VERIFY, HIDDEN)
        dist.all_gather_into_tensor(gathered, hidden, group=ag_group)
        scattered = hidden.new_empty(*hidden.shape)
        dist.reduce_scatter_tensor(scattered, gathered, group=rs_group)
        torch.npu.synchronize()
        del gathered, scattered
        outputs = {}
        for name, layer in layers.items():
            outputs[name] = layer(hidden, conv_count, replay_count)
            torch.npu.synchronize()  # eager binding must precede graph capture

        runs = dict(layers)
        if args.mode == "npugraph_ex":
            import torchair as tng
            import torchair.ge_concrete_graph.ge_converter.experimental.patch_for_hcom_allreduce  # noqa: F401
            tng.patch_for_hcom()
            torch._dynamo.config.inline_inbuilt_nn_modules = False
            runs = {name: torch.compile(layer, dynamic=False, fullgraph=True, backend="npugraph_ex",
                                       options={"frozen_parameter": True, "static_kernel_compile": True})
                    for name, layer in layers.items()}
            for name, run in runs.items():
                outputs[name] = run(hidden, conv_count, replay_count)
                torch.npu.synchronize()

        def reset_all():
            for layer in layers.values():
                for name in state_names:
                    getattr(layer, name).zero_()
            conv_count.fill_(VERIFY)
            replay_count.zero_()
            torch.npu.synchronize()

        def expected_commit(layer):
            state = layer.recurrent_state.cpu().clone()
            # Original Commit reference, vectorized only across independent B/N.
            for token in range(int(replay_count[0].item())):
                state = state * layer.replay_decay[:, token].cpu().unsqueeze(-2) + \
                    layer.replay_u[:, token].cpu().float().unsqueeze(-1) * \
                    layer.replay_k[:, token].cpu().float().unsqueeze(-2)
            return state

        def validate(active, label):
            reset_all()
            for step in range(args.check_rounds):
                committed = {name: expected_commit(layer) for name, layer in layers.items()}
                # Three poison/replay checks cover the reused returned output.
                if step < 3:
                    for output in outputs.values():
                        output.fill_(float("nan"))
                actual = {}
                for name, run in active.items():
                    actual[name] = run(hidden, conv_count, replay_count).clone()
                    torch.npu.synchronize()
                for name, value in actual.items():
                    if tuple(value.shape) != (64, HIDDEN) or value.dtype != torch.bfloat16:
                        raise RuntimeError(f"{label}/{name}: wrong output shape/dtype")
                    if not bool(torch.isfinite(value).all()) or not bool(value.abs().max() > 0):
                        raise RuntimeError(f"{label}/{name}: invalid/zero output after poison")
                    torch.testing.assert_close(layers[name].recurrent_state.cpu(), committed[name], rtol=1e-6, atol=1e-6)
                    if torch.count_nonzero(layers[name].conv_state[0]).item() != 0:
                        raise RuntimeError("reserved Conv row 0 changed")
                torch.testing.assert_close(actual["mc2"].cpu(), actual["native"].cpu(), rtol=.005, atol=.005)
                for state_name in state_names:
                    torch.testing.assert_close(getattr(layers["mc2"], state_name).cpu(),
                                               getattr(layers["native"], state_name).cpu(), rtol=.005, atol=.005)
                conv_count.fill_(args.accepted_tokens)
                replay_count.fill_(args.accepted_tokens)
            dist.barrier()
            if rank == 0:
                print(json.dumps({"stage": "validation", "mode": label, "rounds": args.check_rounds,
                                  "native_reference_output_and_states": "passed", "Commit_CPU_and_Verify_readonly": "passed",
                                  "three_output_NaN_replays": "passed", "independent_KDA_CPU_golden": False}), flush=True)

        validate(layers, "eager")
        if args.mode != "eager":
            validate(runs, args.mode)
        captures = dict(torch._dynamo.utils.counters["stats"])

        def smoke(layer, output):
            for tensor in (output, *(getattr(layer, name) for name in state_names)):
                if not bool(torch.isfinite(tensor).all()):
                    raise RuntimeError("nonfinite output/state after timed evolution")
            if not bool(output.abs().max() > 0) or not bool(layer.recurrent_state.abs().max() > 0):
                raise RuntimeError("zero output/checkpoint after nonzero Commit prefix")

        results = {}
        for name, run in runs.items():
            # Identical initial state per path, then continuous state evolution.
            reset_all()
            output = run(hidden, conv_count, replay_count)  # first Verify, commit=0
            torch.npu.synchronize()
            conv_count.fill_(args.accepted_tokens)
            replay_count.fill_(args.accepted_tokens)
            for _ in range(args.warmup):
                output = run(hidden, conv_count, replay_count)
            torch.npu.synchronize()
            smoke(layers[name], output)
            samples = []
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            for _ in range(args.repeats):
                dist.barrier()
                torch.npu.synchronize()
                wall_start = time.perf_counter()
                start.record()
                for _ in range(args.iterations):
                    output = run(hidden, conv_count, replay_count)
                end.record()
                torch.npu.synchronize()
                samples.append([start.elapsed_time(end) / args.iterations,
                                (time.perf_counter() - wall_start) * 1000 / args.iterations])
            smoke(layers[name], output)
            measurements = torch.tensor(samples, dtype=torch.float32, device=device)
            dist.all_reduce(measurements, op=dist.ReduceOp.MAX)
            values = measurements.cpu().tolist()
            results[name] = {"max_rank_event_ms_samples": [row[0] for row in values],
                             "max_rank_wall_ms_samples": [row[1] for row in values],
                             "max_rank_event_ms_median": statistics.median(row[0] for row in values),
                             "max_rank_wall_ms_median": statistics.median(row[1] for row in values)}
        if args.mode != "eager" and dict(torch._dynamo.utils.counters["stats"]) != captures:
            raise RuntimeError("Dynamo recaptured during diagnostics/timing; reject these measurements")
        torch.npu.synchronize()
        runtime = json.loads(report.read_text())
        if runtime["counts"].get("backend_compile", 0) != 0 or runtime.get("events_dropped", 0) != 0:
            raise RuntimeError("unexpected backend compile or incomplete Native runtime report")
        result = {"stage": "result", "rank": rank, "identity": identity, "package": package,
                  "mode": args.mode, "batch_global": batch, "batch_per_rank": batch // TP,
                  "local_heads": HEADS, "scope": "Commit + AG + KDA ReplaySSM + RS",
                  "baseline": "original KDA plus whole CCU-MS RS (group_type=5); original AIV RS=3 is not tested",
                  "iterations": args.iterations, "repeats": args.repeats, "warmup": args.warmup,
                  "results": results, "native_runtime": runtime,
                  "validation": "all-rank native-reference states/output, CPU Commit, 3 poisoned outputs, finite checks",
                  "independent_KDA_CPU_golden": False, "actual_engine_and_hardware_Task_audit": "not performed",
                  "timing_kind": "max-rank per-block average then median; includes host/graph gaps; not kernel Task duration"}
        with (args.output_dir / f"result-rank{rank}.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
        if rank == 0:
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        # Retire graph users before closing MC2 resources and communicators.
        del run
        runs.clear()
        torch._dynamo.reset()
        gc.collect()
        torch.npu.synchronize()
        from ops.mega_recurrent_kda_replayssm_mc2 import clear_mega_recurrent_kda_replayssm_mc2_cache
        clear_mega_recurrent_kda_replayssm_mc2_cache(rs_group)
    dist.destroy_process_group(rs_group)
    dist.destroy_process_group(ag_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main(parse_args())
