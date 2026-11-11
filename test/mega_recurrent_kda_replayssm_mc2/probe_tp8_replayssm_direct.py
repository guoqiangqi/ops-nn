# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Standalone eight-card TP8 ReplaySSM / MC2 fragment probe.

    python probe_kda_tp8_replayssm_mc2_simple.py --mode eager
    python probe_kda_tp8_replayssm_mc2_simple.py --mode npugraph_ex

Plain Python starts eight torchrun workers; an existing eight-rank torchrun
launch is also supported. Uses the installed ops package. No scheduler,
repository, source SHA, package receipt, version or machine identity checks.

Fixed MC2 geometry: per-rank B8, gathered B64, S8, N12, D128, H7168.
Compares Commit + AG + pure ReplaySSM + whole CCU-MS RS against
Commit + AG + MC2 (which already includes RS). Checks output/state agreement,
CPU Commit and poisoned output replay before timing. The checks do not form
an independent CPU oracle for the complete KDA arithmetic.
Timing includes the entire fragment and host/graph submission gaps;
it is not standalone kernel TaskDuration.
The measurement protocol uses five blocks, each with ten warmup calls followed
by ten timed calls. Average each rank's timed calls, take the slowest rank in
each block, then the median of the five blocks. Other counts are diagnostic.
These event intervals are fragment diagnostics. Operator performance acceptance
requires msprof device Task spans for Mega compute plus complete ReduceScatter.

Prepare your normal CANN/Python environment and install the full operator
package before running. MC2 itself needs its packaged communication libraries
and tuner; their own loader checks are not modified by this script.
"""

import argparse
from datetime import timedelta
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

TP = 8
HIDDEN = 7168
TOTAL_HEADS = 96
HEADS = TOTAL_HEADS // TP
DIM = 128
CONV_KERNEL = 4
GATE_LOWER_BOUND = -5.0
RMS_EPS = 1e-5
VERIFY = 8
SEED = 20261030


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-size", type=int, default=64,
                        help="total batch after AG; fixed 64 (8 requests per rank)")
    parser.add_argument("--mode", choices=("eager", "npugraph_ex"), default="npugraph_ex")
    parser.add_argument("--accepted-tokens", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10, help="warmup calls in EACH block (acceptance: 10)")
    parser.add_argument("--iterations", type=int, default=10, help="timed calls per block (acceptance: 10)")
    parser.add_argument("--repeats", type=int, default=5, help="measurement blocks (acceptance: 5)")
    parser.add_argument("--check-rounds", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("probe-kda-results"))
    args = parser.parse_args()
    if args.batch_size != 64:
        parser.error("this MC2 shape uses --batch-size 64, i.e. 8 per rank")
    if not 1 <= args.accepted_tokens <= VERIFY:
        parser.error("--accepted-tokens must be 1..8")
    if args.warmup < 3 or min(args.iterations, args.repeats) < 1 or args.check_rounds < 3:
        parser.error("warmup/check-rounds must be >=3; iterations/repeats must be >=1")
    return args


def prepare_environment():
    # These are the public MC2 runtime requirements, set before importing torch
    # or constructing HCCL groups. No package resources are read or hashed here.
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    os.environ.setdefault("CANNBOTDSL_NATIVE_BINARY_MODE", "require")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ["HCCL_OP_EXPANSION_MODE"] = "CCU_MS"
    os.environ["HCCL_USE_NEW_SELECTOR"] = "1"
    if "HCCL_TUNER_PLUGIN" not in os.environ:
        spec = importlib.util.find_spec("ops")
        if spec is not None and spec.submodule_search_locations:
            root = Path(next(iter(spec.submodule_search_locations))).resolve()
            os.environ["HCCL_TUNER_PLUGIN"] = str(root / "_mc2" / "libmc2_ccu_ms_tuner.so")


def main(args):
    import torch
    import torch.distributed as dist
    import torch_npu
    from ops.commit_recurrent_kda_replayssm import commit_recurrent_kda_replayssm
    from ops.mega_recurrent_kda_replayssm import mega_recurrent_kda_replayssm
    from ops.mega_recurrent_kda_replayssm_mc2 import mega_recurrent_kda_replayssm_mc2

    if int(os.environ.get("WORLD_SIZE", "0")) != TP:
        raise RuntimeError("this probe requires eight torchrun ranks on one host")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    main_stream = torch.npu.Stream()
    torch.npu.set_stream_limit(main_stream, cube_num=32, vector_num=64)
    torch.npu.set_stream(main_stream)
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {"hccl_buffer_size": 200, "hccl_op_expansion_mode": 2}
    dist.init_process_group("hccl", timeout=timedelta(minutes=10), pg_options=options)
    rank = dist.get_rank()
    batch = args.batch_size
    projection = HEADS * DIM
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def make_group():
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = {"hccl_buffer_size": 200, "hccl_op_expansion_mode": 5}
        return dist.new_group(list(range(TP)), pg_options=options)

    ag_group = make_group()
    rs_group = ag_group  # one caller-owned CCU-MS communicator for AG and RS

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
        dist.reduce_scatter_tensor(scattered.view(-1, HIDDEN), gathered.view(-1, HIDDEN), group=rs_group)
        torch.npu.synchronize()
        del gathered, scattered
        outputs = {}
        for name, layer in layers.items():
            outputs[name] = layer(hidden, conv_count, replay_count)
            torch.npu.synchronize()  # eager binding must precede graph capture

        runs = dict(layers)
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

        if args.mode != "eager":
            validate(runs, args.mode)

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
            samples = []
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            for _ in range(args.repeats):
                dist.barrier()
                for _ in range(args.warmup):
                    output = run(hidden, conv_count, replay_count)
                torch.npu.synchronize()
                smoke(layers[name], output)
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
        torch.npu.synchronize()
        result = {"stage": "result", "rank": rank,
                  "mode": args.mode, "batch_global": batch, "batch_per_rank": batch // TP,
                  "local_heads": HEADS, "scope": "Commit + AG + KDA ReplaySSM + RS",
                  "baseline": "original KDA plus whole CCU-MS RS (group_type=5); original AIV RS=3 is not tested",
                  "iterations": args.iterations, "repeats": args.repeats, "warmup": args.warmup,
                  "warmup_scope": "each measurement block",
                  "measurement_protocol_matches": (args.warmup, args.iterations, args.repeats) == (10, 10, 5),
                  "performance_acceptance_scope": "diagnostic event interval; operator msprof Task audit required",
                  "timing_protocol": (f"{args.repeats} blocks; each {args.warmup} warmup + {args.iterations} timed calls; "
                                      "per-block max of 8 rank averages, then median"),
                  "results": results,
                  "validation": "all-rank native-reference states/output, CPU Commit, 3 poisoned outputs, finite checks",
                  "independent_KDA_CPU_golden": False, "actual_engine_and_hardware_Task_audit": "not performed",
                  "timing_kind": "max-rank per-block average then median; includes host/graph gaps; not kernel Task duration"}
        with (args.output_dir / f"result-rank{rank}.json").open("w", encoding="utf-8") as stream:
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
    if rs_group is not ag_group:
        dist.destroy_process_group(rs_group)
    dist.destroy_process_group(ag_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    arguments = parse_args()
    prepare_environment()
    if "RANK" not in os.environ:
        # Use the same Python environment as the invoking command.
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nnodes=1", "--nproc-per-node=8", str(Path(__file__).resolve()),
                   *sys.argv[1:]]
        raise SystemExit(subprocess.call(command))
    main(arguments)
