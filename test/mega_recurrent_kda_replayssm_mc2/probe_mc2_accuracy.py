"""Independent CPU math plus native eight-rank RS reference for the installed MC2 operator.

    python probe_mc2_accuracy.py

Auto-starts eight workers. Fixed TP8/per-rank B8/full B64/S8/N12/D128/H7168,
32 AIC/64 AIV and the installed 28-lane provider. No profiler, qrun, repository
path or source-SHA gate. Keep the working post5+mc2 package and normal runtime.
CPU FP32 math preserves BF16/FP16 public boundaries. Its per-rank partial output
is reduced with native HCCL RS, independently of the custom MC2 communication.
Checks each rank's full partial output, final RS shard, Conv/replay states,
checkpoint/unused Conv slot, and three poisoned graph replays against this
reference. Two cases update hidden/counts at the same addresses. Repository
criterion: abs(error) <= 0.005 + 0.005*abs(reference), with no nonfinite values.
This is a fixed-fixture numerical regression, not all-shape/model validation;
CPU self-tests and real eight-card validation are reported separately.
"""
from __future__ import annotations
from types import SimpleNamespace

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

TP, BATCH, SEQ, HEADS, DIM, HIDDEN = 8, 64, 8, 12, 128, 7168
SEED = 20261110
PROBE_REVISION = '20261112-independent-CPU-accuracy'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['both', 'eager', 'npugraph_ex'], default='both')
    p.add_argument('--cases', type=int, choices=[1, 2], default=2)
    p.add_argument('--replays', type=int, default=3)
    p.add_argument('--hccl-buffer-mb', type=int, default=16)
    p.add_argument('--output-dir', type=Path, default=Path('mc2-accuracy-results'))
    p.add_argument('--cpu-self-test', action='store_true')
    args = p.parse_args()
    if min(args.replays, args.hccl_buffer_mb) < 1:
        p.error('replays and hccl-buffer-mb must be positive')
    return args


def environment():
    os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
    os.environ.setdefault('CANNBOTDSL_NATIVE_BINARY_MODE', 'require')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('MKL_NUM_THREADS', '2')
    os.environ['HCCL_OP_EXPANSION_MODE'] = 'CCU_MS'
    os.environ['HCCL_USE_NEW_SELECTOR'] = '1'
    # Use the tuner belonging to the same installed package as the MC2 operator.
    # An inherited task-local WHOLE_MS plugin must not override that package.
    spec = importlib.util.find_spec('ops')
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError('The MC2 operator package ops is not installed in this Python environment')
    root = Path(next(iter(spec.submodule_search_locations))).resolve()
    tuner = root / '_mc2/libmc2_ccu_ms_tuner.so'
    previous = os.environ.get('HCCL_TUNER_PLUGIN')
    os.environ['HCCL_TUNER_PLUGIN'] = str(tuner)
    if 'RANK' not in os.environ:
        # These labels describe bytes present in the selected library; they do
        # not claim that a symbol loaded successfully or hardware validation ran.
        policy = 'unknown'
        if tuner.is_file():
            binary = tuner.read_bytes()
            if b'MC2_MS_SELECT' in binary:
                policy = 'MC2_MS_log_marker'
            elif b'WHOLE_MS_SELECT' in binary:
                policy = 'WHOLE_MS_log_marker'
        print(json.dumps({'stage': 'tuner_selection', 'ops_package': str(root),
                          'inherited_HCCL_TUNER_PLUGIN': previous,
                          'selected_HCCL_TUNER_PLUGIN': str(tuner),
                          'library_log_marker': policy}, ensure_ascii=False), flush=True)


def main(args):
    import torch
    import torch.distributed as dist
    import torch_npu
    mc2_module = __import__('ops.mega_recurrent_kda_replayssm_mc2', fromlist=['_group_binding'])
    from ops.mega_recurrent_kda_replayssm_mc2 import (
        mega_recurrent_kda_replayssm_mc2, clear_mega_recurrent_kda_replayssm_mc2_cache)

    if int(os.environ.get('WORLD_SIZE', '0')) != TP:
        raise RuntimeError('Run eight ranks on one host')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(local_rank)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)
    device = torch.device(f'npu:{local_rank}')
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=32, vector_num=64)
    torch.npu.set_stream(stream)
    dist.init_process_group('gloo', timeout=timedelta(minutes=10))
    rank = dist.get_rank()
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {'hccl_buffer_size': args.hccl_buffer_mb, 'hccl_op_expansion_mode': 5}
    group = dist.new_group(list(range(TP)), backend='hccl', pg_options=options)
    import uuid
    token = [uuid.uuid4().hex[:12] if rank == 0 else None]
    dist.broadcast_object_list(token, src=0)
    args.output_dir = args.output_dir / ('accuracy_run_' + token[0])
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    if rank == 0:
        print(json.dumps({'stage': 'configuration', 'probe_revision': PROBE_REVISION,
                          'control_backend': 'gloo', 'HCCL_business_groups': 1,
                          'hccl_buffer_mb': args.hccl_buffer_mb,
                          'warmup_RS_input_bytes': BATCH * SEQ * HIDDEN * 2}), flush=True)

    cpu_weights = {}

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            projection = HEADS * DIM
            generator = torch.Generator(device='cpu')
            for i, (name, shape) in enumerate([
                ('qkv', (3 * projection, HIDDEN)), ('fa', (DIM, HIDDEN)),
                ('fb', (projection, DIM)), ('beta', (HEADS, HIDDEN)),
                ('gate', (projection, HIDDEN)), ('oproj', (HIDDEN, projection)),
            ]):
                generator.manual_seed(SEED + i + (0 if name == 'fa' else rank * 100))
                weight = torch.randn(shape, generator=generator) / math.sqrt(shape[1])
                cpu_weights[name] = weight.to(torch.bfloat16)
                weight = torch_npu.npu_format_cast(cpu_weights[name].to(device), 29)
                self.register_buffer(name, weight)
                torch._dynamo.mark_static_address(weight)
            generator.manual_seed(SEED + 10000 + rank)
            conv = torch.empty(3 * projection, 4).uniform_(-.5, .5, generator=generator)
            conv = conv.to(device, torch.bfloat16).transpose(0, 1).contiguous()
            self.register_buffer('conv_weight', conv.view(4, 3, HEADS, DIM).permute(1, 2, 0, 3).contiguous())
            self.register_buffer('norm', torch.ones(DIM, device=device))
            self.register_buffer('a_log', torch.empty(HEADS).uniform_(1, 16, generator=generator).log().to(device))
            self.register_buffer('dt_bias', torch.zeros(HEADS, DIM, device=device))
            self.register_buffer('indices', torch.arange(1, BATCH + 1, dtype=torch.int32, device=device))
            self.register_buffer('conv_state', (torch.randn(BATCH + 1, 10, 3 * projection, generator=generator) * .01).to(device, torch.bfloat16))
            self.conv_state[0].zero_()
            self.register_buffer('state', (torch.randn(BATCH, HEADS, DIM, DIM, generator=generator) * .01).to(device))
            for name, dtype in [('u', torch.float16), ('k', torch.float16), ('decay', torch.float32)]:
                self.register_buffer(name, torch.zeros(BATCH, SEQ, HEADS, DIM, device=device, dtype=dtype))
            for name in ['conv_weight', 'norm', 'a_log', 'dt_bias']:
                torch._dynamo.mark_static_address(getattr(self, name))

        def forward(self, hidden, counts):
            return self.call_with_state(hidden, counts, (self.conv_state, self.u, self.k, self.decay))

        def call_with_state(self, hidden, counts, state):
            return mega_recurrent_kda_replayssm_mc2(
                hidden, self.qkv, self.fa, self.fb, self.beta, self.gate,
                self.norm, self.oproj, self.conv_weight, state[0],
                self.state, state[1], state[2], state[3], self.indices, counts,
                self.a_log, self.dt_bias, DIM ** -.5, -5., 1e-5, group=group)


    with torch.inference_mode():
        generator = torch.Generator(device='cpu').manual_seed(SEED + 20000)
        hidden_cpu = torch.randn(BATCH, SEQ, HIDDEN, generator=generator)
        hidden_cpu *= torch.rsqrt(hidden_cpu.square().mean(dim=-1, keepdim=True) + 1e-5)
        hidden = hidden_cpu.to(device, torch.bfloat16)
        counts = torch.full((BATCH,), SEQ, dtype=torch.int32, device=device)
        target = hidden.new_empty(BATCH * SEQ // TP, HIDDEN)
        dist.reduce_scatter_tensor(target, hidden.view(-1, HIDDEN), group=group)
        torch.npu.synchronize()
        del target
        layer = Layer().eval()
        state_names = ['conv_state', 'state', 'u', 'k', 'decay']
        initial = {name: getattr(layer, name).cpu().clone() for name in state_names}
        indices_cpu = layer.indices.cpu().clone()
        conv_cpu = layer.conv_weight.cpu().permute(2, 0, 1, 3).contiguous().view(4, -1)
        norm_cpu, a_log_cpu, bias_cpu = (x.cpu().clone() for x in (layer.norm, layer.a_log, layer.dt_bias))
        records = []
        output = layer(hidden, counts)  # eager resource preparation before any capture
        torch.npu.synchronize()
        binding = mc2_module._group_binding((hidden, layer.qkv, layer.fa, layer.fb, layer.beta, layer.gate,
                                            layer.norm, layer.oproj, layer.conv_weight, layer.conv_state,
                                            layer.state, layer.u, layer.k, layer.decay, layer.indices, counts,
                                            layer.a_log, layer.dt_bias, DIM ** -.5, -5., 1e-5), group)
        # Do not silently erase a checkpoint mutation made during preparation.
        if not torch.equal(layer.state.cpu(), initial['state']):
            raise AssertionError('Checkpoint mutated during eager preparation')

        def reset():
            layer.conv_state.copy_(initial['conv_state'])
            for name in ('u', 'k', 'decay'):
                getattr(layer, name).fill_(float('nan'))
            binding.packed_full.fill_(float('nan'))
            output.fill_(float('nan'))
            torch.npu.synchronize()

        def verify(case, phase, expected, reduced_cpu, expected_hidden, expected_counts):
            torch.npu.synchronize()
            fields = {'local_full_before_RS': accuracy_stats(binding.natural_full_output().cpu(), expected.output),
                      'final_RS_shard': accuracy_stats(output.cpu(), reduced_cpu),
                      'conv_state': accuracy_stats(layer.conv_state.cpu(), expected.conv_state),
                      'replay_u': accuracy_stats(layer.u.cpu(), expected.replay_u),
                      'replay_k': accuracy_stats(layer.k.cpu(), expected.replay_k),
                      'replay_decay': accuracy_stats(layer.decay.cpu(), expected.replay_decay)}
            invariants = {
                'output_shape_dtype': tuple(output.shape) == (8, 8, HIDDEN) and output.dtype == torch.bfloat16,
                'checkpoint_exactly_unchanged': torch.equal(layer.state.cpu(), initial['state']),
                'unused_conv_slot_exactly_unchanged': torch.equal(layer.conv_state[0].cpu(), initial['conv_state'][0]),
                'hidden_unchanged': torch.equal(hidden.cpu(), expected_hidden),
                'counts_unchanged': torch.equal(counts.cpu(), expected_counts),
                'indices_unchanged': torch.equal(layer.indices.cpu(), indices_cpu),
            }
            passed = all(x['passed'] for x in fields.values()) and all(invariants.values())
            local = {'rank': rank, 'case': case, 'phase': phase, 'passed': passed,
                     'fields': fields, 'invariants': invariants}
            records.append(local)
            (args.output_dir / f'checks_rank_{rank}.json').write_text(json.dumps(records, indent=2) + '\n')
            gathered = [None] * TP
            dist.all_gather_object(gathered, local)  # CPU Gloo, no extra HCCL group
            if rank == 0:
                all_records.extend(gathered)
                (args.output_dir / 'all_rank_checks.json').write_text(json.dumps(all_records, indent=2) + '\n')
                print(json.dumps({'stage': 'accuracy', 'case': case, 'phase': phase,
                                  'all_8_ranks_passed': all(x['passed'] for x in gathered),
                                  'max_abs_by_field': {name: max((x['fields'][name]['max_abs'] or 0) for x in gathered)
                                                       for name in fields}}, indent=2), flush=True)
            if not all(x['passed'] for x in gathered):
                failed = [(x['rank'], [n for n, v in x['fields'].items() if not v['passed']],
                           [n for n, v in x['invariants'].items() if not v]) for x in gathered if not x['passed']]
                raise AssertionError('Eight-rank accuracy failed: ' + json.dumps(failed))

        all_records = []
        run = layer
        if args.mode in ('both', 'npugraph_ex'):
            import torchair as tng
            import torchair.ge_concrete_graph.ge_converter.experimental.patch_for_hcom_allreduce  # noqa: F401
            tng.patch_for_hcom()
            torch._dynamo.config.inline_inbuilt_nn_modules = False
            run = torch.compile(layer, dynamic=False, fullgraph=True, backend='npugraph_ex',
                                options={'frozen_parameter': True, 'static_kernel_compile': True})
            reset()
            output = run(hidden, counts)
            torch.npu.synchronize()

        for case in range(args.cases):
            if case:
                generator.manual_seed(SEED + 20000 + case * 1000)
                hidden_cpu = torch.randn(BATCH, SEQ, HIDDEN, generator=generator)
                hidden_cpu *= torch.rsqrt(hidden_cpu.square().mean(dim=-1, keepdim=True) + 1e-5)
            hidden_expected = hidden_cpu.to(torch.bfloat16)
            accepted_cpu = (torch.full((BATCH,), SEQ, dtype=torch.int32) if case == 0 else
                            torch.arange(BATCH, dtype=torch.int32).remainder(SEQ + 1))
            hidden.copy_(hidden_expected)
            counts.copy_(accepted_cpu)
            if rank == 0:
                print(json.dumps({'stage': 'CPU_golden_start', 'case': case,
                                  'accepted': 'all_S' if case == 0 else 'mixed_0_to_S'}), flush=True)
            cpu_args = [hidden_expected, cpu_weights['qkv'], cpu_weights['fa'], cpu_weights['fb'],
                        cpu_weights['beta'], cpu_weights['gate'], norm_cpu, cpu_weights['oproj'],
                        conv_cpu, initial['conv_state'], initial['state'], initial['u'], initial['k'],
                        initial['decay'], indices_cpu, accepted_cpu, a_log_cpu, bias_cpu]
            expected = _run_replay_cpu_golden(cpu_args)
            # Native HCCL reduces the independent CPU partials; no MC2 output
            # is used to form this reference, and only one business group exists.
            golden_device = expected.output.to(device).view(-1, HIDDEN)
            reference_device = hidden.new_empty(BATCH * SEQ // TP, HIDDEN)
            dist.reduce_scatter_tensor(reference_device, golden_device, group=group)
            torch.npu.synchronize()
            reduced_cpu = reference_device.cpu().view(8, 8, HIDDEN).clone()
            del golden_device, reference_device
            if rank == 0:
                print(json.dumps({'stage': 'CPU_golden_and_native_RS_ready', 'case': case}), flush=True)
            if args.mode in ('both', 'eager'):
                reset()
                output = layer(hidden, counts)
                verify(case, 'eager', expected, reduced_cpu, hidden_expected, accepted_cpu)
            if args.mode in ('both', 'npugraph_ex'):
                for repeat in range(args.replays):
                    reset()
                    output = run(hidden, counts)
                    verify(case, f'npugraph_ex_poison_replay_{repeat + 1}', expected, reduced_cpu,
                           hidden_expected, accepted_cpu)
            del expected, cpu_args, reduced_cpu

        if rank == 0:
            summary = {'all_8_ranks_passed': True, 'independent_CPU_math_reference': True,
                       'RS_reference': 'native HCCL RS of independent CPU per-rank partials',
                       'math_reference_precision': 'FP32 CPU with public BF16/FP16 rounding boundaries',
                       'shape': 'TP8/per-rank B8/full B64/S8/N12/D128/H7168; 32 AIC/64 AIV; 28 lanes',
                       'rtol': .005, 'atol': .005, 'nonfinite_allowed': False,
                       'mode': args.mode, 'cases': args.cases, 'poisoned_graph_replays_per_case': args.replays,
                       'rank_checks': len(all_records), 'fields_per_check': 6,
                       'scope': 'fixed fixture, not all shapes or an end-to-end model',
                       'output_dir': str(args.output_dir)}
            (args.output_dir / 'accuracy_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
            print(json.dumps(summary, indent=2), flush=True)
        dist.barrier()
        del run
        torch._dynamo.reset()
        gc.collect()
        torch.npu.synchronize()
        clear_mega_recurrent_kda_replayssm_mc2_cache(group)
    dist.destroy_process_group(group)
    dist.destroy_process_group()


CONV_KERNEL_SIZE = 4

def _linear_reference(value: torch.Tensor, weight: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
    import torch
    result = torch.matmul(value.float(), weight.float().transpose(-1, -2))
    return result.to(output_dtype)

def _run_model_native_causal_conv1d_silu(raw_qkv: torch.Tensor, conv1d_weight: torch.Tensor, conv_state: torch.Tensor, conv_state_indices: torch.Tensor, conv_num_accepted_tokens: torch.Tensor) -> torch.Tensor:
    """Run pooled K=4 Conv with the raw-FP32/BF16-history boundary.

    This standalone fixture uses positive unique cache indices. All proposal
    tokens are evaluated; accepted counts select the three history rows.
    """
    import torch
    if raw_qkv.ndim != 3:
        raise ValueError('raw_qkv must be [B,S,3*P]')
    batch_size, seq_len, channels = map(int, raw_qkv.shape)
    if tuple(conv1d_weight.shape) != (CONV_KERNEL_SIZE, channels):
        raise ValueError('conv1d_weight must be [4,3*P]')
    if conv_state.ndim != 3 or int(conv_state.shape[2]) != channels:
        raise ValueError('conv_state must be [pool,state_length,3*P]')
    if int(conv_state.shape[1]) < seq_len + CONV_KERNEL_SIZE - 2:
        raise ValueError('conv_state state_length must be at least S+2')
    if tuple(conv_state_indices.shape) != (batch_size,):
        raise ValueError('conv_state_indices must be [B]')
    if tuple(conv_num_accepted_tokens.shape) != (batch_size,):
        raise ValueError('conv_num_accepted_tokens must be [B]')
    result = torch.zeros_like(raw_qkv, dtype=torch.bfloat16)
    original_state = conv_state.clone()
    filter_fp32 = conv1d_weight.float()
    for batch_index in range(batch_size):
        cache_index = int(conv_state_indices[batch_index])
        if cache_index <= 0:
            raise ValueError('This reference fixture requires positive Conv slot indices')
        accepted = int(conv_num_accepted_tokens[batch_index])
        offset = max(accepted - 1, 0)
        history_stop = offset + CONV_KERNEL_SIZE - 1
        history = original_state[cache_index, offset:history_stop].float().clone()
        if int(history.shape[0]) != CONV_KERNEL_SIZE - 1:
            raise ValueError('accepted Conv history exceeds state_length')
        for token in range(seq_len):
            current = raw_qkv[batch_index, token].float()
            window = torch.cat((history, current.unsqueeze(0)), dim=0)
            products = window * filter_fp32
            convolved = products[0] + products[1] + (products[2] + products[3])
            result[batch_index, token] = torch.nn.functional.silu(convolved).to(torch.bfloat16)
            history = torch.cat((history[1:], current.to(torch.bfloat16).float().unsqueeze(0)), dim=0)
        selected = original_state[cache_index, offset:history_stop]
        conv_state[cache_index, :2].copy_(selected[1:])
        proposal_stop = 2 + seq_len
        conv_state[cache_index, 2:proposal_stop].copy_(raw_qkv[batch_index])
    return result

def _run_replay_cpu_golden(arguments, *, snapshots=False, scale=128 ** (-0.5), lower_bound=-5.0, rms_norm_eps=1e-05):
    """Evaluate FP32 recurrence and format records at the public dtype boundaries."""
    import torch
    hidden, qkv_w, fa_w, fb_w, beta_w, gate_w, norm_w, output_w, conv_w = arguments[:9]
    batch, sequence, _ = hidden.shape
    heads = int(beta_w.shape[0])
    conv_state = arguments[9].clone()
    raw_qkv = _linear_reference(hidden, qkv_w, torch.float32)
    convolved = _run_model_native_causal_conv1d_silu(raw_qkv, conv_w, conv_state, arguments[14], arguments[15]).view(batch, sequence, 3, heads, 128)
    query, key, value = (convolved[:, :, index].float() for index in range(3))
    query *= torch.rsqrt(query.square().sum(-1, keepdim=True) + 1e-06)
    key *= torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-06)
    raw_decay = _linear_reference(_linear_reference(hidden, fa_w, torch.bfloat16), fb_w, torch.bfloat16).view(batch, sequence, heads, 128)
    decay = torch.exp(lower_bound * torch.sigmoid(torch.exp(arguments[16]).view(1, 1, heads, 1) * (raw_decay.float() + arguments[17].view(1, 1, heads, 128))))
    beta = torch.sigmoid(_linear_reference(hidden, beta_w, torch.bfloat16).float())
    gate = _linear_reference(hidden, gate_w, torch.bfloat16).view(batch, sequence, heads, 128)
    current = arguments[10].clone()
    replay_u = torch.empty(batch, sequence, heads, 128, dtype=torch.float16)
    recurrent = torch.empty(batch, sequence, heads, 128)
    states = []
    for token in range(sequence):
        current *= decay[:, token].unsqueeze(-2)
        delta = (value[:, token] - (current * key[:, token].unsqueeze(-2)).sum(-1)) * beta[:, token].unsqueeze(-1)
        replay_u[:, token] = delta.to(torch.float16)
        current += delta.unsqueeze(-1) * key[:, token].unsqueeze(-2)
        recurrent[:, token] = (current * query[:, token].unsqueeze(-2)).sum(-1) * scale
        if snapshots:
            states.append(current.clone())
    normalized = recurrent * torch.rsqrt(recurrent.square().mean(-1, keepdim=True) + rms_norm_eps) * norm_w.float()
    gated = (normalized * torch.sigmoid(gate.float())).to(torch.bfloat16)
    output = _linear_reference(gated.flatten(2), output_w, torch.bfloat16)
    return SimpleNamespace(output=output, conv_state=conv_state, replay_u=replay_u, replay_k=key.to(torch.float16), replay_decay=decay, snapshots=states)


def accuracy_stats(actual, expected):
    import torch
    if tuple(actual.shape) != tuple(expected.shape):
        return {'shape': list(actual.shape), 'expected_shape': list(expected.shape), 'passed': False,
                'max_abs': None, 'reason': 'shape mismatch'}
    a, e = actual.float(), expected.float()
    finite = torch.isfinite(a) & torch.isfinite(e)
    close = torch.isclose(a, e, rtol=.005, atol=.005) & finite
    error = (a - e).abs()
    return {'shape': list(a.shape), 'elements': a.numel(), 'mismatched': int((~close).sum()),
            'nonfinite': int((~finite).sum()), 'max_abs': float(error.max()) if bool(finite.all()) else None,
            'rtol': .005, 'atol': .005, 'passed': bool(close.all())}


def cpu_self_test():
    import torch
    # A manually computable two-token Conv verifies the accepted-history offset,
    # update ranges and an untouched pool slot without involving MC2 or an NPU.
    raw = torch.tensor([[[1.], [2.]]])
    pool = torch.tensor([[[0.], [0.], [0.], [0.]], [[10.], [20.], [30.], [40.]]], dtype=torch.bfloat16)
    output = _run_model_native_causal_conv1d_silu(raw, torch.ones(4, 1), pool,
                                               torch.tensor([1]), torch.tensor([2]))
    torch.testing.assert_close(output.float(), torch.tensor([[[91.], [73.]]]), rtol=0, atol=0)
    torch.testing.assert_close(pool[1].float(), torch.tensor([[30.], [40.], [1.], [2.]]), rtol=0, atol=0)
    assert torch.count_nonzero(pool[0]) == 0
    b, s, h, d = 1, 2, 4, 128
    args = [torch.ones(b, s, h, dtype=torch.bfloat16), torch.zeros(3*d, h, dtype=torch.bfloat16),
            torch.zeros(d, h, dtype=torch.bfloat16), torch.zeros(d, d, dtype=torch.bfloat16),
            torch.zeros(1, h, dtype=torch.bfloat16), torch.zeros(d, h, dtype=torch.bfloat16),
            torch.ones(d), torch.zeros(h, d, dtype=torch.bfloat16), torch.ones(4, 3*d, dtype=torch.bfloat16),
            torch.zeros(2, s+2, 3*d, dtype=torch.bfloat16), torch.zeros(b, 1, d, d),
            torch.zeros(b, s, 1, d, dtype=torch.float16), torch.zeros(b, s, 1, d, dtype=torch.float16),
            torch.zeros(b, s, 1, d), torch.tensor([1]), torch.tensor([s]), torch.zeros(1), torch.zeros(1, d)]
    golden = _run_replay_cpu_golden(args)
    for name in ('output', 'conv_state', 'replay_u', 'replay_k'):
        assert torch.count_nonzero(getattr(golden, name)) == 0
    torch.testing.assert_close(golden.replay_decay, torch.full_like(golden.replay_decay, math.exp(-2.5)))
    assert golden.replay_u.dtype == golden.replay_k.dtype == torch.float16
    assert golden.replay_decay.dtype == torch.float32
    assert golden.output.dtype == torch.bfloat16
    assert accuracy_stats(torch.ones(3), torch.ones(3))['passed']
    assert not accuracy_stats(torch.full((3,), float('nan')), torch.ones(3))['passed']
    assert not accuracy_stats(torch.tensor([1., 1., 2.]), torch.ones(3))['passed']
    assert not accuracy_stats(torch.ones(2), torch.ones(3))['passed']
    print(json.dumps({'CPU_self_test': 'passed', 'tests': ['manual_Conv_history_and_update', 'zero_math_analytic_case',
                                                         'decay_and_dtype_boundaries', 'validator_negative_controls'],
                      'NPU_accessed': False}), flush=True)


if __name__ == '__main__':
    args = parse_args()
    if args.cpu_self_test:
        os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
        cpu_self_test()
    else:
        environment()
        if 'RANK' not in os.environ:
            command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                       '--nproc-per-node=8', str(Path(__file__).resolve()), *sys.argv[1:]]
            raise SystemExit(subprocess.call(command))
        main(args)
