# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Independent CPU precision and parameterized PA/TH contract tests.

Run this file with pytest after enabling the required NPU runtime.
Use -m functional / -m interception; Commit also retains -m companion.
Logs/provenance are collected by the external validation command, not test helpers.
"""
from __future__ import annotations
import fcntl
import hashlib
import json
import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _samples_path import load_sample

@pytest.fixture(scope='session')
def npu_session(request):
    import torch_npu
    if getattr(request.config, '_kda_device0_lock', None) is None:
        path = Path('/var/lock/cannbot-ci/npu-test.lock.device-0')
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open('a')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
            torch.npu.set_device(0)
            torch.npu.init()
            assert torch.npu.is_available()
        except BaseException:
            handle.close()
            raise
        request.config._kda_device0_lock = handle
        request.addfinalizer(lambda: (torch.npu.synchronize(), handle.close()))

@pytest.fixture(autouse=True)
def require_real_npu(request):
    if request.node.get_closest_marker('npu'):
        request.getfixturevalue('npu_session')

NAMES=['hidden_states','qkv_projection_weight','decay_projection_a_weight','decay_projection_b_weight',
 'beta_projection_weight','output_gate_projection_weight','output_norm_weight','output_projection_weight',
 'conv1d_weight','conv_state','checkpoint_state','replay_u','replay_k','replay_decay','state_indices',
 'conv_num_accepted_tokens','A_log','dt_bias']
WEIGHTS=(1,2,3,4,5,7)

def _to_npu(args):
    import torch_npu
    result={}
    for name,value in args.items():
        if not isinstance(value,torch.Tensor):result[name]=value;continue
        if name in ('conv_state','checkpoint_state','replay_u','replay_k','replay_decay'):
            actual=torch.empty_strided(value.shape,value.stride(),dtype=value.dtype,device='npu')
            if value.shape[0]>0:
                span=(value.shape[0]-1)*value.stride(0)+value[0].numel()
                actual.as_strided((span,),(1,)).fill_(43.)
            actual.copy_(value)
        else:actual=value.npu()
        if name in [NAMES[i] for i in WEIGHTS]:actual=torch_npu.npu_format_cast(actual,29)
        result[name]=actual
    return result

def _build_commit_arguments(config=None,device='cpu'):
    c=dict(B=2,N=6,S=9,seed=3,checkpoint_step=3)
    c.update(config or {})
    b,n,s=(c[k] for k in ('B','N','S'));blocks=c.get('blocks',b+2)
    g=torch.Generator().manual_seed(c['seed'])
    def rand(shape,dt=torch.float32,scale=.02):
        if device=='meta':return torch.empty(shape,dtype=dt,device='meta')
        return (torch.randn(shape,generator=g)*scale).to(dt)
    pool=rand((blocks*c['checkpoint_step'],n,128,128),scale=.002)
    cp=pool[::c['checkpoint_step']]
    records=[rand((blocks*step,n,s,128),dt)[::step] for step,dt in
        ((2,torch.float32),(3,torch.float16),(4,torch.float32))]
    records[2].sigmoid_()
    accepted=torch.tensor(c.get('accepted',[0,s][:b] if b<=2 else [i%(s+1) for i in range(b)]),dtype=torch.int32,device=device)
    if accepted.ndim==0:accepted=accepted.expand(b).clone()
    indices=torch.tensor([blocks-1,*range(max(b-1,0))] if b else [],dtype=torch.int32,device=device)
    return dict(checkpoint_state=cp,replay_u=records[0],replay_k=records[1],replay_decay=records[2],
        num_accepted_tokens=accepted,state_indices=indices)

def _make_commit_arguments(config=None,device='cpu'):
    assert device in ('cpu','meta')
    with torch.device(device):return _build_commit_arguments(config,device=device)

def _digest(tensor):
    if tensor.device.type in ('npu','privateuseone'):
        import torch_npu
        if torch_npu.get_npu_format(tensor)==29:tensor=torch_npu.npu_format_cast(tensor,2)
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

@torch.no_grad()
def _commit_reference_impl(checkpoint,u,k,decay,accepted,state_indices,*,fp64=True):
    assert all(t.device.type=='cpu' for t in (checkpoint,u,k,decay,accepted,state_indices)), 'CPU reference must never execute on NPU'
    dtype=torch.float64 if fp64 else torch.float32;result=checkpoint.clone()
    for batch,slot in enumerate(state_indices.tolist()):
        current=checkpoint[slot].to(dtype)
        for token in range(int(accepted[batch])):
            current=current*decay[slot,:,token].to(dtype).unsqueeze(-2)+u[slot,:,token].to(dtype).unsqueeze(-1)*k[slot,:,token].to(dtype).unsqueeze(-2)
        result[slot]=current.to(torch.float32)
    return result

def _commit_reference(*args,**kwargs):
    with torch.device('cpu'):return _commit_reference_impl(*args,**kwargs)

_DESIGN_DEFAULTS = {'category': 'interception', 'mode': 'Verify', 'S': 8, 'layout': 'BSH', 'seed': 3, 'conv_step': 2, 'checkpoint_step': 3, 'expected': 'REJECT_ATOMIC', 'mutation': None, 'scale': 0.08838834764831845, 'lower_bound': -5.0, 'rms_norm_eps': 1e-05, 'exception_types': ['ValueError'], 'validation_layer': 'PUBLIC_OPERATOR'}
_DESIGN_ROWS = [
    {'case_id': 'I-55', 'mode': 'Commit', 'B': 32, 'N': 24, 'cores': 24, 'mutation': 'accepted_oob', 'scale': 0.0883883476483184, 'accepted': '9', 'match': 'num_accepted_tokens values'},
]
DESIGNS = [dict(_DESIGN_DEFAULTS, **row) for row in _DESIGN_ROWS]

def _commit_module():return load_sample('commit_recurrent_kda/commit_recurrent_kda.py')
def _prepare_interception(c):
 value=c.get('accepted',str(c['S']));accepted=[i%(c['S']+1) for i in range(c['B'])] if str(value).startswith('cycle') else json.loads(str(value))
 a=_make_commit_arguments(dict(c,accepted=accepted))
 if c.get('mutation')=='accepted_oob':a['num_accepted_tokens'][0]=c['S']+1
 return a

@pytest.mark.interception
@pytest.mark.parametrize('case',[pytest.param(c,id=c['case_id'],marks=[] if c['validation_layer']=='NATIVE_CORE_GUARD' else [pytest.mark.npu]) for c in DESIGNS])
def test_all_designed_interceptions(case):
 a=_to_npu(_prepare_interception(case))
 watched={k:_digest(_physical_span(a[k]) if k in ('replay_u','replay_k','replay_decay') else a[k]) for k in ('conv_state','checkpoint_state','replay_u','replay_k','replay_decay') if k in a}
 expected=tuple({'TypeError':TypeError,'ValueError':ValueError}[n] for n in case['exception_types'])
 with pytest.raises(expected,match=case['match']):_commit_module().commit_recurrent_kda(**a)
 assert all(_digest(_physical_span(a[k]) if k in ('replay_u','replay_k','replay_decay') else a[k])==h for k,h in watched.items()),'Rejected input modified a state/record buffer'

@pytest.mark.interception
@pytest.mark.parametrize('kind',['u_fp16','record_layout','checkpoint_shape','accepted_shape','accepted_dtype','index_dtype','record_batch'])
def test_commit_metadata_rejections(kind):
 a=_make_commit_arguments(dict(B=2,N=6,S=9,blocks=4),device='meta')
 if kind=='u_fp16':a['replay_u']=a['replay_u'].half()
 elif kind=='record_layout':a['replay_k']=a['replay_k'].transpose(1,2).contiguous()
 elif kind=='checkpoint_shape':a['checkpoint_state']=a['checkpoint_state'][...,:127]
 elif kind=='accepted_shape':a['num_accepted_tokens']=a['num_accepted_tokens'][:1]
 elif kind=='accepted_dtype':a['num_accepted_tokens']=a['num_accepted_tokens'].long()
 elif kind=='index_dtype':a['state_indices']=a['state_indices'].long()
 elif kind=='record_batch':a['replay_k']=a['replay_k'][:1]
 with pytest.raises(ValueError):_commit_module().commit_recurrent_kda_op(**a)

@pytest.mark.interception
@pytest.mark.npu
@pytest.mark.parametrize('kind',['negative','overflow','duplicate','accepted_negative','accepted_overflow'])
def test_commit_control_rejections_are_atomic(kind):
 a=_to_npu(_make_commit_arguments(dict(B=2,N=6,S=9,blocks=4)))
 if kind=='negative':a['state_indices'][0]=-1
 elif kind=='overflow':a['state_indices'][0]=a['checkpoint_state'].shape[0]
 elif kind=='duplicate':a['state_indices'][1]=a['state_indices'][0]
 elif kind=='accepted_negative':a['num_accepted_tokens'][0]=-1
 elif kind=='accepted_overflow':a['num_accepted_tokens'][0]=10
 before=_digest(a['checkpoint_state'])
 with pytest.raises(ValueError):_commit_module().commit_recurrent_kda(**a)
 assert _digest(a['checkpoint_state'])==before

CASES=[
 dict(id='P09',mode='Commit',B=3,N=6,S=9,accepted=[0,4,9],cores=24),
 dict(id='P10',mode='Commit',B=1,N=96,S=37,accepted=[37],cores=28),
]


def _physical_span(t):return t.as_strided(((t.shape[0]-1)*t.stride(0)+t[0].numel(),),(1,))

@pytest.mark.npu
@pytest.mark.functional
@pytest.mark.parametrize('case',CASES,ids=[c['id'] for c in CASES])
def test_typical_functional(case):
 torch.set_num_threads(4)
 cpu=_make_commit_arguments(dict(case,seed=3));a=_to_npu(cpu)
 expected=_commit_reference(cpu['checkpoint_state'],cpu['replay_u'],cpu['replay_k'],cpu['replay_decay'],cpu['num_accepted_tokens'],cpu['state_indices'],fp64=False)
 checkpoint_before=_physical_span(a['checkpoint_state']).cpu().clone()
 watched={k:_digest(_physical_span(v) if k in ('replay_u','replay_k','replay_decay') else v) for k,v in a.items() if isinstance(v,torch.Tensor) and k!='checkpoint_state'}
 m=load_sample('commit_recurrent_kda/commit_recurrent_kda.py')
 torch.npu.synchronize();stream=torch.npu.Stream();torch.npu.set_stream_limit(stream,cube_num=case['cores'],vector_num=2*case['cores'])
 try:
  with torch.npu.stream(stream):m.commit_recurrent_kda(**a)
  stream.synchronize()
 finally:torch.npu.reset_stream_limit(stream)
 torch.testing.assert_close(a['checkpoint_state'].cpu(),expected,atol=1e-6,rtol=1e-6)
 assert torch.isfinite(a['checkpoint_state']).all()
 assert all(_digest(_physical_span(a[k]) if k in ('replay_u','replay_k','replay_decay') else a[k])==h for k,h in watched.items())
 cp=a['checkpoint_state'];after=_physical_span(cp).cpu();payload=cp[0].numel();stride=cp.stride(0)
 selected={int(slot):int(count) for slot,count in zip(cpu['state_indices'],cpu['num_accepted_tokens'])}
 for slot in range(cp.shape[0]):
  if selected.get(slot,0)==0:assert torch.equal(after[slot*stride:slot*stride+payload],checkpoint_before[slot*stride:slot*stride+payload])
  if slot<cp.shape[0]-1:assert torch.equal(after[slot*stride+payload:(slot+1)*stride],checkpoint_before[slot*stride+payload:(slot+1)*stride])
 return

def _call_legacy_commit(module, checkpoint_state, replay_u, replay_k, replay_decay,
                        num_accepted_tokens, core_count=None):
    batch = checkpoint_state.shape[0]
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    if core_count is not None:
        torch.npu.set_stream_limit(stream, cube_num=core_count, vector_num=2*core_count)
    try:
        with torch.npu.stream(stream):
            module.commit_recurrent_kda(
                checkpoint_state, replay_u.permute(0, 2, 1, 3).contiguous().float(),
                replay_k.permute(0, 2, 1, 3).contiguous(),
                replay_decay.permute(0, 2, 1, 3).contiguous(), num_accepted_tokens,
                torch.arange(batch, dtype=torch.int32, device=checkpoint_state.device),
            )
        stream.synchronize()
    finally:
        if core_count is not None:
            torch.npu.reset_stream_limit(stream)

SAMPLE = "commit_recurrent_kda/commit_recurrent_kda.py"

def _module():
    return load_sample(SAMPLE)

def _inputs(
    batch_size: int, *, heads: int = 6, sequence_length: int = 8, accepted: int = 0
):
    state = torch.zeros(batch_size, heads, 128, 128, dtype=torch.float32)
    replay_u = torch.zeros(batch_size, sequence_length, heads, 128, dtype=torch.float16)
    replay_k = torch.zeros_like(replay_u)
    replay_decay = torch.ones(
        batch_size, sequence_length, heads, 128, dtype=torch.float32
    )
    accepted_tokens = torch.full((batch_size,), accepted, dtype=torch.int32)
    return state, replay_u, replay_k, replay_decay, accepted_tokens

def _reference_commit(state, replay_u, replay_k, replay_decay, accepted):
    expected = state.cpu().clone()
    for batch_index in range(state.shape[0]):
        for token in range(int(accepted[batch_index].cpu())):
            expected[batch_index] = expected[batch_index] * replay_decay[
                batch_index, token
            ].cpu().unsqueeze(-2) + replay_u[
                batch_index, token
            ].cpu().float().unsqueeze(-1) * replay_k[
                batch_index, token
            ].cpu().float().unsqueeze(-2)
    return expected

def _run_commit_and_assert(module, tensors, expected, core_count):
    state, replay_u, replay_k, replay_decay, accepted = tensors
    actual = state.npu()
    _call_legacy_commit(module,
        actual,
        replay_u.npu(),
        replay_k.npu(),
        replay_decay.npu(),
        accepted.npu(),
        core_count=core_count,
    )
    torch.npu.synchronize()
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-6)

@pytest.mark.companion
@pytest.mark.npu
@pytest.mark.parametrize(
    "batch_size,heads,sequence_length",
    ((16, 6, 8),),
)
@pytest.mark.parametrize("accepted_count", (1,))
def test_npu_commit_precision_batch_acceptance_and_auto_control(
    batch_size, heads, sequence_length, accepted_count
):
    pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires Ascend NPU")

    module = _module()
    generator = torch.Generator().manual_seed(20260921 + batch_size + accepted_count)
    state = torch.randn(batch_size, heads, 128, 128, generator=generator) * 0.002
    replay_u = (
        torch.randn(batch_size, sequence_length, heads, 128, generator=generator) * 0.02
    ).half()
    replay_k = (
        torch.randn(batch_size, sequence_length, heads, 128, generator=generator) * 0.02
    ).half()
    replay_decay = torch.sigmoid(
        torch.randn(batch_size, sequence_length, heads, 128, generator=generator)
    )
    accepted = torch.full((batch_size,), accepted_count, dtype=torch.int32)
    expected = _reference_commit(state, replay_u, replay_k, replay_decay, accepted)

    actual = state.npu()
    _call_legacy_commit(module,
        actual,
        replay_u.npu(),
        replay_k.npu(),
        replay_decay.npu(),
        accepted.npu(),
    )
    torch.npu.synchronize()
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-6)

@pytest.mark.companion
@pytest.mark.npu
@pytest.mark.parametrize("core_count", (32,))
def test_npu_commit_all_explicit_core_controls(core_count):
    pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires Ascend NPU")
    if int(torch.npu.get_device_properties().cube_core_num) < core_count:
        pytest.skip(f"requires {core_count} AIC cores")

    module = _module()
    state, replay_u, replay_k, replay_decay, accepted = _inputs(16, accepted=1)
    replay_u.fill_(0.25)
    replay_k.fill_(0.125)
    expected = _reference_commit(state, replay_u, replay_k, replay_decay, accepted)
    _run_commit_and_assert(
        module,
        (state, replay_u, replay_k, replay_decay, accepted),
        expected,
        core_count,
    )

@pytest.mark.companion
@pytest.mark.npu
@pytest.mark.parametrize("core_count", (8,))
def test_npu_commit_uses_each_batch_accepted_prefix(core_count):
    pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires Ascend NPU")

    module = _module()
    if int(torch.npu.get_device_properties().cube_core_num) < core_count:
        pytest.skip(f"requires {core_count} AIC cores")

    generator = torch.Generator().manual_seed(20260922)
    state = torch.randn(16, 6, 128, 128, generator=generator) * 0.002
    replay_u = (torch.randn(16, 8, 6, 128, generator=generator) * 0.02).half()
    replay_k = (torch.randn(16, 8, 6, 128, generator=generator) * 0.02).half()
    replay_decay = torch.sigmoid(torch.randn(16, 8, 6, 128, generator=generator))
    accepted = torch.tensor(
        [0, 8, 1, 0, 4, 2, 0, 7, 3, 0, 5, 0, 6, 0, 8, 0],
        dtype=torch.int32,
    )
    expected = _reference_commit(state, replay_u, replay_k, replay_decay, accepted)
    _run_commit_and_assert(
        module,
        (state, replay_u, replay_k, replay_decay, accepted),
        expected,
        core_count,
    )
