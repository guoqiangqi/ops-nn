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
from types import SimpleNamespace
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

HEAD_DIM = 128
CONV_KERNEL_SIZE = 4
QK_RMS_EPSILON = 1e-6

_FP64 = torch.float64
_FP32 = torch.float32
_BF16 = torch.bfloat16

def _fp32_runtime_scalar(value) -> float:
    return float(torch.tensor(float(value), dtype=_FP32).item())

_QK_RMS_EPSILON_FP32 = _fp32_runtime_scalar(QK_RMS_EPSILON)

def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"mega_recurrent_kda cpu_hp peer: {message}")

def _project(value: torch.Tensor, weight: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
    accumulated = torch.matmul(value.to(_FP64), weight.to(_FP64).transpose(-1, -2))
    return accumulated.to(output_dtype)

def _causal_conv1d_silu(
    raw_qkv: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    conv_num_accepted_tokens: torch.Tensor,
):
    if raw_qkv.ndim != 3:
        raise ValueError("mega_recurrent_kda cpu_hp peer: raw_qkv must be [B,S,3*P]")
    batch_size, seq_len, channels = map(int, raw_qkv.shape)
    _require(tuple(conv1d_weight.shape) == (CONV_KERNEL_SIZE, channels), "conv1d_weight must be [4,3*P]")
    _require(conv_state.ndim == 3 and int(conv_state.shape[2]) == channels, "conv_state must be [pool,state_length,3*P]")
    _require(int(conv_state.shape[1]) >= seq_len + CONV_KERNEL_SIZE - 2, "conv_state state_length must be at least S+2")
    _require(tuple(conv_state_indices.shape) == (batch_size,), "conv_state_indices must be [B]")
    _require(tuple(conv_num_accepted_tokens.shape) == (batch_size,), "conv_num_accepted_tokens must be [B]")

    convolved = torch.zeros((batch_size, seq_len, channels), dtype=_BF16)
    conv_state_new = conv_state.clone()
    filter_fp64 = conv1d_weight.to(_FP64)

    for batch_index in range(batch_size):
        cache_index = int(conv_state_indices[batch_index])
        if cache_index == 0:
            continue
        accepted = int(conv_num_accepted_tokens[batch_index])
        offset = max(accepted - 1, 0)
        history_stop = offset + CONV_KERNEL_SIZE - 1
        history = conv_state[cache_index, offset:history_stop].to(_FP64)
        _require(int(history.shape[0]) == CONV_KERNEL_SIZE - 1, "accepted Conv history exceeds state_length")
        for token in range(seq_len):
            current = raw_qkv[batch_index, token].to(_FP64)
            window = torch.cat((history, current.unsqueeze(0)), dim=0)
            taps = window * filter_fp64
            convolved_fp64 = taps[0] + taps[1] + (taps[2] + taps[3])
            convolved[batch_index, token] = (convolved_fp64 * torch.sigmoid(convolved_fp64)).to(_BF16)
            history = torch.cat((history[1:], current.to(_BF16).to(_FP64).unsqueeze(0)), dim=0)
        selected = conv_state[cache_index, offset:history_stop]
        conv_state_new[cache_index, :2].copy_(selected[1:])
        proposal_stop = 2 + seq_len
        conv_state_new[cache_index, 2:proposal_stop].copy_(raw_qkv[batch_index])
    return convolved, conv_state_new

HEAD_DIM=128
CONV_KERNEL_SIZE=4
RMS_EPSILON=1e-6

def _linear(value: torch.Tensor, weight: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
    result = torch.matmul(value.float(), weight.float().transpose(-1, -2))
    return result.to(output_dtype)

def run_causal_conv1d_silu(
    raw_qkv: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    conv_num_accepted_tokens: torch.Tensor,
) -> torch.Tensor:
    if raw_qkv.ndim != 3:
        raise ValueError("raw_qkv must be [B,S,3*P]")
    batch_size, seq_len, channels = map(int, raw_qkv.shape)
    if tuple(conv1d_weight.shape) != (CONV_KERNEL_SIZE, channels):
        raise ValueError("conv1d_weight must be [4,3*P]")
    if conv_state.ndim != 3 or int(conv_state.shape[2]) != channels:
        raise ValueError("conv_state must be [pool,state_length,3*P]")
    if int(conv_state.shape[1]) < seq_len + CONV_KERNEL_SIZE - 2:
        raise ValueError("conv_state state_length must be at least S+2")
    if tuple(conv_state_indices.shape) != (batch_size,):
        raise ValueError("conv_state_indices must be [B]")
    if tuple(conv_num_accepted_tokens.shape) != (batch_size,):
        raise ValueError("conv_num_accepted_tokens must be [B]")

    result = torch.zeros_like(raw_qkv, dtype=torch.bfloat16)
    original_state = conv_state.clone()
    filter_fp32 = conv1d_weight.float()
    for batch_index in range(batch_size):
        cache_index = int(conv_state_indices[batch_index])
        if cache_index == 0:
            continue
        accepted = int(conv_num_accepted_tokens[batch_index])
        offset = max(accepted - 1, 0)
        history_stop = offset + CONV_KERNEL_SIZE - 1
        history = original_state[cache_index, offset:history_stop].float().clone()
        if int(history.shape[0]) != CONV_KERNEL_SIZE - 1:
            raise ValueError("accepted Conv history exceeds state_length")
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

@torch.no_grad()
def _dense_baseline_fp32(hidden_states,qkv_projection_weight,decay_projection_a_weight,decay_projection_b_weight,
                  beta_projection_weight,output_gate_projection_weight,output_norm_weight,output_projection_weight,
                  conv1d_weight,conv_state,recurrent_state,replay_u,replay_k,replay_decay,
                  conv_state_indices,conv_num_accepted_tokens,A_log,dt_bias,
                  scale=128**-0.5,lower_bound=-5.0,rms_norm_eps=1e-5,**kwargs):
    t=(hidden_states,qkv_projection_weight,decay_projection_a_weight,decay_projection_b_weight,
       beta_projection_weight,output_gate_projection_weight,output_norm_weight,output_projection_weight,
       conv1d_weight,conv_state,recurrent_state,replay_u,replay_k,replay_decay,
       conv_state_indices,conv_num_accepted_tokens,A_log,dt_bias)
    b,s,h=t[0].shape;n=t[4].shape[0]
    project=_linear
    conv=t[9].clone()
    qkv=run_causal_conv1d_silu(project(t[0],t[1],torch.float32),t[8],conv,t[14],t[15]).view(b,s,3,n,128)
    q,k,v=(qkv[:,:,i].float() for i in range(3))
    q*=torch.rsqrt(q.square().sum(-1,keepdim=True)+1e-6)
    k*=torch.rsqrt(k.square().sum(-1,keepdim=True)+1e-6)
    raw_decay=project(project(t[0],t[2],torch.bfloat16),t[3],torch.bfloat16).view(b,s,n,128)
    decay=torch.exp(lower_bound*torch.sigmoid(torch.exp(t[16]).view(1,1,n,1)*(raw_decay.float()+t[17].view(1,1,n,128))))
    beta=torch.sigmoid(project(t[0],t[4],torch.bfloat16).float())
    gate=project(t[0],t[5],torch.bfloat16).view(b,s,n,128)
    current=t[10].clone();u=torch.empty((b,s,n,128),dtype=torch.float32);recurrent=torch.empty((b,s,n,128))
    for token in range(s):
        current*=decay[:,token].unsqueeze(-2)
        delta=(v[:,token]-(current*k[:,token].unsqueeze(-2)).sum(-1))*beta[:,token].unsqueeze(-1)
        u[:,token]=delta.to(torch.float32)
        current+=delta.unsqueeze(-1)*k[:,token].unsqueeze(-2)
        recurrent[:,token]=(current*q[:,token].unsqueeze(-2)).sum(-1)*scale
    normalized=recurrent*torch.rsqrt(recurrent.square().mean(-1,keepdim=True)+rms_norm_eps)*t[6].float()
    gated=(normalized*torch.sigmoid(gate.float())).to(torch.bfloat16)
    out=project(gated.flatten(2),t[7],torch.bfloat16)
    return [out,conv,u,k.to(torch.float16),decay]

@torch.no_grad()
def _dense_golden_fp64(hidden_states,qkv_projection_weight,decay_projection_a_weight,decay_projection_b_weight,
                beta_projection_weight,output_gate_projection_weight,output_norm_weight,output_projection_weight,
                conv1d_weight,conv_state,recurrent_state,replay_u,replay_k,replay_decay,
                conv_state_indices,conv_num_accepted_tokens,A_log,dt_bias,
                scale=128**-0.5,lower_bound=-5.0,rms_norm_eps=1e-5,**kwargs):
    t=(hidden_states,qkv_projection_weight,decay_projection_a_weight,decay_projection_b_weight,
       beta_projection_weight,output_gate_projection_weight,output_norm_weight,output_projection_weight,
       conv1d_weight,conv_state,recurrent_state,replay_u,replay_k,replay_decay,
       conv_state_indices,conv_num_accepted_tokens,A_log,dt_bias)
    assert all(x.device.type=='cpu' for x in t)
    scale,lower_bound,rms_norm_eps=map(_fp32_runtime_scalar,(scale,lower_bound,rms_norm_eps))
    b,s,h=t[0].shape;n=t[4].shape[0];f64=torch.float64;bf16=torch.bfloat16
    project=_project
    raw_qkv=project(t[0],t[1],torch.float32)
    qkv,conv=_causal_conv1d_silu(raw_qkv,t[8],t[9],t[14],t[15])
    qkv=qkv.view(b,s,3,n,128)
    q,k,v=(qkv[:,:,i].to(f64) for i in range(3))
    q=q*torch.rsqrt(q.square().sum(-1,keepdim=True)+_QK_RMS_EPSILON_FP32)
    k=k*torch.rsqrt(k.square().sum(-1,keepdim=True)+_QK_RMS_EPSILON_FP32)
    raw_decay=project(project(t[0],t[2],bf16),t[3],bf16).view(b,s,n,128)
    decay=torch.exp(lower_bound*torch.sigmoid(torch.exp(t[16].to(f64)).view(1,1,n,1)*(raw_decay.to(f64)+t[17].to(f64).view(1,1,n,128))))
    beta=torch.sigmoid(project(t[0],t[4],bf16).to(f64))
    gate=project(t[0],t[5],bf16).view(b,s,n,128)
    current=t[10].to(f64).clone();recurrent=torch.empty((b,s,n,128),dtype=f64)
    u=torch.empty((b,s,n,128),dtype=torch.float32)
    for token in range(s):
        current=current*decay[:,token].unsqueeze(-2)
        delta=(v[:,token]-(current*k[:,token].unsqueeze(-2)).sum(-1))*beta[:,token].unsqueeze(-1)
        u[:,token]=delta.to(torch.float32) # record storage does not round the register carry
        current=current+delta.unsqueeze(-1)*k[:,token].unsqueeze(-2)
        recurrent[:,token]=(current*q[:,token].unsqueeze(-2)).sum(-1)*scale
    normalized=recurrent*torch.rsqrt(recurrent.square().mean(-1,keepdim=True)+rms_norm_eps)*t[6].to(f64)
    gated=(normalized*torch.sigmoid(gate.to(f64))).to(bf16)
    out=project(gated.flatten(2),t[7],bf16)
    return [out,conv,u,k.to(torch.float16),decay.to(torch.float32)]

@torch.no_grad()
def _reference_run_impl(hidden_states,qkv_projection_weight,decay_projection_a_weight,decay_projection_b_weight,
    beta_projection_weight,output_gate_projection_weight,output_norm_weight,output_projection_weight,
    conv1d_weight,conv_state,checkpoint_state,replay_u,replay_k,replay_decay,state_indices,
    conv_num_accepted_tokens,A_log,dt_bias,scale=128**-.5,lower_bound=-5.,rms_norm_eps=1e-5,
    cu_seqlens=None,*,fp64=True):
    t=[hidden_states,qkv_projection_weight,decay_projection_a_weight,decay_projection_b_weight,
       beta_projection_weight,output_gate_projection_weight,output_norm_weight,output_projection_weight,
       conv1d_weight,conv_state,checkpoint_state,replay_u,replay_k,replay_decay,state_indices,
       conv_num_accepted_tokens,A_log,dt_bias]
    assert all(x.device.type=='cpu' for x in t)
    n=t[4].shape[0];p=n*128;b=state_indices.numel();x=hidden_states.reshape(-1,7168)
    prefix=cu_seqlens.tolist() if cu_seqlens is not None else [i*hidden_states.shape[1] for i in range(b+1)]
    conv=conv_state.clone();u=replay_u.clone();k=replay_k.clone();decay=replay_decay.clone();out=[]
    wc=conv1d_weight
    if wc.shape!=(4,3*p):
        if wc.ndim==3:wc=wc[:,None,:,:].expand(3,n,4,128)
        wc=wc.permute(2,0,1,3).reshape(4,3*p).contiguous()
    dense=_dense_golden_fp64 if fp64 else _dense_baseline_fp32
    compute_dtype=torch.float64 if fp64 else torch.float32
    x=x.to(compute_dtype)
    immutable=[v.to(compute_dtype) for v in t[1:9]]
    wc=wc.to(compute_dtype)
    for batch in range(b):
        slot=int(state_indices[batch]);start,end=prefix[batch:batch+2];length=end-start
        pool=torch.zeros((2,conv.shape[1],3*p),dtype=conv.dtype);pool[1].copy_(conv_state[slot])
        args=[x[start:end].unsqueeze(0),*immutable,pool,checkpoint_state[slot].unsqueeze(0),
            torch.empty((1,length,n,128),dtype=torch.float32),torch.empty((1,length,n,128),dtype=torch.float16),
            torch.empty((1,length,n,128),dtype=torch.float32),torch.ones(1,dtype=torch.int32),
            conv_num_accepted_tokens[batch:batch+1],A_log,dt_bias]
        args[8]=wc
        result=dense(*args,scale,lower_bound,rms_norm_eps)
        out.append(result[0].squeeze(0));conv[slot].copy_(result[1][1])
        for target,value in zip((u,k,decay),result[2:]):target[slot,:,:length].copy_(value[0].transpose(0,1))
    return torch.cat(out).view(hidden_states.shape),conv,u,k,decay

def _golden_fp64(*args,**kwargs):return _reference_run(*args,**kwargs,fp64=True)
def _baseline_fp32(*args,**kwargs):return _reference_run(*args,**kwargs,fp64=False)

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

def _reference_run(*args,**kwargs):
    with torch.device('cpu'):return _reference_run_impl(*args,**kwargs)

def _commit_reference(*args,**kwargs):
    with torch.device('cpu'):return _commit_reference_impl(*args,**kwargs)

NAMES=['hidden_states','qkv_projection_weight','decay_projection_a_weight','decay_projection_b_weight',
 'beta_projection_weight','output_gate_projection_weight','output_norm_weight','output_projection_weight',
 'conv1d_weight','conv_state','checkpoint_state','replay_u','replay_k','replay_decay','state_indices',
 'conv_num_accepted_tokens','A_log','dt_bias']
WEIGHTS=(1,2,3,4,5,7)

def _build_mega_arguments(config=None,*,device='cpu',poison=False):
    c=dict(B=2,N=6,S=8,layout='BSH',seed=3,conv_step=2,checkpoint_step=3)
    c.update(config or {});b,n,s=c['B'],c['N'],c['S'];p=n*128
    lengths=c.get('lengths',[s]*b);capacity=c.get('capacity',max(lengths,default=max(s,1)))
    blocks=c.get('blocks',b+2);length=c.get('L',max(max(lengths,default=1)+2,3))
    width=c.get('H',7168);g=torch.Generator().manual_seed(c['seed'])
    def rand(shape,dt=torch.bfloat16,scale=.02):
        if device=='meta':return torch.empty(shape,dtype=dt,device='meta')
        return (torch.randn(shape,generator=g)*scale).to(dt)
    xshape=(sum(lengths),width) if c['layout']=='TH' else (b,s,width)
    tensors=[rand(xshape),rand((3*p,width)),rand((128,width)),rand((p,128)),rand((n,width)),
        rand((p,width)),rand((128,),torch.float32,.2),rand((width,p)),rand((4,3*p))]
    conv_backing=rand((blocks*c['conv_step'],length,3*p));conv=conv_backing[::c['conv_step']]
    cp_backing=rand((blocks*c['checkpoint_step'],n,128,128),torch.float32,.002);cp=cp_backing[::c['checkpoint_step']]
    fill=float('nan') if poison else 0.
    records=[torch.full((blocks*step,n,capacity,128),fill,dtype=dt,device=device)[::step] for step,dt in ((2,torch.float32),(3,torch.float16),(4,torch.float32))]
    indices=torch.tensor([blocks-1,*range(max(b-1,0))] if b else [],dtype=torch.int32,device=device)
    counts=torch.zeros(b,dtype=torch.int32,device=device)
    tensors += [conv,cp,*records,indices,counts,rand((n,),torch.float32,.1),rand((n,128),torch.float32,.1)]
    if device=='meta':cu=torch.empty(b+1,dtype=torch.int32,device='meta') if c['layout']=='TH' else None
    else:cu=torch.tensor([0,*torch.tensor(lengths).cumsum(0).tolist()],dtype=torch.int32) if c['layout']=='TH' else None
    args=dict(zip(NAMES,tensors));args.update(scale=128**-.5,lower_bound=-5.,rms_norm_eps=1e-5,cu_seqlens=cu)
    if c.get('zero'):
        for name in NAMES[:11]+['A_log','dt_bias']:args[name].zero_()
        args['output_norm_weight'].fill_(1.)
    return args,dict(conv=conv_backing,checkpoint=cp_backing),c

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

def _make_arguments(config=None,*,device='cpu',poison=False):
    assert device in ('cpu','meta'),'Use to_npu to preserve PA strides and NZ weights'
    with torch.device(device):return _build_mega_arguments(config,device=device,poison=poison)

def _digest(tensor):
    if tensor.device.type in ('npu','privateuseone'):
        import torch_npu
        if torch_npu.get_npu_format(tensor)==29:tensor=torch_npu.npu_format_cast(tensor,2)
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

def _mutate(args,kind):
    if kind=='missing_cu':args['cu_seqlens']=None
    elif kind=='extra_cu':args['cu_seqlens']=torch.arange(args['state_indices'].numel()+1,dtype=torch.int32,device=args['hidden_states'].device)
    elif kind=='cu_start':args['cu_seqlens'][0]=1
    elif kind=='cu_end':args['cu_seqlens'][-1]-=1
    elif kind=='cu_empty':args['cu_seqlens'][1]=args['cu_seqlens'][0]
    elif kind=='cu_descending':args['cu_seqlens'][1]=-1
    elif kind=='cu_dtype':args['cu_seqlens']=args['cu_seqlens'].float()
    elif kind=='cu_shape':args['cu_seqlens']=args['cu_seqlens'].reshape(1,-1)
    elif kind=='negative_index':args['state_indices'][0]=-1
    elif kind=='index_oob':args['state_indices'][0]=args['conv_state'].shape[0]
    elif kind=='duplicate_index':args['state_indices'][1]=args['state_indices'][0]
    elif kind=='count_negative':args['conv_num_accepted_tokens'][0]=-1
    elif kind=='count_oob':args['conv_num_accepted_tokens'][0]=args['conv_state'].shape[1]-1
    elif kind=='u_fp16':args['replay_u']=args['replay_u'].half()
    elif kind=='record_layout':args['replay_k']=args['replay_k'].transpose(1,2).contiguous()
    elif kind=='checkpoint_shape':args['checkpoint_state']=args['checkpoint_state'][:-1]
    elif kind=='hidden_dtype':args['hidden_states']=args['hidden_states'].half()
    elif kind=='inner_stride':args['conv_state']=args['conv_state'].transpose(1,2)
    elif kind=='epsilon':args['rms_norm_eps']=1e-40
    elif kind=='epsilon_zero':args['rms_norm_eps']=0.
    elif kind=='lower_bound':args['lower_bound']=1.
    elif kind=='scale':args['scale']=float('nan')
    elif kind=='missing_k':args.pop('replay_k')
    elif kind=='missing_decay':args.pop('replay_decay')
    elif kind=='weight_nd':
        import torch_npu
        args['qkv_projection_weight']=torch_npu.npu_format_cast(args['qkv_projection_weight'],2)
    elif kind=='pa_nz':
        import torch_npu
        args['conv_state']=torch_npu.npu_format_cast(args['conv_state'],29)
    elif kind is not None:raise KeyError(kind)
    return args

_DESIGN_DEFAULTS = {'category': 'interception', 'mode': 'Verify', 'S': 8, 'layout': 'BSH', 'seed': 3, 'conv_step': 2, 'checkpoint_step': 3, 'expected': 'REJECT_ATOMIC', 'mutation': None, 'scale': 0.08838834764831845, 'lower_bound': -5.0, 'rms_norm_eps': 1e-05, 'exception_types': ['ValueError'], 'validation_layer': 'PUBLIC_OPERATOR'}
_DESIGN_ROWS = [
    {'case_id': 'I-02', 'B': 4, 'N': 24, 'cores': 8, 'scale': 0.0883883476483184, 'conv_accepted': '0', 'H': 4096, 'match': 'H=7168'},
    {'case_id': 'I-03', 'B': 4, 'N': 18, 'cores': 8, 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'TP4/8/16'},
    {'case_id': 'I-04', 'B': 4, 'N': 16, 'cores': 8, 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'TP4/8/16'},
    {'case_id': 'I-05', 'B': 4, 'N': 32, 'cores': 8, 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'TP4/8/16'},
    {'case_id': 'I-07', 'B': 0, 'N': 24, 'cores': 8, 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'batch must be'},
    {'case_id': 'I-09', 'B': 4, 'N': 24, 'cores': 8, 'mutation': 'hidden_dtype', 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'hidden_states must be contiguous BF16'},
    {'case_id': 'I-10', 'B': 4, 'N': 24, 'cores': 8, 'mutation': 'weight_nd', 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'FRACTAL_NZ'},
    {'case_id': 'I-14', 'B': 4, 'N': 24, 'cores': 8, 'L': 9, 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'conv_state L'},
    {'case_id': 'I-15', 'B': 4, 'N': 24, 'cores': 8, 'blocks': 0, 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'paged-state block count'},
    {'case_id': 'I-17', 'B': 4, 'N': 24, 'cores': 8, 'mutation': 'checkpoint_shape', 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'checkpoint_state.*shape'},
    {'case_id': 'I-28', 'B': 4, 'N': 24, 'cores': 8, 'mutation': 'scale', 'scale': None, 'conv_accepted': '0', 'match': 'scale must be finite'},
    {'case_id': 'I-29', 'B': 4, 'N': 24, 'cores': 8, 'mutation': 'lower_bound', 'scale': 0.0883883476483184, 'lower_bound': -5.1, 'conv_accepted': '0', 'match': 'lower_bound must be in'},
    {'case_id': 'I-30', 'B': 4, 'N': 24, 'cores': 8, 'mutation': 'epsilon', 'scale': 0.0883883476483184, 'rms_norm_eps': 1e-45, 'conv_accepted': '0', 'match': 'rms_norm_eps'},
    {'case_id': 'I-31', 'B': 4, 'N': 24, 'cores': 8, 'mutation': 'epsilon_zero', 'scale': 0.0883883476483184, 'rms_norm_eps': 0, 'conv_accepted': '0', 'match': 'rms_norm_eps'},
    {'case_id': 'I-32', 'B': 4, 'N': 24, 'cores': 8, 'mutation': 'negative_index', 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'state_indices values'},
    {'case_id': 'I-33', 'B': 4, 'N': 24, 'cores': 8, 'mutation': 'index_oob', 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'state_indices values'},
    {'case_id': 'I-34', 'B': 4, 'N': 24, 'cores': 8, 'mutation': 'duplicate_index', 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'state_indices must be distinct'},
    {'case_id': 'I-35', 'B': 4, 'N': 24, 'cores': 8, 'mutation': 'count_negative', 'scale': 0.0883883476483184, 'conv_accepted': '-1', 'match': 'conv_num_accepted_tokens values'},
    {'case_id': 'I-36', 'B': 32, 'N': 24, 'cores': 8, 'mutation': 'count_oob', 'scale': 0.0883883476483184, 'conv_accepted': '9', 'match': 'conv_num_accepted_tokens values'},
    {'case_id': 'I-37', 'B': 4, 'N': 24, 'cores': 8, 'mutation': 'count_oob', 'scale': 0.0883883476483184, 'conv_accepted': '9', 'match': 'conv_num_accepted_tokens values'},
    {'case_id': 'I-47', 'B': 32, 'N': 24, 'cores': 8, 'mutation': 'missing_k', 'scale': 0.0883883476483184, 'conv_accepted': '0', 'exception_types': ['TypeError'], 'match': 'required.*argument'},
    {'case_id': 'I-48', 'B': 32, 'N': 24, 'cores': 8, 'mutation': 'missing_decay', 'scale': 0.0883883476483184, 'conv_accepted': '0', 'exception_types': ['TypeError'], 'match': 'required.*argument'},
    {'case_id': 'I-50', 'B': 4, 'N': 24, 'cores': 12, 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'AIC quota .* is not supported', 'validation_layer': 'NATIVE_CORE_GUARD'},
    {'case_id': 'I-51', 'B': 4, 'N': 24, 'cores': 20, 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'AIC quota .* is not supported', 'validation_layer': 'NATIVE_CORE_GUARD'},
    {'case_id': 'I-52', 'B': 4, 'N': 24, 'cores': 30, 'scale': 0.0883883476483184, 'conv_accepted': '0', 'match': 'AIC quota .* is not supported', 'validation_layer': 'NATIVE_CORE_GUARD'},
    {'case_id': 'PA-I-01', 'category': 'new_interception', 'cores': 32, 'B': 2, 'N': 6, 'S': 9, 'layout': 'TH', 'mutation': 'missing_cu', 'exception_types': ['TypeError'], 'match': 'cu_seqlens is required'},
    {'case_id': 'PA-I-02', 'category': 'new_interception', 'cores': 32, 'B': 2, 'N': 6, 'S': 9, 'mutation': 'extra_cu', 'match': 'cu_seqlens must be None'},
    {'case_id': 'PA-I-03', 'category': 'new_interception', 'cores': 32, 'B': 2, 'N': 6, 'S': 9, 'layout': 'TH', 'mutation': 'cu_start', 'match': 'cu_seqlens must start'},
    {'case_id': 'PA-I-04', 'category': 'new_interception', 'cores': 32, 'B': 2, 'N': 6, 'S': 9, 'layout': 'TH', 'mutation': 'cu_end', 'match': 'cu_seqlens must start'},
    {'case_id': 'PA-I-05', 'category': 'new_interception', 'cores': 32, 'B': 2, 'N': 6, 'S': 9, 'layout': 'TH', 'mutation': 'cu_empty', 'match': 'cu_seqlens must be strictly increasing'},
    {'case_id': 'PA-I-06', 'category': 'new_interception', 'cores': 32, 'B': 2, 'N': 6, 'S': 9, 'layout': 'TH', 'mutation': 'cu_descending', 'match': 'cu_seqlens must be strictly increasing'},
    {'case_id': 'PA-I-07', 'category': 'new_interception', 'cores': 32, 'B': 2, 'N': 6, 'S': 9, 'layout': 'TH', 'mutation': 'cu_dtype', 'match': 'cu_seqlens must be int32'},
    {'case_id': 'PA-I-08', 'category': 'new_interception', 'cores': 32, 'B': 2, 'N': 6, 'S': 9, 'layout': 'TH', 'mutation': 'cu_shape', 'match': 'cu_seqlens must be'},
    {'case_id': 'PA-I-09', 'category': 'new_interception', 'cores': 32, 'B': 2, 'N': 6, 'S': 9, 'mutation': 'u_fp16', 'match': 'replay_u.*dtype'},
    {'case_id': 'PA-I-10', 'category': 'new_interception', 'cores': 32, 'B': 2, 'N': 6, 'S': 9, 'mutation': 'record_layout', 'match': 'replay_k.*shape'},
    {'case_id': 'PA-I-11', 'category': 'new_interception', 'cores': 32, 'B': 2, 'N': 6, 'S': 9, 'mutation': 'inner_stride', 'match': 'conv_state.*shape|axis'},
    {'case_id': 'PA-I-12', 'category': 'new_interception', 'cores': 32, 'B': 2, 'N': 6, 'S': 9, 'mutation': 'pa_nz', 'match': 'conv_state.*ND'},
]
DESIGNS = [dict(_DESIGN_DEFAULTS, **row) for row in _DESIGN_ROWS]

def _module():return load_sample('mega_recurrent_kda/mega_recurrent_kda.py')
def _prepare_interception(c):
 a,_,_=_make_arguments(c)
 for key in ('scale','lower_bound','rms_norm_eps'):
  if key in c:a[key]=float('nan') if c[key] is None else c[key]
 if 'conv_accepted' in c:
  value=json.loads(str(c['conv_accepted']))
  if isinstance(value,list):a['conv_num_accepted_tokens'].copy_(torch.tensor(value,dtype=torch.int32))
  else:a['conv_num_accepted_tokens'].fill_(int(value))
 return a

@pytest.mark.interception
@pytest.mark.parametrize('case',[pytest.param(c,id=c['case_id'],marks=[] if c['validation_layer']=='NATIVE_CORE_GUARD' else [pytest.mark.npu]) for c in DESIGNS])
def test_all_designed_interceptions(case,monkeypatch):
 if case['validation_layer']=='NATIVE_CORE_GUARD':
  module=_module()
  ref,_=mock_core_resources(monkeypatch,module,32,64,case['cores'],2*case['cores'])
  with pytest.raises(ValueError,match=case['match']):module.resolve_core_count(ref)
  return
 a=_prepare_interception(case)
 if case['mutation'] not in ('weight_nd','pa_nz','accepted_oob'):_mutate(a,case['mutation'])
 a=_to_npu(a)
 if case['mutation'] in ('weight_nd','pa_nz'):_mutate(a,case['mutation'])
 watched={k:_digest(a[k]) for k in ('conv_state','checkpoint_state','replay_u','replay_k','replay_decay') if k in a}
 expected=tuple({'TypeError':TypeError,'ValueError':ValueError}[n] for n in case['exception_types'])
 module = _module()
 if case['mutation'] in ('negative_index', 'index_oob', 'duplicate_index', 'count_negative', 'count_oob'):
  # 主线只校验控制张量元数据。观察 Host 下发参数，避免实际执行非法块号或长度。
  launches = []
  impl = module.implementation(a['beta_projection_weight'].shape[0])
  monkeypatch.setattr(impl, 'compiled_handle', lambda *_: lambda *args: launches.append(args))
  module.mega_recurrent_kda(**a)
  assert len(launches) == 1
  for name in ('state_indices', 'conv_num_accepted_tokens'):
   assert any(value is a[name] for value in launches[0])
 else:
  with pytest.raises(expected,match=case['match']):module.mega_recurrent_kda(**a)
 assert all(_digest(a[k])==h for k,h in watched.items()), 'State/record buffer changed before device launch'


def mock_core_resources(monkeypatch,module,hardware_cubes,hardware_vectors,stream_cubes,stream_vectors):
    """模拟硬件与流配额，并记录平台查询次数，避免依赖实际 NPU。"""
    counts=dict(hardware=0,stream=0,platform=0)
    device=SimpleNamespace(type='npu')
    active_stream=object()
    def hardware_info(actual_device):
        assert actual_device is device
        counts['hardware']+=1
        return SimpleNamespace(cube_core_num=hardware_cubes,vector_core_num=hardware_vectors)
    def current_stream(actual_device):
        assert actual_device is device
        counts['stream']+=1
        return active_stream
    def platform_info(*,stream):
        assert stream is active_stream
        counts['platform']+=1
        return SimpleNamespace(cube_core_num=stream_cubes,vector_core_num=stream_vectors)
    monkeypatch.setattr(module.torch,'npu',SimpleNamespace(get_device_properties=hardware_info,current_stream=current_stream),raising=False)
    monkeypatch.setattr(module.cannbotdsl,'get_platform_info',platform_info)
    return SimpleNamespace(device=device),counts


@pytest.mark.interception
@pytest.mark.parametrize('hardware_cubes,hardware_vectors,stream_cubes,stream_vectors,expected',[
    (32,64,32,64,32),(32,64,28,56,28),(32,64,24,48,24),
    (32,64,16,32,16),(32,64,8,16,8),(64,128,64,128,32),
    (28,56,32,64,28),(32,48,32,64,24),(32,64,32,32,16),
    (32,64,32,16,8),
])
def test_core_count_resolution(monkeypatch,hardware_cubes,hardware_vectors,stream_cubes,stream_vectors,expected):
    """覆盖支持配额、硬件限制、AIV 限制及大配额封顶，且每项信息只查询一次。"""
    module=_module()
    ref,counts=mock_core_resources(monkeypatch,module,hardware_cubes,hardware_vectors,stream_cubes,stream_vectors)
    assert module.resolve_core_count(ref)==expected
    assert counts==dict(hardware=1,stream=1,platform=1)

@pytest.mark.interception
@pytest.mark.parametrize('kind,layout',[(k,l) for k,l in [('missing_cu','TH'),('extra_cu','BSH'),('cu_dtype','TH'),('cu_shape','TH'),
 ('u_fp16','BSH'),('record_layout','BSH'),('checkpoint_shape','BSH'),('hidden_dtype','BSH'),('inner_stride','BSH'),
 ('epsilon','BSH'),('lower_bound','BSH'),('scale','BSH')]])
def test_mega_metadata_rejections(kind,layout):
 a,_,_=_make_arguments(dict(B=2,N=6,S=9,layout=layout),device='meta');_mutate(a,kind)
 with pytest.raises((TypeError,ValueError)):_module().mega_recurrent_kda_op(**a)

@pytest.mark.interception
@pytest.mark.parametrize('kind',['cu_start','cu_end','cu_empty','cu_descending','negative_index','index_oob','duplicate_index','count_negative','count_oob'])
def test_control_packet_validation(kind):
 a,_,_=_make_arguments(dict(layout='TH',lengths=[1,9],S=9),device='meta')
 a['cu_seqlens']=torch.tensor([0,1,10],dtype=torch.int32);a['state_indices']=torch.tensor([1,0],dtype=torch.int32);a['conv_num_accepted_tokens']=torch.zeros(2,dtype=torch.int32)
 _mutate(a,kind)
 validate = _module().InputValidation.validate_mega_values
 if kind in ('cu_start', 'cu_end', 'cu_empty', 'cu_descending'):
  with pytest.raises((ValueError, TypeError)):
   validate(a)
 else:
  assert validate(a) == [0, 1, 10]

@pytest.mark.interception
@pytest.mark.parametrize('value',[0.,-1.,1e-40,1e-45,float('nan'),float('inf')])
def test_epsilon_safety_boundary(value):
 with pytest.raises(ValueError,match='rms_norm_eps'):_module().InputValidation.runtime_scalars(.1,-5.,value)

@pytest.mark.interception
def test_record_pool_capacity_rejected():
 a,_,_=_make_arguments(dict(B=2,blocks=1),device='meta')
 with pytest.raises(ValueError,match='block_num'):_module().mega_recurrent_kda_op(**a)

@pytest.mark.interception
def test_overlapping_pa_storage_rejected():
 slab=torch.zeros(4*3*128,dtype=torch.bfloat16);left=slab.view(4,3,128)[::2]
 with pytest.raises(ValueError,match='overlap'):_module().InputValidation.validate_aliases({'conv_state':left,'other':slab[2*3*128:3*3*128]},('conv_state',))

CASES=[
 dict(id='P01',mode='Mega',B=16,N=6,S=8,capacity=11,cores=28,backend='optimized_s8'),
 dict(id='P02',mode='Mega',B=8,N=12,S=8,capacity=12,cores=16,backend='optimized_s8'),
 dict(id='P03',mode='Mega',B=4,N=24,S=8,layout='TH',lengths=[8]*4,capacity=10,cu_int64=True,cores=28,backend='optimized_s8'),
 dict(id='P04',mode='Mega',B=1,N=6,S=1,cores=8,backend='variable_length'),
 dict(id='P05',mode='Mega',B=3,N=12,S=7,capacity=11,cores=24,backend='variable_length'),
 dict(id='P06',mode='Mega',B=3,N=6,S=17,layout='TH',lengths=[1,9,17],capacity=20,cores=28,backend='variable_length'),
 dict(id='P07',mode='Mega',B=2,N=12,S=11,layout='TH',lengths=[3,11],cores=28,backend='variable_length'),
 dict(id='P08',mode='Mega',B=1,N=24,S=33,cores=28,backend='variable_length'),
 dict(id='P09',mode='Mega',B=8,N=12,S=4,capacity=7,cores=32,backend='optimized_s4'),
 dict(id='P10',mode='Mega',B=24,N=12,S=4,capacity=7,cores=32,backend='optimized_s4'),
 dict(id='P11',mode='Mega',B=12,N=24,S=8,capacity=11,cores=32,backend='optimized_s8'),
 dict(id='P12',mode='Mega',B=48,N=6,S=8,capacity=11,cores=32,backend='optimized_s8'),
]


def _physical_span(t):return t.as_strided(((t.shape[0]-1)*t.stride(0)+t[0].numel(),),(1,))

@pytest.mark.npu
@pytest.mark.functional
@pytest.mark.parametrize('case',CASES,ids=[c['id'] for c in CASES])
def test_typical_functional(case):
 torch.set_num_threads(4)
 cpu,_,c=_make_arguments(dict(case,seed=3),poison=True)
 if case.get('cu_int64'):cpu['cu_seqlens']=cpu['cu_seqlens'].long()
 expected=_baseline_fp32(**cpu);a=_to_npu(cpu)
 checkpoint_before=_physical_span(a['checkpoint_state']).cpu().clone();conv_before=_physical_span(a['conv_state']).cpu().clone()
 m=load_sample('mega_recurrent_kda/mega_recurrent_kda.py')
 torch.npu.synchronize();stream=torch.npu.Stream();torch.npu.set_stream_limit(stream,cube_num=case['cores'],vector_num=2*case['cores'])
 try:
  with torch.npu.stream(stream):result=m.mega_recurrent_kda(**a)
  torch.npu.synchronize()
 finally:torch.npu.reset_stream_limit(stream)
 assert len(result)==5 and result[0].shape==cpu['hidden_states'].shape
 assert m._last_backend==case['backend'],'Original optimized branch must actually execute on eligible inputs'
 assert all(result[i+1].data_ptr()==a[k].data_ptr() for i,k in enumerate(('conv_state','replay_u','replay_k','replay_decay')))
 assert torch.equal(_physical_span(a['checkpoint_state']).cpu(),checkpoint_before)
 lengths=c.get('lengths',[c['S']]*c['B'])
 for index,(actual,wanted) in enumerate(zip(result,expected)):
  atol=5e-5 if index==0 and all(n==8 for n in lengths) and c['B']==96//c['N'] else .005
  torch.testing.assert_close(actual.cpu(),wanted,atol=atol,rtol=.005,equal_nan=True)
 assert torch.isfinite(result[0]).all()
 for batch,length in enumerate(lengths):
  for key in ('replay_u','replay_k','replay_decay'):
   assert torch.isfinite(a[key][int(cpu['state_indices'][batch]),:,:length]).all()
   assert torch.isnan(a[key][int(cpu['state_indices'][batch]),:,length:]).all()
 for key in ('replay_u','replay_k','replay_decay'):
  record=a[key];flat=_physical_span(record).cpu();payload=record[0].numel();stride=record.stride(0)
  for slot in range(record.shape[0]):
   if slot not in cpu['state_indices'].tolist():assert torch.isnan(record[slot]).all()
   if slot<record.shape[0]-1:assert (flat[slot*stride+payload:(slot+1)*stride]==43).all()
 conv=a['conv_state'];after=_physical_span(conv).cpu();payload=conv[0].numel();stride=conv.stride(0);chosen=set(cpu['state_indices'].tolist())
 for slot in range(conv.shape[0]):
  if slot not in chosen:assert torch.equal(after[slot*stride:slot*stride+payload],conv_before[slot*stride:slot*stride+payload])
  if slot<conv.shape[0]-1:assert torch.equal(after[slot*stride+payload:(slot+1)*stride],conv_before[slot*stride+payload:(slot+1)*stride])


def _mxfp8_frontend():
    return sys.modules[_module().SequenceProjectionStage.__module__]


@pytest.mark.npu
@pytest.mark.functional
def test_partial_s8_initializes_all_auxiliary_rows(monkeypatch):
    """A partial projection window must overwrite every consumed scratch row."""
    import torch_npu

    torch.set_num_threads(8)
    cpu, _, _ = _make_arguments(dict(B=24, N=12, S=8, cores=32, seed=20261120), poison=True)
    expected = _baseline_fp32(**cpu)
    arguments = _to_npu(cpu)
    module = _module()
    implementation = module.implementation(12)
    compiled_handle = implementation.compiled_handle

    def handle_with_poison(sequence, device, mxfp8=None):
        handle = compiled_handle(sequence, device, mxfp8)

        def call(*args):
            # Output and all projection workspaces start invalid. The norm prefix
            # is the shared identity area, so only its row-norm suffix is poisoned.
            for scratch in args[:8]:
                scratch.fill_(float('nan'))
            args[8].view(-1)[HEAD_DIM * HEAD_DIM:].fill_(float('nan'))
            return handle(*args)

        return call

    monkeypatch.setattr(implementation, 'compiled_handle', handle_with_poison)
    checkpoint_before = _physical_span(arguments['checkpoint_state']).cpu().view(torch.uint8).clone()
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=32, vector_num=64)
    stream.wait_stream(torch.npu.current_stream())
    try:
        with torch.inference_mode(), torch.npu.stream(stream):
            result = module.mega_recurrent_kda(**arguments)
        stream.synchronize()
    finally:
        torch.npu.reset_stream_limit(stream)
    for actual, reference in zip(result, expected):
        torch.testing.assert_close(actual.cpu(), reference, atol=.005, rtol=.005, equal_nan=True)
    assert torch.isfinite(result[0]).all().item()
    for name in ('replay_u', 'replay_k', 'replay_decay'):
        for slot in cpu['state_indices'].tolist():
            assert torch.isfinite(arguments[name][slot, :, :8]).all().item()
    checkpoint_after = _physical_span(arguments['checkpoint_state']).cpu().view(torch.uint8)
    assert torch.equal(checkpoint_after, checkpoint_before)

@pytest.mark.parametrize('kind', ['payload_dtype','payload_rank','heads','hidden','scale_dtype','scale_shape','device'])
def test_frontend_mxfp8_metadata_rejections(kind):
    q=torch.empty((4608,7168),dtype=torch.float8_e4m3fn,device='meta')
    s=torch.empty((4608,224),dtype=torch.uint8,device='meta')
    if kind=='payload_dtype':q=q.to(torch.bfloat16)
    if kind=='payload_rank':q=q.view(-1)
    if kind=='heads':q=q[:128]
    if kind=='hidden':q=q[:,:7136]
    if kind=='scale_dtype':s=s.float()
    if kind=='scale_shape':s=s[:,:112]
    with pytest.raises((TypeError,ValueError)):
        _mxfp8_frontend().dequantize_qkv_mxfp8(q,s)

@pytest.mark.npu
@pytest.mark.usefixtures('npu_session')
@pytest.mark.parametrize('paired',[False,True])
@pytest.mark.parametrize('fp8_dtype', [torch.float8_e4m3fn, torch.float8_e5m2], ids=['e4m3', 'e5m2'])
def test_frontend_mxfp8_all_codes_and_scale_ranges(paired, fp8_dtype):
    # Every FP8 byte code in every selected scale range, including NaNs,
    # signed zeros, subnormals and overflow; independent FP32 CPU arithmetic.
    elements=4608*7168
    codes=torch.arange(256,dtype=torch.int32).to(torch.uint8).repeat(elements//256)
    q=codes.view(fp8_dtype).reshape(4608,7168)
    exponents=torch.tensor([0,100,119,127,130,140,254,255],dtype=torch.uint8)
    # Each scale owns all 256 byte codes across eight adjacent groups.
    s=exponents.repeat_interleave(8).repeat(elements//32//64).reshape(4608,224)
    scales=torch.exp2(s.float()-127)
    scales[s==255]=float('nan')
    reference=(q.float().reshape(4608,224,32)*scales.unsqueeze(-1)).reshape_as(q).bfloat16()
    device_scale=s.reshape(4608,112,2) if paired else s
    actual=_mxfp8_frontend().dequantize_qkv_mxfp8(q.npu(),device_scale.npu(),nz=False)
    torch.npu.synchronize()
    actual_cpu = actual.cpu()
    torch.testing.assert_close(actual_cpu,reference,rtol=0,atol=0,equal_nan=True)
    zeros = reference == 0
    assert torch.equal(torch.signbit(actual_cpu[zeros]), torch.signbit(reference[zeros]))

@pytest.mark.interception
@pytest.mark.parametrize('paired', [False, True])
@pytest.mark.parametrize('fp8_dtype', [torch.float8_e4m3fn, torch.float8_e5m2], ids=['e4m3', 'e5m2'])
def test_mxfp8_public_meta_path(paired, fp8_dtype):
    a, _, _ = _make_arguments(dict(B=8, N=12, S=4), device='meta')
    a['qkv_projection_weight'] = torch.empty((4608, 7168), dtype=fp8_dtype, device='meta')
    a['mx_scale'] = torch.empty((4608, 112, 2) if paired else (4608, 224), dtype=torch.uint8, device='meta')
    result = _module().mega_recurrent_kda_op(**a)
    assert result[0].shape == a['hidden_states'].shape
    for output, name in zip(result[1:], ('conv_state', 'replay_u', 'replay_k', 'replay_decay')):
        assert output is a[name]

@pytest.mark.interception
@pytest.mark.parametrize('kind', ['missing_scale', 'bf16_with_scale', 'scale_dtype', 'scale_shape', 'scale_rank', 'scale_device', 'scale_noncontiguous', 'payload_dtype'])
@pytest.mark.parametrize('fp8_dtype', [torch.float8_e4m3fn, torch.float8_e5m2], ids=['e4m3', 'e5m2'])
def test_mxfp8_public_metadata_rejections(kind, fp8_dtype):
    a, _, _ = _make_arguments(dict(B=8, N=12, S=4), device='meta')
    a['qkv_projection_weight'] = torch.empty((4608, 7168), dtype=fp8_dtype, device='meta')
    a['mx_scale'] = torch.empty((4608, 224), dtype=torch.uint8, device='meta')
    if kind == 'missing_scale': a.pop('mx_scale')
    if kind == 'bf16_with_scale': a['qkv_projection_weight'] = a['qkv_projection_weight'].to(torch.bfloat16)
    if kind == 'scale_dtype': a['mx_scale'] = a['mx_scale'].float()
    if kind == 'scale_shape': a['mx_scale'] = a['mx_scale'][:, :112]
    if kind == 'scale_rank': a['mx_scale'] = a['mx_scale'].view(-1)
    if kind == 'scale_device': a['mx_scale'] = torch.empty((4608, 224), dtype=torch.uint8)
    if kind == 'scale_noncontiguous': a['mx_scale'] = torch.empty((4608, 448), dtype=torch.uint8, device='meta')[:, ::2]
    if kind == 'payload_dtype': a['qkv_projection_weight'] = a['qkv_projection_weight'].to(torch.float16)
    with pytest.raises((TypeError, ValueError)):
        _module().mega_recurrent_kda_op(**a)


def _mxfp8_cpu_weight(payload, scales):
    rows, width = payload.shape
    exponent = scales.view(torch.uint8).cpu().reshape(rows, width // 32)
    factor = torch.exp2(exponent.float() - 127)
    factor[exponent == 255] = float('nan')
    return (payload.cpu().float().reshape(rows, width // 32, 32) * factor.unsqueeze(-1)).reshape(rows, width).bfloat16()


def _mxfp8_public_pair(case, *, original_bf16=False, fp8_dtype=torch.float8_e4m3fn):
    import torch_npu
    cpu, _, _ = _make_arguments(dict(case, L=12, capacity=11, seed=20261114), poison=True)
    payload, scales = torch_npu.npu_dynamic_mx_quant(cpu['qkv_projection_weight'].npu(),
        dst_type=fp8_dtype, block_size=32)
    scale_bytes = scales.view(torch.uint8).reshape(payload.shape[0], 224)
    if case.get('paired', False):
        scale_bytes = scale_bytes.reshape(payload.shape[0], 112, 2)
    if case.get('e8m0', False):
        scale_bytes = scale_bytes.view(torch.float8_e8m0fnu)
    if not original_bf16:
        cpu['qkv_projection_weight'] = _mxfp8_cpu_weight(payload, scale_bytes)
    bf16 = _to_npu(cpu)
    mx = dict(bf16, qkv_projection_weight=payload, mx_scale=scale_bytes)
    mutable = ('conv_state', 'replay_u', 'replay_k', 'replay_decay')
    for name in mutable:
        mx[name] = _physical_span(bf16[name]).clone().as_strided(bf16[name].shape, bf16[name].stride())
    return mx, bf16


def _assert_mxfp8_results(actual, expected, mx):
    assert torch.isfinite(actual[0]).all().item()
    assert torch.isfinite(expected[0]).all().item()
    for found, want in zip(actual, expected):
        torch.testing.assert_close(found, want, rtol=0, atol=0, equal_nan=True)
    for found, name in zip(actual[1:], ('conv_state', 'replay_u', 'replay_k', 'replay_decay')):
        assert found.data_ptr() == mx[name].data_ptr()


@pytest.mark.npu
@pytest.mark.functional
@pytest.mark.parametrize('fp8_dtype', [torch.float8_e4m3fn, torch.float8_e5m2], ids=['e4m3', 'e5m2'])
def test_mxfp8_padded_s8_rows_match_bf16(fp8_dtype):
    """A padded M group must preserve PA bounds and match independent decoded weights."""
    import torch_npu

    torch.set_num_threads(8)
    mx, bf16 = _mxfp8_public_pair(dict(B=80, N=12, S=8, cores=32), fp8_dtype=fp8_dtype)
    module = _module()
    checkpoint = _physical_span(mx['checkpoint_state']).cpu().view(torch.uint8).clone()
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=32, vector_num=64)
    stream.wait_stream(torch.npu.current_stream())
    try:
        with torch.inference_mode(), torch.npu.stream(stream):
            expected = tuple(t.clone() for t in module.mega_recurrent_kda(**bf16))
            actual = module.mega_recurrent_kda(**mx)
            _assert_mxfp8_results(actual, expected, mx)
        stream.synchronize()
    finally:
        torch.npu.reset_stream_limit(stream)
    for name in ('replay_u', 'replay_k', 'replay_decay'):
        for slot in mx['state_indices'].cpu().tolist():
            assert torch.isfinite(mx[name][slot, :, :8]).all().item()
    assert torch.equal(_physical_span(mx['checkpoint_state']).cpu().view(torch.uint8), checkpoint)


@pytest.mark.npu
@pytest.mark.functional
@pytest.mark.parametrize('case', [
    dict(B=8, N=12, S=4, cores=32),
    dict(B=40, N=12, S=4, cores=32, paired=True, e8m0=True),
    dict(B=8, N=12, S=8, cores=16, paired=True),
    dict(B=3, N=12, S=7, cores=24),
    dict(B=16, N=6, S=4, cores=28, paired=True),
    dict(B=4, N=24, S=4, cores=28),
    dict(B=16, N=6, S=8, cores=28),
    dict(B=4, N=24, S=8, cores=28, paired=True),
    dict(B=1, N=6, S=1, cores=8),
    dict(B=2, N=24, S=7, cores=28, paired=True),
    dict(B=16, N=12, S=4, cores=32, paired=True),
    dict(B=24, N=12, S=4, cores=32, paired=True),
    dict(B=32, N=12, S=4, cores=32, paired=True),
    dict(B=48, N=12, S=4, cores=32, paired=True),
    dict(B=56, N=12, S=4, cores=32, paired=True),
    dict(B=64, N=12, S=4, cores=32, paired=True),
], ids=['TP8-S4', 'TP8-S4-batch5-C', 'TP8-S8', 'TP8-variable', 'TP16-S4', 'TP4-S4', 'TP16-S8', 'TP4-S8', 'TP16-variable', 'TP4-variable', 'TP8-S4-batch2', 'TP8-S4-batch3', 'TP8-S4-batch4', 'TP8-S4-batch6', 'TP8-S4-batch7', 'TP8-S4-batch8'])
@pytest.mark.parametrize('fp8_dtype', [torch.float8_e4m3fn, torch.float8_e5m2], ids=['e4m3', 'e5m2'])
def test_mxfp8_public_matches_bf16(case, monkeypatch, fp8_dtype):
    """Exercise the real entry, not a helper: every returned tensor must match BF16 exactly."""
    import torch_npu
    torch.set_num_threads(8)
    mx, bf16 = _mxfp8_public_pair(case, fp8_dtype=fp8_dtype)
    module = _module()
    # Calling the old preprocessing helper would fail this test immediately.
    def forbidden_helper(*args, **kwargs):
        raise AssertionError('public MX path must execute its compiled entry, not a Python preprocessing helper')
    monkeypatch.setattr(_mxfp8_frontend(), 'dequantize_qkv_mxfp8', forbidden_helper)
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=case['cores'], vector_num=2*case['cores'])
    stream.wait_stream(torch.npu.current_stream())
    checkpoint = _physical_span(mx['checkpoint_state']).cpu().view(torch.uint8).clone()
    with torch.inference_mode(), torch.npu.stream(stream):
        expected = tuple(t.clone() for t in module.mega_recurrent_kda(**bf16))
        actual = module.mega_recurrent_kda(**mx)
        _assert_mxfp8_results(actual, expected, mx)
        assert torch.equal(_physical_span(mx['checkpoint_state']).cpu().view(torch.uint8), checkpoint)
        prepared = module.implementation(case['N'])._mx_qkv_workspaces[mx['qkv_projection_weight'].device]
        torch.testing.assert_close(torch_npu.npu_format_cast(prepared, 2).cpu(),
            _mxfp8_cpu_weight(mx['qkv_projection_weight'], mx['mx_scale']), rtol=0, atol=0, equal_nan=True)


@pytest.mark.npu
@pytest.mark.functional
@pytest.mark.parametrize('fp8_dtype', [torch.float8_e4m3fn, torch.float8_e5m2], ids=['e4m3', 'e5m2'])
def test_mxfp8_graph_replay_reads_current_scale(fp8_dtype):
    """Changing scale after capture must change the result without a new compiled handle."""
    import torch_npu
    torch.set_num_threads(8)
    mx, bf16 = _mxfp8_public_pair(dict(B=40, N=12, S=4, paired=True), fp8_dtype=fp8_dtype)
    module = _module()
    mutable = ('conv_state', 'replay_u', 'replay_k', 'replay_decay')
    initial = {name: _physical_span(mx[name]).clone() for name in mutable}
    def reset(arguments):
        for name in mutable: _physical_span(arguments[name]).copy_(initial[name])
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=32, vector_num=64)
    stream.wait_stream(torch.npu.current_stream())
    with torch.inference_mode(), torch.npu.stream(stream):
        module.mega_recurrent_kda_op(**mx)
        handle = module.implementation(12).compiled_handle(4, mx['hidden_states'].device, fp8_dtype)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            captured = module.mega_recurrent_kda_op(**mx)
        reset(mx); graph.replay(); torch.npu.synchronize()
        reset(bf16); expected = module.mega_recurrent_kda_op(**bf16)
        _assert_mxfp8_results(captured, expected, mx)
        previous = captured[0].clone()
        mx['mx_scale'].view(torch.uint8).sub_(1)
        reference = _mxfp8_cpu_weight(mx['qkv_projection_weight'], mx['mx_scale'])
        bf16['qkv_projection_weight'] = torch_npu.npu_format_cast(reference.npu(), 29)
        reset(mx); graph.replay(); torch.npu.synchronize()
        reset(bf16); expected = module.mega_recurrent_kda_op(**bf16)
        _assert_mxfp8_results(captured, expected, mx)
        assert not torch.equal(captured[0], previous), 'updated scale was not consumed'
        assert module.implementation(12).compiled_handle(4, mx['hidden_states'].device, fp8_dtype) is handle

@pytest.mark.interception
def test_mxfp8_export_covers_all_weight_paths(monkeypatch):
    """The public Native export must include MX entries, not only the old BF16 entries."""
    module = _module()
    entries = []
    def collect(function, *spec):
        entries.append(spec)
        return SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(module.cannbotdsl, 'compile', collect)
    module.export_mega_recurrent_kda()
    assert len(entries) == 27
    mx_entries = [spec for spec in entries if isinstance(spec[-3], module.TensorSpec)]
    assert len(mx_entries) == 18
    assert sorted(int(spec[-3].shape[0]) for spec in mx_entries) == [2304]*6 + [4608]*6 + [9216]*6
    assert all(spec[-3].shape[1] == 224 and spec[-3].dtype == module.dtypes.uint8 for spec in mx_entries)



@pytest.mark.npu
@pytest.mark.functional
@pytest.mark.parametrize('zero_context', [True, False], ids=['zero-context', 'shared-nonzero-checkpoint'])
@pytest.mark.parametrize('fp8_dtype', [torch.float8_e4m3fn, torch.float8_e5m2], ids=['e4m3', 'e5m2'])
def test_mxfp8_original_bf16_accuracy(zero_context, tmp_path, fp8_dtype):
    """A uses MX inputs; B uses the original same-source BF16 QKV, not the decoded control.

    These are the supplied probe's diagnostic budgets (10% relative L2,
    cosine .995), not calibrated model-quality acceptance criteria.
    """
    torch.set_num_threads(8)
    mx, bf16 = _mxfp8_public_pair(dict(B=40, N=12, S=4, paired=True), original_bf16=True, fp8_dtype=fp8_dtype)
    module = _module()
    mutable = ('conv_state', 'replay_u', 'replay_k', 'replay_decay')
    if zero_context:
        for arguments in (mx, bf16):
            arguments['checkpoint_state'].zero_()
            arguments['conv_state'].zero_()
    initial = {name: _physical_span(mx[name]).clone() for name in mutable}
    def reset(arguments):
        for name in mutable: _physical_span(arguments[name]).copy_(initial[name])
    stream = torch.npu.Stream()
    torch.npu.set_stream_limit(stream, cube_num=32, vector_num=64)
    stream.wait_stream(torch.npu.current_stream())
    with torch.inference_mode(), torch.npu.stream(stream):
        reset(bf16)
        control = tuple(t.clone() for t in module.mega_recurrent_kda(**bf16))
        reset(bf16)
        baseline = module.mega_recurrent_kda(**bf16)
        for found, want in zip(baseline, control):
            torch.testing.assert_close(found, want, rtol=0, atol=0, equal_nan=True)
        reset(mx)
        actual = module.mega_recurrent_kda(**mx)
        report = dict(context='zero' if zero_context else 'shared_nonzero_checkpoint',
            format=str(fp8_dtype), source='same original BF16 QKV -> MXFP8', operator='modern mega_recurrent_kda',
            B=40, S=4, TP=8, baseline_repeat_exact=True, budgets=dict(relative_l2=.10, cosine=.995), checks={})
        indices = mx['state_indices'].cpu().long()
        for name, found, want in zip(('out', *mutable), actual, baseline):
            a, b = found.detach().cpu(), want.detach().cpu()
            if name != 'out': a, b = a[indices], b[indices]
            assert torch.equal(torch.isfinite(a), torch.isfinite(b)), name
            finite = torch.isfinite(a)
            if name == 'out': assert finite.all().item()
            a, b = a[finite].double().flatten(), b[finite].double().flatten()
            relative = ((a-b).norm() / b.norm().clamp_min(1e-30)).item()
            denom = a.norm().item()*b.norm().item()
            cosine = a.dot(b).item()/denom if denom else float(torch.equal(a,b))
            passed = relative <= .10 and cosine >= .995
            report['checks'][name] = dict(relative_l2=relative, cosine=cosine, passed=passed)
        report['passed'] = all(check['passed'] for check in report['checks'].values())
        (tmp_path/'accuracy.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        assert report['passed'], report


@pytest.mark.interception
def test_mxfp8_compiled_cache_separates_formats(monkeypatch):
    module = _module()
    impl = module._TPImplementation(12, 8, None, None, None, None)
    calls = []
    def compile_entry(sequence, mxfp8=False):
        calls.append((sequence, mxfp8))
        return object()
    monkeypatch.setattr(impl, '_compile', compile_entry)
    bf16 = impl.compiled_handle(4, 'npu:0')
    e4 = impl.compiled_handle(4, 'npu:0', torch.float8_e4m3fn)
    e5 = impl.compiled_handle(4, 'npu:0', torch.float8_e5m2)
    assert bf16 is not e4 and bf16 is not e5 and e4 is not e5
    assert impl.compiled_handle(4, 'npu:0', True) is e4
    assert impl.compiled_handle(4, 'npu:0', torch.float8_e5m2) is e5
    assert len(calls) == 3


@pytest.mark.parametrize('kind', ['source_dtype', 'rank', 'heads', 'hidden', 'destination_dtype', 'scale_alg', 'device'])
def test_frontend_mxfp8_quantization_metadata(kind):
    q = torch.empty((4608, 7168), dtype=torch.bfloat16, device='meta')
    kwargs = dict(dtype=torch.float8_e5m2)
    if kind == 'source_dtype': q = q.float()
    if kind == 'rank': q = q.view(-1)
    if kind == 'heads': q = q[:128]
    if kind == 'hidden': q = q[:, :7136]
    if kind == 'destination_dtype': kwargs['dtype'] = torch.float16
    if kind == 'scale_alg': kwargs['scale_alg'] = 2
    with pytest.raises((TypeError, ValueError)):
        _mxfp8_frontend().quantize_qkv_mxfp8(q, **kwargs)


@pytest.mark.npu
@pytest.mark.parametrize('dtype,scale_alg,expected,nz', [
    (torch.float8_e4m3fn, None, 0, False),
    (torch.float8_e5m2, None, 1, False),
    (torch.float8_e5m2, 0, 0, False),
    (torch.float8_e5m2, 1, 1, False),
    (torch.float8_e5m2, None, 1, True),
], ids=['e4-default-unchanged','e5-default-nonoverflow','e5-explicit-old','e5-explicit-nonoverflow','e5-source-nz'])
def test_frontend_mxfp8_quantization_policy(dtype, scale_alg, expected, nz):
    import torch_npu
    torch.set_num_threads(8)
    generator = torch.Generator().manual_seed(20261114)
    source = (torch.randn((4608, 7168), generator=generator) * .02).bfloat16()
    nd = source.npu()
    weight = torch_npu.npu_format_cast(nd, 29) if nz else nd
    actual = _mxfp8_frontend().quantize_qkv_mxfp8(weight, dtype=dtype, scale_alg=scale_alg)
    reference = torch_npu.npu_dynamic_mx_quant(nd, dst_type=dtype, block_size=32, scale_alg=expected)
    for found, want in zip(actual, reference):
        assert torch.equal(found.view(torch.uint8).cpu(), want.view(torch.uint8).cpu())
    restored = torch_npu.npu_format_cast(weight, 2) if nz else weight
    assert torch.equal(restored.cpu(), source), 'preparation modified source BF16 weights'
