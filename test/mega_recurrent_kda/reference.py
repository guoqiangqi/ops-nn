"""Inspectable CPU ReplaySSM references, independent of NPU execution.

golden_fp64: FP64 arithmetic with public BF16/FP16/FP32 storage boundaries.
baseline_fp32: faithful transcription of the repository's CPU pytest reference.
Neither function reads captured device data. Buffers passed by callers are not
mutated; returned order is [out, conv_state, replay_u, replay_k, replay_decay].
"""
import torch
import reference_fp64 as cpu_hp
import reference_fp32 as baseline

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
    project=baseline._linear
    conv=t[9].clone()
    qkv=baseline.run_causal_conv1d_silu(project(t[0],t[1],torch.float32),t[8],conv,t[14],t[15]).view(b,s,3,n,128)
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
    scale,lower_bound,rms_norm_eps=map(cpu_hp._fp32_runtime_scalar,(scale,lower_bound,rms_norm_eps))
    b,s,h=t[0].shape;n=t[4].shape[0];f64=torch.float64;bf16=torch.bfloat16
    project=cpu_hp._project
    raw_qkv=project(t[0],t[1],torch.float32)
    qkv,conv=cpu_hp._causal_conv1d_silu(raw_qkv,t[8],t[9],t[14],t[15])
    qkv=qkv.view(b,s,3,n,128)
    q,k,v=(qkv[:,:,i].to(f64) for i in range(3))
    q=q*torch.rsqrt(q.square().sum(-1,keepdim=True)+cpu_hp._QK_RMS_EPSILON_FP32)
    k=k*torch.rsqrt(k.square().sum(-1,keepdim=True)+cpu_hp._QK_RMS_EPSILON_FP32)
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


# PA/TH public reference layout and Commit adapter.
"""CPU FP64 golden and CPU FP32 peer, with the PA/TH ABI around original math.

The original dense formulas in dense_reference.py are preserved; only U's
declared record storage is FP32, as required by the new public contract.
PA slot zero is ordinary data: a temporary one-request pool uses legacy
non-null slot one when calling the existing Conv mathematical helpers.
"""
import torch


@torch.no_grad()
def _run(hidden_states,qkv_projection_weight,decay_projection_a_weight,decay_projection_b_weight,
    beta_projection_weight,output_gate_projection_weight,output_norm_weight,output_projection_weight,
    conv1d_weight,conv_state,checkpoint_state,replay_u,replay_k,replay_decay,state_indices,
    conv_num_accepted_tokens,A_log,dt_bias,scale=128**-.5,lower_bound=-5.,rms_norm_eps=1e-5,
    cu_seqlens=None,max_batch=512,*,fp64=True):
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
    # Convert immutable operands once, rather than recasting the same matrix for
    # every request. Conversions are exact from BF16/FP32 and formulas are unchanged.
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
        for target,value in zip((u,k,decay),result[2:]):target[batch,:,:length].copy_(value[0].transpose(0,1))
    return torch.cat(out).view(hidden_states.shape),conv,u,k,decay


def golden_fp64(*args,**kwargs):return run(*args,**kwargs,fp64=True)
def baseline_fp32(*args,**kwargs):return run(*args,**kwargs,fp64=False)


@torch.no_grad()
def _commit(checkpoint,u,k,decay,accepted,state_indices,*,fp64=True):
    assert all(t.device.type=='cpu' for t in (checkpoint,u,k,decay,accepted,state_indices)), 'CPU reference must never execute on NPU'
    dtype=torch.float64 if fp64 else torch.float32;result=checkpoint.clone()
    for batch,slot in enumerate(state_indices.tolist()):
        current=checkpoint[slot].to(dtype)
        for token in range(int(accepted[batch])):
            current=current*decay[batch,:,token].to(dtype).unsqueeze(-2)+u[batch,:,token].to(dtype).unsqueeze(-1)*k[batch,:,token].to(dtype).unsqueeze(-2)
        result[slot]=current.to(torch.float32)
    return result


def run(*args,**kwargs):
    with torch.device('cpu'):return _run(*args,**kwargs)


def commit(*args,**kwargs):
    with torch.device('cpu'):return _commit(*args,**kwargs)
