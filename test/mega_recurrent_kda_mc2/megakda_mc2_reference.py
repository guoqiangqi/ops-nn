# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU arithmetic from the pinned _8 MegaKDA reference, with a batched PA wrapper."""

import torch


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


CONV_KERNEL_SIZE=4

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
def _commit_reference_impl(checkpoint,u,k,decay,accepted,state_indices,*,fp64=True):
    assert all(t.device.type=='cpu' for t in (checkpoint,u,k,decay,accepted,state_indices)), 'CPU reference must never execute on NPU'
    dtype=torch.float64 if fp64 else torch.float32;result=checkpoint.clone()
    for batch,slot in enumerate(state_indices.tolist()):
        current=checkpoint[slot].to(dtype)
        for token in range(int(accepted[batch])):
            current=current*decay[slot,:,token].to(dtype).unsqueeze(-2)+u[slot,:,token].to(dtype).unsqueeze(-1)*k[slot,:,token].to(dtype).unsqueeze(-2)
        result[slot]=current.to(torch.float32)
    return result



def megakda_bsh_reference(inputs):
    """Return the CPU partial output and updated PA pools for one BSH call."""
    (hidden, qkv, decay_a, decay_b, beta, gate, norm, projection, conv_weight,
     conv, checkpoint, u, k, decay, indices, conv_counts, a_log, dt_bias,
     scale, bound, eps) = inputs
    tensors = inputs[:18]
    if any(t.device.type != 'cpu' for t in tensors):
        raise ValueError('The MegaKDA reference requires CPU tensors')
    batch, seq, _ = hidden.shape
    heads = beta.shape[0]
    slots = indices.to(torch.int64)
    if slots.numel() != batch or slots.unique().numel() != batch:
        raise ValueError('Reference requires one distinct pool slot per request')
    # The dense arithmetic helper reserves slot 0. Remap every real slot,
    # including actual PA block 0, to compact slots 1..B for that helper.
    dense_conv = torch.cat((torch.zeros_like(conv[:1]), conv.index_select(0, slots)), dim=0)
    taps = conv_weight
    if taps.shape != (4, 3 * heads * 128):
        if taps.ndim == 3:
            taps = taps[:, None].expand(3, heads, 4, 128)
        taps = taps.permute(2, 0, 1, 3).reshape(4, 3 * heads * 128)
    with torch.device('cpu'):
        output, new_conv, *records = _dense_golden_fp64(
            hidden, qkv, decay_a, decay_b, beta, gate, norm, projection, taps, dense_conv,
            checkpoint.index_select(0, slots), u, k, decay,
            torch.arange(1, batch + 1, dtype=torch.int32), conv_counts, a_log, dt_bias, scale, bound, eps)
    next_conv = conv.clone()
    next_conv.index_copy_(0, slots, new_conv[1:])
    next_records = [record.clone() for record in (u, k, decay)]
    for target, value in zip(next_records, records):
        target[:, :, :seq].index_copy_(0, slots, value.transpose(1, 2))
    return output, next_conv, *next_records


def commit_reference(checkpoint, u, k, decay, accepted, indices):
    return _commit_reference_impl(checkpoint, u, k, decay, accepted, indices)


def reduce_scatter_reference(partial, rank, world, dist):
    """Sum BF16 rank projections in FP64 over the default CPU Gloo group."""
    local_batch, tail = partial.shape[0] // world, partial.shape[1:]
    if partial.device.type != 'cpu' or partial.shape[0] % world:
        raise ValueError('CPU reference requires evenly split rank-major BSH')
    if not 0 <= rank < world:
        raise ValueError('Invalid local rank')
    local = torch.empty((local_batch, *tail), dtype=torch.bfloat16, device='cpu')
    for destination in range(world):
        shard = partial[destination * local_batch:(destination + 1) * local_batch].to(torch.float64)
        dist.reduce(shard, dst=destination, op=dist.ReduceOp.SUM)
        if destination == rank:
            local.copy_(shard)
    return local
