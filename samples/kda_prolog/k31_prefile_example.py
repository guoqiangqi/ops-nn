#!/usr/bin/env python3
"""K3.1 非 CP prefill 单文件调用示例（C64，默认 B1/N12/D128）。

使用前激活 NPU 环境并 source CANN set_env.sh，在空闲 NPU 上运行：
  python kda_prefill_example.py --dsl-root /path/to/cannbot-dsl_8
  python kda_prefill_example.py --dsl-root /path/to/cannbot-dsl_8 --lengths 8192

仅依赖仓库及其运行环境，不依赖其他自测脚本。首次调用可能需要编译。
接入模型时构造 PrefillInputs，循环外调用 prepare_metadata，再调用
optimized_prefill；返回 KDA 输出、FP32 递推终态及原地写回的 Conv 状态池。
完整原版调用作为精度参考。性能数据见配套 Excel。
"""
from dataclasses import dataclass, replace
import math


@dataclass
class PrefillInputs:
    hidden: object                # BF16 ND [T,7168]
    qkv_weight: object            # BF16 NZ [7168,3*N*128]
    decay_a_weight: object        # BF16 NZ [7168,128]
    decay_b_weight: object        # BF16 NZ [128,N*128]
    beta_weight: object           # BF16 NZ [7168,N]
    conv_weight: object           # BF16 ND [4,3*N*128]
    conv_state: object            # BF16 ND [B+1,10,3*N*128]，槽0为空槽
    a_log: object                 # FP32 [N]
    dt_bias: object               # FP32 [N,128]
    cache_indices: object         # INT32 [B]
    cu_seqlens: object            # INT32 [B+1]
    initial_state_mode: object    # INT32 [B]，0零历史，1读取已有Conv历史
    recurrent_state: object       # FP32 [B,N,128,128]，独立于Conv历史标志


@dataclass
class PrefillMetadata:
    original: object
    prolog: object
    dev: object


def prepare_metadata(inputs: PrefillInputs, template='auto') -> PrefillMetadata:
    """B/S、cu_seqlens、cache_indices 或历史标志变化后，重新构建。"""
    import torch
    from samples.flash_kda.flash_kda_metadata import flash_kda_metadata
    from samples.kda_prolog.kda_prolog_metadata import kda_prolog_metadata
    from samples.flash_kda_dev.flash_kda_dev_metadata import flash_kda_dev_metadata
    heads=inputs.a_log.numel()
    stub=torch.empty((inputs.hidden.shape[0],heads,128),device=inputs.hidden.device,dtype=torch.bfloat16)
    return PrefillMetadata(
        flash_kda_metadata(stub,stub,inputs.recurrent_state,layout_qkv='TND',
                           cu_seqlens=inputs.cu_seqlens,template=template),
        kda_prolog_metadata(inputs.hidden,inputs.qkv_weight,inputs.conv_state,
            inputs.cache_indices,inputs.cu_seqlens,inputs.initial_state_mode),
        flash_kda_dev_metadata(stub,stub,inputs.recurrent_state,'TND',
                              inputs.cu_seqlens,template=template))


def _recipe_conv_silu(qkv, weight, conv_state, cu_seqlens, cache_indices, initial_state_mode):
    """纯 torch 的 causal Conv1D+SiLU，等价于 causal_conv1d_fn(activation='silu')。"""
    import torch
    import torch.nn.functional as F
    state_len = conv_state.shape[1]
    history_len = 3
    mixed = torch.empty_like(qkv)
    for request, (begin, end) in enumerate(zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist())):
        length = end - begin
        if not length:
            continue
        slot = int(cache_indices[request])
        has_initial = int(initial_state_mode[request])
        history = (conv_state[slot, :history_len].clone()
                   if slot > 0 and has_initial
                   else torch.zeros((history_len, qkv.shape[1]), dtype=qkv.dtype, device=qkv.device))
        padded = torch.cat((history, qkv[begin:end]), dim=0).float()
        weight_f = weight.float()
        acc = torch.zeros((length, qkv.shape[1]), dtype=torch.float32, device=qkv.device)
        for tap in range(4):
            acc = acc + padded[tap:tap + length] * weight_f[tap]
        mixed[begin:end] = F.silu(acc).to(qkv.dtype)
        if slot > 0:
            x = qkv[begin:end]
            x_tail = min(length, state_len)
            seq_start = state_len - x_tail
            hist_keep = min(history_len, seq_start)
            old = conv_state[slot].clone()
            old[seq_start:] = x[-x_tail:]
            if hist_keep > 0:
                old[seq_start - hist_keep:seq_start] = history[history_len - hist_keep:history_len]
            conv_state[slot] = old
    return mixed


def original_prefill(inputs: PrefillInputs, metadata: PrefillMetadata, lower_bound=-5.):
    """原版四个 MM、原生 Conv1D 和原版 FlashKDA；Conv 状态池原地写回。"""
    import torch
    from samples.flash_kda.flash_kda import flash_kda
    d=inputs
    heads=d.a_log.numel()
    qkv=d.hidden @ d.qkv_weight
    # cann_ops_transformer 扩展在 torch 2.14 下因 C++20 需求无法 JIT 构建，
    # 这里使用等价的纯 torch causal Conv1D+SiLU 作为参考。
    mixed=_recipe_conv_silu(qkv,d.conv_weight,d.conv_state,d.cu_seqlens,
        d.cache_indices,d.initial_state_mode)
    gate=((d.hidden @ d.decay_a_weight) @ d.decay_b_weight).reshape(-1,heads,128)
    beta=d.hidden @ d.beta_weight
    q,k,v=(part.reshape(-1,heads,128).contiguous() for part in mixed.split(heads*128,dim=-1))
    out,state=flash_kda(q,k,v,g=gate,beta=beta,scale=1/math.sqrt(128),
        initial_state=d.recurrent_state,A_log=d.a_log,dt_bias=d.dt_bias,
        lower_bound=lower_bound,layout_qkv='TND',metadata=metadata.original)
    return out,state,d.conv_state


def optimized_prefill(inputs: PrefillInputs, metadata: PrefillMetadata, lower_bound=-5.):
    """Prolog 输出归一化 Q/K、C64 gate 前缀和激活 beta，再调用最新 Dev。"""
    from samples.kda_prolog.kda_prolog import kda_prolog
    from samples.flash_kda_dev.flash_kda_dev import flash_kda_dev
    d=inputs
    q,k,v,prefix,beta,conv=kda_prolog(d.hidden,d.qkv_weight,d.decay_a_weight,
        d.decay_b_weight,d.beta_weight,d.conv_weight,d.conv_state,d.a_log,d.dt_bias,
        metadata=metadata.prolog,cache_indices=d.cache_indices,cu_seqlens=d.cu_seqlens,
        initial_state_mode=d.initial_state_mode,lower_bound=lower_bound)
    out,state=flash_kda_dev(q,k,v,prefix,beta,1/math.sqrt(128),d.recurrent_state,
        d.a_log,d.dt_bias,lower_bound,'TND',metadata.dev)
    return out,state,conv


def main():
    import argparse
    import gc
    import json
    import os
    from pathlib import Path
    import sys

    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dsl-root',required=True,type=Path)
    parser.add_argument('--lengths',nargs='+',type=int,default=[8192,16384,32768])
    parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--seed',type=int,default=20261118)
    args=parser.parse_args()
    if min(args.lengths)<1:
        parser.error('序列长度必须为正数')
    root=args.dsl_root.resolve()
    if not (root/'samples/flash_kda_dev/flash_kda_dev.py').is_file():
        parser.error('--dsl-root 必须指向包含最新 FlashKDADev 的仓库')
    os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD','0')
    sys.path.insert(0,str(root))
    import torch
    import torch_npu

    torch.npu.set_device(args.device)
    device='npu:%d'%args.device
    stream=torch.npu.Stream()
    torch.npu.set_stream_limit(stream,cube_num=32,vector_num=64)
    with torch.inference_mode(),torch.npu.stream(stream):
        for sequence in args.lengths:
            torch.npu.manual_seed(args.seed)
            def rand(shape,amplitude,dtype=torch.bfloat16):
                return torch.randn(shape,device=device,dtype=dtype).mul_(amplitude)
            def nz(shape,amplitude):
                return torch_npu.npu_format_cast(rand(shape,amplitude),29)
            data=PrefillInputs(
                rand((sequence,7168),.6),nz((7168,4608),7168**-.5),
                nz((7168,128),7168**-.5),nz((128,1536),128**-.5),
                nz((7168,12),7168**-.5),rand((4,4608),.2),rand((2,10,4608),.1),
                torch.linspace(-1,.5,12,device=device,dtype=torch.float32),
                rand((12,128),.3,torch.float32),
                torch.tensor([1],device=device,dtype=torch.int32),
                torch.tensor([0,sequence],device=device,dtype=torch.int32),
                torch.zeros(1,device=device,dtype=torch.int32),
                torch.zeros((1,12,128,128),device=device,dtype=torch.float32))
            print('运行 B=1 S=%d N=12 D=128，C64'%sequence,flush=True)
            metadata=prepare_metadata(data)
            reference=original_prefill(replace(data,conv_state=data.conv_state.clone()),metadata)
            actual=optimized_prefill(replace(data,conv_state=data.conv_state.clone()),metadata)
            torch.npu.synchronize()
            checks={}
            for label,observed,expected in (
                ('output',actual[0],reference[0]),
                ('final_state',actual[1],reference[1]),
                ('conv_cache',actual[2][1],reference[2][1])):
                assert torch.isfinite(observed).all() and torch.isfinite(expected).all(),label
                torch.testing.assert_close(observed.float(),expected.float(),atol=.005,rtol=.005)
                checks[label]=dict(passed=True,max_abs=float((observed.float()-expected.float()).abs().max().item()),
                    bitwise_equal=bool(torch.equal(observed.contiguous().view(torch.uint8),
                                                   expected.contiguous().view(torch.uint8))))
            assert torch.equal(actual[2][0],data.conv_state[0])
            print(json.dumps(dict(B=1,S=sequence,N=12,D=128,C=64,checks=checks,
                full_conv_cache_bitwise_equal=bool(torch.equal(actual[2].view(torch.uint8),reference[2].view(torch.uint8))),
                note='Prolog 与原生Conv一致，滑动窗口整体刷新全部 cache_length 行。'),
                ensure_ascii=False,indent=2),flush=True)
            del data,metadata,reference,actual
            gc.collect()
            torch.npu.empty_cache()


if __name__=='__main__':
    main()
