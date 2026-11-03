# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# CANN Open Software License Agreement Version 2.0.
"""Torch-only contracts shared by Mega and the independent Commit operator.

Metadata checks also run on Meta/FakeTensor. Real calls validate the complete
integer control packet before compilation or any externally visible writes.
The strict interface intentionally synchronizes; raw AOT symbols are trusted
internal launch ABIs and must not be used with unchecked application inputs.
"""
from __future__ import annotations
import ctypes
import functools
import math
import threading
import torch

def require(condition, message):
    if isinstance(condition, bool):
        if not condition:
            raise ValueError(message)
    else:
        torch._check(condition, lambda: message)

def tensor_metadata(name, tensor, shape, dtype, device):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f'{name} must be a torch.Tensor')
    shape_label = '[max_batch,N,S,128]' if name in ('replay_u', 'replay_k', 'replay_decay') else str(shape)
    require(tensor.ndim == len(shape), f'{name} must have shape {shape_label}')
    for actual, expected in zip(tensor.shape, shape):
        if expected is not None:
            require(actual == expected, f'{name} must have shape {shape_label}')
    label = {torch.float16: 'FP16', torch.float32: 'FP32', torch.bfloat16: 'BF16', torch.int32: 'int32', torch.int64: 'int64'}[dtype]
    if name == 'hidden_states':
        require(tensor.dtype == torch.bfloat16 and tensor.is_contiguous(), 'hidden_states must be contiguous BF16')
    require(tensor.dtype == dtype, f'{name} must have dtype {label}')
    require(tensor.layout == torch.strided, f'{name} must have strided layout')
    require(tensor.is_contiguous(), f'{name} must be contiguous')
    require(tensor.device == device, f'{name} must share the input device')
    require(not tensor.is_neg() and (not tensor.is_conj()), f'{name} must resolve negative/conjugate view bits')

def runtime_scalars(scale, lower_bound, rms_norm_eps):
    values = []
    for name, value in (('scale', scale), ('lower_bound', lower_bound), ('rms_norm_eps', rms_norm_eps)):
        value = float(value)
        narrowed = ctypes.c_float(value).value
        require(math.isfinite(value) and math.isfinite(narrowed), f'{name} must be finite and representable as FP32')
        values.append(narrowed)
    require(-5.0 <= float(lower_bound) <= 0.0, 'lower_bound must be in [-5,0]')
    require(float(rms_norm_eps) > 0.0 and values[2] > 0.0, 'rms_norm_eps must be finite and positive after FP32 conversion')
    require(values[2] >= float.fromhex('0x1.0p-126'), 'rms_norm_eps must be a normal FP32 value (>= 2**-126); subnormal epsilon is flushed to zero')
    return tuple(values)

def pa_tensor(name,tensor,shape,dtype,device):
    if not isinstance(tensor,torch.Tensor):raise TypeError(f'{name} must be a torch.Tensor')
    require(tensor.ndim==len(shape),f'{name} must have shape {shape}')
    for actual,expected in zip(tensor.shape,shape):
        if expected is not None:require(actual==expected,f'{name} must have shape {shape}')
    require(tensor.dtype==dtype,f'{name} must have dtype {dtype}')
    require(tensor.layout==torch.strided and tensor.device==device,f'{name} must share input device and strided layout')
    expected=1
    for axis in range(tensor.ndim-1,0,-1):
        require(tensor.stride(axis)==expected,f'{name} only axis 0 may be non-contiguous')
        expected=expected*tensor.shape[axis]
    require(tensor.stride(0)>=expected,f'{name} axis-0 stride must not overlap PA blocks')
    require(not tensor.is_neg() and not tensor.is_conj(),f'{name} must resolve view bits')


def _records(a,batch,heads,device):
    mb=a.get('max_batch',512)
    require(isinstance(mb,int) and not isinstance(mb,bool) and mb>0,'max_batch must be a positive integer')
    require((batch>0)&(batch<=mb),'batch must be in [1,max_batch]')
    u=a['replay_u']
    if not isinstance(u,torch.Tensor):raise TypeError('replay_u must be a torch.Tensor')
    require(u.ndim==4,'replay_u must be [max_batch,N,S,128]')
    capacity=u.shape[2];require(capacity>0,'record S capacity must be positive')
    for name,dt in (('replay_u',torch.float32),('replay_k',torch.float16),('replay_decay',torch.float32)):
        tensor_metadata(name,a[name],(mb,heads,capacity,128),dt,device)
    return capacity


def mega_metadata(a):
    x=a['hidden_states']
    if not isinstance(x,torch.Tensor):raise TypeError('hidden_states must be a torch.Tensor')
    require(x.ndim in (2,3),'hidden_states must be BSH or TH')
    cu=a.get('cu_seqlens')
    if x.ndim==3:
        require(cu is None,'cu_seqlens must be None for BSH input')
        batch,sequence,width=x.shape
        require(sequence>0,'BSH S must be positive')
    else:
        if not isinstance(cu,torch.Tensor):raise TypeError('cu_seqlens is required for TH input')
        require(cu.ndim==1 and cu.shape[0]>=2,'cu_seqlens must be [B+1]')
        require(cu.dtype in (torch.int32,torch.int64),'cu_seqlens must be int32 or int64')
        tensor_metadata('cu_seqlens',cu,cu.shape,cu.dtype,x.device)
        batch=cu.shape[0]-1;width=x.shape[1]
        require(x.shape[0]>0,'TH token count must be positive')
    require(width==7168,'hidden_states requires H=7168')
    tensor_metadata('hidden_states',x,x.shape,torch.bfloat16,x.device)
    beta=a['beta_projection_weight']
    if not isinstance(beta,torch.Tensor):raise TypeError('beta_projection_weight must be a torch.Tensor')
    require(beta.ndim==2,'beta_projection_weight must be [N,H]')
    n=beta.shape[0];require((n==6)|(n==12)|(n==24),'TP4/8/16 requires N=24/12/6')
    p=n*128;device=x.device
    entries=[('qkv_projection_weight',(3*p,7168),torch.bfloat16),('decay_projection_a_weight',(128,7168),torch.bfloat16),
        ('decay_projection_b_weight',(p,128),torch.bfloat16),('beta_projection_weight',(n,7168),torch.bfloat16),
        ('output_gate_projection_weight',(p,7168),torch.bfloat16),('output_norm_weight',(128,),torch.float32),
        ('output_projection_weight',(7168,p),torch.bfloat16),('state_indices',(batch,),torch.int32),
        ('conv_num_accepted_tokens',(batch,),torch.int32),('A_log',(n,),torch.float32),('dt_bias',(n,128),torch.float32)]
    for name,shape,dt in entries:tensor_metadata(name,a[name],shape,dt,device)
    conv=a['conv_state'];checkpoint=a['checkpoint_state']
    pa_tensor('conv_state',conv,(None,None,3*p),torch.bfloat16,device)
    pa_tensor('checkpoint_state',checkpoint,(conv.shape[0],n,128,128),torch.float32,device)
    require(conv.shape[0]>0 and conv.shape[1]>=3,'PA block count must be positive and conv L >= 3')
    capacity=_records(a,batch,n,device)
    if x.ndim==3:
        require(capacity>=x.shape[1],'replay capacity must cover BSH S')
        require(conv.shape[1]>=x.shape[1]+2,'conv_state L must be >= S+2')
    w=a['conv1d_weight']
    if not isinstance(w,torch.Tensor):raise TypeError('conv1d_weight must be a torch.Tensor')
    require(tuple(w.shape) in ((4,3*p),(3,n,4,128),(3,4,128)),'invalid conv1d_weight shape')
    tensor_metadata('conv1d_weight',w,w.shape,torch.bfloat16,device)
    runtime_scalars(a['scale'],a['lower_bound'],a['rms_norm_eps'])
    for name in ('conv_state','replay_u','replay_k','replay_decay'):
        require(not a[name].requires_grad,f'{name} is an inference-only writable buffer')
    return {name:value for name,value in a.items() if isinstance(value,torch.Tensor)}


def commit_metadata(a):
    checkpoint=a['checkpoint_state']
    if not isinstance(checkpoint,torch.Tensor):raise TypeError('checkpoint_state must be a torch.Tensor')
    require(checkpoint.ndim==4,'checkpoint_state must be [block_num,N,128,128]')
    blocks,heads=checkpoint.shape[:2];device=checkpoint.device
    require((blocks>0)&(heads>0),'PA block count and heads must be positive')
    pa_tensor('checkpoint_state',checkpoint,(blocks,heads,128,128),torch.float32,device)
    idx=a['state_indices']
    if not isinstance(idx,torch.Tensor):raise TypeError('state_indices must be a torch.Tensor')
    require(idx.ndim==1,'state_indices must be [B]');batch=idx.shape[0]
    tensor_metadata('state_indices',idx,(batch,),torch.int32,device)
    tensor_metadata('num_accepted_tokens',a['num_accepted_tokens'],(batch,),torch.int32,device)
    _records(a,batch,heads,device)
    block=a['block_num'];require(block is None or isinstance(block,int) and not isinstance(block,bool) and block in (8,24,28,32),'block_num must be one of (8,24,28,32) or None')
    require(not checkpoint.requires_grad,'checkpoint_state is an inference-only writable buffer')
    return {name:value for name,value in a.items() if isinstance(value,torch.Tensor)}


def _bounded(values,low,high,name,message=None):
    if any(v<low or v>high for v in values):raise ValueError(message or f'{name} values must be in [{low},{high}]')


def validate_mega_values(a):
    batch=a['state_indices'].numel();x=a['hidden_states']
    if x.ndim==3:prefix=[i*x.shape[1] for i in range(batch+1)]
    else:prefix=a['cu_seqlens'].detach().cpu().tolist()
    tokens=x.numel()//7168
    require(prefix[0]==0 and prefix[-1]==tokens,'cu_seqlens must start at 0 and end at T')
    require(all(x<y for x,y in zip(prefix,prefix[1:])),'cu_seqlens must be strictly increasing; every sequence length must be positive')
    require(tokens<2**31,'token count exceeds int32 cu_seqlens capacity')
    lengths=[y-x for x,y in zip(prefix,prefix[1:])]
    require(max(lengths)<=a['replay_u'].shape[2],'replay S capacity must cover every sequence length')
    require(max(lengths)+2<=a['conv_state'].shape[1],'conv_state L must cover every sequence length + 2')
    indices=a['state_indices'].detach().cpu().tolist()
    _bounded(indices,0,a['conv_state'].shape[0]-1,'state_indices')
    require(len(indices)==len(set(indices)),'state_indices must be distinct across batch, including slot 0')
    counts=a['conv_num_accepted_tokens'].detach().cpu().tolist()
    _bounded(counts,0,a['conv_state'].shape[1]-2,'conv_num_accepted_tokens')
    return prefix


def validate_commit_values(a):
    indices=a['state_indices'].detach().cpu().tolist()
    _bounded(indices,0,a['checkpoint_state'].shape[0]-1,'state_indices')
    require(len(indices)==len(set(indices)),'state_indices must be distinct across batch')
    _bounded(a['num_accepted_tokens'].detach().cpu().tolist(),0,a['replay_u'].shape[2],'num_accepted_tokens')


# validate_aliases is inserted by the builder.
def validate_aliases(tensors, writable):
    spans = {}
    for name, tensor in tensors.items():
        require(tensor.device.type != 'meta', 'physical alias validation requires real tensors')
        start = tensor.data_ptr();size = tensor.numel() * tensor.element_size()
        if name in ('conv_state', 'checkpoint_state'):
            width = tensor[0].numel() * tensor.element_size()
            ranges = [(start + i*tensor.stride(0)*tensor.element_size(), start + i*tensor.stride(0)*tensor.element_size()+width) for i in range(tensor.shape[0])]
        else:
            if tensor.device.type in ('npu', 'privateuseone'):
                import torch_npu
                if torch_npu.get_npu_format(tensor)==29:size=int(torch_npu.get_storage_size(tensor))*tensor.element_size()
            ranges=[(start,start+size)]
        spans[name]=ranges
    names=tuple(tensors)
    for i,left in enumerate(names):
        for right in names[i+1:]:
            if left not in writable and right not in writable:continue
            if tensors[left].device != tensors[right].device:continue
            x=y=0;a=spans[left];b=spans[right]
            while x<len(a) and y<len(b):
                if a[x][0]<b[y][1] and b[y][0]<a[x][1]:raise ValueError(f'writable buffer overlap: {left} and {right}')
                if a[x][1]<=b[y][0]:x+=1
                else:y+=1

_CALL_LOCK = threading.RLock()
_PENDING = {'event': None, 'keep': None}

def serialized(function):

    @functools.wraps(function)
    def checked(*args, **kwargs):
        ref = args[0] if args else kwargs.get('hidden_states', kwargs.get('checkpoint_state'))
        if not isinstance(ref, torch.Tensor) or ref.device.type not in ('npu', 'privateuseone'):
            return function(*args, **kwargs)
        device = ref.device
        with torch.npu.device(device):
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError('strict KDA validation does not support NPU graph capture; use uncaptured checked calls')
            with _CALL_LOCK:
                if _PENDING['event'] is not None:
                    _PENDING['event'].synchronize()
                    _PENDING['event'] = None
                    _PENDING['keep'] = None
                result = None
                try:
                    result = function(*args, **kwargs)
                    return result
                finally:
                    event = torch.npu.Event()
                    event.record(torch.npu.current_stream(device))
                    _PENDING['event'] = event
                    _PENDING['keep'] = (args, kwargs, result)
    return checked

def real_boundary(tensors, writable):
    for name, tensor in tensors.items():
        require(tensor.device.type in ('npu', 'privateuseone'), f'{name} requires NPU inputs')
        require(type(tensor) is torch.Tensor, f'{name} must be an exact Tensor; detach Parameter inputs')
    validate_aliases(tensors, writable)
    import torch_npu
    nz_weights=('qkv_projection_weight','decay_projection_a_weight','decay_projection_b_weight','beta_projection_weight','output_gate_projection_weight','output_projection_weight')
    for name,tensor in tensors.items():
        if name not in nz_weights:require(torch_npu.get_npu_format(tensor) in (0,2),f'{name} requires ND storage; PA addressing does not support blocked physical formats')
    if 'hidden_states' in tensors:
        import cannbotdsl
        for name in ('qkv_projection_weight', 'decay_projection_a_weight', 'decay_projection_b_weight', 'beta_projection_weight', 'output_gate_projection_weight', 'output_projection_weight'):
            require(torch_npu.get_npu_format(tensors[name]) == 29, f'{name} requires BF16 FRACTAL_NZ storage')
        ref = tensors['hidden_states']
        hardware = torch.npu.get_device_properties(ref.device)
        info = cannbotdsl.get_platform_info(stream=torch.npu.current_stream(ref.device))
        available = min(int(hardware.cube_core_num), int(info.cube_core_num), int(hardware.vector_core_num) // 2, int(info.vector_core_num) // 2)
        require(available >= 32 or available in (8, 16, 24, 28), f'AIC quota {available} is not supported; use 8/16/24/28/32 or a full stream with at least 32 AIC and 64 AIV')
