# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Mega KDA 公开入口、参数检查、编译缓存与导出。"""

from __future__ import annotations
import cannbotdsl
import ctypes
import functools
import math
import sys
import threading
import torch
from cannbotdsl import TensorSpec, dtypes
from cannbotdsl.aot import export
from types import ModuleType
if __package__:
    from .mega_recurrent_kda_common import (
        BETA_TILE, CONV_KERNEL, D, HIDDEN_SIZE, MODEL_HEAD_COUNT, MX_GROUP, S4_SEQUENCE_LENGTH,
        S8_SEQUENCE_LENGTH, TILE, TP16_HEADS, TP16_TP_DEGREE, TP4_HEADS, TP4_TP_DEGREE,
        TP8_HEADS, TP8_TP_DEGREE, _mega_workspace_views, _pack_conv_weights, _physical_span,
    )
else:
    from mega_recurrent_kda_common import (
        BETA_TILE, CONV_KERNEL, D, HIDDEN_SIZE, MODEL_HEAD_COUNT, MX_GROUP, S4_SEQUENCE_LENGTH,
        S8_SEQUENCE_LENGTH, TILE, TP16_HEADS, TP16_TP_DEGREE, TP4_HEADS, TP4_TP_DEGREE,
        TP8_HEADS, TP8_TP_DEGREE, _mega_workspace_views, _pack_conv_weights, _physical_span,
    )
if __package__:
    from .mega_recurrent_kda_schedule import TP8ProjectionPipelineKernel, VALID_CORES, TP4TPOptimizedKernel, TP4VariableLengthKDAKernel, TP8S4OptimizedKernel, TP8TPOptimizedKernel, TP8VariableLengthKDAKernel, TP16TPOptimizedKernel, TP16VariableLengthKDAKernel, _preactivate_decay, _tp4_plan, _tp4_plan_s4, _tp8_plan, _tp8_plan_s4, _tp8_s8_schedule_selector, _tp16_plan, _tp16_plan_s4
else:
    from mega_recurrent_kda_schedule import TP8ProjectionPipelineKernel, VALID_CORES, TP4TPOptimizedKernel, TP4VariableLengthKDAKernel, TP8S4OptimizedKernel, TP8TPOptimizedKernel, TP8VariableLengthKDAKernel, TP16TPOptimizedKernel, TP16VariableLengthKDAKernel, _preactivate_decay, _tp4_plan, _tp4_plan_s4, _tp8_plan, _tp8_plan_s4, _tp8_s8_schedule_selector, _tp16_plan, _tp16_plan_s4


SUPPORTED_HEAD_COUNTS = (TP16_HEADS, TP8_HEADS, TP4_HEADS)
_MX_FORMATS = {torch.float8_e4m3fn: dtypes.float8_e4m3fn, torch.float8_e5m2: dtypes.float8_e5m2}

# 固定长度融合路径与支持的 AIC 配额


def _shared_kda_call_state():
    """在独立加载的 KDA 模块之间共享调用锁和事件状态。"""
    key = "_cannbotdsl_kda_call_state"
    state = sys.modules.get(key)
    if state is None:
        candidate = ModuleType(key)
        candidate.call_lock = threading.RLock()
        candidate.pending = {"event": None, "keep": None}
        state = sys.modules.setdefault(key, candidate)
    return state

_kda_call_state=_shared_kda_call_state()
_call_lock=_kda_call_state.call_lock
_pending=_kda_call_state.pending


class InputValidation:
    """负责参数和存储约束校验。"""

    @staticmethod
    def require(condition, message):
        if isinstance(condition, bool):
            if not condition:
                raise ValueError(message)
        else:
            torch._check(condition, lambda: message)

    @staticmethod
    def tensor_metadata(name, tensor, shape, dtype, device):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'{name} must be a torch.Tensor')
        shape_label = {
            'hidden_states': '[B,seq_len,H] or [total_tokens,H]',
            'qkv_projection_weight': '[3*P,H]',
            'decay_projection_a_weight': '[D,H]',
            'decay_projection_b_weight': '[P,D]',
            'beta_projection_weight': '[N,H]',
            'output_gate_projection_weight': '[P,H]',
            'output_norm_weight': '[D]',
            'output_projection_weight': '[H,P]',
            'state_indices': '[B]',
            'conv_num_accepted_tokens': '[B]',
            'num_accepted_tokens': '[B]',
            'A_log': '[N]',
            'dt_bias': '[N,D]',
            'cu_seqlens': '[B+1]',
            'conv1d_weight': '[4,3*P], [3,N,4,D], or [3,4,D]',
            'replay_u': '[block_num,N,S,D]',
            'replay_k': '[block_num,N,S,D]',
            'replay_decay': '[block_num,N,S,D]',
        }.get(name, str(shape))
        InputValidation.require(tensor.ndim == len(shape), f'{name} must have shape {shape_label}')
        for actual, expected in zip(tensor.shape, shape):
            if expected is not None:
                InputValidation.require(actual == expected, f'{name} must have shape {shape_label}')
        label = {torch.float16: 'FP16', torch.float32: 'FP32', torch.bfloat16: 'BF16',
                 torch.int32: 'int32', torch.int64: 'int64'}.get(dtype, str(dtype))
        if name == 'hidden_states':
            InputValidation.require(tensor.dtype == torch.bfloat16 and tensor.is_contiguous(), 'hidden_states must be contiguous BF16')
        InputValidation.require(tensor.dtype == dtype, f'{name} must have dtype {label}')
        InputValidation.require(tensor.layout == torch.strided, f'{name} must have strided layout')
        InputValidation.require(tensor.is_contiguous(), f'{name} must be contiguous')
        InputValidation.require(tensor.device == device, f'{name} must share the input device')
        InputValidation.require(not tensor.is_neg() and (not tensor.is_conj()), f'{name} must resolve negative/conjugate view bits')

    @staticmethod
    def runtime_scalars(scale, lower_bound, rms_norm_eps):
        values = []
        for name, value in (('scale', scale), ('lower_bound', lower_bound), ('rms_norm_eps', rms_norm_eps)):
            value = float(value)
            narrowed = ctypes.c_float(value).value
            InputValidation.require(math.isfinite(value) and math.isfinite(narrowed), f'{name} must be finite and representable as FP32')
            values.append(narrowed)
        InputValidation.require(-5.0 <= float(lower_bound) <= 0.0, 'lower_bound must be in [-5,0]')
        InputValidation.require(float(rms_norm_eps) > 0.0 and values[2] > 0.0, 'rms_norm_eps must be finite and positive after FP32 conversion')
        InputValidation.require(values[2] >= float.fromhex('0x1.0p-126'), 'rms_norm_eps must be a normal FP32 value (>= 2**-126); subnormal epsilon is flushed to zero')
        return tuple(values)

    @staticmethod
    def state_pool_metadata(name, tensor, shape, dtype, device):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'{name} must be a torch.Tensor')
        shape_label = '[block_num,L,3*P]' if name == 'conv_state' else '[block_num,N,D,D]' if name == 'checkpoint_state' else '[block_num,N,S,D]'
        InputValidation.require(tensor.ndim == len(shape), f'{name} must have shape {shape_label}')
        for actual, expected in zip(tensor.shape, shape):
            if expected is not None:
                InputValidation.require(actual == expected, f'{name} must have shape {shape_label}')
        InputValidation.require(tensor.dtype == dtype, f'{name} must have dtype {dtype}')
        InputValidation.require(tensor.layout == torch.strided and tensor.device == device, f'{name} must share input device and strided layout')
        expected = 1
        for axis in range(tensor.ndim - 1, 0, -1):
            InputValidation.require(tensor.stride(axis) == expected, f'{name} only axis 0 may be non-contiguous')
            expected = expected * tensor.shape[axis]
        InputValidation.require(tensor.stride(0) >= expected, f'{name} axis-0 stride must not overlap paged-state blocks')
        InputValidation.require(not tensor.is_neg() and (not tensor.is_conj()), f'{name} must resolve view bits')

    @staticmethod
    def _records(a,batch,heads,device):
        u=a['replay_u']
        if not isinstance(u,torch.Tensor):
            raise TypeError('replay_u must be a torch.Tensor')
        InputValidation.require(u.ndim==4,'replay_u must be [block_num,N,S,D]')
        blocks=a['checkpoint_state'].shape[0]
        InputValidation.require((blocks>0)&(batch>0)&(batch<=blocks),'batch must be in [1,block_num]')
        capacity=u.shape[2]
        InputValidation.require(capacity>0,'record S capacity must be positive')
        for name,dtype in (('replay_u',torch.float32),('replay_k',torch.float16),('replay_decay',torch.float32)):
            InputValidation.state_pool_metadata(name,a[name],(blocks,heads,capacity,D),dtype,device)
        return capacity

    @staticmethod
    def mega_metadata(a):
        x = a['hidden_states']
        if not isinstance(x, torch.Tensor):
            raise TypeError('hidden_states must be a torch.Tensor')
        InputValidation.require(x.ndim in (2, 3), 'hidden_states must be BSH or TH')
        cu = a.get('cu_seqlens')
        if x.ndim == 3:
            InputValidation.require(cu is None, 'cu_seqlens must be None for BSH input')
            batch, sequence, width = x.shape
            InputValidation.require(sequence > 0, 'BSH seq_len must be positive')
        else:
            if not isinstance(cu, torch.Tensor):
                raise TypeError('cu_seqlens is required for TH input')
            InputValidation.require(cu.ndim == 1 and cu.shape[0] >= 2, 'cu_seqlens must be [B+1]')
            InputValidation.require(cu.dtype in (torch.int32, torch.int64), 'cu_seqlens must be int32 or int64')
            InputValidation.tensor_metadata('cu_seqlens', cu, cu.shape, cu.dtype, x.device)
            batch = cu.shape[0] - 1
            width = x.shape[1]
            InputValidation.require(x.shape[0] > 0, 'TH token count must be positive')
        InputValidation.require(width == HIDDEN_SIZE, 'hidden_states requires H=7168')
        InputValidation.tensor_metadata('hidden_states', x, x.shape, torch.bfloat16, x.device)
        beta = a['beta_projection_weight']
        if not isinstance(beta, torch.Tensor):
            raise TypeError('beta_projection_weight must be a torch.Tensor')
        InputValidation.require(beta.ndim == 2, 'beta_projection_weight must be [N,H]')
        n = beta.shape[0]
        InputValidation.require((n == TP16_HEADS) | (n == TP8_HEADS) | (n == TP4_HEADS), 'TP4/8/16 requires N=24/12/6')
        p = n * D
        device = x.device
        qkv = a['qkv_projection_weight']
        if not isinstance(qkv, torch.Tensor):
            raise TypeError('qkv_projection_weight must be a torch.Tensor')
        mx_scale = a.get('mx_scale')
        if qkv.dtype == torch.bfloat16:
            InputValidation.require(mx_scale is None, 'BF16 qkv_projection_weight requires mx_scale=None')
        elif qkv.dtype in _MX_FORMATS:
            if not isinstance(mx_scale, torch.Tensor):
                raise TypeError('MXFP8 qkv_projection_weight requires Tensor mx_scale')
            InputValidation.require(x.ndim == 3, 'A16W8 requires BSH input')
            InputValidation.require(n == TP8_HEADS, 'A16W8 requires TP8')
            InputValidation.require((sequence == S4_SEQUENCE_LENGTH) | (sequence == S8_SEQUENCE_LENGTH),
                                    'A16W8 requires S=4 or S=8')
            InputValidation.require((batch % TP8_TP_DEGREE == 0) & (batch >= TP8_TP_DEGREE)
                                    & (batch <= 16 * TP8_TP_DEGREE), 'A16W8 requires TP8 model batch 1 to 16')
            InputValidation.require(mx_scale.dtype in (torch.uint8, torch.float8_e8m0fnu),
                                    'mx_scale requires E8M0 or uint8 exponent bytes')
            groups = HIDDEN_SIZE // MX_GROUP
            scale_shape = (3 * p, groups // 2, 2) if mx_scale.ndim == 3 else (3 * p, groups)
            InputValidation.tensor_metadata('mx_scale', mx_scale, scale_shape, mx_scale.dtype, device)
            InputValidation.require(not qkv.requires_grad and not mx_scale.requires_grad, 'A16W8 is inference-only')
        else:
            raise TypeError('qkv_projection_weight requires BF16, E4M3 or E5M2')
        entries = [('qkv_projection_weight', (3 * p, HIDDEN_SIZE), qkv.dtype), ('decay_projection_a_weight', (D, HIDDEN_SIZE), torch.bfloat16), ('decay_projection_b_weight', (p, D), torch.bfloat16), ('beta_projection_weight', (n, HIDDEN_SIZE), torch.bfloat16), ('output_gate_projection_weight', (p, HIDDEN_SIZE), torch.bfloat16), ('output_norm_weight', (D,), torch.float32), ('output_projection_weight', (HIDDEN_SIZE, p), torch.bfloat16), ('state_indices', (batch,), torch.int32), ('conv_num_accepted_tokens', (batch,), torch.int32), ('A_log', (n,), torch.float32), ('dt_bias', (n, D), torch.float32)]
        for name, shape, dt in entries:
            InputValidation.tensor_metadata(name, a[name], shape, dt, device)
        conv = a['conv_state']
        checkpoint = a['checkpoint_state']
        InputValidation.state_pool_metadata('conv_state', conv, (None, None, 3 * p), torch.bfloat16, device)
        InputValidation.state_pool_metadata('checkpoint_state', checkpoint, (conv.shape[0], n, D, D), torch.float32, device)
        InputValidation.require(conv.shape[0] > 0 and conv.shape[1] >= 3, 'paged-state block count must be positive and conv L >= 3')
        capacity = InputValidation._records(a, batch, n, device)
        if x.ndim == 3:
            InputValidation.require(capacity >= x.shape[1], 'replay S capacity must cover BSH seq_len')
            InputValidation.require(conv.shape[1] >= x.shape[1] + 2, 'conv_state L must be >= seq_len+2')
        w = a['conv1d_weight']
        if not isinstance(w, torch.Tensor):
            raise TypeError('conv1d_weight must be a torch.Tensor')
        InputValidation.require(tuple(w.shape) in ((CONV_KERNEL, 3 * p), (3, n, CONV_KERNEL, D), (3, CONV_KERNEL, D)), 'invalid conv1d_weight shape')
        InputValidation.tensor_metadata('conv1d_weight', w, w.shape, torch.bfloat16, device)
        InputValidation.runtime_scalars(a['scale'], a['lower_bound'], a['rms_norm_eps'])
        for name in ('conv_state', 'replay_u', 'replay_k', 'replay_decay'):
            InputValidation.require(not a[name].requires_grad, f'{name} is an inference-only writable buffer')
        return {name: value for name, value in a.items() if isinstance(value, torch.Tensor)}

    @staticmethod
    def validate_mega_values(a):
        batch = a['state_indices'].numel()
        x = a['hidden_states']
        if x.ndim == 3:
            prefix = [i * x.shape[1] for i in range(batch + 1)]
        else:
            prefix = a['cu_seqlens'].detach().cpu().tolist()
        if torch.npu.is_current_stream_capturing():
            return prefix
        tokens = x.numel() // HIDDEN_SIZE
        InputValidation.require(prefix[0] == 0 and prefix[-1] == tokens, 'cu_seqlens must start at 0 and end at T')
        InputValidation.require(all((x < y for x, y in zip(prefix, prefix[1:]))), 'cu_seqlens must be strictly increasing; every sequence length must be positive')
        InputValidation.require(tokens < 2 ** 31, 'token count exceeds int32 cu_seqlens capacity')
        lengths = [y - x for x, y in zip(prefix, prefix[1:])]
        InputValidation.require(max(lengths) <= a['replay_u'].shape[2], 'replay S capacity must cover every sequence length')
        InputValidation.require(max(lengths) + 2 <= a['conv_state'].shape[1], 'conv_state L must cover every sequence length + 2')
        return prefix

    @staticmethod
    def validate_aliases(tensors, writable):
        spans = {}
        for name, tensor in tensors.items():
            InputValidation.require(tensor.device.type != 'meta', 'physical alias validation requires real tensors')
            start = tensor.data_ptr()
            size = tensor.numel() * tensor.element_size()
            if name in ('conv_state','checkpoint_state','replay_u','replay_k','replay_decay'):
                width = tensor[0].numel() * tensor.element_size()
                ranges = [(start + i * tensor.stride(0) * tensor.element_size(), start + i * tensor.stride(0) * tensor.element_size() + width) for i in range(tensor.shape[0])]
            else:
                if tensor.device.type in ('npu', 'privateuseone'):
                    import torch_npu
                    if torch_npu.get_npu_format(tensor) == 29:
                        size = int(torch_npu.get_storage_size(tensor)) * tensor.element_size()
                ranges = [(start, start + size)]
            spans[name] = ranges
        names = tuple(tensors)
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                if left not in writable and right not in writable:
                    continue
                if tensors[left].device != tensors[right].device:
                    continue
                x = y = 0
                a = spans[left]
                b = spans[right]
                while x < len(a) and y < len(b):
                    if a[x][0] < b[y][1] and b[y][0] < a[x][1]:
                        raise ValueError(f'writable buffer overlap: {left} and {right}')
                    if a[x][1] <= b[y][0]:
                        x += 1
                    else:
                        y += 1


    @staticmethod
    def real_boundary(tensors, writable):
        for name, tensor in tensors.items():
            InputValidation.require(tensor.device.type in ('npu', 'privateuseone'), f'{name} requires NPU inputs')
            InputValidation.require(type(tensor) is torch.Tensor, f'{name} must be an exact Tensor; detach Parameter inputs')
        InputValidation.validate_aliases(tensors, writable)
        import torch_npu
        nz_weights = ('qkv_projection_weight', 'decay_projection_a_weight', 'decay_projection_b_weight', 'beta_projection_weight', 'output_gate_projection_weight', 'output_projection_weight')
        if 'mx_scale' in tensors:
            nz_weights = nz_weights[1:]
        for name, tensor in tensors.items():
            if name not in nz_weights:
                InputValidation.require(torch_npu.get_npu_format(tensor) in (0, 2), f'{name} requires ND storage; paged-state addressing does not support blocked physical formats')
        if 'hidden_states' in tensors:
            for name in nz_weights:
                InputValidation.require(torch_npu.get_npu_format(tensors[name]) == 29, f'{name} requires BF16 FRACTAL_NZ storage')
            return resolve_core_count(tensors['hidden_states'])


class KDAExecutionGuard:
    """负责调用同步和异步资源生命周期保护。"""

    @staticmethod
    def serialized(function):

        @functools.wraps(function)
        def checked(*args, **kwargs):
            ref = args[0] if args else kwargs.get('hidden_states', kwargs.get('checkpoint_state'))
            if not isinstance(ref, torch.Tensor) or ref.device.type not in ('npu', 'privateuseone'):
                return function(*args, **kwargs)
            device = ref.device
            with torch.npu.device(device):
                if torch.npu.is_current_stream_capturing():
                    with _call_lock:
                        return function(*args, **kwargs)
                with _call_lock:
                    if _pending['event'] is not None:
                        _pending['event'].synchronize()
                        _pending['event'] = None
                        _pending['keep'] = None
                    result = None
                    try:
                        result = function(*args, **kwargs)
                        return result
                    finally:
                        event = torch.npu.Event()
                        event.record(torch.npu.current_stream(device))
                        _pending['event'] = event
                        _pending['keep'] = (args, kwargs, result)
        return checked


def resolve_core_count(ref):
    """查询硬件和当前流的有效配额，校验后返回支持的最大 AIC 核数。"""
    if ref.device.type not in ('npu', 'privateuseone'):
        raise ValueError("mega_recurrent_kda requires an NPU tensor")
    hardware = torch.npu.get_device_properties(ref.device)
    info = cannbotdsl.get_platform_info(stream=torch.npu.current_stream(ref.device))
    cube_count = min(int(hardware.cube_core_num), int(info.cube_core_num))
    vector_count = min(int(hardware.vector_core_num), int(info.vector_core_num))
    effective_quota = min(cube_count, vector_count // 2)
    InputValidation.require(
        effective_quota >= max(VALID_CORES) or effective_quota in VALID_CORES,
        f'AIC quota {effective_quota} is not supported; use 8/16/24/28/32 or a full stream with at least 32 AIC and 64 AIV',
    )
    return max(core for core in VALID_CORES if core <= effective_quota)


def _optimized_specification(sequence, heads, tp):
    b = cannbotdsl.Dim('batch', min=tp, max=32 * tp, multiple_of=tp)
    rows = sequence*b
    p = heads*D
    beta_width = ((heads + BETA_TILE - 1) // BETA_TILE) * BETA_TILE
    cp = cannbotdsl.Dim('checkpoint_span',min=1)
    cv = cannbotdsl.Dim('conv_span',min=1)
    us = cannbotdsl.Dim('replay_u_span',min=1)
    ks = cannbotdsl.Dim('replay_k_span',min=1)
    ds = cannbotdsl.Dim('replay_decay_span',min=1)
    bf,fp = dtypes.bfloat16,dtypes.float32
    nd = lambda shape,dt=bf:TensorSpec(shape,dt)
    nz = lambda shape:TensorSpec(shape,bf,storage_format='nz')
    return (nd((rows,HIDDEN_SIZE)),*(nd((rows,p)) for _ in range(3)),nd((rows,p),fp if _preactivate_decay(tp, sequence) else bf),nd((rows,p)),
        nd((rows,beta_width),fp if (tp == TP8_TP_DEGREE and sequence == S4_SEQUENCE_LENGTH) or (tp != TP8_TP_DEGREE and sequence == S8_SEQUENCE_LENGTH) else bf),nd((rows,D)),(nd((D*D+(rows//sequence)*heads*16,),fp) if sequence == S8_SEQUENCE_LENGTH else nd((D,D),fp)),nd((rows,HIDDEN_SIZE)),
        nz((3*p,HIDDEN_SIZE)),nz((D,HIDDEN_SIZE)),nz((p,D)),nz((heads,HIDDEN_SIZE)),
        nz((p,HIDDEN_SIZE)),nd((D,),fp),nz((HIDDEN_SIZE,p)),nd((heads,),fp),nd((heads,D),fp),
        nd((cp,),fp),nd((cv,)),nd((b,),dtypes.int32),nd((b,),dtypes.int32),nd((3,heads,CONV_KERNEL,D)),
        nd((us,),fp),nd((ks,),dtypes.float16),nd((ds,),fp),
        # checkpoint 和 Conv 步长、Conv 长度、U/K/decay 步长及记录长度 S。
        dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64,
        # 缩放系数、门控下界和 RMSNorm epsilon。
        dtypes.float32, dtypes.float32, dtypes.float32,
        # 主投影行数、列宽、缓存策略、路径选择器和启动核数。
        dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64)


def _variable_specification(heads):
    t = cannbotdsl.Dim('rows', min=TILE, multiple_of=TILE)
    b = cannbotdsl.Dim('batch', min=1)
    cp = cannbotdsl.Dim('checkpoint_span',min=1)
    cv = cannbotdsl.Dim('conv_span',min=1)
    us = cannbotdsl.Dim('replay_u_span',min=1)
    ks = cannbotdsl.Dim('replay_k_span',min=1)
    ds = cannbotdsl.Dim('replay_decay_span',min=1)
    p = heads*D
    bf,fp=dtypes.bfloat16,dtypes.float32
    nd=lambda shape,dt=bf:TensorSpec(shape,dt)
    nz=lambda shape:TensorSpec(shape,bf,storage_format='nz')
    return (nd((t,HIDDEN_SIZE)),nd((t,HIDDEN_SIZE)),nz((3*p,HIDDEN_SIZE)),nz((D,HIDDEN_SIZE)),nz((p,D)),
        nz((TILE,HIDDEN_SIZE)),nz((p,HIDDEN_SIZE)),nd((D,),fp),nz((HIDDEN_SIZE,p)),nd((CONV_KERNEL,3*p)),
        nd((cv,)),nd((cp,),fp),nd((b,),dtypes.int32),nd((b,),dtypes.int32),nd((b+1,),dtypes.int32),
        nd((heads,),fp),nd((heads,D),fp),nd((us,),fp),nd((ks,),dtypes.float16),nd((ds,),fp),
        nd((t,3*p),fp),nd((t,D)),nd((t,p)),nd((t,TILE)),nd((t,p)),nd((t,3*p)),nd((t,p)),
        # Conv、checkpoint、U、K、decay 步长及记录长度 S。
        dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64, dtypes.int64,
        # 缩放系数、门控下界、RMSNorm epsilon 和启动核数。
        dtypes.float32, dtypes.float32, dtypes.float32, dtypes.int64)


def _compiled_handle(impl, sequence, device, mxfp8=None):
    """从当前 TP 实例的缓存取句柄，首次使用时编译。"""
    key = (sequence, device, mxfp8) if mxfp8 is not None else (sequence, device)
    if key not in impl._compiled:
        impl._compiled[key] = impl._compile(sequence, mxfp8) if mxfp8 is not None else impl._compile(sequence)
    return impl._compiled[key]


class _TPImplementation:
    """按 TP 保存计划、内核工厂和 Host 缓存。"""

    def __init__(self, heads, tp, plan, plan_s4, optimized_kernel, variable_kernel):
        self.heads = heads
        self.tp = tp
        self.plan = plan
        self.plan_s4 = plan_s4
        self.optimized_kernel = optimized_kernel
        self.variable_kernel = variable_kernel
        self._compiled = {}
        self._workspaces = {}

    def _compile(self, sequence, mxfp8=None, *, aiv_bf16=False):
        if sequence:
            if mxfp8 is not None or aiv_bf16:
                target = self.optimized_kernel(sequence, _MX_FORMATS.get(mxfp8), aiv_bf16)
            else:
                target = self.optimized_kernel(sequence)
            run = target.run
            spec = _optimized_specification(sequence, self.heads, self.tp)
        else:
            run = self.variable_kernel().run
            spec = _variable_specification(self.heads)
        if self.tp == TP8_TP_DEGREE and sequence == S4_SEQUENCE_LENGTH:
            run = TP8S4OptimizedKernel(_MX_FORMATS.get(mxfp8), aiv_bf16).run
            spec = list(spec)
            logical_batch = cannbotdsl.Dim('batch',min=8,max=256,multiple_of=8)
            spec[0] = TensorSpec((logical_batch,4,HIDDEN_SIZE),dtypes.bfloat16)
            spec[9] = TensorSpec((logical_batch,4,HIDDEN_SIZE),dtypes.bfloat16)
            blocks = cannbotdsl.Dim('pa_blocks',min=1)
            length = cannbotdsl.Dim('pa_conv_length',min=6)
            capacity = cannbotdsl.Dim('pa_record_capacity',min=4)
            p = TP8_HEADS*TILE
            spec[19] = TensorSpec((blocks,TP8_HEADS,TILE,TILE),dtypes.float32,
                stride=(cannbotdsl.Dim('pa_checkpoint_stride',min=1),TILE*TILE,TILE,1))
            spec[20] = TensorSpec((blocks,length,3*p),dtypes.bfloat16,
                stride=(cannbotdsl.Dim('pa_conv_stride',min=1),3*p,1))
            for index,dtype,label in ((24,dtypes.float32,'u'),(25,dtypes.float16,'k'),(26,dtypes.float32,'decay')):
                spec[index] = TensorSpec((blocks,TP8_HEADS,capacity,TILE),dtype,
                    stride=(cannbotdsl.Dim('pa_'+label+'_stride',min=1),capacity*TILE,TILE,1))
            spec = (*spec[:-1], dtypes.int64, dtypes.int64, spec[-1], TensorSpec(spec[6].shape,dtypes.bfloat16))
        if mxfp8 is not None:
            qkv_rows = 3 * self.heads * D
            spec = list(spec)
            spec[10] = TensorSpec((qkv_rows, HIDDEN_SIZE), dtypes.uint8)
            spec.append(TensorSpec((qkv_rows, HIDDEN_SIZE // MX_GROUP), dtypes.uint8))
        elif aiv_bf16:
            spec = list(spec)
            spec[10] = TensorSpec((HIDDEN_SIZE // 16, 3 * self.heads * D * 16), dtypes.bfloat16)
        return cannbotdsl.compile(run, *spec)

    def compiled_handle(self, sequence, device, mxfp8=None):
        return _compiled_handle(self, sequence, device, mxfp8)

    def execute_optimized(self, a, batch, sequence, cores):
        rows = batch * sequence
        x = a['hidden_states'].view(rows, HIDDEN_SIZE)
        key = (sequence, batch, x.device)
        if key not in self._workspaces:
            beta_width = ((self.heads + BETA_TILE - 1) // BETA_TILE) * BETA_TILE
            decay_width = 0 if _preactivate_decay(self.tp, sequence) else self.heads * D
            widths = (self.heads * D,) * 3 + (decay_width, self.heads * D, beta_width, D)
            workspace = torch.empty(rows * sum(widths), dtype=torch.bfloat16, device=x.device)
            views = list(_mega_workspace_views(workspace, rows, widths))
            raw_beta = views[5]
            if _preactivate_decay(self.tp, sequence):
                views[3] = torch.empty((rows, self.heads * D), dtype=torch.float32, device=x.device)
            if self.tp == TP8_TP_DEGREE and sequence == S4_SEQUENCE_LENGTH:
                # S4 has no norm exchange; reuse its FP32 storage for activated beta.
                norm = torch.empty((D, D), dtype=torch.float32, device=x.device)
                assert rows * beta_width <= norm.numel()
                views[5] = norm.view(-1)[:rows * beta_width].view(rows, beta_width)
            else:
                if self.tp != TP8_TP_DEGREE and sequence == S8_SEQUENCE_LENGTH:
                    views[5] = torch.empty((rows, beta_width), dtype=torch.float32, device=x.device)
                norm = torch.empty((D * D + (rows // sequence) * self.heads * 16,) if sequence == S8_SEQUENCE_LENGTH else (D, D), dtype=torch.float32, device=x.device)
            views = tuple(views)
            self._workspaces[key] = (views, norm, raw_beta)
        views, norm, raw_beta = self._workspaces[key]

        model_batch = batch // self.tp
        if sequence == S8_SEQUENCE_LENGTH:
            selected = self.plan(model_batch, self.tp, cores)
            main_m, main_n = selected['main_m'], selected['main_n']
            prefer_stream = 0
            if self.tp == TP8_TP_DEGREE:
                prefer_stream = _tp8_s8_schedule_selector(
                    rows, self.heads, cores, main_m, main_n, a.get('mx_scale') is not None)
            geometry = (main_m, main_n, selected.get('weight_policy', 4), prefer_stream)
        else:
            selected = self.plan_s4(model_batch, self.tp, cores)
            if (self.tp == TP8_TP_DEGREE and cores == 32 and a.get('mx_scale') is not None
                    and 128 < rows <= 192):
                # Keep decoded-weight reuse within the M192 panel; larger rows retain balanced waves.
                selected = dict(selected, main_rows=rows, width=256, policy=4)

            geometry = (selected['main_rows'], selected['width'], selected['policy'], selected['template'])
            if self.tp == TP8_TP_DEGREE:
                geometry += (selected.get('auxiliary_rows', 64), selected.get('publish_rows',128))

        pool_argument = (lambda value: value) if self.tp == TP8_TP_DEGREE and sequence == S4_SEQUENCE_LENGTH else _physical_span
        out = torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=x.device)
        public_shapes = self.tp == TP8_TP_DEGREE and sequence == S4_SEQUENCE_LENGTH
        out_argument = out.view((batch,sequence,HIDDEN_SIZE)) if public_shapes else out
        hidden_argument = x.view((batch,sequence,HIDDEN_SIZE)) if public_shapes else x
        wqkv = a['qkv_projection_weight']
        mx_scale = a.get('mx_scale')
        mxfp8 = None
        tail = (raw_beta,) if public_shapes else ()
        if mx_scale is not None:
            mxfp8 = wqkv.dtype
            wqkv = wqkv.view(torch.uint8)
            tail += (mx_scale.view(torch.uint8).view(wqkv.shape[0], HIDDEN_SIZE // MX_GROUP),)
        self.compiled_handle(sequence, x.device, mxfp8)(
            out_argument, *views, norm, hidden_argument, wqkv, a['decay_projection_a_weight'],
            a['decay_projection_b_weight'], a['beta_projection_weight'], a['output_gate_projection_weight'],
            a['output_norm_weight'], a['output_projection_weight'], a['A_log'], a['dt_bias'],
            pool_argument(a['checkpoint_state']), pool_argument(a['conv_state']),
            a['state_indices'], a['conv_num_accepted_tokens'], _pack_conv_weights(a['conv1d_weight'], self.heads),
            pool_argument(a['replay_u']), pool_argument(a['replay_k']), pool_argument(a['replay_decay']),
            a['checkpoint_state'].stride(0), a['conv_state'].stride(0), a['conv_state'].shape[1],
            a['replay_u'].stride(0), a['replay_k'].stride(0), a['replay_decay'].stride(0), a['replay_u'].shape[2],
            a['scale'], a['lower_bound'], a['rms_norm_eps'], *geometry, cores, *tail,
        )
        return out.view(a['hidden_states'].shape), (views, norm, out)

    def execute_variable(self, a, prefix, cores):
        import torch_npu

        x = a['hidden_states']
        total = prefix[-1]
        p = self.heads * D
        rows = ((total + TILE - 1) // TILE) * TILE
        padded = torch.zeros((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=x.device)
        padded[:total].copy_(x.reshape(total, HIDDEN_SIZE))
        beta_weight = torch.zeros((TILE, HIDDEN_SIZE), dtype=torch.bfloat16, device=x.device)
        beta_weight[:self.heads].copy_(torch_npu.npu_format_cast(a['beta_projection_weight'], 2))
        beta_weight = torch_npu.npu_format_cast(beta_weight, 29)
        cu = torch.tensor(prefix, dtype=torch.int32, device=x.device)
        wc = a['conv1d_weight']
        conv_shape = (CONV_KERNEL, 3 * p)
        if tuple(wc.shape) != conv_shape:
            wc = _pack_conv_weights(wc, self.heads).permute(2, 0, 1, 3).reshape(*conv_shape).contiguous()

        def work(width, dtype=torch.bfloat16):
            return torch.empty((rows, width), dtype=dtype, device=x.device)

        out = work(HIDDEN_SIZE)
        raw = work(3 * p, torch.float32)
        fa = work(D)
        decay = work(p)
        beta = work(TILE)
        z = work(p)
        convolved = work(3 * p)
        gated = work(p)
        self.compiled_handle(0, x.device)(
            out, padded, a['qkv_projection_weight'], a['decay_projection_a_weight'],
            a['decay_projection_b_weight'], beta_weight, a['output_gate_projection_weight'],
            a['output_norm_weight'], a['output_projection_weight'], wc, _physical_span(a['conv_state']),
            _physical_span(a['checkpoint_state']), a['state_indices'], a['conv_num_accepted_tokens'], cu,
            a['A_log'], a['dt_bias'], _physical_span(a['replay_u']), _physical_span(a['replay_k']),
            _physical_span(a['replay_decay']), raw, fa, decay, beta, z, convolved, gated,
            a['conv_state'].stride(0), a['checkpoint_state'].stride(0), a['replay_u'].stride(0),
            a['replay_k'].stride(0), a['replay_decay'].stride(0), a['replay_u'].shape[2],
            a['scale'], a['lower_bound'], a['rms_norm_eps'], cores,
        )
        keep = (padded, beta_weight, cu, wc, raw, fa, decay, beta, z, convolved, gated, out)
        return out[:total].view(x.shape), keep

    def export_kernels(self):
        for sequence in (S8_SEQUENCE_LENGTH, S4_SEQUENCE_LENGTH, 0):
            self._compile(sequence).close()
            if self.tp == TP8_TP_DEGREE and sequence:
                for mxfp8 in _MX_FORMATS:
                    self._compile(sequence, mxfp8).close()


def _make_implementation_lookup():
    instances = {}
    lock = threading.Lock()

    def implementation(heads):
        # 查询和构造共用一把锁，确保同一 TP 只初始化一次。
        with lock:
            impl = instances.get(heads)
            if impl is not None:
                return impl

            if heads == TP4_HEADS:
                impl = _TPImplementation(
                    TP4_HEADS, TP4_TP_DEGREE, _tp4_plan, _tp4_plan_s4,
                    TP4TPOptimizedKernel, TP4VariableLengthKDAKernel,
                )
            elif heads == TP8_HEADS:
                impl = _TPImplementation(
                    TP8_HEADS, TP8_TP_DEGREE, _tp8_plan, _tp8_plan_s4,
                    TP8ProjectionPipelineKernel, TP8VariableLengthKDAKernel,
                )
            elif heads == TP16_HEADS:
                impl = _TPImplementation(
                    TP16_HEADS, TP16_TP_DEGREE, _tp16_plan, _tp16_plan_s4,
                    TP16TPOptimizedKernel, TP16VariableLengthKDAKernel,
                )
            else:
                raise ValueError("TP4/8/16 requires N=24/12/6")
            instances[heads] = impl
            return impl

    return implementation


implementation = _make_implementation_lookup()


def _execute_mega(arguments):
    tensors=InputValidation.mega_metadata(arguments)
    cores=InputValidation.real_boundary(tensors,('conv_state','replay_u','replay_k','replay_decay'))
    if 'mx_scale' in tensors:
        InputValidation.require(cores == 32, 'A16W8 requires 32 AIC cores')
    prefix=InputValidation.validate_mega_values(arguments)
    lengths=[end-start for start,end in zip(prefix,prefix[1:])]
    batch=len(lengths);heads=arguments['beta_projection_weight'].shape[0];tp=MODEL_HEAD_COUNT//heads
    module=implementation(heads)
    if batch%tp==0 and 1<=batch//tp<=32 and all(length==S8_SEQUENCE_LENGTH for length in lengths):
        globals()['_last_backend']='optimized_s8'
        result,keep=module.execute_optimized(arguments,batch,S8_SEQUENCE_LENGTH,cores)
    elif batch%tp==0 and 1<=batch//tp<=32 and all(length==S4_SEQUENCE_LENGTH for length in lengths):
        globals()['_last_backend']='optimized_s4'
        result,keep=module.execute_optimized(arguments,batch,S4_SEQUENCE_LENGTH,cores)
    else:
        globals()['_last_backend']='variable_length'
        result,keep=module.execute_variable(arguments,prefix,cores)
    globals()['_workspace_keep']=keep
    return result


@KDAExecutionGuard.serialized
def mega_recurrent_kda(hidden_states: torch.Tensor, qkv_projection_weight: torch.Tensor,
    decay_projection_a_weight: torch.Tensor, decay_projection_b_weight: torch.Tensor,
    beta_projection_weight: torch.Tensor, output_gate_projection_weight: torch.Tensor,
    output_norm_weight: torch.Tensor, output_projection_weight: torch.Tensor, conv1d_weight: torch.Tensor,
    conv_state: torch.Tensor, checkpoint_state: torch.Tensor, replay_u: torch.Tensor, replay_k: torch.Tensor,
    replay_decay: torch.Tensor, state_indices: torch.Tensor, conv_num_accepted_tokens: torch.Tensor,
    A_log: torch.Tensor, dt_bias: torch.Tensor, scale: float, lower_bound: float, rms_norm_eps: float=1e-5,
    cu_seqlens: torch.Tensor | None=None, mx_scale: torch.Tensor | None=None):
    """通过 PA 状态池和记录池回放 BSH/TH 序列。

    所有池均有 block_num 个块，并通过 state_indices[b] 寻址。
    仅第 0 轴允许非连续，各池独立使用自己的 stride(0)。
    replay 形状为 [block_num,N,S,D]；U、K、decay 分别为 FP32、FP16、FP32。
    当前 D=128。S 表示记录的 token 容量，必须覆盖每个请求的序列长度。
    块 0 是有效块，checkpoint_state 保持只读。
    TP8 S4/S8 的 QKV 支持 ND E4M3/E5M2 权重，mx_scale 为每 32 个 K 元素的 E8M0 指数字节。
    返回 (out,conv_state,replay_u,replay_k,replay_decay)，后四项与同名输入互为别名。
    """
    out=_execute_mega(locals().copy())
    return out,conv_state,replay_u,replay_k,replay_decay


@export('mega_recurrent_kda')
def export_mega_recurrent_kda():
    """统一导出三个 TP 的 S8、S4 和变长内核，各变体仅导出一次。"""
    for heads in SUPPORTED_HEAD_COUNTS:
        implementation(heads).export_kernels()


_graph_library=torch.library.Library("cannbotdsl_mega_recurrent_kda","DEF")


_graph_library.define("mega_recurrent_kda(Tensor hidden_states, Tensor qkv_projection_weight, "
    "Tensor decay_projection_a_weight, Tensor decay_projection_b_weight, Tensor beta_projection_weight, "
    "Tensor output_gate_projection_weight, Tensor output_norm_weight, Tensor output_projection_weight, "
    "Tensor conv1d_weight, Tensor(a!) conv_state, Tensor checkpoint_state, Tensor(b!) replay_u, "
    "Tensor(c!) replay_k, Tensor(d!) replay_decay, Tensor state_indices, Tensor conv_num_accepted_tokens, "
    "Tensor A_log, Tensor dt_bias, float scale, float lower_bound, float rms_norm_eps=1e-5, "
    "Tensor? cu_seqlens=None, Tensor? mx_scale=None) -> (Tensor, Tensor(a!), Tensor(b!), Tensor(c!), Tensor(d!))")


@torch.library.impl(_graph_library,"mega_recurrent_kda","Meta")
def _mega_recurrent_kda_meta(hidden_states,qkv_projection_weight,decay_projection_a_weight,
    decay_projection_b_weight,beta_projection_weight,output_gate_projection_weight,output_norm_weight,
    output_projection_weight,conv1d_weight,conv_state,checkpoint_state,replay_u,replay_k,replay_decay,
    state_indices,conv_num_accepted_tokens,A_log,dt_bias,scale,lower_bound,rms_norm_eps=1e-5,cu_seqlens=None,mx_scale=None):
    InputValidation.mega_metadata(locals())
    return torch.empty_like(hidden_states,device='meta'),conv_state,replay_u,replay_k,replay_decay


@torch.library.impl(_graph_library,"mega_recurrent_kda","PrivateUse1")
def _mega_recurrent_kda_privateuse1(*args,**kwargs):return mega_recurrent_kda(*args,**kwargs)


mega_recurrent_kda_op=torch.ops.cannbotdsl_mega_recurrent_kda.mega_recurrent_kda


torch.compiler.substitute_in_graph(mega_recurrent_kda,can_constant_fold_through=False)(
    lambda *args,**kwargs:mega_recurrent_kda_op(*args,**kwargs))
