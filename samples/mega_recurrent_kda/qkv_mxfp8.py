"""AIV MXFP8 group32 weight preparation for the unchanged BF16 MegaKDA.

QKV: contiguous E4M3 [out,in] ND; mx_scale: E8M0/uint8
[out,in//32] or paired [out,in//64,2]. No activation quantization.
Prepare once per immutable weight version, then reuse the BF16 NZ allocation.
"""
from functools import lru_cache
import threading
import torch
import torch_npu
import cannbotdsl as dsl
from cannbotdsl import Tensor,TensorSpec,MemLoc,Buffer,make_layout,dtypes,vf
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops import simt
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ops.memcpy import mem_copy

_TILE=4096
_LOCK=threading.Lock()

@kernel
class _DequantKernel:
    def __init__(self, elements, cores):
        self.elements=elements
        self.cores=cores
    def __call__(self,q:Tensor,s:Tensor,out:Tensor):
        qb=Buffer(MemLoc.UB,dtypes.uint8,make_layout((_TILE,)))
        sb=Buffer(MemLoc.UB,dtypes.uint8,make_layout((_TILE//32,)))
        ob=Buffer(MemLoc.UB,dtypes.bfloat16,make_layout((_TILE,)))
        for tile in range(get_block_idx(),self.elements//_TILE,self.cores):
            begin=tile*_TILE
            mem_copy(qb,q[begin:begin+_TILE,])
            mem_copy(sb,s[begin//32:begin//32+_TILE//32,])
            with vf(mode='simt',thread=256):
                for i in range(simt.thread_idx()[0],_TILE,256):
                    code=simt.cast(qb[i],dtype=dtypes.int32)
                    exponent=(code >> 3) & 15
                    mantissa=code & 7
                    scale=simt.cast(sb[i//32],dtype=dtypes.int32)
                    magnitude=simt.cast(mantissa,dtype=dtypes.float32)*0.125
                    power=exponent-7
                    if exponent==0:
                        power=-6
                    else:
                        magnitude=magnitude+1.0
                    value=magnitude*simt.exp2(simt.cast(power+scale-127,dtype=dtypes.float32))
                    if (code & 128)!=0:
                        value=-value
                    if scale==255 or (exponent==15 and mantissa==7):
                        value=simt.nan('')
                    ob[i]=simt.cast(value,dtype=dtypes.bfloat16)
            mem_copy(out[begin:begin+_TILE,],ob)

class _Launcher:
    def __init__(self,elements,cores):self.elements,self.cores=elements,cores
    @host
    def run(self,q:Tensor,s:Tensor,out:Tensor):
        _DequantKernel(self.elements,self.cores)[self.cores](q,s,out)

@lru_cache(maxsize=12)
def _compiled(elements,cores,device):
    return dsl.compile(_Launcher(elements,cores).run,
        TensorSpec((elements,),dtypes.uint8),
        TensorSpec((elements//32,),dtypes.uint8),
        TensorSpec((elements,),dtypes.bfloat16))

def dequantize_qkv_mxfp8(qkv_weight,mx_scale,*,nz=True):
    """Decode on AIV into fresh BF16; optional standard NPU ND->NZ packing.

    No tensor-value CPU transfer or stale weight-content cache. Call outside
    graph capture when preparing immutable model weights. Metadata is checked
    before compilation; encoded NaNs propagate to the output.
    """
    if qkv_weight.dtype!=torch.float8_e4m3fn or qkv_weight.ndim!=2:
        raise TypeError('qkv_weight must be E4M3 [out,in]')
    rows,width=qkv_weight.shape
    if rows not in (2304,4608,9216) or width!=7168:
        raise ValueError('expected TP16/8/4 QKV [3*N*128,7168]')
    if mx_scale.dtype not in (torch.uint8,torch.float8_e8m0fnu):
        raise TypeError('mx_scale must be E8M0 or uint8 exponent bytes')
    if tuple(mx_scale.shape) not in ((rows,width//32),(rows,width//64,2)):
        raise ValueError('mx_scale shape must match group32 or paired group32 layout')
    for t in (qkv_weight,mx_scale):
        if t.device!=qkv_weight.device or t.device.type not in ('npu','privateuseone'):
            raise ValueError('weights and mx_scale must be on the same NPU')
        if not t.is_contiguous() or t.requires_grad or torch_npu.get_npu_format(t)!=2:
            raise ValueError('inference-only contiguous ND inputs required')
    with torch.npu.device(qkv_weight.device):
        cores=int(dsl.get_platform_info(stream=torch.npu.current_stream()).vector_core_num)
        output=torch.empty((rows,width),dtype=torch.bfloat16,device=qkv_weight.device)
        with _LOCK:program=_compiled(rows*width,cores,qkv_weight.device.index)
        program(qkv_weight.view(torch.uint8).reshape(-1),mx_scale.view(torch.uint8).reshape(-1),output.reshape(-1))
        return torch_npu.npu_format_cast(output,29) if nz else output
