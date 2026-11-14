"""Contract and byte-decoding checks for AIV QKV dequantization."""
import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'samples'))
from mega_recurrent_kda.qkv_mxfp8 import dequantize_qkv_mxfp8
from test_mega_recurrent_kda import npu_session

@pytest.mark.parametrize('kind', ['payload_dtype','payload_rank','heads','hidden','scale_dtype','scale_shape','device'])
def test_mxfp8_metadata_rejections(kind):
    q=torch.empty((4608,7168),dtype=torch.float8_e4m3fn,device='meta')
    s=torch.empty((4608,224),dtype=torch.uint8,device='meta')
    if kind=='payload_dtype':q=q.to(torch.bfloat16)
    if kind=='payload_rank':q=q.view(-1)
    if kind=='heads':q=q[:128]
    if kind=='hidden':q=q[:,:7136]
    if kind=='scale_dtype':s=s.float()
    if kind=='scale_shape':s=s[:,:112]
    with pytest.raises((TypeError,ValueError)):
        dequantize_qkv_mxfp8(q,s)

@pytest.mark.npu
@pytest.mark.usefixtures('npu_session')
@pytest.mark.parametrize('paired',[False,True])
def test_mxfp8_all_e4m3_codes_and_scale_ranges(paired):
    # Every E4M3 byte code in every selected scale range, including NaNs,
    # signed zeros, subnormals and overflow; independent FP32 CPU arithmetic.
    elements=4608*7168
    codes=torch.arange(256,dtype=torch.int32).to(torch.uint8).repeat(elements//256)
    q=codes.view(torch.float8_e4m3fn).reshape(4608,7168)
    exponents=torch.tensor([0,100,119,127,130,140,254,255],dtype=torch.uint8)
    # Each scale owns all 256 byte codes across eight adjacent groups.
    s=exponents.repeat_interleave(8).repeat(elements//32//64).reshape(4608,224)
    scales=torch.exp2(s.float()-127)
    scales[s==255]=float('nan')
    reference=(q.float().reshape(4608,224,32)*scales.unsqueeze(-1)).reshape_as(q).bfloat16()
    device_scale=s.reshape(4608,112,2) if paired else s
    actual=dequantize_qkv_mxfp8(q.npu(),device_scale.npu(),nz=False)
    torch.npu.synchronize()
    torch.testing.assert_close(actual.cpu(),reference,rtol=0,atol=0,equal_nan=True)
