"""Bounded real-ACLNN smoke. One case/process; no fallback and no full-suite claim.

Requires the default built extension and explicitly selected forward/backward
DSOs plus OPP. Numerical smoke tolerances here are NOT the three-way L2 judge.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
import torch_npu

parser=argparse.ArgumentParser()
parser.add_argument('--mode',choices=['forward','backward','train_wrapper','h0','narrow_backward_error','double_backward_error'],required=True)
parser.add_argument('--dtype',choices=['float32','float16','bfloat16'],default='float32')
parser.add_argument('--batch-first',action='store_true')
parser.add_argument('--seed-output',choices=['all','y','hn','cn'],default='all')
parser.add_argument('--layers',type=int,default=1)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--kit-root',type=Path)
args=parser.parse_args()
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='0'
ROOT=args.kit_root.resolve() if args.kit_root else Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import npu_vf_testkits as kit
from npu_vf_testkits import _C
assert _C.forward_backend=='aclnn'
torch.set_num_threads(1)
torch.npu.set_compile_mode(jit_compile=False)
torch.npu.config.allow_internal_format=False
torch.npu.set_device(0)
dt=getattr(torch,args.dtype)
T,B,I,H,L=3,2,8,0 if args.mode=='h0' else 8,args.layers
if args.mode=='h0':
    B,I=5,33  # The six forward500 H=0 shape/dtype/layout contracts.
gen=torch.Generator().manual_seed(1729)
def draw(shape):
    return (torch.randn(shape,generator=gen,dtype=torch.float64)*.2).to(dt)
raw=[draw((B,T,I) if args.batch_first else (T,B,I)),draw((L,B,H)),draw((L,B,H))]
for l in range(L):
    raw.extend([draw((4*H,I if l==0 else H)),draw((4*H,H)),draw((4*H,)),draw((4*H,))])
needs_grad=args.mode in ['backward','train_wrapper','narrow_backward_error','double_backward_error']
xs=[t.npu().detach().requires_grad_(needs_grad) for t in raw]
def invoke(fn,values):
    return fn(values[0],values[1:3],values[3:],True,L,0.,True,False,args.batch_first)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
record=dict(mode=args.mode,dtype=args.dtype,batch_first=args.batch_first,layers=L,
    worker_sha256=sha(__file__),
    seed_output=args.seed_output,torch=torch.__version__,torch_npu=torch_npu.__version__,
    extension_sha256=sha(_C.__file__),forward_library=os.environ['NPU_VF_ACLNN_LIBRARY'],
    forward_sha256=sha(os.environ['NPU_VF_ACLNN_LIBRARY']),
    backward_library=os.environ.get('NPU_VF_ACLNN_BACKWARD_LIBRARY'),
    custom_opp=os.environ['ASCEND_CUSTOM_OPP_PATH'],stage='forward')
try:
    out=invoke(kit.lstm,xs)
    torch.npu.synchronize()
    if args.mode=='h0':
        raise AssertionError('H=0 must raise, never return empty success')
    cpu=[t.double().detach().requires_grad_(needs_grad) for t in raw]
    gold=invoke(torch._VF.lstm,cpu)
    targets=list(out); expected=list(gold)
    if needs_grad:
        record['stage']='backward'
        record['backward_sha256']=sha(record['backward_library'])
        selected=list(range(3)) if args.seed_output=='all' else [['y','hn','cn'].index(args.seed_output)]
        if args.mode=='train_wrapper':
            assert args.seed_output=='all'
            seeds=[kit._grad_seed(out[k],phase).detach().cpu() for k,phase in enumerate((0.,1.3,2.6))]
            combined=invoke(kit.lstm_train,xs)
            targets=list(combined[:3])
            gradients=combined[3:]
        else:
            seeds=[draw(tuple(out[k].shape)) for k in selected]
            gradients=torch.autograd.grad([out[k] for k in selected],xs,
                grad_outputs=[s.npu() for s in seeds],create_graph=args.mode=='double_backward_error')
        torch.npu.synchronize()
        if args.mode in ['narrow_backward_error','double_backward_error']:
            raise AssertionError('Expected explicit unsupported error, but backward returned')
        golden_grad=torch.autograd.grad([gold[k] for k in selected],cpu,
            grad_outputs=[s.double() for s in seeds])
        targets+=list(gradients); expected+=list(golden_grad)
    rtol,atol={'float32':(1e-4,2e-6),'float16':(.01,.001),'bfloat16':(.08,.01)}[args.dtype]
    record['smoke_tolerance']=dict(rtol=rtol,atol=atol)
    record['max_abs']=[]
    for actual,want in zip(targets,expected):
        assert actual.dtype==dt and actual.shape==want.shape
        value=actual.detach().cpu().double()
        assert torch.isfinite(value).all() and torch.isfinite(want).all()
        record['max_abs'].append(float((value-want.detach()).abs().max()))
        torch.testing.assert_close(value,want.detach(),rtol=rtol,atol=atol)
    record['status']='SMOKE_PASS'
except RuntimeError as exc:
    message=str(exc)
    if args.mode=='h0':
        assert record['stage']=='forward' and 'aclnnLSTMGetWorkspaceSize failed, status=161002' in message,message
    elif args.mode=='narrow_backward_error':
        assert record['stage']=='backward' and 'aclnnLstmBackwardGetWorkspaceSize failed' in message,message
    elif args.mode=='double_backward_error':
        assert 'does not implement double backward' in message,message
    else:
        raise
    record.update(status='EXPECTED_REJECTION',error=message)
args.out.parent.mkdir(parents=True,exist_ok=True)
assert not args.out.exists()
args.out.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
