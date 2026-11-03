"""Exactly ten representative precision/inplace cases; no TTK or performance."""
import json,os
from pathlib import Path
import pytest,torch
from _samples_path import load_sample
import inputs,reference

CASES=[
 dict(id='P01',mode='Mega',B=16,N=6,S=8,capacity=11,cores=28,backend='optimized_s8_pa'),
 dict(id='P02',mode='Mega',B=8,N=12,S=8,capacity=12,cores=16,backend='optimized_s8_pa'),
 dict(id='P03',mode='Mega',B=4,N=24,S=8,layout='TH',lengths=[8]*4,capacity=10,cu_int64=True,cores=28,backend='optimized_s8_pa'),
 dict(id='P04',mode='Mega',B=1,N=6,S=1,cores=8,backend='dynamic_pa_th'),
 dict(id='P05',mode='Mega',B=3,N=12,S=7,capacity=11,cores=24,backend='dynamic_pa_th'),
 dict(id='P06',mode='Mega',B=3,N=6,S=17,layout='TH',lengths=[1,9,17],capacity=20,cores=28,backend='dynamic_pa_th'),
 dict(id='P07',mode='Mega',B=2,N=12,S=11,layout='TH',lengths=[3,11],cores=28,backend='dynamic_pa_th'),
 dict(id='P08',mode='Mega',B=1,N=24,S=33,cores=28,backend='dynamic_pa_th'),
 dict(id='P09',mode='Commit',B=3,N=6,S=9,accepted=[0,4,9],cores=24),
 dict(id='P10',mode='Commit',B=1,N=96,S=37,accepted=[37],cores=28),
]

def span(t):return t.as_strided(((t.shape[0]-1)*t.stride(0)+t[0].numel(),),(1,))

def record(case,content):
 p=Path(os.environ['MKDA_RUN_DIR'])/'functional_rows';p.mkdir(exist_ok=True)
 (p/(case['id']+'.json')).write_text(json.dumps(dict(configuration=case,**content),indent=2))

@pytest.mark.npu
@pytest.mark.functional
@pytest.mark.parametrize('case',CASES,ids=[c['id'] for c in CASES])
def test_typical_functional(case):
 torch.set_num_threads(4)
 if case['mode']=='Commit':
  cpu=inputs.make_commit(dict(case,block_num=case['cores'],max_batch=512,seed=3));a=inputs.to_npu(cpu)
  expected=reference.commit(cpu['checkpoint_state'],cpu['replay_u'],cpu['replay_k'],cpu['replay_decay'],cpu['num_accepted_tokens'],cpu['state_indices'],fp64=False)
  checkpoint_before=span(a['checkpoint_state']).cpu().clone()
  watched={k:inputs.digest(v) for k,v in a.items() if isinstance(v,torch.Tensor) and k!='checkpoint_state'}
  m=load_sample('commit_recurrent_kda/commit_recurrent_kda.py')
  m.commit_recurrent_kda(**a);torch.npu.synchronize()
  torch.testing.assert_close(a['checkpoint_state'].cpu(),expected,atol=1e-6,rtol=1e-6)
  assert torch.isfinite(a['checkpoint_state']).all()
  assert all(inputs.digest(a[k])==h for k,h in watched.items())
  cp=a['checkpoint_state'];after=span(cp).cpu();payload=cp[0].numel();stride=cp.stride(0)
  selected={int(slot):int(count) for slot,count in zip(cpu['state_indices'],cpu['num_accepted_tokens'])}
  for slot in range(cp.shape[0]):
   if selected.get(slot,0)==0:assert torch.equal(after[slot*stride:slot*stride+payload],checkpoint_before[slot*stride:slot*stride+payload])
   if slot<cp.shape[0]-1:assert torch.equal(after[slot*stride+payload:(slot+1)*stride],checkpoint_before[slot*stride+payload:(slot+1)*stride])
  record(case,dict(status='PASS',inputs=inputs.manifest(cpu),output_sha256=inputs.digest(cp),atol=1e-6,rtol=1e-6));return
 cpu,_,c=inputs.make(dict(case,seed=3,max_batch=512),poison=True)
 if case.get('cu_int64'):cpu['cu_seqlens']=cpu['cu_seqlens'].long()
 expected=reference.baseline_fp32(**cpu);a=inputs.to_npu(cpu)
 checkpoint_before=span(a['checkpoint_state']).cpu().clone();conv_before=span(a['conv_state']).cpu().clone()
 m=load_sample('mega_recurrent_kda/mega_recurrent_kda.py')
 torch.npu.synchronize();stream=torch.npu.Stream();torch.npu.set_stream_limit(stream,cube_num=case['cores'],vector_num=2*case['cores'])
 try:
  with torch.npu.stream(stream):result=m.mega_recurrent_kda(**a)
  torch.npu.synchronize()
 finally:torch.npu.reset_stream_limit(stream)
 assert len(result)==5 and result[0].shape==cpu['hidden_states'].shape
 assert m._LAST_BACKEND==case['backend'],'Original optimized branch must actually execute on eligible inputs'
 assert all(result[i+1].data_ptr()==a[k].data_ptr() for i,k in enumerate(('conv_state','replay_u','replay_k','replay_decay')))
 assert torch.equal(span(a['checkpoint_state']).cpu(),checkpoint_before)
 lengths=c.get('lengths',[c['S']]*c['B']);metrics=[]
 for index,(actual,wanted) in enumerate(zip(result,expected)):
  # Preserve the original pytest tolerance, including model-batch-1 output.
  atol=5e-5 if index==0 and all(n==8 for n in lengths) and c['B']==96//c['N'] else .005
  torch.testing.assert_close(actual.cpu(),wanted,atol=atol,rtol=.005,equal_nan=True)
  metrics.append(dict(name=('out','conv_state','U','K','decay')[index],atol=atol,rtol=.005,sha256=inputs.digest(actual)))
 assert torch.isfinite(result[0]).all()
 for batch,length in enumerate(lengths):
  for key in ('replay_u','replay_k','replay_decay'):
   assert torch.isfinite(a[key][batch,:,:length]).all()
   assert torch.isnan(a[key][batch,:,length:]).all()
 for key in ('replay_u','replay_k','replay_decay'):assert torch.isnan(a[key][c['B']:]).all()
 conv=a['conv_state'];after=span(conv).cpu();payload=conv[0].numel();stride=conv.stride(0);chosen=set(cpu['state_indices'].tolist())
 for slot in range(conv.shape[0]):
  if slot not in chosen:assert torch.equal(after[slot*stride:slot*stride+payload],conv_before[slot*stride:slot*stride+payload])
  if slot<conv.shape[0]-1:assert torch.equal(after[slot*stride+payload:(slot+1)*stride],conv_before[slot*stride+payload:(slot+1)*stride])
 record(case,dict(status='PASS',backend=m._LAST_BACKEND,inputs=inputs.manifest(cpu),outputs=metrics,
  checkpoint_readonly=True,output_aliases_verified=True,active_outputs_finite=True,record_tails_and_pa_gaps_preserved=True))
