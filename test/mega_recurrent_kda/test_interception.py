"""Complete designed rejection IDs and PA/TH/Commit boundary checks, using pytest."""
import json,os,re
from pathlib import Path
import pytest,torch
from _samples_path import load_sample
import inputs

DESIGNS=json.loads(Path(__file__).with_name('cases.json').read_text(encoding='utf8'))['interceptions']
def mega():return load_sample('mega_recurrent_kda/mega_recurrent_kda.py')
def commit():return load_sample('commit_recurrent_kda/commit_recurrent_kda.py')
def prepare(c):
 if c['mode']=='Commit':
  value=c.get('accepted',str(c['S']));accepted=[i%(c['S']+1) for i in range(c['B'])] if str(value).startswith('cycle') else json.loads(str(value))
  a=inputs.make_commit(dict(c,accepted=accepted,block_num=c['cores']))
  if c.get('mutation')=='accepted_oob':a['num_accepted_tokens'][0]=c['S']+1
  return a
 a,_,_=inputs.make(c)
 for key in ('scale','lower_bound','rms_norm_eps'):
  if key in c:a[key]=float('nan') if c[key] is None else c[key]
 if 'conv_accepted' in c:
  value=json.loads(str(c['conv_accepted']))
  if isinstance(value,list):a['conv_num_accepted_tokens'].copy_(torch.tensor(value,dtype=torch.int32))
  else:a['conv_num_accepted_tokens'].fill_(int(value))
 return a

@pytest.mark.interception
@pytest.mark.parametrize('case',[pytest.param(c,id=c['case_id'],marks=[] if c['validation_layer']=='NATIVE_CORE_GUARD' else [pytest.mark.npu]) for c in DESIGNS])
def test_all_designed_interceptions(case):
 if case['validation_layer']=='NATIVE_CORE_GUARD':
  with pytest.raises(ValueError,match=case['match']):mega()._require_core_stream(None,case['cores'])
  return
 a=prepare(case)
 if case['mutation'] not in ('weight_nd','pa_nz','accepted_oob'):inputs.mutate(a,case['mutation'])
 a=inputs.to_npu(a)
 if case['mutation'] in ('weight_nd','pa_nz'):inputs.mutate(a,case['mutation'])
 watched={k:inputs.digest(a[k]) for k in ('conv_state','checkpoint_state','replay_u','replay_k','replay_decay') if k in a}
 expected=tuple({'TypeError':TypeError,'ValueError':ValueError}[n] for n in case['exception_types'])
 target=commit().commit_recurrent_kda if case['mode']=='Commit' else mega().mega_recurrent_kda
 with pytest.raises(expected,match=case['match']) as captured:target(**a)
 assert all(inputs.digest(a[k])==h for k,h in watched.items()),'Rejected input modified a state/record buffer'
 folder=Path(os.environ['MKDA_RUN_DIR'])/'interception_rows';folder.mkdir(exist_ok=True)
 (folder/(case['case_id']+'.json')).write_text(json.dumps(dict(configuration=case,status='PASS',actual_exception=type(captured.value).__name__,
  message=str(captured.value),atomicity=True),ensure_ascii=False,indent=2),encoding='utf8')

@pytest.mark.interception
@pytest.mark.parametrize('kind,layout',[(k,l) for k,l in [('missing_cu','TH'),('extra_cu','BSH'),('cu_dtype','TH'),('cu_shape','TH'),
 ('u_fp16','BSH'),('record_layout','BSH'),('checkpoint_shape','BSH'),('hidden_dtype','BSH'),('inner_stride','BSH'),
 ('epsilon','BSH'),('lower_bound','BSH'),('scale','BSH')]])
def test_mega_metadata_rejections(kind,layout):
 a,_,_=inputs.make(dict(B=2,N=6,S=9,layout=layout),device='meta');inputs.mutate(a,kind)
 with pytest.raises((TypeError,ValueError)):mega().mega_recurrent_kda_op(**a)

@pytest.mark.interception
@pytest.mark.parametrize('kind',['cu_start','cu_end','cu_empty','cu_descending','negative_index','index_oob','duplicate_index','count_negative','count_oob'])
def test_control_packet_rejections(kind):
 a,_,_=inputs.make(dict(layout='TH',lengths=[1,9],S=9),device='meta')
 a['cu_seqlens']=torch.tensor([0,1,10],dtype=torch.int32);a['state_indices']=torch.tensor([1,0],dtype=torch.int32);a['conv_num_accepted_tokens']=torch.zeros(2,dtype=torch.int32)
 inputs.mutate(a,kind)
 with pytest.raises((ValueError,TypeError)):mega()._guards.validate_mega_values(a)

@pytest.mark.interception
@pytest.mark.parametrize('kind',['u_fp16','record_layout','checkpoint_shape','accepted_shape','accepted_dtype','index_dtype','cores'])
def test_commit_metadata_rejections(kind):
 a=inputs.make_commit(dict(B=2,N=6,S=9,max_batch=4),device='meta')
 if kind=='u_fp16':a['replay_u']=a['replay_u'].half()
 elif kind=='record_layout':a['replay_k']=a['replay_k'].transpose(1,2).contiguous()
 elif kind=='checkpoint_shape':a['checkpoint_state']=a['checkpoint_state'][...,:127]
 elif kind=='accepted_shape':a['num_accepted_tokens']=a['num_accepted_tokens'][:1]
 elif kind=='accepted_dtype':a['num_accepted_tokens']=a['num_accepted_tokens'].long()
 elif kind=='index_dtype':a['state_indices']=a['state_indices'].long()
 elif kind=='cores':a['block_num']=16
 with pytest.raises(ValueError):commit().commit_recurrent_kda_op(**a)

@pytest.mark.interception
@pytest.mark.npu
@pytest.mark.parametrize('kind',['negative','overflow','duplicate','accepted_negative','accepted_overflow'])
def test_commit_control_rejections_are_atomic(kind):
 a=inputs.to_npu(inputs.make_commit(dict(B=2,N=6,S=9,max_batch=4)))
 if kind=='negative':a['state_indices'][0]=-1
 elif kind=='overflow':a['state_indices'][0]=a['checkpoint_state'].shape[0]
 elif kind=='duplicate':a['state_indices'][1]=a['state_indices'][0]
 elif kind=='accepted_negative':a['num_accepted_tokens'][0]=-1
 elif kind=='accepted_overflow':a['num_accepted_tokens'][0]=10
 before=inputs.digest(a['checkpoint_state'])
 with pytest.raises(ValueError):commit().commit_recurrent_kda(**a)
 assert inputs.digest(a['checkpoint_state'])==before

@pytest.mark.interception
@pytest.mark.parametrize('value',[0.,-1.,1e-40,1e-45,float('nan'),float('inf')])
def test_epsilon_safety_boundary(value):
 with pytest.raises(ValueError,match='rms_norm_eps'):mega()._guards.runtime_scalars(.1,-5.,value)

@pytest.mark.interception
def test_max_batch_rejected():
 a,_,_=inputs.make(dict(B=2,max_batch=1),device='meta')
 with pytest.raises(ValueError,match='max_batch'):mega().mega_recurrent_kda_op(**a)

@pytest.mark.interception
def test_overlapping_pa_storage_rejected():
 slab=torch.zeros(4*3*128,dtype=torch.bfloat16);left=slab.view(4,3,128)[::2]
 with pytest.raises(ValueError,match='overlap'):mega()._guards.validate_aliases({'conv_state':left,'other':slab[2*3*128:3*3*128]},('conv_state',))
