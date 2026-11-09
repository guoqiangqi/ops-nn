"""CPU orchestration tests of actual server source; Native launch is a spy."""
import ast
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


class NoValidation:
    def __getattr__(self, name):
        raise AssertionError('graph entered InputValidation.' + name)


def extract(path, names, ns):
    tree = ast.parse((ROOT/path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT/path), 'exec'), ns)
    return ns


@pytest.fixture
def commit(monkeypatch):
    monkeypatch.setattr(torch, 'npu', SimpleNamespace(is_current_stream_capturing=lambda:False), raising=False)
    launch = Mock()
    ns = dict(torch=torch, InputValidation=NoValidation(), _resolve_block_num=lambda ref:32,
              _commit_launch_blocks=lambda *args:8, _get_compiled_commit_kernel=lambda:launch)
    extract('samples/commit_recurrent_kda/commit_recurrent_kda.py',
            {'commit_recurrent_kda', '_execute_commit_unchecked', '_commit_recurrent_kda_meta',
             '_commit_recurrent_kda_privateuse1'}, ns)
    args = (torch.zeros(8,1,128,128), torch.empty(8,1,8,128), torch.empty(8,1,8,128,dtype=torch.float16),
            torch.empty(8,1,8,128), torch.tensor([0,0],dtype=torch.int32), torch.tensor([0,0],dtype=torch.int32))
    return ns,args,launch


def test_commit_meta_no_validation(commit):
    ns,args,launch = commit
    assert ns['_commit_recurrent_kda_meta'](*args) is None
    launch.assert_not_called()


def test_commit_graph_runtime_no_validation_even_outside_capture(commit):
    ns,args,launch = commit
    ns['_commit_recurrent_kda_privateuse1'](*args)
    launch.assert_called_once()


def test_commit_direct_capture_no_validation(commit, monkeypatch):
    ns,args,launch = commit
    monkeypatch.setattr(torch.npu,'is_current_stream_capturing',lambda:True)
    ns['commit_recurrent_kda'](*args)
    launch.assert_called_once()


def test_commit_eager_still_validates(commit):
    ns,args,launch = commit
    with pytest.raises(AssertionError,match='commit_metadata'):
        ns['commit_recurrent_kda'](*args)
    launch.assert_not_called()


def test_commit_fullgraph_fake_and_runtime_entries(commit):
    ns,args,launch = commit
    lib = torch.library.Library('kda_unchecked_regression', 'DEF')
    lib.define('commit(Tensor(a!) cp, Tensor u, Tensor k, Tensor decay, Tensor accepted, Tensor indices) -> ()')
    lib.impl('commit',ns['_commit_recurrent_kda_privateuse1'],'CPU')
    lib.impl('commit',ns['_commit_recurrent_kda_meta'],'Meta')
    def fn(*values):
        torch.ops.kda_unchecked_regression.commit(*values)
        return values[0].clone()
    compiled = torch.compile(fn,backend='eager',fullgraph=True)
    torch.testing.assert_close(compiled(*args),args[0])
    assert launch.call_count == 1


@pytest.fixture
def mega(monkeypatch):
    monkeypatch.setattr(torch,'npu',SimpleNamespace(is_current_stream_capturing=lambda:False,
                        get_device_properties=lambda device:SimpleNamespace(cube_core_num=32,vector_core_num=64),
                        current_stream=lambda device:None),raising=False)
    module = SimpleNamespace(execute_optimized=Mock(side_effect=lambda a,*args:(torch.empty_like(a['hidden_states']),())),
                             execute_variable=Mock(side_effect=lambda a,*args:(torch.empty_like(a['hidden_states']),())))
    ns = dict(torch=torch,InputValidation=NoValidation(),VALID_CORES=(8,16,24,28,32),
              S8_SEQUENCE_LENGTH=8,S4_SEQUENCE_LENGTH=4,MODEL_HEAD_COUNT=96,implementation=lambda heads:module,
              cannbotdsl=SimpleNamespace(get_platform_info=lambda **kw:SimpleNamespace(cube_core_num=32,vector_core_num=64)))
    extract('samples/mega_recurrent_kda/mega_recurrent_kda.py',
            {'resolve_core_count','_execute_mega','mega_recurrent_kda','_mega_recurrent_kda_meta',
             '_mega_recurrent_kda_privateuse1'},ns)
    ns['_mega_graph_signature'] = inspect.signature(ns['mega_recurrent_kda'])
    a={name:torch.empty(1) for name in inspect.signature(ns['mega_recurrent_kda']).parameters
       if name not in {'scale','lower_bound','rms_norm_eps','cu_seqlens'}}
    a.update(hidden_states=torch.empty(8,8,7168),state_indices=torch.tensor([0]*8,dtype=torch.int32),
             beta_projection_weight=torch.empty(12,7168),scale=0.1,lower_bound=-5.0,rms_norm_eps=1e-6,cu_seqlens=None)
    return ns,a,module


def test_mega_meta_no_validation(mega):
    ns,a,module=mega
    result=ns['_mega_recurrent_kda_meta'](**a)
    assert result[0].device.type=='meta' and result[0].shape==a['hidden_states'].shape
    assert result[1] is a['conv_state']
    module.execute_optimized.assert_not_called()


@pytest.mark.parametrize('sequence',[4,8])
def test_mega_graph_runtime_no_validation(mega,sequence):
    ns,a,module=mega
    a['hidden_states']=torch.empty(8,sequence,7168)
    result=ns['_mega_recurrent_kda_privateuse1'](**a)
    assert result[0].shape==a['hidden_states'].shape
    module.execute_optimized.assert_called_once()
    assert module.execute_optimized.call_args.args[2]==sequence


def test_mega_direct_capture_no_validation(mega,monkeypatch):
    ns,a,module=mega
    monkeypatch.setattr(torch.npu,'is_current_stream_capturing',lambda:True)
    ns['mega_recurrent_kda'](**a)
    module.execute_optimized.assert_called_once()


def test_mega_eager_still_validates(mega):
    ns,a,module=mega
    with pytest.raises(AssertionError,match='mega_metadata'):ns['mega_recurrent_kda'](**a)
    module.execute_optimized.assert_not_called()


def test_mega_th_graph_dispatch_does_not_read_prefix(mega):
    ns,a,module=mega
    a['hidden_states']=torch.empty(13,7168)
    a['cu_seqlens']=object() # Any attempt to read values would fail.
    ns['_mega_recurrent_kda_privateuse1'](**a)
    assert module.execute_variable.call_args.args[1] is None
    assert module.execute_variable.call_args.args[0]['cu_seqlens'] is a['cu_seqlens']
    module.execute_optimized.assert_not_called()


class NoHostRead(torch.Tensor):
    def cpu(self,*a,**kw):raise AssertionError('cu_seqlens.cpu')
    def tolist(self,*a,**kw):raise AssertionError('cu_seqlens.tolist')
    def item(self,*a,**kw):raise AssertionError('cu_seqlens.item')


@pytest.mark.parametrize('tp',[4,8,16])
def test_th_host_wrapper_passes_device_prefix_to_native_without_reading(tp,monkeypatch):
    heads=96//tp
    monkeypatch.setitem(sys.modules,'torch_npu',SimpleNamespace(npu_format_cast=lambda x,fmt:x))
    launched=Mock()
    ns=dict(torch=torch,HEADS=heads,D=128,_physical_span=lambda x:x,compiled_handle=lambda *args:launched)
    extract(f'samples/mega_recurrent_kda/mega_recurrent_kda_tp{tp}.py',{'execute_variable'},ns)
    a={name:torch.empty(1) for name in ('qkv_projection_weight','decay_projection_a_weight','decay_projection_b_weight',
       'output_gate_projection_weight','output_norm_weight','output_projection_weight','conv_state','checkpoint_state',
       'state_indices','conv_num_accepted_tokens','A_log','dt_bias','replay_u','replay_k','replay_decay')}
    a.update(hidden_states=torch.zeros(13,7168,dtype=torch.bfloat16), beta_projection_weight=torch.zeros(heads,7168,dtype=torch.bfloat16),
             conv1d_weight=torch.empty(4,3*heads*128),cu_seqlens=torch.tensor([0,5,13],dtype=torch.int32).as_subclass(NoHostRead),
             scale=0.1,lower_bound=-5.0,rms_norm_eps=1e-6)
    for name in ('replay_u','replay_k','replay_decay'): a[name]=torch.empty(8,heads,8,128)
    out,keep=ns['execute_variable'](a,None,32)
    launched.assert_called_once()
    assert any(x is a['cu_seqlens'] for x in launched.call_args.args)
    assert out.shape==a['hidden_states'].shape


def test_mega_fullgraph_fake_and_runtime_entries(mega):
    ns,a,module=mega
    path=ROOT/'samples/mega_recurrent_kda/mega_recurrent_kda.py'
    tree=ast.parse(path.read_text())
    call=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='define')
    schema=ast.literal_eval(call.args[0])
    lib=torch.library.Library('kda_mega_unchecked_regression','DEF')
    lib.define(schema)
    lib.impl('mega_recurrent_kda',ns['_mega_recurrent_kda_privateuse1'],'CPU')
    lib.impl('mega_recurrent_kda',ns['_mega_recurrent_kda_meta'],'Meta')
    def fn(*values):return torch.ops.kda_mega_unchecked_regression.mega_recurrent_kda(*values)[0]
    compiled=torch.compile(fn,backend='eager',fullgraph=True)
    values=tuple(a[name] for name in inspect.signature(ns['mega_recurrent_kda']).parameters)
    assert compiled(*values).shape==a['hidden_states'].shape
    module.execute_optimized.assert_called_once()
