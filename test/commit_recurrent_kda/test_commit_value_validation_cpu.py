"""CPU tests for real Commit validation; no Native/NPU execution."""
import ast
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

@pytest.fixture
def validator(monkeypatch):
    path=Path(__file__).resolve().parents[2]/'samples/commit_recurrent_kda/commit_recurrent_kda.py'
    tree=ast.parse(path.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='InputValidation')
    cls.body=[n for n in cls.body if getattr(n,'name','') in {'require','_bounded','validate_commit_values'}]
    ns={'torch':torch}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(path),'exec'),ns)
    monkeypatch.setattr(torch,'npu',SimpleNamespace(is_current_stream_capturing=lambda:False),raising=False)
    return ns['InputValidation'].validate_commit_values

def args(slots,counts):
    return dict(state_indices=torch.tensor(slots),num_accepted_tokens=torch.tensor(counts),checkpoint_state=torch.empty(8,1),replay_u=torch.empty(8,1,8))

@pytest.mark.parametrize('slots,counts', [([5,0,0],[2,0,0]),([5,2,0],[0,0,0]),([0,0],[0,0]),([5,2],[8,0])])
def test_valid_inputs(validator,slots,counts):validator(args(slots,counts))

@pytest.mark.parametrize('slots,counts', [([5,5,0],[0,0,0]),([5,5],[0,1]),([5,5],[1,0]),([5,5],[1,1]),([0],[1]),([5,0,0],[2,0,1]),([-1],[0]),([8],[0]),([5],[-1]),([5],[9])])
def test_invalid_inputs(validator,slots,counts):
    with pytest.raises(ValueError):validator(args(slots,counts))

def test_capture_does_not_read_values(validator,monkeypatch):
    monkeypatch.setattr(torch.npu,'is_current_stream_capturing',lambda:True)
    validator({})

def test_fullgraph_skips_value_and_capture_queries(validator,monkeypatch):
    def forbidden():raise AssertionError('capture query must not run during Dynamo tracing')
    monkeypatch.setattr(torch.npu,'is_current_stream_capturing',forbidden)
    def fn(slots,counts,x):
        validator(dict(state_indices=slots,num_accepted_tokens=counts,checkpoint_state=x,replay_u=x))
        return x+1
    compiled=torch.compile(fn,backend='eager',fullgraph=True)
    x=torch.ones(8,1)
    torch.testing.assert_close(compiled(torch.tensor([5,5]),torch.tensor([1,1]),x),x+1)
    torch.testing.assert_close(compiled(torch.tensor([0,0]),torch.tensor([2,2]),x),x+1)
