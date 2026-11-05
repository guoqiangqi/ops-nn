"""CPU/Torch fullgraph contract test; collective and Native execution are mocks."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
try:
    import torch
except ImportError:
    torch=None

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'samples/mega_recurrent_kda_replayssm_mc2/mega_recurrent_kda_replayssm_mc2.py'

@unittest.skipIf(torch is None, 'CPU PyTorch is required')
class BoundDispatch(unittest.TestCase):
    def test_complete_opaque_call_and_storage_guards(self):
        tree=ast.parse(SOURCE.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MegaKDAReplaySSM_Single_mc2')
        run=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        dispatch=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_dispatch')
        schema=next(n.value.args[0].value for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=='_SCHEMA' and n.value.func.attr=='define')
        readonly=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_READONLY' for t in n.targets))
        env=dict(torch=torch,_BOUND={},_READONLY=readonly)
        exec(compile(ast.Module(body=[run,dispatch],type_ignores=[]),str(SOURCE),'exec'),env)
        definition=torch.library.Library('megakda_replayssm_pr6_b4b8_ccu','DEF');definition.define(schema)
        cpu=torch.library.Library('megakda_replayssm_pr6_b4b8_ccu','IMPL','CPU');cpu.impl('run',env['_dispatch'])
        meta=torch.library.Library('megakda_replayssm_pr6_b4b8_ccu','IMPL','Meta');meta.impl('run',lambda *args:None)
        values=[torch.zeros((64,8,7168),dtype=torch.bfloat16)]+[torch.zeros(1) for _ in range(17)]
        args=tuple(values)+(128**-.5,-5.,1e-5)
        b=SimpleNamespace(arguments=args,plan_id=1,mb=8,packed_full=torch.zeros(1),output=torch.empty((64,7168),dtype=torch.bfloat16),flags=torch.zeros(1,dtype=torch.int32),done=torch.zeros(1,dtype=torch.int32))
        b._static_input_roots=(args[0].data_ptr(),args[10].data_ptr());b._readonly_roots=tuple(args[i].data_ptr() for i in readonly)
        b._buffer_roots=tuple(t.data_ptr() for t in (b.packed_full,b.output,b.flags,b.done))
        for i in (0,10):torch._dynamo.mark_static_address(args[i])
        calls=[]
        def execute(actual,output):
            calls.append(actual[18:]);output.copy_(actual[0][:8].reshape_as(output))
            actual[9].add_(1)
            for i in (11,12,13):actual[i].copy_(actual[9])
        b._execute=execute;env['_BOUND'][1]=b
        graphs=[]
        def backend(gm,inputs):graphs.append(gm);return gm.forward
        class Layer(torch.nn.Module):
            def forward(self,hidden):
                return env['run'](b,(hidden,*args[1:]))
        eager=Layer();args[0].fill_(2);self.assertTrue(torch.equal(eager(args[0]),args[0][:8]))
        compiled=torch.compile(eager,fullgraph=True,dynamic=False,backend=backend)
        for value in (3,4,5):
            args[0].fill_(value);self.assertTrue(torch.equal(compiled(args[0]),args[0][:8]))
        self.assertEqual(len(graphs),1)
        custom=[n for n in graphs[0].graph.nodes if n.op=='call_function' and 'megakda_replayssm_pr6_b4b8_ccu.run' in str(n.target)]
        self.assertEqual(len(custom),1);self.assertEqual(len(custom[0].args),11)
        self.assertEqual(calls,[(128**-.5,-5.,1e-5)]*4)
        self.assertEqual(args[9].item(),4);self.assertEqual(args[10].item(),0)
        before=len(calls)
        with self.assertRaisesRegex(ValueError,'hidden/checkpoint'):eager(args[0].clone())
        altered=(*args[:18],128**-.5,-5.,1e-6)
        with self.assertRaisesRegex(ValueError,'readonly inputs or scalars'):env['run'](b,altered)
        original=args[1].data;args[1].data=torch.ones(2)
        try:
            with self.assertRaisesRegex(ValueError,'readonly storage'):eager(args[0])
        finally:args[1].data=original
        with self.assertRaisesRegex(ValueError,'buffer storage'):
            env['_dispatch'](args[0],args[9],args[10],args[11],args[12],args[13],b.packed_full,b.output.clone(),b.flags,b.done,1)
        self.assertEqual(len(calls),before)
        torch._dynamo.reset()

if __name__=='__main__':unittest.main()
