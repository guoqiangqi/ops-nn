"""CPU regression for graph-produced inputs; hardware math is tested separately."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
try:
    import torch
except ImportError:
    torch = None

SOURCE = Path(__file__).resolve().parents[2] / 'samples/mega_recurrent_kda_replayssm_mc2/mega_recurrent_kda_replayssm_mc2.py'


@unittest.skipIf(torch is None, 'CPU PyTorch is required')
class BoundDispatch(unittest.TestCase):
    def test_graph_temporaries_and_fixed_communication_buffers(self):
        tree = ast.parse(SOURCE.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MegaKDAReplaySSM_Single_mc2')
        run = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
        dispatch = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_dispatch')
        readonly = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_READONLY' for t in n.targets))
        schema = next(n.value.args[0].value for n in tree.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and isinstance(n.value.func.value, ast.Name) and n.value.func.value.id == '_SCHEMA' and n.value.func.attr == 'define')
        namespace = 'megakda_replayssm_pr6_b4b8_ccu_v2'
        env = dict(torch=torch, _BOUND={}, _READONLY=readonly)
        exec(compile(ast.Module(body=[run, dispatch], type_ignores=[]), str(SOURCE), 'exec'), env)
        definition = torch.library.Library(namespace, 'DEF'); definition.define(schema)
        cpu = torch.library.Library(namespace, 'IMPL', 'CPU'); cpu.impl('run', env['_dispatch'])
        meta = torch.library.Library(namespace, 'IMPL', 'Meta'); meta.impl('run', lambda hidden,*args: hidden.new_empty((hidden.shape[0],7168)))
        values = [torch.zeros((64, 8, 7168), dtype=torch.bfloat16)] + [torch.zeros(1) for _ in range(17)]
        values[14] = torch.ones(1, dtype=torch.int32)
        values[15] = torch.ones(1, dtype=torch.int32)
        args = tuple(values) + (128**-.5, -5., 1e-5)
        binding = SimpleNamespace(arguments=args, plan_id=1, mb=8, packed_full=torch.zeros(1), output=torch.empty((64,7168), dtype=torch.bfloat16), flags=torch.zeros(1,dtype=torch.int32), done=torch.zeros(1,dtype=torch.int32))
        binding._readonly_roots = tuple(args[i].data_ptr() for i in readonly)
        binding._buffer_roots = tuple(t.data_ptr() for t in (binding.packed_full,binding.flags,binding.done))
        calls = []
        def execute(actual, output):
            calls.append(tuple(actual[i].data_ptr() for i in (0,10,14,15)))
            output.copy_(actual[0][:8].reshape_as(output) + actual[10] + actual[15].float())
            actual[9].add_(1)
            for i in (11,12,13): actual[i].copy_(actual[9])
        binding._execute = execute
        env['_BOUND'][1] = binding
        class Layer(torch.nn.Module):
            def forward(self, hidden, checkpoint, indices, accepted):
                actual = list(args)
                actual[0] = hidden + 1
                actual[10] = checkpoint + 2
                actual[14] = indices
                actual[15] = accepted
                return env['run'](binding, tuple(actual))
        layer = Layer()
        compiled = torch.compile(layer, fullgraph=True, dynamic=False, backend='aot_eager')
        for fn in (layer, compiled):
            for value in (1,2,3):
                hidden = torch.full_like(args[0], value)
                checkpoint = torch.full_like(args[10], value)
                indices = args[14].clone()
                accepted = torch.full_like(args[15], value)
                output = fn(hidden, checkpoint, indices, accepted)
                self.assertTrue(torch.equal(output, torch.full_like(output, 3*value+3)))
        self.assertEqual(len(calls), 6)
        self.assertTrue(all(ptrs[0] != args[0].data_ptr() and ptrs[1] != args[10].data_ptr() for ptrs in calls))
        with self.assertRaisesRegex(ValueError, 'readonly inputs or scalars'):
            env['run'](binding, (*args[:18], 128**-.5, -5., 1e-6))
        old = args[1].data
        args[1].data = torch.ones(2)
        try:
            with self.assertRaisesRegex(ValueError, 'readonly storage'):
                env['run'](binding, args)
        finally:
            args[1].data = old
        binding.flags = binding.flags.clone()
        with self.assertRaisesRegex(ValueError, 'buffer storage'):
            env['_dispatch'](args[0],args[9],args[10],args[11],args[12],args[13],args[14],args[15],1)
        torch._dynamo.reset()

if __name__ == '__main__':
    unittest.main()
