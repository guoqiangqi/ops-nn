"""CPU tests for communication lifetime across mathematical layer bindings."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

SOURCE = Path(__file__).resolve().parents[2] / 'samples/mega_recurrent_kda_replayssm_mc2/mega_recurrent_kda_replayssm_mc2.py'

class CommunicationPool(unittest.TestCase):
    def setUp(self):
        tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
        factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_communication_binding')
        clear = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'clear_mega_recurrent_kda_replayssm_mc2_cache')
        calls = self.calls = []
        class Shared:
            def __init__(self, binding, library, path, tuner):
                calls.append(('allocate', binding.group.group_name))
                self.group = binding.group
                self.users = set()
                if path == 'fail':
                    self.allocated = True
                    raise RuntimeError('registration failed')
                self.CCU_binary_sha256 = library['binary_sha256']
                self.ready, self.failure = True, None
            def close(self):
                calls.append(('close', self.group.group_name))
        self.env = dict(_COMMUNICATION_BINDINGS={}, _SharedCommunication=Shared,
                        _BOUND={}, _GROUP_BINDINGS={}, torch=NS(compiler=NS(is_compiling=lambda:False), npu=NS(is_current_stream_capturing=lambda:False)))
        exec(compile(ast.Module(body=[factory, clear],type_ignores=[]),str(SOURCE),'exec'),self.env)
        self.group=NS(group_name='tp8')
        self.library={'binary_sha256':'same-library'}

    def layer(self, group=None, shape=(64,8,7168)):
        return NS(group=group or self.group, device='npu:0', arguments=(NS(shape=shape),object()))

    def test_many_layer_weights_reuse_one_communication(self):
        roots=[self.env['_communication_binding'](self.layer(),self.library,'library','tuner') for _ in range(64)]
        self.assertTrue(all(x is roots[0] for x in roots))
        self.assertEqual(self.calls,[('allocate','tp8')])
        self.assertEqual(len(self.env['_COMMUNICATION_BINDINGS']),1)

    def test_group_geometry_and_library_identity(self):
        bind=self.env['_communication_binding']
        original=bind(self.layer(),self.library,'library','tuner')
        self.assertIs(bind(self.layer(),self.library,'another-copy','tuner'),original)
        with self.assertRaisesRegex(RuntimeError,'old communication group'):
            bind(self.layer(NS(group_name='tp8')),self.library,'library','tuner')
        with self.assertRaisesRegex(RuntimeError,'one communication library'):
            bind(self.layer(),{'binary_sha256':'different'},'library','tuner')
        self.assertIsNot(bind(self.layer(shape=(32,8,7168)),self.library,'library','tuner'),original)

    def test_failure_does_not_repeat_allocations(self):
        bind=self.env['_communication_binding']
        with self.assertRaisesRegex(RuntimeError,'registration failed'):
            bind(self.layer(),self.library,'fail','tuner')
        with self.assertRaisesRegex(RuntimeError,'previously failed'):
            bind(self.layer(),self.library,'library','tuner')
        self.assertEqual(self.calls,[('allocate','tp8')])
        self.assertTrue(next(iter(self.env['_COMMUNICATION_BINDINGS'].values())).allocated)
        self.env['clear_mega_recurrent_kda_replayssm_mc2_cache'](self.group)
        self.assertEqual(self.calls[-1],('close','tp8'))

    def test_group_cleanup_retires_all_layers_then_shared_resources(self):
        self.env['_communication_binding'](self.layer(),self.library,'library','tuner')
        for i in range(32):
            def close(index=i):
                self.calls.append(('layer-close',index))
                self.env['_BOUND'].pop(index)
            layer=NS(group=self.group,close=close)
            self.env['_BOUND'][i]=layer
            self.env['_GROUP_BINDINGS'][i]=layer
        clear=self.env['clear_mega_recurrent_kda_replayssm_mc2_cache']
        clear(self.group);clear(self.group)
        self.assertEqual(self.calls[-1],('close','tp8'))
        self.assertEqual(sum(x[0]=='close' for x in self.calls),1)
        self.assertFalse(self.env['_BOUND'] or self.env['_GROUP_BINDINGS'] or self.env['_COMMUNICATION_BINDINGS'])

    def test_actual_constructor_allocates_one_workspace_and_stream_pair(self):
        import ctypes
        import json
        tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
        nodes=[n for n in tree.body if (isinstance(n,ast.ClassDef) and n.name=='_SharedCommunication') or (isinstance(n,ast.FunctionDef) and n.name=='_communication_binding')]
        calls=[]
        class Tensor:
            def __init__(self,shape):self.shape=shape
            def __setitem__(self,key,value):pass
            def data_ptr(self):return 4096
            def numel(self):return 64
            def record_stream(self,stream):pass
        class Fn:
            def __init__(self,name,result):self.name,self.result=name,result
            def __call__(self,*args):calls.append(self.name);return self.result
        library=NS(mc2_column_error=Fn('error',b''),mc2_column_prepare=Fn('prepare',123),
                   mc2_column_set_target=Fn('target',0),mc2_column_resources=Fn('report',b'{"instance":1}'),
                   mc2_column_launch_ready=Fn('ready',0),mc2_column_launch_data=Fn('data',0),
                   mc2_column_launch_finish=Fn('finish',0),mc2_column_free=Fn('free',None))
        def tensor(shape,**kwargs):calls.append('tensor');return Tensor(shape)
        def stream():calls.append('stream');return object()
        ct=NS(**{name:getattr(ctypes,name) for name in ('c_char_p','c_void_p','c_int','c_uint32','c_uint64','POINTER')},CDLL=lambda path:library)
        hccl=NS(get_comm_handle=lambda name:1,register_mem=Fn('register-mem',7))
        env=dict(torch=NS(zeros=tensor,empty=tensor,int32='int32',bfloat16='bf16',device=lambda kind:kind,npu=NS(Stream=stream)),
                 ctypes=ct,json=json,_hccl=hccl,_NEXT=1,_COMMUNICATION_BINDINGS={},
                 acquire_mesh=lambda *a:([1,2,3,4,5,6,7],0,{}),_register_tuner_scope=lambda *a:None)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),'exec'),env)
        group=NS(group_name='tp8',_get_backend=lambda dev:NS(get_hccl_comm_name=lambda idx:'comm'))
        layer=NS(group=group,device=NS(index=0),rank=0,tp=8,mb=8,batch=64,
                 arguments=(NS(shape=(64,8,7168)),),spec={'publish_rows':64,'chunks':8})
        # Namespace devices are unhashable; real torch.device is hashable.
        class Device:
            index=0
        layer.device=Device()
        roots=[env['_communication_binding'](layer,{'binary_sha256':'x','source_sha256':'y'},'library','tuner') for _ in range(64)]
        self.assertTrue(all(v is roots[0] for v in roots))
        self.assertEqual(calls.count('tensor'),4)
        self.assertEqual(calls.count('stream'),2)
        self.assertEqual(calls.count('register-mem'),1)
        self.assertEqual(calls.count('prepare'),1)
        roots[0].close();self.assertEqual(calls.count('free'),1)

if __name__ == '__main__':
    unittest.main()
