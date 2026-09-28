import importlib.util
from pathlib import Path
P=Path('/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4')
spec=importlib.util.spec_from_file_location('bench',P/'bench.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
b.torch.set_num_threads(8);b.torch.npu.set_device(0)
x=b.make_cpu_inputs(1,7168,36864,20260922);run,info=b.make_device_op(x,b.torch.bfloat16,'npu:0','nz');y=run();b.torch.npu.synchronize();print('DUMP COMPLETE',info)
