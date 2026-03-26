def check_func_in(name, file):
    if name in file:
        return True

if __name__ == '__main__':
    fns = open('/mnt/workspace/gitCode/cann/ops-nn/examples/pybind/quant_batch_matmul_v3/op_tiling/function.txt', 'r').read().split('\n')
    basic_file = open('/mnt/workspace/gitCode/cann/ops-nn/examples/pybind/quant_batch_matmul_v3/op_tiling/quant_batch_matmul_v3_basic_tiling.asc', 'r').read()
    base_file = open('/mnt/workspace/gitCode/cann/ops-nn/examples/pybind/quant_batch_matmul_v3/op_tiling/quant_batch_matmul_v3_tiling_base.asc', 'r').read()
    tiling_file = open('/mnt/workspace/gitCode/cann/ops-nn/examples/pybind/quant_batch_matmul_v3/op_tiling/quant_batch_matmul_v3_tiling.asc', 'r').read()
    for fn in fns:
        fn = fn.split('#')[0].strip()
        _fn = fn.split(':')[-1].strip()
        _from = fn.split(':')[0]
        if _from == 'Basic Function':
            file = basic_file
        elif _from == 'Base Function':
            file = base_file
        elif _from == 'Function':
            file = tiling_file
        else:
            continue
        result = check_func_in(_fn, file)
        # print(fn, result)
        if not result:
            print('找不到:', fn)
