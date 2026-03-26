import torch

from .golden import quant_batch_matmul_v3_golden
from .inputs import quant_batch_matmul_v3_inputs

def golden(x1, x2, scale, offset, bias):
    # y = ((torch.matmul(x1.to(torch.int32), x2.to(torch.int32)) + bias.to(torch.int32)) * scale.to(torch.float32) + offset.to(torch.float32)).to(torch.float16)
    y = ((torch.matmul(x1.to(torch.int32), x2.to(torch.int32))) * scale.to(torch.float32)).to(torch.float16)
    return y

def golden_ttk(x1, x2, scale, offset, bias, pertoken_scale):
    x1 = x1.numpy()
    x2 = x2.numpy()
    scale = scale.numpy()
    offset = None
    bias = None
    x1, x2, input_deq_scale, offset, bias, pertoken_scale = quant_batch_matmul_v3_inputs(
        x1, x2, scale, offset, bias, pertoken_scale, dtype = -1,
        transpose_x1 = False, transpose_x2 = False,
        group_size = 0,
        output_dtypes = ['float32'], testcase_name = 'testcase_name')

    out = quant_batch_matmul_v3_golden(x1, x2, input_deq_scale, offset, bias, pertoken_scale, dtype = -1,
        transpose_x1 = False, transpose_x2 = False,
        group_size = 0,
        short_soc_version = 'Ascend910B',
        input_dtypes = ['int8', 'int8', 'uint64', 'float32', 'int32'], output_dtypes = ['float16'], testcase_name = 'testcase_name')
    return out

if __name__ == '__main__':
    m, k, n = 4, 5, 6

    x1 = torch.randint(-10, 10, [m, k], device='cpu', dtype=torch.int8)
    x2 = torch.randint(-10, 10, [k, n], device='cpu', dtype=torch.int8)
    scale = torch.rand([n], device='cpu', dtype=torch.float32)
    # scale *= 0
    # scale += 1
    offset = None
    bias = torch.randint(-10, 10, [n], device='cpu', dtype=torch.int32)
    pertoken_scale = None
    g1 = golden(x1, x2, scale, offset, bias).numpy()
    g2 = golden_ttk(x1, x2, scale, offset, bias, pertoken_scale)
    print(g1)
    print(g2)
