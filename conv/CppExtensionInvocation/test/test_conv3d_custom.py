import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
import custom_ops
import copy
import math

torch.npu.conv.allow_hf32 = False
torch.npu.config.allow_internal_format = False
torch.npu.set_compile_mode(jit_compile=False)

CUBE_N = 16

K0_MAP = {
    torch.float32: 8,
    torch.float16: 16,
    torch.bfloat16: 16,
}


def lcm(m, n):
    return (m * n) // math.gcd(m, n)


def ceil(m, n):
    return (m + n - 1) // n


def ncdhw_to_ndc1hwc0(input_tensor):
    cube_k = K0_MAP[input_tensor.dtype]
    input_shape = input_tensor.shape
    dim_c = input_shape[1]
    pad_value = (cube_k - dim_c % cube_k) % cube_k
    res_tensor = torch.nn.functional.pad(input_tensor, (0, 0, 0, 0, 0, 0, 0, pad_value), mode="constant", value=0)
    dim_c1 = (dim_c + pad_value) // cube_k
    res_tensor = res_tensor.reshape((input_shape[0], dim_c1, cube_k, input_shape[2], input_shape[3], input_shape[4]))
    res_tensor = res_tensor.permute(0, 3, 1, 4, 5, 2)
    return res_tensor.contiguous()


def ndc1hwc0_to_ncdhw(output_tensor, real_cout):
    def ndc1hwc0_to_ndchw():
        output_shape = output_tensor.shape
        res_shape = [output_shape[0], output_shape[1], real_cout, output_shape[3], output_shape[4]]
        res_tensor = torch.zeros(res_shape, dtype=output_tensor.dtype)
        for i in range(output_shape[0]):
            for j in range(output_shape[1]):
                for k in range(output_shape[2]):
                    for m in range(output_shape[5]):
                        if k * output_shape[5] + m < real_cout:
                            res_tensor[i, j, k * output_shape[5] + m, :, :] = output_tensor[i, j, k, :, :, m]
        return res_tensor

    res_tensor = ndc1hwc0_to_ndchw()
    res_tensor = res_tensor.permute(0, 2, 1, 3, 4)
    return res_tensor.contiguous()


def ncdhw_to_fz3d(filter_tensor, groups=1):
    cube_k = K0_MAP[filter_tensor.dtype]

    cout, cin_ori, dk, kh, kw = filter_tensor.shape
    cout_ori = cout // groups
    enlarge = min(lcm(lcm(cin_ori, cube_k) // cin_ori, lcm(cout_ori, CUBE_N) // cout_ori), groups)
    cin_opt = ceil(enlarge * cin_ori, cube_k) * cube_k
    cout_opt = ceil(enlarge * cout_ori, CUBE_N) * CUBE_N
    group_opt = ceil(groups, enlarge)

    filter_shape_gdc1hwnc0 = [group_opt, dk, cin_opt // cube_k, kh, kw, cout_opt, cube_k]
    res_tensor = torch.zeros(filter_shape_gdc1hwnc0, dtype=filter_tensor.dtype)
    for g in range(groups):
        for ci in range(cin_ori):
            for co in range(cout_ori):
                for kernel_d in range(dk):
                    e = g % enlarge
                    dst_ci = e * cin_ori + ci
                    dst_co = e * cout_ori + co
                    src_co = g * cout_ori + co
                    res_tensor[g // enlarge, kernel_d, dst_ci // cube_k, :, :, dst_co,
                    dst_ci % cube_k] = filter_tensor[
                                       src_co, ci,
                                       kernel_d, :,
                                       :]
    res_tensor = res_tensor.reshape(group_opt * dk * (cin_opt // cube_k) * kh * kw, cout_opt // CUBE_N, CUBE_N,
                                    cube_k)
    return res_tensor.contiguous()


def cpu_conv3d(input_tensor, weight_tensor, bias, fmap_shape, weight_shape, bias_flag, stride,
               padding, dilation, groups, dtype):
    cpu_dtype = dtype
    if dtype == torch.float16:
        cpu_dtype = torch.float32
        input_tensor = input_tensor.to(dtype=cpu_dtype)
        weight_tensor = weight_tensor.to(dtype=cpu_dtype)
        bias = bias.to(dtype=cpu_dtype)
    with torch.no_grad():
        model0 = torch.nn.Conv3d(fmap_shape[1], weight_shape[0],
                                 (weight_shape[2], weight_shape[3], weight_shape[4]),
                                 bias=bias_flag, stride=stride, padding=padding, dilation=dilation,
                                 groups=groups, dtype=cpu_dtype)
        model0.weight.data = weight_tensor
        if bias_flag:
            model0.bias.data = bias
        output_tensor = model0(input_tensor)
    if dtype == torch.float16:
        output_tensor = output_tensor.to(torch.float16)
    return output_tensor


class TestCustomConv3d(TestCase):
    def test_conv3d_custom(self):
        input_tensor = torch.randn(16, 128, 16, 80, 80).to(torch.float32).npu()
        weight_tensor1 = torch.randn(128, 128, 3, 3, 3).to(torch.float32)
        weight_tensor = ncdhw_to_fz3d(weight_tensor1)
        weight_tensor = weight_tensor.view(3, 16, 3, 3, 8, 16, 8).npu()
        bias_tensor = torch.randn(128).to(torch.float32).npu()
        model0 = custom_ops.Conv3dCustom(input_tensor.shape[1], weight_tensor1.shape[0], (3, 3, 3))
        model0.weight.data = weight_tensor
        model0.bias.data = bias_tensor
        output_tensor = model0(input_tensor)

        model0 = torch.nn.Conv3d(input_tensor.shape[1], weight_tensor1.shape[0], (3, 3, 3)).npu()
        model0.weight.data = weight_tensor1.npu()
        model0.bias.data = bias_tensor
        output_tensor1 = model0(input_tensor)
        print(f"compare REAL_NPU Result vs NPU Result: "
              f"{torch.allclose(output_tensor1, output_tensor, rtol=1e-07, atol=1e-07, equal_nan=True)}\n")


if __name__ == "__main__":
    run_tests()
