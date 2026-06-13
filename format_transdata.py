#!/usr/bin/env python
# -*- coding:utf-8 -*-

import sys
import math
import numpy as np


def lcm(m, n):
    return (m * n) // math.gcd(m, n)


def ceil(m, n):
    return (m + n - 1) // n


def fz_to_hwcn(data, nchw_shape):
    weight = fz_to_nchw(data, nchw_shape)
    weight = np.transpose(weight, (2, 3, 1, 0))
    return weight


def fz_to_nchw(data, shape):
    Co, Ci, Hk, Wk = shape
    block_k = 16
    date_dtype = data.dtype
    if date_dtype == np.int8 or date_dtype == np.uint8:
        block_k = 32
    if date_dtype == np.float32:
        block_k = 8

    block_n = 16
    Ci1 = math.ceil(Ci / block_k)
    Ci0 = block_k
    Co1 = math.ceil(Co / block_n)
    Co0 = block_n

    # Ci1,Hk*Wk,Co1,Co0,Ci0
    data = data[:Ci1 * Hk * Wk * Co1 * Co0 * Ci0]
    data = data.reshape(Ci1, Hk * Wk, Co1, Co0, Ci0)

    data = data.reshape(Ci1, Hk, Wk, Co1, Co0, Ci0)
    data = np.transpose(data, (3, 4, 0, 5, 1, 2))
    data = data.reshape(Co1 * Co0, Ci1 * Ci0, Hk, Wk)
    print(">>data:", data)

    return data[:Co, :, :, :]


def _NC1HWC0_to_NCHW(tensor):
    """
    input tensor is a 5D feature map,
    with a shape [N, C1, H, W, C0]
    padding C to C1*C0, where C0 = 16
    output: tensor_pad[N, C, H, W]
    """
    Ftemp = np.shape(tensor)
    F = [Ftemp[0], Ftemp[1] * Ftemp[4], Ftemp[2], Ftemp[3]]
    outputData = np.zeros(F, dtype=tensor.dtype)
    for i in range(Ftemp[0]):
        for j in range(Ftemp[1]):
            for k in range(Ftemp[4]):
                outputData[i, j * Ftemp[4] + k, :, :] = tensor[i, j, :, :, k]
    return outputData


def nc1hwc0_to_nhwc(tensor):
    data = _NC1HWC0_to_NCHW(tensor)
    data = np.transpose(data, [0, 2, 3, 1])
    return data


def nc1hwc0_to_nchw(tensor):
    return _NC1HWC0_to_NCHW(tensor)


def nchw_to_nc1hwc0(input_tensor, is_output=False):
    dst_type = input_tensor.dtype
    print("==>nchw_to_nc1hwc0 input dtype:{}".format(dst_type))
    c0 = 16
    if dst_type == np.int8 or dst_type == np.uint8:
        c0 = 32
    if dst_type == np.float32:
        c0 = 8
    pad_c0 = c0
    # if dst_type == np.float32 and is_output:
    #     pad_c0 = 16

    input_shape = input_tensor.shape
    dim_c = input_shape[1]
    pad_value = (pad_c0 - dim_c % pad_c0) % pad_c0
    tmp_tensor = np.pad(input_tensor, ((0, 0), (0, pad_value), (0, 0), (0, 0)),
                        mode="constant", constant_values=((0, 0), (0, 0), (0, 0), (0, 0)))
    dim_c1 = (dim_c + pad_value) // c0
    tmp_tensor = tmp_tensor.reshape((input_shape[0], dim_c1, c0, input_shape[2], input_shape[3]))
    tmp_tensor = tmp_tensor.transpose(0, 1, 3, 4, 2)
    return tmp_tensor


def nchw_to_nc1mc0(input_tensor):
    dst_type = input_tensor.dtype
    print("==>nchw_to_nc1mc0 input dtype:{}".format(dst_type))
    c0 = 16
    if dst_type == np.int8 or dst_type == np.uint8:
        c0 = 32
    if dst_type == np.float32:
        c0 = 8

    input_shape = input_tensor.shape
    dim_c = input_shape[1]
    pad_value = (c0 - dim_c % c0) % c0
    tmp_tensor = np.pad(input_tensor, ((0, 0), (0, pad_value), (0, 0), (0, 0)),
                        mode="constant", constant_values=((0, 0), (0, 0), (0, 0), (0, 0)))
    dim_c1 = (dim_c + pad_value) // c0
    tmp_tensor = tmp_tensor.reshape((input_shape[0], dim_c1, c0, input_shape[2] * input_shape[3]))
    tmp_tensor = tmp_tensor.transpose(0, 1, 3, 2)
    return tmp_tensor


def nhwc_2_nchw(input_tensor):
    shape = input_tensor.shape
    output = input_tensor.transpose(0, 3, 1, 2)
    return output


def nd_to_nc1hwc0(input_tensor):
    align_len = (input_tensor.shape[0] + 15) // 16 * 16

    bias = np.zeros(align_len, input_tensor.dtype)
    for i in range(input_tensor.shape[0]):
        bias[i] = input_tensor[i]

    bias = bias.reshape((1, align_len // 16, 1, 1, 16))
    return bias


def get_gfz_shape(weight_shape, dtype, groups):
    CUBE_K = 16
    if dtype == "float32":
        CUBE_K = 8
    if dtype == "int8":
        CUBE_K = 32

    CUBE_N = 16
    Cout, Cin, kh, kw = weight_shape
    Cin_ori = Cin
    Cout_ori = Cout // groups
    A = lcm(Cin_ori, CUBE_K) // Cin_ori
    B = lcm(Cout_ori, CUBE_N) // Cout_ori
    C = lcm(A, B)
    E = min(C, groups)
    Cin_opt = ceil(E * Cin_ori, CUBE_K)
    Cout_opt = ceil(E * Cout_ori, CUBE_N)
    G = ceil(groups, E)
    filter_shape_gc1hwnc0 = (G * Cin_opt * kh * kw, Cout_opt, CUBE_N, CUBE_K)
    print("=====================>filter_shape_gc1hwnc0:", filter_shape_gc1hwnc0)
    return filter_shape_gc1hwnc0


def shape_nchw_to_5hd(fm_shape, dtype):
    c0 = 16
    if dtype == "int8":
        c0 = 32
    if dtype == "float32":
        c0 = 8
    dim_c = fm_shape[1]
    return (fm_shape[0], ceil(dim_c, c0), fm_shape[2], fm_shape[3], c0)


def shape_nchw_to_nc1mc0(intput_shape, dtype):
    c0 = 16
    if dtype == "int8":
        c0 = 32
    if dtype == "float32":
        c0 = 8

    dim_c = intput_shape[1]
    return intput_shape[0], ceil(dim_c, c0), intput_shape[2] * intput_shape[3], c0


def tuple_2_list(tup):
    if isinstance(tup, tuple):
        new_list = []
        for item in tup:
            new_list.append(item)
        return new_list
    return tup


def nchw_to_fz(in_tensor, groups):
    shape_in = np.shape(in_tensor)
    in_dtype = in_tensor.dtype
    print("===>shape_in:", shape_in)
    print("===>in_dtype:", in_dtype)
    filter_nchw = in_tensor
    # print(filter_nchw)
    CUBE_K = 16
    if in_dtype == np.float32:
        CUBE_K = 8
    if in_dtype == np.int8 or in_dtype == np.uint8:
        CUBE_K = 32

    CUBE_N = 16
    Cout, Cin, kh, kw = shape_in
    Cin_ori = Cin
    Cout_ori = Cout // groups
    print("Cin_ori=", Cin_ori, "Cout_ori=", Cout_ori)
    A = lcm(Cin_ori, CUBE_K) // Cin_ori
    B = lcm(Cout_ori, CUBE_N) // Cout_ori
    C = lcm(A, B)
    E = min(C, groups)
    Cin_opt = ceil(E * Cin_ori, CUBE_K) * CUBE_K
    Cout_opt = ceil(E * Cout_ori, CUBE_N) * CUBE_N
    G = ceil(groups, E)

    print("A=", A, "B=", B, "C=", C, "E=", E)
    print("Cin_opt", Cin_opt)
    print("Cout_opt", Cout_opt)
    print("G:", G)
    filter_shape_gc1hwnc0 = (G, Cin_opt // CUBE_K, kh, kw, Cout_opt, CUBE_K)
    filter_gc1hwnc0 = np.zeros(filter_shape_gc1hwnc0, in_dtype)
    for g in range(groups):
        for ci in range(Cin_ori):
            for co in range(Cout_ori):
                e = g % E
                dst_ci = e * Cin_ori + ci
                dst_co = e * Cout_ori + co
                src_co = g * Cout_ori + co
                filter_gc1hwnc0[g // E, dst_ci // CUBE_K, :, :, dst_co, dst_ci % CUBE_K] = filter_nchw[src_co, ci, :, :]
    dst_4d = filter_gc1hwnc0.reshape(G * (Cin_opt // CUBE_K) * kh * kw, Cout_opt // CUBE_N, CUBE_N, CUBE_K)
    print("===>dst_4d_fz.shape:", dst_4d.shape)
    return dst_4d


def nchw_to_fz_c04(in_tensor):
    shape_in = np.shape(in_tensor)
    in_dtype = in_tensor.dtype
    if len(shape_in) != 4 and shape_in[1] > 4:
        raise RuntimeError("Invalid origin tensor to fz_c04")
    filter_n, filter_c, filter_h, filter_w = shape_in

    CUBE_K = 16
    if in_dtype == np.float32:
        CUBE_K = 8
    if in_dtype == np.int8 or in_dtype == np.uint8:
        CUBE_K = 32
    CUBE_N = 16

    fz_c04_shape = ((4 * filter_h * filter_w + CUBE_K - 1) // CUBE_K,
                    (filter_n + CUBE_N - 1) // CUBE_N,
                    CUBE_N,
                    CUBE_K)
    fz_c04_tensor = np.zeros(fz_c04_shape, in_dtype)
    filter_nhwc = in_tensor.transpose(0, 2, 3, 1)
    filter_nhwc04 = np.zeros((filter_n, filter_h, filter_w, 4), in_dtype)
    filter_nhwc04[:, :, :, 0:filter_c] = filter_nhwc[:, :, :, :]
    filter_nhwc04 = filter_nhwc04.reshape(filter_n, filter_h * filter_w * 4)
    for n in range(filter_n):
        for hwc04 in range(filter_h * filter_w * 4):
            fz_c04_tensor[hwc04 // CUBE_K, n // CUBE_N, n % CUBE_N, hwc04 % CUBE_K] = filter_nhwc04[n, hwc04]
    print("===> fz_c04 shape: ", fz_c04_shape)
    # print(fz_c04_tensor)
    return fz_c04_tensor


def calc_fm_filter_shape(shape_in, shape_w, groups, conv_dtype):
    from tbe.common.platform import CUBE_MKN
    from impl.util import util_conv2d

    c0_val = CUBE_MKN[conv_dtype]['mac'][1]

    cin_ori = shape_in[1] // groups
    cout_ori = shape_w[0] // groups

    enlarge = min(
        util_conv2d.lcm(util_conv2d.lcm(cin_ori, c0_val) // cin_ori, util_conv2d.lcm(cout_ori, 16) // cout_ori), groups)
    c1_opt = math.ceil(cin_ori * enlarge / c0_val)
    cout1_opt = math.ceil(cout_ori * enlarge / 16)
    group_opt = math.ceil(groups / enlarge)
    c1in_ori_align = math.ceil(cin_ori * groups / c0_val)

    fmap_shape_nc1hwc0, filter_shape_frac_z = util_conv2d.conv_layer_cce_shape_calc(
        shape_in, shape_w, conv_dtype, conv_dtype, optim_dict, cout1_opt, c1_opt, group_opt, c1in_ori_align)


if __name__ == "__main__":
    fm_npy_file = sys.argv[1]
    weight_npy_file = sys.argv[2]
    weight_origin_shape = sys.argv[3]
    output_npy_file = sys.argv[4]
    input_dtype = sys.argv[5]
    Co, Ci, Hk, Wk = weight_origin_shape.split(",")
    Co = int(Co)
    Ci = int(Ci)
    Hk = int(Hk)
    Wk = int(Wk)

    data = np.load(fm_npy_file)
    weight = np.load(weight_npy_file)
    output = np.load(output_npy_file)

    print("==>data.shape:", data.shape)
    print("==>weight.shape:", weight.shape)
    print("==>output.shape:", output.shape)

    if "fp32" in input_dtype:
        data = data.reshape(data.shape[0], data.shape[1] * 2, data.shape[2], data.shape[3],
                            data.shape[4] // 2)
        weight = weight.reshape(weight.shape[0], weight.shape[1] * 2, weight.shape[2],
                                weight.shape[3] // 2)
        output = output.reshape(output.shape[0], output.shape[1] * 2, output.shape[2],
                                output.shape[3], output.shape[4] // 2)
        print("==>data.shape:", data.shape)
        print("==>weight.shape:", weight.shape)
        print("==>output.shape:", output.shape)

    data = nc1hwc0_to_nhwc(data)
    weight = fz_to_hwcn(weight, (Co, Ci, Hk, Wk))
    output = nc1hwc0_to_nhwc(output)

    np.save("./dump/target/data.npy", data)
    np.save("./dump/target/weight.npy", weight)
    np.save("./dump/target/output.npy", output)

    print(data)
    print(weight)
    print("==>data.shape:", data.shape)
    print("==>weight.shape:", weight.shape)
    print("==>output.shape:", output.shape)
