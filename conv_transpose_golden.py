@register_golden(["conv3d_transpose", "conv3d_transpose_d", "conv3d_transpose_v2"],
                 need_original_input_arrays=True)
def _conv3d_transpose(context: "tbetoolkits.UniversalTestcaseStructure"):
    out_backprop, conv_filter, bias, offset_w = context.original_input_arrays
    input_size = context.other_runtime_params.get("input_size")
    strides = context.other_runtime_params.get("strides")
    pads = context.other_runtime_params.get("pads")
    dilations = context.other_runtime_params.get("dilations")
    groups = context.other_runtime_params.get('groups', 1)
    data_format = context.other_runtime_params.get("data_format", "NDHWC")
    output_padding = context.other_runtime_params.get("output_padding", (0, 0, 0, 0, 0))
    ori_formats = context.stc_input_ori_formats
    output_dtype = context.output_dtypes[0]
    output_formats = context.output_formats[0]

    # noinspection PyUnresolvedReferences
    import torch
    import tensorflow as tf
    tf.compat.v1.disable_eager_execution()
    n_index, d_index = data_format.index("N"), data_format.index("D")
    h_index, w_index, c_index = data_format.index("H"), data_format.index("W"), data_format.index("C")
    strided, strideh, stridew = strides[d_index], strides[h_index], strides[w_index]
    dilationd, dilationh, dilationw = dilations[d_index], dilations[h_index], dilations[w_index]
    IN, ID, IH, IW, IC = (input_size[n_index], input_size[d_index], input_size[h_index], input_size[w_index],
                          input_size[c_index])
    input_size_torch = [IN, IC, ID, IH, IW]
    # out_backprop info, and data to NCDHW
    yn_index, yd_index = ori_formats[-4].index("N"), ori_formats[-4].index("D")
    yh_index, yw_index, yc_index = ori_formats[-4].index("H"), ori_formats[-4].index("W"), ori_formats[-4].index("C")
    out_backprop = out_backprop.transpose(yn_index, yc_index, yd_index, yh_index, yw_index)
    YN, YC, YD, YH, YW = out_backprop.shape

    # filter info, and data to NCDHW
    kn_index, kd_index = ori_formats[-3].index("N"), ori_formats[-3].index("D")
    kh_index, kw_index, kc_index = ori_formats[-3].index("H"), ori_formats[-3].index("W"), ori_formats[-3].index("C")
    conv_filter = conv_filter.transpose(kn_index, kc_index, kd_index, kh_index, kw_index)
    KN, KC, KD, KH, KW = conv_filter.shape

    if out_backprop.dtype == numpy_bfloat16():
        pytorch_input_data = torch.from_numpy(out_backprop.astype(np.float32))
        pytorch_filter_data = torch.from_numpy(conv_filter.astype(np.float32))
        if bias is not None:
            pytorch_bias_data = torch.from_numpy(bias.astype(np.float32))
    elif out_backprop.dtype in ("float8_e4m3fn", "float8_e5m2", "float4_e2m1", "float4_e1m2", "hifloat8"):
        pytorch_input_data = torch.from_numpy(out_backprop.astype(np.float32))
        pytorch_filter_data = torch.from_numpy(conv_filter.astype(np.float32))
        if bias is not None:
            pytorch_bias_data = torch.from_numpy(bias.astype(np.float32))
    else:
        pytorch_input_data = torch.from_numpy(out_backprop).type(torch.float32)
        pytorch_filter_data = torch.from_numpy(conv_filter).type(torch.float32)
        if bias is not None:
            pytorch_bias_data = torch.from_numpy(bias).type(torch.float32)

    strides_dhw = [strided, strideh, stridew]
    dilations_dhw = [dilationd, dilationh, dilationw]
    input_dhw = [YD, YH, YW]
    out_dhw = [ID, IH, IW]
    filter_dhw = [KD, KH, KW]
    filter_dilated_dhw = list(((k - 1) * d + 1) for k, d in zip(filter_dhw, dilations_dhw))
    padding_torch = [min(pads[0], pads[1]), min(pads[2], pads[3]), min(pads[4], pads[5])]
    print("input_dhw", input_dhw)
    print("out_dhw", out_dhw)
    output_padding = list(o - (i - 1) * s + 2 * p - k for o, i, s, p, k in
                          zip(out_dhw,
                              input_dhw,
                              strides_dhw,
                              padding_torch,
                              filter_dilated_dhw))
    f = lambda x: [max(x[0], 0), max(x[1], 0), max(x[2], 0)]
    output_padding = f(output_padding)
    if bias is not None:
        pytorch_out = torch.nn.functional.conv_transpose3d(pytorch_input_data, pytorch_filter_data, groups=groups, bias=pytorch_bias_data,
                                                        stride=strides_dhw, padding=padding_torch,
                                                        output_padding=output_padding, dilation=dilations_dhw).numpy()
    else:
        pytorch_out = torch.nn.functional.conv_transpose3d(pytorch_input_data, pytorch_filter_data, groups=groups,
                                                        stride=strides_dhw, padding=padding_torch,
                                                        output_padding=output_padding, dilation=dilations_dhw).numpy()
    conv_result = np.zeros(input_size_torch, dtype=np.float32)
    conv_result[:, :, :, :, :] = pytorch_out[:, :, :input_size_torch[2], :input_size_torch[3], :input_size_torch[4]]
    conv_result = conv_result.transpose((0, 2, 3, 4, 1))  # NDHWC
    if output_dtype == "float16":
        conv_result = conv_result.astype(np.float16)
    elif output_dtype == "bfloat16":
        conv_result = conv_result.astype(numpy_bfloat16())
    elif output_dtype == "hifloat8":
        conv_result = conv_result.astype(numpy_hifloat8())
    elif output_dtype == "float8_e4m3fn":
        conv_result = conv_result.astype(numpy_float8_e4m3fn())

    if output_formats == "NDC1HWC0":
        output = to_NDC1HWC0(conv_result, "NDHWC", context.stc_outputs[0])
    elif output_formats == "NCDHW":
        output = conv_result.transpose(0, 4, 1, 2, 3)
    else:
        output = conv_result # NDHWC
    return output