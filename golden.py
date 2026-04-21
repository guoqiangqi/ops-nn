def scale_generate(fp32_deq_scale):
    uint32_deq_scale = np.frombuffer(fp32_deq_scale, np.uint32)
    uint32_deq_scale &= 0XFFFFE000
    fp32_deq_scale = np.frombuffer(uint32_deq_scale, np.float32)
    return fp32_deq_scale


def hifloat8_to_float32(data):
    try:
        import en_dtypes
    except ImportError as exc:
        raise RuntimeError("en_dtypes is required for hifloat8 golden conversion.") from exc
    data_uint8 = np.ascontiguousarray(data, dtype=np.uint8)
    return data_uint8.view(en_dtypes.hifloat8).astype(np.float32)


if is_tt_quant:
    print("Running in TT quantization mode")

    print(x1)
    print(x2)

    x1_orig = QBMMV3.x_transpose(x1.clone()) if transpose_x1 else x1.clone()
    x2_orig = x2.clone()

    if x1_dtype == "hifloat8":
        x1_dequant = hifloat8_to_float32(x1_orig.cpu().numpy())
        x1_dequant = torch.from_numpy(x1_dequant)

    if x2_dtype == "hifloat8":
        x2_dequant = hifloat8_to_float32(x2_orig.cpu().numpy())
        x2_dequant = torch.from_numpy(x2_dequant)
    
    out_golden = torch.matmul(x1_dequant, x2_dequant)

    if x1_scale is not None and x2_scale is not None and x1_scale.numel() == 1 and x2_scale.numel() == 1:
        two_scale = scale_generate(np.array([x1_scale.item() * x2_scale.item()], dtype=np.float32))
        out_golden = out_golden * torch.tensor(two_scale[0], dtype=out_golden.dtype)

    execute_loop_times = 1 if params['action_type'] == 'npu_off' else execute_loop_times
    for i in range(execute_loop_times):
        y_input_cpu.add(out_golden)

    out = y_input_cpu

    return out
