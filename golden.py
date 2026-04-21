if is_tt_quant:
    print("Running in TT quantization mode")

    print(x1)
    print(x2)

    x1_orig = QBMMV3.x_transpose(x1.clone()) if transpose_x1 else x1.clone()
    x2_orig = x2.clone()

    if x1_dtype == "hifloat8":
        x1_dequant = trans_np_hifuint8_tensor_to_float32(x1_orig.cpu().numpy())
        x1_dequant = torch.from_numpy(x1_dequant)

        if x1_scale is not None and x1_scale.numel() == 1:
            x1_dequant = x1_dequant * x1_scale.item()

    if x2_dtype == "hifloat8":
        x2_dequant = trans_np_hifuint8_tensor_to_float32(x2_orig.cpu().numpy())
        x2_dequant = torch.from_numpy(x2_dequant)

        if x2_scale is not None and x2_scale.numel() == 1:
            x2_dequant = x2_dequant * x2_scale.item()
    
    out_golden = torch.matmul(x1_dequant, x2_dequant)

    execute_loop_times = 1 if params['action_type'] == 'npu_off' else execute_loop_times
    for i in range(execute_loop_times):
        y_input_cpu.add(out_golden)

    out = y_input_cpu

    return out