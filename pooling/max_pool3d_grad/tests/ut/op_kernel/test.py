def get_out_shape(in_width, pad_left, pad_right, kw, dilation, stride, ceil_mode=False):
    out_width = 0
    if ceil_mode:
        out_width = (in_width + pad_left + pad_right - (dilation * (kw - 1) + 1) + stride - 1) // stride + 1
        if (out_width - 1) * stride >= in_width + pad_left:
            out_width = out_width - 1
    else :
        out_width = (in_width + pad_left + pad_right - (dilation * (kw - 1) + 1)) // stride + 1
    return out_width

def get_pad_for_same(out_width, stride, kw, dilation, in_width):
    pad_need = max((out_width - 1) * stride + ((kw - 1) * dilation + 1) - in_width, 0)
    pad_left = pad_need // 2
    pad_right = pad_need - pad_left
    return pad_left, pad_right



def max_pool_3d(context: "tbetoolkits.UniversalTestcaseStructure"):
    import torch
    import numpy as np
    inputx = context.input_arrays[0]
    grad_out = context.input_arrays[1]
    input_dtype = inputx.dtype

    if "float16" in str(input_dtype):
        inputx = inputx.astype(np.float32)
        grad_out = grad_out.astype(np.float32)
    ksize = context.other_compilation_params.get('ksize')
    strides = context.other_compilation_params.get('strides')
    padding_mode = context.other_compilation_params.get('padding', 'CALCULATED')
    pads = context.other_compilation_params.get('pads', [0, 0, 0, 0, 0, 0])
    dilation = context.other_compilation_params.get('dilation', [1, 1, 1, 1, 1])
    ceil_mode = context.other_compilation_params.get('ceil_mode', 0)
    data_format = context.other_compilation_params.get('data_format', 'NDHWC')
    if len(pads) == 1 :
        pads = [pads[0], pads[0], pads[0], pads[0], pads[0], pads[0]]
    elif len(pads) == 3:
        pads = [pads[0], pads[0], pads[1], pads[1], pads[2], pads[2]]

    if len(strides) == 1 :
        strides = [strides[0], strides[0], strides[0]]

    if len(ksize) == 1 :
        ksize = [ksize[0], ksize[0], ksize[0]]

    if len(dilation) == 1 :
        dilation = [dilation[0], dilation[0], dilation[0]]


    if data_format.lower() not in ["ncdhw", "ndhwc"] :
         raise Exception("MaxPoolV3 only support NDHWC and NCDHW")
    if data_format == "NDHWC":
        inputx = np.transpose(inputx, (0, 4, 1, 2, 3))
        if len(ksize) == 5:
            ksize = [ksize[1], ksize[2],ksize[3]]
        if len(strides) == 5:
            strides = [strides[1], strides[2],strides[3]]
        if len(dilation) == 5:
            dilation = [dilation[1], dilation[2],dilation[3]]
    else :
        if len(ksize) == 5:
            ksize = [ksize[2], ksize[3],ksize[4]]
        if len(strides) == 5:
            strides = [strides[2], strides[3],strides[4]]
        if len(dilation) == 5:
            dilation = [dilation[2], dilation[3],dilation[4]]
    out_d, out_h, out_w = 0, 0, 0
    if padding_mode == 'CALCULATED':
        out_d = get_out_shape(inputx.shape[2], pads[0], pads[1], ksize[0], dilation[0], strides[0], ceil_mode)
        out_h = get_out_shape(inputx.shape[3], pads[2], pads[3], ksize[1], dilation[1], strides[1], ceil_mode)
        out_w = get_out_shape(inputx.shape[4], pads[4], pads[5], ksize[2], dilation[2], strides[2], ceil_mode)
    elif padding_mode == 'VALID':
        out_d = get_out_shape(inputx.shape[2], 0, 0, ksize[0], dilation[0], strides[0], False)
        out_h = get_out_shape(inputx.shape[3], 0, 0, ksize[1], dilation[1], strides[1], False)
        out_w = get_out_shape(inputx.shape[4], 0, 0, ksize[2], dilation[2], strides[2], False)
        pads[0], pads[2], pads[4] = 0, 0, 0
    else :
        out_d = (inputx.shape[2] + strides[0] - 1) // strides[0]
        out_h = (inputx.shape[3] + strides[1] - 1) // strides[1]
        out_w = (inputx.shape[4] + strides[2] - 1) // strides[2]
        pads[0], _ = get_pad_for_same(out_d, strides[0], ksize[0], dilation[0], inputx.shape[2])
        pads[2], _ = get_pad_for_same(out_h, strides[1], ksize[1], dilation[1], inputx.shape[3])
        pads[4], _ = get_pad_for_same(out_w, strides[2], ksize[2], dilation[2], inputx.shape[4])

    in_d = (out_d - 1) * strides[0] + (dilation[0] * (ksize[0] - 1) + 1)
    in_h = (out_h - 1) * strides[1] + (dilation[1] * (ksize[1] - 1) + 1)
    in_w = (out_w - 1) * strides[2] + (dilation[2] * (ksize[2] - 1) + 1)
    pads[1] = max(in_d - inputx.shape[2] - pads[0], 0)
    pads[3] = max(in_h - inputx.shape[3] - pads[2], 0)
    pads[5] = max(in_w - inputx.shape[4] - pads[4], 0)


    orig_d = inputx.shape[2]
    orig_h = inputx.shape[3]
    orig_w = inputx.shape[4]

    inputx = np.pad(inputx,
                        ((0,0),
                         (0,0),
                         (pads[0], pads[1]),
                         (pads[2], pads[3]),
                         (pads[4], pads[5])),mode='constant', constant_values=(-np.inf))
    device = torch.device("cuda:0")
    x_tensor = torch.tensor(inputx, device=device, requires_grad=True)

    print(f"[MaxPool3DGrad] device=cuda:0, data_format={data_format}, padding_mode={padding_mode}")
    print(f"[MaxPool3DGrad] input shape={list(inputx.shape)}, grad_out shape={list(grad_out.shape)}")
    print(f"[MaxPool3DGrad] ksize={ksize}, strides={strides}, pads={pads}, dilation={dilation}, ceil_mode={ceil_mode}")

    out = torch.nn.functional.max_pool3d(x_tensor, ksize, stride=strides, padding=0, dilation=dilation, ceil_mode=False, return_indices=False)
    print(f"[MaxPool3DGrad] forward output shape={list(out.shape)}, min={out.min().item():.6f}, max={out.max().item():.6f}, mean={out.mean().item():.6f}")

    g = torch.tensor(grad_out, device=device)
    out.backward(g)

    grad_input = x_tensor.grad[
        :, :,
        pads[0]:pads[0] + orig_d,
        pads[2]:pads[2] + orig_h,
        pads[4]:pads[4] + orig_w
    ].cpu().numpy()

    print(f"[MaxPool3DGrad] grad_input shape={list(grad_input.shape)}, dtype={grad_input.dtype}")
    print(f"[MaxPool3DGrad] grad_input min={np.nanmin(grad_input):.6f}, max={np.nanmax(grad_input):.6f}, mean={np.nanmean(grad_input):.6f}")
    print(f"[MaxPool3DGrad] grad_input nonzero={np.count_nonzero(grad_input)}/{grad_input.size}")

    flat = grad_input.flatten()
    np.set_printoptions(threshold=100, edgeitems=10, precision=6, suppress=True, linewidth=200)
    if flat.size <= 100:
        print(f"[MaxPool3DGrad] grad_input flat ({flat.size}):\n{flat}")
    else:
        print(f"[MaxPool3DGrad] grad_input flat ({flat.size}): {flat[:10]} ... {flat[-10:]}")

    if data_format == "NDHWC":
        grad_input = np.transpose(grad_input, (0, 2, 3, 4, 1))
    grad_input = grad_input.astype(input_dtype, copy=False)

    return grad_input
