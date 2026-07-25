import numpy as np


def prepare_data(
    batch=1, gradOutC=1, gradOutD=2, gradOutH=4, gradOutW=4,
    gradInC=1, gradInD=4, gradInH=6, gradInW=6,
    kernelD=3, kernelH=3, kernelW=3,
    strideD=1, strideH=1, strideW=1,
    dilationD=1, dilationH=1, dilationW=1,
    pad=(0, 0, 0, 0, 0, 0),
    dtype=np.float32, seed=42,
):
    padF, padB, padT, padD, padL, padR = pad
    pHDx = int((kernelD - 1) * dilationD - padF)
    pTDx = int(gradInD - gradOutD * strideD + padF)
    pUDx = int((kernelH - 1) * dilationH - padT)
    pDDx = int(gradInH - gradOutH * strideH + padT)
    pLDx = int((kernelW - 1) * dilationW - padL)
    pRDx = int(gradInW - gradOutW * strideW + padL)
    pDDx = (pDDx + abs(pDDx)) // 2
    pRDx = (pRDx + abs(pRDx)) // 2

    np.random.seed(seed)
    return {
        "input_size": np.array(
            [batch, gradInD, gradInH, gradInW, gradInC], dtype=np.int32),
        "filter": np.random.randn(
            gradOutC, gradInC, kernelD, kernelH, kernelW).astype(dtype),
        "out_backprop": np.random.randn(
            batch, gradOutD, gradOutH, gradOutW, gradOutC).astype(dtype),
        "strides": np.array(
            [1, strideD, strideH, strideW, 1], dtype=np.int64),
        "pads": np.array(pad, dtype=np.int64),
        "dilations": np.array(
            [1, dilationD, dilationH, dilationW, 1], dtype=np.int64),
        "groups": 1, "data_format": "NDHWC",
        "N": batch, "Co": gradOutC, "Do": gradOutD,
        "Ho": gradOutH, "Wo": gradOutW,
        "Ci": gradInC, "Di": gradInD, "Hi": gradInH, "Wi": gradInW,
        "Dk": kernelD, "Hk": kernelH, "Wk": kernelW,
        "strideD": strideD, "strideH": strideH, "strideW": strideW,
        "dilationD": dilationD, "dilationH": dilationH, "dilationW": dilationW,
        "padHDx": pHDx, "padTDx": pTDx, "padUDx": pUDx,
        "padDDx": pDDx, "padLDx": pLDx, "padRDx": pRDx,
        "gradOutPadD": int(gradOutD * strideD + pHDx + pTDx),
        "gradOutPadH": int(gradOutH * strideH + pUDx + pDDx),
        "gradOutPadW": int(gradOutW * strideW + pLDx + pRDx),
        "dilatedHk": int((kernelH - 1) * dilationH + 1),
        "dilatedWk": int((kernelW - 1) * dilationW + 1),
    }


def expand_and_pad_hw(go_slice, pd, s, Ho, Wo):
    Hop = Ho * s[1] + pd[2] + pd[3]
    Wop = Wo * s[2] + pd[4] + pd[5]
    ws = np.zeros([Hop, Wop], dtype=go_slice.dtype)
    for ho in range(Ho):
        for wo in range(Wo):
            ws[pd[2] + ho * s[1], pd[4] + wo * s[2]] = go_slice[ho, wo]
    return ws


def dilated_kernel_hw(w_slice, d, Hk, Wk):
    if d[1] == 1 and d[2] == 1:
        dh, dw, out = Hk, Wk, w_slice.copy()
    else:
        dh, dw = (Hk - 1) * d[1] + 1, (Wk - 1) * d[2] + 1
        out = np.zeros([dh, dw], dtype=w_slice.dtype)
        for hk in range(Hk):
            for wk in range(Wk):
                out[hk * d[1], wk * d[2]] = w_slice[hk, wk]
    return np.flip(out.reshape(-1), [0]), dh, dw


def numpy_reference(d):
    N, Co, Do, Ho, Wo = d["N"], d["Co"], d["Do"], d["Ho"], d["Wo"]
    Ci, Di, Hi, Wi = d["Ci"], d["Di"], d["Hi"], d["Wi"]
    Dk, Hk, Wk = d["Dk"], d["Hk"], d["Wk"]
    s = [d["strideD"], d["strideH"], d["strideW"]]
    dd = [d["dilationD"], d["dilationH"], d["dilationW"]]
    pd = [d["padHDx"], d["padTDx"], d["padUDx"],
          d["padDDx"], d["padLDx"], d["padRDx"]]
    go, w = d["out_backprop"], d["filter"]
    gi = np.zeros([N, Ci, Di, Hi, Wi], dtype=go.dtype)
    for n in range(N):
        for co in range(Co):
            for do_idx in range(Do):
                ws = expand_and_pad_hw(
                    go[n, do_idx, :, :, co], pd, s, Ho, Wo)
                for ci in range(Ci):
                    for dk_idx in range(Dk):
                        cur_w, dhk, dwk = dilated_kernel_hw(
                            w[co, ci, dk_idx], dd, Hk, Wk)
                        di = int(do_idx * s[0] + dk_idx *
                                 dd[0] - pd[0])
                        if di < 0 or di >= Di:
                            continue
                        for hi in range(Hi):
                            for wi in range(Wi):
                                fm = ws[hi:hi+dhk,
                                         wi:wi+dwk].reshape(-1)
                                if len(fm) == len(cur_w):
                                    gi[n, ci, di, hi, wi] += float(
                                        np.sum(np.multiply(fm, cur_w)))
    return gi


def verify(d, gi):
    nz = np.count_nonzero(gi)
    print(f"[验证] 元素数={gi.size} 非零={nz}({100*nz/gi.size:.1f}%) "
          f"max={np.max(np.abs(gi)):.6f} mean={np.mean(gi):.6f}")
    if nz == 0:
        print("[验证] 全零输出，计算可能存在问题")
        return False
    if np.any(np.isnan(gi)) or np.any(np.isinf(gi)):
        print("[验证] 存在 NaN 或 Inf")
        return False
    print("[验证] 结果有效")
    return True


def aclnn_call_info(d):
    print("=" * 60)
    print("  conv3d_backprop_input_vec 算子调用信息")
    print("=" * 60)
    print(f"\n输入张量:")
    print(f"  input_size:   {d['input_size']}")
    print(f"  filter:       shape {d['filter'].shape}")
    print(f"  out_backprop: shape {d['out_backprop'].shape}")
    print(f"\n属性:")
    print(f"  strides:      {d['strides'].tolist()}")
    print(f"  pads:         {d['pads'].tolist()}")
    print(f"  dilations:    {d['dilations'].tolist()}")
    print(f"  groups:       {d['groups']}")
    print(f"  data_format:  {d['data_format']}")
    print(f"\n输出 y shape: ({d['N']}, {d['Di']}, \
{d['Hi']}, {d['Wi']}, {d['Ci']})")
    print(f"workspace:     ({d['N']}, {d['Co']}, \
{d['gradOutPadD']}, {d['gradOutPadH']}, {d['gradOutPadW']})")
    print(f"\naclnn 调用流程:")
    print(f"  1. aclnnConv3dBackpropInputVecGetWorkspaceSize(")
    print(f"       inputSize, filter, outBackprop, strides,")
    print(f"       pads, dilations, groups, dataFormat,")
    print(f"       y, &workspaceSize, &executor);")
    print(f"  2. aclrtMalloc(&workspaceAddr, workspaceSize, ...);")
    print(f"  3. aclnnConv3dBackpropInputVec(")
    print(f"       workspaceAddr, workspaceSize, executor, stream);")
    print(f"  4. aclrtSynchronizeStream(stream);")
    print()


def partial_print(gi, d, limit=20):
    Ci, Di, Hi, Wi = d["Ci"], d["Di"], d["Hi"], d["Wi"]
    cnt = 0
    for ci in range(min(Ci, 2)):
        for di in range(min(Di, 4)):
            for hi in range(min(Hi, 4)):
                for w in range(min(Wi, 6)):
                    if cnt >= limit:
                        break
                    val = float(gi[0, ci, di, hi, w])
                    print(f"  gradInput[0][{ci}][{di}][{hi}][{w}] = {val:.4f}")
                    cnt += 1


if __name__ == "__main__":
    # Test 1: small scale (快速验证算法逻辑)
    print("\n=== Test 1: small scale ===")
    d1 = prepare_data()
    gi1 = numpy_reference(d1)
    verify(d1, gi1)
    aclnn_call_info(d1)
    partial_print(gi1, d1)

    # Test 2: small 3D conv (验证3D卷积反向传播)
    print("\n=== Test 2: small 3D conv ===")
    d2 = prepare_data(
        batch=1, gradOutC=2, gradOutD=2, gradOutH=4, gradOutW=4,
        gradInC=1, gradInD=4, gradInH=6, gradInW=6,
        kernelD=3, kernelH=3, kernelW=3,
        seed=1,
    )
    print(f"filter shape: {d2['filter'].shape}")
    print(f"out_backprop shape: {d2['out_backprop'].shape}")
    print(f"output y shape: ({d2['N']}, {d2['Ci']}, {d2['Di']}, {d2['Hi']}, {d2['Wi']})")
    gi2 = numpy_reference(d2)
    verify(d2, gi2)
    aclnn_call_info(d2)
    partial_print(gi2, d2, limit=15)
