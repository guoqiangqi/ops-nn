
import torch
import torch_npu
import numpy as np 

def a8w4_quant_golden(x, weight, scale, perTokenScale, groupList, bias, output_dtype):
    m, k = x.shape
    k, n = weight.shape
    x = x.numpy()
    weight = weight.cpu().numpy()
    scale = scale.numpy()
    perTokenScale = perTokenScale.numpy()
    bias = bias.numpy()
    bias = bias.reshape(1, -1)
    weight_int8 = weight.astype(np.int8)
    x = np.concatenate([x.reshape(m, 1, k) // 16, (x.reshape(m, 1, k) & 0x0F) - 8], axis=1).reshape(m * 2, k)
    groupNum = 1
    quantGroupNum = scale.shape[0]
    index = np.cumsum(groupList)
    xSplit = np.split(x, index * 2, axis=0)
    xSplit[0] = x
    perTokenScaleSplit = np.split(perTokenScale, index, axis=0)
    weightGroup = weight_int8.reshape(groupNum, quantGroupNum, k // quantGroupNum, n).astype(np.int32)
    mmOuts = []
    atomic = np.float16
    mmi = []
    for i in range(groupNum):
        xi = xSplit[i].reshape(-1, quantGroupNum, k // quantGroupNum).astype(np.int32)
        # print(f'{i} th xi = {xi}\n')
        mmi = np.zeros([xi.shape[0], n], dtype=atomic)
        for j in range(quantGroupNum):
            # print(f'{j} th xij = {xi[:, j, :]}\n')
            # print(f'{j} th weightGroup = {weightGroup[i, j, ...]}\n')
            mm = np.matmul(xi[:, j, :], weightGroup[i, j, ...])
            # print(f'{j} th mm = {mm}\n')
            mm = mm.astype(np.float32) * scale[j, :].reshape(1, -1)
            mmi = (mmi.astype(atomic) + mm.astype(atomic)).astype(atomic)
        mmi = mmi.reshape(-1, 2, n).astype(np.float32)
        mmi = mmi[:, 0, :] * 16 + mmi[:, 1, :] + bias[i].reshape(1, n)
        mmi = mmi * perTokenScale
        mmOuts.append(mmi)
        # print(f'{i} th mmOuts = {mmOuts}\n')
    golden = np.concatenate(mmOuts, axis=0)
    golden_tensor = torch.from_numpy(mmi)
    return golden_tensor.to(output_dtype)


def get_eb(golden: torch.Tensor, actual: torch.Tensor):
    golden = golden.to(torch.float32)
    golden_nmax = torch.clamp(torch.abs(golden), min=1)
    actual_error = actual.to(torch.float32) - golden
    EB = torch.mean(actual_error / golden_nmax)
    if golden.dtype == torch.float16:
        result = EB <= 2 ** (-10)
    else:
        result = EB <= 2 ** (-7)
    return result

def ref_compare(golden: torch.Tensor, actual: torch.Tensor, thresh: float):
    golden = golden.to(torch.float32)
    golden_nmax = torch.clamp(torch.abs(golden), min=1)
    abs_error = torch.abs(actual.to(torch.float32) - golden)
    result = (abs_error <= thresh * golden_nmax).all()
    return result

def golden_compare(out_tensor, golden_out_tensor, ksize):
    golden_out_tensor = golden_out_tensor.to(out_tensor.device)
    eb = get_eb(golden_out_tensor, out_tensor)
    if out_tensor.dtype == torch.float16:
        cmp = ref_compare(golden_out_tensor, out_tensor, 2 ** -8 if ksize < 2048 else 2**-7)
    else:
        cmp = ref_compare(golden_out_tensor, out_tensor, 2 ** -7 if ksize < 2048 else 2**-6)
    return eb and cmp


def nd_to_i4zn(x2):
    """Convert ND int32 int4 weights [K, N] (values -8..7) to I4ZN layout.
    I4ZN: GM = [KF][NG] 512B fractals (KF=K/64, NG=N/16), fractal(kf,ng)
    inner [16 N-row][32 k_byte] with K-adjacent nibble pairs
    (lo = W[2k], hi = W[2k+1]). C-contiguous: kf outer, ng inner.
    Output: int32 tensor with same [K, N/8] shape as npu_convert_weight_to_int4pack.
    """
    K, N = x2.shape
    assert K % 64 == 0 and N % 16 == 0, f"K={K}%64, N={N}%16 must be 0"
    KF, NG = K // 64, N // 16
    # raw nibbles [K, N] (bit pattern preserved; signed int4 is two's complement)
    nib = x2.to(torch.uint8) & 0x0F
    # [kf, k64, ng, n16]
    nib = nib.reshape(KF, 64, NG, 16)
    # [kf, ng, n16, k64]
    nib = nib.permute(0, 2, 3, 1)
    # k64 -> (k_byte=k64//2, pair=k64%2); pair=0 even K -> lo, pair=1 odd K -> hi
    nib = nib.reshape(KF, NG, 16, 32, 2)  # [8, 64, 16, 32, 2]
    # print(nib)
    packed = (nib[..., 1] << 4) | nib[..., 0]   # [kf, ng, n16, 32]
    # flat bytes -> int32 [K, N/8] (same contract as int4pack)
    flat = packed.reshape(-1).view(torch.int32)
    return flat.reshape(K, N // 8)

if __name__ == "__main__":
    M = 1
    K = 512
    N = 128 * 8
    group_size = 256

    x1 = torch.arange(K, dtype=torch.int8).unsqueeze(0).repeat(M, 1)
    x2 = (torch.arange(K * N, dtype=torch.int32) % 7 + 1).reshape(K, N)
    torch.manual_seed(20260813)
    y_offset = torch.randn([N, ], dtype=torch.float32)
    # per-token scale [M,1]: [0.2,0.3,0.5] cycle, truncated to M (=1 -> [0.2])
    x1_scale = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32)[:M].reshape(M, 1)
    # x2_scale [K/gs, N]: 0.1-0.5 cycle over flattened K*N (like x2's 1..7)
    x2_scale = ((torch.arange(K // group_size * N) % 5) * 0.1 + 0.1).reshape(K // group_size, N).float()
    group_size_list = [0, 0, group_size]

    x1_npu = x1.npu()  # ND->NZ
    x2_i4zn = nd_to_i4zn(x2)          # ND int32 -> I4ZN layout (CPU)
    x2_npu = x2_i4zn.npu()
    y_offset_npu = y_offset.npu()
    x1_scale_npu = x1_scale.npu()
    x2_scale_tmp = torch_npu.npu_trans_quant_param(x2_scale.npu().reshape([K // group_size * N, ]))
    x2_scale_npu = x2_scale_tmp.reshape([K // group_size, N])

    npu_out = torch_npu.npu_quant_matmul(x1_npu, x2_npu, scale=x2_scale_npu,
                                            offset=y_offset_npu, pertoken_scale=x1_scale_npu,
                                            bias=None, output_dtype=torch.float16, group_sizes=group_size_list)

    cpu_out =a8w4_quant_golden(x=x1, weight=x2, scale=x2_scale, perTokenScale=x1_scale,
                                        groupList=group_size_list, bias=y_offset, output_dtype=torch.float16)


    result = golden_compare(npu_out, cpu_out, K)
    print(result)
    with open("/tmp/npu_vs_golden.txt", "w") as f:
        f.write("npu_out[0,0:32]: " + str(npu_out.cpu()[0, 0:32].tolist()) + "\n")
        f.write("golden [0,0:32]: " + str(cpu_out[0, 0:32].tolist()) + "\n")
        d = npu_out.cpu().float() - cpu_out.float()
        f.write("diff  [0,0:32]: " + str(d[0, 0:32].tolist()) + "\n")
        f.write("max abs diff: " + str(d.abs().max().item()) + "\n")
        r = npu_out.cpu().float() / cpu_out.float().clamp(min=1e-6)
        f.write("ratio[0,0:8]: " + str(r[0, 0:8].tolist()) + "\n")
        bad = (d.abs() > 1).nonzero()
        f.write("n bad elems: %d\n" % bad.shape[0])
        if bad.shape[0] > 0:
            f.write("bad rows first 20: %s\n" % str(bad[:20, 0].tolist()))
            f.write("bad cols first 20: %s\n" % str(bad[:20, 1].tolist()))
            f.write("bad 16-blocks: %s\n" % str(sorted(set((bad[:, 1] // 16).tolist()))[:20]))
        for r in range(min(M, 3)):
            f.write("row%d npu[0,0:8]: %s\n" % (r, str(npu_out.cpu()[r, 0:8].tolist())))
            f.write("row%d gol[0,0:8]: %s\n" % (r, str(cpu_out[r, 0:8].tolist())))
            f.write("row%d npu[256,0:8]: %s\n" % (r, str(npu_out.cpu()[r, 256:264].tolist())))
            f.write("row%d gol[256,0:8]: %s\n" % (r, str(cpu_out[r, 256:264].tolist())))