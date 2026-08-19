# -*- coding: utf-8 -*-
"""w4a8 (A8W4, K_G per-group) MSD 路径端到端精度验证脚本 (310P)。

流程:
  1. CPU 上构造 x1(int8)/x2(int4 权重)/scale/y_offset 输入;
  2. x2 以 FRACTAL_NZ int4 打包输入 (CPU 侧 nd_to_nzpack 预排布, 默认;
     W4A8_X2_FORMAT=nd 切回 ND 打包做 A/B 对照, 配旧 ND 输入 kernel),
     NZ->I4ZN 分形转换在 kernel 内由 W4TransPre 预处理完成
     (workspace 中转, 见 quant_batch_matmul_v4_w4trans.h);
  3. torch_npu.npu_quant_matmul 跑 NPU 侧 (-> aclnnQuantMatmulV5 ->
     QuantBatchMatmulV4 MSD K_G 路径, kernel 为 quant_batch_matmul_v4_msd_v200.h);
  4. a8w4_quant_golden() 用 numpy 复刻 kernel 的精确数值流做 golden;
  5. golden_compare() 双判据比对, 详细诊断写入 /tmp/npu_vs_golden.txt。

对应 kernel 数值流 (msd_v200.h / msd.h):
  预处理   x1 int8 -> hi(x>>4)/lo((x&0xF)-8) 两行 int4, [M,K]->[2M,K] 行交错
  cube     逐 K 组(256) Mmad(int4 x int4 -> int32) + 该组 scale 的 VDEQ16 -> fp16
  累加     组间 fp16 累加 (workspace 读回 UB 后 fp16 Add)
  vector   hi*16 + lo + y_offset, 再乘 per-token x1Scale, Cast -> fp16
"""
import os
import torch
import torch_npu
import numpy as np

def a8w4_quant_golden(x, weight, scale, perTokenScale, groupList, bias, output_dtype):
    """CPU golden: numpy 精确复刻 NPU kernel 的数值行为(含 fp16 舍入位置)。"""
    m, k = x.shape                       # x1: [M, K] int8 激活
    k, n = weight.shape                  # x2: [K, N] int32 (值 -8..7), 即 int4 权重
    x = x.numpy()                        # 全部转 numpy 在 CPU 上算
    weight = weight.cpu().numpy()
    scale = scale.numpy()                       # x2Scale: [K/gs, N] per-group per-channel
    perTokenScale = perTokenScale.numpy()      # x1Scale: [M, 1] per-token
    bias = bias.numpy()
    bias = bias.reshape(1, -1)                 # y_offset [N] -> [1, N], 行方向 broadcast
    weight_int8 = weight.astype(np.int8)
    # ★ int8 拆 hi/lo 两行 int4 —— 与 kernel 预处理(QuantBatchMatmulV4MsdPre)一一对应:
    #   hi = x//16       numpy 向下取整 = 算术右移 x>>4, 负数也对;
    #                    kernel 侧用 *1/16 再 Adds(-0.46875) 把 CAST_NONE 四舍五入变 floor
    #   lo = (x&0xF)-8   低 4bit 是 0..15, 超出 int4 范围 [-8,7] 必须减 8 (kernel 同样 Adds(-8));
    #                    还原式 x = hi*16 + (lo+8), 恒定的 -8*sum(W) 项由 yOffset 语义吸收
    #   [M,K] -> [2M,K], 按 (hi_0, lo_0, hi_1, lo_1...) 行交错 —— 对应 VectorCompute
    #   回读 NZ 分形时的 physRow = offsetM*2 + 2r(hi) / +1(lo)
    x = np.concatenate([x.reshape(m, 1, k) // 16, (x.reshape(m, 1, k) & 0x0F) - 8], axis=1).reshape(m * 2, k)
    groupNum = 1                          # M 方向分组数, 硬编码 1(本脚本只做单 M 组)
    quantGroupNum = scale.shape[0]        # K 方向量化组数 = K/256 (本例 K=512 -> 2 组)
    index = np.cumsum(groupList)          # groupList=[0,0,256] -> cumsum=[0,0,256], M 方向分组边界
    xSplit = np.split(x, index * 2, axis=0)  # 按行拆 x (行数已翻倍所以 *2); 单组时拆出的是空片
    xSplit[0] = x                         # 单组场景: 整块 x 就是第 0 组
    perTokenScaleSplit = np.split(perTokenScale, index, axis=0)  # scale 同步拆 (行不翻倍)
    # 权重按 K 组切: [K,N] -> [1(M组), 2(K组), 256(组内K), N]; int32 保证组内 matmul 精确累加。
    # 对应 kernel K_G 路径每个 loopK 加载一组 [groupSize=256, N] 的 x2
    weightGroup = weight_int8.reshape(groupNum, quantGroupNum, k // quantGroupNum, n).astype(np.int32)
    mmOuts = []
    atomic = np.float16                   # ★ 组间累加 dtype = fp16, 刻意匹配 kernel 的 workspace fp16 累加
    mmi = []
    for i in range(groupNum):             # M 组循环 (只有 1 组)
        xi = xSplit[i].reshape(-1, quantGroupNum, k // quantGroupNum).astype(np.int32)  # [2M,K] -> [2M, K组, 组内K]
        # print(f'{i} th xi = {xi}\n')
        mmi = np.zeros([xi.shape[0], n], dtype=atomic)   # 累加器 [2M,N] fp16, hi/lo 行仍交错
        for j in range(quantGroupNum):    # ★ K 组循环 —— 对应 kernel 的 loopK
            # print(f'{j} th xij = {xi[:, j, :]}\n')
            # print(f'{j} th weightGroup = {weightGroup[i, j, ...]}\n')
            mm = np.matmul(xi[:, j, :], weightGroup[i, j, ...])          # 组内 int4 x int4 -> int32 = Mmad
            # print(f'{j} th mm = {mm}\n')
            mm = mm.astype(np.float32) * scale[j, :].reshape(1, -1)      # 组内先乘该组 scale 再落 fp16 = 每组 VDEQ16
            mmi = (mmi.astype(atomic) + mm.astype(atomic)).astype(atomic)  # 组间 fp16 累加 = kernel UB 里 fp16 Add
        mmi = mmi.reshape(-1, 2, n).astype(np.float32)   # [2M,N] -> [M, 2(hi/lo), N] 拆回交错对
        mmi = mmi[:, 0, :] * 16 + mmi[:, 1, :] + bias[i].reshape(1, n)   # hi*16 + lo + y_offset = Muls(16)+Add+Add(yOffset)
        mmi = mmi * perTokenScale         # 乘 per-token scale = BroadCast(x1Scale) + Mul
        mmOuts.append(mmi)
        # print(f'{i} th mmOuts = {mmOuts}\n')
    golden = np.concatenate(mmOuts, axis=0)
    golden_tensor = torch.from_numpy(mmi)  # ⚠ 瑕疵: 用了 mmi 而非 golden; groupNum=1 时两者相同才碰巧正确
    return golden_tensor.to(output_dtype)  # 落 fp16 —— 对应 kernel 最后的 Cast(CAST_NONE)


def get_eb(golden: torch.Tensor, actual: torch.Tensor):
    """判据 1: 平均相对误差 EB (带符号)。"""
    golden = golden.to(torch.float32)
    golden_nmax = torch.clamp(torch.abs(golden), min=1)  # 分母取 max(|golden|,1), 防小值放大相对误差
    actual_error = actual.to(torch.float32) - golden
    EB = torch.mean(actual_error / golden_nmax)
    if golden.dtype == torch.float16:      # ⚠ 死分支: 上一行已转 fp32, 恒走 else (2^-7)
        result = EB <= 2 ** (-10)
    else:
        result = EB <= 2 ** (-7)
    return result

def ref_compare(golden: torch.Tensor, actual: torch.Tensor, thresh: float):
    """判据 2: 逐元素 |actual-golden| <= thresh * max(|golden|,1), 全部通过才 True。"""
    golden = golden.to(torch.float32)
    golden_nmax = torch.clamp(torch.abs(golden), min=1)
    abs_error = torch.abs(actual.to(torch.float32) - golden)
    result = (abs_error <= thresh * golden_nmax).all()
    return result

def golden_compare(out_tensor, golden_out_tensor, ksize):
    """组合判据: EB 与逐元素相对误差都必须过; K 越大误差累积越多, 阈值越宽。"""
    golden_out_tensor = golden_out_tensor.to(out_tensor.device)
    eb = get_eb(golden_out_tensor, out_tensor)
    if out_tensor.dtype == torch.float16:  # fp16: K<2048 用 2^-8, 大 K 放宽到 2^-7
        cmp = ref_compare(golden_out_tensor, out_tensor, 2 ** -8 if ksize < 2048 else 2**-7)
    else:                                  # bf16 精度更低, 阈值再放宽一档
        cmp = ref_compare(golden_out_tensor, out_tensor, 2 ** -7 if ksize < 2048 else 2**-6)
    return eb and cmp


def nd_to_ndpack(x2):
    """[K,N] int32 (值 -8..7) -> ND int4 打包 int32 [K, N/8]。(旧输入契约, A/B 对照用)

    ND 布局(旧 kernel 的输入契约): 行主序, N 相邻 nibble 打包,
    行 k 的字节 j = lo:W[k,2j], hi:W[k,2j+1]; 每 int32 承载 8 个 int4
    (小端 nibble 序, 与 host 侧 ConvertTensorToInt4 视图重释一致)。
    I4ZN 分形转换已由 kernel 内的 W4TransPre 预处理完成, host 不再预排布。
    """
    K, N = x2.shape
    assert K % 64 == 0 and N % 64 == 0, f"K={K}%64, N={N}%64 must be 0 (310P in-kernel ND->I4ZN)"
    # 取 4-bit 补码位型: int32 的 -8..7 & 0xF 即 int4b_t 的原始 nibble
    nib = x2.to(torch.uint8) & 0x0F
    # [K, N] -> [K, N/2, 2]: 每对相邻 N 组成一个字节 (偶 N -> lo, 奇 N -> hi)
    nib = nib.reshape(K, N // 2, 2)
    packed = (nib[..., 1] << 4) | nib[..., 0]
    # 平铺字节流按 4 个一组 view 成 int32 (总字节 = K*N/2 -> K*(N/8) 个 int32)
    flat = packed.reshape(-1).view(torch.int32)
    return flat.reshape(K, N // 8)


def nd_to_nzpack(x2):
    """[K,N] int32 (值 -8..7) -> CANN FRACTAL_NZ int4 打包 int32 [K, N/8]。(默认契约)

    NZ 布局 (CANN 数据排布格式文档: (…,M,N) -> (N1, M1, M0, N0), 分形网格列主序;
    int4 的 L1 分形 = 16 x (32B/0.5B) = 16k x 64n, 每分形 512B):
      网格 (N1=N/64, K1=K/16) 列主序, 分形(nm, km) 位于字节 ((nm*K1)+km)*512;
      分形内 [16 k 行][32B], N 相邻 nibble 打包 (lo=偶 N, hi=奇 N, 与 ND 同规则);
      字节总量与 ND pack 相同 (K*N/2), 外形同为 [K, N/8] int32 (API 侧 shape 契约不变)。
    kernel 侧 (W4TransPre V9): 转换窗口 (kf, w) = 4 个连续 km 分形 (nm=w,
    km=4kf..4kf+3) = 一段线性 2KB, 字节内容与 ND 窗口逐字节相同 —— 故 kernel
    向量链(抽取/转置/打包)与 ND 路径完全一致, 仅 GM 寻址变为线性读。
    """
    K, N = x2.shape
    assert K % 64 == 0 and N % 64 == 0, f"K={K}%64, N={N}%64 must be 0 (NZ fractal 16k x 64n)"
    # 取 4-bit 补码位型: int32 的 -8..7 & 0xF 即 int4b_t 的原始 nibble
    nib = x2.to(torch.uint8) & 0x0F
    # [K, N] -> [K/16(km), 16(kr), N/64(nm), 64(nb)] -> NZ 网格序 [nm, km, kr, nb]
    nzb = nib.reshape(K // 16, 16, N // 64, 64).permute(2, 0, 1, 3)
    # N 相邻打包: lo=偶 N, hi=奇 N (与 nd_to_ndpack 同规则, 只在分形行内 64 宽)
    packed = (nzb[..., 1::2] << 4) | nzb[..., ::2]
    # 平铺字节流按 4 个一组 view 成 int32 (总字节 = K*N/2 -> K*(N/8) 个 int32)
    flat = packed.reshape(-1).view(torch.int32)
    return flat.reshape(K, N // 8)

if __name__ == "__main__":
    M = int(os.environ.get("W4A8_M", "1"))
    K = int(os.environ.get("W4A8_K", "512"))      # K%256==0 (K_G), K%64==0 (fractal)
    N = int(os.environ.get("W4A8_N", "1024"))     # N%64==0 (fractal + 32B row stride)
    group_size = 256
    assert K % 256 == 0 and K % 64 == 0 and N % 64 == 0

    x1 = torch.arange(K, dtype=torch.int8).unsqueeze(0).repeat(M, 1)
    # x1 = 0..511 按 int8 环回(mod 256) -> 覆盖正负值, hi/lo nibble 双向都测到
    x2 = (torch.arange(K * N, dtype=torch.int32) % 7 + 1).reshape(K, N)
    # 权重取 1..7 循环 —— 非全 1! 当年暴露 NZ->ZN 布局错误的回归用例(全 1 权重对转置不敏感)
    torch.manual_seed(20260813)           # 固定随机种子, y_offset 可复现
    y_offset = torch.randn([N, ], dtype=torch.float32)   # 随机 yOffset (两边同值即可比对)
    # per-token scale [M,1]: [0.2,0.3,0.5] cycle, truncated to M (=1 -> [0.2])
    # K_G 模式 tiling 要求 x1Scale 必须是 2 维 (m,1)
    x1_scale = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32)[:M].reshape(M, 1)
    # x2_scale [K/gs, N]: 0.1-0.5 cycle over flattened K*N (like x2's 1..7)
    # 故意非均匀: 2026-08-13 修的 VDEQ16 blockCount bug(16 列以上 scale 错)就是被非 1.0 scale 暴露的
    x2_scale = ((torch.arange(K // group_size * N) % 5) * 0.1 + 0.1).reshape(K // group_size, N).float()
    group_size_list = [0, 0, group_size]  # [gsM, gsN, gsK], API 侧拼成 gsK|gsN<<16|gsM<<32 传给 kernel

    x1_npu = x1.npu()  # 310P A8W4 路径在 API 层明确跳过 TransData, x1 保持 ND
    # x2 打包: nz=默认 (FRACTAL_NZ, kernel 内 NZ->I4ZN, W4TransPre V9);
    #          nd=A/B 对照 (旧 ND 输入契约, 须配未改的旧 kernel, 否则布局错乱)
    x2_format = os.environ.get("W4A8_X2_FORMAT", "nz")
    if x2_format == "nd":
        x2_pack = nd_to_ndpack(x2)
    else:
        x2_pack = nd_to_nzpack(x2)
    x2_npu = x2_pack.npu()
    y_offset_npu = y_offset.npu()
    x1_scale_npu = x1_scale.npu()
    x2_scale_tmp = torch_npu.npu_trans_quant_param(x2_scale.npu().reshape([K // group_size * N, ]))
    # fp32 scale -> uint64 反量化编码(kernel 侧 EncodeVdeq16Scale 的 host 对应物);
    # 先展平 1 维是因为 TransQuantParamV2 只支持 1 维输入
    x2_scale_npu = x2_scale_tmp.reshape([K // group_size, N])  # 再 view 回 [K/gs, N]

    npu_out = torch_npu.npu_quant_matmul(x1_npu, x2_npu, scale=x2_scale_npu,
                                            offset=y_offset_npu, pertoken_scale=x1_scale_npu,
                                            bias=None, output_dtype=torch.float16, group_sizes=group_size_list)
    # torch_npu 入口 -> aclnnQuantMatmulV5 -> (310P) QuantBatchMatmulV4 MSD K_G 路径

    cpu_out =a8w4_quant_golden(x=x1, weight=x2, scale=x2_scale, perTokenScale=x1_scale,
                                        groupList=group_size_list, bias=y_offset, output_dtype=torch.float16)
    # 注意 golden 的 bias 槽位传的是 y_offset (golden 公式里 y_offset 扮演 bias 角色)


    result = golden_compare(npu_out, cpu_out, K)
    print(result)                         # 期望 True
    with open("/tmp/npu_vs_golden.txt", "w") as f:   # ---- 以下均为失败诊断输出 ----
        f.write("npu_out[0,0:32]: " + str(npu_out.cpu()[0, 0:32].tolist()) + "\n")  # 首 32 个值对照
        f.write("golden [0,0:32]: " + str(cpu_out[0, 0:32].tolist()) + "\n")
        d = npu_out.cpu().float() - cpu_out.float()
        f.write("diff  [0,0:32]: " + str(d[0, 0:32].tolist()) + "\n")
        f.write("max abs diff: " + str(d.abs().max().item()) + "\n")     # 最大绝对误差
        r = npu_out.cpu().float() / cpu_out.float().clamp(min=1e-6)
        f.write("ratio[0,0:8]: " + str(r[0, 0:8].tolist()) + "\n")       # 比值 ~1 = 仅精度误差, 偏离 = 算错
        bad = (d.abs() > 1).nonzero()                                    # 误差 >1 的元素坐标
        f.write("n bad elems: %d\n" % bad.shape[0])
        if bad.shape[0] > 0:
            f.write("bad rows first 20: %s\n" % str(bad[:20, 0].tolist()))   # 坏元素集中在哪些行(定位 M 分块)
            f.write("bad cols first 20: %s\n" % str(bad[:20, 1].tolist()))   # 哪些列(定位 N 分块)
            f.write("bad cols ALL: %s\n" % str(sorted(set(bad[:, 1].tolist()))))  # 完整坏列集合
            f.write("bad diffs ALL: %s\n" % str([round(d[r, c].item(), 2) for r, c in bad.tolist()]))  # 对应误差幅度
            f.write("bad 16-blocks: %s\n" % str(sorted(set((bad[:, 1] // 16).tolist()))[:20]))
            # ★ 按 col//16 聚类: 16 列 = 一个 scale 组/一个 NZ 分形。坏点按 16 块聚集
            #   => scale 或分形索引错(VDEQ16 blockCount bug 当年就是这么定位的)
        for r in range(min(M, 3)):       # 逐行抽样: col 0..8 与 col 256..264
            f.write("row%d npu[0,0:8]: %s\n" % (r, str(npu_out.cpu()[r, 0:8].tolist())))    # ⚠ 标签笔误:
            f.write("row%d gol[0,0:8]: %s\n" % (r, str(cpu_out[r, 0:8].tolist())))          #   前一对实际打的是 col 0..8
            f.write("row%d npu[256,0:8]: %s\n" % (r, str(npu_out.cpu()[r, 256:264].tolist())))  # col 256 = 第 16 个
            f.write("row%d gol[256,0:8]: %s\n" % (r, str(cpu_out[r, 256:264].tolist())))        # 16 列分形边界, 专查跨分形
