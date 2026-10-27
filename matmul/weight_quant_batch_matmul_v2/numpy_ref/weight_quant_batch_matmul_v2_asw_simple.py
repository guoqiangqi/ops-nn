# -*- coding: utf-8 -*-
"""
WeightQuantBatchMatmulV2 numpyIR(ascend950/arch35 ASW 精简参考)

按 ops/fusion-ir-design/common/ir rule.md 规范编写:
  - IR 抽象组成: NumpyIR 类 = TilingData + preprocess + compute_tiling + process
    (process 内含 init_buffer / vf_xxx / data_copy_*)
  - @host / @kernel 装饰器显式标注 host 侧 / kernel 侧
  - buffer 前缀: gm_(GlobalMemory) / ub_(UB) / l0_(L0, 预留)
  - 命名: block_idx(核索引)/block_split(核数); ub_inner_*/ub_outer_*(UB 切分, 轴后缀);
    main/tail 主尾块, 不变式 len = (outer-1)*inner + tail
  - 寻址一律 numpy 切片形式, 不展开一维索引, 不预存 slice 对象
  - np.empty 申请(不初始化), 累加器显式清零; 主尾块分流, 无元素级掩码
  - weight tile 跨 k 块开 double buffer(DB=2), ping/pong 槽位由循环序号直接算
  - 一条 IR 语句 = 一个 Ascend C API

公式: y = x @ ((weight + antiquant_offset) * antiquant_scale) + bias
用法: python3 weight_quant_batch_matmul_v2_asw_simple.py
"""

import numpy as np
from dataclasses import dataclass

CUBE = 16              # mmad 基本分形
L0A_SIZE = 64 * 1024
L0B_SIZE = 64 * 1024
L0C_SIZE = 256 * 1024


def host(fn):          # 标注装饰器: host 侧(预处理/tiling 计算, 不碰数据)
    return fn


def kernel(fn):        # 标注装饰器: kernel 侧(申请 buffer/搬运/计算)
    return fn


@kernel
def vf_cast(ub_dst, ub_src):
    """(regbase) Cast: ub_dst[:] = ub_src.astype(ub_dst.dtype)
    降精度 RN, 不可 in-place(字节量不同, 须独立 buffer)"""
    ub_dst[:] = ub_src.astype(ub_dst.dtype)


@kernel
def vf_dequant(ub_dst, ub_src, ub_scale, ub_off, has_offset, seg_n, seg_k):
    """(regbase) 一条 VF 链: Cast s8->f32, Add offset, Mul scale, Cast f32->f16.
    链内中间量(w32)留寄存器不落 UB; ub_scale/ub_off 已在 UB 上真实展开(随路广播)."""
    w32 = ub_src[:seg_n, :seg_k].astype(np.float32)      # vf_cast (链内寄存器临时量)
    if has_offset:
        w32 += ub_off[:seg_n, :seg_k]                    # vf_add (in-place, dst∩src1)
    w32 *= ub_scale[:seg_n, :seg_k]                      # vf_mul
    vf_cast(ub_dst[:seg_n, :seg_k], w32)                 # vf_cast (f32->f16, 不可 in-place)


class WeightQuantBatchMatmulV2IR:
    @dataclass
    class TilingData:
        """切分参数载体, kernel 执行期只读下发"""
        block_split: int = 1                     # 核数
        ub_inner_m: int = 0
        ub_outer_m: int = 0
        ub_inner_n: int = 0
        ub_outer_n: int = 0
        ub_inner_k: int = 0
        ub_outer_k: int = 0
        tail_m: int = 0
        tail_n: int = 0
        tail_k: int = 0
        total_blocks: int = 0                    # MxN 块平面总块数

    def __init__(self, gm_x, gm_w, gm_scale, gm_offset=None, gm_bias=None,
                 anti="per_channel", group_size=0, trans_b=False, block_split=24):
        self.gm_x = gm_x
        self.gm_w = gm_w
        self.gm_scale = gm_scale
        self.gm_offset = gm_offset
        self.gm_bias = gm_bias
        self.anti = anti
        self.group_size = group_size
        self.trans_b = trans_b
        self.block_split = block_split
        self.preprocess()
        self.compute_tiling()

    @host
    def preprocess(self):
        """(host) 归一化输入: 推导 M/N/K 与可选输入标志"""
        self.m, self.k = self.gm_x.shape
        self.n = self.gm_w.shape[0] if self.trans_b else self.gm_w.shape[1]  # GM: (n,k)/(k,n)
        self.has_offset = self.gm_offset is not None
        self.has_bias = self.gm_bias is not None
        self.is_per_group = self.anti == "per_group"

    @host
    def compute_tiling(self):
        """(host) 算切分参数(依据形状与 L0 资源预算, 不碰数据), 产出 TilingData"""
        t = self.TilingData(block_split=self.block_split)
        # ---- UB 切分(ub_inner 由 L0 资源预算确定) ----
        t.ub_inner_m = min(self.m, 128)
        t.ub_inner_m = max(t.ub_inner_m // CUBE * CUBE, CUBE)
        t.ub_inner_n = min(self.n, 256)
        t.ub_inner_k = min(self.k, (L0A_SIZE // 2) // (t.ub_inner_m * 2))
        t.ub_inner_k = min(t.ub_inner_k, (L0B_SIZE // 2) // (t.ub_inner_n * 2))
        t.ub_inner_k = max(t.ub_inner_k // CUBE * CUBE, CUBE)
        # ---- UB 切分(ub_outer = ceil(len / ub_inner)) ----
        t.ub_outer_m = (self.m + t.ub_inner_m - 1) // t.ub_inner_m
        t.ub_outer_n = (self.n + t.ub_inner_n - 1) // t.ub_inner_n
        t.ub_outer_k = (self.k + t.ub_inner_k - 1) // t.ub_inner_k
        # ---- 主尾块: len = (outer-1)*inner + tail ----
        t.tail_m = self.m - (t.ub_outer_m - 1) * t.ub_inner_m
        t.tail_n = self.n - (t.ub_outer_n - 1) * t.ub_inner_n
        t.tail_k = self.k - (t.ub_outer_k - 1) * t.ub_inner_k
        t.total_blocks = t.ub_outer_m * t.ub_outer_n
        self.tiling = t

    @kernel
    def init_buffer(self):
        """(kernel) UB/L0 申请(对应 InitBuffer, 每核一份, np.empty 不初始化)"""
        t = self.tiling
        # weight tile 跨 MTE<->VF 主链路 -> 开 DB(第一维=槽位); 其余即产即用不开
        self.ub_w_in = np.empty((2, t.ub_inner_n, t.ub_inner_k), dtype=np.float32)   # (db=2)
        self.ub_w_out = np.empty((t.ub_inner_n, t.ub_inner_k), dtype=np.float32)
        self.ub_scale = np.empty((t.ub_inner_n, t.ub_inner_k), dtype=np.float32)     # 随路广播展开
        self.ub_off = np.empty((t.ub_inner_n, t.ub_inner_k), dtype=np.float32)
        self.ub_bias = np.empty((1, t.ub_inner_n), dtype=np.float32)                 # bias 展开, 即产即用
        self.l0_a = np.empty((t.ub_inner_m, t.ub_inner_k), dtype=np.float16)
        self.l0_b = np.empty((t.ub_inner_n, t.ub_inner_k), dtype=np.float16)
        self.l0_c = np.empty((t.ub_inner_m, t.ub_inner_n), dtype=np.float32)         # 累加器

    @kernel
    def data_copy_gm_to_ub_movealignv2(self, ub_dst, gm_src, sl, transpose=False):
        """(membase) GM->UB: DataCopy 高维切片搬运; transpose 属搬运参数(非 IR 语句)"""
        ub_dst[:] = gm_src[sl].T if transpose else gm_src[sl]

    @kernel
    def data_copy_gm_to_ub_nddma(self, ub_dst, gm_src, sl, transpose=False):
        """(membase) GM->UB: NDDMA 随路广播(scale/offset/bias 展开)"""
        src = gm_src[sl].T if transpose else gm_src[sl]
        ub_dst[:] = np.broadcast_to(src, ub_dst.shape)

    @kernel
    def data_copy_ub_to_gm_movealignv2(self, gm_dst, ub_src, sl):
        """(membase) UB->GM: DataCopy"""
        gm_dst[sl] = ub_src

    @kernel
    def data_copy_l0c_to_gm_fixpipe(self, gm_dst, ub_src, sl):
        """(membase) L0C->GM: Fixpipe(F322F16)"""
        gm_dst[sl] = ub_src.astype(np.float16)

    @kernel
    def process(self):
        """(kernel) 执行体: GM 分配 -> init_buffer -> 核间/核内循环(三段流水)"""
        t = self.tiling
        gm_y = np.empty((self.m, self.n), dtype=np.float16)      # GM buffer 分配

        for block_idx in range(t.block_split):                   # 核间循环(block_idx = GetBlockIdx)
            self.init_buffer()
            for blk in range(block_idx, t.total_blocks, t.block_split):  # 核内循环: 本核认领的块
                # ---- blk -> 块坐标 -> GM 地址(切片现算, 不预存) ----
                mi, ni = blk // t.ub_outer_n, blk % t.ub_outer_n
                m0 = mi * t.ub_inner_m
                n0 = ni * t.ub_inner_n
                seg_m = t.ub_inner_m if mi + 1 < t.ub_outer_m else t.tail_m   # 主/尾块分流
                seg_n = t.ub_inner_n if ni + 1 < t.ub_outer_n else t.tail_n
                m1, n1 = m0 + seg_m, n0 + seg_n

                # ---- 累加器显式清零; bias 随首 k 块加 ----
                self.l0_c[:seg_m, :seg_n] = 0.0
                if self.has_bias:
                    self.data_copy_gm_to_ub_nddma(self.ub_bias[:1, :seg_n], self.gm_bias,
                                                  np.s_[n0:n1])
                    self.l0_c[:seg_m, :seg_n] += self.ub_bias[0, :seg_n].reshape(1, -1)

                # ---- Prologue: 预取第 0 个 k 块到槽 0 (membase) ----
                seg_k_0 = t.ub_inner_k if t.ub_outer_k > 1 else t.tail_k
                self.data_copy_gm_to_ub_movealignv2(self.ub_w_in[0, :seg_n, :seg_k_0],
                                                    self.gm_w,
                                                    np.s_[n0:n1, 0:seg_k_0]
                                                    if self.trans_b else
                                                    np.s_[0:seg_k_0, n0:n1],
                                                    transpose=not self.trans_b)
                # ---- Steady: 算 ping 槽 + 预取下一 k 块到 pong 槽 ----
                for ki in range(t.ub_outer_k):
                    ping = ki % 2
                    pong = (ki + 1) % 2
                    k0 = ki * t.ub_inner_k
                    seg_k = t.ub_inner_k if ki + 1 < t.ub_outer_k else t.tail_k

                    # scale/offset 搬入并随路广播展开 (membase)
                    if self.anti == "per_tensor":
                        self.data_copy_gm_to_ub_nddma(self.ub_scale[:seg_n, :seg_k],
                                                      self.gm_scale, np.s_[0:1])
                        if self.has_offset:
                            self.data_copy_gm_to_ub_nddma(self.ub_off[:seg_n, :seg_k],
                                                          self.gm_offset, np.s_[0:1])
                    elif self.anti == "per_channel":
                        self.data_copy_gm_to_ub_nddma(self.ub_scale[:seg_n, :seg_k],
                                                      self.gm_scale, np.s_[n0:n1, np.newaxis])
                        if self.has_offset:
                            self.data_copy_gm_to_ub_nddma(self.ub_off[:seg_n, :seg_k],
                                                          self.gm_offset, np.s_[n0:n1, np.newaxis])
                    else:  # per_group
                        g0 = k0 // self.group_size
                        gn = (seg_k + self.group_size - 1) // self.group_size
                        gidx = np.repeat(np.arange(gn), self.group_size)[:seg_k]
                        self.data_copy_gm_to_ub_nddma(
                            self.ub_scale[:seg_n, :seg_k],
                            self.gm_scale[g0:g0 + gn, n0:n1],
                            np.s_[gidx, :], transpose=True)
                        if self.has_offset:
                            self.data_copy_gm_to_ub_nddma(
                                self.ub_off[:seg_n, :seg_k],
                                self.gm_offset[g0:g0 + gn, n0:n1],
                                np.s_[gidx, :], transpose=True)

                    # 计算 (regbase): 反量化链 + MMAD 累加
                    vf_dequant(self.ub_w_out, self.ub_w_in[ping], self.ub_scale, self.ub_off,
                               self.has_offset, seg_n, seg_k)
                    self.l0_b[:seg_n, :seg_k] = self.ub_w_out[:seg_n, :seg_k]      # (membase) UB->L0B
                    self.l0_a[:seg_m, :seg_k] = self.gm_x[m0:m1, k0:k0 + seg_k]    # (membase) GM->L0A
                    self.l0_c[:seg_m, :seg_n] += self.l0_a[:seg_m, :seg_k] @ \
                        self.l0_b[:seg_n, :seg_k].T                                # (regbase) MMAD

                    # 预取下一 k 块到 pong 槽 (membase, 与计算重叠)
                    if ki + 1 < t.ub_outer_k:
                        k0_n = (ki + 1) * t.ub_inner_k
                        seg_k_n = t.ub_inner_k if ki + 2 < t.ub_outer_k else t.tail_k
                        self.data_copy_gm_to_ub_movealignv2(
                            self.ub_w_in[pong, :seg_n, :seg_k_n], self.gm_w,
                            np.s_[n0:n1, k0_n:k0_n + seg_k_n] if self.trans_b else
                            np.s_[k0_n:k0_n + seg_k_n, n0:n1],
                            transpose=not self.trans_b)

                # ---- CopyOut (membase): L0C -> GM y ----
                self.data_copy_l0c_to_gm_fixpipe(gm_y, self.l0_c[:seg_m, :seg_n],
                                                 np.s_[m0:m1, n0:n1])
        return gm_y


def reference(x, w, scale, offset, bias, anti="per_channel", group_size=0):
    """golden 对比: 与 kernel 相同的 cast 链(用 vf_cast 表达), 单次大矩阵乘"""
    ub_wf = np.empty(w.shape, np.float32)
    vf_cast(ub_wf, w)                                # vf_cast: s8->f32
    ub_s = np.empty(scale.shape, np.float32)
    vf_cast(ub_s, scale)                             # vf_cast: f16->f32
    ub_o = np.empty(offset.shape, np.float32) if offset is not None else None
    if offset is not None:
        vf_cast(ub_o, offset)                        # vf_cast: f16->f32
    if anti == "per_tensor":
        if offset is not None:
            ub_wf = ub_wf + ub_o[0]
        ub_wf = ub_wf * ub_s[0]
    elif anti == "per_channel":
        if offset is not None:
            ub_wf = ub_wf + ub_o.reshape(1, -1)
        ub_wf = ub_wf * ub_s.reshape(1, -1)
    else:
        idx = np.arange(w.shape[0]) // group_size
        if offset is not None:
            ub_wf = ub_wf + ub_o[idx, :]
        ub_wf = ub_wf * ub_s[idx, :]
    ub_w16 = np.empty(w.shape, np.float16)
    vf_cast(ub_w16, ub_wf)                           # vf_cast: f32->f16
    ub_x16 = np.empty(x.shape, np.float16)
    vf_cast(ub_x16, x)                               # vf_cast: f32->f16
    ub_acc = ub_x16.astype(np.float32) @ ub_w16.astype(np.float32)
    if bias is not None:
        ub_b = np.empty(bias.shape, np.float16)
        vf_cast(ub_b, bias)                          # vf_cast: f32->f16
        ub_acc = ub_acc + ub_b.astype(np.float32).reshape(1, -1)
    ub_y = np.empty((x.shape[0], w.shape[1]), np.float16)
    vf_cast(ub_y, ub_acc)                            # vf_cast: f32->f16
    return ub_y


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    cases = [
        (97, 35, 258, "per_channel", False, 0),
        (128, 320, 512, "per_channel", True, 0),
        (48, 48, 128, "per_group", False, 32),
        (200, 150, 300, "per_tensor", True, 0),
        (80, 100, 192, "per_group", False, 128),
        (1000, 900, 512, "per_channel", False, 0),
        (64, 80, 1024, "per_group", False, 32),   # ub_outer_k>1 的 per_group
    ]
    for (m, n, k, anti, tb, gs) in cases:
        ub_x = np.empty((m, k), np.float16)
        vf_cast(ub_x, rng.normal(0, 0.5, (m, k)).astype(np.float32))
        x = ub_x
        w = rng.integers(-4, 4, (k, n)).astype(np.int8)
        if anti == "per_tensor":
            s = rng.normal(0, 0.05, (1,)).astype(np.float32)
            o = rng.normal(0, 0.01, (1,)).astype(np.float32)
        elif anti == "per_channel":
            s = rng.normal(0, 0.05, (n,)).astype(np.float32)
            o = rng.normal(0, 0.01, (n,)).astype(np.float32)
        else:
            gn = (k + gs - 1) // gs
            s = rng.normal(0, 0.05, (gn, n)).astype(np.float32)
            o = rng.normal(0, 0.01, (gn, n)).astype(np.float32)
        ub_b = np.empty((n,), np.float16)
        vf_cast(ub_b, rng.normal(0, 0.01, (n,)).astype(np.float32))
        b = ub_b
        gm_w = w.T if tb else w                      # GM 存储排布
        ir = WeightQuantBatchMatmulV2IR(x, gm_w, s, o, b, anti=anti, group_size=gs,
                                        trans_b=tb, block_split=24)
        y = ir.process()
        ref = reference(x, w, s, o, b, anti, gs)
        err = np.abs(y.astype(np.float32) - ref.astype(np.float32))
        tol = 2e-3 * max(1.0, float(np.abs(ref.astype(np.float32)).max()))
        ok = bool(np.all(err <= max(tol, 1e-3)))
        t = ir.tiling
        print(f"[{m:>4},{n:>4},{k:>4}] {anti:>11} tb={int(tb)} gs={gs:>3} | "
              f"inner[{t.ub_inner_m},{t.ub_inner_n},{t.ub_inner_k}] "
              f"outer[{t.ub_outer_m},{t.ub_outer_n},{t.ub_outer_k}] "
              f"blocks={t.total_blocks} cores={t.block_split} | "
              f"max_err={err.max():.2e} {'OK' if ok else 'FAIL'}")
