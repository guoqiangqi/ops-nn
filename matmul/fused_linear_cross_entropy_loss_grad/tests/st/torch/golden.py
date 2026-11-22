#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of the
# CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You should have received a copy of the License along with
# this program. If not, see <http://opensource.org/licenses/MIT>.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
# PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""
CPU Golden 计算模块 — fused_linear_cross_entropy_loss_grad

golden 构造口径（TEST.md §5 / spec.yaml math_semantics，FP64 计算）：
    统一语义（乘序修订 iter-fix-onemul-order：先 one-hot 减法、后整行乘 grad）：
      U[i,j] = (P[i,j] - 1{j == maskedTarget[i]} * (1 - targetMask_bit[i])) * grad[i]
      inputGradOut[i,h]  = Σ_j U[i,j] * weight[j,h]     （dgrad，K=V）
      weightGradOut[j,h] = Σ_i U[i,j] * input[i,h]      （wgrad，K=BT 规约）
    P 来源（两模式分别构造，SPEC_REVIEW 附加提示①承接 / TEST.md §5.3）：
      高性能模式（softmaxOptional 非空）：P = softmax 按值直通（不再归一化/再稳定化）
      省显存模式（softmaxOptional 为空）：P = exp((input·weight^T)[i,j] - 给定 logitsMax[i])
                                        / 给定 sumExp[i]
        —— 严格使用给定全局 max/sum（all-reduce 结果），禁止本地重算行 max/sum（AP-004）
    maskedTarget 越界下标按 spec formula np.clip 语义截断到 [0, V)；
    bit=1（越出本卡分片范围）→ softmax_update = 0，不做 one-hot 减法（D-5 极性）。
    golden 使用量化后的 input/weight 值（与设备可见值一致），FP64 累加，
    输出前仅做一次舍入（round-to-nearest-even 到 fp16/bf16）。

数据构造（TEST.md §5.2 D 规则；TTK input_data_ranges 与上游契约冲突时以 D 规则为准）：
    D-1 一致链：CPU 重算 logits = input·weight^T → 行 max / 行 exp 和 → 同源产出
         logitsMax / sumExp / softmax（模拟上游 all-reduce 与前向链路）
    D-3 maskedTarget：范围内样本 ∈ [0,V) 随机；越界样本（bit=1）填 0
    D-4 位图 LSB-first：字节 k 打包 bit 8k..8k+7（bit0 为最低位）；
         padding bit（BT <= p < maskBytes*8）置 1（越界语义）
    D-5 掩码极性：bit=0 ⟺ 在本卡分片范围内（update=1，减 1）；bit=1 ⟺ 越出范围（不减）
    D-6 BT 非 8 倍数：位图尾块 padding bit 置 1，不参与计算
    D-7 空 tensor（BT=0）：全部 BT 维输入 numel=0，weight 正常 [V,H]
    D-9 grad 幅度 O(1)
"""

import math

import torch

# ============================================================================
# 数据 dtype 映射
# ============================================================================

TORCH_DTYPE = {
    'float16': torch.float16,
    'bfloat16': torch.bfloat16,
    'float32': torch.float32,
    'int32': torch.int32,
    'int64': torch.int64,
    'uint8': torch.uint8,
}

# ============================================================================
# 位图编解码（D-4/D-6：LSB-first；padding bit 置 1；仅前 BT 个 bit 参与）
# ============================================================================


def pack_mask_bits(out_of_range: torch.Tensor, mask_bytes: int) -> torch.Tensor:
    """按 D-4 打包 LSB-first 位图：字节 k 打包 bit 8k..8k+7；padding bit 置 1。

    out_of_range: [BT] bool（True=越出本卡分片范围 → bit=1）
    返回: [mask_bytes] uint8
    防御：仅可写前 min(BT, mask_bytes*8) 个 bit（SPC-ERR-005 位图覆盖不足构造）
    """
    bt = int(out_of_range.numel())
    arr = bytearray(mask_bytes)
    for i in range(min(bt, mask_bytes * 8)):
        if bool(out_of_range[i]):
            arr[i >> 3] |= 1 << (i & 7)
    for p in range(bt, mask_bytes * 8):
        arr[p >> 3] |= 1 << (p & 7)
    return torch.tensor(list(arr), dtype=torch.uint8)


def unpack_mask_bits(mask: torch.Tensor, bt: int) -> torch.Tensor:
    """LSB-first 解包前 BT 个 bit（与 C++ GetMaskBit / np.unpackbits(bitorder='little') 同语义）"""
    bits = torch.zeros(bt, dtype=torch.bool)
    m = mask.tolist()
    for i in range(bt):
        bits[i] = bool((m[i >> 3] >> (i & 7)) & 1)
    return bits


# ============================================================================
# 数据构造（TEST.md §5.2 D 规则）
# ============================================================================


def _uniform_like(n: int, lo: float, hi: float, gen: torch.Generator) -> torch.Tensor:
    """[lo, hi) 均匀采样（float32）；lo == hi 时恒值（avoid degenerate uniform_）"""
    if lo == hi:
        return torch.full((n,), float(lo), dtype=torch.float32)
    return torch.empty(n, dtype=torch.float32).uniform_(lo, hi, generator=gen)


def gen_case_data(case: dict) -> dict:
    """按 D 规则构造用例数据（可复现：seed 驱动 torch.Generator）。

    返回 dict：
      grad        [BT]        float32
      input_q     [BT,H]      float16/bfloat16（设备可见量化值）
      weight_q    [V,wH]      float16/bfloat16
      targetMask  [maskBytes] uint8（LSB-first 位图，padding bit 置 1）
      maskedTarget[mtLen]     int64/int32
      logitsMax   [BT]        float32（给定全局行最大，all-reduce 结果；D-1/D-2）
      sumExp      [BT]        float32（给定全局 exp 行和）
      softmax     [BT,smV]    float32（高性能模式；省显存模式 None → nullptr）
      input_d/weight_d        float64 反量化值（golden 与一致链共用）
      out_of_range[BT]        bool（样本越界标记）
    """
    bt = case['BT']
    v = case['V']
    h = case['H']
    mask_bytes = case['mask_bytes']
    w_h = case.get('wH', 0) or h          # weight 第 2 维（SPC-ERR-002 覆盖）
    sm_v = case.get('smV', 0) or v        # softmax 第 2 维（SPC-ERR-003 覆盖）
    mt_len = case.get('mt_len', 0) or bt  # maskedTarget 长度（SPC-ERR-004 覆盖）
    in_dtype = TORCH_DTYPE[case['in_dtype'] if case['in_dtype'] != 'float32_err' else 'float32']
    idx_dtype = TORCH_DTYPE[case['idx_dtype']]
    pattern = case.get('pattern', 'normal_random')
    is_hp = (case['mode'] == 'highPerf')

    d = {}
    d['BT'], d['V'], d['H'] = bt, v, h

    gen = torch.Generator().manual_seed(case['seed'])

    # ---- SPC-EXT-004：fp16 上溢边界全量解析数据（AP-004）----
    # input 全 60000、weight 全 1、grad 全 1、targetMask 全 1（全越界不减）、
    # maskedTarget 全 0、给定 logitsMax=240000、给定 sumExp=128 → P=1/128 均匀；
    # 期望解析解：inputGradOut 恒 1.0、weightGradOut 恒 3750（=BT*60000/128）
    if pattern == 'fp16_overflow':
        d['input_q'] = torch.full((bt, h), 60000.0, dtype=in_dtype)
        d['weight_q'] = torch.full((v, w_h), 1.0, dtype=in_dtype)
        d['grad'] = torch.ones(bt, dtype=torch.float32)
        d['targetMask'] = torch.full((mask_bytes,), 255, dtype=torch.uint8)
        d['maskedTarget'] = torch.zeros(mt_len, dtype=idx_dtype)
        d['logitsMax'] = torch.full((bt,), 240000.0, dtype=torch.float32)
        d['sumExp'] = torch.full((bt,), 128.0, dtype=torch.float32)
        d['softmax'] = (torch.full((bt, sm_v), 1.0 / v, dtype=torch.float32)
                        if is_hp else None)
        d['input_d'] = d['input_q'].double()
        d['weight_d'] = d['weight_q'].double()
        d['out_of_range'] = torch.ones(bt, dtype=torch.bool)
        return d

    # ---- 随机生成后量化到目标 dtype；golden 使用量化后的值（与设备可见值一致）----
    n_in = bt * h
    n_w = v * w_h
    if case['in_dtype'] == 'float32_err':
        # SPC-ERR-010：dtype_not_supported 报错用例（fp32 input/weight；golden 不计算）
        d['input_q'] = _uniform_like(n_in, case['in_lo'], case['in_hi'], gen).view(bt, h)
        d['weight_q'] = _uniform_like(n_w, case['w_lo'], case['w_hi'], gen).view(v, w_h)
    else:
        d['input_q'] = _uniform_like(n_in, case['in_lo'], case['in_hi'], gen).to(in_dtype).view(bt, h)
        d['weight_q'] = _uniform_like(n_w, case['w_lo'], case['w_hi'], gen).to(in_dtype).view(v, w_h)
    d['input_d'] = d['input_q'].double()
    d['weight_d'] = d['weight_q'].double()

    # grad：D-9 温和幅度（FP32）
    d['grad'] = _uniform_like(bt, case['grad_lo'], case['grad_hi'], gen)

    # targetMask / maskedTarget：D-3/D-4/D-5
    #   bit=0（范围内）-> update=1 在 maskedTarget 位置减 1；maskedTarget ∈ [0,V) 随机
    #   bit=1（越出本卡分片范围）-> update=0 不减；maskedTarget 填 0（上游契约）
    out_of_range = torch.rand(bt, generator=gen) < case['out_of_range_prob']
    mt = torch.zeros(bt, dtype=torch.int64)
    in_rows = (~out_of_range).nonzero().squeeze(1)
    if in_rows.numel() > 0:
        mt[in_rows] = torch.floor(
            torch.rand(in_rows.numel(), generator=gen) * v).clamp_(0, v - 1).long()
    d['out_of_range'] = out_of_range
    d['targetMask'] = pack_mask_bits(out_of_range, mask_bytes)
    if mt_len <= bt:
        d['maskedTarget'] = mt.to(idx_dtype)[:mt_len]
    else:  # 防御：mt_len > BT 仅理论存在（SPC-ERR-004 为 6 < 8）
        d['maskedTarget'] = torch.cat(
            [mt.to(idx_dtype), torch.zeros(mt_len - bt, dtype=idx_dtype)])

    # ---- D-1 一致链：FP64 重算 logits -> 行 max / 行 exp 和 -> 同源给定 max/sum/softmax ----
    #   RAISES_ERROR 用例跳过（host 侧参数校验即返回，数据内容不参与计算）
    #   FP32_ERR 跳过（位模式不按目标 dtype 解释，golden 不计算）
    need_chain = (case['check'] != 'raises_error') and (case['in_dtype'] != 'float32_err')
    d['logitsMax'] = torch.zeros(bt, dtype=torch.float32)
    d['sumExp'] = torch.zeros(bt, dtype=torch.float32)
    d['softmax'] = torch.zeros((bt, sm_v), dtype=torch.float32) if is_hp else None
    d['_logits_f64'] = None
    if need_chain and bt > 0:
        logits = d['input_d'] @ d['weight_d'].t()      # [BT,V] FP64
        row_max = logits.max(dim=1).values
        shifted = logits - row_max.unsqueeze(1)
        expd = shifted.exp()
        se = expd.sum(dim=1)
        d['logitsMax'] = row_max.to(torch.float32)
        d['sumExp'] = se.to(torch.float32)
        if is_hp:
            d['softmax'] = (expd / se.unsqueeze(1)).to(torch.float32)
        d['_logits_f64'] = logits  # golden 复用（nan_input 注入后失效，golden 侧重算）

    # ---- pattern 覆写（置于 D-1 一致链之后；掩码类覆写不破坏 padding 语义）----
    if pattern == 'nan_grad':
        # SPC-EXT-001：grad[3] 注入 NaN -> 该 token 行梯度 NaN，向两输出传播
        d['grad'][3] = float('nan')
    elif pattern == 'nan_logits_max':
        # SPC-EXT-002：logitsMax[3] 注入 NaN（省显存模式重建路径 P[3,:]=NaN）
        d['logitsMax'][3] = float('nan')
    elif pattern == 'nan_input':
        # SPC-EXT-003：input[3,1] 注入 NaN（给定 max/sum 保持与无 NaN 部分一致）
        d['input_q'][3, 1] = float('nan')
        d['input_d'][3, 1] = float('nan')
        d['_logits_f64'] = None  # 链后注入：golden 须按含 NaN 数据重算 logits
    elif pattern == 'all_nan_logits_max':
        # SPC-ADD-002：logitsMax 全 NaN（高性能模式被忽略证据；softmax 保持一致链干净值）
        d['logitsMax'] = torch.full((bt,), float('nan'), dtype=torch.float32)
    elif pattern == 'mask_all_in_mt3':
        # SPC-EXT-005：掩码极性全 0（全部范围内）+ maskedTarget 全 3（one-hot 减 1 锚定列）
        d['targetMask'] = torch.zeros(mask_bytes, dtype=torch.uint8)
        d['maskedTarget'] = torch.full((mt_len,), 3, dtype=idx_dtype)
        d['out_of_range'] = torch.zeros(bt, dtype=torch.bool)
    elif pattern == 'mask_all_out':
        # SPC-EXT-006：掩码极性全 1（全部越界，update=0 不减）；maskedTarget 清 0（D-3 配对）
        d['targetMask'] = torch.full((mask_bytes,), 255, dtype=torch.uint8)
        d['maskedTarget'] = torch.zeros(mt_len, dtype=idx_dtype)
        d['out_of_range'] = torch.ones(bt, dtype=torch.bool)
    elif pattern == 'grad_zero_mask_out':
        # SPC-EXT-007：grad 全零 + 掩码全 1 -> U = P*0 - 0 = 0，两输出全零
        d['grad'] = torch.zeros(bt, dtype=torch.float32)
        d['targetMask'] = torch.full((mask_bytes,), 255, dtype=torch.uint8)
        d['maskedTarget'] = torch.zeros(mt_len, dtype=idx_dtype)
        d['out_of_range'] = torch.ones(bt, dtype=torch.bool)
    elif pattern == 'given_max_bias':
        # SPC-ADD-006（D-2）：logitsMax=本地行 max+Δ(2.0)（模拟跨卡 all-reduce 后
        # 全局 max >= 本卡 max）；sumExp=本卡部分和×e^{-Δ}×2（模拟他卡贡献，
        # Σexp(l-给定max)/给定sum = 0.5<1 合法形态）；golden 按给定值重建 P
        d['logitsMax'] = (d['logitsMax'].double() + 2.0).to(torch.float32)
        d['sumExp'] = (d['sumExp'].double() * math.exp(-2.0) * 2.0).to(torch.float32)

    # padding bit（BT <= p < maskBytes*8）置 1（D-4/D-6；置于 pattern 覆写之后，
    # 保证掩码类 pattern 覆写不破坏 padding 语义；幂等——正常分支 pack 已含）
    m = d['targetMask'].tolist()
    for p in range(bt, mask_bytes * 8):
        m[p >> 3] |= 1 << (p & 7)
    d['targetMask'] = torch.tensor(m, dtype=torch.uint8)
    return d


# ============================================================================
# CPU golden（FP64；两模式 P 构造按 TEST.md §5.1/§5.3）
# ============================================================================


def compute_golden(case: dict, d: dict):
    """计算 golden（FP64 累加，输出前仅做一次舍入到输出 dtype）。

    返回 (inputGradOut, weightGradOut)，dtype 与 input 相同（spec dtype_rule）。
    BT=0：inputGrad 空 [0,H]，weightGrad [V,H] 全 0（对 0 行求和）。
    """
    bt, v, h = d['BT'], d['V'], d['H']
    out_dtype = TORCH_DTYPE[case['in_dtype'] if case['in_dtype'] != 'float32_err' else 'float32']
    if bt == 0:
        return (torch.empty((0, h), dtype=out_dtype),
                torch.zeros((v, h), dtype=out_dtype))

    # ---- P 构造（两模式分别取来源，SPEC_REVIEW 附加提示①承接）----
    if case['mode'] == 'highPerf':
        # 高性能模式：P = softmax 按值直通（不再归一化/再稳定化，D-8/SPC-ADD-005）
        p = d['softmax'].double()
    else:
        # 省显存模式：P = exp(重算 logits - 给定 logitsMax[i]) / 给定 sumExp[i]
        # 严格使用给定全局 max/sum，禁止本地重算行 max/sum（AP-004）
        logits = d.get('_logits_f64')
        if logits is None:
            logits = d['input_d'] @ d['weight_d'].t()
        p = (logits - d['logitsMax'].double().unsqueeze(1)).exp() \
            / d['sumExp'].double().unsqueeze(1)

    # ---- 统一核心：U 更新（先 one-hot 减、后行乘 grad——库上权威乘序）+ 双 GEMM（FP64）----
    # 对齐 origin/master executor golden：softmax[arange, mt] -= (1-mask) 先于
    # softmax.mul_(grad.unsqueeze(-1))——减项随行乘 grad（grad=1 时与旧序等价）
    bits = unpack_mask_bits(d['targetMask'], bt)
    in_rows = (~bits).nonzero().squeeze(1)     # bit=0（范围内）-> 减 1
    if in_rows.numel() > 0:
        mt = d['maskedTarget'].long().clamp(0, v - 1)  # spec formula np.clip 语义
        p[in_rows, mt[in_rows]] -= 1.0
    u = p * d['grad'].double().unsqueeze(1)
    input_grad = u @ d['weight_d']              # [BT,H]（dgrad，K=V）
    weight_grad = u.t() @ d['input_d']         # [V,H]（wgrad，K=BT 规约）
    return input_grad.to(out_dtype), weight_grad.to(out_dtype)


# ============================================================================
# Golden 正确性自测（T1~T9，CPU 即可执行；Mock/Real 均运行）
# ============================================================================

_SELF_FAIL = [0]


def _check(name: str, ok: bool, detail: str = ''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")
    if not ok:
        _SELF_FAIL[0] += 1


def _vec_close(a, b, atol=1e-12, rtol=1e-12) -> bool:
    if a.numel() != b.numel():
        print(f"    元素数不一致: {a.numel()} vs {b.numel()}")
        return False
    af, bf = a.flatten().double(), b.flatten().double()
    for x, y in zip(af.tolist(), bf.tolist()):
        if math.isnan(x) != math.isnan(y):
            return False
        if math.isnan(x):
            continue
        if abs(x - y) > atol + rtol * abs(y):
            return False
    return True


def _base_case(**kw):
    """锚定/自测共用 CaseSpec 基模板（与 C++ CaseSpec 字段一一对应）"""
    c = dict(case_id='', group='anchor', source='', level='', mode='highPerf',
             in_dtype='float16', idx_dtype='int64', BT=8, V=128, H=4, mask_bytes=1,
             check='matches_oracle', expect_err=0, null_slot=-1,
             label_smoothing=0.0, out_of_range_prob=0.5,
             grad_lo=-1.0, grad_hi=1.0, in_lo=-0.5, in_hi=0.5, w_lo=-0.5, w_hi=0.5,
             seed=1, pattern='normal_random', wH=0, smV=0, mt_len=0, null_mask=0,
             dual_run=False)
    c.update(kw)
    return c


def _self_t1_hand_computed():
    """T1 手工小算例（高性能模式 FP64 公式逐元素核对）
    input=[[1,0],[0,1]], weight(V=4,H=2)=[[1,0],[0,1],[1,1],[0,0]], grad=[1,1],
    targetMask=0x00, maskedTarget=[0,1], softmax 每行和=1（2 的幂次精确可表示）
    U0=[-1/2,1/4,1/8,1/8], U1=[1/8,-7/8,1/4,1/2]
    inputGrad = [[-0.375,0.375],[0.375,-0.625]]
    weightGrad = [[-0.5,0.125],[0.25,-0.875],[0.125,0.25],[0.125,0.5]]
    """
    print("T1 手工小算例（高性能模式，FP64 公式核对）")
    case = _base_case(case_id='SELF-T1', mode='highPerf', BT=2, V=4, H=2,
                      mask_bytes=1, seed=0)
    d = {}
    d['BT'], d['V'], d['H'] = 2, 4, 2
    d['input_q'] = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float16)
    d['weight_q'] = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]],
                                 dtype=torch.float16)
    d['input_d'] = d['input_q'].double()
    d['weight_d'] = d['weight_q'].double()
    d['grad'] = torch.tensor([1.0, 1.0], dtype=torch.float32)
    d['targetMask'] = torch.tensor([0], dtype=torch.uint8)  # bit0=bit1=0：均在范围内
    d['maskedTarget'] = torch.tensor([0, 1], dtype=torch.int64)
    d['softmax'] = torch.tensor([[0.5, 0.25, 0.125, 0.125],
                                 [0.125, 0.125, 0.25, 0.5]], dtype=torch.float32)
    d['logitsMax'] = torch.zeros(2, dtype=torch.float32)
    d['sumExp'] = torch.ones(2, dtype=torch.float32)
    ig, wg = compute_golden(case, d)
    _check("inputGrad 与手算一致",
           _vec_close(ig, torch.tensor([[-0.375, 0.375], [0.375, -0.625]])))
    _check("weightGrad 与手算一致",
           _vec_close(wg, torch.tensor([[-0.5, 0.125], [0.25, -0.875],
                                        [0.125, 0.25], [0.125, 0.5]])))


def _self_t2_mode_equivalence():
    """T2 一致链下 HP/MS 两模式 golden 交叉等价（D-1）：
    HP 直通（FP32 存储的 softmax）与 MS 重算链（给定 max/sum + FP64 logits）
    来源同链，差异仅为 FP32 存储舍入（~1e-7 相对）"""
    print("T2 一致链下 HP/MS 两模式 golden 交叉等价（D-1）")
    hp = _base_case(case_id='SELF-T2', mode='highPerf', BT=8, V=128, H=4,
                    mask_bytes=1, seed=424242, out_of_range_prob=0.3)
    d = gen_case_data(hp)
    ms = dict(hp, mode='memSave')
    ig_hp, wg_hp = compute_golden(hp, d)
    ig_ms, wg_ms = compute_golden(ms, d)
    _check("HP 直通 golden 与 MS 重算 golden inputGrad 一致",
           _vec_close(ig_hp, ig_ms, atol=1e-6, rtol=1e-5))
    _check("HP 直通 golden 与 MS 重算 golden weightGrad 一致",
           _vec_close(wg_hp, wg_ms, atol=1e-6, rtol=1e-5))


def _self_t3_empty_tensor():
    """T3 BT=0 空 tensor golden（inputGrad 空 [0,H] + weightGrad [V,H] 全 0）"""
    print("T3 BT=0 空 tensor golden")
    case = _base_case(case_id='SELF-T3', mode='highPerf', BT=0, V=128, H=4,
                      mask_bytes=0, check='empty_with_zero_wgrad', seed=7)
    d = gen_case_data(case)
    ok_empty = (d['grad'].numel() == 0 and d['input_q'].numel() == 0 and
                d['maskedTarget'].numel() == 0 and d['logitsMax'].numel() == 0 and
                d['sumExp'].numel() == 0 and d['weight_q'].numel() > 0)
    _check("BT=0 数据生成为全空输入（weight 正常）", ok_empty)
    ig, wg = compute_golden(case, d)
    _check("BT=0 inputGrad 为空 [0,H]", ig.numel() == 0 and tuple(ig.shape) == (0, 4))
    _check("BT=0 weightGradOut [V,H] 逐元素全 0", bool((wg == 0).all().item()))


def _self_t4_memsave_analytic():
    """T4 省显存模式解析解（SPC-EXT-004 语义：给定 max/sum 重算链 + AP-004 数值稳定）
    input 全 60000（H=4 全 1 列 -> logits=240000）、weight 全 1、给定 logitsMax=240000、
    给定 sumExp=128、grad=1、targetMask 全 1（全越界不减）-> P=1/128 均匀
    inputGradOut 恒 1.0；weightGradOut = 8*60000/128 = 3750"""
    print("T4 省显存模式解析解（给定 max/sum 重算链，AP-004）")
    case = _base_case(case_id='SELF-T4', mode='memSave', BT=8, V=128, H=4,
                      mask_bytes=1, seed=0, pattern='fp16_overflow')
    d = gen_case_data(case)
    ig, wg = compute_golden(case, d)
    _check("inputGradOut 逐元素恒 1.0",
           _vec_close(ig, torch.full((8, 4), 1.0)))
    _check("weightGradOut 逐元素恒 3750（=BT*60000/128）",
           _vec_close(wg, torch.full((128, 4), 3750.0)))


def _golden_naive(case: dict, d: dict):
    """朴素逐元素参考实现（自测向量化 golden 的正确性；仅限小 shape）"""
    bt, v, h = d['BT'], d['V'], d['H']
    if case['mode'] == 'highPerf':
        p = d['softmax'].double().tolist()
    else:
        p = []
        inp = d['input_d'].tolist()
        wgt = d['weight_d'].tolist()
        mx = d['logitsMax'].double().tolist()
        se = d['sumExp'].double().tolist()
        for i in range(bt):
            row = []
            for j in range(v):
                s = 0.0
                for k in range(h):
                    s += inp[i][k] * wgt[j][k]
                row.append(math.exp(s - mx[i]) / se[i])
            p.append(row)
    grad = d['grad'].double().tolist()
    mask = d['targetMask'].tolist()
    mt = d['maskedTarget'].long().tolist()
    ig = [[0.0] * h for _ in range(bt)]
    wg = [[0.0] * h for _ in range(v)]
    wgt = d['weight_d'].tolist()
    inp = d['input_d'].tolist()
    for i in range(bt):
        j_hit = -1
        if not ((mask[i >> 3] >> (i & 7)) & 1):
            j_hit = min(max(mt[i], 0), v - 1)
        for j in range(v):
            # 先减后乘（iter-fix-onemul-order）：减项随行乘 grad
            u = (p[i][j] - (1.0 if j == j_hit else 0.0)) * grad[i]
            if u == 0.0:
                continue
            for k in range(h):
                ig[i][k] += u * wgt[j][k]
                wg[j][k] += u * inp[i][k]
    od = TORCH_DTYPE[case['in_dtype']]
    return (torch.tensor(ig, dtype=torch.float64).to(od),
            torch.tensor(wg, dtype=torch.float64).to(od))


def _self_t5_vectorized_vs_naive():
    """T5 向量化 golden vs 朴素逐元素参考（BT=13 混合极性：one-hot 减法 + 位图解码 +
    padding bit 不参与；覆盖 D-3/D-4/D-5/D-6 等价性）"""
    print("T5 向量化 golden vs 朴素逐元素参考（BT=13 位图尾块，混合极性）")
    for mode in ('highPerf', 'memSave'):
        case = _base_case(case_id=f'SELF-T5-{mode}', mode=mode, BT=13, V=128, H=4,
                          mask_bytes=2, seed=9527, out_of_range_prob=0.5)
        d = gen_case_data(case)
        ig, wg = compute_golden(case, d)
        ig_n, wg_n = _golden_naive(case, d)
        _check(f"{mode}: inputGrad 向量化 == 朴素参考", _vec_close(ig, ig_n, 0, 0))
        _check(f"{mode}: weightGrad 向量化 == 朴素参考", _vec_close(wg, wg_n, 0, 0))


def _self_t6_dtype_roundtrip():
    """T6 fp16/bf16 量化舍入（round-to-nearest-even；与 C++ DoubleToBits 语义一致）"""
    print("T6 fp16/bf16 量化舍入（RNE）")
    # fp16：2049 为 2048/2050 的中点（[2048,4096) 步长 2），RNE -> 2048（偶）
    x = torch.tensor([2049.0, 2051.0, 1.0, 0.5, 65504.0], dtype=torch.float32)
    h = x.to(torch.float16)
    _check("fp16 RNE 中点舍入与精确值",
           h.tolist() == [2048.0, 2052.0, 1.0, 0.5, 65504.0])
    # bf16（1.0 处 ULP=2^-7）：1+2^-8 为 1.0/1+2^-7 的中点 -> RNE -> 1.0（偶）；
    # 1+3*2^-8 为 1+2^-7（奇）/1+2^-6（偶）的中点 -> RNE -> 1+2^-6
    b = torch.tensor([1.0 + 2.0 ** -8, 1.0 + 3.0 * 2.0 ** -8], dtype=torch.float32
                     ).to(torch.bfloat16)
    _check("bf16 RNE 中点舍入", b.tolist() == [1.0, 1.0 + 2.0 ** -6])
    # 反量化往返（golden 口径：input_d == double(input_q)）
    r = torch.tensor([0.123456789], dtype=torch.float64)
    rt = r.to(torch.float16).double()
    _check("fp16 反量化往返（golden 口径）", bool((r - rt).abs().item() < 1e-4))


def _self_t7_bitmap():
    """T7 位图 LSB-first 编解码 + padding bit 置 1（D-4/D-6）"""
    print("T7 位图 LSB-first 编解码 + padding bit 置 1")
    oor = torch.tensor([False, True, False, False, True, True, False, False,
                        True, False, True, True, False], dtype=torch.bool)  # BT=13
    mask = pack_mask_bits(oor, 2)  # 2 字节 16 bit
    # byte0 = 2^1+2^4+2^5 = 50；byte1 = 2^0+2^2+2^3（数据）+ 2^5+2^6+2^7（padding）= 237
    _check("pack LSB-first（bit1/4/5/8/10/11 + padding 13..15）",
           mask.tolist() == [0b00110010, 0b11101101])
    back = unpack_mask_bits(mask, 13)
    _check("unpack 前 BT bit 往返一致", bool((back == oor).all().item()))
    pad = unpack_mask_bits(mask, 16)
    _check("padding bit（13..15）置 1",
           bool(pad[13:].all().item() and pad[13].item()))
    _check("LSB-first 字节序（bit0 为最低位）",
           pack_mask_bits(torch.tensor([True] + [False] * 7), 1).tolist() == [1])


def _self_t8_given_max_bias():
    """T8 D-2 给定 max 偏置 golden 自测（SPC-ADD-006/AP-004）：
    P 行和 = Σexp(l-给定max)/给定sum = 0.5（<1 合法形态）；若误用本地重算
    max/sum 重建（行和=1）则与给定值口径偏差超容差，由锚定用例捕获"""
    print("T8 D-2 给定 max 偏置 golden 自测（P 行和=0.5）")
    case = _base_case(case_id='SELF-T8', mode='memSave', BT=8, V=128, H=4,
                      mask_bytes=1, seed=88, pattern='given_max_bias')
    d = gen_case_data(case)
    ig, wg = compute_golden(case, d)
    _check("golden 正常产出", ig.shape == (8, 4) and wg.shape == (128, 4))
    # 直接核验 P 行和口径：exp(l - 给定max) / 给定sum
    logits = d['input_d'] @ d['weight_d'].t()
    p = (logits - d['logitsMax'].double().unsqueeze(1)).exp() \
        / d['sumExp'].double().unsqueeze(1)
    row_sums = p.sum(dim=1)
    _check("P 按给定 max/sum 重建：行和=0.5",
           bool((row_sums - 0.5).abs().max().item() < 1e-6))
    # 误用本地重算口径的偏差量级（e^Δ=7.39 与 ×2 缩放，均远超 fp16 容差 2^-9）
    local_p = (logits - logits.max(dim=1, keepdim=True).values).exp() \
        / (logits - logits.max(dim=1, keepdim=True).values).exp().sum(dim=1, keepdim=True)
    _check("误用本地重算口径的行和=1（偏置可观测）",
           bool((local_p.sum(dim=1) - 1.0).abs().max().item() < 1e-6))


def _self_t9_nan_propagation():
    """T9 NaN 传播 golden 自测（SPC-EXT-001/002/003 语义：grad/logitsMax/input
    注入 NaN -> golden 对应行/全输出 NaN）"""
    print("T9 NaN 传播 golden 自测")
    # SPC-EXT-001：grad[3] NaN -> inputGrad 第 3 行全 NaN、weightGrad 全 NaN
    case = _base_case(case_id='SELF-T9a', mode='highPerf', BT=8, V=128, H=4,
                      mask_bytes=1, seed=99, pattern='nan_grad')
    ig, wg = compute_golden(case, gen_case_data(case))
    _check("grad[3] NaN：inputGrad 第 3 行全 NaN", bool(ig[3].isnan().all().item()))
    _check("grad[3] NaN：weightGrad 含 NaN", bool(wg.isnan().any().item()))
    # SPC-EXT-002：logitsMax[3] NaN（MS 重建路径）-> P 行 NaN -> 两输出含 NaN
    case = _base_case(case_id='SELF-T9b', mode='memSave', BT=8, V=128, H=4,
                      mask_bytes=1, seed=99, pattern='nan_logits_max')
    ig, wg = compute_golden(case, gen_case_data(case))
    _check("logitsMax[3] NaN：inputGrad 第 3 行全 NaN", bool(ig[3].isnan().all().item()))
    _check("logitsMax[3] NaN：weightGrad 含 NaN", bool(wg.isnan().any().item()))
    # SPC-EXT-003：input[3,1] NaN（MS logits 行 NaN）-> 两输出含 NaN
    case = _base_case(case_id='SELF-T9c', mode='memSave', BT=8, V=128, H=4,
                      mask_bytes=1, seed=99, pattern='nan_input')
    ig, wg = compute_golden(case, gen_case_data(case))
    _check("input[3,1] NaN：inputGrad 第 3 行全 NaN", bool(ig[3].isnan().all().item()))
    _check("input[3,1] NaN：weightGrad 含 NaN", bool(wg.isnan().any().item()))


def golden_selftests() -> bool:
    """执行 T1~T9 golden 自测；返回是否全部通过"""
    _SELF_FAIL[0] = 0
    _self_t1_hand_computed()
    _self_t2_mode_equivalence()
    _self_t3_empty_tensor()
    _self_t4_memsave_analytic()
    _self_t5_vectorized_vs_naive()
    _self_t6_dtype_roundtrip()
    _self_t7_bitmap()
    _self_t8_given_max_bias()
    _self_t9_nan_propagation()
    ok = _SELF_FAIL[0] == 0
    print(f"Golden 自测: {'PASS（失败 0 项）' if ok else f'FAIL（失败 {_SELF_FAIL[0]} 项）'}")
    return ok
