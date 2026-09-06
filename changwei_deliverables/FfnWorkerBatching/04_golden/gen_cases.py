#!/usr/bin/env python3
"""FfnWorkerBatching 泛化用例生成器。

设计原则:用例不是撒点撒出来的,而是照着**实现里真实存在的分支触发点**与**各维定义域端点**
生成。触发点全部由运行时 UB 推导(见 op_host/..._tiling_arch35.cpp),故本文件按同一组公式
反推出跨越每个触发点所需的规模,再与 dtype / 路径 / 对齐性做交叉。

五个触发点(跨过去才换分支):
  prepRows                phase0 由单轮变多轮
  segCap                  单段超 UB → 段数超过核数(grid-stride 认领)
  mergeOneLoopElements    段间归并转流式分块
  extractPerLoopElements  归并收尾拆包转多块
  glRowsPerLoop           group_list 分批搬出

四组用例:
  A 触发点组   每个触发点取「刚好不到 / 刚好跨过 / 远超」三档 × dtype × 路径
  B 极值组     每一维取定义域两端(A/BS/K/H/E/M),含全下界与各维上界
  C 对齐组     行宽、Y、每专家 token 数分别在 32B/32 元素粒度上错开
  D 随机主体   seed 固定可复现,从各维合法域联合采样(覆盖维度间的偶然组合)
"""
import argparse
import csv
import json
import random

# ---- 与 host tiling 同源的常量(ISA 粒度,非能力阈值) ----
ONE_REPEAT_SORT_NUM = 32
ONE_BLK_BYTES = 32
MRG_LIST_NUM = 4
SORT_PAIR_FLOATS = 2          # proposal 对:key + payload
SORT_PAIR_REGIONS = 3
SORT_UB_BYTES_PER_ELEM = 4 + 4 + SORT_PAIR_REGIONS * SORT_PAIR_FLOATS * 4 + 4
EXTRACT_UB_BYTES_PER_ELEM = SORT_PAIR_FLOATS * 4 + 4 + 4
GL_UB_FRACTION = 16
GL_ROW_BYTES = 8 * 2
# group_list 游程压缩的单轮块长(与 op_kernel/arch35/ffn_wb_a5_group_list.h 的 Init 同源):
# 十路 int32 分道 + 两张比较掩码,再扣掉行拼装区与各缓冲的块对齐余量。
GL_CHUNK_BYTES_PER_ELEM = 10 * 4 + 2
GL_CHUNK_BUF_NUM = 13

# 定义域上界(来自 tiling 的参数校验,属接口契约)
MAX_A, MAX_K, MAX_E = 1024, 64, 8192
TOKEN_DATA_BYTES_CAP = 4 << 30   # 单例 token_data 上限 4GB,防随机组合把显存打爆


def trigger_points(ub_bytes: int, core_num: int):
    """按 host 同一组公式反推各触发点对应的元素规模。"""
    seg_cap = max(ONE_REPEAT_SORT_NUM, ub_bytes // SORT_UB_BYTES_PER_ELEM //
                  ONE_REPEAT_SORT_NUM * ONE_REPEAT_SORT_NUM)
    merge_other = core_num * ONE_BLK_BYTES + (MRG_LIST_NUM + 2) * ONE_BLK_BYTES
    merge_ub = ub_bytes - merge_other if ub_bytes > merge_other else ub_bytes
    merge_loop = max(ONE_REPEAT_SORT_NUM, merge_ub // (MRG_LIST_NUM * 2 * SORT_PAIR_FLOATS * 4) //
                     ONE_REPEAT_SORT_NUM * ONE_REPEAT_SORT_NUM)
    extract_loop = max(ONE_REPEAT_SORT_NUM, ub_bytes // EXTRACT_UB_BYTES_PER_ELEM //
                       ONE_REPEAT_SORT_NUM * ONE_REPEAT_SORT_NUM)
    gl_rows = max(1, ub_bytes // GL_UB_FRACTION // GL_ROW_BYTES)
    gl_reserved = gl_rows * GL_ROW_BYTES + GL_CHUNK_BUF_NUM * ONE_BLK_BYTES
    gl_chunk = max(64, (ub_bytes - gl_reserved) // GL_CHUNK_BYTES_PER_ELEM // 64 * 64)
    return {
        "glChunk": gl_chunk,                   # 有效 token 数超过它 → group_list 游程压缩分多块
        "segCap": seg_cap * core_num,          # 全局元素数超过它 → 段数超核数
        "mergeLoop": merge_loop,               # 单路长度超过它 → 归并流式
        "extractLoop": extract_loop,           # 总长超过它 → 拆包多块
        "glRows": gl_rows,                     # 专家数超过它 → group_list 分批
    }


def factor_y(y: int, k_pref=(9, 8, 16, 4, 2, 1)):
    """把目标 Y 分解成 (A, BS, K),A 不超过上界。"""
    for k in k_pref:
        if y % k:
            continue
        rest = y // k
        for bs in (16, 8, 32, 64, 4, 2, 1):
            if rest % bs:
                continue
            a = rest // bs
            if 1 <= a <= MAX_A:
                return a, bs, k
    return None


def build(ub_bytes: int, core_num: int, seed: int, n_random: int):
    tp = trigger_points(ub_bytes, core_num)
    cases, seen = [], set()

    def add(tag, a, m, bs, k, h, e, td, ns, mask=0):
        if not (1 <= a <= MAX_A and 1 <= k <= MAX_K and 1 <= e <= MAX_E and bs >= 1 and h >= 1):
            return
        key = (a, m, bs, k, h, e, td, ns, mask)
        if key in seen:
            return
        seen.add(key)
        cases.append((tag, dict(a=a, m=m, bs=bs, k=k, h=h, e=e,
                                token_dtype=td, need_schedule=ns, mask=mask)))

    # ---- A 触发点组:每点取 刚好不到 / 刚好跨过 / 远超 ----
    for name, base in tp.items():
        if name == "glRows":                       # 这个点由 expert_num 跨越,不是 Y
            for scale, e in (("under", max(1, base - 1)), ("over", base + 1), ("far", min(MAX_E, base * 4))):
                for td in (0, 2):
                    for ns in (0, 1):
                        add(f"触发_{name}_{scale}_td{td}_ns{ns}", 8, 1, 8, 9, 512, min(e, MAX_E), td, ns)
            continue
        for scale, mul in (("under", 0.9), ("over", 1.1), ("far", 4.0)):
            y = max(ONE_REPEAT_SORT_NUM, int(base * mul))
            f = factor_y(y - y % 32 or 32)
            if not f:
                continue
            a, bs, k = f
            for td in (0, 1, 2):
                for ns in (0, 1):
                    add(f"触发_{name}_{scale}_td{td}_ns{ns}", a, 1, bs, k, 128, 8, td, ns)
            # 游程与块边界的相对位置才是要点:E 决定游程长度(1 / 中等 / 跨块的超长游程)
            if name == "glChunk":
                for e in (1, 7, 1024, MAX_E):
                    for ns in (0, 1):
                        add(f"触发_{name}_{scale}_E{e}_ns{ns}", a, 1, bs, k, 128, e, 0, ns)

    # ---- B 极值组:每维两端 ----
    lo = dict(a=1, m=1, bs=1, k=1, h=1, e=1)
    for td in (0, 1, 2):
        for ns in (0, 1):
            add(f"极小_全下界_td{td}_ns{ns}", **lo, td=td, ns=ns)
    for name, ov in (("A上界", dict(a=MAX_A, bs=1, k=1)), ("K上界", dict(k=MAX_K, a=2, bs=1)),
                     ("E上界", dict(e=MAX_E, a=2)), ("E下界", dict(e=1, a=4)),
                     ("H下界", dict(h=1, a=4)), ("H大值", dict(h=8192, a=2, bs=2, k=2)),
                     ("BS大值", dict(bs=64, a=2, k=2, h=256)), ("M上界", dict(m=4, a=4)),
                     ("A上界×K上界", dict(a=MAX_A, bs=1, k=MAX_K, h=1)),
                     ("A上界×E上界", dict(a=MAX_A, bs=1, k=1, h=1, e=MAX_E))):
        p = dict(a=8, m=1, bs=8, k=9, h=512, e=8)
        p.update(ov)
        for td in (0, 2):
            for ns in (0, 1):
                add(f"极值_{name}_td{td}_ns{ns}", p["a"], p["m"], p["bs"], p["k"], p["h"], p["e"], td, ns)

    # ---- C 对齐组:行宽 / Y / 每专家 token 数 分别错开粒度 ----
    for h in (1, 31, 33, 127, 129, 255, 257, 1023, 1025, 4095, 4097):
        for td in (0, 2):                       # fp16 行宽=2H,int8 行宽=H+32
            add(f"非对齐_行宽H{h}_td{td}_ns0", 4, 1, 5, 7, h, 13, td, 0)
            add(f"非对齐_行宽H{h}_td{td}_ns1", 4, 1, 5, 7, h, 13, td, 1)
    for a, bs, k in ((3, 5, 7), (7, 3, 11), (11, 5, 9), (13, 7, 5), (17, 3, 11), (23, 2, 7)):
        for td in (0, 1, 2):
            for ns in (0, 1):
                add(f"非对齐_Y{a*bs*k}_td{td}_ns{ns}", a, 1, bs, k, 1000, 61, td, ns)
    for e in (2, 3, 7, 31, 33, 63, 65, 127, 129, 1023, 1025, 1027):
        for ns in (0, 1):
            add(f"非对齐_E{e}_ns{ns}", 16, 1, 8, 9, 256, e, 0, ns)

    # ---- C2 跨核共享状态:RECV 的轮询下标由本次调用推进,核多 + M>1 才可能暴露读写次序问题 ----
    for a_ in (256, 512, 1024):
        for m_ in (2, 4):
            for td in (0, 1):
                add(f"并发_轮询下标_A{a_}_M{m_}_td{td}", a_, m_, 5, 9, 128, 1023, td, 1)

    # ---- D 随机主体:seed 固定,联合采样 ----
    rng = random.Random(seed)
    while len([c for c in cases if c[0].startswith("随机")]) < n_random:
        a = rng.choice([1, 2, 3, 5, 8, 13, 17, 32, 64, 100, 250, 512, MAX_A])
        bs = rng.choice([1, 2, 3, 5, 8, 16, 32, 64])
        k = rng.choice([1, 2, 3, 7, 9, 16, 32, 63, MAX_K])
        m = 1 if rng.random() < 0.8 else rng.choice([2, 4])
        h = rng.choice([1, 33, 127, 128, 256, 512, 1000, 2049, 4096, 4097, 8192])
        td, ns = rng.choice([0, 1, 2]), rng.choice([0, 1])
        # 显存护栏:token_data_buf 是 [A, M, BS, K, rowBytes],按真实字节数卡,别按元素数拍脑袋
        row_bytes = (h + 32) if td == 2 else h * 2
        if a * m * bs * k * row_bytes > TOKEN_DATA_BYTES_CAP:
            continue
        e = rng.choice([1, 2, 8, 61, 127, 1023, 1024, 1025, 4096, MAX_E])
        mask = rng.choice([0, 0, 0, -1, max(1, (a * bs * k) // 2)])
        add(f"随机_{len(cases)}", a, m, bs, k, h, e, td, ns, mask)
    return tp, cases


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ub", type=int, default=192 * 1024, help="运行时可用 UB 字节数")
    ap.add_argument("--cores", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20260812)
    ap.add_argument("--random", type=int, default=700)
    ap.add_argument("--out", default="cases.json")
    a = ap.parse_args()
    tp, cases = build(a.ub, a.cores, a.seed, a.random)
    with open(a.out, "w") as f:
        json.dump(cases, f, ensure_ascii=False)
    from collections import Counter
    print("触发点(元素数):", tp)
    print("用例总数:", len(cases), dict(Counter(c[0].split("_")[0] for c in cases)))
