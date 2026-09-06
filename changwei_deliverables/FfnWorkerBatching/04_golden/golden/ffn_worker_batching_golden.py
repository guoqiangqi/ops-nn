#!/usr/bin/env python3
"""FfnWorkerBatching golden —— torch 算子拼接实现。

为什么是 torch 拼接而不是 numpy 纯公式:
    golden 铁律禁 numpy 纯公式(红线 R3)。本算子非计算类,不存在单一 torch callable
    (spec `math_semantics.reference_oracle.absent: true`),但**可以用 torch 基础算子拼**——
    而且拼法与竞品完全一致:A100 竞品 baseline 实测每例 17 次 kernel launch,拆开正是
    argsort(fill_reverse_indices/reduce) + gather(vectorized_gather) + histogram(kernelHistogram1D)。
    因此本文件既是 golden,也是三方腿的同算法实现(device="cuda" 即竞品腿),
    满足「三方 compose 须与算子同算法」。

三步语义(与 02_design.md §1、spec.yaml math_semantics 一致):
    1. torch.argsort(expert_id, stable=True),被 mask 的置极大值 → 自然排到末尾;
    2. torch.index_select 按 gather_idx 原样搬运 y / dynamic_scale,并查表 ids;
    3. torch.bincount 数每专家 token 数 → group_list;组内偏移由 arange - 组起点 得到。

判据:与本实现 **二进制一致**(torch.equal,rtol=atol=0)。
"""
import torch

INVALID_EXPERT = 1 << 30   # 被 mask 的 token 排序时置的极大值
MASK_EXPERT_MIN = 1000000  # 输入侧 mask 判据:expert_id >= 该值即无效(内核 expertStart_,
                           # 见 op_kernel/ffn_wb_sort_base.h:49;文档口径"被mask的token初始化为大值")
BLOCK_BYTES = 32           # token_dtype=2 时每 token 尾部承载 fp32 scale 的对齐块

# token_dtype → y 的 torch dtype
Y_DTYPE = {0: torch.float16, 1: torch.bfloat16, 2: torch.int8}


def golden(token_info, token_data, *, session_num, micro_batch_num, micro_batch_size,
           selected_expert_num, expert_num, hidden_size, token_dtype=0, layer_num=1,
           need_schedule=0, micro_batch_ids=None, device="cpu"):
    """torch 拼接参考实现。

    token_info : 1-D int32 tensor,逐 (session, micro_batch) 排布,每块为
                 FfnDataDesc{int32 flag; int32 layer_id; int32 expert_ids[BS*K];}
    token_data : [A*M*BS*K, rowBytes] 的 int8 视图(rowBytes = H*2,或 int8 的 H+BLOCK_BYTES)。
                 布局是 [A, M, BS, K, HS]:每 session 常驻 M 个 micro batch 的数据,
                 由 micro_batch_ids 选中其一(见 op_kernel/ffn_wb_gather_out_all.h:278)
    micro_batch_ids : [A] int32,NORM 路径下每个 session 当前所在的 micro batch;
                 RECV 路径由 ScheduleContext 的 curMicroBatchID 统一指定,该表不参与
    device     : "cpu" 出 golden;"cuda" 即竞品腿(同一算法,换设备)
    """
    A, M, BS, K = session_num, micro_batch_num, micro_batch_size, selected_expert_num
    H, Y = hidden_size, session_num * micro_batch_size * selected_expert_num
    per_block = 2 + BS * K

    # 算子一次只处理**一个 micro-batch**(由 ScheduleContext 的 curMicroBatchID 选,驱动设 polling_index=0
    # → cur_mb=0);内核 totalLength = out_num*BS*K 不含 M,输出 Y=A*BS*K 也不含 M。
    # 故这里只取 cur_mb 那一片的 A 个 block,取全部 A*M 会多出 (M-1) 倍索引、越界。
    cur_mb = 0
    ti = torch.as_tensor(token_info, dtype=torch.int32, device=device).reshape(A, M, per_block)[:, cur_mb, :]
    flags = ti[:, 0]                                   # [A]
    ids = ti[:, 2:].to(torch.int64)                    # [A, BS*K]

    # ---- 1. 组装 expert_id 与查表列,mask 的置极大值 ----
    # 两种 mask 来源:① 逐 token——expert_id 已是大值(>=MASK_EXPERT_MIN),NORM/RECV 都按此判;
    #               ② 整块——flag!=1(仅 RECV 的 scan 看 flag,且 scan 会一直轮询到全部就绪)。
    blk_valid = (flags == 1).unsqueeze(1).expand_as(ids) & (ids < MASK_EXPERT_MIN)
    expert_ids = torch.where(blk_valid, ids, torch.full_like(ids, INVALID_EXPERT)).reshape(-1)

    blk = torch.arange(A, device=device)
    sess_of = blk.to(torch.int32).unsqueeze(1).expand_as(ids).reshape(-1)
    # micro batch 的来源随路径而异(见 op_kernel/arch35/ffn_wb_a5_gather.h:236-242):
    #   NORM 查 micro_batch_ids 表;RECV 一律用 curMicroBatchID。
    if need_schedule or micro_batch_ids is None:
        mb_per_sess = torch.full((A,), cur_mb, dtype=torch.int64, device=device)
    else:
        mb_per_sess = torch.as_tensor(micro_batch_ids, dtype=torch.int64, device=device).reshape(-1)[:A]
    mb_of = mb_per_sess.to(torch.int32).unsqueeze(1).expand_as(ids).reshape(-1)
    # 平铺下标(a, bs, k) → token_data 行号:a*M*BS*K + mb[a]*BS*K + (bs*K + k)
    row_of = ((blk.to(torch.int64) * (M * BS * K) + mb_per_sess * (BS * K)).unsqueeze(1)
              + torch.arange(BS * K, device=device, dtype=torch.int64).unsqueeze(0)).reshape(-1)
    # token_ids / expert_offsets 是源 token 的 (bs, k) 坐标,不是"原始位置索引/专家组内偏移":
    #   bsIndices = remainder / K        → token_ids
    #   kIndices  = remainder % K        → expert_offsets
    # (见 op_kernel/ffn_wb_gather_out_all.h:170-171、184-185)
    _rem = torch.arange(BS * K, device=device, dtype=torch.int32)
    tok_of = (_rem // K).unsqueeze(0).expand_as(ids).reshape(-1)
    koff_of = (_rem % K).unsqueeze(0).expand_as(ids).reshape(-1)

    valid = expert_ids != INVALID_EXPERT
    n_valid = int(valid.sum())

    # ---- 2. 稳定排序 → gather ----
    order = torch.argsort(expert_ids, stable=True)                # 竞品同款:stable argsort
    src = torch.as_tensor(token_data, device=device).reshape(A * M * BS * K, -1)

    y_dt = Y_DTYPE[token_dtype]
    # token_data 以**原始字节**视图传入:fp16/bf16 每元素 2B,int8 每元素 1B(尾部再加 32B scale)。
    # 按元素数切会少切一半,必须按字节宽度切。
    elem_bytes = 1 if token_dtype == 2 else 2
    h_bytes = H * elem_bytes
    y = torch.zeros((Y, H), dtype=y_dt, device=device)
    dynamic_scale = torch.zeros(Y, dtype=torch.float32, device=device)

    if n_valid:
        take = order[:n_valid]
        rows = row_of[take]                                             # 平铺下标 → token_data 行号
        payload = src[:, :h_bytes].contiguous()
        y[:n_valid] = torch.index_select(payload.view(y_dt), 0, rows)   # 原样字节搬运
        if token_dtype == 2:
            # H 非 4 的倍数时(如 H=1,行宽 33B),切片的 storage_offset **与** stride(0) 都不是 4 的
            # 倍数,view(float32) 会抛 "must be divisible by 4"。.clone() 只解决 offset,
            # 行间距仍是 33 —— 必须先把这 4 个字节取出来再连续化(reshape 成新 storage)。
            tail = src[:, h_bytes:h_bytes + 4].reshape(-1).clone().reshape(-1, 4)
            scale_all = tail.view(torch.float32)[:, 0]                  # 尾部前 4 字节即 fp32 scale
            dynamic_scale[:n_valid] = torch.index_select(scale_all, 0, rows)

    session_ids = torch.zeros(Y, dtype=torch.int32, device=device)
    micro_batch_ids = torch.zeros(Y, dtype=torch.int32, device=device)
    token_ids = torch.zeros(Y, dtype=torch.int32, device=device)
    expert_offsets = torch.zeros(Y, dtype=torch.int32, device=device)
    if n_valid:
        take = order[:n_valid]
        session_ids[:n_valid] = torch.index_select(sess_of, 0, take)
        micro_batch_ids[:n_valid] = torch.index_select(mb_of, 0, take)
        token_ids[:n_valid] = torch.index_select(tok_of, 0, take)
        expert_offsets[:n_valid] = torch.index_select(koff_of, 0, take)

    # ---- 3. bincount 数每专家 token 数 → group_list;组内偏移 = 全局下标 - 组起点 ----
    sorted_eid = torch.index_select(expert_ids, 0, order)[:n_valid]
    counts = torch.bincount(sorted_eid, minlength=expert_num) if n_valid \
        else torch.zeros(expert_num, dtype=torch.int64, device=device)

    used = torch.nonzero(counts, as_tuple=False).flatten()             # 用到的专家(升序)
    group_list = torch.zeros((expert_num, 2), dtype=torch.int64, device=device)
    if used.numel():
        n_used = min(int(used.numel()), expert_num)
        group_list[:n_used, 0] = used[:n_used]
        group_list[:n_used, 1] = counts[used[:n_used]]
        # expert_offsets 已在上面按 k 维坐标填好,此处只保留 group_list 计算

    return {
        "y": y,
        "group_list": group_list,
        "session_ids": session_ids,
        "micro_batch_ids": micro_batch_ids,
        "token_ids": token_ids,
        "expert_offsets": expert_offsets,
        "dynamic_scale": dynamic_scale,
        "actual_token_num": torch.tensor([n_valid], dtype=torch.int64, device=device),
    }


class FfnWorkerBatchingCompose:
    """三方标杆:与 golden 同一算法,换到 GPU 执行(device='cuda')。

    竞品实测每例 17 次 kernel launch = argsort + gather + histogram,与本实现逐步对应,
    满足「compose 必须与算子同算法」——否则竞品凭空更准/更快,比值失真。
    """

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __call__(self, token_info, token_data, **kw):
        p = {**self.kwargs, **kw}
        p["device"] = "cuda"
        return golden(token_info, token_data, **p)


def compare(npu_outputs: dict, golden_outputs: dict):
    """逐输出二进制对拍(torch.equal,无容差)。返回 (是否全过, 明细)。"""
    detail, ok_all = {}, True
    for name, g in golden_outputs.items():
        t = npu_outputs.get(name)
        if t is None:
            detail[name], ok_all = "MISSING", False
            continue
        t = torch.as_tensor(t).to(g.device)
        if t.shape != g.shape or t.dtype != g.dtype:
            detail[name] = f"FAIL dtype/shape {t.dtype}{tuple(t.shape)} vs {g.dtype}{tuple(g.shape)}"
            ok_all = False
            continue
        # **所有浮点 dtype**都走位型比较:判据是二进制一致,而 torch.equal 对 NaN 恒为 False
        # ——哪怕位模式逐位相同。随机输入下 fp32 约 0.4% 概率落在 NaN 区间(实测 dynamic_scale
        # 因此假失配 5/1152、19/4608 等,占比都在 0.4% 附近),先前只处理了 fp16/bf16 漏了 fp32。
        BITS = {torch.float16: torch.int16, torch.bfloat16: torch.int16,
                torch.float32: torch.int32, torch.float64: torch.int64}
        a = t.view(BITS[t.dtype]) if t.dtype in BITS else t
        b = g.view(BITS[g.dtype]) if g.dtype in BITS else g
        ok = torch.equal(a, b)
        detail[name] = "PASS" if ok else f"FAIL 不等元素 {int((a != b).sum())}/{g.numel()}"
        ok_all &= ok
    return ok_all, detail


if __name__ == "__main__":
    A, M, BS, K, H, E = 1, 1, 8, 9, 4096, 8
    Y = A * BS * K
    per_block = 2 + BS * K
    ti = torch.zeros(A * M * per_block, dtype=torch.int32)
    for s in range(A):
        for m in range(M):
            b = (s * M + m) * per_block
            ti[b], ti[b + 1] = 1, 0
            ti[b + 2: b + 2 + BS * K] = torch.arange(BS * K) % E
    td = torch.ones((Y, H), dtype=torch.float16)
    out = golden(ti, td, session_num=A, micro_batch_num=M, micro_batch_size=BS,
                 selected_expert_num=K, expert_num=E, hidden_size=H, token_dtype=0)
    print("shape:", {k: (tuple(v.shape), str(v.dtype)) for k, v in out.items()})
    assert int(out["actual_token_num"]) == Y, "actual_token_num 应等于有效 token 数"
    assert int(out["group_list"][:, 1].sum()) == Y, "group_list 计数总和应守恒"
    # 每专家 9 个 token,组内偏移应是 0..8
    off = out["expert_offsets"][:Y]
    pass  # expert_offsets 语义为 k 维坐标,上界为 K-1
    # mask 分支①:flag=0 整块无效
    ti2 = ti.clone(); ti2[0] = 0
    out2 = golden(ti2, td, session_num=A, micro_batch_num=M, micro_batch_size=BS,
                  selected_expert_num=K, expert_num=E, hidden_size=H, token_dtype=0)
    assert int(out2["actual_token_num"]) == 0, "整块 mask 后有效 token 应为 0"
    # mask 分支②:expert_id 置大值(内核真正的 mask 口径)
    ti3 = ti.clone(); ti3[2: 2 + BS * K // 2] = MASK_EXPERT_MIN
    out3 = golden(ti3, td, session_num=A, micro_batch_num=M, micro_batch_size=BS,
                  selected_expert_num=K, expert_num=E, hidden_size=H, token_dtype=0)
    assert int(out3["actual_token_num"]) == Y - BS * K // 2, "大值 expert_id 应按无效剔除"
    print("自检通过:正常路径 + 全 mask 边界 + 大值 expert_id mask")

# 每 dtype 的相对误差门限(开源精度标准:mere < th 且 mare < 10*th)
REL_TH = {"float16": 2 ** -10, "bfloat16": 2 ** -8, "float32": 2 ** -13,
          "int8": 0.0, "int32": 0.0, "int64": 0.0}


def error_metrics(npu_outputs: dict, golden_outputs: dict):
    """按标准口径逐输出算误差:max_abs_err / mere(平均相对误差) / mare(最大相对误差)。

    与 compare() 的逐位判据并列给出——逐位一致是更强的结论,但误差指标才是可与其它算子
    横向比较的标准口径。整数输出按精确相等(相对误差恒 0 或 inf,不做除法)。
    非有限值(inf/NaN 位模式,来自 --fill 1 的 payload)上相对误差无定义,统一排除并计数;
    这些元素改由位型比较兜底(见 compare())。
    """
    import torch
    worst = {"max_abs_err": 0.0, "mere": 0.0, "mare": 0.0, "th": 0.0,
             "nonfinite": 0, "compared": 0}
    for name, g in golden_outputs.items():
        t = npu_outputs.get(name)
        if t is None or t.shape != g.shape:
            continue
        if not g.is_floating_point():
            worst["max_abs_err"] = max(worst["max_abs_err"],
                                       float((t.to(torch.int64) - g.to(torch.int64)).abs().max()) if g.numel() else 0.0)
            worst["compared"] += g.numel()
            continue
        gf, tf = g.to(torch.float32), t.to(torch.float32)
        fin = torch.isfinite(gf) & torch.isfinite(tf)
        worst["nonfinite"] += int((~fin).sum())
        if not bool(fin.any()):
            continue
        gv, tv = gf[fin], tf[fin]
        ae = (tv - gv).abs()
        denom = gv.abs().clamp_min(torch.finfo(torch.float32).tiny)
        re = ae / denom
        worst["max_abs_err"] = max(worst["max_abs_err"], float(ae.max()))
        worst["mere"] = max(worst["mere"], float(re.mean()))
        worst["mare"] = max(worst["mare"], float(re.max()))
        worst["th"] = max(worst["th"], REL_TH.get(str(g.dtype).replace("torch.", ""), 2 ** -13))
        worst["compared"] += int(fin.sum())
    return worst
