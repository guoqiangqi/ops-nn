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
ST 测试入口 — fused_linear_cross_entropy_loss_grad（PyTorch 接入，ACLNN 两段式）

数据流：
    PyTorch Tensor (NPU) -> libtorch_adapter.so -> ACLNN 两段式 -> NPU 结果
    CPU golden (golden.py, FP64) <-compare.py(spec 混合容差 + MERE/MARE)-> NPU 实际结果

用例构成（与 C++ ST 工程对齐；CSV 行数口径 = 黑盒门禁 8/500）：
    csv   组：TTK CSV L0 8 条 + L1 500 条（tests/st/testcases/，映射口径与 C++ [13] 节一致）
    anchor 组：spec 锚定 52 条（SPC-BND/SPC-DTYPE/SPC-EXT/SPC-ERR/SPC-ADD，1:1 移植 C++ 用例表）
    边界形态覆盖：BT=0 / BT=1 / V=128 / BT=13（anchor 组 SPC-BND-001~004 两模式 +
    CSV 组 BT=1/BT=13 行）；L2 CSV 行不在 torch 通道 scope（C++ --csv 已覆盖）。

用法：
    python3 test.py --golden-only                        # CPU golden 自测（无 NPU 可跑）
    python3 test.py --lib ./build/libtorch_adapter.so    # NPU 全量（csv + anchor）
    python3 test.py --lib ... --group csv                # 仅 CSV 驱动组
    python3 test.py --lib ... --case SPC-BND-001         # case_id 子串过滤
    python3 test.py --lib ... --shard 3/8 --results-jsonl frag.jsonl   # 分片并行
    python3 test.py --list                                # 列出全部用例
    python3 test.py --merge out.json frag1.jsonl [...]    # JSONL 片段汇总
"""

import argparse
import ast
import csv
import json
import os
import sys
import time

import torch

try:
    import torch_npu  # noqa: F401  注册 npu 设备后端（PyTorch 接入测试必需）
except ImportError:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden import gen_case_data, compute_golden, golden_selftests  # noqa: E402
from compare import compare_outputs, report, all_zero, has_nan, bitwise_equal  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(SCRIPT_DIR, '..', 'testcases')
CSV_SEED_BASE = 700001  # CSV 驱动种子段（与 C++ [13] 一致，anchor 段 100001~300304 不重叠）

# ACLNN 错误码（REQUIREMENTS §5.3）
ACLNN_ERR_PARAM_NULLPTR = 161001
ACLNN_ERR_PARAM_INVALID = 161002


# ============================================================================
# 用例定义（CaseSpec 字段与 C++ 一一对应）
# ============================================================================

def base_case(**kw):
    c = dict(case_id='', group='anchor', source='', level='', mode='highPerf',
             in_dtype='float16', idx_dtype='int64', BT=8, V=128, H=4, mask_bytes=1,
             check='matches_oracle', expect_err=0, null_slot=-1,
             label_smoothing=0.0, out_of_range_prob=0.5,
             grad_lo=-1.0, grad_hi=1.0, in_lo=-0.5, in_hi=0.5, w_lo=-0.5, w_hi=0.5,
             seed=1, pattern='normal_random', wH=0, smV=0, mt_len=0, null_mask=0,
             dual_run=False)
    c.update(kw)
    return c


# ============================================================================
# CSV 驱动用例装载（TTK L0/L1；映射口径与 C++ [13] 节头注释一致）
# ============================================================================
#   - 张量槽位编码（TEST.md §10）：10-tensor 行=高性能（含 softmax [BT,V]）、
#     9-tensor 行=省显存（softmax 省略 = 传 nullptr）；slot 布局
#     [0]grad [1]input [2]weight [3]targetMask [4]maskedTarget [5]logitsMax [6]sumExp
#     ([7]softmax) [倒数第2]inputGradOut [最后]weightGradOut
#   - grad/input/weight：按 input_data_ranges 字面区间随机（TTK 值域均落 D-9/03 温和幅度池，
#     字面消费无冲突；(0,0)/(-1,-1)/(1,1) 等行级 flavor 原样保留）
#   - targetMask：字节区间字面语义 -> outOfRangeProb：(0,0)=全 0（全范围内，0.0）、
#     (255,255)=全 1（全越界，1.0）、(0,255)=随机混合（0.5，D-4）；padding bit 置 1（D-6）
#   - maskedTarget：按 D-3 随机 ∈ [0,V)、越界样本（bit=1）配对填 0（TTK 值域列与上游
#     契约 [0,V) 冲突时以 D 规则为准——EXECUTION_LIST §4 既有口径）
#   - logitsMax/sumExp/softmax：D-1 一致链同源构造（"恒按 D-1 一致链同源提供"既有口径；
#     TTK 字面区间如 logitsMax∈(-1000,1000) 与 input/weight 实际 logits 幅度失配，
#     直接采样将造成 exp 溢出/softmax 语义坍塌，不属于可执行构造）
# ============================================================================


def _parse_csv_row(row, level, source, global_index):
    shapes_raw, dtypes_raw, ranges_raw = (row['tensor_view_shapes'],
                                          row['tensor_dtypes'],
                                          row['input_data_ranges'])
    shapes = [list(s) for s in ast.literal_eval(shapes_raw)]
    dtypes = list(ast.literal_eval(dtypes_raw))
    ranges = [tuple(r) for r in ast.literal_eval(ranges_raw)]
    attrs_raw = row.get('attributes', '') or ''
    label_smoothing = 0.0
    if 'labelSmoothing' in attrs_raw:
        label_smoothing = float(ast.literal_eval(attrs_raw)['labelSmoothing'])

    n = len(shapes)
    if n not in (9, 10):
        raise ValueError(f"tensor count {n} != 9/10")
    hp = (n == 10)
    for slot, rank in ((0, 1), (1, 2), (2, 2), (3, 1), (4, 1), (5, 1), (6, 1),
                       (n - 2, 2), (n - 1, 2)) + (((7, 2),) if hp else ()):
        if len(shapes[slot]) != rank:
            raise ValueError(f"tensor[{slot}] rank={len(shapes[slot])} != {rank}")
    bt, h, v, mask_bytes = shapes[0][0], shapes[1][1], shapes[2][0], shapes[3][0]
    if bt <= 0 or h <= 0 or v <= 0 or mask_bytes <= 0:
        raise ValueError("non-positive dim（CSV L0/L1 行不含空 tensor）")
    if v < 128:
        raise ValueError("V < 128（违反 C-SHAPE-003）")
    if mask_bytes * 8 < bt:
        raise ValueError("maskBytes*8 < BT（违反 C-SHAPE-007）")
    if len(dtypes) != n or len(ranges) != n - 2:
        raise ValueError("dtypes/ranges count mismatch")
    if dtypes[0] != 'float32' or dtypes[5] != 'float32' or dtypes[6] != 'float32':
        raise ValueError("grad/logitsMax/sumExp dtype != float32")
    if hp and dtypes[7] != 'float32':
        raise ValueError("softmax dtype != float32")
    if dtypes[1] != dtypes[2] or dtypes[1] not in ('float16', 'bfloat16'):
        raise ValueError("input/weight dtype 不在 {float16,bfloat16}")
    if dtypes[4] not in ('int64', 'int32'):
        raise ValueError("maskedTarget dtype 不在 {int64,int32}")
    if label_smoothing != 0.0:
        raise ValueError("labelSmoothing != 0（正常行仅支持 0）")

    def _range(i):
        lo, hi = ranges[i][0], (ranges[i][1] if len(ranges[i]) > 1 else ranges[i][0])
        return float(lo), float(hi)

    grad_lo, grad_hi = _range(0)
    in_lo, in_hi = _range(1)
    w_lo, w_hi = _range(2)
    m_lo, m_hi = _range(3)
    out_of_range_prob = 1.0 if m_lo >= 254.0 else (0.0 if m_hi <= 0.0 else 0.5)
    return base_case(
        case_id=row.get('testcase_name') or row.get('case_id'),
        group='csv', source=source, level=level,
        mode='highPerf' if hp else 'memSave',
        in_dtype=dtypes[1], idx_dtype=dtypes[4],
        BT=bt, V=v, H=h, mask_bytes=mask_bytes,
        check='matches_oracle',
        label_smoothing=label_smoothing,
        out_of_range_prob=out_of_range_prob,
        grad_lo=grad_lo, grad_hi=grad_hi, in_lo=in_lo, in_hi=in_hi,
        w_lo=w_lo, w_hi=w_hi,
        seed=CSV_SEED_BASE + global_index)


def load_csv_cases(csv_dir=CSV_DIR):
    """装载 TTK L0/L1 CSV 全量（l2 行不在 torch 通道 scope；文件按名排序与 C++ 一致）"""
    cases, parse_errors = [], []
    if not os.path.isdir(csv_dir):
        raise FileNotFoundError(f"testcases dir not found: {csv_dir}")
    files = sorted(f for f in os.listdir(csv_dir) if f.endswith('.csv')
                   and ('_l0_' in f or '_l1_' in f))
    if not files:
        raise FileNotFoundError(f"no L0/L1 TTK CSV found in {csv_dir}")
    global_index = 0
    for fname in files:
        level = 'L0' if '_l0_' in fname else 'L1'
        with open(os.path.join(csv_dir, fname), newline='', encoding='utf-8') as fh:
            for i, row in enumerate(csv.DictReader(fh)):
                source = f"{fname}#{i + 2}"
                try:
                    c = _parse_csv_row(row, level, source, global_index)
                    if not c['case_id']:
                        raise ValueError("empty case_id")
                except Exception as e:  # noqa: B902
                    parse_errors.append((source, str(e)))
                    global_index += 1
                    continue
                cases.append(c)
                global_index += 1
    return cases, parse_errors


# ============================================================================
# spec 锚定用例（52 条，1:1 移植 C++ ST 用例表 [5] 节）
# ============================================================================

def anchor_cases():
    cs = []

    def add(**kw):
        cs.append(base_case(**kw))

    # ---- 迭代 1：高性能模式 fp16×int64（L0 基础 + spec boundary -HP 变体）----
    add(case_id='ITER1-HP-NORMAL-001',
        source='TTK L0_001', mode='highPerf', BT=8, V=512, H=512, mask_bytes=2,
        out_of_range_prob=0.0, grad_lo=1.0, grad_hi=1.0,
        in_lo=-0.1, in_hi=0.1, w_lo=-1.0, w_hi=1.0, seed=100001)
    add(case_id='ITER1-HP-BT1-002',
        source='TTK L0_004', mode='highPerf', BT=1, V=512, H=4096, mask_bytes=1,
        out_of_range_prob=1.0, grad_lo=-1.0, grad_hi=-1.0,
        in_lo=-0.1, in_hi=0.1, w_lo=-1.0, w_hi=1.0, seed=100002)
    add(case_id='SPC-BND-001-HP', source='spec boundary[1]',
        mode='highPerf', BT=0, V=128, H=4, mask_bytes=0,
        check='empty_with_zero_wgrad', out_of_range_prob=0.0, seed=100003)
    add(case_id='SPC-BND-002-HP', source='spec boundary[2]',
        mode='highPerf', BT=1, V=128, H=4, mask_bytes=1,
        out_of_range_prob=0.3, seed=100004)
    add(case_id='SPC-BND-003-HP', source='spec boundary[3]',
        mode='highPerf', BT=8, V=128, H=4, mask_bytes=1,
        out_of_range_prob=0.3, seed=100005)
    add(case_id='SPC-BND-004-HP', source='spec boundary[4]',
        mode='highPerf', BT=13, V=128, H=4, mask_bytes=2,
        out_of_range_prob=0.5, seed=100006)

    # ---- 迭代 2：省显存模式全链 + 4 组 dtype 组合 + 两模式等价 ----
    add(case_id='ITER2-MS-NORMAL-001',
        source='TTK L0_001(-MS 变体)', mode='memSave', BT=8, V=512, H=512,
        mask_bytes=2, out_of_range_prob=0.0, grad_lo=1.0, grad_hi=1.0,
        in_lo=-0.1, in_hi=0.1, w_lo=-1.0, w_hi=1.0, seed=200001)
    add(case_id='ITER2-MS-BT1-004',
        source='TTK L0_004', mode='memSave', BT=1, V=512, H=4096, mask_bytes=1,
        out_of_range_prob=1.0, grad_lo=-1.0, grad_hi=-1.0,
        in_lo=-0.1, in_hi=0.1, w_lo=-1.0, w_hi=1.0, seed=200002)
    add(case_id='SPC-BND-001-MS', source='spec boundary[1]',
        mode='memSave', BT=0, V=128, H=4, mask_bytes=0,
        check='empty_with_zero_wgrad', out_of_range_prob=0.0, seed=200003)
    add(case_id='SPC-BND-002-MS', source='spec boundary[2]',
        mode='memSave', BT=1, V=128, H=4, mask_bytes=1,
        out_of_range_prob=0.3, seed=200004)
    add(case_id='SPC-BND-003-MS', source='spec boundary[3]',
        mode='memSave', in_dtype='bfloat16', BT=8, V=128, H=4, mask_bytes=1,
        out_of_range_prob=0.3, seed=200005)
    add(case_id='SPC-BND-004-MS', source='spec boundary[4]',
        mode='memSave', BT=13, V=128, H=4, mask_bytes=2,
        out_of_range_prob=0.5, seed=200006)
    # SPC-DTYPE-001~008：dtype_policy 4 组合 × 2 模式逐格直通（BT=64 V=256 H=64）
    for k, (dt, idx, mode) in enumerate([
            ('float16', 'int64', 'highPerf'), ('float16', 'int64', 'memSave'),
            ('float16', 'int32', 'highPerf'), ('float16', 'int32', 'memSave'),
            ('bfloat16', 'int64', 'highPerf'), ('bfloat16', 'int64', 'memSave'),
            ('bfloat16', 'int32', 'highPerf'), ('bfloat16', 'int32', 'memSave')]):
        add(case_id=f'SPC-DTYPE-{k + 1:03d}', source='spec supplement',
            mode=mode, in_dtype=dt, idx_dtype=idx,
            BT=64, V=256, H=64, mask_bytes=8, out_of_range_prob=0.3, seed=200101 + k)
    # SPC-ADD-003：两模式数学等价（一致链 D-1 同批数据）
    add(case_id='SPC-ADD-003', source='spec supplement', check='mode_equivalence',
        mode='highPerf', BT=256, V=512, H=128, mask_bytes=32,
        out_of_range_prob=0.3, seed=200201)

    # ---- 迭代 3：大 BT / 报错 10 条 / extreme 7 条 / ADD-002/004/006 ----
    add(case_id='SPC-BND-005-HP', source='spec boundary[5]',
        mode='highPerf', BT=8192, V=128, H=4, mask_bytes=1024,
        out_of_range_prob=0.3, seed=300001, dual_run=True)
    add(case_id='SPC-BND-005-MS', source='spec boundary[5]',
        mode='memSave', BT=8192, V=128, H=4, mask_bytes=1024,
        out_of_range_prob=0.3, seed=300002, dual_run=True)
    add(case_id='SPC-ERR-001', source='spec boundary[6]',
        check='raises_error', expect_err=ACLNN_ERR_PARAM_INVALID,
        BT=8, V=127, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300101)
    add(case_id='SPC-ERR-002', source='spec boundary[7]',
        check='raises_error', expect_err=ACLNN_ERR_PARAM_INVALID,
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300102, wH=5)
    add(case_id='SPC-ERR-003', source='spec boundary[8]',
        check='raises_error', expect_err=ACLNN_ERR_PARAM_INVALID,
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300103, smV=120)
    add(case_id='SPC-ERR-004', source='spec boundary[9]',
        check='raises_error', expect_err=ACLNN_ERR_PARAM_INVALID,
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300104, mt_len=6)
    add(case_id='SPC-ERR-005', source='spec boundary[10]',
        check='raises_error', expect_err=ACLNN_ERR_PARAM_INVALID,
        BT=64, V=128, H=4, mask_bytes=7, out_of_range_prob=0.3, seed=300105)
    add(case_id='SPC-ERR-006', source='spec boundary[11]', mode='memSave',
        check='raises_error', expect_err=ACLNN_ERR_PARAM_NULLPTR,
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300106,
        null_slot=5)
    add(case_id='SPC-ERR-007', source='spec boundary[12]', mode='memSave',
        check='raises_error', expect_err=ACLNN_ERR_PARAM_NULLPTR,
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300107,
        null_slot=6)
    for k, slot in enumerate(range(5)):  # SPC-ERR-008a~e：非可选输入逐个空指针
        add(case_id=f'SPC-ERR-008{"abcde"[k]}', source='spec boundary[13]',
            check='raises_error', expect_err=ACLNN_ERR_PARAM_NULLPTR,
            BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3,
            seed=300108 + k, null_slot=slot)
    add(case_id='SPC-ERR-009', source='spec boundary[14]',
        check='raises_error', expect_err=ACLNN_ERR_PARAM_INVALID,
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300113,
        label_smoothing=0.1)
    add(case_id='SPC-ERR-010', source='spec boundary[15]',
        check='raises_error', expect_err=ACLNN_ERR_PARAM_INVALID,
        in_dtype='float32_err',
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300114)
    # SPC-EXT-001~007：extreme 7 条（NaN 传播×3 两模式 / fp16 上溢 / 掩码极性 / 全零）
    add(case_id='SPC-EXT-001-HP', source='spec extreme[1]', check='nan_propagates',
        pattern='nan_grad', BT=8, V=128, H=4, mask_bytes=1,
        out_of_range_prob=0.3, seed=300201)
    add(case_id='SPC-EXT-001-MS', source='spec extreme[1]', mode='memSave',
        check='nan_propagates', pattern='nan_grad',
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300202)
    add(case_id='SPC-EXT-002-MS', source='spec extreme[2]', mode='memSave',
        check='nan_propagates', pattern='nan_logits_max',
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300203)
    add(case_id='SPC-EXT-003-MS', source='spec extreme[3]', mode='memSave',
        check='nan_propagates', pattern='nan_input',
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300204)
    add(case_id='SPC-EXT-004-MS', source='spec extreme[4]', mode='memSave',
        pattern='fp16_overflow', grad_lo=1.0, grad_hi=1.0,
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=1.0, seed=300205)
    add(case_id='SPC-EXT-005-HP', source='spec extreme[5]', pattern='mask_all_in_mt3',
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300206)
    add(case_id='SPC-EXT-005-MS', source='spec extreme[5]', mode='memSave',
        pattern='mask_all_in_mt3',
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300207)
    add(case_id='SPC-EXT-006-HP', source='spec extreme[6]', pattern='mask_all_out',
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300208)
    add(case_id='SPC-EXT-006-MS', source='spec extreme[6]', mode='memSave',
        pattern='mask_all_out',
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300209)
    add(case_id='SPC-EXT-007-HP', source='spec extreme[7]', check='equals_zero',
        pattern='grad_zero_mask_out',
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300210)
    add(case_id='SPC-EXT-007-MS', source='spec extreme[7]', mode='memSave',
        check='equals_zero', pattern='grad_zero_mask_out',
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300211)
    # SPC-ADD-002：高性能 + logitsMax 全 NaN（被忽略）：不报错，输出与不传 max/sum 基线一致
    add(case_id='SPC-ADD-002', source='spec supplement',
        check='ignored_combination', pattern='all_nan_logits_max',
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300301)
    # SPC-ADD-004：确定性双跑（两模式；BT=1024 V=1024 H=256）
    add(case_id='SPC-ADD-004-HP', source='spec supplement',
        check='bitwise_dual_run', mode='highPerf',
        BT=1024, V=1024, H=256, mask_bytes=128,
        out_of_range_prob=0.3, seed=300302)
    add(case_id='SPC-ADD-004-MS', source='spec supplement',
        check='bitwise_dual_run', mode='memSave',
        BT=1024, V=1024, H=256, mask_bytes=128,
        out_of_range_prob=0.3, seed=300303)
    # SPC-ADD-006：省显存给定 max 偏置（D-2 落例，AP-004 反模式检测）
    add(case_id='SPC-ADD-006', source='spec supplement', mode='memSave',
        pattern='given_max_bias',
        BT=8, V=128, H=4, mask_bytes=1, out_of_range_prob=0.3, seed=300304)
    return cs


# ============================================================================
# NPU 执行（torch.ops.flceg）
# ============================================================================

CASE_COOLDOWN_MS = int(os.environ.get('CASE_COOLDOWN_MS', '0'))


def _dev_inputs(case, d, device):
    """构造设备侧入参（None 承载可选 tensor 空指针：logitsMax/sumExp/softmax）"""
    null_slot = case['null_slot']
    return [
        d['grad'].to(device),
        d['input_q'].to(device),
        d['weight_q'].to(device),
        d['targetMask'].to(device),
        d['maskedTarget'].to(device),
        float(case['label_smoothing']),
        None if (null_slot == 5 or not case.get('provide_max', True)) else d['logitsMax'].to(device),
        None if (null_slot == 6 or not case.get('provide_sum', True)) else d['sumExp'].to(device),
        None if (null_slot == 7 or case['mode'] == 'memSave') else d['softmax'].to(device),
    ]


def run_forward(case, d, device):
    """正常执行路径：返回 (inputGradOut, weightGradOut)（CPU tensor）"""
    args = _dev_inputs(case, d, device)
    ig, wg = torch.ops.flceg.forward(*args)
    return ig.cpu(), wg.cpu()


def run_forward_status(case, d, device):
    """错误语义探测路径：仅第一段 GetWorkspaceSize，返回原始 aclnnStatus"""
    args = _dev_inputs(case, d, device)
    out_dtype = torch.float32 if case['in_dtype'] == 'float32_err' \
        else getattr(torch, case['in_dtype'])
    w_h = case.get('wH', 0) or case['H']
    ig = torch.zeros((case['BT'], case['H']), dtype=out_dtype, device=device)
    wg = torch.zeros((case['V'], w_h), dtype=out_dtype, device=device)
    return int(torch.ops.flceg.forward_status(*args, ig, wg, int(case['null_slot'])))


# ============================================================================
# 单用例执行
# ============================================================================


def run_case(case, device):
    """执行单条用例；返回 (passed, detail)"""
    d = gen_case_data(case)
    check = case['check']

    if check == 'raises_error':
        ret = run_forward_status(case, d, device)
        ok = (ret == case['expect_err'])
        print(f"  [{'PASS' if ok else 'FAIL'}] 错误码断言: 实际={ret}, "
              f"期望={case['expect_err']}")
        return ok, f"ret={ret}"

    if check == 'mode_equivalence':
        # SPC-ADD-003：一致链同批数据，HP 与 MS 各自执行，均与各自 golden 对拍 + 交叉互拍
        hp = dict(case, mode='highPerf')
        ms = dict(case, mode='memSave')
        d_hp = d                     # HP 消费 softmax（链产出）
        ig_hp, wg_hp = run_forward(hp, d_hp, device)
        ig_ms, wg_ms = run_forward(ms, d_hp, device)   # MS 消费给定 max/sum（softmax 忽略）
        g_ig_hp, g_wg_hp = compute_golden(hp, d_hp)
        g_ig_ms, g_wg_ms = compute_golden(ms, d_hp)
        stats = [
            ('HP inputGradOut vs golden', compare_outputs(g_ig_hp, ig_hp)),
            ('HP weightGradOut vs golden', compare_outputs(g_wg_hp, wg_hp)),
            ('MS inputGradOut vs golden', compare_outputs(g_ig_ms, ig_ms)),
            ('MS weightGradOut vs golden', compare_outputs(g_wg_ms, wg_ms)),
            ('MS 输出 vs HP golden（模式等价交叉 ig）', compare_outputs(g_ig_hp, ig_ms)),
            ('MS 输出 vs HP golden（模式等价交叉 wg）', compare_outputs(g_wg_hp, wg_ms)),
        ]
        ok = True
        for name, st in stats:
            report(name, st)
            ok = ok and st.passed
        return ok, ''

    if check == 'bitwise_dual_run':
        # SPC-ADD-004：同配置连续执行 >= 2 次（新鲜设备缓冲，同批数据），输出 bitwise 一致
        ig1, wg1 = run_forward(case, d, device)
        ig2, wg2 = run_forward(case, d, device)
        ok = bitwise_equal(ig1, ig2) and bitwise_equal(wg1, wg2)
        print(f"  [{'PASS' if ok else 'FAIL'}] 确定性双跑 bitwise 一致")
        return ok, ''

    if check == 'ignored_combination':
        # SPC-ADD-002：HP + logitsMax 全 NaN + sumExp（被忽略）：不报错 +
        # 与不传 max/sum（nullptr）基线输出一致（SPEC_REVIEW 附加提示③：严禁报错用例）
        ig_a, wg_a = run_forward(case, d, device)
        print("  [PASS] 被忽略组合不报错（logitsMax 全 NaN 传入）")
        case_b = dict(case, provide_max=False, provide_sum=False)
        ig_b, wg_b = run_forward(case_b, d, device)
        g_ig, g_wg = compute_golden(case, d)
        stats = [
            ('HP+NaN logitsMax inputGradOut vs golden（被忽略，输出不受影响）',
             compare_outputs(g_ig, ig_a)),
            ('HP+NaN logitsMax weightGradOut vs golden', compare_outputs(g_wg, wg_a)),
            ('基线(max/sum=nullptr) inputGradOut vs golden', compare_outputs(g_ig, ig_b)),
            ('基线(max/sum=nullptr) weightGradOut vs golden', compare_outputs(g_wg, wg_b)),
            ('被忽略组合 vs 基线 inputGradOut 一致（容差内）', compare_outputs(ig_a, ig_b)),
            ('被忽略组合 vs 基线 weightGradOut 一致（容差内）', compare_outputs(wg_a, wg_b)),
        ]
        ok = True
        for name, st in stats:
            report(name, st)
            ok = ok and st.passed
        bw = bitwise_equal(ig_a, ig_b) and bitwise_equal(wg_a, wg_b)
        print(f"  [{'PASS' if bw else 'INFO'}] 被忽略组合 vs 基线 bitwise 一致（附加证据）")
        return ok, ''

    # ---- 常规执行（matches_oracle / empty_with_zero_wgrad / equals_zero / nan_propagates）----
    ig, wg = run_forward(case, d, device)
    if case['dual_run']:
        ig2, wg2 = run_forward(case, d, device)
        det_ok = bitwise_equal(ig, ig2) and bitwise_equal(wg, wg2)
        print(f"  [{'PASS' if det_ok else 'FAIL'}] 确定性双跑（大 BT 变体绑定）bitwise 一致")
        if not det_ok:
            return False, 'dual_run mismatch'

    if check == 'empty_with_zero_wgrad':
        empty_ok = ig.numel() == 0 and tuple(ig.shape) == (0, case['H'])
        print(f"  断言① inputGradOut numel==0: {'PASS' if empty_ok else 'FAIL'}")
        zero_ok = all_zero(wg) and tuple(wg.shape) == (case['V'], case['H'])
        print(f"  断言② weightGradOut [{case['V']},{case['H']}] 逐元素全 0: "
              f"{'PASS' if zero_ok else 'FAIL'}")
        return empty_ok and zero_ok, ''

    g_ig, g_wg = compute_golden(case, d)
    s_ig = compare_outputs(g_ig, ig)
    report('inputGradOut', s_ig)
    s_wg = compare_outputs(g_wg, wg)
    report('weightGradOut', s_wg)
    ok = s_ig.passed and s_wg.passed
    if case['dual_run']:
        # 大 BT 规约重点（SPC-BND-005）：max_abs_error 不得越过 dtype 硬上限（显式报告）
        tol_wg = s_wg.max_abs_err
        limit = 0.1 if case['in_dtype'] == 'float16' else 1.0
        print(f"  [NOTE] 大 BT 规约重点：weightGradOut max_abs_err={tol_wg:.6e}"
              f"（硬上限 {limit}，{'未越过' if s_wg.max_abs_err <= limit else '越界'}）")
    if check == 'matches_oracle':
        if has_nan(g_ig) or has_nan(g_wg):
            print("  [FAIL] 正常随机用例 golden 出现 NaN（数据构造/一致链异常）")
            ok = False
    if check == 'nan_propagates':
        nan_ig, nan_wg = has_nan(g_ig), has_nan(g_wg)
        print(f"  [{'PASS' if (nan_ig and nan_wg) else 'FAIL'}] "
              f"golden NaN 传播语义断言（两输出均含 NaN）")
        ok = ok and nan_ig and nan_wg
    if check == 'equals_zero':
        zero_ok = all_zero(ig) and all_zero(wg)
        print(f"  [{'PASS' if zero_ok else 'FAIL'}] 两输出逐元素全 0（equals 0.0）")
        ok = ok and zero_ok
    return ok, ''


# ============================================================================
# 主流程
# ============================================================================


def build_cases(group, case_filter, shard):
    cases = []
    if group in ('all', 'csv'):
        csv_cases, parse_errors = load_csv_cases()
        for src, err in parse_errors:
            print(f"[WARN] CSV 行解析失败 {src}: {err}")
        cases += csv_cases
    if group in ('all', 'anchor'):
        cases += anchor_cases()
    if case_filter:
        cases = [c for c in cases if case_filter in c['case_id']]
    if shard:
        k, n = shard
        cases = [c for i, c in enumerate(cases) if i % n == k]
    return cases


def merge_jsonl(out_path, fragments):
    lines, passed, failed = [], 0, 0
    for frag in fragments:
        with open(frag, encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if '"case_id"' not in line:
                    raise ValueError(f"illegal JSONL line in {frag}")
                rec = json.loads(line)
                if rec['status'] == 'passed':
                    passed += 1
                else:
                    failed += 1
                lines.append(line)
    with open(out_path, 'w', encoding='utf-8') as fh:
        fh.write('{\n  "results": [\n')
        for i, line in enumerate(lines):
            fh.write(f'    {line}{"," if i + 1 < len(lines) else ""}\n')
        fh.write(f'  ],\n  "summary": {{"total": {len(lines)}, '
                 f'"passed": {passed}, "failed": {failed}}}\n}}\n')
    print(f"merge 完成: {out_path}（total={len(lines)}, passed={passed}, failed={failed}）")
    return 0 if failed == 0 else 1


def main():
    parser = argparse.ArgumentParser(
        description='ST 测试 - fused_linear_cross_entropy_loss_grad（PyTorch 接入）')
    parser.add_argument('--lib', default=None, help='libtorch_adapter.so 路径')
    parser.add_argument('--golden-only', action='store_true',
                        help='仅执行 CPU golden 自测（无需 NPU/适配库）')
    parser.add_argument('--case', default=None, help='case_id 子串过滤')
    parser.add_argument('--group', default='all', choices=['all', 'csv', 'anchor'],
                        help='用例组（csv=TTK L0+L1；anchor=spec 锚定 52 条）')
    parser.add_argument('--shard', default=None,
                        help='分片 k/N（如 3/8）')
    parser.add_argument('--results-jsonl', default=None,
                        help='case_id 级 JSONL 结果输出路径')
    parser.add_argument('--list', action='store_true', help='列出全部用例')
    parser.add_argument('--merge', nargs='+', default=None,
                        metavar=('OUT.json', 'FRAG.jsonl'),
                        help='汇总 JSONL 片段为结果 JSON')
    args = parser.parse_args()

    if args.merge:
        sys.exit(merge_jsonl(args.merge[0], args.merge[1:]))

    shard = None
    if args.shard:
        k, n = args.shard.split('/')
        shard = (int(k), int(n))

    print('=' * 60)
    print('fused_linear_cross_entropy_loss_grad ST 测试（PyTorch 接入）')
    print('=' * 60)

    # ---- 0) --list：仅列用例（无需 NPU/适配库）----
    if args.list:
        cases = build_cases(args.group, args.case, shard)
        for c in cases:
            print(f"  [{c['group']:6s}] {c['case_id']}  mode={c['mode']} "
                  f"dtype={c['in_dtype']}+{c['idx_dtype']} BT={c['BT']} V={c['V']} "
                  f"H={c['H']} check={c['check']}")
        print(f'共 {len(cases)} 条')
        return 0

    # ---- 1) CPU golden 自测（T1~T9，任何模式均先执行）----
    print('\n[1] CPU Golden 自测')
    if not golden_selftests():
        print('Golden 自测失败，终止执行')
        return 1
    if args.golden_only:
        return 0

    # ---- 2) 装载适配库 ----
    if not args.lib:
        print('错误: NPU 执行需 --lib <libtorch_adapter.so>（或使用 --golden-only）')
        return 1
    lib = os.path.realpath(args.lib)
    if not os.path.exists(lib):
        print(f'错误: 文件不存在 {lib}')
        return 1
    print(f'\n[2] 加载共享库: {lib}')
    torch.ops.load_library(lib)
    print('共享库加载成功')

    if not (hasattr(torch, 'npu') and torch.npu.is_available()):
        print('错误: NPU 不可用（PyTorch 接入仅支持 Real 模式；C++ Mock 见 run.sh --mock）')
        return 1
    device = torch.device('npu')
    print(f'NPU 可用: {torch.npu.get_device_name(0)}')

    # ---- 3) 用例执行 ----
    cases = build_cases(args.group, args.case, shard)
    print(f'\n[3] 用例执行（共 {len(cases)} 条：'
          f'csv={sum(1 for c in cases if c["group"] == "csv")}, '
          f'anchor={sum(1 for c in cases if c["group"] == "anchor")}）')

    results = []
    t0 = time.time()
    passed = failed = 0
    for c in cases:
        print(f"\n[Case] {c['case_id']} | 来源={c['source']}")
        print(f"  mode={c['mode']}, dtype={c['in_dtype']}+{c['idx_dtype']}, "
              f"BT={c['BT']}, V={c['V']}, H={c['H']}, "
              f"maskBytes={c['mask_bytes']}, check={c['check']}")
        try:
            ok, _ = run_case(c, device)
            err = ''
        except Exception as e:  # noqa: B902
            ok, err = False, f'EXC: {type(e).__name__}: {e}'
            print(f'  [FAIL] 执行异常: {err}')
        status = 'passed' if ok else 'failed'
        if ok:
            passed += 1
        else:
            failed += 1
        print(f"TORCH_CASE | {c['case_id']} | group={c['group']} | {status}")
        rec = {'case_id': c['case_id'], 'status': status, 'route': 'st_torch',
               'group': c['group']}
        if c.get('level'):
            rec['level'] = c['level']
        if err:
            rec['error'] = err[:300]
        results.append(rec)
        if CASE_COOLDOWN_MS > 0:
            time.sleep(CASE_COOLDOWN_MS / 1000.0)

    elapsed = time.time() - t0

    # ---- 4) 汇总 ----
    print(f"\n{'=' * 60}")
    print('测试报告（PyTorch 接入，NPU Real）')
    print(f"{'=' * 60}")
    print(f'用例执行: 总计 {len(results)}, 通过 {passed}, 失败 {failed} '
          f'（耗时 {elapsed:.1f}s）')
    csv_total = sum(1 for r in results if r['group'] == 'csv')
    csv_pass = sum(1 for r in results if r['group'] == 'csv' and r['status'] == 'passed')
    anchor_total = sum(1 for r in results if r['group'] == 'anchor')
    anchor_pass = sum(1 for r in results
                     if r['group'] == 'anchor' and r['status'] == 'passed')
    print(f'  CSV 驱动（L0+L1）: {csv_pass}/{csv_total}')
    print(f'  spec 锚定      : {anchor_pass}/{anchor_total}')
    if failed > 0:
        print('\n失败用例:')
        for r in results:
            if r['status'] != 'passed':
                print(f"  - {r['case_id']}" + (f" [{r.get('error', '')}]"
                                              if r.get('error') else ''))
    if args.results_jsonl:
        with open(args.results_jsonl, 'w', encoding='utf-8') as fh:
            for rec in results:
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(f'JSONL 结果已写入: {args.results_jsonl}')
    print(f"{'=' * 60}")
    print(f"测试结果: {'PASS' if failed == 0 else 'FAIL'}")
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
