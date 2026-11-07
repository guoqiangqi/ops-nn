#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""baseM/baseN tiling tuner for conv3d_backprop_filter_v2 (arch35).

Inject modes:
  env (default): source carries a getenv(TUNER_BASE_M/TUNER_BASE_N) hook in
                 InitBaseBlock -> build ONCE -> per-candidate only set env vars
                 when launching the case commands. No rebuild per candidate.
  source (legacy): patch constants into InitBaseBlock per candidate, rebuild
                 and deploy each time (slow, kept as fallback).

Result csv columns (per user request):
  baseM, baseN, totalCnt, coreStreamK, usedCoreNum, duration, valid_reps
"""
import argparse
import ast
import csv
import json
import os
import re
import select
import shutil
import statistics
import subprocess
import sys
import time

TUNER_BEGIN = "// [TUNER] baseM/baseN override BEGIN"
TUNER_END = "// [TUNER] baseM/baseN override END"
ENV_HOOK_MARK = 'getenv("TUNER_BASE_M")'


def ceil_div(a, b):
    return (a + b - 1) // b


def ceil_align(x, align):
    return (x + align - 1) // align * align


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class Tee(object):
    """Duplicate stdout to a log file (append, line buffered)."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8", buffering=1)
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()


def run_shell(cmd, cwd, timeout, check=True, env=None):
    """Run cmd, stream its output line by line (visible live + into tee'd log).

    Timeout is silence-based: killed only if NO output for `timeout` seconds,
    so long but progressing builds never get killed.
    """
    print("    $ %s   (cwd=%s)%s" % (cmd, cwd, "  [env: %s]" % env if env else ""))
    full_env = None
    if env:
        full_env = dict(os.environ)
        full_env.update(env)
    proc = subprocess.Popen(["bash", "-c", cmd], cwd=cwd, env=full_env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    fd = proc.stdout.fileno()
    pending = b""
    lines = []
    silence = 0
    start = time.time()
    while True:
        r, _, _ = select.select([fd], [], [], 5.0)
        if not r:
            silence += 5
            if silence >= timeout:
                proc.kill()
                proc.wait()
                print("    [TIMEOUT] no output for %ds (total %.0fs), killed" % (
                    silence, time.time() - start))
                if check:
                    raise RuntimeError("command timeout: %s" % cmd)
                return None
            continue
        silence = 0
        chunk = os.read(fd, 4096)
        if not chunk:
            break
        pending += chunk
        while b"\n" in pending:
            raw, pending = pending.split(b"\n", 1)
            txt = raw.decode("utf-8", "replace").rstrip()
            lines.append(txt)
            print("      | %s" % txt)
    if pending:
        txt = pending.decode("utf-8", "replace").rstrip()
        lines.append(txt)
        print("      | %s" % txt)
    rc = proc.wait()
    if rc != 0:
        print("    [FAILED rc=%d] see lines above" % rc)
        if check:
            raise RuntimeError("command failed (rc=%d): %s" % (rc, cmd))
        return "\n".join(lines)
    return "\n".join(lines)


# ---------------- case parsing ----------------
def extract_brackets(cell):
    if cell is None:
        return []
    txt = str(cell).strip().strip("'\"")
    try:
        val = ast.literal_eval(txt)
        return [list(t) for t in val] if isinstance(val, list) and val and isinstance(val[0], list) else [val]
    except Exception:
        groups = re.findall(r"\[[0-9,\s.\-eE]*\]", txt)
        return [ast.literal_eval(g) for g in groups]


def load_case(cfg):
    try:
        from openpyxl import load_workbook
    except ImportError:
        sys.exit("openpyxl is required: pip3 install openpyxl")

    wb = load_workbook(os.path.join(cfg["aclnn_root"], cfg["case_file"]), data_only=True)
    ws = wb[cfg["sheet_name"]] if cfg["sheet_name"] in wb.sheetnames else wb.worksheets[0]

    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    hdr_i = -1
    for i, r in enumerate(rows):
        cells = [str(c).strip() if c is not None else "" for c in r]
        if "case_name" in cells or "aclnn_name" in cells:
            hdr_i = i
            break
    if hdr_i < 0:
        sys.exit("header row (case_name/aclnn_name) not found in sheet")
    header = [str(c).strip() if c is not None else "" for c in rows[hdr_i]]
    col = {name: i for i, name in enumerate(header) if name}

    want = cfg.get("case_name", "").strip()
    data_row = None
    for r in rows[hdr_i + 1:]:
        if want and col.get("case_name") is not None and str(r[col["case_name"]]).strip() == want:
            data_row = r
            break
        if want and want in [str(c) for c in r if c is not None]:
            data_row = r
            break
    if data_row is None:
        nonempty = [r for r in rows[hdr_i + 1:] if any(c is not None for c in r)]
        if len(nonempty) == 1:
            data_row = nonempty[0]
        else:
            sys.exit("case row '%s' not found and sheet is ambiguous (%d rows)" % (want, len(nonempty)))

    def cellv(name):
        i = col.get(name)
        return data_row[i] if i is not None and i < len(data_row) else None

    shapes = extract_brackets(cellv("input_tensor_shape"))
    dtypes = extract_brackets(cellv("input_tensor_dtype"))
    if len(shapes) < 3:
        sys.exit("cannot parse 3 input tensor shapes from row")

    dy, fmap, filt = shapes[0], shapes[1], shapes[2]
    if len(filt) == 4:      # conv2d: (Co, Ci, kH, kW)
        cout, ci, kd, kh, kw = int(filt[0]), int(filt[1]), 1, int(filt[2]), int(filt[3])
        ho, wo = int(dy[2]), int(dy[3])
    elif len(filt) == 5:    # conv3d: (Co, Ci, kD, kH, kW)
        cout, ci, kd, kh, kw = int(filt[0]), int(filt[1]), int(filt[2]), int(filt[3]), int(filt[4])
        ho, wo = int(dy[3]), int(dy[4])
    else:
        sys.exit("unexpected filter shape %s" % filt)

    groups = 1
    for i in range(1, 16):
        if col.get("attr%d_name" % i) is None:
            continue
        name = str(cellv("attr%d_name" % i) or "").strip()
        raw = str(cellv("attr%d_value" % i) or "").strip()
        if name == "groups":
            try:
                groups = int(re.findall(r"-?\d+", raw)[-1])
            except Exception:
                groups = 1

    if int(filt[0]) != cout or int(filt[1]) != ci:
        print("[WARN] filter shape vs dy/fmap channel mismatch: %s" % filt)
    dtype_b = 2
    if dtypes and isinstance(dtypes[0], str):
        dtype_b = 4 if ("fp32" in dtypes[0] or "float32" in dtypes[0]) else 2
    # C 矩阵（y/filter 梯度）dtype 字节数：L0C 硬过滤用；cfg 显式指定优先，否则按 y_dtype 解析
    c_byte = int(cfg.get("c_dtype_bytes", 0) or 0)
    if c_byte <= 0:
        ydt = str(cellv("y_dtype") or "").strip().strip("'\"").lower()
        c_byte = 2 if "16" in ydt else 4  # fp16/bf16(含"16")=2B，fp32/默认=4B
    return dict(cout=cout, ci=ci, kd=kd, kh=kh, kw=kw, ho=ho, wo=wo,
                groups=groups, dtype_byte=dtype_b, c_dtype_byte=c_byte, hkwk=kh * kw)


def derive_space(case, cfg):
    bc = int(cfg.get("block_cube", 16))
    bbmax = int(cfg.get("basic_block_max", 256))
    if case["groups"] != 1:
        print("[WARN] groups=%d: using per-group channel estimate" % case["groups"])
    cin1g = ceil_div(case["ci"] // case["groups"], bc)
    cout1g = ceil_div(case["cout"] // case["groups"], bc)
    m_value = cout1g * bc
    n_value = case["hkwk"] * cin1g * bc
    k_value = case["ho"] * case["wo"]

    # ---- 穷举网格（不依赖经验，全覆盖）----
    # baseM: 16 ~ min(cout, m_grid_max) 步长 16（不得超过 cout）
    m_grid_max = int(cfg.get("m_grid_max", 320))
    m_hi = min(case["cout"], m_grid_max)
    if m_hi < bc:  # cout < 16 时兜底，至少保留最小分形档
        m_hi = bc
    m_cands = list(range(bc, m_hi + 1, bc))
    # baseN: hkwk*16 的倍数，从 hkwk*16 到 min(nValue, n_grid_max, L0B/(dtype_bytes*DB*16))
    #   上限来源（GetBaseK 反推）：baseK>=16 要求 L0B/(baseN*dtype*DB)>=16，
    #   fp16/bf16(2B) 下该公式 = 65536/(2*2*16) = 1024
    #   注：默认网格从 n_step 起步，天然排除子行档位（baseN < hkwk*16 实证死锁，见 README 四.2）
    n_step = case["hkwk"] * bc
    n_grid_max = int(cfg.get("n_grid_max", 1024))
    n_l0b = int(cfg.get("l0b_size", 65536)) // (case["dtype_byte"] * 2 * bc)  # DB_ON=2
    n_hi = min(n_value, n_grid_max, n_l0b)
    if n_hi < n_step:
        n_hi = n_step
    n_cands = list(range(n_step, n_hi + 1, n_step))
    if cfg.get("m_cands_override"):
        m_cands = [m for m in cfg["m_cands_override"] if m % bc == 0 and m <= m_hi]
    if cfg.get("n_cands_override"):
        n_cands = [n for n in cfg["n_cands_override"] if n % bc == 0 and n <= n_hi]

    # host 默认值镜像（真实 host 公式用 BASIC_BLOCK_SIZE_256，与穷举网格上限无关）
    if m_value > bbmax:
        host_m = ceil_align(m_value // ceil_div(m_value, bbmax), bc)
    else:
        host_m = ceil_align(m_value, bc)
    if n_value > bbmax:
        host_n = ceil_align(n_value // ceil_div(n_value, bbmax), n_step)
    else:
        host_n = ceil_align(n_value, n_step)

    # ---- 硬过滤：单 tile 的 C 必须整体装进 L0C，超限直接 NPUFail ----
    # baseM*baseN*c_dtype_bytes <= l0c_size（fp32 出口 + 256KB L0C: baseM*baseN <= 65536）
    l0c = int(cfg.get("l0c_size", 262144))
    c_byte = case.get("c_dtype_byte", 4)
    space = [(m, n) for m in m_cands for n in n_cands
             if m * n * c_byte <= l0c]
    return dict(m_value=m_value, n_value=n_value, k_value=k_value,
                m_cands=m_cands, n_cands=n_cands, space=space,
                host_default=(host_m, host_n))


def ref_metrics(bm, bn, sp, case, cfg):
    core_num = int(cfg.get("core_num", 20))
    bc = int(cfg.get("block_cube", 16))
    m_cnt = ceil_div(sp["m_value"], bm)  # singleCoreM = blockBaseM
    single_core_n = max(bn // (case["hkwk"] * bc), 1) * case["hkwk"] * bc  # UpdateSingleCoreInfo
    n_cnt = ceil_div(sp["n_value"], single_core_n)  # MultiCoreSplitMN uses singleCoreN
    total_cnt = m_cnt * n_cnt * case["kd"] * case["groups"]
    # DoStreamKTiling (stream_k_tiling.cpp:394-424):
    #   streamkCnt = totalCnt % core_num; coreStreamK = core_num / streamkCnt
    #   (0 when no tail wave or tail > half cores -> NO_STREAMK_CALC)
    streamk_cnt = total_cnt % core_num
    if streamk_cnt == 0 or streamk_cnt > (core_num >> 1):
        core_stream_k = 0
    else:
        core_stream_k = core_num // streamk_cnt
    # last-wave utilization as ordering prior
    if total_cnt % core_num == 0:
        util = 1.0
    elif total_cnt < core_num:
        util = min(total_cnt * (core_stream_k if core_stream_k > 0 else 1), core_num) / core_num
    else:
        tail = total_cnt % core_num
        util = min(tail * (core_stream_k if core_stream_k > 0 else 1), core_num) / core_num
    return dict(mCnt=m_cnt, nCnt=n_cnt, totalCnt=total_cnt,
                coreStreamK=core_stream_k, usedCoreNum=core_num, util=util)


# ---------------- inject: env mode ----------------
def apply_env_patch(cfg):
    """Ensure the getenv hook exists in InitBaseBlock. Idempotent."""
    path = os.path.join(cfg["repo_root"], cfg["patch_file"])
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    if ENV_HOOK_MARK in src:
        print("  [env-patch] hook already present, skip")
        return
    idx = src.find(cfg["patch_anchor"])
    if idx < 0:
        sys.exit("patch anchor not found in %s" % path)
    brace = src.find("{", idx + len(cfg["patch_anchor"]))
    block = ("\n    // [TUNER] env override: TUNER_BASE_M / TUNER_BASE_N force blockBaseM/blockBaseN\n"
             "    const char* tunerBaseM = getenv(\"TUNER_BASE_M\");\n"
             "    const char* tunerBaseN = getenv(\"TUNER_BASE_N\");\n"
             "    if (tunerBaseM != nullptr && tunerBaseN != nullptr && tunerBaseM[0] != '\\0' &&\n"
             "        tunerBaseN[0] != '\\0') {\n"
             "        blockTiling_.blockBaseM = static_cast<uint32_t>(atoi(tunerBaseM));\n"
             "        blockTiling_.blockBaseN = static_cast<uint32_t>(atoi(tunerBaseN));\n"
             "        if (blockTiling_.blockBaseM * blockTiling_.blockBaseN * DB_ON * C04_COUT_SIZE <=\n"
             "            platformInfo_.l0c_size) {\n"
             "            blockTiling_.dbL0C = DB_ON;\n"
             "        }\n"
             "        blockTiling_.blockBaseK = GetBaseK(blockTiling_.blockBaseM, blockTiling_.blockBaseN);\n"
             "        return;\n"
             "    }\n")
    src = src[:brace + 1] + block + src[brace + 1:]
    if "#include <cstdlib>" not in src:
        first_inc = src.find("#include")
        src = src[:first_inc] + "#include <cstdlib>\n" + src[first_inc:]
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print("  [env-patch] getenv hook inserted into %s" % cfg["patch_file"])


# ---------------- inject: source mode (legacy) ----------------
def strip_tuner(src):
    return re.sub(r"\n[ \t]*" + re.escape(TUNER_BEGIN) + r".*?" + re.escape(TUNER_END) + r"\n", "", src,
                  flags=re.S)


def apply_source_patch(cfg, bm, bn):
    path = os.path.join(cfg["repo_root"], cfg["patch_file"])
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    src = strip_tuner(src)
    idx = src.find(cfg["patch_anchor"])
    if idx < 0:
        sys.exit("patch anchor not found in %s" % path)
    brace = src.find("{", idx + len(cfg["patch_anchor"]))
    block = ("\n    %s\n"
             "    blockTiling_.blockBaseM = %dU;\n"
             "    blockTiling_.blockBaseN = %dU;\n"
             "    if (blockTiling_.blockBaseM * blockTiling_.blockBaseN * DB_ON * C04_COUT_SIZE <=\n"
             "        platformInfo_.l0c_size) {\n"
             "        blockTiling_.dbL0C = DB_ON;\n"
             "    }\n"
             "    blockTiling_.blockBaseK = GetBaseK(blockTiling_.blockBaseM, blockTiling_.blockBaseN);\n"
             "    return;\n    %s\n") % (TUNER_BEGIN, bm, bn, TUNER_END)
    src = src[:brace + 1] + block + src[brace + 1:]
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print("  [patch] baseM=%d baseN=%d -> %s" % (bm, bn, cfg["patch_file"]))


def restore_src(cfg):
    path = os.path.join(cfg["repo_root"], cfg["patch_file"])
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    cleaned = strip_tuner(src)
    if cleaned != src:
        with open(path, "w", encoding="utf-8") as f:
            f.write(cleaned)
        print("[restore] source cleaned: %s" % path)


def build_and_deploy(cfg):
    cmd = "source %s && cd %s && %s && cd %s && %s" % (
        cfg["cann_env_script"], cfg["repo_root"], cfg["build_cmd"],
        cfg["repo_root"], cfg["deploy_cmd"])
    run_shell(cmd, cfg["repo_root"], int(cfg.get("build_timeout_sec", cfg.get("timeout_sec", 3600))))


# ---------------- run & measure ----------------
def fmt_cmd(tpl, cfg):
    return tpl.format(op_name=cfg["op_name"], case_file=cfg["case_file"],
                      sheet_name=cfg["sheet_name"],
                      case_name=cfg.get("create_json_case_name", ""),
                      genetic=cfg.get("genetic", ""))


def clean_result_dir(cfg):
    """Sync barrier: wipe aclnn result dir so anything seen later is from THIS run."""
    cmd = cfg.get("clean_cmd", "rm -rf result/*")
    print("    [clean] %s   (cwd=%s)" % (cmd, cfg["aclnn_root"]))
    subprocess.run(["bash", "-c", cmd], cwd=cfg["aclnn_root"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def read_duration(cfg):
    path = os.path.join(cfg["aclnn_root"], cfg["result_csv"])
    if not os.path.exists(path):
        return None
    want = cfg.get("case_name", "")
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    field = cfg.get("duration_field", "duration")
    if field not in rows[0]:
        cands = [k for k in rows[0] if k and "duration" in k.strip().lower()]
        if not cands:
            return None
        field = cands[0]
    matched = [r for r in rows if want and want in str(r.values())]
    if not matched:
        matched = rows
    m = re.search(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", str(matched[-1].get(field, "")))
    return float(m.group()) if m else None


def evaluate(bm, bn, cfg, sp, case, done, progress=None):
    key = (bm, bn)
    reps_want = int(cfg.get("reps", 3))
    if key in done and done[key][1] >= reps_want:
        print("  [cache] %s = %s (%d reps)" % (key, done[key][0], done[key][1]))
        return done[key][0]
    head = "[%d/%d] " % progress if progress else ""
    best_s = ""
    cand = [(v[0], k) for k, v in done.items() if v[0] != float("inf")]
    if cand:
        bd, bk = min(cand)
        best_s = " | best %.6g @ %s" % (bd, bk)
    eta_s = ""
    t0 = cfg.get("_t0")
    if progress and t0:
        el = time.time() - t0
        eta_s = " | %.0fmin elapsed, ETA ~%.0fmin" % (el / 60.0, el / progress[0] * (progress[1] - progress[0]) / 60.0)
    print("== %sbaseM=%d baseN=%d%s%s" % (head, bm, bn, best_s, eta_s))
    ref = ref_metrics(bm, bn, sp, case, cfg)
    print("  ref: mCnt=%d nCnt=%d totalCnt=%d coreStreamK=%d usedCoreNum=%d util=%.2f" % (
        ref["mCnt"], ref["nCnt"], ref["totalCnt"], ref["coreStreamK"], ref["usedCoreNum"], ref["util"]))

    env_mode = cfg.get("inject_mode", "env") == "env"
    env = {"TUNER_BASE_M": str(bm), "TUNER_BASE_N": str(bn)} if env_mode else None
    run_to = int(cfg.get("run_timeout_sec", cfg.get("timeout_sec", 3600)))
    if not env_mode:
        apply_source_patch(cfg, bm, bn)
        build_and_deploy(cfg)
    durs = []
    csv_path = os.path.join(cfg["aclnn_root"], cfg["result_csv"])
    for tpl in cfg.get("per_candidate_cmds", []):
        # blocking: run_shell waits for process exit (proc.wait), fully synchronous
        run_shell(fmt_cmd(tpl, cfg), cfg["aclnn_root"], run_to, env=env, check=False)
    wait_s = int(cfg.get("csv_wait_sec", 60))
    for rep in range(reps_want):
        # sync barrier 1: wipe result dir so any file seen below MUST come from this rep
        clean_result_dir(cfg)
        for tpl in cfg.get("per_rep_cmds", []):
            # blocking: waits for the npu_off process tree to exit before continuing
            run_shell(fmt_cmd(tpl, cfg), cfg["aclnn_root"], run_to, env=env, check=False)
        d = None
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if os.path.exists(csv_path):
                time.sleep(2)  # let the writer finish the row, avoid partial read
                d = read_duration(cfg)
                break
            time.sleep(2)
        # sync barrier 2: wipe result dir after read; next rep starts from a clean slate
        clean_result_dir(cfg)
        if d is None:
            print("    [no-result] csv not produced within %ds -> measurement dropped" % wait_s)
        print("    rep%d duration=%s" % (rep, d))
        if d is not None:
            durs.append(d)
    result = statistics.median(durs) if durs else float("inf")
    if result == float("inf"):
        print("  [infeasible] no valid measurement for (%d, %d), recorded as inf" % (bm, bn))
    done[key] = (result, len(durs))
    append_log(cfg, bm, bn, result, ref, len(durs))
    return result


def append_log(cfg, bm, bn, dur, ref, n):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg.get("out_log", "tuning_result.csv"))
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["baseM", "baseN", "totalCnt", "coreStreamK", "usedCoreNum",
                        "duration", "valid_reps"])
        w.writerow([bm, bn, ref["totalCnt"], ref["coreStreamK"], ref["usedCoreNum"], dur, n])


def load_done(cfg):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg.get("out_log", "tuning_result.csv"))
    done = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    done[(int(row["baseM"]), int(row["baseN"]))] = (
                        float(row["duration"]), int(row.get("valid_reps") or 3))
                except Exception:
                    pass
    return done


# ---------------- search strategies ----------------
def order_space(space, sp, cfg):
    host = sp["host_default"]
    case = sp["case"]

    def score(p):
        ref = ref_metrics(p[0], p[1], sp, case, cfg)
        s = -ref["util"] * 100  # higher last-wave utilization first
        if p == host:
            s -= 5
        return s
    return sorted(space, key=score)


def grid_search(sp, cfg, case, done):
    best, best_d = None, float("inf")
    ordered = order_space(sp["space"], sp, cfg)
    total = len(ordered)
    for i, p in enumerate(ordered):
        d = evaluate(p[0], p[1], cfg, sp, case, done, progress=(i + 1, total))
        if d < best_d:
            best, best_d = p, d
    return best, best_d


def coord_descent(sp, cfg, case, done):
    m_cands, n_cands = sp["m_cands"], sp["n_cands"]
    host = sp["host_default"]
    best_m = host[0] if host[0] in m_cands else m_cands[-1]
    best_n = host[1] if host[1] in n_cands else n_cands[-1]
    best_d = evaluate(best_m, best_n, cfg, sp, case, done)
    for _ in range(2):
        for m in m_cands:
            d = evaluate(m, best_n, cfg, sp, case, done)
            if d < best_d:
                best_d, best_m = d, m
        for n in n_cands:
            d = evaluate(best_m, n, cfg, sp, case, done)
            if d < best_d:
                best_d, best_n = d, n
    return (best_m, best_n), best_d


def tpe_search(sp, cfg, case, done, trials):
    try:
        import optuna
    except ImportError:
        print("[WARN] optuna missing, fallback to grid")
        return grid_search(sp, cfg, case, done)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        bm = trial.suggest_categorical("baseM", sp["m_cands"])
        bn = trial.suggest_categorical("baseN", sp["n_cands"])
        if (bm, bn) not in sp["space"]:
            raise optuna.TrialPruned()
        return evaluate(bm, bn, cfg, sp, case, done)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.enqueue_trial({"baseM": sp["host_default"][0], "baseN": sp["host_default"][1]})
    study.optimize(objective, n_trials=trials)
    return (study.best_params["baseM"], study.best_params["baseN"]), study.best_value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuning_config.json"))
    ap.add_argument("--mode", choices=["auto", "grid", "coord", "tpe"], default=None)
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--inject", choices=["env", "source"], default=None)
    ap.add_argument("--skip-build", action="store_true",
                    help="env mode: skip the initial build+deploy (so with env hook already deployed)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg.get("log_file", "tune.log"))
    sys.stdout = Tee(log_path)
    print("\n" + "=" * 20 + " run %s: %s " % (time.strftime("%F %T"), " ".join(sys.argv[1:]) or "(default)")
          + "=" * 20)
    print("== log file: %s" % log_path)
    if args.mode:
        cfg["mode"] = args.mode
    if args.trials:
        cfg["trials"] = args.trials
    if args.reps:
        cfg["reps"] = args.reps
    if args.inject:
        cfg["inject_mode"] = args.inject
    if args.skip_build:
        cfg["skip_build"] = True
    for k in ("aclnn_root", "repo_root"):
        if not os.path.isdir(cfg[k]):
            sys.exit("config %s not a dir, edit %s first" % (k, args.config))

    case = load_case(cfg)
    sp = derive_space(case, cfg)
    sp["case"] = case
    print("== case: cout=%d ci=%d k=%dx%dx%d groups=%d ho*wo=%d dtype_byte=%d c_dtype_byte=%d" % (
        case["cout"], case["ci"], case["kd"], case["kh"], case["kw"], case["groups"],
        sp["k_value"], case["dtype_byte"], case["c_dtype_byte"]))
    print("== mValue=%d nValue=%d | baseM in %s | baseN in %s | combos=%d | host default=%s" % (
        sp["m_value"], sp["n_value"], sp["m_cands"], sp["n_cands"],
        len(sp["space"]), sp["host_default"]))
    hot = [p for p in sp["space"] if ref_metrics(p[0], p[1], sp, case, cfg)["util"] >= 0.999]
    if hot:
        print("== full-core divisible hotspots: %s" % hot)

    env_mode = cfg.get("inject_mode", "env") == "env"
    print("== inject mode: %s" % ("env (build once, set TUNER_BASE_M/N per candidate)" if env_mode
                                  else "source (patch+rebuild per candidate)"))
    if args.dry_run:
        print("== dry run: %d candidates, commands:" % len(sp["space"]))
        if env_mode:
            print("   step1: apply env hook -> %s" % cfg["patch_file"])
            if cfg.get("skip_build"):
                print("   step2: SKIPPED (--skip-build, so with env hook assumed already deployed)")
            else:
                print("   step2: source %s && cd %s && %s && cd %s && %s   (ONCE)" % (
                    cfg["cann_env_script"], cfg["repo_root"], cfg["build_cmd"], cfg["repo_root"], cfg["deploy_cmd"]))
            for tpl in cfg.get("per_candidate_cmds", []) + cfg.get("per_rep_cmds", []):
                print("   step3: TUNER_BASE_M=<bm> TUNER_BASE_N=<bn> %s   (cwd=%s)" % (
                    fmt_cmd(tpl, cfg), cfg["aclnn_root"]))
        else:
            print("   per candidate: patch constants -> source %s && build && deploy -> run" %
                  cfg["cann_env_script"])
            for tpl in cfg.get("per_candidate_cmds", []) + cfg.get("per_rep_cmds", []):
                print("   run  : %s   (cwd=%s)" % (fmt_cmd(tpl, cfg), cfg["aclnn_root"]))
        print("   read : %s (field=%s)" % (os.path.join(cfg["aclnn_root"], cfg["result_csv"]), cfg["duration_field"]))
        print("   csv  : baseM, baseN, totalCnt, coreStreamK, usedCoreNum, duration, valid_reps")
        return

    if env_mode:
        apply_env_patch(cfg)
        if cfg.get("skip_build"):
            print("[skip-build] 跳过 build+deploy：假设已部署带 env 钩子的 so，"
                  "首轮组合请用 plog 'api tiling' 核对 baseM/baseN 生效")
        else:
            build_and_deploy(cfg)
            print("[note] verify on device via plog: 'api tiling: ... baseM: <bm> baseN: <bn>'")
    run_shell(fmt_cmd(cfg["create_json_cmd"], cfg), cfg["aclnn_root"], int(cfg.get("timeout_sec", 3600)))

    done = load_done(cfg)
    mode = cfg.get("mode", "auto")
    if mode == "auto":
        mode = "grid" if len(sp["space"]) <= int(cfg.get("max_grid", 64)) else "tpe"
    print("== search mode: %s (reps=%d, already measured=%d)" % (mode, cfg.get("reps", 3), len(done)))
    cfg["_t0"] = time.time()

    try:
        if mode == "grid":
            best, best_d = grid_search(sp, cfg, case, done)
        elif mode == "coord":
            best, best_d = coord_descent(sp, cfg, case, done)
        else:
            best, best_d = tpe_search(sp, cfg, case, done, int(cfg.get("trials", 30)))
    finally:
        if not env_mode:
            restore_src(cfg)
            if cfg.get("restore_deploy", True):
                print("[restore] rebuilding original host so ...")
                build_and_deploy(cfg)

    if best and best_d < float("inf"):
        ref = ref_metrics(best[0], best[1], sp, case, cfg)
        print("\n== OPTIMAL baseM=%d baseN=%d duration=%.6g" % (best[0], best[1], best_d))
        print("== ref: totalCnt=%d coreStreamK=%d usedCoreNum=%d util=%.2f" % (
            ref["totalCnt"], ref["coreStreamK"], ref["usedCoreNum"], ref["util"]))
    else:
        print("\n== no valid measurement; check run commands / result csv")
    print("== details in %s" % cfg.get("out_log", "tuning_result.csv"))
    print("== full log  in %s" % log_path)


if __name__ == "__main__":
    main()
