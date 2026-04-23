# 远程真卡直调验证全流程

通过 cloudflared 隧道在远程 Ascend 950 设备上做算子 aclnn 直调精度验证的完整流程、前置文件清单和避坑速查。

---

## 一、前置要求

### 1.1 本地需要的文件

```
<workspace>/
├── ops-nn_410/                              # 算子仓库（或其他 ops-* repo）
│   └── norm/<op_name>/
│       ├── op_host/                          # tiling + infershape
│       ├── op_kernel/                        # kernel 实现
│       ├── CMakeLists.txt
│       └── examples/
│           ├── ttk_test/<op>.csv             # 测试用例定义（shape/dtype/attr）
│           └── cannsim_test/
│               ├── cannsim_runner.cpp        # 可复用的 aclnn 直调 runner
│               ├── generate_cases.py         # 用例生成器（建议改成 CSV 驱动）
│               └── cases/                    # 每个 case 一个目录
│                   └── <case_name>/
│                       ├── test_meta.txt     # rows/head_num/head_dim/dst_type/...
│                       ├── input_x_fp32.bin  # fp32 源数据
│                       ├── input_gamma_fp32.bin
│                       └── [input_smooth_scale_fp32.bin]  # 可选
├── ascendc-agent/output/<op_name>/
│   └── golden_*.py                           # 精度对比脚本
└── 调度入口工具
```

### 1.2 远端需要的环境

| 资源 | 位置 | 说明 |
|---|---|---|
| tunnel URL + token | `.claude/skills/ascendc-remote-exec/remote-exec.json` | cloudflared HTTP 中继 |
| 宿主机 CANN | `/home/zhulei/ascend-toolkit/latest` | 算子编译 |
| NPU 驱动 | `/usr/local/Ascend/driver` | 真卡访问 |
| NPU 容器 | `docker exec chendunyang` | 容器内有 `/dev/davinci*` 访问 |
| 用户 home | `/home/chendunyang/` | 宿主机↔容器共享，存二进制+数据 |
| 用户可写 CANN vendor | `~/ascend/vendors/<vendor>/` | 算子包安装目标 |

### 1.3 `cannsim_runner.cpp` 的关键约定

必须读取 `test_meta.txt` 里的：
```
rows, cols, head_num, head_dim, dst_type, input_dtype, gamma_dtype,
quant_alg, use_smooth_scale, round_mode
```

从 `input_*_fp32.bin` 读 fp32 源数据 → 转 DX → aclnn direct call → 写 `output_y.bin` / `output_mxscale.bin`。

---

## 二、远程执行隧道协议

### 2.1 配置信息（从 remote-exec.json 读）

```
TUNNEL_URL  = https://sixiang.de5.net
TOKEN       = ascend950-dev
CONTAINER   = chendunyang
CANN_REMOTE = /home/zhulei/ascend-toolkit/latest
```

### 2.2 三个 API 端点

```bash
# 执行命令
curl -m 60 -X POST "$TUNNEL/exec" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"cmd":"<command>","docker":false,"env":false,"timeout":30}'

# 上传文件（base64 编码的 JSON body）
curl -m 60 -X POST "$TUNNEL/upload" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  --data-binary @/tmp/payload.json   # {"remote_path":"...", "content_base64":"..."}

# 下载文件
curl -m 60 -X POST "$TUNNEL/download" \
  -H "Authorization: Bearer $TOKEN" \
  -d '{"remote_path":"..."}' | python3 -c \
    "import json,base64,sys; d=json.load(sys.stdin); open('local','wb').write(base64.b64decode(d['content_base64']))"
```

### 2.3 三个关键约束

| 约束 | 原因 | 对策 |
|---|---|---|
| **cloudflared HTTP 超时 ~100s** | Cloudflare free plan 限制 | 长任务（build、run all）**必须后台化** + 轮询；curl `-m` 不能超过 100 |
| **curl -d 参数最大 ~1MB** | shell `ARG_MAX` | 大 payload 用 `python3` 构造 JSON 文件 + `--data-binary @/tmp/payload.json` |
| **单文件 /upload 上限 ~1-2MB** | 隧道链路 & memory | > 1MB 的文件 `split -b 800000`，多次 upload 后 `cat` 合并 |

---

## 三、完整工作流（分 6 阶段）

### 阶段 0：健康检查

```bash
curl -s -m 15 "$TUNNEL/health"   # 期望 {"status":"ok"}
curl -s -m 30 -X POST "$TUNNEL/exec" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"cmd":"uname -m; ls $CANN_REMOTE; docker ps --format \"{{.Names}}\" | grep chendunyang"}'
```

确认：远端架构（x86_64）、CANN 就位、容器存在。

### 阶段 1：打包 + 上传 ops 源码

**本地精简打包**（只留目标 op + 编译必需的 common/cmake/norm 等）：
```bash
cd <workspace>
tar --exclude='ops-nn_410/build*' \
    --exclude='ops-nn_410/.git' \
    --exclude='ops-nn_410/kernel_meta*' \
    --exclude='ops-nn_410/<unused_subdirs>' \
    -czf /tmp/ops_slim.tar.gz ops-nn_410/
# 如果 > 1MB：
split -b 800000 /tmp/ops_slim.tar.gz /tmp/chunk_
```

**多 chunk 上传 + 远端合并**：
```bash
for ch in aa ab ac ad ae; do
    python3 -c "import base64,json; \
      b=base64.b64encode(open('/tmp/chunk_$ch','rb').read()).decode(); \
      json.dump({'remote_path':'/tmp/chunk_$ch','content_base64':b}, open('/tmp/up.json','w'))"
    curl -s -m 120 -X POST "$TUNNEL/upload" -H "$AUTH" -H "Content-Type: application/json" \
        --data-binary @/tmp/up.json
done
curl -s -m 30 -X POST "$TUNNEL/exec" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"cmd":"cd /tmp && cat chunk_aa chunk_ab chunk_ac chunk_ad chunk_ae > ops_slim.tar.gz && md5sum ops_slim.tar.gz && tar -xzf ops_slim.tar.gz"}'
# 验证 md5 与本地一致
```

**常见缺失补丁**（ops-nn_410 cmake 会引用其他模块的 common）：
```bash
# 如果 build 报 "matmul/common/cmct: No such file"：
tar -czf /tmp/matmul_common.tar.gz ops-nn_410/matmul/common
# 上传解压
# 同理 conv/common/op_kernel、pooling/pool_3d_common/op_kernel
```

### 阶段 2：远端 build + 关键 patch

**这一步有 4 个已知坑，按顺序处理：**

#### 坑 1：`dos2unix` 缺失

`install_deps.sh` 会检查 `dos2unix`，远端可能没装。用 stub 绕过：
```bash
mkdir -p /tmp/stub_bin
echo '#!/bin/bash' > /tmp/stub_bin/dos2unix
echo 'exit 0' >> /tmp/stub_bin/dos2unix
chmod +x /tmp/stub_bin/dos2unix
export PATH=/tmp/stub_bin:$PATH
```

#### 坑 2：`.bashrc` 自动 docker exec

如果远端 user 的 `.bashrc` 里有 "尝试进入容器" 的 hook（TTY 相关），**不能用 `bash -lc`**。必须用 `bash -c`（非 login shell）+ `. set_env.sh` 手动 source（不能用 `source` 在 `sh` 里）。

#### 坑 3：`cannsim dist-info` 权限拒绝

`build.sh` 会跑 `es_nn/es_math` whl 生成步骤，踩 `/home/zhulei/cann-9.0.0/python/site-packages/cannsim-0.1.0.dist-info` 的 root 权限。**patch 掉 `common/stub/op_graph/CMakeLists.txt`**：
```bash
sed -i 's/add_es_library_and_whl(/add_es_library(/g' \
    /tmp/ops-nn_410/common/stub/op_graph/CMakeLists.txt
# 把 _whl 版本换成无 whl 的版本
```

#### 坑 4：cloudflared 100s 超时

`build` 要跑 3-5 分钟，不能用同步 curl 等。**后台化 + 轮询**：
```bash
# 启动
curl -s -m 15 -X POST "$TUNNEL/exec" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"cmd":"rm -rf /tmp/ops-nn_410/build /tmp/ops-nn_410/build_out /tmp/build.log /tmp/build.done && cd /tmp/ops-nn_410 && setsid bash -c \"export PATH=/tmp/stub_bin:\\$PATH; . /home/zhulei/ascend-toolkit/set_env.sh; bash build.sh --ops=<op_name> --pkg --soc=ascend950 -j16 > /tmp/build.log 2>&1; echo DONE=\\$? > /tmp/build.done\" </dev/null >/dev/null 2>&1 & echo launched"}'

# 轮询（可以用 ScheduleWakeup 或定时再查）
curl -s -m 15 -X POST "$TUNNEL/exec" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"cmd":"cat /tmp/build.done 2>&1; ls /tmp/ops-nn_410/build_out/*.run 2>&1; tail -3 /tmp/build.log"}'
# 看到 DONE=0 + .run 文件生成 = 成功
```

### 阶段 3：安装算子包

远端 user 对 `/home/zhulei/cann` **无写权限**，必须装到用户 home：

```bash
curl -s -m 90 -X POST "$TUNNEL/exec" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"cmd":"chmod -R u+w /home/chendunyang/ascend/vendors/custom_nn 2>/dev/null; rm -rf /home/chendunyang/ascend/vendors/custom_nn && /tmp/ops-nn_410/build_out/cann-ops-*-custom_linux-x86_64.run --quiet --install-path=/home/chendunyang/ascend 2>&1 | tail -3","timeout":60}'
```

**关键约束**：`--install-path=/home/chendunyang/ascend` 是用户可写目录，不要试图装到 `$CANN_REMOTE`。

验证安装成功：`/home/chendunyang/ascend/vendors/custom_nn/op_impl/ai_core/tbe/kernel/ascend950/<op>/` 下应有 `.o` 和 `.json` 文件。

### 阶段 4：上传 runner + 测试用例 + 远端编译

```bash
# 本地打包
cd <ops>/examples/cannsim_test
tar -czf /tmp/runner_cases.tar.gz cannsim_runner.cpp cases_csv/

# 上传 → 解压到宿主机 /tmp/rdmq_run/
curl -s -m 60 -X POST "$TUNNEL/upload" ...

# 宿主机编译 runner（依赖 CANN header + 用户 vendor lib）
cat > /tmp/compile_runner.sh <<'SH'
set -e
CANN=/home/zhulei/ascend-toolkit/latest
USER_VENDOR=/home/chendunyang/ascend/vendors/custom_nn
cd /tmp/rdmq_run
g++ -std=c++17 -O2 cannsim_runner.cpp \
    -I$CANN/include -I$USER_VENDOR/op_api/include \
    -L$CANN/lib64 -L$CANN/x86_64-linux/lib64 \
    -L$USER_VENDOR/op_api/lib -L$USER_VENDOR/op_proto/lib/linux/x86_64 \
    -Wl,-rpath,$CANN/lib64:$CANN/x86_64-linux/lib64:$USER_VENDOR/op_api/lib:$USER_VENDOR/op_proto/lib/linux/x86_64 \
    -Wl,--enable-new-dtags -Wl,--allow-shlib-undefined \
    -lascendcl -lnnopbase -lopapi -lcust_opapi -lcust_opsproto_rt2.0 \
    -o rdmq_runner
readelf -d rdmq_runner | grep -E "NEEDED|RUNPATH"  # 验证 5 个库 + 6 个 RUNPATH
SH
# 上传 compile_runner.sh 并执行
```

**关键链接选项**（三个缺一不可）：
- `-lcust_opsproto_rt2.0` 链接算子 proto
- `-Wl,--enable-new-dtags` 用 RUNPATH 而非 RPATH（让 LD_LIBRARY_PATH 生效）
- `-Wl,--allow-shlib-undefined` 放宽未定义符号检查

**移动到容器可见位置**：

因为**宿主机 `/tmp` 容器看不到**，但 `/home/chendunyang` 宿主机↔容器**共享**，所以：
```bash
cp -r /tmp/rdmq_run $HOME/rdmq_run
# 容器内可访问 /home/chendunyang/rdmq_run
```

### 阶段 5：容器内批量跑用例

**`run_in_container.sh` 模板**：
```bash
#!/bin/bash
CANN=/home/zhulei/ascend-toolkit/latest
USER_VENDOR=/home/chendunyang/ascend/vendors/custom_nn
RUN_DIR=/home/chendunyang/rdmq_run

. $CANN/set_env.sh 2>/dev/null
export ASCEND_HOME_PATH=$CANN
export ASCEND_OPP_PATH=$CANN/opp
export ASCEND_AICPU_PATH=$CANN
export ASCEND_CUSTOM_OPP_PATH=$USER_VENDOR
export LD_LIBRARY_PATH=$CANN/lib64:$CANN/x86_64-linux/lib64:$USER_VENDOR/op_api/lib:$USER_VENDOR/op_proto/lib/linux/x86_64:$USER_VENDOR/op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64:$LD_LIBRARY_PATH

SUMMARY=$RUN_DIR/results/run_summary.txt
mkdir -p $RUN_DIR/results
: > $SUMMARY
for case_dir in $RUN_DIR/cases_csv/*/; do
    name=$(basename $case_dir)
    cd $case_dir
    rm -f output_y.bin output_mxscale.bin run.log
    $RUN_DIR/rdmq_runner "$(pwd)" > run.log 2>&1
    rc=$?
    if [ -f output_y.bin ]; then
        ysz=$(stat -c %s output_y.bin)
        mxsz=$(stat -c %s output_mxscale.bin 2>/dev/null || echo 0)
        nz=$(python3 -c "import numpy as np; print(np.count_nonzero(np.fromfile('output_y.bin', dtype=np.uint8)))")
        echo "$name RC=$rc Y=$ysz MX=$mxsz NZ=$nz" | tee -a $SUMMARY
    else
        echo "$name RC=$rc NO_OUTPUT" | tee -a $SUMMARY
    fi
done
echo DONE=$?
```

启动（**同样后台化**，跑 17 case 可能几十秒到几分钟）：
```bash
curl -s -m 30 -X POST "$TUNNEL/exec" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"cmd":"docker exec chendunyang bash -c \"nohup bash /home/chendunyang/rdmq_run/run_in_container.sh > /home/chendunyang/rdmq_run/run_all.log 2>&1 & disown; echo started\""}'
```

### 阶段 6：回传输出 + 本地 golden 对比

```bash
# 远端打包 output
curl -s -m 20 -X POST "$TUNNEL/exec" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"cmd":"cd /home/chendunyang/rdmq_run/cases_csv && tar -czf /tmp/outputs.tar.gz */output_*.bin */run.log"}'

# 下载
curl -s -m 60 -X POST "$TUNNEL/download" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"remote_path":"/tmp/outputs.tar.gz"}' | python3 -c \
    "import json,base64,sys; d=json.load(sys.stdin); open('/tmp/outputs.tar.gz','wb').write(base64.b64decode(d['content_base64']))"

# 本地解压到 cases_csv 并跑 golden
cd <local_cases_dir>
tar -xzf /tmp/outputs.tar.gz
for cd in cases_csv/*/; do
    python3 <golden_script.py> --bin-dir $cd > $cd/golden.log 2>&1
    # 解析 precision_result.json 生成汇总表
done
```

---

## 四、已知坑汇总速查表

| 坑 | 症状 | 解决 |
|---|---|---|
| `source` not found | `sh` 不认识 `source` | 用 `.` 替代；或 `bash -c` 而非 `sh -c` |
| `bash -lc` 进容器 | `.bashrc` 有 TTY hook | 用 `bash -c` + 手动 source |
| `dos2unix` missing | `install_deps.sh` 报错 | stub 脚本覆盖 PATH |
| cannsim whl permission | `build.sh` 踩 root 目录 | patch `common/stub/op_graph/CMakeLists.txt` 把 `add_es_library_and_whl` 换成 `add_es_library` |
| `curl: Argument list too long` | base64 超 1MB | 用 `--data-binary @file.json` |
| Cloudflare 524 / 502 | 请求 > 100s | 后台化 `setsid bash -c "... > log 2>&1 &"` + 轮询 `build.done` |
| aarch64 `.run` 装到 x86_64 | 架构不匹配 | 远端编译，不要本地编译 `.run` 上传 |
| 安装权限拒绝 | 写 `/home/zhulei/cann` | `--install-path=$HOME/ascend` |
| `Platform info maxUbSize==0` | 某些 soc 变体（957c）`PlatformAscendC` 返回 0 | tiling 里 `if (maxUbSize==0) maxUbSize = 192*1024` fallback |
| `ASCEND_CUSTOM_OPP_PATH` 双路径 | 始终加载旧 kernel | 只设 `$HOME/ascend/vendors/<vendor>`，单路径 |
| 容器内 `/tmp` 与宿主机隔离 | 编译产物传不到容器 | 放在 `$HOME/` 下走宿主机↔容器共享 mount |
| `ERROR: 561002 do tiling failed, no valid template` | tiling `IsCapable()` 因 `maxUb=0` 返回 false | 上面 Platform 的 fallback |
| `retCode=0x31 vector core exception` | kernel 向量指令 base 非 32B 对齐，或 UB 越界 | 改 `yStride` 到对齐值；扩 `normOutBuf` 至 `(headNum-1)*numColAlign + nloops*VL` |
| `DataCopyPad` UB→GM `blockLen` 非 32B 倍数 | kernel crash | 改用 scalar `SetValue` compact（`ReinterpretCast<uint16_t/uint32_t>` 避开 bisheng b16 cast 限制） |

---

## 五、端到端最短命令序列（回归测试用）

```bash
# 1. 本地源码改 → 打包 3 个文件的 patch
tar -czf /tmp/patch.tar.gz <changed_files>

# 2. 上传 patch
python3 -c "import base64,json; b=base64.b64encode(open('/tmp/patch.tar.gz','rb').read()).decode(); json.dump({'remote_path':'/tmp/patch.tar.gz','content_base64':b}, open('/tmp/up.json','w'))"
curl -s -m 30 -X POST "$TUNNEL/upload" -H "$AUTH" -H "Content-Type: application/json" --data-binary @/tmp/up.json

# 3. 远端解压 → 后台 build
curl -s -m 15 -X POST "$TUNNEL/exec" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"cmd":"cd /tmp && tar -xzf patch.tar.gz && rm -rf /tmp/ops-nn_410/build /tmp/ops-nn_410/build_out /tmp/build.log /tmp/build.done && cd /tmp/ops-nn_410 && setsid bash -c \"export PATH=/tmp/stub_bin:\\$PATH; . /home/zhulei/ascend-toolkit/set_env.sh; bash build.sh --ops=<op> --pkg --soc=ascend950 -j16 > /tmp/build.log 2>&1; echo DONE=\\$? > /tmp/build.done\" </dev/null >/dev/null 2>&1 & echo launched"}'

# 4. 等 ~3-5 分钟，轮询 /tmp/build.done

# 5. 安装 + 后台重跑 17 case
curl -s -m 90 -X POST "$TUNNEL/exec" -H "$AUTH" -H "Content-Type: application/json" \
  -d '{"cmd":"chmod -R u+w /home/chendunyang/ascend/vendors/custom_nn 2>/dev/null; rm -rf /home/chendunyang/ascend/vendors/custom_nn && /tmp/ops-nn_410/build_out/*.run --quiet --install-path=/home/chendunyang/ascend 2>&1 | tail -3 && docker exec chendunyang bash -c \"rm -rf /home/chendunyang/rdmq_run/results; mkdir -p /home/chendunyang/rdmq_run/results; nohup bash /home/chendunyang/rdmq_run/run_in_container.sh > /home/chendunyang/rdmq_run/run_all.log 2>&1 & disown; echo launched\""}'

# 6. 等 ~30s-1min，轮询 run_summary.txt

# 7. 下载 outputs + 跑 golden
```

---

## 六、核心设计理念

**"隔离远端复杂度，把所有耗时操作背景化"**

- build、run_all 都用 `setsid + nohup + 输出文件`
- 主流程只做状态查询
- 单次轮询调用 < 30 秒，完美避开 cloudflared 的 100s HTTP 上限
- 每一步的产出（`.run` 包、`run_summary.txt`、`output_*.bin`）都是可校验的稳定状态点，便于故障恢复
