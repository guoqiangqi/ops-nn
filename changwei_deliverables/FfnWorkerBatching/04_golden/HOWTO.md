# FfnWorkerBatching 测试指导

> **为什么驱动与跑批脚本放在本目录(而非算子工程 `tests/assets/`)**:`tests/assets/` 是给 TTK
> plugin/golden 用的,而**本算子 TTK 喂不了**(唯一输入 schedule_context 内部存设备地址,
> 属二级指针)。这里的 golden + 驱动 + 5 个 `run_*.py` 是本算子**唯一**的验证与复现路径,
> 且 `run_*.py` 按相对路径 import 同目录的 `golden/`,三者不可分离,故整套随 04_golden 交付。

本算子**不能用 TTK 验证**（原因见 `GOLDEN_REF.md` 一节），所有验证走本目录 `harness/` 下的驱动 +
`golden/ffn_worker_batching_golden.py`。本文给出各通路的完整可复现命令与场景覆盖方法。

以下命令**全部实测通过**（Ascend950，CANN 9.1.0）。

---

## 0. 前置：出包 + 装包

算子在 `ops-transformer` 仓，CANN 内置包**未给它注册 ascend950**（直接跑会报
`161001` + `SoC version ascend950 verification failed`），必须自行出包安装。

```bash
cd <ops-transformer>
bash build.sh --pkg --soc=ascend950 --ops=ffn_worker_batching
bash build_out/cann-ops-transformer-custom_linux-x86_64.run --quiet
```

### ⚠️ 出包会卡在三个 gitcode 依赖（网络慢时每个几分钟到卡死）

| 依赖 | 绕过方法 |
|---|---|
| `ops-tensor` | `ln -s <ops-transformer>/third_party/ops-tensor <ops-transformer>/../ops-tensor`——cmake 第一分支查同级目录，命中即跳过下载（prepare 阶段不传 `CANN_3RD_LIB_PATH`，所以 third_party 那个分支命中不了） |
| `opbase` | 已在 `third_party/`，自动命中 |
| `asc-devkit` | 是 `ops-tensor` 的 submodule：<br>`git -C third_party/ops-tensor config submodule.include/tensor_api.url <本地 asc-devkit>`<br>`git -C third_party/ops-tensor -c protocol.file.allow=always submodule update --init include/tensor_api` |

装完检查：

```bash
cat $CANN/opp/vendors/config.ini     # 应含 custom_transformer
ls  $CANN/opp/vendors/custom_transformer/op_impl/ai_core/tbe/kernel/ascend950/ffn_worker_batching_apt/
```

### 环境变量（两条通路都要）

```bash
export CANN=/home/developer/Ascend/cann-9.1.0
export V=$CANN/opp/vendors/custom_transformer
export LD_LIBRARY_PATH=$CANN/lib64:$V/op_api/lib:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
```
`/usr/local/Ascend/driver/lib64/driver` 不加会报 `libascend_hal.so: cannot open shared object file`。

---

## 1. aclnn 通路

```bash
g++ harness/test_aclnn_ffn_worker_batching.cpp -std=c++17 \
    -I $CANN/x86_64-linux/include -I $V/op_api/include \
    -L $CANN/lib64 -L $V/op_api/lib -Wl,-rpath,$CANN/lib64:$V/op_api/lib \
    -lcust_opapi -lnnopbase -lascendcl -o test_aclnn_ffn
./test_aclnn_ffn
```

**实测输出**（默认参数 A=1 / BS=8 / K=9 / H=4096 / expert_num=8 / token_dtype=0 / need_schedule=0）：

```
actual_token_num = 72.
group_list[0] = [expert_id=0, token_num=9]
...
group_list[7] = [expert_id=7, token_num=9]
```

与 golden 一致（72 = 1×8×9，8 专家各 9 个）。

---

## 2. GE 图（geir）通路

```bash
g++ harness/test_geir_ffn_worker_batching.cpp -std=c++17 \
    -I $CANN/include/graph -I $CANN/include/ge -I $CANN/include -I $CANN/include/external \
    -I $CANN/x86_64-linux/include -I $CANN/opp/built-in/op_proto/inc \
    -I $CANN/opp/built-in/op_graph/inc -I $V/op_proto/inc \
    -L $CANN/lib64 -lgraph -lge_runner -lgraph_base -lge_compiler -lascendcl -o test_geir_ffn
./test_geir_ffn 0
```

**实测输出**（A=16 / BS=8 / K=9 / H=4096 / expert_num=8 / token_dtype=2 / need_schedule=1，RECV 路径）：

```
Session run ir compute graph success
output0 y(int8)           first 8: 1 1 1 1 1 1 1 1   checksum=4718592   (=1152×4096,字节原样搬运)
output1 group_list(int64) first 8: 0 144 1 144 2 144 3 144   (8 专家各 144)
output7 actual_token_num  1152                                (=16×8×9)
```

全量数据落在 `./tc_ge_irrun_test_0008_npu_output_<i>.bin`，供离线与 golden 对拍。

### 🔑 关键：必须设 `ge.jit_compile=0`

驱动的 `graph_options` 里已设。不设的话 GE 会在图编译期 JIT 重编 TBE impl，本环境重编失败，
报 `Pre-compile op[ffn_worker_batching] failed`，**把真正的 tiling/kernel 错误全挡住**。
关掉后直接用 vendor 里编好的 ascend950 binary。

---

## 3. golden 与对拍

```python
from golden.ffn_worker_batching_golden import golden, compare

out = golden(token_info, token_data,
             session_num=A, micro_batch_num=M, micro_batch_size=BS,
             selected_expert_num=K, expert_num=E, hidden_size=H,
             token_dtype=0, need_schedule=0)          # device="cuda" 即三方(竞品)腿
ok, detail = compare(npu_outputs, out)                # 逐输出 torch.equal,无容差
```

判据：**二进制一致**（`rtol=atol=0`，metric=bitwise_equal）。本算子非计算类，输出全是整数索引
或原样字节搬运，无浮点算术误差，不存在容差空间。

自检：`python3 golden/ffn_worker_batching_golden.py`（覆盖正常路径 + 全 mask 边界）。

---

## 4. 场景覆盖怎么配

两个驱动的参数都在 `main()` 顶部集中，改完重编即可。覆盖矩阵按下表配，
**每一维都要打到边界**（kernel 泛化不追 1000 例规模，但边界必须全覆盖）：

| 维度 | 取值 | 打什么 |
|---|---|---|
| `token_dtype` | 0 / 1 / 2 | fp16 / bf16 / int8+dynamic_scale 三 profile |
| `need_schedule` | 0 / 1 | NORM(TilingKey=100) / RECV(101) 两条路径 |
| `expert_num` | 8 / 1024 / 1025 / 8192 | 1024 是 `GROUP_LIST_UB_CAPACITY` 分界，>1024 触发 `FlushOut` 分批搬出；8192 是 tiling 上界 |
| `K`(topK+1) | 1 / 9 / 64 | 64 是 `MAX_K_NUM` 上界 |
| `A`(session_num) | 1 / 16 / 1024 | 1024 是 `MAX_SESSION_NUM` 上界 |
| `H` | 128 / 4096 / 大值 | 原用例盲区在 H≤128，需补到 4096+ |
| `BS` | 1 / 8 / 大值 | 单核 / 多核切分 |
| `--mask N` | 0 / 36 / -1 | 前 N 个 token 的 `expert_id` 置无效大值（-1=全部）→ 有效 token 被剔除，`actual_token_num` 相应减少 |
| `--flag` | 1 / 0 | 块就绪标志。**只有 RECV 的 scan 读它**，且要等 A 块全 `flag==1` 才继续；NORM 不看 |

6 条主路径（3 dtype × 2 need_schedule）**每条都要有**。

### ⚠️ mask 不是用 flag 表达的

被 mask 的 token 是**把 `expert_id` 置成大值**（内核判据 `expert_id >= expertStart_ = 1000000`，
见 `op_kernel/ffn_wb_sort_base.h:49` 与各 sort 的 `CompareScalar(-eid, -expertStart_, GT)`；
文档口径见 `docs/aclnnFfnWorkerBatching.md`「被 mask 的 token 初始化为大值」，
`03_spec.yaml` 的 `k_zero` 用例也是这么写的）。

`token_info` 里的 `flag` 是**块就绪握手**，不是 mask：`KernelScanTokenInfo::Process()` 是
`while(true)` 轮询，直到 A 个块全部 `flag==1` 才往下走（`op_kernel/ffn_wb_scan_token_info.h`）。
所以拿 `flag=0` 去构造「全 mask」会得到两个假象——NORM 假 FAIL（内核照跑全部 token，
golden 却判 0），RECV 直接挂死（内核按设计在等数据）。踩过一次，别再踩。

---

## 4.1 DFX / 边界专项（`run_dfx.py`）

```bash
python3 run_dfx.py --bin ./test_aclnn_ffn --out dfx_result.csv
```

16 例，四类：mask 边界（全/半 × NORM/RECV）+ 三个上界（A=1024 / E=8192 / E=5120）
+ 6 条非法参数拒收 + RECV 未就绪轮询 + 确定性两次逐位比对。判据分三种：

| 类 | 判据 |
|---|---|
| mask / 上界 / 确定性 | 与 golden **8 个输出全部二进制一致**（`torch.equal`） |
| 非法参数 | **返 aclnn 错误码且进程不崩**即 PASS（负向用例本就不该算通过；段错误/超时不合格） |
| RECV 块未就绪 | **60s 不返回**才 PASS（轮询等待是设计行为，返回反而是错） |

实测：**16/16 PASS**（Ascend950，CANN 9.1.0）。

### GE 图腿的 DFX

DFX 每条通路都要各自有，GE 腿的属性用环境变量覆写（不设即正向冒烟，原用法不变）：

```bash
FFN_DFX_TD=3    ./test_geir_ffn 0     # 非法 token_dtype
FFN_DFX_E=8193  ./test_geir_ffn 0     # expert_num 超上界
```

两例都是 `RunGraph` 返 `1343225857 (Parameter invalid!)`、进程退出码 255、**不崩**。
GE 的 stdout 只说 `Run graph failed`，**真正的拒收原因要查 plog**
（`/root/ascend/log/debug/plog/`，取最新一个）：

```
[ERROR] OP ... [ffn_worker_batching_tiling_arch35.cpp:182] token_dtype:3 must be one of [0, 1, 2]
[ERROR] OP ... [ffn_worker_batching_tiling_arch35.cpp:151] expert_num:8193 should be in range (0, 8192]
```

即**拒在本算子的 arch35 tiling**，不是 GE 框架泛泛报错——这条才是判据。

> 驱动侧两个坑（本目录副本已修）：`expert_num=0` 时驱动自己 `i % expert_num` 会先除零
> SIGFPE 崩掉、`group_list` 0 字节 `aclrtMalloc` 返 `100000`——两者都让负向用例验成
> 「驱动的错」而不是算子的拒收。守住之后算子在 tiling 阶段返 `561002`，行为正确。
