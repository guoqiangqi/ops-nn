# 最新融合代码的精度、性能直接对比与调用修正（2026-10-16 15:13:31 CST）

记录时间：2026-10-16 15:13:31 CST，Asia/Shanghai。

## 1. 本轮目标与实际完成边界

按用户最新要求，不再以“旧 workspace 已通过版”为测试目标，也不要求用户先整理额外日志。精度和性能脚本都改为针对当前源码对应的最新安装包，对比：

```text
同一份 X / FP4 NZ weight / scaleB / scaleA / group_list
  ├─ CANN aclnnGroupedMatmulWeightNz → BF16 → ops-nn aclnnSituMxQuant
  └─ 当前 aclnnGroupedMatmulSituQuant → FP8 + E8M0
```

两份脚本都从当前仓内 C++ 源码 JIT 编译调用封装，不再优先导入可能过期的 wheel。JIT 只编译接口适配器，**不会编译设备 kernel**；实际融合 kernel 仍来自当前 source 的安装包。因此服务器必须同步两个仓、重新打包安装并 source。本轮没有回退到旧 workspace kernel，没有修改其他算子的实现，`quant/situ_mx_quant` 源码保持不变。

已经通过的是本机主机侧检查。当前机器没有 CANN、PyTorch 或 Ascend950，不能宣称新 GMM adapter 已在真实 SDK 下编译，也不能宣称 161002 / 507015 已全部消失或板端精度全部通过。

## 2. 原有测试数据为什么不足以支撑“精度通过”

原 X 每四个值循环 `[0.5, 1, -1, 2]`，原 weight code 为 `(k+n+expert)&15`。E2M1 的后八个 code 恰好是前八个的相反数，而 X 在 `k` 和 `k+8` 处相同。因此每 16 个 K 元素的贡献成对抵消，完整 K 累加为零。

这不是推测：本轮用 NumPy 复现了旧数据在 K=256、N=64 时 GMM 全零。此外，原 weight 的 N 方向周期为 16，而支持的 H=N/2 是 32 的倍数，导致 gate/up 两半完全相同；交换两半等错误也难以暴露。

本轮改成固定种子的非周期数据：

- X 使用七种不同的 K 行模式，在 M 轴重复，既能检查不同行和尾行，又避免大业务 shape 的 CPU 参考计算成本失控。
- weight 的 K/N code 偏移分别按固定随机种子生成；有正、负、零值，gate/up 不再固定相同。
- 新增 `mx_scale_variation`，覆盖非全 127 的 E8M0 scaleA/scaleB 和空专家。
- 保留 A5 M1539/E28、历史 M1/128/512/1024/21504/25600/516096/512000，以及 m_tail、empty_experts、linear_beta_off 等回归；`--suite all` 总计 17 项，`--suite all-business` 为 9 项。

局限：七种行模式不是任意业务真实数据，也不能取代更多随机种子或模型真实输入的长期验证。业务 group list 目前仍默认均衡分组，不等于实际业务专家分布。

## 3. 精度基线改为真实单算子结果

新增测试专用 `tests/perf/csrc/gmm_mx_reference.cpp`：只建立 ACL 描述符并调用公开 WeightNz ACLNN，不实现第二份 GMM 数学计算。

GMM 符号只从 CANN `libopapi_transformer.so`、`libopapi.so`、`libopapi_nn.so` 查找，不以自定义 GMM 库作为 fallback，并打印实际符号所在库。SiTU 复用仓内现有 C++ adapter，实际执行自定义 `aclnnSituMxQuant`。

需要准确区分物理存储和公开接口的 view/stride：

| 项目 | 物理 buffer/存储 | CANN GMM 公开 view | GMM view stride |
|---|---|---|---|
| FP4 weight | `[E,K/32,N/16,16,32]` 个 FP4，两个值/字节 | `[E,K,N]` | `[K*N,1,K]` |
| E8M0 scaleB | `[E,N,K/64,2]` | `[E,K/64,N,2]` | `[N*K/32,2,K/32,1]` |
| E8M0 scaleA | `[M,K/64,2]` | 同左 | 连续 |

依据是当前 `ops-transformer/gmm/grouped_matmul/op_api/grouped_matmul_weight_quant_950_checker.cpp` 的 `CheckTransposeStatus` 和 `CheckGroupSize`，以及 `grouped_matmul_util.cpp` 的 `IsTransposeLastTwoDims` / `IsTransposeForMxShape`。MX A8W4 WeightNz 要求 `transposeWeight=true`，不能把一个普通连续 `[E,K,N]` 描述符当成等价公开输入。

融合接口直接消费同一份物理 buffer，仍遵循本算子的 `[E,K,N]` / `[E,N,K/64,2]` 接口约定。两条路径的 view 元数据按各自 API 合同建立，**数据字节不转换、不重新随机生成**。

执行顺序：

1. 调用 CANN GMM 并同步；用独立 CPU FP32 matmul→BF16 校验其结果，先排除测试封装打包、scale 或描述符错误。该独立 BF16 检查使用 1% 相对误差及 1e-5 绝对误差。
2. 实际调用仓内 SituMxQuant 并同步，得到最终 FP8/E8M0 参考。
3. 调用当前融合算子并同步，再分块复制输出到 CPU 比较。
4. 报告 FP8 失败数、E8M0 失败数、反量化后失败数，以及第一处不一致的 row/col、code、scale 和数值。

FP8 保留此前 11.2% 相对误差规则、零值仅接受真实零；E8M0 code 差保留不超过 1。另增加 `FP8×2^(E8M0-127)` 的 11.2% 相对误差检查，避免 FP8 和 scale 各自满足旧条件但组合值错误。没有放宽原阈值。raw byte 是否完全相等也会单独统计。

重要边界：这里验证的 BF16 中间结果是 **CANN GMM** 的结果，不是融合 kernel 内部 L0C。当前融合算子没有中间结果输出接口；最终不一致时，本测试不能单凭结果区分融合内部 GMM 错误还是 epilogue 错误。不能声称已经直接观测并验证了融合内部 BF16。

## 4. 性能脚本也同步到最新路径

`benchmark_cann92_single_vs_fused.py` 已经：

- 默认标签改为 `latest_installed`，取消要求安装旧已通过版的提示。
- 同样从当前源码 JIT 两个 ops-nn 调用封装，不优先加载旧 wheel。
- 复用精度脚本的数据生成、CPU GMM 检查和最终输出比较。
- GMM 和融合使用同一份原始 FP4 NZ buffer，通过同一个直接 ACLNN GMM adapter 调用基线。
- 首次调用、同步和精度比较全部在计时前完成；调用失败或精度失败立即退出，不为错误结果输出性能结论。
- 仍分别计时 GMM、SituMxQuant、真实两算子串行链、融合，使用同一 NPU stream 的 Event。

原 `npu_format_cast(weight,29,torch.float8_e4m3fn)` 的第三个参数违反当前本地 TorchNPU schema 的 keyword-only 约定，调度器会连同另一个 Tensor-dst overload 一起报告匹配失败。“dst 应为 Tensor 却收到 int”并不表示用户应把格式编号 29 换成一个 Tensor。

最终方案直接删除这段格式转换链，不依赖 `npu_convert_weight_to_int4pack` 的 FP32 pack8 carrier 或不同版本 NZ_C0 format 变体；与精度脚本统一使用真正的 FP4 ACL 描述符。脚本中的 carrier 是 uint8，但 CANN 看到的数学 dtype 是 FLOAT4_E2M1，绝不是把 FP4 当 INT8 计算。

本轮也不再使用性能脚本原来的全 1 数据，因此旧数据与新数据的耗时不能不加说明地作为同一输入的前后结果。

## 5. 调用与设备侧修正

### 5.1 Workspace / 161002

161002 属于参数类失败，单凭这个数字不能确定具体哪条参数校验失败。原 example 的 E2/M32/K256/N64 及 MX scale shape 满足手写 shape 检查，不能武断说它就是 M/K/N 填错。

本轮对齐了两处合同：

- `per_token_scale` 和 `y_scale` 在融合 OpDef 注册为 ND，example 和当前融合 Torch adapter 不再因为 rank=3 自动切成 NCL；shape/rank 仍保持三维。
- Float 属性在 InferShape 与 launcher 均显式按 float 打包；公开 ACLNN 函数的 double ABI 不变。

同时保留第一处参数检查详细信息，添加 beta/groupListType/groupList rank 长度检查，example 在 workspace、launch、sync 各阶段打印 `aclGetRecentErrMsg()`，不再只剩一行数字。

这些是已落盘的合同修正与诊断补全，**尚未在设备上证明是原 161002 的唯一原因或已经完全解决**。

### 5.2 小 tile 的 K 累加同步

当前 `ops-tensor/include/blaze/gemm/block/block_mmad_wqgmm_mx_mix.h` 的 ProcessTileL1 连续向同一 L0C 做 K 累加。MTE1 的双 buffer event 保护 A/B 操作数复用，不等于同一 L0C 连续累加所需的全部 RAW 保护。

本地 `asc-devkit/docs/zh/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/Mmad.md` 明确给出：当 `(m/16)*(n/16)<10` 时，连续 K 累加需要 `AscendC::PipeBarrier<PIPE_M>()`；`MmadMx.md` 的其他约束引用 Mmad 约束。

本轮新增编译期 `SynchronizeSmallTile` 参数，只有 `Mode == OUTPUT_MODE_KEEP_L0C`（新融合双 L0C 路径）开启；在小 tile 且仍有下一次 K 累加时插入屏障。原 GM/普通 UB 输出模式实例化为 false，不改变其他算子原路径。正常较大 tile 不增加该屏障。

这是依据官方本地文档修正的同步约束缺口；**不能据此认定它就是所有 507015 的唯一根因，也没有新的板端性能数据**。

### 5.3 507015 与进程隔离

本地 TorchNPU 错误码表把 507015 定义为 AICore 执行异常；不能自动等同于 timeout，也不是精度误差值。一次设备异常后，同一进程的后续同步或拷贝可能继续报错，不能用这种连锁结果断言每个业务 shape 都独立失败。

精度脚本默认每个 case 使用一个新的 Python 子进程，case 内在三个算子边界分别同步。子进程失败后主进程继续测试其他 shape；`--only` 可直接跑一个。`--in-process` 仅用于诊断，遇错立即退出。无需用户手动把测试列表拆开。

## 6. 板端最短运行方式

先确保服务器上 ops-nn 和 ops-tensor 都是本次源码，编译并安装两个算子：

```bash
cd /home/ops-nn
bash build.sh --pkg --ops=grouped_matmul_situ_quant,situ_mx_quant --soc=ascend950
# 安装本次实际生成的 .run 后：
source /home/custom/vendors/custom_nn/bin/set_env.bash
```

两份脚本自己编译当前 C++ adapter，不要求先装新 wheel；CANN/torch_npu 和 C++ 编译工具仍必须已正确安装。

```bash
# 回归 + 全部业务精度，一条命令，17 项，默认进程隔离
python3 matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py --suite all

# 只看原 M-tail
python3 matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py --only mx_m_tail_baseM

# 最新版 M1024 精度预检 + 性能对比
python3 matmul/grouped_matmul_situ_quant/tests/perf/benchmark_cann92_single_vs_fused.py --experts 14 --m 1024

# 默认不带 shape 参数则测试 A5 E28/M1539/K3584/N6144
python3 matmul/grouped_matmul_situ_quant/tests/perf/benchmark_cann92_single_vs_fused.py
```

最大两个业务 case 需要数 GiB CPU/NPU 内存，测试会分块比较输出，但完整业务输入/基线 GMM 输出仍需要实际分配。

## 7. 已执行检查，以及为什么之前没有检视出来

本机已执行通过：

- 原 SiTU 真实头文件在 devkit include 分支 8/9 下的声明/模板 smoke（使用 stub，不是设备编译）。
- 生产 scale layout helper 的 960 组写回归属检查。
- 48 组新 GMM view/stride/storage 描述符的独立 C++ 编译运行与地址对应检查。
- 五项 host contract/data 测试，包括 17 项覆盖、最新 adapter 加载方式、同输入传递、旧零数据问题复现和新数据非零/正负/gate-up 区分、同步分支作用范围检查。
- Python AST 语法检查、shell 语法检查、两个仓本轮 diff 空白检查。

上轮审查的缺口是把名称解析 smoke 和 scalar 地址检查当成了过强的运行证据：它们不覆盖真实 TorchNPU overload、CANN executor 属性/格式合同，更不能执行 AIC/AIV 握手。旧数据还退化为零，测试本身的数值覆盖不足。**上轮未做真实板端端到端验证，这是没有提前排除这些调用错误的直接原因。**

本轮补上真实单算子差分入口、非退化测试数据、预检与计时绑定、独立进程和阶段同步，但仍缺少本机无法取得的真实 950 执行结果。因此应把当前状态记录为“代码与验证入口已更新，主机检查通过，板端编译/调用/精度/性能待验收”，而不是“精度已修好”。

## 8. 2026-10-16 15:54:16 CST — 用户实测后的后续修正

记录时间：2026-10-16 15:54:16 CST（Asia/Shanghai）。新截图证明本记录的 GMM adapter 在 A5 业务 shape 上完成了真实 NPU 执行并通过 CPU 数值校验；standalone SiTU 同步也已返回，但融合 kernel 仍发生 AIV timeout/trap。本记录中“待板端验证”的融合精度不能改写为已通过。

后续修正共享 UB 交接和 odd-M GM 读取，保留本记录的基线比较方法；全量精度从17项增加到19项。完整新证据、修改和限制见 [2026-10-16 15:54:16 UB 交接 v2](2026-10-16_15-54-16_fusion_aiv_timeout_ub_handoff_v2.md)。
