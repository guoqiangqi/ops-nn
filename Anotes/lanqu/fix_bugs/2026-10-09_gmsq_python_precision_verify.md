# 2026-10-09 grouped_matmul_situ_quant：Python 精度验证脚本 + torch_extension + 静态审查

承接 `fix-bug.md` 第 11 行任务：为融合算子 `ops-nn/matmul/grouped_matmul_situ_quant`
（= ops-transformer gmm/grouped_matmul_swiglu_quant_v2 arch35 的 GMM 框架 + vllm-ascend
dequant_situ_quant 激活替换）编写 Python 精度验证，精度标准严格对齐 dequant_situ_quant。

## 1. 本次交付（新增文件，均在 ops-nn 仓）

```
matmul/grouped_matmul_situ_quant/
├── torch_extension/
│   ├── __init__.py
│   ├── grouped_matmul_situ_quant.py          # OpBuilder + torch.library schema/Meta/PrivateUse1
│   └── csrc/grouped_matmul_situ_quant.cpp    # aclnnGroupedMatmulSituQuant 的 pybind 封装
├── tests/st/test_grouped_matmul_situ_quant_precision.py   # 精度验证脚本（pytest + standalone）
└── README.md                                 # 补充"精度验证"章节 + 文件清单
```

验证方式参考 `matmul/quant_matmul_activation_quant/torch_extension`：
JIT 编译 csrc（ACLNN_CMD 宏 + dlsym）→ torch 侧生成/打包输入 → 调用 → 与 CPU golden 比对。
`torch_extension/setup.py` 会自动收集本目录入 wheel（`TORCH_EXTENSION_OPS=grouped_matmul_situ_quant`）；
测试脚本优先走 wheel，无 wheel 时自动回退本地 JIT（复刻 builder.py 的 include/ldflag），无需改 ops-nn 包体。

## 2. Golden 推导（两算子对应部分的串联）

GMM 段（对齐 ops-tensor Blaze fixpipe-quant 栈 + examples 契约）：
- `acc = Σ_k x[m,k]·w8[e,k,n]`（int32 精确；CPU 侧用 fp32 SGEMM——所有部分和 ≤ K·128·8 < 2^24，
  fp32 整数加法逐次精确，与求和顺序无关；K ≥ 16384 时自动回退 fp64）
- `fix = fp16(acc_f32 × deqScaleF32[e,n])`（FixPipe M1：uint64 低 32 位 fp32、bit46=1，
  对应 ops-tensor UT `FIXPIPE_SCALE_ONE=0x000040003F800000ULL`；结果落 half workspace）
- `gmmOut = bf16(fp32(fix) × perTokenScale[m])`（BlockEpiloguePerTokenScale：half→fp32 精确、
  fp32 乘、CAST_RINT 到 bf16）

Situ 段（逐字移植 vllm-ascend
`tests/e2e/nightly/single_node/ops/singlecard_ops/test_dequant_situ_quant.py::_kimi_k3_predequantized_reference`，
即 K3 BF16 动态量化路径 golden；另补 activate_left=False 与 linear_beta≤0 两开关）：
```python
gate, up = gmmOut.float().chunk(2, dim=-1)
gate = beta * tanh(gate / beta) * sigmoid(gate)
up   = linear_beta * tanh(up / linear_beta)      # ≤0 时不启用
scale = absmax(situ, -1) / 127                    # 全零行取 1.0
y    = round(situ / scale).clamp(-128, 127).to(int8)
```

## 3. 精度标准（严格与 dequant_situ_quant 匹配）

与 vllm-ascend 上述测试完全一致：

| 输出 | 判据 |
| --- | --- |
| y (INT8) | `torch.testing.assert_close(actual, expected, rtol=0, atol=1)` |
| scale (FLOAT) | `torch.testing.assert_close(actual, expected, rtol=5e-3, atol=1e-5)` |

## 4. 输入侧业务契约（Python 复刻，已逐元素核对 kernel 读序）

- weight 打包 `pack_int4_nz_carrier`：int8 (E,K,N) → int32 5D 载体 (E, ceil(N/64), ceil(K/16), 16, 8)。
  已与 `gmsq_int4_weight_to_int8_preprocess.h::ConvertNzTile` 的读序核对：
  tile 内元素 e = r×64+c 位于字节 e/2 的 e%2 半字节（偶低奇高），tile 起始 word =
  ((g·n1+nb)·k2+kb)·128 —— 与 examples/arch35 C++ 示例 `slot` 公式逐位一致。
- deqScale 编码 `encode_fixpipe_scale`：`(0x4000 << 32) | fp32_bits`，int64 载体 (E,1,N)。
- csrc 中 weight 的 aclTensor：view (E,K,N) INT4 FRACTAL_NZ + storage (E,n1,k2,16,64) +
  逻辑连续 strides（与 C++ 示例一致）；deqScale 以 int64 载体经 TensorWrapper 重解释为 UINT64
  （torch 无原生 uint64，参考 quant_matmul_activation_quant 的 dtype 重解释模式）。

## 5. 静态审查结论（本次未发现需改 kernel 的新缺陷）

- fix-bug.md 第 1-8 条编译修复已全部在位（infershape include/宏、tiling.h NpuArch、
  tiling.cpp OP_CHECK_IF、kernel.cpp GetUserWorkspace、aclnn.cpp include、example 9 参数等）。
- 段2 `gmsq_dsq_kernel.h`：tmpBuf 4H 浮点布局 / 三跳 cast / 全零行保护 / WholeReduceMax
  尾块 mask 与 K3 源一致；Tanh 已 out-of-place（dav_3510 约束）。
- 段2 AIV 编号假设（R3）：usedCoreNum=min(M, aivNum) 按 AIV 域 GetBlockIdx/GetBlockNum 语义，
  与 stage-0 预处理 `taskCount = GetBlockNum() × GetTaskRation()` 的 AIV 域用法自洽，
  属 CANN 混合核标准行为；上板首跑看 y 是否存在"整段未写行"即可判定。
- tiling kL1 对 K<256 会上取到 256（CeilAlign(min(K,256),256) 顺序问题），对本仓全部
  业务/测试 shape（K≥256 且 %16==0）无影响，未改动（保持 S8S4 源模板行为）。
- 空专家（groupList 含 0）为 doc05 Phase-2 已知限制，测试矩阵显式断言规避并注明。
- golden 侧加了两道守卫：① GMM 累加 fp32 精确区间（K·128·8 < 2^24，超限自动回退 fp64）；
  ② FixPipe fp16 溢出拦截（numpy 溢出得 inf 而硬件饱和，两者行为不同，测试数据须落在
  精确重叠区间内——当前数据生成 scale ≤ 0.002、|acc| ≤ 3.7M，fix ≤ ~7400，远离 65504）。

## 6. 测试矩阵（tests/st）

example 小 shape 复算（与 C++ 示例同数据交叉验证）、单专家 E=1、单行 M=1、非均匀
groupList [3,30,4]、baseM=256 尾块（M=300）、linear_beta=0、activate_left=False、
宽 N=3072、业务 shape 1024×3584×6144×14（默认跑）；21504/25600 大 shape 走
`GMSQ_RUN_LARGE=1` 或 `--large`（516096/512000 超大 shape golden 需分块 fp32 GEMM，
脚本已按 4096 行分块实现，上板机器内存充足时可自行加 case）。

## 7. 运行方式（Linux NPU 环境）

```bash
bash build.sh -R matmul/grouped_matmul_situ_quant -cu ascend950
# 可选 wheel：cd torch_extension && TORCH_EXTENSION_OPS=grouped_matmul_situ_quant python setup.py bdist_wheel && pip install ...
pytest -sv matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py
```

## 8. 遗留 / 待上板确认

- 本次在 Windows 开发机执行（bash 工具不可用），脚本与扩展未本机编译运行，需在 950 环境首跑；
  首跑关注：① R1 uint64 scale 编码（examples/测试共用同一编码，若 NPU 结果整体错，先查
  FixPipe M1 语义）；② R3 AIV 编号；③ deq_scale 3D NCL 格式经 TensorWrapper 的透传。
- ops-tensor 仓无需改动（0 行）；若后续 Blaze 栈放开 per-channel bf16 输出限制，仅文档级更新。
