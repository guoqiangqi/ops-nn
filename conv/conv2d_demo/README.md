# Conv2DDemo

Conv2DDemo 是一个教学参考算子：用最少的代码展示昇腾 AscendC Cube 卷积算子的完整执行链路，
适合作为新算子开发的模板。它复用了 conv2d_v2 的 tiling 注册框架（`conv_tiling_templates_registry`），
但 kernel 侧刻意保持"单文件可读完"的规模。

## 功能

标准 2D 卷积（无 groups、无 offset_w，bias 输入保留但当前 kernel 不消费）：

- x: fp16, NCHW, shape `(batch, cin, hin, win)`
- filter: fp16, NCHW, shape `(cout, cin, kh, kw)`
- bias: fp16, ND, optional（保留输入定义，kernel 未使用）
- y: fp16, NCHW, shape `(batch, cout, hout, wout)`
- attrs: `strides [1,1,sh,sw]` / `pads [t,b,l,r]` / `dilations [1,1,dh,dw]`

平台：仅 ascend950（Dav 3510）。

## kernel 数据流

```
GM x(NCHW)          GM filter(NCHW)
    │ dn2nz 全量搬 L1      │ dn2nz 全量搬 L1
    ▼                       ▼
  AL1 [c1][c0][h*w]       BL1 [K=(cin*kh*kw), N=cout] NZ
    │ LoadData3D(im2col)    │ LoadData2D
    │ m=hout*wout, k=kL0    │ k=kL0, n=nL0
    ▼                       ▼
  L0A(NZ) ──── Mmad(fp32累加, K方向按kL0分块循环) ──── L0B
                              │
                              ▼
                          L0C(fp32) ── Fixpipe(F322F16) ── GM y(NCHW)
```

- 只按 batch 轴绑核：`blockDim=32`，每个核处理 `singleCoreBatch` 个 batch，空闲核直接返回；
- tiling 极简策略：`nL0=16`、`kL0=16`，`hoL0=hout*wout`（m 方向整块），K 方向在 kernel 内按
  `kL0` 循环累计 Mmad（`cmatrixInitVal` 仅首块为 true）。

## 约束（demo 规模）

| 约束 | 原因 |
|---|---|
| `cin == 16` | dn2nz 的 c0 分形与 LoadData3D 的 channelSize 全量假设 |
| `cout == 16` | nL0 固定 16，单 n 分形 |
| `hout * wout % 16 == 0` | LoadData3D 的 mExtension 必须 16 对齐 |
| `batch <= 32` | batch 绑核（blockDim=32） |
| L1 需容纳全量 fmap+weight | 单次全量搬运设计 |

## 目录结构

```
conv2d_demo/
├── CMakeLists.txt                              # 通用子目录收集
├── op_host/
│   ├── CMakeLists.txt                          # add_modules_sources 注册 host 侧
│   ├── conv2d_demo_def.cpp                     # 算子原型定义（输入/输出/attr/平台配置）
│   ├── op_tiling/
│   │   ├── conv2d_demo_tiling.h                # TConv2DDemoTiling（kernel 侧 tiling 结构）
│   │   ├── conv2d_demo_tiling.cpp              # tiling 模板注册（CONV_REGISTER_TILING_TEMPLATE）
│   │   └── arch35/
│   │       ├── conv2d_demo_api_tilingdata.h    # RunInfo + 总 tiling data 打包
│   │       ├── conv2d_demo_api_tiling.h/.cpp   # API tiling 层（展示调用关系，算法留空）
│   │       └── conv2d_demo_base_tiling.h/.cpp  # 算子 tiling：解析 shape/attr 填充 tiling data
│   └── config/ascend950/
│       ├── conv2d_demo_binary.json             # 预编译变体（fp16/NCHW 单变体）
│       └── conv2d_demo_simplified_key.ini
├── op_kernel/
│   ├── CMakeLists.txt                          # add_kernel_sources（ascend950）
│   ├── conv2d_demo.cpp                         # kernel 入口（tiling key 分发）
│   └── arch35/conv2d_demo.h                    # kernel 实现：搬运/LoadData3D/Mmad/Fixpipe
└── tests/
    ├── assets/{input.py, golden.py}            # ttk 自定义输入/golden 插件
    └── st/arch35/ttk_kernel_conv2ddemo_st.csv  # ttk kernel 精度用例
```

## 编译与验证

```bash
# 编译（ascend950，产出 custom opp run 包）
bash build.sh --pkg --soc=ascend950 --ops=conv2d_demo

# 安装 run 包到目标环境的 opp/vendors 后，用 ttk 跑精度
python3 -m ttk kernel \
  -i conv/conv2d_demo/tests/st/arch35/ttk_kernel_conv2ddemo_st.csv \
  --plugin <ops-nn>/conv/conv2d_demo/tests/assets/ \
  -b release --no-memory-check --run=1 --compare close
```

## 已知问题：kernel 在 NPU 上 AIC error 263（定位中，环境已排除）

**当前状态**：本算子包构建、安装、tiling（184B 逐字段正确）、binary 发现全部正常（ttk 日志
`source=vendor/custom/builtin` 三种加载通路均验证过），但 kernel 在 NPU 上报
`AIC error 263`（scalar 地址越界，PC 随 kernel 代码变化，即故障在 kernel 体内）。

**环境已彻底排除**（决定性对照实验，2026-10-20）：
- **自编 conv2d_v2（同机 8.19 工具链、限编 NCHW_FP16、换入 builtin 位加载）跑通
  （9.99μs / 100% PASS）**——工具链、加载通路、runtime 全部无罪；
- 三套 CANN（9.2.0~weekly.20260819 / 9.1.0-beta.1 / /usr/local 9.2.0-latest≈0920）、
  AIC_ONLY 与完整 MIX_AIC_1_2 口味、conv2d_v2 同款编译选项、`-mllvm` 栈 flags、
  事件号动态分配——对本案均无影响；
- 无栈帧最小 kernel（入口+tiling 读取+守卫）同链路 PASS（BIN 3.93μs）⇒ 入口/tiling/守卫无罪。

**kernel 内部二分表**（手写流水线版）：
| kernel 内容 | 结果 |
|---|---|
| 入口+tiling+守卫+return | PASS (3.93μs) |
| + GlobalTensor SetGlobalBuffer | PASS |
| + TPipe/TQue<TPosition::A1/B1>/TBuf 声明与构造 | **AIC 263** |
| 事件号改 pipe.AllocEventID 动态分配 | 仍 263 |
| 换 tensor API（asc::te copy_gm_to_l1/img2col/mmad，HardEvent 同步，无 TPipe） | 仍 263（PC 变化）|

两种实现的公共嫌疑（与 conv2d_v2 的差异）：demo 用**运行期可变**的 tensor 布局
（m/k 来自 tiling 的 make_frame_layout / LoadData3D mExtension），而 conv2d_v2 按
tiling key 模板特化为编译期常量布局；以及 TPipe/TQue 栈对象机制。npusim 仿真同报
scalar 访存未对齐/未映射（`pem_lsu invalid ldst addr`）。

**下一步**：需要 3510 上验证过的最小 Cube kernel 参考模式（TPipe+TQue<A1>+LoadData3D+
Mmad+Fixpipe，或 tensor API 在 CANN 9.2.0 的正确 PIPE 枚举/asc_lock 用法）或 CANN
内部支持。官方 conv2d_forward_tensor_api 样例属新一代 devkit（ASC 语言，`find_package(ASC)`），
与 9.2.0 的 ccec/ttk 管线存在版本漂移（`asc_lock` 的 `PIPE_MTE1` 常量 9.2.0 头文件中无定义）。

复验（问题解决后一条命令链）：

```bash
bash build.sh --pkg --soc=ascend950 --ops=conv2d_demo --vendor_name=conv2ddemo
# run 包 --noexec --extract 后拷入 opp/vendors 并登记 load_priority，然后：
python3 -m ttk kernel -i conv/conv2d_demo/tests/st/arch35/ttk_kernel_conv2ddemo_st.csv \
  --plugin conv/conv2d_demo/tests/assets/ -b release --no-memory-check --run=1 --compare close
```

复验成功判据：三用例 `precision_status=PASS`（Comparison 100%）。

## 目录结构（补充）

另见上文各节。tiling data 采用 plain C++ struct（`op_kernel/arch35/conv2d_demo_tiling_data.h`，
host 侧 `GetTilingData<T>` 直写 + kernel 侧 `GET_TILING_DATA_WITH_STRUCT` 读取），与仓内
`acts_ulq_input_grad` 等 CANNBot 新式算子一致；不用 `BEGIN_TILING_DATA_DEF` 宏（新代码已废弃）。
