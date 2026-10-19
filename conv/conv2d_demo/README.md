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

## 已知问题：950DT 上新编 AIC kernel 的栈映射缺陷（环境级）

在 CANN 9.2.0 weekly.20260819 + Ascend950DT_9582（以及 /usr/local 的 9.2.0-latest ≈0920）上，本算子包
构建、安装、tiling、kernel 编译、binary 发现全部正常（ttk 日志 `source=vendor/custom`），但 kernel 在
NPU 上启动即报 `AIC error 263 (scalar 地址越界)`。系统性二分定位结论：

- **代码无罪**：不含栈帧的最小 kernel（入口+tiling 读取+守卫）在同链路上 PASS（BIN 3.93us）；
  任何带栈帧的 kernel（哪怕只有一行 `volatile int a[8]` 探针）第一条 SP 访存即崩；
- **npusim 仿真同样复现**：仿真日志 `pem_lsu invalid ldst addr 65/89/105...`，即 AIC 函数栈
  （SP 基址）在该 launch 通路下未映射；
- **kernel 口味无关**：AIC_ONLY 与完整 MIX_AIC_1_2（json kernelList 带
  `kernelType=MIX_AIC/taskRation=1:2/crossCoreSync=1`，与内置 conv2d_v2 同款）均 263；
  在线动态编译与 `-b release` 预编二进制同样触发；算子侧补
  `-cce-aicore-stack-size/function-stack-size=32768`、`addr-transform`、`record-stack-size`
  （均已确认进入编译命令）均无效；
- **加载通路无关**（终局实验）：把自编 kernel/tiling .so/config 手动注入 builtin 树
  （`source=builtin` 加载，已完整还原并回归验证 conv2dv2 PASS）**仍 263**——
  即同机同版工具链自产的带栈二进制，经任何通路都无法运行，而华为 CI 预编二进制正常；
  缺陷锁定在编译工具链产物侧（本地 ccec/tbe 产物 vs CI 产物存在未知差异）；
- **预编内置算子不受影响**（builtin conv2d_v2 同机正常）；
- tbe 的 `ccec.py` 对 ascend950 不加任何 `-cce-aicore-stack-size`（910B 显式加 32768），
  且补齐编译侧后 runtime 仍不映射——**编译器与 runtime 双侧缺失**，属 CANN 版本缺陷，
  需内部提单（tbe ccec.py 950 分支 + runtime 自定义算子通路 AIC 栈映射）或升级修复版后复验。

复验（拿到修复版 CANN 后一条命令链）：

```bash
bash build.sh --pkg --soc=ascend950 --ops=conv2d_demo --vendor_name=conv2ddemo
# run 包 --noexec --extract 后拷入 opp/vendors 并登记 load_priority，然后：
python3 -m ttk kernel -i conv/conv2d_demo/tests/st/arch35/ttk_kernel_conv2ddemo_st.csv \
  --plugin conv/conv2d_demo/tests/assets/ -b release --no-memory-check --run=1 --compare close
```

复验观察点：① ccec.py 的 ascend950 分支是否补上 `-cce-aicore-stack-size`；② vendor/custom 通路
AIC 栈映射是否随之生效；③ 无栈最小 kernel 回归应继续 PASS。

## 目录结构（补充）

另见上文各节。tiling data 采用 plain C++ struct（`op_kernel/arch35/conv2d_demo_tiling_data.h`，
host 侧 `GetTilingData<T>` 直写 + kernel 侧 `GET_TILING_DATA_WITH_STRUCT` 读取），与仓内
`acts_ulq_input_grad` 等 CANNBot 新式算子一致；不用 `BEGIN_TILING_DATA_DEF` 宏（新代码已废弃）。
