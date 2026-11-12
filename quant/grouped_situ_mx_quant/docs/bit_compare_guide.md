# GroupedSituMxQuant 新旧算子真机对拍指导（bit-compare）

> 目的：验证 ops-nn 移植版与 cann-recipes-infer 原版（老算子）在**相同输入**下的真机输出
> `y` / `y_scale` **逐字节一致**——移植保真的终极验证。
> 适用环境：CANN 9.2.0（两算子均零改动可直接构建；本机 9.0.0-beta.2 亦可，见 §8）。
> 工具位置：`quant/grouped_situ_mx_quant/tests/bench/`（gen_cases.py / bench_grouped_situ_mx_quant.cpp / compare.py）。

---

## 0. 流程总览

```
Step 1  python3 gen_cases.py --out cases          # 一次性生成 22 个固定 seed 用例
Step 2  构建并安装【新算子包】（ops-nn 出包）       # <OPSNN_PKG>
Step 3  g++ 编译 driver（链 <OPSNN_PKG>）→ bench_opsnn
Step 4  跑新算子 → out_opsnn/（y.bin / mxscale.bin 落盘）
Step 5  构建并安装【老算子包】（recipes 出包）→ <RECIPES_PKG>
        同一份 driver 源码重编译（链 <RECIPES_PKG>）→ bench_recipes
        跑老算子 → out_recipes/
Step 6  python3 compare.py --gold out_recipes --test out_opsnn
```

**核心机制**：两算子 aclnn 签名完全一致（`aclnnGroupedSituMxQuantGetWorkspaceSize(x, groupIndex,
beta, linear_beta, highPrecision, yOut, yScaleOut, &ws, &exec)`），因此**同一份 driver 源码分别链接
两个包各编译一次**。两包 opType 同名（`GroupedSituMxQuant`），靠**进程级环境变量隔离**
（`ASCEND_CUSTOM_OPP_PATH` 各指各的），互不污染。

---

## 1. 生成用例（一次）

```bash
cd quant/grouped_situ_mx_quant/tests/bench
python3 gen_cases.py --out cases
```

产出 22 个 case（固定 seed=42，含 md5 指纹 `manifest.json`）：

| 分组 | 覆盖 |
|---|---|
| c01-c12 基础矩阵 | bf16/fp16、EPR=128/1024/3072 边界、全满/zero-token+padding/钳制 tokens、多核行数(128>64核)、rank 1/2/3、hp 两态 |
| c13-c22 数值边界 | 全 0 行（scale=0 路径）、大值饱和（e4m3 SAT）、subnormal、inf/nan 注入、gate/up 不对称分布（各含 hp 变体） |

每个 case 目录：`x.bin`（uint16 位流）、`tokens.bin`（int64）、`meta.txt`（key=value 元数据）。
**两轮 bench 都读同一份 cases 目录**（不是各自随机），杜绝输入不一致的假阳性。

## 2. 构建并安装新算子包

```bash
cd <ops-nn 仓>
bash build.sh --pkg --ops=grouped_situ_mx_quant --soc=ascend950
mkdir -p /tmp/bench/opsnn_pkg && cd /tmp/bench/opsnn_pkg
<ops-nn>/build_out/cann-ops-nn-custom_linux-x86_64.run --quiet --install-path=/tmp/bench/opsnn_pkg
# 记 <OPSNN_PKG>=/tmp/bench/opsnn_pkg/vendors/custom_nn
```

## 3. 编译 driver（链新算子包）

```bash
g++ -O2 bench_grouped_situ_mx_quant.cpp \
    -I <OPSNN_PKG>/op_api/include -I <OPSNN_PKG>/op_api/include/aclnnop \
    -I <CANN_HOME>/include -I <CANN_HOME>/<arch>-linux/include -I <CANN_HOME>/<arch>-linux/include/aclnnop \
    -L <OPSNN_PKG>/op_api/lib -L <CANN_HOME>/lib64 -L <CANN_HOME>/<arch>-linux/lib64 \
    -lcust_opapi -lascendcl -lnnopbase \
    -o bench_opsnn -Wl,-rpath=<OPSNN_PKG>/op_api/lib
```

g++ -O2 bench_grouped_situ_mx_quant.cpp -I /workspace/w00664964/verify/new/vendors/custom_nn/op_api/include/ -I /workspace/w00664964/verify/new/vendors/custom_nn/op_api/include/aclnnop/ -I /home/developer/Ascend/cann-9.0.0-beta.2/include -I /home/developer/Ascend/cann-9.0.0-beta.2/x86_64-linux/include/ -I /home/developer/Ascend/cann-9.0.0-beta.2/x86_64-linux/include/aclnnop/ -L /workspace/w00664964/verify/new/vendors/custom_nn/op_api/lib -L /home/developer/Ascend/cann-9.0.0-beta.2/lib64 -L /home/developer/Ascend/cann-9.0.0-beta.2/x86_64-linux/lib64/ -lcust_opapi -lascendcl -lnnopbase -o bench_opsnn -Wl,-rpath=/workspace/w00664964/verify/new/vendors/custom_nn/op_api/lib



- `<CANN_HOME>` 如 `/usr/local/Ascend/ascend-toolkit/latest`；`<arch>-linux` 如 `x86_64-linux` 或 `aarch64-linux`
- 若链接报 `libascendcl` 缺失，改用 `-lacl_rt`（不同 CANN 版本库名有差异）
- 每跑一个 case 前先冒烟 1 例确认能出结果，再全量跑

## 4. 跑新算子（保存输出到本地）

```bash
source <CANN_HOME>/bin/setenv.bash
source <OPSNN_PKG>/bin/set_env.bash
./bench_opsnn --cases-dir cases --out-dir out_opsnn
# 期望末行: === bench done: 22 cases, 0 failed ===
```

输出：`out_opsnn/<case_id>/{y.bin, mxscale.bin, meta.txt}`（meta 含 validRows/epr/scaleColNum/padTouched）。
**输出 buffer 已预填 0xA5 哨兵**：padding 行（超出 sum(tokens) 的行）两算子都不得写出，比对时校验。

## 5. 跑老算子（相同输入）

### 5.1 构建并安装 recipes 包

```bash
cd <cann-recipes-infer 仓>
# 按 recipes 仓自身构建方式出包（老会话产物形如 CANN-custom_ops-none-linux-<arch>.run）
<recipes 构建命令>
mkdir -p /tmp/bench/recipes_pkg && cd /tmp/bench/recipes_pkg
<recipes 产物>.run --quiet --install-path=/tmp/bench/recipes_pkg
# 记 <RECIPES_PKG>=/tmp/bench/recipes_pkg/vendors/<vendor_name>（ls 确认实际 vendor 目录名）
```

### 5.2 同源重编 driver（链 recipes 包）

与第 3 步**完全相同的源码**，只换 include/lib/rpath 指向：

```bash
g++ -O2 bench_grouped_situ_mx_quant.cpp \
    -I <RECIPES_PKG>/op_api/include -I <RECIPES_PKG>/op_api/include/aclnnop \
    -I <CANN_HOME>/include -I <CANN_HOME>/<arch>-linux/include -I <CANN_HOME>/<arch>-linux/include/aclnnop \
    -L <RECIPES_PKG>/op_api/lib -L <CANN_HOME>/lib64 -L <CANN_HOME>/<arch>-linux/lib64 \
    -lcust_opapi -lascendcl -lnnopbase \
    -o bench_recipes -Wl,-rpath=<RECIPES_PKG>/op_api/lib
```

> recipes 包的 aclnn 头是生成款（`build/autogen` 装包后位于 `op_api/include/aclnnop/`），
> 签名与移植版手写壳一致，driver 无需改一行代码。

### 5.3 跑老算子

```bash
source <CANN_HOME>/bin/setenv.bash
source <RECIPES_PKG>/bin/set_env.bash        # 注意：换环境后再跑（勿与 OPSNN 的混用）
./bench_recipes --cases-dir cases --out-dir out_recipes
# 期望末行: === bench done: 22 cases, 0 failed ===
```

**注意**：与第 4 步用不同的 shell/环境（或先 unset 再 source），确保 `ASCEND_CUSTOM_OPP_PATH`
指向的是当前要跑的包——这是两包同名 opType 共存隔离的关键。

## 6. 对比

```bash
python3 compare.py --gold out_recipes --test out_opsnn --cases cases --report compare_report.md
```

- **PASS 标准**：22/22 全部 `PASS`——validRows 内 `y`/`y_scale` 逐字节相等 + 两边 padding 行均为
  0xA5（未写出契约）
- 报告：`compare_report.md`（逐 case 结论 + 输入 md5 指纹），归档到本 doc 同目录即完成验证闭环

## 7. FAIL 排查指引

| 现象 | 排查方向 |
|---|---|
| 单 case 某 row/col 两字节不同 | 看 case note 定位数值路径（如 `inf`/`large`）；比对两边 tiling 日志（plog）确认 tilingData 字段一致 |
| stage1 报 161001（regInfo failed） | 包未正确 source（ASCEND_CUSTOM_OPP_PATH 指错）；或该 CANN 下 binary 匹配问题，查 plog |
| 大面积不一致 | 先确认两边读的是同一份 cases（md5 对 manifest）；再确认跑在同一个 NPU 卡 |
| padding 行非 0xA5 | 某一侧写出了 padding 行（严重，违反稀疏契约）——报 case 名定位 |
| 仅 hp=1 的 case 不一致 | high_precision 路径差异（fp32 中间 vs round-trip），查激活 VF |

## 8. 环境说明

- **CANN 9.2.0（推荐）**：两算子**零改动**原生构建。移植版 `Reg::ReduceType::MAX` 全限定写法在
  9.2.0 同样可编译（quant.h 内有注释备忘），无需任何修改。
- **CANN 9.0.0-beta.2（本机已验证工具链）**：移植版可直接构建；**recipes 原版编不过**（裸
  `ReduceType::MAX` 依赖 9.2.0 的 `AscendC::ReduceType` 顶层别名），需给 recipes 的
  `grouped_situ_mx_quant_quant.h` 打 2 处 `Reg::` 前缀编译适配 patch（语义等价，patch 记录在案），
  或直接在 9.2.0 上做。
- **EPR>3072 不在矩阵中**（有意）：移植版 tiling 拒收（fix-forward），recipes 越界执行，两边行为
  天然不同，属已裁定差异，不参与对拍。
