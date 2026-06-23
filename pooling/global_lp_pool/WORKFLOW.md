# GlobalLpPool 算子开发全流程

> 从零开始：编译 → ACLNN 测试 → TTK 测试，每一步都可独立执行。

## 环境要求

- CANN 9.1.0 (`/home/developer/Ascend/cann-9.1.0`)
- NPU: Ascend950PR_9579 (arch35)
- Python: 需要 ctypes 模块正常（系统 Python 3.12 的 ctypes 损坏，用 conda 或 cqh Python）
- ops-nn 仓库: `/workspace/ops-nn`
- TTK 框架: `/workspace/ttk`

---

## 一、编译

### 1.1 设置 Python（解决 ctypes 崩溃）

```bash
# 系统 Python 3.12 的 _ctypes 模块损坏，需切换到可用 Python
export PATH=/workspace/c00947090/miniconda3/bin:$PATH
# 验证
python3 -c "import ctypes; print('OK')"
```

### 1.2 编译算子包

```bash
export ASCEND_TOOLKIT_HOME=/home/developer/Ascend/cann-9.1.0
export ASCEND_HOME_PATH=$ASCEND_TOOLKIT_HOME
export PATH=/workspace/c00947090/miniconda3/bin:$PATH

cd /workspace/ops-nn
rm -rf build build_out

bash build.sh \
  --pkg \
  --soc=ascend950 \
  --ops=global_lp_pool \
  --vendor_name=fj_rls_0615 \
  -j16
```

产出：`build_out/cann-ops-nn-fj_rls_0615_linux-x86_64.run`

### 1.3 安装到隔离目录

```bash
CANN=/home/developer/Ascend/cann-9.1.0
ISO=/workspace/_lppool_vendor_aclnn
rm -rf "$ISO"

/workspace/ops-nn/build_out/cann-ops-nn-fj_rls_0615_linux-x86_64.run \
  --install-path="$ISO" --quiet

ISOV=$ISO/vendors/fj_rls_0615_nn
```

---

## 二、ACLNN 直接测试

### 2.1 编译测试程序

```bash
CANN=/home/developer/Ascend/cann-9.1.0
ISOV=/workspace/_lppool_vendor_aclnn/vendors/fj_rls_0615_nn

# 综合测试（201 cases: fp32/fp16/bf16 × 多种 shape/p）
g++ -std=c++17 -O2 \
  /workspace/ops-nn/pooling/global_lp_pool/examples/test_comprehensive.cpp \
  -o /tmp/glp_comprehensive \
  -I"$CANN/include" -I"$ISOV/op_api/include" \
  -L"$CANN/lib64" -lascendcl -lnnopbase \
  -L"$ISOV/op_api/lib" -lcust_opapi \
  -Wl,-rpath,"$CANN/lib64" -Wl,-rpath,"$ISOV/op_api/lib"

# 整数精度测试（22 cases: 浮点整数输入，零误差验证）
g++ -std=c++17 -O2 \
  /workspace/ops-nn/pooling/global_lp_pool/examples/test_integer.cpp \
  -o /tmp/glp_integer \
  -I"$CANN/include" -I"$ISOV/op_api/include" \
  -L"$CANN/lib64" -lascendcl -lnnopbase \
  -L"$ISOV/op_api/lib" -lcust_opapi \
  -Wl,-rpath,"$CANN/lib64" -Wl,-rpath,"$ISOV/op_api/lib"

# 原始简单测试（6 cases: 基础 L2 验证）
g++ -std=c++17 -O2 \
  /workspace/ops-nn/pooling/global_lp_pool/examples/test_aclnn_global_lp_pool.cpp \
  -o /tmp/glp_basic \
  -I"$CANN/include" -I"$ISOV/op_api/include" \
  -L"$CANN/lib64" -lascendcl -lnnopbase \
  -L"$ISOV/op_api/lib" -lcust_opapi \
  -Wl,-rpath,"$CANN/lib64" -Wl,-rpath,"$ISOV/op_api/lib"
```

### 2.2 运行测试

```bash
export LD_LIBRARY_PATH="$CANN/lib64:$ISOV/op_api/lib:$LD_LIBRARY_PATH"
export ASCEND_CUSTOM_OPP_PATH="$ISOV"
export CANN_KNOWLEDGE_BANK_PROCESS_NUM=0

echo "=== 综合测试 (201 cases) ==="
/tmp/glp_comprehensive 2>&1 | grep -v "^TILING:"

echo "=== 整数精度测试 (22 cases) ==="
/tmp/glp_integer 2>&1 | grep -v "^TILING:"

echo "=== 基础测试 ==="
/tmp/glp_basic 2>&1
```

期望输出：
```
TOTAL: 201 | PASS: 201 | FAIL: 0
TOTAL: 22 | PASS: 22 | FAIL: 0
==== OVERALL: PASS ====
```

---

## 三、TTK 非 opapi 测试（kernel 模式，每 case 单独预编译）

> **核心原则**：每个 case 用 `-c=true` 单独静态预编译，不使用 `-d=true`（动态编译有 bf16 bug），不使用 `-b=release`（预编译 TilingKey 匹配有限）。

### 3.1 提取算子包并修复结构

```bash
VENDOR_NAME=fj_rls_0615
PKG=/workspace/ops-nn/build_out/cann-ops-nn-${VENDOR_NAME}_linux-x86_64.run

TMP_OPP="/tmp/ttk_opp_${VENDOR_NAME}"
rm -rf "$TMP_OPP" && mkdir -p "$TMP_OPP"
bash "$PKG" --extract="$TMP_OPP" --noexec 2>/dev/null

VENDOR_OPP="${TMP_OPP}/packages/vendors/${VENDOR_NAME}_nn"
IMPL_DIR="${VENDOR_NAME}_nn_impl"

# TTK 必须：impl → vendor_impl 符号链接 + __init__.py
cd ${VENDOR_OPP}/op_impl/ai_core/tbe/
rm -f impl && ln -sf "${IMPL_DIR}" impl
touch ${IMPL_DIR}/__init__.py
mkdir -p ${IMPL_DIR}/dynamic && touch ${IMPL_DIR}/dynamic/__init__.py
```

### 3.2 Python 依赖

```bash
# bf16 需要 ml_dtypes，从 buildtools 复制（同为 Python 3.12 ABI）
mkdir -p /home/fanjie/.local/lib/python3.12/site-packages/
cp -r /opt/buildtools/python-3.12.9/lib/python3.12/site-packages/ml_dtypes \
      /home/fanjie/.local/lib/python3.12/site-packages/
cp -r /opt/buildtools/python-3.12.9/lib/python3.12/site-packages/ml_dtypes-*.dist-info \
      /home/fanjie/.local/lib/python3.12/site-packages/ 2>/dev/null
```

### 3.3 注册 Golden 函数

在 `/workspace/ttk/ttk/user_defined_modules/op/golden_funcs/registry.py` 末尾添加 GlobalLpPool golden（已内置，无需重复）。

插件文件 `/workspace/ttk/global_lppool_ttk/golden.py` 使用 `__golden__` 字典注册，TTK 通过 `--plugin` 加载。

### 3.4 环境变量（关键！不可 source set_env.sh）

> ⚠️ `source set_env.sh` 会把损坏的 buildtools Python 放到 PATH 最前面，导致 `ctypes` 崩溃。
> 必须手动设置最小环境变量，用 cqh Python（`/opt/cqh/bin/python3.12`）。

```bash
# 每个新终端都要执行这段
export ASCEND_OPP_PATH=/home/developer/Ascend/cann-9.1.0/opp
export ASCEND_HOME_PATH=/home/developer/Ascend/cann-9.1.0
export ASCEND_CUSTOM_OPP_PATH=/tmp/ttk_opp_fj_rls_0615/packages/vendors/fj_rls_0615_nn
export LD_LIBRARY_PATH=/home/developer/Ascend/cann-9.1.0/lib64:${ASCEND_CUSTOM_OPP_PATH}/op_api/lib:/usr/local/Ascend/driver/lib64/driver
export PYTHONPATH=/opt/cqh/lib/python3.12/site-packages:/home/fanjie/.local/lib/python3.12/site-packages:/workspace/ttk:${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe:${ASCEND_OPP_PATH}/built-in/op_impl/ai_core/tbe:/home/developer/Ascend/cann-9.1.0/python/site-packages

# 清理 TTK 缓存
rm -rf ~/.cache/ascend* /tmp/ascend* 2>/dev/null
pkill -9 -f KnowledgeBaseServer 2>/dev/null; sleep 1
```

### 3.5 验证

```bash
cd /workspace/ttk
/opt/cqh/bin/python3.12 -m ttk kernel \
  -i global_lppool_ttk/global_lp_pool_300.csv --validate
# 期望: 300 total, 300 valid, 0 invalid
```

### 3.6 批量运行（逐个 case 静态预编译）

```bash
cd /workspace/ttk
/opt/cqh/bin/python3.12 -m ttk kernel \
  -i global_lppool_ttk/global_lp_pool_300.csv \
  -c=true -d=false --pc=1 \
  --plugin global_lppool_ttk/golden.py \
  --proc-no-reuse \
  -o /workspace/reduce0613/lppool0615/ttk_result.csv \
  2>&1 | tee /workspace/reduce0613/lppool0615/ttk_run.log
```

`-c=true` 为每个 case 单独编译匹配的 TilingKey 变体；`-d=false` 关闭动态编译（bf16 有 bug）；`-b=release` 不启用（预编译 .o 变体覆盖有限）。

### 3.7 单独调试一个 case

```bash
cd /workspace/ttk
/opt/cqh/bin/python3.12 -m ttk kernel \
  -i global_lppool_ttk/global_lp_pool_300.csv \
  -t <testcase_name> \
  -c=true -d=false --pc=1 \
  --plugin global_lppool_ttk/golden.py \
  --proc-no-reuse --single-log --dump-on-fail \
  -o /tmp/ttk_single.csv 2>&1 | tail -30
```

### 3.8 给 bf16 单独跑（需要动态编译 input 生成）

bf16 的随机输入生成需要 ml_dtypes，且必须跑多遍让 TTK 输入生成器正确触发：

```bash
cd /workspace/ttk
# bf16 单独 CSV
grep bfloat16 global_lppool_ttk/global_lp_pool_300.csv > /tmp/ttk_bf16.csv

/opt/cqh/bin/python3.12 -m ttk kernel \
  -i /tmp/ttk_bf16.csv \
  -c=true -d=false --pc=1 \
  --plugin global_lppool_ttk/golden.py \
  --proc-no-reuse \
  -o /tmp/ttk_bf16_result.csv
```

### 3.9 分析结果

```bash
python3 -c "
import csv
from collections import Counter
with open('/workspace/reduce0613/lppool0615/ttk_result.csv') as f:
    rows = list(csv.DictReader(f))
prec = Counter(r.get('precision_status') for r in rows)
oob  = Counter(r.get('memory_oob_status') for r in rows)
p100 = sum(1 for r in rows if r.get('cst_precision','') == '100.0%')
print(f'Total: {len(rows)}  PASS: {prec.get(\"PASS\",0)}  FAIL: {prec.get(\"FAIL\",0)}')
print(f'100% precision: {p100}  OOB PASS: {oob.get(\"PASS\",0)}')
"
```

---

## 四、关键文件速查

| 文件 | 说明 |
|------|------|
| `/workspace/ops-nn/pooling/global_lp_pool/op_kernel/arch35/global_lp_pool_kernel.h` | **Kernel 实现**（主线） |
| `/workspace/ops-nn/pooling/global_lp_pool/op_kernel/arch35/global_lp_pool_tiling_data.h` | TilingData 结构 |
| `/workspace/ops-nn/pooling/global_lp_pool/op_host/arch35/global_lp_pool_tiling_arch35.cpp` | Tiling 实现 |
| `/workspace/reduce0613/lppool0615/op_kernel/arch35/global_lp_pool_kernel.h` | Kernel 副本（lppool0615） |
| `/workspace/reduce0613/lppool0615/DESIGN.md` | 设计文档 |
| `/workspace/reduce0613/lppool0615/BUILD_AND_TEST.md` | 构建测试记录 |
| `/workspace/reduce0613/lppool0615/ttk_cases_300.csv` | TTK 300 case CSV |
| `/workspace/reduce0613/lppool0615/ttk_result.csv` | TTK 执行结果 |
| `/workspace/ttk/global_lppool_ttk/golden.py` | Golden 函数 |
| `/workspace/ttk/global_lppool_ttk/global_lp_pool_300.csv` | TTK CSV（源头） |

## 五、Bug 修复清单

| # | 位置 | 症状 | 修复 |
|---|------|------|------|
| 1 | `ProcessAChunk` | 输出恒为 99.0 | 恢复完整 pipeline |
| 2 | `PostElewiseVf` | 编译 segfault / kernel crash | Reg::StoreAlign 直写 outPtr + VEC_SCOPE 外分支 |
| 3 | `ReduceSumOnTmp0` | 输出数值错误 | RA→AR pattern, shape {R,A}→{A,R} |
| 4 | `ReduceSumOnTmp0` | 多 chunk 累加错（latent） | dst 偏移到 treeDepth_*lvlStride |
| 5 | `Init` 参数 | TTK 编译 const 不匹配 | 参数改为 `const*` |
| 6 | `ProcessAChunk` | 大 R 触发 rLoopCnt>1，partial R chunk 尾部残留旧 |x|^p 值被累计 | 新增 `ZeroRowTailVf`，PreElewiseVf 后清零 tmpBuf 行尾部 |
