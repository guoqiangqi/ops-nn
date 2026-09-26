# LpNormReduce 测试标杆

`golden.py` 为 Kernel/GEIR 共用的 TestSpec，注册 `lp_norm_reduce` 和 `LpNormReduce`。
不注册 ACLNN：上库算子没有公开 ACLNN 接口。

CPU golden 采用独立 NumPy 公式，使用 FP64 中间计算；返回收到的输入 dtype。
最新 TTK 在 `mix_tolerance` 和 `cross_check` 下会提升输入：FP16/BF16 → FP32、
FP32 → FP64。本实现保留提升后的输出精度，不按原始设备 dtype 向下转换。
直接调用 golden 而不经过 TTK 时，需要由调用方传入提升后的输入，才能获得高精度输出。

Torch 竞品使用原生 abs/pow/sum/amax/amin 组合，与 CPU golden 数值计算独立。
FP16/BF16 的幂运算及归约中间过程提升 FP32，最终输出恢复输入 dtype，符合算子规格；
不模拟 NPU 分块、补偿算法或归约树。竞品与 golden 仅共用属性合法性和轴归一化逻辑。

两条路径均遵循 reduce-only 语义：不做最终开根、不使用 epsilon。
负轴先检查范围再归一化，重复轴去重；无穷哨兵的空归约域报错。
保留 IEEE 特殊值传播，不添加 epsilon 或截断输出。

## TTK 使用

通过 `--plugin` 显式指定本目录或其中的 `golden.py`，避免加载旧工作目录的副本。
用例 `op_name` 必须与上述注册名一致。默认使用官方 `mix_tolerance`，不覆盖阈值；
三方验证用 `--compare cross_check`，并配置有效的竞品环境。
每次 TTK 执行必须显式 `--pc=1`。不要将开发包 ACLNN 历史结果作为当前 GEIR 接口验收。

## CPU 定向检查

从 ops-nn 根目录执行（将 `/path/to/ops-test-kit` 替换为当前 TTK 仓库）：

```bash
PYTHONPATH=/path/to/ops-test-kit TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 \
python3 norm/lp_norm_reduce/tests/golden/test_golden.py -v
```

依赖 NumPy、Torch、ml-dtypes 和当前 TTK 的 Python 依赖。
检查涉及 TTK 插件发现、判据解析和真实 Promote 上下文，以及公式分支、重复/负轴、
非法属性、空张量、标量、非连续输入、BF16、NaN/Inf、大整数 p 和低精度幂下溢。
这些 CPU 检查不是 NPU 精度或 GPU 性能验收；后续验证必须单独记录。

历史标杆曾修改竞品中间精度和默认比较标准，不能直接将更早的三方精度/性能结果标为本标杆结果。

## 仓内冒烟资产

`../st/smoke.csv` 是 12 条定向用例，覆盖三种 dtype、有限/无穷 p、重复/负轴、
标量、空归约域、空非归约维和多核分组候选形状。输入选择可精确表达的常数，
用于验证构建绑定与发布态可调用性，不替代随机泛化或三方精度验收。
分组是否真正命中必须以结果中的 tiling key 为准，不能仅凭用例名认定。
当前 TTK Kernel 输入生成会将标量物化为 `(1,)`，因此冒烟的标量用例使用
`keepdim=False`，不能将其宣称为原生 rank-0/keepdim=True 图推导覆盖；后者需显式 GE 图验证。

从 ops-nn 根目录运行全部 CPU 资产检查：

```bash
PYTHONPATH=/path/to/ops-test-kit TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 \
python3 -m unittest discover -s norm/lp_norm_reduce/tests/golden -p 'test_*.py' -v
```

TTK 在其仓库目录运行，先配置对应 CANN。冒烟必须单进程、关闭 JIT：

```bash
python3 -m ttk kernel -i /path/to/ops-nn/norm/lp_norm_reduce/tests/st/smoke.csv \
  --plugin /path/to/ops-nn/norm/lp_norm_reduce/tests/assets/golden.py \
  --pc=1 -d=false -b=release --task-prof=false --warmup=false --run=1 -o kernel_smoke_result.csv
python3 -m ttk geir -i /path/to/ops-nn/norm/lp_norm_reduce/tests/st/smoke.csv \
  --plugin /path/to/ops-nn/norm/lp_norm_reduce/tests/assets/golden.py \
  --pc=1 -b=release --task-prof=false -o geir_smoke_result.csv
```

这些资产包含 CPU golden/注册检查和设备 ST CSV，尚不是 C++ Host/Kernel UT。
不要按“四通路”模板添加并不存在的 ACLNN/E2E 接口或虚构相关通过记录。
