# Shrink 算子加固修复明细（带代码片段）

> 依据 cann/ops-nn#7653：Shrink 长尾算子加固整改 + 支持 ascend350 平台。
> 两轮全量验证（静态检查 + ST 用例生成/评审/自验证 + 上板 TTK，Ascend950PR/arch35）发现 35 项问题，本 PR 完成全部 7 项 P1 与 19 项算子侧 P2；PR 评审复核修复 2 项；并新增 ascend350 平台适配。

## 一、P1 修复（第一轮验证 4 项）

### 1.1 FR-01 零元素 Tiling 退化——空 Tensor 全部 INVALID_TILING

**现象**：8 条空 Tensor 用例（`Shrink_L0_empty_030~033`、`L1_empty_177~180`）三模式全部 `INVALID_TILING`，设备未启动。根因：`totalIdx==0` 时零值公式使 `blockFactor/usedCoreNum/ubFactor` 均为 0 并 `SetBlockDim(0)`，与 aclnn 文档"self/out 支持空 Tensor"冲突。

**修复前**（`shrink_tiling_arch35.cpp`）：

```cpp
tiling->totalNum = totalIdx;
tiling->blockFactor = CeilDiv(totalIdx, coreNum);   // totalIdx=0 → 0
int64_t usedCoreNum = CeilDiv(totalIdx, tiling->blockFactor);  // CeilDiv(0,0)
...
context->SetBlockDim(usedCoreNum);                  // SetBlockDim(0) → 拒绝执行
```

**修复后**——tiling 新增空分支（对齐仓内 celu 惯例）：

```cpp
// 空 Tensor（totalIdx==0）：零元素输出无需启动计算，但 blockFactor/usedCoreNum/ubFactor
// 按零值公式会得出 0 并以 SetBlockDim(0) 拒绝执行（TTK 判 INVALID_TILING），与
// aclnn 通路文档声明 self/out 支持空 Tensor 冲突。按仓库惯例（celu 等）单核空跑。
if (totalIdx == 0) {
    tiling->totalNum = 0;
    tiling->blockFactor = 0;
    tiling->lambd = (lambd < 0.0f) ? 0.0f : lambd;
    tiling->bias = bias;
    tiling->ubFactor = 0;
    context->SetBlockDim(1);
    ASCENDC_TPL_SEL_PARAM(context, 0);
    return ge::GRAPH_SUCCESS;
}
```

**修复后**——kernel `Init` 同款守卫跳过 buffer 初始化（`shrink.h`）：

```cpp
// 空 Tensor 分支：tiling 置零（totalNum/blockFactor/ubFactor==0，SetBlockDim(1) 单核空跑），
// 跳过 buffer 初始化，Process 由 blockLength_<=0 直接返回。
if (tilingData->totalNum == 0 || tilingData->blockFactor == 0 || tilingData->ubFactor == 0) {
    blockLength_ = 0;
    ubLength_ = 0;
    return;
}
```

**验证**：上板 BlockDim=1，空用例三模式精度全 PASS（修复前 0/8）。

### 1.2 FR-02 aclnn 标量 dtype 未校验——int32 lambd 被接受执行

**现象**：文档承诺 lambd 非法 dtype 返回 161002，实测 `int32 lambd=907` 通过第一段接口并计算成功（L2 负例 constraint_010）。

**修复后**（`aclnn_shrink.cpp` `CheckDtypeValid`）：

```cpp
// lambd/bias 参数表声明为 FLOAT 标量，非 FLOAT dtype（如 int32）按文档须返回 161002，
// 不可隐式转换参与计算（CanCast 会放行整型，不适用于此处的强类型约束）。
if (lambd->GetDataType() != DataType::DT_FLOAT || bias->GetDataType() != DataType::DT_FLOAT) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "lambd and bias dtype must be float32, but lambd is [%s], bias is [%s].",
            ToString(lambd->GetDataType()).GetString(), ToString(bias->GetDataType()).GetString());
    return false;
}
```

**验证**：constraint_010 现按 161002 拒绝（修复前被接受并执行）。

### 1.3 FR-03 OpDef 属性未声明可选——三处不一致

**现象**：安装包 op-info 记录 `attr_lambd/attr_bias` 为 `required/无默认值`，与 REG_OP 默认值（proto `.ATTR(lambd, Float, 0.5)`）及省略属性的语义冲突。

**修复后**（`shrink_def.cpp`）：

```cpp
// 可选属性：与 shrink_proto.h 的 .ATTR(lambd, Float, 0.5) 默认值语义一致，
// 省略属性时按默认值执行（安装包 op-info 亦须记录为带默认的可选项）。
this->Attr("lambd").AttrType(OPTIONAL).Float(0.5f);
this->Attr("bias").AttrType(OPTIONAL).Float(0.0f);
```

**验证**：新包 op-info `attr_lambd = {"defaultValue": "0.5", "paramType": "optional", ...}`（旧包 `required` 无默认值）。

### 1.4 FR-04 TilingKey 编码运算 dtype——违反工程规范

**现象**：`ASCENDC_TPL_DATATYPE_DECL(D_T_X, ...)` 把 fp16/fp32 编码进 TilingKey，违反"TilingKey 仅编码整型调度维度"规范（同仓 hard_shrink/relu6 已按规范改造）。

**修复前**（`shrink_tiling_key.h`）：

```cpp
ASCENDC_TPL_ARGS_DECL(Shrink, ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT16, C_DT_FLOAT, ASCENDC_TPL_INPUT(0)),
                      ASCENDC_TPL_UINT_DECL(BUFFER_MODE, 8, ASCENDC_TPL_UI_LIST, 0, 1));
```

**修复后**——仅保留 BUFFER_MODE，dtype 由构建系统按 def 的 DataType 列表注入 `DTYPE_INPUT_X` 宏：

```cpp
ASCENDC_TPL_ARGS_DECL(Shrink, ASCENDC_TPL_UINT_DECL(BUFFER_MODE, 8, ASCENDC_TPL_UI_LIST, 0, 1));
```

**修复后**（`shrink_apt.cpp`）——入口改用注入宏：

```cpp
template <int BUFFER_MODE>
__global__ __aicore__ void shrink(GM_ADDR self, GM_ADDR out, [[maybe_unused]] GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ShrinkTilingData);
    GET_TILING_DATA_WITH_STRUCT(ShrinkTilingData, tilingData, tiling);
    NsShrink::Shrink<DTYPE_INPUT_X, BUFFER_MODE> op;
    op.Init(self, out, &tilingData);
    op.Process();
}
```

**修复后**（`shrink_tiling_arch35.cpp`）——SEL_PARAM 去掉 dtype 参数（含空分支处）：

```cpp
ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(useDoubleBuffer));
```

**验证**：上板 fp16→`Shrink_65fe54bd…`、float32→`Shrink_30d3847f…` 双实例按新 Key（仅 0/1）正确派发，6/6 精度 PASS。

## 二、P1 修复（第二轮回归 3 项）

### 2.1 REV-P1-DTYPE aclnn self/out dtype 一致性未落实

**现象**：文档声明不一致返回 161002，实测 `self=float32、out=float16` 被接受并静默 Cast 降精度输出（cross_check rmse=3.15 判失败）；UT case_3/4 反向断言成功。

**修复后**（`aclnn_shrink.cpp` `CheckDtypeValid`）：

```cpp
// 公开契约（aclnnShrink.md/README）：out 的 dtype 必须与 self 一致，不一致返回 161002；
// 不做隐式 Cast 降精度输出。
if (self->GetDataType() != out->GetDataType()) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dtype of self and out must be the same, but self is [%s], out is [%s].",
            ToString(self->GetDataType()).GetString(), ToString(out->GetDataType()).GetString());
    return false;
}
```

**同步修正 UT**（`test_aclnn_shrink.cpp` case_3/4）：

```cpp
// 公开契约：out 的 dtype 必须与 self 一致（aclnnShrink.md 161002），fp16 输入配 fp32 输出须拒绝
aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
```

**验证**：op_api UT 6/6，混合 dtype 拒绝路径生效。

### 2.2 REV-P1-COPY Kernel GM 搬运误用 DataCopyPad+DataCopyParams

**现象**：4 元素花括号实参只能匹配 `DataCopyParams`（blockLen 为 uint16），即 SAFE.05 禁止的组合；一旦单次搬运超 65535 字节或引入非零 stride 即静默截断/少搬。

**修复前**（`shrink.h` `CopyIn/CopyOut`）：

```cpp
// byteLen is uint16_t (max 65535); Tiling ensures currentNum * sizeof(T) <= 65535
DataCopyPad(inLocal, gmIn_[progress * ubLength_], {1, static_cast<uint16_t>(currentNum * sizeof(T)), 0, 0},
            {false, 0, 0, 0});
```

**修复后**——5 参 `DataCopyExtParams`（blockLen uint32 + 显式 rsv=0）：

```cpp
// DataCopyPad 须配 DataCopyExtParams（5 参显式 rsv=0，blockLen 为 uint32）；
// DataCopyPad+DataCopyParams 组合违反 A5/A6 API 硬约束（blockLen uint16 截断风险）。
DataCopyPad(inLocal, gmIn_[progress * ubLength_],
            {1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0}, {false, 0, 0, 0});
```

**验证**：新二进制上板 6/6 精度 PASS、内存越界检查 OK、空 Tensor 用例回归正常。

### 2.3 REV-P1-LOG InferShape 失败无诊断

**现象**：三个空指针分支裸返回 `GRAPH_FAILED`，用户无法区分输入/输出 shape 缺失。

**修复后**（`shrink_infershape.cpp`，顺带合并空 Tensor 与正常透传路径）：

```cpp
const gert::Shape* inputShape = context->GetInputShape(0);
if (inputShape == nullptr) {
    OP_LOGE(context->GetNodeName(), "Shrink: the input shape of input_x is null; the InferShape context is incomplete");
    return ge::GRAPH_FAILED;
}

gert::Shape* outputShape = context->GetOutputShape(0);
if (outputShape == nullptr) {
    OP_LOGE(context->GetNodeName(),
            "Shrink: the output shape slot of output_y is null; the InferShape context is incomplete");
    return ge::GRAPH_FAILED;
}

*outputShape = *inputShape;
```

## 三、P2 代码修复

### 3.1 REV-P2-RANKBIN 秩 9 各通路行为不一致

**现象**：9 维输入 DYN/CST 被编译期 para_check（E80012）拒绝，但 BIN 复用与 aclnn 路径绕过执行成功。

**修复后**——tiling 显式秩校验（`shrink_tiling_arch35.cpp`）：

```cpp
// 秩上界统一在 tiling 显式校验：DYN/CST 已由编译期 para_check(E80012, max_value=8) 拒绝，
// BIN 复用与 aclnn 图执行路径绕过编译期检查，须在此统一拒绝（秩 0 标量合法）。
constexpr int64_t MAX_ND_RANK = 8;
OP_CHECK_IF(input->GetStorageShape().GetDimNum() > MAX_ND_RANK,
            OP_LOGE(context, "Shrink: rank of input_x must not exceed %lld (ND), got %lld", ...),
            return ge::GRAPH_FAILED);
```

**修复后**——aclnn 一段校验（`aclnn_shrink.cpp` `CheckShape`）：

```cpp
// ND 输入秩上界 8（与 README/tiling 一致；秩 0 标量合法），越界按文档返回 161002
constexpr int64_t MAX_ND_RANK = 8;
if (self->GetViewShape().GetDimNum() > MAX_ND_RANK) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rank of self must not exceed %lld (ND), got [%lld].", ...);
    return false;
}
```

### 3.2 REV-P2-THIRDPARTY 三方标杆与 golden 同实现

**现象**：golden 四入口共用 `_shrink_where`，cross_check 三方误差恒为 0，无法发现 golden 对公开公式的转写偏差。

**修复后**——三方标杆改用独立的符号分解写法（`golden.py`）：

```python
def _shrink_sign_decomposed(x_t, lambd, bias):
    """三方标杆的独立写法实现（区别于 golden 的嵌套 where）。

    三区语义改用符号分解：|x| > lambd 时 y = x - sign(x)*bias
    （正区即 x-bias、负区即 x+bias），否则死区 0。
    """
    lambd_t = torch.as_tensor(lambd, dtype=x_t.dtype, device=x_t.device)
    bias_t = torch.as_tensor(bias, dtype=x_t.dtype, device=x_t.device)
    outside = x_t.abs() > lambd_t
    return torch.where(outside, x_t - torch.sign(x_t) * bias_t, torch.zeros_like(x_t))
```

**验证**：fp32/fp16 ×（随机 4096 + NaN/±inf/±0/次正规/边界等值/inf-bias）两写法逐位一致；并补独立写法后与 ONNX 参考实现 `np.where(x>lambd, x-bias, np.where(x<-lambd, x+bias, 0.0))` 逐位对照通过。

### 3.3 REV-P2-NAN 非有限值语义未公开定义

**修复**（README 约束说明 + aclnnShrink.md 参数说明，按内核实际行为口径）：

```markdown
- 非有限值语义（与内核实现一致）：NaN 输入两侧阈值比较均为假，按死区输出 0（不按 IEEE 传播 NaN）；
  +inf/-inf 输入分别落入正区/负区，输出为 `x-bias`/`x+bias` 的 IEEE 算术结果（bias=0 时输出 ±inf）。
  `lambd = +inf` 时全部输入落入死区输出 0（含 ±inf 输入，严格比较 inf>inf 为假）。
  `bias = ±inf` 时活跃区按 IEEE 算术计算：有限输入输出相应 ±inf；±inf 输入构成 inf∓inf 时输出 NaN
  （算术产生的 NaN 会传播到输出，区别于 NaN 输入的死区 0）。
```

**依据链**：内核 `Compares` 双 mask 落空走 `Select` 零分支 ↔ DESIGN.md §5.2"golden 用 torch.where 对齐硬件" ↔ ONNX 参考实现逐位一致 ↔ 上板 138 条 NaN/±inf 行判 pass。

### 3.4 FR-12 Host UT 0 用例根因修复 + 新增 InferShape UT

**根因**：`tests/ut/op_host/CMakeLists.txt` 被误写为目录遍历模板，从未注册测试源。

**修复后**（按 celu 模式）：

```cmake
file(GLOB CURRENT_DIR RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(UT_TEST_ALL OR OP_HOST_UT)
    add_modules_ut_sources(HOSTNAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    add_modules_ut_sources(HOSTNAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
endif()
```

**新增** `test_shrink_infershape.cpp`（5 例：fp16/fp32/标量/空 Tensor/高秩，验证输出 shape 逐维透传）：

```cpp
static void RunInferShape(gert::Shape& inputShape, gert::Shape& outputShape, ge::DataType dtype,
                          const gert::Shape& expectedShape)
{
    ShrinkProtoTest::SetPlatform();
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Shrink")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&inputShape})
                      .OutputShapes({&outputShape})
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    AssertShapeEquals(holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0), expectedShape);
}

TEST_F(ShrinkProtoTest, shrink_infershape_empty_test)
{
    gert::Shape inputShape = {2, 0, 3};   // 空 Tensor 传播
    gert::Shape outputShape = {};
    RunInferShape(inputShape, outputShape, ge::DT_FLOAT16, inputShape);
}
```

**验证**：官方 UT 通路 0 → **5/5 PASSED**。

### 3.5 FR-13/19/20、REV-P2-DOCEXAMPLE 样例与文档示例

**修复后**（`examples/test_aclnn_shrink.cpp` 与 `docs/aclnnShrink.md` 内嵌示例同步）：

```cpp
int main(int argc, char** argv)
{
    // deviceId 可由命令行参数指定（如 ./test_aclnn_shrink 6），缺省为 0；
    // 亦可用环境变量 ASCEND_RT_VISIBLE_DEVICES 把逻辑设备映射到物理设备
    int32_t deviceId = (argc > 1) ? static_cast<int32_t>(strtol(argv[1], nullptr, 10)) : 0;
    ...
    // 创建lambd aclScalar（原注释误写 aclTensor）
    lambd = aclCreateScalar(&lambdValue, aclDataType::ACL_FLOAT);
    CHECK_RET(lambd != nullptr, LOG_PRINT("aclCreateScalar(lambd) failed.\n"); return 1);  // 原: return ret 复用成功值 0
```

### 3.6 资料一致性（FR-05~11/14/22、REV-P2-DOCRANK）

- README 参数表按 def 定义序重排；lambd<0 分通路语义（图模式 tiling 钳位 / aclnn 161002）
- aclnnShrink.md：161001 行补 bias；161002 增加 self/out dtype、格式一致与秩越界条目；self 参数补秩范围（0~8）、-1/-2 动态标记透传、容量约束；lambd/bias 补 FLOAT 强类型与 +inf/-inf 行为；样例构建命令
- `shrink_proto.h` 输出注释 `y:` → `output_y:`
- 风格：`framework/CMakeLists.txt` 换 OAT 标准许可证头、golden.py 许可证逗号、CRLF 混合行尾统一、3 处行尾空格与 8 处 EOF——pre-commit 钩子实测全 PASS

## 四、PR 评审复核修复（2 项）

### 4.1 UT 夹具访问控制（protected 被自由函数访问）

**现象**：`SetPlatform()` 声明于夹具 `protected:` 段，却被命名空间作用域自由函数 `RunInferShape` 调用——标准 C++ 下 `GCC/Clang` 报 `'is protected within this context'`。此前仅因 UT 构建统一注入 `-fno-access-control -w` 被掩盖（最小复现确认）。

**修复后**：

```cpp
class ShrinkProtoTest : public testing::Test {
public:
    // public：SetUp/TearDown/SetPlatform 需被命名空间作用域的 RunInferShape/
    // AssertShapeEquals 自由函数调用；UT 构建的 -fno-access-control 会掩盖
    // protected 违例，此处按标准 C++ 显式开放访问。
    static void SetUpTestCase() { ... }
```

**验证**：用编译数据库提取原始命令、去除 `-fno-access-control`/`-w` 的严格模式独立编译通过；UT 5/5 回归。

### 4.2 golden aclnn 通路入参未归一化、出口类型分叉

**现象**：`aclnn_shrink_golden`/`AclnnShrinkReference` 把入参 `self` 未经归一化直交 `_shrink_where`——TTK 若按 host 惯例传 `numpy.ndarray`，`numpy.dtype` 直入 `torch.as_tensor` 抛 TypeError；且 kernel golden 出口 numpy 而 aclnn golden 出口 torch，两通路分叉。

**修复后**（`golden.py`）——统一归一化助手 + 出口约定：

```python
def _to_cpu_tensor(x):
    """入参归一化：torch.Tensor → detach().cpu()；其余（numpy 等）→ from_numpy。"""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    return torch.from_numpy(numpy.asarray(x))

def aclnn_shrink_golden(self, lambd, bias, out=None, **kwargs):
    del out
    result = _shrink_where(_to_cpu_tensor(self), lambd, bias)
    return [result.numpy()]     # 出口与 kernel golden 统一为 numpy
```

**验证**：numpy/torch 双入参 × 四入口、lambd<0 钳位、bind_params 服务端绑定契约全部通过。

## 五、TTK golden 验证插件（新增 `tests/assets/golden.py`）

双角色 + 双写法对照（注册节选）：

```python
# 双拼写注册：opInterface 名（TTK kernel/geir 通路按 CSV op_name 精确匹配）
# 与 GE 算子类型名（生成侧 op_name 拼写）均可直接解析
__spec__ = {
    "shrink": "ShrinkKernelTestSpec",
    "Shrink": "ShrinkKernelTestSpec",
    "aclnnShrink": "AclnnShrinkTestSpec",
}

_TOL = {"float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"}}
```

演进修复 2 项：
- **XPU 三方腿 KeyError('self')**：TTK 服务端 `bind_params` 对绑定方法的 `**kwargs` 不投递名为 `self` 的输入（与实例槽冲突保护），`__call__` 改为按 API 形参名显式声明 `(_impl, self, lambd=0.5, bias=0.0, out=None, **kwargs)`（用真实 `bind_params` 离线验证）
- **入参/出口约定**：见 4.2

## 六、ascend350 平台适配（关联 issue #7653 第 2 项）

```cmake
# activation/shrink/CMakeLists.txt
set(SUPPORT_COMPUTE_UNIT "ascend950" "ascend350")
set(SUPPORT_TILING_DIR "arch35" "arch35")
```

```cpp
// op_host/shrink_def.cpp
this->AICore().AddConfig("ascend950", aicoreConfig);
// ascend350 与 ascend950 同为 dav_3510（arch35）架构，共享 arch35 tiling 与内核
this->AICore().AddConfig("ascend350", aicoreConfig);
```

**验证**：`build.sh --pkg --soc=ascend350 --ops=shrink` 通过，包内含 fp16/fp32 双 dtype 二进制（`Shrink_65fe…`/`Shrink_30d3…`，与 950 同名，印证架构共享）、`shrink_apt.json` binList 2 条、`aic-ascend350-ops-info.json`（optional 属性带默认值）；950 构建与双 UT 回归通过。

## 七、验证汇总

| 轮次 | 上板数字 | 结论 |
|---|---|---|
| 第一轮（基线） | Kernel 503×3 / GEIR 184 / ACLNN 508 / 确定性 47 | 发现 22 项（4 P1 + 18 P2），空 Tensor 8 例失败定位 FR-01 |
| 第二轮（修复回归） | Kernel 495×3 / GEIR 156 / ACLNN 480 / 确定性 25/25 / 负例 57 行 | **零残留**——上轮修复全部回归通过；新发现 13 项（3 P1 + 10 P2）为更深审查层 |
| UT/构建 | ophost 5/5、opapi 6/6、pre-commit 全 PASS、950/350 双平台构建 | 逐项见上文各节 |
| 第四轮（最新代码 596ebb305 完整回归） | 运行中（validation-runs/shrink-4-20261029-104000） | 覆盖 ascend350 适配与 PR 评审修复 |

**提交链**（分支 `Shrink`，rebase 至 upstream/master `754a2ee91`）：
`3a4c69f6c`(P1×3) → `040c3a6c9`(FR-04) → `ae2e5718c`(P2) → `b711e803e`(风格) → `792e3407b`(二轮 P1×3) → `c7b120fe8`(秩校验) → `57e59d423`(文档示例) → `0c557008a`(三方独立写法) → `5b7cf0d53`(NaN 语义) → `b735a8135`(PR 评审修复) → `596ebb305`(ascend350)
