# SPEC — LpNormReduceV2

> 来源：SE 需求分析文档
> `req_analysis_result/LpNormReduceV2/req_analysis.md`（已冻结数学语义），
> 并与已真机验证的 ops-nn 交付（`norm/lp_norm_reduce_v2/`，71+27 用例）逐项对齐。
> 本文件为 Stage 2 golden 生成的 machine contract 事实源。

## 1. Scope

LpNormReduceV2 是 Lp 范数两步计算（LpNormReduceV2 → LpNormUpdateV2）的归约段 L0 子算子：

- `y = Σ|x|^p`，沿 `axes` 归约（`axes` 为空列表时对全部维度归约；负轴按 `axis + rank` 折算）
- `p = 0`：非零元素计数 `y = Σ[x ≠ 0]`
- `p = ±inf`：最大/最小绝对值 `y = max|x| / min|x|`；Float 属性无法稳定携带 ±inf，
  全链路统一编码为 `2147483647.0 / -2147483648.0`
- 一般 `p > 0`（整数 [3,15]、非整数、大整数）：幂求和，非特殊 p 按 `exp(p·ln|x|)` 计算
- 本算子不做 1/p 开方；`epsilon` 不参与计算（与 LpNormUpdateV2 家族签名对齐保留）
- `keepdim` 仅影响输出 shape（归约维保留为 1 或删除），不影响数值

## 2. Tensor Contract

| 方向 | 名称 | 形状 | dtype | 说明 |
|---|---|---|---|---|
| 输入 | `x` | 任意 rank（[0,8]） | fp16/fp32/bf16 | ND 连续输入 |
| 输入 | `axes` | 任意长度 int64 向量 | int64 | 归约轴（可为负；golden 内空向量等价全轴） |
| 输出 | `y` | 由 axes+keepdim 推导 | 同 x | GM 上为 outer*inner 连续元素 |

## 3. 数值语义

- fp16/bf16 输入在参考实现中升 fp32 计算后按输出 dtype 还原（bf16 最近偶舍入）
- NaN：sum/max/min 传播 NaN；`p=0` 时 NaN 计为非零（1）；±0 计为零
- ±inf 输入：按 IEEE 语义传播（如 `+inf` 输入的 `|x|²` 为 `+inf`）
- 确定性：固定归约顺序，无跨核自由序累加

```json machine-contract
{
  "schema_version": 1,
  "op_name": "lp_norm_reduce_v2",
  "formula": "y = reduce_along_axes(|x|^p); axes==[] reduces all dims; negative axis folds by +rank(x); keepdim only affects output shape; p==0 -> count(x!=0); p==+inf_sentinel(2147483647.0) -> max|x|; p==-inf_sentinel(-2147483648.0) -> min|x|; other p>0 -> sum(|x|^p) with non-special p computed as exp(p*ln|x|); no 1/p root and no epsilon in this reduce stage",
  "supported_dtypes": ["float32", "int64", "float16", "bfloat16"],
  "inputs": [
    {
      "name": "x",
      "shape": ["..."],
      "dtype": "float32",
      "value_range": [-4.0, 4.0]
    },
    {
      "name": "axes",
      "shape": ["..."],
      "dtype": "int64",
      "value_range": [-8, 7]
    }
  ],
  "outputs": [
    {
      "name": "y",
      "shape": ["..."],
      "dtype": "float32",
      "value_range": [-1e38, 1e38]
    }
  ],
  "default_params": {
    "p": 2.0,
    "keepdim": false,
    "epsilon": 1e-12
  },
  "tolerance": {
    "atol": 1e-3,
    "rtol": 1e-3
  },
  "dynamic_axes_ranges": {},
  "shape_constraints": [
    "rank(x) in [0, 8]; axes entries in [-rank, rank); duplicate axes deduplicated (first occurrence)",
    "normalized axes must form one contiguous segment of x's dims (ops-nn kernel layout constraint); empty axes list equals all dims",
    "every reduce-dim length must be positive (R > 0): p=+-inf has no unit element on an empty reduce set",
    "p >= 0 or the -inf sentinel -2147483648.0; negative p other than the sentinel is rejected",
    "+-inf p is encoded as 2147483647.0 / -2147483648.0 (Float attr serialization convention)",
    "output dtype equals input dtype; fp16/bf16 accumulate in fp32 internally and round-to-nearest-even on output",
    "y holds outer*inner contiguous elements on GM regardless of keepdim (keepdim changes only the logical shape)",
    "NaN propagates through sum/max/min; NaN counts as nonzero for p==0; both +-0 count as zero"
  ],
  "p0_cases": [
    {
      "name": "p2_default_suffix",
      "params": {"p": 2.0, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [128, 300], "axes": [1]},
      "output_shapes": {"y": [128]}
    },
    {
      "name": "p2_rmsnorm_like_fp16",
      "params": {"p": 2.0, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [64, 4096], "axes": [1]},
      "output_shapes": {"y": [64]},
      "input_dtypes": {"x": "float16", "axes": "int64"},
      "output_dtypes": {"y": "float16"}
    },
    {
      "name": "p2_gradclip_allreduce",
      "params": {"p": 2.0, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [16, 1536], "axes": [2]},
      "output_shapes": {"y": []}
    },
    {
      "name": "p2_groupnorm_suffix3",
      "params": {"p": 2.0, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [4, 6, 5, 9], "axes": [3]},
      "output_shapes": {"y": [4]}
    },
    {
      "name": "p2_middle_axis_bf16",
      "params": {"p": 2.0, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [8, 40, 7], "axes": [1]},
      "output_shapes": {"y": [8, 7]},
      "input_dtypes": {"x": "bfloat16", "axes": "int64"},
      "output_dtypes": {"y": "bfloat16"}
    },
    {
      "name": "p1_abssum",
      "params": {"p": 1.0, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [33, 129], "axes": [1]},
      "output_shapes": {"y": [33]}
    },
    {
      "name": "p0_count",
      "params": {"p": 0.0, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [33, 129], "axes": [1]},
      "output_shapes": {"y": [33]}
    },
    {
      "name": "pgen_fractional",
      "params": {"p": 3.5, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [65, 200], "axes": [1]},
      "output_shapes": {"y": [65]}
    },
    {
      "name": "pinf_sentinel",
      "params": {"p": 2147483647.0, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [33, 129], "axes": [1]},
      "output_shapes": {"y": [33]}
    },
    {
      "name": "pneginf_sentinel",
      "params": {"p": -2147483648.0, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [33, 129], "axes": [1]},
      "output_shapes": {"y": [33]}
    },
    {
      "name": "keepdim_true_middle",
      "params": {"p": 2.0, "keepdim": true, "epsilon": 1e-12},
      "input_shapes": {"x": [8, 40, 7], "axes": [1]},
      "output_shapes": {"y": [8, 1, 7]}
    },
    {
      "name": "nan_inf_specials_p2",
      "params": {"p": 2.0, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [64, 129], "axes": [1]},
      "output_shapes": {"y": [64]},
      "input_special_values": {"x": ["nan", "-inf", "+inf"]}
    },
    {
      "name": "fp16_p2_long_r",
      "params": {"p": 2.0, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [4, 5000], "axes": [1]},
      "output_shapes": {"y": [4]},
      "input_dtypes": {"x": "float16", "axes": "int64"},
      "output_dtypes": {"y": "float16"}
    },
    {
      "name": "p1_negative_axes",
      "params": {"p": 1.0, "keepdim": false, "epsilon": 1e-12},
      "input_shapes": {"x": [4, 6, 5, 9], "axes": [2]},
      "output_shapes": {"y": [4, 9]}
    }
  ]
}
```

## 4. 说明

- `p2_gradclip_allreduce` 的 `axes` 为 `[0, 1]`（显式全轴），与空 axes 列表数学等价
  （contract 的 shape 约束禁止 0 长维度，故全归约以显式全轴表达）。
- `p1_negative_axes` 的 `axes` 为 `[-3, -2]`（负轴折算为轴 1、2）。
- `pinf_sentinel` / `pneginf_sentinel` 的 p 值为家族约定的 ±inf 编码。
