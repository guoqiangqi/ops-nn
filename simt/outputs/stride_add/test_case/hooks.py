"""
stride_add 算子 Hook 实现

约束来源：operator_spec.yaml blackbox_constraints
- x1.dtype == x2.dtype == y.dtype（三个输入输出 dtype 必须一致）
- x1.shape = (N, C1_x1, H, W, C0)，C0=16 固定，5D NC1HWC0 格式
- x2.shape = (N, C1_x2, H, W, C0)，C0=16 固定，C1_x2 可与 x1 不同
- x1.shape[0] == x2.shape[0]（N 维度相同）
- x1.shape[2] == x2.shape[2]（H 维度相同）
- x1.shape[3] == x2.shape[3]（W 维度相同）
- x1.shape[4] == x2.shape[4] == 16（C0 固定为 16）
- y.shape = (N, c1_len, H, W, C0)，C1 维度 = c1_len，其余与 x1 相同
- x1_c1_offset.value: Int, 取值范围 [0, C1_x1 - c1_len]
- x2_c1_offset.value: Int, 取值范围 [0, C1_x2 - c1_len]
- c1_len.value: Int, 取值范围 [1, min(C1_x1 - x1_c1_offset, C1_x2 - x2_c1_offset)]
- x1_c1_offset + c1_len <= C1_x1（x1 切片不越界）
- x2_c1_offset + c1_len <= C1_x2（x2 切片不越界）
"""

from typing import Dict, List, Any
import random


C0 = 16  # NC1HWC0 格式的 C0 固定值


class OperatorHooks:

    def derive_dtype(self, context: Dict[str, Any]) -> Dict[str, Any]:
        result = {}
        x1_dtype = context.get("x1.dtype")
        if x1_dtype:
            # @constraint: x1.dtype == x2.dtype == y.dtype
            result["x2.dtype"] = x1_dtype
            result["y.dtype"] = x1_dtype
        return result

    def derive_scalar_value(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成 x1_c1_offset、x2_c1_offset、c1_len 属性值。
        同时确定 x2 的 C1 维度大小，存入 context 供 derive_shape 使用。

        策略：先确定 c1_len，再确定 offsets，保证 offset + c1_len <= C1_x。
        """
        result = {}
        x1_shape = context.get("x1.shape")
        if not x1_shape or len(x1_shape) != 5:
            return result

        # 强制 C0 = 16
        x1_shape_fixed = list(x1_shape)
        x1_shape_fixed[4] = C0
        # 确保 C1_x1 >= 1
        if x1_shape_fixed[1] < 1:
            x1_shape_fixed[1] = 1

        C1_x1 = x1_shape_fixed[1]
        N = x1_shape_fixed[0]
        H = x1_shape_fixed[2]
        W = x1_shape_fixed[3]

        # 更新 x1.shape 为修正后的值
        result["x1.shape"] = x1_shape_fixed

        # 决定 C1_x2：随机选择与 C1_x1 相同、更大或稍小（但仍够用）
        c1_x2_choices = [C1_x1]
        if C1_x1 >= 2:
            c1_x2_choices.append(C1_x1 + random.randint(1, 4))
        if C1_x1 >= 4:
            c1_x2_choices.append(C1_x1 - random.randint(1, 2))
        C1_x2 = random.choice(c1_x2_choices)
        C1_x2 = max(1, C1_x2)

        # 存入 context 供 derive_shape 使用
        result["x2_c1_dim"] = C1_x2

        # 决定 c1_len：覆盖多种场景
        max_c1_len = min(C1_x1, C1_x2)
        c1_len_candidates = [1]
        if max_c1_len >= 2:
            c1_len_candidates.append(min(2, max_c1_len))
        if max_c1_len >= 4:
            c1_len_candidates.append(max_c1_len // 2)
        if max_c1_len >= 3:
            c1_len_candidates.append(max_c1_len - 1)
        c1_len_candidates.append(max_c1_len)  # 取满
        # 随机选择，但偏向中间值
        c1_len = random.choice(c1_len_candidates)
        c1_len = max(1, min(c1_len, max_c1_len))

        # @constraint: x1_c1_offset.value 取值范围 [0, C1_x1 - c1_len]
        max_x1_offset = C1_x1 - c1_len
        x1_c1_offset = random.randint(0, max(0, max_x1_offset))

        # @constraint: x2_c1_offset.value 取值范围 [0, C1_x2 - c1_len]
        max_x2_offset = C1_x2 - c1_len
        x2_c1_offset = random.randint(0, max(0, max_x2_offset))

        # @constraint: c1_len.value 取值范围 [1, min(...)]
        result["x1_c1_offset.value"] = x1_c1_offset
        result["x2_c1_offset.value"] = x2_c1_offset
        result["c1_len.value"] = c1_len

        return result

    def derive_shape(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        根据 x1.shape、属性值和 x2_c1_dim 推导 x2.shape 和 y.shape。
        derive_scalar_value 已在 derive_shape 之前执行，context 中已有：
        - x1_c1_offset.value, x2_c1_offset.value, c1_len.value
        - x2_c1_dim (C1_x2 的维度大小)
        - x1.shape (已修正 C0=16)
        """
        result = {}
        x1_shape = context.get("x1.shape")
        if not x1_shape or len(x1_shape) != 5:
            return result

        # 确保 x1.shape 的 C0=16
        x1_shape = list(x1_shape)
        x1_shape[4] = C0
        if x1_shape[1] < 1:
            x1_shape[1] = 1

        N = x1_shape[0]
        C1_x1 = x1_shape[1]
        H = x1_shape[2]
        W = x1_shape[3]

        # 更新 x1.shape
        result["x1.shape"] = x1_shape

        # @constraint: x2.shape = (N, C1_x2, H, W, C0)，N/H/W/C0 与 x1 相同
        C1_x2 = context.get("x2_c1_dim", C1_x1)
        C1_x2 = max(1, C1_x2)
        x2_shape = [N, C1_x2, H, W, C0]
        result["x2.shape"] = x2_shape

        # @constraint: y.shape = (N, c1_len, H, W, C0)，C1 维度 = c1_len
        c1_len = context.get("c1_len.value", 1)
        c1_len = max(1, min(c1_len, C1_x1, C1_x2))
        y_shape = [N, c1_len, H, W, C0]
        result["y.shape"] = y_shape

        return result

    def derive_value_range(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        根据 dtype 推导值域范围。
        注意：derive_value_range 在 derive_shape 之后执行，context 中已有 shape 信息。
        """
        result = {}
        dtype = context.get("x1.dtype")

        # @constraint: x1.value_range: float16 正常(-1,1), boundary, inf, nan
        # @constraint: x2.value_range: 同 x1
        if dtype == "float16":
            result["x1.value_range"] = [
                [-1, 1],           # 正常值域
                [0, 65504],        # boundary（fp16 最大值）
                ["inf", "inf"],    # +inf
                ["nan", "nan"],    # NaN
            ]
            result["x2.value_range"] = [
                [-1, 1],
                [0, 65504],
                ["inf", "inf"],
                ["nan", "nan"],
            ]
        elif dtype == "float32":
            result["x1.value_range"] = [
                [-1, 1],           # 正常值域
                [0, 3.4e38],       # boundary（fp32 最大值）
                ["inf", "inf"],    # +inf
                ["nan", "nan"],    # NaN
            ]
            result["x2.value_range"] = [
                [-1, 1],
                [0, 3.4e38],
                ["inf", "inf"],
                ["nan", "nan"],
            ]
        elif dtype == "bfloat16":
            result["x1.value_range"] = [
                [-1, 1],           # 正常值域
                [0, 3.39e38],      # boundary（bf16 最大值）
                ["inf", "inf"],    # +inf
                ["nan", "nan"],    # NaN
            ]
            result["x2.value_range"] = [
                [-1, 1],
                [0, 3.39e38],
                ["inf", "inf"],
                ["nan", "nan"],
            ]

        return result

    def validate_case(self, case: Dict[str, Any]) -> bool:
        """
        校验用例是否满足所有约束。
        """
        # @constraint: x1.dtype == x2.dtype == y.dtype
        x1_dtype = case.get("x1.dtype")
        x2_dtype = case.get("x2.dtype")
        y_dtype = case.get("y.dtype")
        if x1_dtype != x2_dtype or x1_dtype != y_dtype:
            return False

        x1_shape = case.get("x1.shape")
        x2_shape = case.get("x2.shape")
        y_shape = case.get("y.shape")

        if not x1_shape or not x2_shape or not y_shape:
            return False

        if len(x1_shape) != 5 or len(x2_shape) != 5 or len(y_shape) != 5:
            return False

        # @constraint: x1.shape[4] == x2.shape[4] == y.shape[4] == 16 (C0 固定)
        if x1_shape[4] != C0 or x2_shape[4] != C0 or y_shape[4] != C0:
            return False

        # @constraint: N/H/W 维度相同
        if x1_shape[0] != x2_shape[0] or x1_shape[0] != y_shape[0]:
            return False
        if x1_shape[2] != x2_shape[2] or x1_shape[2] != y_shape[2]:
            return False
        if x1_shape[3] != x2_shape[3] or x1_shape[3] != y_shape[3]:
            return False

        # @constraint: y.shape[1] = c1_len
        c1_len = case.get("c1_len.value")
        if c1_len is not None and y_shape[1] != c1_len:
            return False

        # @constraint: c1_len > 0
        if c1_len is not None and c1_len <= 0:
            return False

        # @constraint: x1_c1_offset >= 0
        x1_c1_offset = case.get("x1_c1_offset.value")
        if x1_c1_offset is not None and x1_c1_offset < 0:
            return False

        # @constraint: x2_c1_offset >= 0
        x2_c1_offset = case.get("x2_c1_offset.value")
        if x2_c1_offset is not None and x2_c1_offset < 0:
            return False

        # @constraint: x1_c1_offset + c1_len <= C1_x1
        if x1_c1_offset is not None and c1_len is not None:
            if x1_c1_offset + c1_len > x1_shape[1]:
                return False

        # @constraint: x2_c1_offset + c1_len <= C1_x2
        if x2_c1_offset is not None and c1_len is not None:
            if x2_c1_offset + c1_len > x2_shape[1]:
                return False

        return True

    def derive_branch_shape(self, branch_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        根据分支 ID 返回 shape_spec（shape 约束范围）。
        用于白盒分支驱动的 shape 采样。

        Args:
            branch_id: 分支标识，对应 whitebox_constraints 中的 id
            context: 当前已确定的参数（如 dtype）

        Returns:
            {"shape_spec": {...}, "_constraint": "...", "_value_range": {...}, ...}
        """
        C0 = 16

        if branch_id == "tk_mode0":
            # STRIDE_ADD_MODE_0: 标准模式，5D NC1HWC0 格式
            # 覆盖多种 N/C1/H/W 组合，C0 固定为 16
            # @constraint: x1.shape = (N, C1_x1, H, W, C0)，5D NC1HWC0 格式，C0=16 固定
            # @constraint: x2.shape = (N, C1_x2, H, W, C0)，N/H/W/C0 与 x1 相同
            # @constraint: x1.shape[4] == 16, x2.shape[4] == 16 (C0 固定)
            # @constraint: x1.dim0 == x2.dim0, x1.dim2 == x2.dim2, x1.dim3 == x2.dim3
            return {
                "shape_spec": {
                    "x1": {"ndim": 5, "dims": [(1, 32), (2, 64), (7, 56), (7, 56), (16, 16)]},
                    "x2": {"ndim": 5, "dims": [(1, 32), (2, 64), (7, 56), (7, 56), (16, 16)]},
                },
                "_constraint": "x1.dim0 == x2.dim0, x1.dim2 == x2.dim2, x1.dim3 == x2.dim3",
            }

        elif branch_id == "index_32bit":
            # 32位索引路径: 所有6个参数 ≤ UINT32_MAX
            # 使用适中的 shape，确保 totalElements 和 strides 在 32 位范围内
            # @constraint: totalElements ≤ UINT32_MAX, x1NStride ≤ UINT32_MAX, x2NStride ≤ UINT32_MAX
            # @constraint: hwC0Size ≤ UINT32_MAX, c1Len ≤ UINT32_MAX, perCoreElements ≤ UINT32_MAX
            return {
                "shape_spec": {
                    "x1": {"ndim": 5, "dims": [(1, 16), (4, 64), (7, 56), (7, 56), (16, 16)]},
                    "x2": {"ndim": 5, "dims": [(1, 16), (4, 64), (7, 56), (7, 56), (16, 16)]},
                },
                "_constraint": "x1.dim0 == x2.dim0, x1.dim2 == x2.dim2, x1.dim3 == x2.dim3",
            }

        elif branch_id == "index_64bit":
            # 64位索引路径: 至少一个参数 > UINT32_MAX
            # 使用 x1NStride > UINT32_MAX 触发 64 位路径:
            #   x1NStride = C1_x1 × H × W × C0 = 1024 × 512 × 512 × 16 = 4,294,967,296 > UINT32_MAX ✓
            # 总内存(fp16): (4.3B + 4.3B + 134M) × 2 ≈ 17.5GB < 30GB ✓
            # 仅使用 float16 确保内存可控
            # @constraint: x1NStride > UINT32_MAX → use32Bit=false → uint64_t 路径(512线程)
            return {
                "shape_spec": {
                    "x1": {"ndim": 5, "fixed": [1, 1024, 512, 512, 16]},
                    "x2": {"ndim": 5, "fixed": [1, 1024, 512, 512, 16]},
                },
                "_skip_memory_check": True,
                "_value_range": {
                    "x1.value_range": [[-1, 1]],
                    "x2.value_range": [[-1, 1]],
                },
                "_num_samples": 1,
            }

        elif branch_id == "empty_tensor":
            # 空 tensor: totalElements=0 → needCoreNum=1, perCoreElements=0, kernel fast return
            # 使用 N=0 触发空 tensor 路径
            # @constraint: totalElements=0 → needCoreNum=1, perCoreElements=0
            return {
                "shape_spec": {
                    "x1": {"ndim": 5, "fixed": [0, 4, 7, 7, 16]},
                    "x2": {"ndim": 5, "fixed": [0, 4, 7, 7, 16]},
                },
            }

        elif branch_id == "bf16_promotion":
            # bf16 类型提升路径: bf16→fp32→add→bf16 (if constexpr bfloat16_t branch)
            # 此分支为编译期分支，由 DTYPE_X1 宏自动实例化
            # 覆盖多种 offset/c1_len 组合验证 bf16 类型提升精度
            # @constraint: T == bfloat16_t → bf16→fp32 中间计算→bf16 输出
            return {
                "shape_spec": {
                    "x1": {"ndim": 5, "dims": [(1, 16), (4, 32), (7, 56), (7, 56), (16, 16)]},
                    "x2": {"ndim": 5, "dims": [(1, 16), (4, 32), (7, 56), (7, 56), (16, 16)]},
                },
                "_constraint": "x1.dim0 == x2.dim0, x1.dim2 == x2.dim2, x1.dim3 == x2.dim3",
                "_value_range": {
                    "x1.dtype": "bfloat16",
                    "x2.dtype": "bfloat16",
                },
            }

        return {}

    def generate_special_cases(self, param_def: Dict, shapes_pool: List) -> List[Dict]:
        """
        特殊用例:
        1. c1_len=1 最小输出
        2. c1_len=C1_x1 取满 C1（offset=0）
        3. 不同 C1_x1 和 C1_x2 组合
        4. NaN 输入
        5. Inf 输入
        6. offset 在中间位置
        7. 大 shape 场景
        8. 最小 shape 场景
        """
        special_cases = []

        # 用例1: 最小 c1_len=1，offset=0
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [1, 4, 7, 7, C0],
            "x1.dtype": "float32",
            "x2.shape": [1, 4, 7, 7, C0],
            "x2.dtype": "float32",
            "y.shape": [1, 1, 7, 7, C0],
            "y.dtype": "float32",
            "x1_c1_offset.value": 0,
            "x2_c1_offset.value": 0,
            "c1_len.value": 1,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "minimum_c1_len_offset_zero_fp32",
        })

        # 用例2: c1_len=取满 C1_x1（offset=0）
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [2, 4, 1, 1, C0],
            "x1.dtype": "float16",
            "x2.shape": [2, 4, 1, 1, C0],
            "x2.dtype": "float16",
            "y.shape": [2, 4, 1, 1, C0],
            "y.dtype": "float16",
            "x1_c1_offset.value": 0,
            "x2_c1_offset.value": 0,
            "c1_len.value": 4,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "full_c1_len_offset_zero_fp16",
        })

        # 用例3: 不同 C1_x1 和 C1_x2
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [2, 8, 1, 1, C0],
            "x1.dtype": "float32",
            "x2.shape": [2, 12, 1, 1, C0],
            "x2.dtype": "float32",
            "y.shape": [2, 4, 1, 1, C0],
            "y.dtype": "float32",
            "x1_c1_offset.value": 2,
            "x2_c1_offset.value": 4,
            "c1_len.value": 4,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "different_c1_x1_8_x2_12_fp32",
        })

        # 用例4: NaN 输入（float32）
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [1, 4, 7, 7, C0],
            "x1.dtype": "float32",
            "x2.shape": [1, 4, 7, 7, C0],
            "x2.dtype": "float32",
            "y.shape": [1, 2, 7, 7, C0],
            "y.dtype": "float32",
            "x1_c1_offset.value": 1,
            "x2_c1_offset.value": 0,
            "c1_len.value": 2,
            "x1.value_range": [["nan", "nan"]],
            "x2.value_range": [[-1, 1]],
            "remark": "nan_input_fp32",
        })

        # 用例5: Inf 输入（float16）
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [2, 4, 7, 7, C0],
            "x1.dtype": "float16",
            "x2.shape": [2, 4, 7, 7, C0],
            "x2.dtype": "float16",
            "y.shape": [2, 2, 7, 7, C0],
            "y.dtype": "float16",
            "x1_c1_offset.value": 0,
            "x2_c1_offset.value": 0,
            "c1_len.value": 2,
            "x1.value_range": [["inf", "inf"]],
            "x2.value_range": [["inf", "inf"]],
            "remark": "inf_input_fp16",
        })

        # 用例6: bfloat16 类型
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [4, 8, 14, 14, C0],
            "x1.dtype": "bfloat16",
            "x2.shape": [4, 8, 14, 14, C0],
            "x2.dtype": "bfloat16",
            "y.shape": [4, 2, 14, 14, C0],
            "y.dtype": "bfloat16",
            "x1_c1_offset.value": 3,
            "x2_c1_offset.value": 1,
            "c1_len.value": 2,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "bfloat16_mid_offset",
        })

        # 用例7: offset 在尾部位置
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [1, 8, 1, 1, C0],
            "x1.dtype": "float16",
            "x2.shape": [1, 8, 1, 1, C0],
            "x2.dtype": "float16",
            "y.shape": [1, 2, 1, 1, C0],
            "y.dtype": "float16",
            "x1_c1_offset.value": 6,
            "x2_c1_offset.value": 6,
            "c1_len.value": 2,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "tail_offset_fp16",
        })

        # 用例8: 大 shape + bfloat16
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [8, 32, 56, 56, C0],
            "x1.dtype": "bfloat16",
            "x2.shape": [8, 32, 56, 56, C0],
            "x2.dtype": "bfloat16",
            "y.shape": [8, 16, 56, 56, C0],
            "y.dtype": "bfloat16",
            "x1_c1_offset.value": 8,
            "x2_c1_offset.value": 0,
            "c1_len.value": 16,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "large_shape_bfloat16",
        })

        # 用例9: x1 C1 比 x2 C1 大，从尾部切片
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [4, 16, 7, 7, C0],
            "x1.dtype": "float32",
            "x2.shape": [4, 4, 7, 7, C0],
            "x2.dtype": "float32",
            "y.shape": [4, 4, 7, 7, C0],
            "y.dtype": "float32",
            "x1_c1_offset.value": 0,
            "x2_c1_offset.value": 0,
            "c1_len.value": 4,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "x1_c1_larger_than_x2_c1_fp32",
        })

        # 用例10: 最小 shape (1, 2, 1, 1, 16) + c1_len=1
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [1, 2, 1, 1, C0],
            "x1.dtype": "float16",
            "x2.shape": [1, 2, 1, 1, C0],
            "x2.dtype": "float16",
            "y.shape": [1, 1, 1, 1, C0],
            "y.dtype": "float16",
            "x1_c1_offset.value": 1,
            "x2_c1_offset.value": 0,
            "c1_len.value": 1,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "minimum_shape_c1_2_fp16",
        })

        # 用例11: fp16 + NaN + Inf 组合
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [2, 4, 7, 7, C0],
            "x1.dtype": "float16",
            "x2.shape": [2, 4, 7, 7, C0],
            "x2.dtype": "float16",
            "y.shape": [2, 2, 7, 7, C0],
            "y.dtype": "float16",
            "x1_c1_offset.value": 1,
            "x2_c1_offset.value": 0,
            "c1_len.value": 2,
            "x1.value_range": [["inf", "inf"]],
            "x2.value_range": [["nan", "nan"]],
            "remark": "inf_plus_nan_fp16",
        })

        # 用例12: bf16 + boundary 值域
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [1, 4, 7, 7, C0],
            "x1.dtype": "bfloat16",
            "x2.shape": [1, 4, 7, 7, C0],
            "x2.dtype": "bfloat16",
            "y.shape": [1, 2, 7, 7, C0],
            "y.dtype": "bfloat16",
            "x1_c1_offset.value": 1,
            "x2_c1_offset.value": 0,
            "c1_len.value": 2,
            "x1.value_range": [[0, 3.39e38]],
            "x2.value_range": [[0, 3.39e38]],
            "remark": "bfloat16_boundary_values",
        })

        # 用例13: fp32 + offset=0 + c1_len=C1（输出shape等于输入C1维度）
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [4, 4, 14, 14, C0],
            "x1.dtype": "float32",
            "x2.shape": [4, 4, 14, 14, C0],
            "x2.dtype": "float32",
            "y.shape": [4, 4, 14, 14, C0],
            "y.dtype": "float32",
            "x1_c1_offset.value": 0,
            "x2_c1_offset.value": 0,
            "c1_len.value": 4,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "full_stride_offset_zero_fp32",
        })

        # 用例14: 大 N + 小 C1
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [32, 4, 7, 7, C0],
            "x1.dtype": "float16",
            "x2.shape": [32, 4, 7, 7, C0],
            "x2.dtype": "float16",
            "y.shape": [32, 2, 7, 7, C0],
            "y.dtype": "float16",
            "x1_c1_offset.value": 1,
            "x2_c1_offset.value": 1,
            "c1_len.value": 2,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "large_N_small_c1_fp16",
        })

        # 用例15: 不规则 H/W 维度
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [2, 6, 13, 17, C0],
            "x1.dtype": "float32",
            "x2.shape": [2, 8, 13, 17, C0],
            "x2.dtype": "float32",
            "y.shape": [2, 4, 13, 17, C0],
            "y.dtype": "float32",
            "x1_c1_offset.value": 2,
            "x2_c1_offset.value": 4,
            "c1_len.value": 4,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "irregular_HW_fp32",
        })

        # ===== 白盒特有特殊用例 =====

        # 用例16: 空 tensor (N=0) → totalElements=0, needCoreNum=1, perCoreElements=0
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [0, 4, 7, 7, C0],
            "x1.dtype": "float32",
            "x2.shape": [0, 4, 7, 7, C0],
            "x2.dtype": "float32",
            "y.shape": [0, 2, 7, 7, C0],
            "y.dtype": "float32",
            "x1_c1_offset.value": 1,
            "x2_c1_offset.value": 0,
            "c1_len.value": 2,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "wb_empty_tensor_N0_fp32",
        })

        # 用例17: 空 tensor (H=0) → totalElements=0
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [2, 4, 0, 7, C0],
            "x1.dtype": "float16",
            "x2.shape": [2, 4, 0, 7, C0],
            "x2.dtype": "float16",
            "y.shape": [2, 2, 0, 7, C0],
            "y.dtype": "float16",
            "x1_c1_offset.value": 1,
            "x2_c1_offset.value": 0,
            "c1_len.value": 2,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "wb_empty_tensor_H0_fp16",
        })

        # 用例18: bf16 类型提升 + 偏移=0
        # 验证 bf16→fp32→add→bf16 路径的精度正确性
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [2, 4, 14, 14, C0],
            "x1.dtype": "bfloat16",
            "x2.shape": [2, 4, 14, 14, C0],
            "x2.dtype": "bfloat16",
            "y.shape": [2, 4, 14, 14, C0],
            "y.dtype": "bfloat16",
            "x1_c1_offset.value": 0,
            "x2_c1_offset.value": 0,
            "c1_len.value": 4,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "wb_bf16_promotion_full_stride",
        })

        # 用例19: bf16 类型提升 + 中间偏移
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [2, 8, 7, 7, C0],
            "x1.dtype": "bfloat16",
            "x2.shape": [2, 12, 7, 7, C0],
            "x2.dtype": "bfloat16",
            "y.shape": [2, 4, 7, 7, C0],
            "y.dtype": "bfloat16",
            "x1_c1_offset.value": 2,
            "x2_c1_offset.value": 4,
            "c1_len.value": 4,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "wb_bf16_promotion_mid_offset_diff_c1",
        })

        # 用例20: bf16 类型提升 + NaN 传播验证
        # bf16→fp32 转换后 NaN 应正确传播
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [1, 4, 7, 7, C0],
            "x1.dtype": "bfloat16",
            "x2.shape": [1, 4, 7, 7, C0],
            "x2.dtype": "bfloat16",
            "y.shape": [1, 2, 7, 7, C0],
            "y.dtype": "bfloat16",
            "x1_c1_offset.value": 1,
            "x2_c1_offset.value": 0,
            "c1_len.value": 2,
            "x1.value_range": [["nan", "nan"]],
            "x2.value_range": [[-1, 1]],
            "remark": "wb_bf16_nan_propagation",
        })

        # 用例21: bf16 类型提升 + Inf 传播验证
        # bf16→fp32→Inf+(-Inf)=NaN 验证
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [1, 4, 7, 7, C0],
            "x1.dtype": "bfloat16",
            "x2.shape": [1, 4, 7, 7, C0],
            "x2.dtype": "bfloat16",
            "y.shape": [1, 2, 7, 7, C0],
            "y.dtype": "bfloat16",
            "x1_c1_offset.value": 0,
            "x2_c1_offset.value": 0,
            "c1_len.value": 2,
            "x1.value_range": [["inf", "inf"]],
            "x2.value_range": [["-inf", "-inf"]],
            "remark": "wb_bf16_inf_neg_inf_nan",
        })

        # 用例22: 32位索引路径 + c1_len=1 最小输出 + offset 在中间
        # 验证 uint32_t 路径(1024线程)的坐标分解正确性
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [4, 8, 14, 14, C0],
            "x1.dtype": "float32",
            "x2.shape": [4, 8, 14, 14, C0],
            "x2.dtype": "float32",
            "y.shape": [4, 1, 14, 14, C0],
            "y.dtype": "float32",
            "x1_c1_offset.value": 3,
            "x2_c1_offset.value": 5,
            "c1_len.value": 1,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "wb_32bit_min_c1_mid_offset_fp32",
        })

        # 用例23: 32位索引路径 + 大 N + 多核
        # 验证 needCoreNum > 1 时的多核 Grid-Stride 循环
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [32, 16, 56, 56, C0],
            "x1.dtype": "float16",
            "x2.shape": [32, 16, 56, 56, C0],
            "x2.dtype": "float16",
            "y.shape": [32, 8, 56, 56, C0],
            "y.dtype": "float16",
            "x1_c1_offset.value": 0,
            "x2_c1_offset.value": 0,
            "c1_len.value": 8,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "wb_32bit_multicore_large_N_fp16",
        })

        # 用例24: 64位索引路径 (float16 only for memory)
        # x1NStride = 1024 × 512 × 512 × 16 = 4,294,967,296 > UINT32_MAX
        # 验证 uint64_t 路径(512线程)的坐标分解正确性
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [1, 1024, 512, 512, C0],
            "x1.dtype": "float16",
            "x2.shape": [1, 1024, 512, 512, C0],
            "x2.dtype": "float16",
            "y.shape": [1, 4, 512, 512, C0],
            "y.dtype": "float16",
            "x1_c1_offset.value": 0,
            "x2_c1_offset.value": 0,
            "c1_len.value": 4,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "wb_64bit_x1NStride_exceed_UINT32_fp16",
        })

        # 用例25: 64位索引路径 (float16, 不同 C1_x1 vs C1_x2)
        # x1NStride 和 x2NStride 都超过 UINT32_MAX
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [1, 1024, 512, 512, C0],
            "x1.dtype": "float16",
            "x2.shape": [1, 2048, 512, 512, C0],
            "x2.dtype": "float16",
            "y.shape": [1, 4, 512, 512, C0],
            "y.dtype": "float16",
            "x1_c1_offset.value": 512,
            "x2_c1_offset.value": 1024,
            "c1_len.value": 4,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "wb_64bit_diff_C1_x1NStride_x2NStride_fp16",
        })

        # 用例26: fp32 + Inf + (-Inf) = NaN (IEEE 754)
        # 验证直接运算路径的 Inf 传播
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [1, 4, 7, 7, C0],
            "x1.dtype": "float32",
            "x2.shape": [1, 4, 7, 7, C0],
            "x2.dtype": "float32",
            "y.shape": [1, 2, 7, 7, C0],
            "y.dtype": "float32",
            "x1_c1_offset.value": 0,
            "x2_c1_offset.value": 0,
            "c1_len.value": 2,
            "x1.value_range": [["inf", "inf"]],
            "x2.value_range": [["-inf", "-inf"]],
            "remark": "wb_fp32_inf_neg_inf_nan_ieee754",
        })

        # 用例27: fp16 + Inf + 0 = Inf (IEEE 754)
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [1, 4, 7, 7, C0],
            "x1.dtype": "float16",
            "x2.shape": [1, 4, 7, 7, C0],
            "x2.dtype": "float16",
            "y.shape": [1, 2, 7, 7, C0],
            "y.dtype": "float16",
            "x1_c1_offset.value": 1,
            "x2_c1_offset.value": 0,
            "c1_len.value": 2,
            "x1.value_range": [["inf", "inf"]],
            "x2.value_range": [[0, 0]],
            "remark": "wb_fp16_inf_plus_zero_ieee754",
        })

        # 用例28: UintDiv 快除验证 + 不同 hwC0Size 和 c1Len
        # hwC0Size=7×7×16=784, c1Len=2 → 验证快除不引入精度偏差
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [4, 4, 7, 7, C0],
            "x1.dtype": "float32",
            "x2.shape": [4, 4, 7, 7, C0],
            "x2.dtype": "float32",
            "y.shape": [4, 2, 7, 7, C0],
            "y.dtype": "float32",
            "x1_c1_offset.value": 1,
            "x2_c1_offset.value": 0,
            "c1_len.value": 2,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "wb_uintdiv_hwC0_784_c1Len_2_fp32",
        })

        # 用例29: UintDiv 快除验证 + 大 hwC0Size
        # hwC0Size=56×56×16=50176, c1Len=8 → 验证大除数快除正确性
        special_cases.append({
            "op_name": "stride_add",
            "x1.shape": [2, 16, 56, 56, C0],
            "x1.dtype": "float32",
            "x2.shape": [2, 16, 56, 56, C0],
            "x2.dtype": "float32",
            "y.shape": [2, 8, 56, 56, C0],
            "y.dtype": "float32",
            "x1_c1_offset.value": 4,
            "x2_c1_offset.value": 0,
            "c1_len.value": 8,
            "x1.value_range": [[-1, 1]],
            "x2.value_range": [[-1, 1]],
            "remark": "wb_uintdiv_hwC0_50176_c1Len_8_fp32",
        })

        return special_cases