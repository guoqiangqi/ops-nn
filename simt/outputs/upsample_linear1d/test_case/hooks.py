"""
upsample_linear1d 算子 Hook 实现

黑盒约束来源：operator_spec.yaml blackbox_constraints
- x.dtype == y.dtype（输出dtype与输入dtype一致）
- y.shape == [x.shape[0], x.shape[1], output_size[0]]（输出shape前两维不变，最后一维为output_size）
- x必须是3D张量，shape为(N, C, L)
- x.value_range: float16 正常(-1,1), boundary(0,65504), inf, nan; float32 正常(-1,1), inf, nan; bfloat16 正常(-1,1)
- output_size.value: ListInt，size=1，取值 > 0
- align_corners.value: Bool，取值 True/False
- scale.value: Float，<=0 表示使用output_size，>0 表示使用scale

白盒约束来源：operator_spec.yaml whitebox_constraints
- TilingKey: MODE_COPY (L==outputSize) / MODE_INTERP (L!=outputSize)
- 业务分支: align_true_gt1 / align_true_eq1 / align_false_scales_pos / align_false_scales_neg
- srcidx_clamp / edge_pixel_dup
"""

from typing import Dict, List, Any
import random
import math


class OperatorHooks:

    # ===== 黑盒接口 =====

    def derive_dtype(self, context: Dict[str, Any]) -> Dict[str, Any]:
        result = {}
        if "x.dtype" in context:
            # @constraint: x.dtype == y.dtype（输出dtype与输入dtype一致）
            result["y.dtype"] = context["x.dtype"]
        return result

    def derive_shape(self, context: Dict[str, Any]) -> Dict[str, Any]:
        result = {}
        x_shape = context.get("x.shape")
        output_size_val = context.get("output_size.value")
        scale_val = context.get("scale.value")

        if x_shape and len(x_shape) == 3:
            # @constraint: y.shape == [x.shape[0], x.shape[1], output_size[0]]
            # Determine actual output_size based on scale
            if scale_val is not None and float(scale_val) > 0:
                actual_output_size = int(math.floor(x_shape[2] * float(scale_val)))
                actual_output_size = max(actual_output_size, 1)  # ensure > 0
            elif output_size_val is not None:
                if isinstance(output_size_val, (list, tuple)):
                    actual_output_size = output_size_val[0]
                else:
                    actual_output_size = int(output_size_val)
            else:
                # Default: double the input length
                actual_output_size = x_shape[2] * 2

            result["y.shape"] = [x_shape[0], x_shape[1], actual_output_size]

        return result

    def derive_value_range(self, context: Dict[str, Any]) -> Dict[str, Any]:
        result = {}
        dtype = context.get("x.dtype")

        # @constraint: x.value_range: float16 正常(-1,1), boundary(0,65504), inf, nan; float32 正常(-1,1), inf, nan; bfloat16 正常(-1,1)
        if dtype == "float16":
            result["x.value_range"] = [
                [-1, 1],
                [0, 65504],  # boundary for fp16 max
                ["inf", "inf"],
                ["nan", "nan"],
            ]
        elif dtype == "float32":
            result["x.value_range"] = [
                [-1, 1],
                ["inf", "inf"],
                ["nan", "nan"],
            ]
        elif dtype == "bfloat16":
            result["x.value_range"] = [
                [-1, 1],
                ["inf", "inf"],
                ["nan", "nan"],
            ]
        else:
            result["x.value_range"] = [[-1, 1]]

        return result

    def derive_scalar_value(self, context: Dict[str, Any]) -> Dict[str, Any]:
        result = {}
        x_shape = context.get("x.shape")

        # @constraint: align_corners.value: Bool，取值 True/False
        # Only set if not already in context (whitebox branches may pre-set this)
        if "align_corners.value" not in context:
            result["align_corners.value"] = random.choice([True, False])

        # @constraint: scale.value: Float，<=0 表示使用output_size，>0 表示使用scale
        # Only set if not already in context (whitebox branches may pre-set this)
        if "scale.value" not in context:
            scale_candidates = [0.0, -1.0, 2.0, 0.5, 1.0, 3.0]
            result["scale.value"] = random.choice(scale_candidates)

        # @constraint: output_size.value: ListInt，size=1，取值 > 0
        # Only set if not already in context (whitebox branches may pre-set this)
        if "output_size.value" not in context and x_shape and len(x_shape) == 3:
            L = x_shape[2]
            scale = context.get("scale.value", result.get("scale.value", 0.0))

            if float(scale) > 0:
                # scale overrides output_size, compute from formula
                actual_output_size = int(math.floor(L * float(scale)))
                result["output_size.value"] = [max(actual_output_size, 1)]
            else:
                # Use output_size directly, ensure != L for interp path coverage
                output_size_candidates = [
                    L * 2,          # double (upsampling)
                    L * 4,          # quadruple
                    max(1, L // 2), # downsample (but still > 0)
                    L + 5,          # non-power-of-2 upscale
                ]
                valid_candidates = [c for c in output_size_candidates if c != L and c > 0]
                if valid_candidates:
                    result["output_size.value"] = [random.choice(valid_candidates)]
                else:
                    result["output_size.value"] = [L * 2]  # fallback

        return result

    def validate_case(self, case: Dict[str, Any]) -> bool:
        # @constraint: x必须是3D张量，shape为(N, C, L)
        # @constraint: x.dtype == y.dtype
        if case.get("x.dtype") != case.get("y.dtype"):
            return False

        # @constraint: x必须是3D张量（dim==3）
        x_shape = case.get("x.shape")
        if x_shape is None or len(x_shape) != 3:
            return False

        # @constraint: 不支持空tensor
        if any(dim == 0 for dim in x_shape):
            return False

        # @constraint: output_size[0] > 0
        output_size_val = case.get("output_size.value")
        if output_size_val is not None:
            if isinstance(output_size_val, (list, tuple)):
                if output_size_val[0] <= 0:
                    return False
            else:
                if int(output_size_val) <= 0:
                    return False

        # @constraint: y.shape == [x.shape[0], x.shape[1], output_size[0]]
        y_shape = case.get("y.shape")
        if y_shape and x_shape:
            expected_y = [x_shape[0], x_shape[1]]
            if output_size_val is not None:
                if isinstance(output_size_val, (list, tuple)):
                    expected_y.append(output_size_val[0])
                else:
                    expected_y.append(int(output_size_val))
            if y_shape[:2] != expected_y[:2]:
                return False

        return True

    # ===== 白盒接口 =====

    def derive_branch_shape(self, branch_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        根据分支 ID 返回 shape_spec_result，由 shape_generator 按约束采样随机 shape。

        分支触发条件（基于 tiling.cpp + simt.h）：

        TilingKey 分支：
        - tk_copy (value=0): inputLength == outputLength → MODE_COPY 纯复制路径
          使用 scale=1.0 确保 outputSize=floor(L*1.0)=L
        - tk_interp (value=1): inputLength != outputLength → MODE_INTERP 插值路径
          使用 scale=2.0 确保 outputSize=floor(L*2.0)=2L≠L

        业务分支（基于 ComputeRwidthAndOffset + kernel 内 if/else）：
        - align_true_gt1: alignCorners=True, outputSize>1 → rwidth=(L-1)/(outputSize-1), srcOffset=0
        - align_true_eq1: alignCorners=True, outputSize==1 → rwidth=0, srcOffset=0
        - align_false_scales_pos: alignCorners=False, scales>0 → rwidth=1/scales, srcOffset=rwidth*0.5-0.5
        - align_false_scales_neg: alignCorners=False, scales<=0 → rwidth=L/outputSize, srcOffset=rwidth*0.5-0.5
        - srcidx_clamp: alignCorners=False, srcOffset<0 → srcIdx<0 for w2=0, clamp to 0
          触发条件: rwidth < 1 → scale>1 或 L<outputSize
        - edge_pixel_dup: w1==L-1 → w1p=0 (末端像素复制)
          触发条件: 最后输出像素映射到最后输入像素，小 L 值更容易触发
        """

        if branch_id == "tk_copy":
            # MODE_COPY: L == outputSize → scale=1.0 ensures outputSize=L
            return {
                "shape_spec": {
                    "x": {"ndim": 3, "dims": [(2, 10), (2, 10), (5, 100)]},
                },
                "_value_range": {
                    "x.value_range": [[-1, 1]],
                    "align_corners.value": False,
                    "scale.value": 1.0,  # outputSize = floor(L * 1.0) = L → tk_copy
                },
            }

        elif branch_id == "tk_interp":
            # MODE_INTERP: L != outputSize → scale=2.0 gives outputSize=2L
            return {
                "shape_spec": {
                    "x": {"ndim": 3, "dims": [(2, 10), (2, 10), (5, 50)]},
                },
                "_value_range": {
                    "x.value_range": [[-1, 1]],
                    "align_corners.value": False,
                    "scale.value": 2.0,  # outputSize = floor(L * 2.0) = 2L ≠ L → tk_interp
                },
            }

        elif branch_id == "align_true_gt1":
            # alignCorners=True, outputSize>1 → rwidth=(L-1)/(outputSize-1), srcOffset=0
            return {
                "shape_spec": {
                    "x": {"ndim": 3, "dims": [(2, 10), (2, 10), (5, 50)]},
                },
                "_value_range": {
                    "x.value_range": [[-1, 1]],
                    "align_corners.value": True,
                    "scale.value": 2.0,  # outputSize = 2L > 1 → rwidth=(L-1)/(2L-1)
                },
            }

        elif branch_id == "align_true_eq1":
            # alignCorners=True, outputSize==1 → rwidth=0, srcOffset=0
            # output_size=[1] explicitly, scale=0.0 (use output_size, not scale)
            return {
                "shape_spec": {
                    "x": {"ndim": 3, "dims": [(1, 5), (1, 5), (2, 20)]},
                },
                "_value_range": {
                    "x.value_range": [[0, 10]],
                    "output_size.value": [1],  # fixed output_size=1, scale will not override
                    "align_corners.value": True,
                    "scale.value": 0.0,  # use output_size, not scale
                },
            }

        elif branch_id == "align_false_scales_pos":
            # alignCorners=False, scales>0 → rwidth=1/scales=0.5, srcOffset=0.5*0.5-0.5=-0.25
            return {
                "shape_spec": {
                    "x": {"ndim": 3, "dims": [(2, 10), (2, 10), (5, 50)]},
                },
                "_value_range": {
                    "x.value_range": [[-1, 1]],
                    "align_corners.value": False,
                    "scale.value": 2.0,  # rwidth = 1/2.0 = 0.5, srcOffset = 0.5*0.5-0.5 = -0.25
                },
            }

        elif branch_id == "align_false_scales_neg":
            # alignCorners=False, scales<=0 → rwidth=L/outputSize, srcOffset=rwidth*0.5-0.5
            # scale=0.0 (use output_size), output_size computed by derive_scalar_value
            return {
                "shape_spec": {
                    "x": {"ndim": 3, "dims": [(2, 10), (2, 10), (5, 50)]},
                },
                "_value_range": {
                    "x.value_range": [[-1, 1]],
                    "align_corners.value": False,
                    "scale.value": 0.0,  # use output_size, rwidth = L/outputSize
                },
            }

        elif branch_id == "srcidx_clamp":
            # srcIdx < 0 → clamp to 0
            # alignCorners=False, scale=2.0 → rwidth=0.5, srcOffset=-0.25
            # For w2=0: srcIdx = 0.5*0 + (-0.25) = -0.25 → clamp to 0
            return {
                "shape_spec": {
                    "x": {"ndim": 3, "dims": [(2, 10), (2, 10), (5, 30)]},
                },
                "_value_range": {
                    "x.value_range": [[-1, 1]],
                    "align_corners.value": False,
                    "scale.value": 2.0,  # rwidth=0.5 < 1 → srcOffset=-0.25 → srcIdx<0 for first pixel
                },
            }

        elif branch_id == "edge_pixel_dup":
            # 末端像素复制: w1==L-1 → w1p=0
            # Small L value (2-5) to ensure boundary pixel duplication occurs
            return {
                "shape_spec": {
                    "x": {"ndim": 3, "dims": [(1, 5), (1, 5), (2, 5)]},
                },
                "_value_range": {
                    "x.value_range": [[0, 10]],
                    "align_corners.value": True,
                    "scale.value": 2.0,  # outputSize = 2L, small L → boundary easily hit
                },
            }

        return {}

    def generate_special_cases(self, param_def: Dict, shapes_pool: List) -> List[Dict]:
        """
        特殊用例覆盖（白盒补充）：
        - alignCorners=True vs False
        - scale > 0 (使用scale计算outputSize)
        - scale <= 0 (使用outputSize参数)
        - output_size == 1 (最小输出，rwidth=0)
        - input L == output_size (直接复制，tk_copy)
        - 末端像素复制 (小L，w1==L-1)
        - 各dtype组合 + inf/nan值域
        """
        special_cases = []

        # Case 1: alignCorners=True with float32
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [1, 1, 4],
            "x.dtype": "float32",
            "y.shape": [1, 1, 8],
            "y.dtype": "float32",
            "x.value_range": [[-1, 1]],
            "output_size.value": [8],
            "align_corners.value": True,
            "scale.value": 0.0,
        })

        # Case 2: alignCorners=False with float32
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [2, 3, 10],
            "x.dtype": "float32",
            "y.shape": [2, 3, 20],
            "y.dtype": "float32",
            "x.value_range": [[-1, 1]],
            "output_size.value": [20],
            "align_corners.value": False,
            "scale.value": 0.0,
        })

        # Case 3: scale > 0 (使用scale计算) - float16
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [2, 3, 10],
            "x.dtype": "float16",
            "y.shape": [2, 3, 20],
            "y.dtype": "float16",
            "x.value_range": [[-1, 1]],
            "output_size.value": [20],  # will be overridden by scale
            "align_corners.value": False,
            "scale.value": 2.0,
        })

        # Case 4: output_size == 1 (最小输出，rwidth=0)
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [1, 2, 10],
            "x.dtype": "float32",
            "y.shape": [1, 2, 1],
            "y.dtype": "float32",
            "x.value_range": [[0, 10]],
            "output_size.value": [1],
            "align_corners.value": True,
            "scale.value": 0.0,
        })

        # Case 5: input L == output_size (直接复制，tk_copy)
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [1, 3, 5],
            "x.dtype": "float16",
            "y.shape": [1, 3, 5],
            "y.dtype": "float16",
            "x.value_range": [[-1, 1]],
            "output_size.value": [5],
            "align_corners.value": False,
            "scale.value": 0.0,
        })

        # Case 6: bfloat16 alignCorners=True
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [2, 4, 8],
            "x.dtype": "bfloat16",
            "y.shape": [2, 4, 16],
            "y.dtype": "bfloat16",
            "x.value_range": [[-1, 1]],
            "output_size.value": [16],
            "align_corners.value": True,
            "scale.value": 0.0,
        })

        # Case 7: large output_size (语音上采样场景)
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [1, 128, 16000],
            "x.dtype": "float32",
            "y.shape": [1, 128, 32000],
            "y.dtype": "float32",
            "x.value_range": [[-1, 1]],
            "output_size.value": [32000],
            "align_corners.value": False,
            "scale.value": 0.0,
        })

        # Case 8: inf value range (float32)
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [1, 2, 10],
            "x.dtype": "float32",
            "y.shape": [1, 2, 20],
            "y.dtype": "float32",
            "x.value_range": [["inf", "inf"]],
            "output_size.value": [20],
            "align_corners.value": False,
            "scale.value": 0.0,
        })

        # Case 9: nan value range (float16)
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [1, 2, 10],
            "x.dtype": "float16",
            "y.shape": [1, 2, 20],
            "y.dtype": "float16",
            "x.value_range": [["nan", "nan"]],
            "output_size.value": [20],
            "align_corners.value": False,
            "scale.value": 0.0,
        })

        # Case 10: scale=0.5 (半缩放，downsample) - bfloat16
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [2, 3, 20],
            "x.dtype": "bfloat16",
            "y.shape": [2, 3, 10],
            "y.dtype": "bfloat16",
            "x.value_range": [[-1, 1]],
            "output_size.value": [10],  # overridden by scale
            "align_corners.value": False,
            "scale.value": 0.5,
        })

        # Case 11: scale=1.0 (identity, tk_copy) - float32
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [4, 8, 100],
            "x.dtype": "float32",
            "y.shape": [4, 8, 100],
            "y.dtype": "float32",
            "x.value_range": [[-1, 1]],
            "output_size.value": [100],
            "align_corners.value": False,
            "scale.value": 1.0,
        })

        # Case 12: alignCorners=True, output_size=1, bfloat16 (rwidth=0 case)
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [1, 1, 10],
            "x.dtype": "bfloat16",
            "y.shape": [1, 1, 1],
            "y.dtype": "bfloat16",
            "x.value_range": [[0, 10]],
            "output_size.value": [1],
            "align_corners.value": True,
            "scale.value": 0.0,
        })

        # Case 13: 小L=2 末端像素复制 (float32, alignCorners=True)
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [1, 1, 2],
            "x.dtype": "float32",
            "y.shape": [1, 1, 4],
            "y.dtype": "float32",
            "x.value_range": [[0, 10]],
            "output_size.value": [4],
            "align_corners.value": True,
            "scale.value": 0.0,
        })

        # Case 14: float16 boundary value (0, 65504)
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [2, 3, 10],
            "x.dtype": "float16",
            "y.shape": [2, 3, 20],
            "y.dtype": "float16",
            "x.value_range": [[0, 65504]],
            "output_size.value": [20],
            "align_corners.value": False,
            "scale.value": 0.0,
        })

        # Case 15: srcIdx clamp (alignCorners=False, L<outputSize, srcOffset<0) - float32
        special_cases.append({
            "op_name": "upsample_linear1d",
            "x.shape": [1, 2, 3],
            "x.dtype": "float32",
            "y.shape": [1, 2, 6],
            "y.dtype": "float32",
            "x.value_range": [[0, 10]],
            "output_size.value": [6],
            "align_corners.value": False,
            "scale.value": 0.0,
        })

        return special_cases