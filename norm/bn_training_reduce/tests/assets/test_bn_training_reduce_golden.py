#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU 回归：运行本文件即可检查 Golden/Promote/provider 调用契约。"""

import importlib.util
import inspect
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

_PATH = Path(__file__).with_name("bn_training_reduce_golden.py")
_SPEC = importlib.util.spec_from_file_location("bn_training_reduce_golden", _PATH)
golden = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(golden)


@unittest.skipUnless(
    importlib.util.find_spec("tensorflow"),
    "TensorFlow Golden dependency unavailable; numerical contract not exercised",
)
class BNTrainingReduceGoldenTest(unittest.TestCase):
    def assert_values(self, outputs, x, axis, dtype=np.float32):
        self.assertIsInstance(outputs, list)
        self.assertEqual(len(outputs), 2)
        reference = np.asarray(x, dtype=dtype)
        with np.errstate(invalid="ignore", over="ignore"):
            expected = [
                reference.sum(axis=axis),
                (reference * reference).sum(axis=axis),
            ]
        for actual, want in zip(outputs, expected):
            self.assertIsInstance(actual, np.ndarray)
            self.assertEqual(actual.shape, want.shape)
            self.assertEqual(actual.dtype, np.dtype(dtype))
            np.testing.assert_allclose(
                actual, want, rtol=1e-6, atol=1e-6, equal_nan=True
            )

    def test_registration_and_signatures(self):
        self.assertEqual(
            golden.__spec__,
            {
                "bn_training_reduce": "BNTrainingReduceTestSpec",
                "aclnnBatchNormReduce": "AclnnBatchNormReduceTestSpec",
            },
        )
        self.assertFalse(hasattr(golden, "__golden__"))
        for name in golden.__spec__.values():
            spec = getattr(golden, name)
            self.assertEqual(
                spec.tolerance, {"float32": {"standard": "cross_check", "level": "L1"}}
            )
            self.assertIn("torch", spec.third_party)
        self.assertEqual(
            list(inspect.signature(golden.BNTrainingReduceTestSpec.golden).parameters),
            ["x", "kwargs"],
        )
        self.assertEqual(
            list(
                inspect.signature(golden.AclnnBatchNormReduceTestSpec.golden).parameters
            ),
            ["x", "sum", "squareSum", "kwargs"],
        )

    def test_enable_promote_provider(self):
        rng = np.random.default_rng(42)
        layouts = [
            ("NCHW", (2, 3), (0,)),
            ("NCHW", (2, 3, 4), (0, 2)),
            ("NCHW", (2, 3, 4, 5), (0, 2, 3)),
            ("NHWC", (2, 4, 5, 3), (0, 1, 2)),
            ("NCDHW", (2, 3, 2, 4, 5), (0, 2, 3, 4)),
        ]
        for fmt, shape, axes in layouts:
            for dtype in (np.float16, np.float32):
                with self.subTest(format=fmt, shape=shape, dtype=dtype):
                    x = rng.uniform(-2, 6, size=shape).astype(dtype)
                    metadata = {
                        "input_formats": [fmt],
                        "output_dtypes": ["float32", "float32"],
                    }
                    enabled = golden.BNTrainingReduceTestSpec.golden(
                        x, golden_mode="Enable", **metadata
                    )
                    self.assert_values(enabled, x, axes)
                    promoted_dtype = np.float64 if dtype == np.float32 else np.float32
                    promoted = golden.BNTrainingReduceTestSpec.golden(
                        x.astype(promoted_dtype),
                        input_formats=[fmt],
                        output_dtypes=["float64", "float64"],
                        golden_mode="Promote",
                    )
                    for result in promoted:
                        self.assertEqual(result.dtype, promoted_dtype)
                        self.assertEqual(result.shape, enabled[0].shape)
                    if dtype == np.float32:
                        self.assert_values(promoted, x, axes, dtype=np.float64)
                    provider = golden.BNTrainingReduceTestSpec.third_party["torch"](
                        input_formats=[fmt]
                    )
                    tensor = torch.from_numpy(x)
                    # Golden wrapper 不可被 provider 反调。
                    with patch.object(
                        golden,
                        "bn_training_reduce_golden",
                        side_effect=AssertionError("provider called golden"),
                    ):
                        results = provider(tensor)
                    self.assertIsInstance(results, list)
                    self.assertEqual(len(results), 2)
                    for result, expected in zip(results, enabled):
                        self.assertIsInstance(result, torch.Tensor)
                        self.assertEqual(result.device, tensor.device)
                        self.assertEqual(result.dtype, torch.float32)
                        # TF 与 Torch 的真实归约顺序可以不同，不要求跨框架逐 bit 一致。
                        np.testing.assert_allclose(
                            result.numpy(), expected, rtol=1e-6, atol=1e-6
                        )

    def test_metadata_layout_and_override(self):
        x = np.arange(120, dtype=np.float32).reshape(2, 4, 5, 3)
        for metadata in (
            {"format": "nhwc"},
            {"input_formats": ["NHWC"]},
            {"input_formats": [["NHWC"]]},
            {"input_ori_formats": ["NHWC"]},
            {"input_formats": ["NHWC"], "format": "NCHW"},
        ):
            with self.subTest(metadata=metadata):
                self.assert_values(
                    golden.bn_training_reduce_golden(x, **metadata), x, (0, 1, 2)
                )

    def test_rejects_bad_format_rank(self):
        for fmt, shape in [
            ("NHWC", (2, 3)),
            ("NHWC", (2, 3, 4)),
            ("NHWC", (2, 3, 4, 5, 6)),
            ("NCDHW", (2, 3, 4, 5)),
            ("NCHW", (2,)),
            ("NCHW", (2, 3, 4, 5, 6)),
            ("ND", (2, 3)),
            ("UNKNOWN", (2, 3)),
        ]:
            with self.subTest(format=fmt, shape=shape):
                x = np.zeros(shape, dtype=np.float32)
                with self.assertRaises(ValueError):
                    golden.bn_training_reduce_golden(x, input_formats=[fmt])
                with self.assertRaises(ValueError):
                    golden.TorchBNTrainingReduce()(
                        torch.from_numpy(x), input_formats=[fmt]
                    )

    def test_empty_channel_and_reduction(self):
        for fmt, shape, axes in [
            ("NCHW", (2, 0, 3, 4), (0, 2, 3)),
            ("NCHW", (0, 3, 2, 4), (0, 2, 3)),
            ("NHWC", (2, 3, 4, 0), (0, 1, 2)),
            ("NHWC", (2, 0, 4, 3), (0, 1, 2)),
            ("NCDHW", (2, 0, 3, 4, 5), (0, 2, 3, 4)),
            ("NCDHW", (2, 3, 0, 4, 5), (0, 2, 3, 4)),
        ]:
            with self.subTest(format=fmt, shape=shape):
                x = np.zeros(shape, dtype=np.float32)
                self.assert_values(
                    golden.bn_training_reduce_golden(x, input_formats=[fmt]), x, axes
                )

    def test_noncontiguous_and_negative_strides(self):
        for x in (
            np.arange(120, dtype=np.float32).reshape(2, 3, 4, 5)[:, :, ::2, ::-1],
            np.arange(120, dtype=np.float32).reshape(2, 3, 4, 5).transpose(0, 3, 2, 1),
        ):
            self.assertFalse(x.flags.c_contiguous)
            self.assert_values(golden.bn_training_reduce_golden(x), x, (0, 2, 3))

    def test_low_precision_square_does_not_overflow(self):
        x = np.full((2, 3, 4, 5), 1000, dtype=np.float16)
        self.assert_values(golden.bn_training_reduce_golden(x), x, (0, 2, 3))
        tensor = torch.full((2, 3, 4, 5), 1000, dtype=torch.bfloat16)
        outputs = golden.TorchBNTrainingReduce()(tensor)
        for result, expected in zip(
            outputs, golden.bn_training_reduce_golden(tensor.float().numpy())
        ):
            self.assertEqual(result.dtype, torch.float32)
            np.testing.assert_array_equal(result.numpy(), expected)

    @unittest.skipUnless(
        importlib.util.find_spec("ml_dtypes"),
        "ml_dtypes unavailable: numpy bfloat16 conversion not exercised",
    )
    def test_numpy_bfloat16(self):
        import ml_dtypes

        x = np.full((2, 3, 4, 5), 1000, dtype=ml_dtypes.bfloat16)
        self.assert_values(golden.bn_training_reduce_golden(x), x, (0, 2, 3))

    def test_promote_cancellation_retains_float64(self):
        x = np.array([[16777216], [1], [-16777216]], dtype=np.float64)
        for metadata in (
            {},
            {"output_dtypes": ["float64", "float64"]},
            {"output_dtypes": ["float32", "float32"]},
        ):
            promoted = golden.bn_training_reduce_golden(
                x, golden_mode="Promote", **metadata
            )
            self.assert_values(promoted, x, (0,), dtype=np.float64)
            self.assertEqual(promoted[0][0], 1)
        self.assertEqual(
            golden.bn_training_reduce_golden(x.astype(np.float32))[0].dtype, np.float32
        )

    def test_special_values(self):
        x = np.array(
            [[np.nan, np.inf, -np.inf, 0, 1e-30], [1, -np.inf, -np.inf, -0.0, -1e-30]],
            dtype=np.float32,
        )
        self.assert_values(golden.bn_training_reduce_golden(x), x, (0,))

    def test_numpy_and_torch_interfaces_are_separate(self):
        with self.assertRaises(TypeError):
            golden.bn_training_reduce_golden(torch.ones(2, 3))
        with self.assertRaises(TypeError):
            golden.TorchBNTrainingReduce()(np.ones((2, 3), dtype=np.float32))
        with self.assertRaises(TypeError):
            golden.bn_training_reduce_golden(np.ones((2, 3), dtype=np.int32))
        # FP64 是参考计算输入，不能扩展真实 provider 的设备支持。
        reference = golden.bn_training_reduce_golden(np.ones((2, 3), dtype=np.float64))
        self.assertTrue(all(result.dtype == np.float64 for result in reference))
        with self.assertRaises(TypeError):
            golden.TorchBNTrainingReduce()(
                torch.ones(2, 3, dtype=torch.float64), golden_mode="Promote"
            )
        with self.assertRaises(TypeError):
            golden.TorchAclnnBatchNormReduce()(
                torch.ones(2, 3, 1, 1, dtype=torch.float64),
                torch.empty(3),
                torch.empty(3),
                golden_mode="Promote",
            )

    def test_actual_dtype_reference_without_mode(self):
        x64 = np.array([[16777216], [1], [-16777216]], dtype=np.float64)
        for metadata in (
            {"output_dtypes": ["float32", "float32"]},
            {"golden_mode": "Enable", "output_dtypes": ["float32", "float32"]},
        ):
            with self.subTest(metadata=metadata):
                outputs = golden.bn_training_reduce_golden(x64, **metadata)
                self.assert_values(outputs, x64, (0,), dtype=np.float64)
                self.assertEqual(outputs[0][0], 1)
        for dtype in (np.float16, np.float32):
            x = np.full((2, 1), 1000, dtype=dtype)
            outputs = golden.bn_training_reduce_golden(
                x, golden_mode="Promote", output_dtypes=["float64", "float64"]
            )
            self.assert_values(outputs, x, (0,), dtype=np.float32)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.full((2, 1, 1, 1), 1000, dtype=dtype)
            buffers = [torch.empty(1), torch.empty(1)]
            outputs = golden.AclnnBatchNormReduceTestSpec.golden(x, *buffers)
            self.assertTrue(all(result.dtype == torch.float32 for result in outputs))
            self.assertIs(outputs[0], buffers[0])
            self.assertIs(outputs[1], buffers[1])
            self.assertEqual(outputs[0].item(), 2000)
            self.assertEqual(outputs[1].item(), 2000000)

    def test_small_tf_api_layout_dtype_and_input_state(self):
        # 仅在获准的 CPU 时隙执行；真实 TF API 主计算由冻结的 Golden 调用。
        import tensorflow as tf

        layouts = [
            ("NCHW", (2, 2)),
            ("NCHW", (2, 2, 1)),
            ("NCHW", (2, 2, 1, 1)),
            ("NHWC", (2, 1, 1, 2)),
            ("NCDHW", (2, 2, 1, 1, 1)),
        ]
        for fmt, shape in layouts:
            for dtype in (
                np.float16,
                tf.bfloat16.as_numpy_dtype,
                np.float32,
                np.float64,
            ):
                with self.subTest(format=fmt, shape=shape, dtype=dtype):
                    x = np.array([1, 2, 3, 4], dtype=dtype).reshape(shape)
                    before = x.copy()
                    outputs = golden.BNTrainingReduceTestSpec.golden(
                        x,
                        input_formats=[fmt],
                        output_dtypes=["float32", "float32"],
                    )
                    expected_dtype = np.float64 if x.dtype == np.float64 else np.float32
                    self.assertIsInstance(outputs, list)
                    self.assertEqual(len(outputs), 2)
                    for result, expected in zip(outputs, ([4, 6], [10, 20])):
                        self.assertIsInstance(result, np.ndarray)
                        self.assertEqual(result.shape, (2,))
                        self.assertEqual(result.dtype, np.dtype(expected_dtype))
                        np.testing.assert_array_equal(
                            result, np.array(expected, dtype=expected_dtype)
                        )
                    self.assertEqual(x.dtype, before.dtype)
                    self.assertEqual(x.tobytes(), before.tobytes())

    def test_aclnn_writeback_and_noncontiguous_outputs(self):
        x = torch.arange(120, dtype=torch.float32).reshape(2, 3, 4, 5).transpose(2, 3)
        before = x.clone()
        for implementation in (
            golden.AclnnBatchNormReduceTestSpec.golden,
            golden.TorchAclnnBatchNormReduce(),
        ):
            first, second = torch.full((6,), -1.0)[::2], torch.full((6,), -1.0)[::2]
            outputs = implementation(x, first, second)
            self.assertIs(outputs[0], first)
            self.assertIs(outputs[1], second)
            torch.testing.assert_close(first, x.sum((0, 2, 3)))
            torch.testing.assert_close(second, (x * x).sum((0, 2, 3)))
            torch.testing.assert_close(x, before, rtol=0, atol=0)

    def test_aclnn_promote_and_validation(self):
        x = torch.tensor([16777216.0, 1.0, -16777216.0], dtype=torch.float64).reshape(
            3, 1, 1, 1
        )
        before = x.clone()
        outputs = golden.AclnnBatchNormReduceTestSpec.golden(
            x,
            torch.empty(1, dtype=torch.float64),
            torch.empty(1, dtype=torch.float64),
            golden_mode="Promote",
            output_dtypes=["float64", "float64"],
        )
        self.assertEqual(outputs[0].item(), 1)
        self.assertTrue(all(result.dtype == torch.float64 for result in outputs))
        for metadata in ({}, {"golden_mode": "Enable"}):
            buffers = [torch.full((1,), -99.0), torch.full((1,), -99.0)]
            outputs = golden.AclnnBatchNormReduceTestSpec.golden(
                x,
                *buffers,
                output_dtypes=["float32", "float32"],
                **metadata,
            )
            self.assertEqual(outputs[0].item(), 1)
            self.assertTrue(all(result.dtype == torch.float64 for result in outputs))
            self.assertTrue(all(buffer.item() == -99.0 for buffer in buffers))
        buffers64 = [
            torch.empty(1, dtype=torch.float64),
            torch.empty(1, dtype=torch.float64),
        ]
        outputs = golden.AclnnBatchNormReduceTestSpec.golden(x, *buffers64)
        self.assertIs(outputs[0], buffers64[0])
        self.assertIs(outputs[1], buffers64[1])
        self.assertEqual(buffers64[0].item(), 1)
        torch.testing.assert_close(x, before, rtol=0, atol=0)
        for bad_input, metadata in [
            (torch.ones(2, 3), {}),
            (torch.ones(2, 3, 4, 5), {"input_formats": ["NHWC"]}),
        ]:
            with self.assertRaises(ValueError):
                golden.AclnnBatchNormReduceTestSpec.golden(
                    bad_input, torch.empty(3), torch.empty(3), **metadata
                )
        with self.assertRaises(ValueError):
            golden.AclnnBatchNormReduceTestSpec.golden(
                torch.ones(2, 3, 4, 5), torch.empty(2), torch.empty(3)
            )
        with self.assertRaises(TypeError):
            golden.AclnnBatchNormReduceTestSpec.golden(
                torch.ones(2, 3, 4, 5),
                torch.empty(3, dtype=torch.float16),
                torch.empty(3),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
