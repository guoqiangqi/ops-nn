"""CPU checks for identical backward problems across storage/compute widths."""
import os
import unittest
from unittest.mock import patch

import torch
import npu_vf_testkits as kit


class GradientSeedTests(unittest.TestCase):
    def test_seed_is_quantized_once_to_declared_width(self):
        for storage in (torch.float16, torch.bfloat16, torch.float32):
            for phase in (0.0, 1.3, 2.6):
                with self.subTest(storage=storage, phase=phase):
                    narrow = kit._grad_seed(torch.empty(4097, dtype=storage), phase, storage)
                    wide = kit._grad_seed(torch.empty(4097, dtype=torch.float64), phase, storage)
                    self.assertTrue(torch.equal(narrow.double(), wide))
                    wrong = kit._grad_seed(torch.empty(4097, dtype=torch.float64), phase, torch.float64)
                    self.assertFalse(torch.equal(wrong, wide))

    def test_missing_or_invalid_width_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'declared floating dtype'):
                kit._seed_storage_dtype(None)
        with patch.dict(os.environ, {'NPU_VF_TESTKITS_SEED_DTYPE': 'typo'}):
            with self.assertRaises(ValueError):
                kit._seed_storage_dtype(None)
        with self.assertRaises(ValueError):
            kit._seed_storage_dtype(torch.int32)

    def test_explicit_width_and_environment(self):
        with patch.dict(os.environ, {'NPU_VF_TESTKITS_SEED_DTYPE': 'float16'}):
            self.assertEqual(kit._seed_storage_dtype(None), torch.float16)
            self.assertEqual(kit._seed_storage_dtype(torch.bfloat16), torch.bfloat16)

    def test_wrapper_matches_direct_autograd_with_declared_seeds(self):
        generator = torch.Generator().manual_seed(1729)
        shapes = [(3, 2, 4), (1, 2, 3), (1, 2, 3), (12, 4), (12, 3), (12,), (12,)]
        tensors = [(torch.randn(s, generator=generator, dtype=torch.float64) * .1).half().double()
                   for s in shapes]
        for batch_first in (False, True):
            leaves = [t.clone().requires_grad_() for t in tensors]
            if batch_first:
                leaves[0] = leaves[0].transpose(0, 1).detach().requires_grad_()
            args = (leaves[0], leaves[1:3], leaves[3:], True, 1, 0., True, False, batch_first)
            actual = kit.lstm_train(*args, grad_seed_dtype=torch.float16)
            expected_out = torch._VF.lstm(*args)
            expected_seed = []
            for out, phase in zip(expected_out, (0., 1.3, 2.6)):
                ramp = torch.arange(out.numel(), dtype=torch.float64)
                expected_seed.append(ramp.mul_(.017).add_(phase).cos_().half().double().reshape(out.shape))
            expected_grad = torch.autograd.grad(expected_out, leaves, grad_outputs=expected_seed)
            self.assertEqual(len(actual), 10)
            self.assertEqual(kit.last_grad_seed_dtype, 'float16')
            for got, want in zip(actual, (*expected_out, *expected_grad)):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
            self.assertTrue(all(t.grad is None for t in leaves))


if __name__ == '__main__':
    unittest.main()
