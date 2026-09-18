"""Missing autograd must raise, never manufacture a passing zero-gradient result."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import npu_vf_testkits as kit

class TrainNoFallbackTests(unittest.TestCase):
    def test_unconnected_forward_raises_even_for_empty_outputs(self):
        for h in [0,2]:
            x=torch.zeros(3,1,2)
            hx=[torch.zeros(1,1,h),torch.zeros(1,1,h)]
            params=[torch.zeros(4*h,2),torch.zeros(4*h,h),torch.zeros(4*h),torch.zeros(4*h)]
            outputs=(torch.zeros(3,1,h),*hx)
            with self.subTest(hidden=h),patch.object(kit,'lstm',return_value=outputs):
                with self.assertRaisesRegex(RuntimeError,'refusing fabricated zero gradients'):
                    kit.lstm_train(x,hx,params,True,1,0.,True,False,False,
                                   grad_seed_dtype=torch.float32)

if __name__=='__main__':
    unittest.main()
