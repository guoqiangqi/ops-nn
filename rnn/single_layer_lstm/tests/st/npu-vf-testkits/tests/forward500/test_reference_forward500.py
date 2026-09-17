"""CPU-only runner contract tests. No VF LSTM or CUDA execution."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import reference_forward500 as R

HERE = Path(__file__).resolve().parent


class ReferenceContractTests(unittest.TestCase):
    def test_package_source_manifest(self):
        manifest = json.loads((HERE / 'immutable-sources.json').read_text())
        for relative, expected in manifest['files'].items():
            self.assertEqual(R.sha(HERE / relative), expected, relative)

    @classmethod
    def setUpClass(cls):
        cls.rows = R.load_rows(HERE / 'forward.csv')
        cls.Case = R.load_builder(HERE / 'legs_common.py', torch)

    def test_full_corpus_metadata_only(self):
        self.assertEqual(len(self.rows), 500)
        for row in self.rows:
            shapes, attrs = R.expected_shapes(row)
            self.assertEqual(len(shapes), 3)
            self.assertEqual(attrs['dropout'], 0.0)
            self.assertFalse(attrs['bidirectional'])
            self.assertGreater(R.estimate_memory(row)['bytes'], 0)

    def test_historical_52_input_hashes(self):
        matched = 0
        for idx in (218, 224, 227, 416):
            case = self.Case(idx, self.rows[idx])
            pins = R.record_inputs(case, torch)
            old = json.loads((HERE / 'fixtures/historical-input-hashes.json').read_text())['cases'][str(idx)]
            self.assertEqual([p['raw_sha256'] for p in pins], old['input_sha256'])
            matched += len(pins)
        self.assertEqual(matched, 52)

    def test_bfloat16_snapped_fp64_not_unquantized(self):
        case = self.Case(295, self.rows[295])
        self.assertTrue(case.refs_affordable)
        for _, t, dt in case.tensors():
            self.assertEqual(t.dtype, torch.float64)
            self.assertEqual(dt, torch.bfloat16)
            self.assertTrue(torch.equal(t, t.to(dt).double()))
        pins = R.record_inputs(case, torch)
        for pin, (_, t, dt) in zip(pins, case.tensors()):
            direct = hashlib.sha256(t.to(dt).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            self.assertEqual(pin['raw_sha256'], direct)

    def test_empty_input_hashes(self):
        for idx in (299, 305, 311):
            case = self.Case(idx, self.rows[idx])
            pins = R.record_inputs(case, torch)
            empties = [p for p in pins if p['nbytes'] == 0]
            self.assertTrue(empties)
            self.assertTrue(all(p['raw_sha256'] == hashlib.sha256(b'').hexdigest() for p in empties))

    def test_output_save_masks_dtype_and_exclusive_creation(self):
        value = torch.tensor([[[float('nan'), float('inf'), -float('inf'), 1.25]]], dtype=torch.float32)
        with tempfile.TemporaryDirectory(prefix='full500-unit-') as tmp:
            path = Path(tmp) / 'out.npz'
            info = R.save_outputs(path, [value] * 3, torch, torch.float32, [(1, 1, 4)] * 3)
            with np.load(path) as z:
                self.assertEqual(z['y'].dtype, np.float64)
                self.assertEqual(z['y_isnan'].tolist(), [[[True, False, False, False]]])
                self.assertEqual(z['y_isposinf'].tolist(), [[[False, True, False, False]]])
                self.assertEqual(z['y_isneginf'].tolist(), [[[False, False, True, False]]])
            self.assertEqual(info['slots']['y']['finite'], 1)
            with self.assertRaises(FileExistsError):
                R.save_outputs(path, [value] * 3, torch, torch.float32, [(1, 1, 4)] * 3)

    def test_empty_and_noncontiguous_outputs(self):
        for value in (torch.empty((3, 0, 17)), torch.arange(12.).reshape(2, 3, 2).transpose(0, 1)):
            with tempfile.TemporaryDirectory(prefix='full500-unit-') as tmp:
                path = Path(tmp) / 'out.npz'
                R.save_outputs(path, [value] * 3, torch, torch.float32, [tuple(value.shape)] * 3)
                with np.load(path) as z:
                    np.testing.assert_array_equal(z['y'], value.double().numpy())

    def test_source_hash_drift_rejected(self):
        with tempfile.TemporaryDirectory(prefix='full500-unit-') as tmp:
            path = Path(tmp) / 'bad.py'
            path.touch()
            with self.assertRaisesRegex(RuntimeError, 'builder hash mismatch'):
                R.load_builder(path, torch)
            with self.assertRaisesRegex(RuntimeError, 'CSV hash mismatch'):
                R.load_rows(path)

    def test_sidecar_schema(self):
        env = {'idx': 218, 'case_dtype': 'float32', 'script_sha256': 'x', 'builder_sha256': R.BUILDER_SHA,
               'backend_effective': {'cudnn_allow_tf32': True, 'matmul_allow_tf32': True},
               'input_hashes': [{'name': 'x', 'shape': [3, 5, 33], 'dtype': 'float32', 'sha256': 'y'}],
               'cpu': {'file': 'idx0218-cpu.npz', 'sha256': 'z', 'slots': {}}}
        ok = R.sidecar(env, 'cpu', 'ok')
        self.assertEqual((ok['status'], ok['backend'], ok['dtype']), ('ok', 'cpu', 'float64'))
        self.assertEqual(ok['runner_sha256'], 'x')
        self.assertFalse(ok['backend_effective']['autocast_enabled'])
        fail = R.sidecar(env, 'cuda', 'error', 'unit test')
        self.assertFalse(fail['reference_contract_qualified'])
        self.assertIsNone(fail['output_sha256'])

    def test_runtime_helper_is_the_qualified_pinned_source(self):
        runtime = R.load_runtime(HERE / 'runtime_checks.py')
        self.assertEqual(runtime.sha(HERE / 'runtime_checks.py'), R.RUNTIME_SHA)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main(verbosity=2)
