"""CPU-only synthetic tests. All fabricated receipts/results stay in /tmp."""
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import score_full500 as score


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False))


class StrictScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='forward500-synthetic-')
        cls.root = Path(cls.temp.name)
        cls.roots = {b: cls.root / b for b in score.BACKENDS}
        for p in cls.roots.values():
            p.mkdir()
        cls.library = 'a' * 64
        cls.csv = cls.root / 'synthetic-only.csv'
        fields = ['testcase_name', 'api_name', 'tensor_view_shapes', 'tensor_dtypes', 'attributes']
        attrs = dict(has_biases=True, num_layers=1, dropout=0.0, train=True,
                     bidirectional=False, batch_first=False)
        cls.rows = []
        for i in range(500):
            dt = ('float32', 'float16', 'bfloat16')[i % 3]
            batch = 0 if i == 499 else 1
            shapes = ((1, batch, 1), ((1, batch, 1), (1, batch, 1)), ((4, 1), (4, 1), (4,), (4,)))
            dtypes = (dt, (dt, dt), (dt, dt, dt, dt))
            cls.rows.append(dict(testcase_name=f'SYNTHETIC_ONLY_{i}', api_name='npu_vf_testkits.lstm',
                                 tensor_view_shapes=repr(shapes), tensor_dtypes=repr(dtypes), attributes=repr(attrs)))
        with cls.csv.open('w', newline='') as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(cls.rows)
        cls.csv_hash = score.sha(cls.csv)
        cls.cases = [score.row_contract(i, row) for i, row in enumerate(cls.rows)]
        for case in cls.cases:
            values = {s: np.ones(shape, dtype=np.float64) for s, shape in case['output_shapes'].items()}
            hashes = [dict(name=f'input_{i}', shape=s, dtype=d, sha256=hashlib.sha256(f'{case["idx"]}-{i}'.encode()).hexdigest())
                      for i, (s, d) in enumerate(zip(case['input_shapes'], case['input_dtypes']))]
            for backend, root in cls.roots.items():
                stem = f'idx{case["idx"]:04d}-{backend}'
                output = root / f'{stem}.npz'
                np.savez(output, **values)
                env = dict(idx=case['idx'], name=case['name'], backend=backend, status='ok',
                           dtype='float64' if backend == 'cpu' else case['dtype'], case_dtype=case['dtype'],
                           attributes=attrs, csv_sha256=cls.csv_hash, builder_sha256=score.BUILDER_SHA,
                           runner_sha256='b'*64, input_family='name-seeded-forward500', input_hashes=hashes,
                           output_file=output.name, output_sha256=score.sha(output))
                if backend == 'npu':
                    env['library_sha256'] = cls.library
                    env['forward_backend'] = env['requested_forward_backend'] = 'l0op'
                else:
                    env['torch'] = '2.12.1+cu132'
                if backend == 'cuda':
                    env.update(cuda_build='13.2', reference_contract_qualified=True,
                               reference_contract='direct_default_cuda_vf_no_backend_disabling_retry',
                               execution_autocast_enabled=False, actual_backend='cudnn',
                               backend_effective=dict(cudnn_allow_tf32=True, matmul_allow_tf32=True))
                write_json(root / f'{stem}.json', env)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.patch = patch.object(score, 'CSV_SHA', self.csv_hash)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    @contextmanager
    def altered(self, paths):
        saved = {p: p.read_bytes() if p.exists() else None for p in paths}
        try:
            yield
        finally:
            for path, value in saved.items():
                if value is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(value)

    def receipt(self, idx=0, backend='npu'):
        return self.roots[backend] / f'idx{idx:04d}-{backend}.json'

    def edit(self, idx, backend, key, value):
        path = self.receipt(idx, backend)
        env = json.loads(path.read_text())
        env[key] = value
        write_json(path, env)

    def result(self):
        return score.score_all(self.csv, self.roots, self.library, expected_backend='l0op')

    def test_01_complete_500_1500_all_dtypes_and_empty(self):
        report = self.result()
        self.assertEqual(report['summary']['rows_passed'], 500)
        self.assertEqual(report['summary']['slots_passed'], 1500)
        self.assertTrue(report['summary']['complete'] and report['summary']['all_passed'])
        thresholds = [r['slots'][0]['metrics']['config']['small_value'] for r in report['rows'][:3]]
        self.assertEqual(thresholds, [2**-14, 2**-11, 2**-8])
        self.assertTrue(report['rows'][499]['slots'][0]['empty_shape_contract'])
        encoded = json.dumps(score.json_safe(report), allow_nan=False)
        text = score.markdown(json.loads(encoded))
        self.assertEqual(sum(line.startswith('| ') for line in text.splitlines()), 501)
        self.assertIn('500/500 PASS', text)

    def test_02_missing_timeout_error_and_hash_failure_keep_denominators(self):
        paths = [self.receipt(i) for i in range(4)]
        with self.altered(paths):
            paths[0].unlink()
            self.edit(1, 'npu', 'status', 'timeout')
            self.edit(2, 'npu', 'status', 'error')
            self.edit(3, 'npu', 'output_sha256', '0'*64)
            result = self.result()
            s = result['summary']
            self.assertEqual((s['rows_total'], s['slots_total'], s['rows_passed'], s['slots_passed']), (500, 1500, 496, 1488))
            self.assertEqual((s['rows_not_scored'], s['slots_not_scored']), (4, 12))
            self.assertFalse(s['complete'] or s['all_passed'])
            self.assertEqual([r['artifact_errors'][0]['state'] for r in result['rows'][:4]],
                             ['MISSING', 'TIMEOUT', 'ERROR', 'INVALID'])

    def test_03_receipt_contract_rejections(self):
        tests = [('npu', 'library_sha256', '0'*64), ('npu', 'csv_sha256', '0'*64),
                 ('npu', 'builder_sha256', '0'*64), ('npu', 'case_dtype', 'float16'),
                 ('cpu', 'dtype', 'float32'), ('cpu', 'torch', '2.12.0+cpu'),
                 ('cuda', 'torch', '2.12.1+cu130'), ('cuda', 'cuda_build', '13.0'),
                 ('cuda', 'reference_contract_qualified', False), ('cuda', 'execution_autocast_enabled', True)]
        for backend, key, value in tests:
            with self.subTest(backend=backend, key=key), self.altered([self.receipt(0, backend)]):
                self.edit(0, backend, key, value)
                with self.assertRaises(score.ArtifactError):
                    score.load_artifact(self.roots[backend], backend, self.cases[0], self.library)

    def test_04_input_hash_join_mismatch(self):
        path = self.receipt(0, 'cuda')
        with self.altered([path]):
            env = json.loads(path.read_text())
            env['input_hashes'][0]['sha256'] = 'c'*64
            write_json(path, env)
            row = self.result()['rows'][0]
            self.assertEqual(row['verdict'], 'NOT_SCORED')
            self.assertEqual(row['artifact_errors'][0]['backend'], 'join')

    def test_05_same_numel_wrong_shape_and_saved_dtype(self):
        path = self.roots['npu'] / 'idx0000-npu.npz'
        meta = self.receipt()
        for shape, dtype in [((1,), np.float64), ((1, 1, 1), np.float32)]:
            with self.subTest(shape=shape, dtype=dtype), self.altered([path, meta]):
                np.savez(path, **{s: np.ones(shape, dtype=dtype) for s in score.SLOTS})
                self.edit(0, 'npu', 'output_sha256', score.sha(path))
                with self.assertRaises(score.ArtifactError):
                    score.load_artifact(self.roots['npu'], 'npu', self.cases[0], self.library)

    def test_06_full_special_semantics_and_json(self):
        judge = score.load_judge()
        # gold finite / GPU NaN / NPU finite fails even if NPU is exact gold.
        a = dict(npu={'y': np.array([1., np.nan, np.inf, -np.inf])},
                 cpu={'y': np.array([1., np.nan, np.inf, -np.inf])},
                 cuda={'y': np.array([np.nan, 1., np.inf, -np.inf])})
        slot = score.score_slot('y', a, 'bfloat16', judge)
        self.assertFalse(slot['is_pass'])
        self.assertEqual(slot['special_positions'], 4)
        self.assertEqual(slot['special_failures'], 1)
        self.assertEqual(slot['special_failure_examples'][0]['index'], [0])
        self.assertEqual(score.json_safe(slot)['special_failure_examples'][0]['cuda'], 'NaN')
        json.dumps(score.json_safe(slot), allow_nan=False)
        a['npu']['y'][0] = np.nan
        self.assertTrue(score.score_slot('y', a, 'bfloat16', judge)['is_pass'])

    def test_07_raw_metric_is_not_judge_ratio(self):
        a = {k: {'y': np.array([v], dtype=np.float64)} for k, v in [('npu', 1.2), ('cpu', 1.), ('cuda', 1.1)]}
        slot = score.score_slot('y', a, 'float32', score.load_judge())
        self.assertAlmostEqual(slot['metrics']['result']['mare'], 2.)
        self.assertAlmostEqual(slot['metrics']['result']['mere'], 2.)
        self.assertAlmostEqual(slot['metrics']['result']['rmse'], 2.)
        self.assertFalse(slot['is_pass'])  # MERE/RMSE L2 limit 1.2

    def test_08_stored_special_mask_checked_not_scored_as_slot(self):
        path = self.roots['cuda'] / 'idx0000-cuda.npz'
        meta = self.receipt(0, 'cuda')
        with self.altered([path, meta]):
            np.savez(path, **{s: np.ones((1, 1, 1)) for s in score.SLOTS}, y_isnan=np.ones((1, 1, 1), dtype=bool))
            self.edit(0, 'cuda', 'output_sha256', score.sha(path))
            with self.assertRaisesRegex(score.ArtifactError, 'stored special mask mismatch'):
                score.load_artifact(self.roots['cuda'], 'cuda', self.cases[0], self.library)

    def test_09_pinned_real_csv_contract_and_wrong_hash(self):
        real = Path(__file__).resolve().parent / 'forward.csv'
        with patch.object(score, 'CSV_SHA', '3ba61269643e095a99a6a7e8dfb7a601d365d59ad0a7d3413da1e0f905aaa572'):
            rows = score.load_csv(real)
            self.assertEqual(len(rows), 500)
            with self.assertRaisesRegex(score.ArtifactError, 'CSV SHA mismatch'):
                score.load_csv(self.csv)

    def test_12_aclnn_receipt_requires_all_three_identities(self):
        library, manifest = 'c' * 64, 'd' * 64
        with self.altered([self.receipt(0, 'npu')]):
            path = self.receipt(0, 'npu')
            env = json.loads(path.read_text())
            env.update(forward_backend='aclnn', requested_forward_backend='aclnn',
                       aclnn_library_sha256=library, opp_manifest_sha256=manifest,
                       aclnn_library='/synthetic/entry.so', aclnn_library_resolved='/synthetic/entry.so',
                       opp_vendor_root='/synthetic/vendor', opp_vendor_resolved='/synthetic/vendor',
                       opp_manifest_file_count=1, opp_static_verification='complete_vendor_file_hashes')
            write_json(path, env)
            score.load_artifact(self.roots['npu'], 'npu', self.cases[0], self.library, 'aclnn', library, manifest)
            for extension_sha, entry_sha, manifest_sha in (('0'*64, library, manifest),
                                                          (self.library, '0'*64, manifest),
                                                          (self.library, library, '0'*64),
                                                          (self.library, None, manifest),
                                                          (self.library, library, None)):
                with self.assertRaises(Exception):
                    score.load_artifact(self.roots['npu'], 'npu', self.cases[0], extension_sha,
                                        'aclnn', entry_sha, manifest_sha)
        with self.assertRaisesRegex(RuntimeError, 'expected ACLNN library'):
            score.score_all(self.csv, self.roots, self.library, expected_backend='aclnn')

    def test_13_synthetic_crashes_and_api_errors_are_not_numerical_fails(self):
        # Synthetic error receipts test classification only; these are not device execution results.
        failures = {1: 'process terminated: SIGSEGV', 14: 'process terminated: SIGSEGV',
                    2: 'candidate aclnnLSTMGetWorkspaceSize failed, status=161002'}
        with self.altered([self.receipt(idx, 'npu') for idx in failures]):
            for idx, error in failures.items():
                self.edit(idx, 'npu', 'status', 'error')
                self.edit(idx, 'npu', 'error', error)
            report = self.result()
            self.assertEqual(report['summary']['rows_failed'], 0)
            self.assertEqual(report['summary']['rows_not_scored'], 3)
            self.assertEqual(report['summary']['rows_passed'], 497)
            for idx in failures:
                row = report['rows'][idx]
                self.assertEqual(row['verdict'], 'NOT_SCORED')
                self.assertTrue(all(s['verdict'] == 'NOT_SCORED' for s in row['slots']))
                self.assertIn(failures[idx], row['artifact_errors'][0]['reason'])

    def test_11_explicit_backend_and_no_mixed_route_scoring(self):
        with self.assertRaisesRegex(score.ArtifactError, 'Explicit NPU forward backend'):
            score.score_all(self.csv, self.roots, self.library)
        with self.altered([self.receipt(0, 'npu')]):
            self.edit(0, 'npu', 'forward_backend', 'raw_diagnostic')
            self.edit(0, 'npu', 'requested_forward_backend', 'raw_diagnostic')
            result = score.score_all(self.csv, self.roots, self.library, expected_backend='l0op')
            self.assertEqual(result['summary']['rows_not_scored'], 1)
            self.assertEqual(result['summary']['rows_passed'], 499)
            self.assertEqual(result['rows'][0]['verdict'], 'NOT_SCORED')
            self.assertIn('backend mismatch', result['rows'][0]['artifact_errors'][0]['reason'])

    def test_10_explicit_judge_relocation_preserves_hash_guard(self):
        with tempfile.TemporaryDirectory(prefix='forward500-judge-relocation-') as tmp:
            directory = Path(tmp)
            for name in ('cross_check.py', 'resolve.py'):
                shutil.copy2(score.JUDGE_DIR / name, directory / name)
            result = score.score_all(self.csv, self.roots, self.library, expected_backend='l0op', judge_dir=directory)
            self.assertEqual(result['summary']['rows_passed'], 500)
            self.assertEqual(result['judge_sha256'], score.JUDGE_SHA)
            # Even an innocuous added comment must fail immutable-source checks.
            changed = directory / 'cross_check.py'
            changed.write_text(changed.read_text() + '\n# SYNTHETIC HASH DRIFT\n')
            with self.assertRaisesRegex(score.ArtifactError, 'Original judge bytes changed'):
                score.load_judge(directory)


if __name__ == '__main__':
    unittest.main(verbosity=2)
