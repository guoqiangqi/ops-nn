"""CPU-only admission checks, no operator or device execution."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend_contract import validate_backend, validate_environment, load_environment_profile
from run_npu_full500 import sha


class BackendContractTests(unittest.TestCase):
    def test_acl_nn_admission_error_is_not_retried_as_diagnostic(self):
        import run_npu_full500 as runner
        argv = ['run_npu_full500.py', '--backend', 'aclnn', '--testkit', '/unused',
                '--library-sha256', '0'*64, '--source-commit', 'unused', '--out', '/unused',
                '--environment-profile', '/unused', '--environment-profile-sha256', '0'*64,
                '--aclnn-library-sha256', 'a'*64, '--opp-manifest', '/unused',
                '--opp-manifest-sha256', 'b'*64]
        with patch.object(runner.sys, 'argv', argv), \
             patch.object(runner, 'verify_aclnn_identity', side_effect=RuntimeError('identity rejected')) as verify, \
             patch.object(runner, 'load_environment_profile') as profile, \
             patch.object(runner, 'import_module') as extension:
            with self.assertRaisesRegex(RuntimeError, 'identity rejected'):
                runner.main()
        verify.assert_called_once()
        profile.assert_not_called()
        extension.assert_not_called()

    def test_documented_default_commands_pin_acl_nn_identity(self):
        text = (Path(__file__).resolve().parent / 'README.md').read_text()
        npu = text.split('NPU default ACLNN example.', 1)[1].split('Three-party scoring', 1)[0]
        score = text.split('Three-party scoring for the default ACLNN route:', 1)[1].split('These must', 1)[0]
        for option in ('--backend aclnn', '--library-sha256', '--aclnn-library-sha256',
                       '--opp-manifest ', '--opp-manifest-sha256', '--environment-profile-sha256',
                       'NPU_VF_ACLNN_LIBRARY=', 'ASCEND_CUSTOM_OPP_PATH='):
            self.assertIn(option, npu)
        for option in ('--backend aclnn', '--npu-library-sha256', '--aclnn-library-sha256',
                       '--opp-manifest-sha256'):
            self.assertIn(option, score)
        self.assertNotIn('--backend l0op', npu + score)
        self.assertNotIn('--backend raw_diagnostic', npu + score)

    def test_explicit_route_match_only(self):
        for name in ('l0op', 'aclnn', 'raw_diagnostic'):
            self.assertEqual(validate_backend(name, name), name)
            for wrong in (None, 'unknown', *(x for x in ('l0op', 'aclnn', 'raw_diagnostic') if x != name)):
                with self.assertRaisesRegex(RuntimeError, 'mismatch'):
                    validate_backend(name, wrong)
        with self.assertRaisesRegex(RuntimeError, 'explicit'):
            validate_backend(None, 'l0op')

    def test_environment_is_exact_and_hash_pinned(self):
        path = Path(__file__).resolve().parent / 'profiles/npu-environment.json'
        profile = load_environment_profile(path, sha(path), sha)
        validate_environment(profile, profile['torch'], profile['torch_npu'], profile['visible_devices'])
        with self.assertRaisesRegex(RuntimeError, 'SHA mismatch'):
            load_environment_profile(path, '0' * 64, sha)
        for values in (('other', profile['torch_npu'], profile['visible_devices']),
                       (profile['torch'], 'other', profile['visible_devices']),
                       (profile['torch'], profile['torch_npu'], None)):
            with self.assertRaisesRegex(RuntimeError, 'environment mismatch'):
                validate_environment(profile, *values)

    def test_unknown_profile_fields_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'profile.json'
            path.write_text(json.dumps({'schema': 1, 'torch': 'x', 'torch_npu': 'y',
                                        'visible_devices': '0', 'fallback': True}))
            with self.assertRaisesRegex(RuntimeError, 'schema'):
                load_environment_profile(path, sha(path), sha)


if __name__ == '__main__':
    unittest.main(verbosity=2)
