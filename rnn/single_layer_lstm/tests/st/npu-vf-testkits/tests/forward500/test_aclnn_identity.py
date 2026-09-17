"""Static provenance admission tests; all libraries/files below are synthetic bytes."""
import json
from pathlib import Path
import tempfile
import unittest

from backend_contract import validate_aclnn_options, verify_aclnn_identity, validate_aclnn_receipt
from run_npu_full500 import sha


class AclnnIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.vendor = self.root / 'vendor'
        self.vendor.mkdir()
        self.library = self.root / 'entry.so'
        self.library.write_bytes(b'SYNTHETIC ENTRY, NEVER LOAD')
        self.kernel = self.vendor / 'kernel.o'
        self.kernel.write_bytes(b'SYNTHETIC KERNEL, NEVER LOAD')
        self.manifest = self.root / 'opp.json'
        self.environment = {'NPU_VF_ACLNN_LIBRARY': str(self.library),
                            'ASCEND_CUSTOM_OPP_PATH': str(self.vendor)}
        self.write_manifest({'kernel.o': sha(self.kernel)})

    def write_manifest(self, files):
        self.manifest.write_text(json.dumps({'schema': 1, 'files': files}))

    def verify(self, environment=None):
        return verify_aclnn_identity(sha(self.library), self.manifest, sha(self.manifest),
                                     self.environment if environment is None else environment, sha)

    def test_static_identity_complete_and_not_loaded_claim(self):
        receipt = self.verify()
        validate_aclnn_receipt(receipt, sha(self.library), sha(self.manifest))
        self.assertEqual(receipt['opp_manifest_file_count'], 1)
        self.assertEqual(receipt['aclnn_identity_evidence'], 'static_files_not_actual_loaded_trace')

    def test_missing_required_options(self):
        values = [sha(self.library), self.manifest, sha(self.manifest)]
        for index in range(3):
            missing = values.copy()
            missing[index] = None
            with self.assertRaises(RuntimeError):
                validate_aclnn_options('aclnn', *missing)
        with self.assertRaisesRegex(RuntimeError, 'require --backend aclnn'):
            validate_aclnn_options('raw_diagnostic', *values)

    def test_missing_relative_or_multiple_environment_paths(self):
        for key, bad in (('NPU_VF_ACLNN_LIBRARY', ''), ('NPU_VF_ACLNN_LIBRARY', 'entry.so'),
                         ('ASCEND_CUSTOM_OPP_PATH', ''), ('ASCEND_CUSTOM_OPP_PATH', 'vendor'),
                         ('ASCEND_CUSTOM_OPP_PATH', str(self.vendor) + ':' + str(self.vendor))):
            with self.subTest(key=key, bad=bad), self.assertRaises(RuntimeError):
                self.verify(dict(self.environment, **{key: bad}))

    def test_entry_manifest_and_kernel_tampering(self):
        with self.assertRaisesRegex(RuntimeError, 'ACLNN library SHA mismatch'):
            verify_aclnn_identity('0' * 64, self.manifest, sha(self.manifest), self.environment, sha)
        with self.assertRaisesRegex(RuntimeError, 'OPP manifest SHA mismatch'):
            verify_aclnn_identity(sha(self.library), self.manifest, '0' * 64, self.environment, sha)
        self.kernel.write_bytes(b'CHANGED')
        with self.assertRaisesRegex(RuntimeError, 'OPP file missing or SHA mismatch'):
            self.verify()

    def test_complete_inventory_and_unsafe_paths(self):
        for relative in ('../entry.so', str(self.library), './kernel.o', 'sub/../kernel.o'):
            self.write_manifest({relative: sha(self.library)})
            with self.assertRaisesRegex(RuntimeError, 'Unsafe/noncanonical'):
                self.verify()
        self.write_manifest({'kernel.o': sha(self.kernel)})
        (self.vendor / 'unlisted').write_bytes(b'UNLISTED')
        with self.assertRaisesRegex(RuntimeError, 'exactly cover'):
            self.verify()

    def test_symlink_escape_and_duplicate_keys(self):
        (self.vendor / 'escape').symlink_to(self.library)
        self.write_manifest({'kernel.o': sha(self.kernel), 'escape': sha(self.library)})
        with self.assertRaisesRegex(RuntimeError, 'escapes'):
            self.verify()
        self.manifest.write_text('{"schema":1,"files":{"kernel.o":"x","kernel.o":"y"}}')
        with self.assertRaisesRegex(RuntimeError, 'Duplicate manifest key'):
            self.verify()

    def test_receipt_cannot_substitute_entry_or_vendor(self):
        receipt = self.verify()
        for key in ('aclnn_library_sha256', 'opp_manifest_sha256'):
            with self.assertRaisesRegex(RuntimeError, 'identity mismatch'):
                validate_aclnn_receipt(dict(receipt, **{key: '0' * 64}), sha(self.library), sha(self.manifest))
        for key in ('aclnn_library', 'opp_vendor_root'):
            with self.assertRaisesRegex(RuntimeError, 'absolute'):
                validate_aclnn_receipt(dict(receipt, **{key: 'relative'}), sha(self.library), sha(self.manifest))

    def test_internal_file_symlink_is_allowed_with_pinned_bytes(self):
        sub = self.vendor / 'sub'
        sub.mkdir()
        (sub / 'alias.o').symlink_to('../kernel.o')
        payload = {'schema': 1, 'files': {'kernel.o': sha(self.kernel), 'sub/alias.o': sha(self.kernel)}}
        self.manifest.write_text(json.dumps(payload))
        self.assertEqual(self.verify()['opp_manifest_file_count'], 2)
        payload['files']['sub/alias.o'] = '0' * 64
        self.manifest.write_text(json.dumps(payload))
        with self.assertRaisesRegex(RuntimeError, 'SHA mismatch'):
            self.verify()


if __name__ == '__main__':
    unittest.main(verbosity=2)
