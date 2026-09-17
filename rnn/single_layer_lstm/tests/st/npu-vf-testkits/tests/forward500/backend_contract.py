"""Explicit NPU route and environment checks; importable without torch/NPU."""
import json
from pathlib import Path, PurePosixPath
import re

FORWARD_BACKENDS = ('l0op', 'aclnn', 'raw_diagnostic')


def require_sha(value, label):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise RuntimeError(f'Explicit {label} SHA256 required')


def validate_aclnn_options(backend, library_sha, manifest_path, manifest_sha):
    if backend == 'aclnn':
        require_sha(library_sha, 'ACLNN library')
        require_sha(manifest_sha, 'OPP manifest')
        if manifest_path is None:
            raise RuntimeError('Explicit OPP manifest path required for ACLNN')
    elif any(value is not None for value in (library_sha, manifest_path, manifest_sha)):
        raise RuntimeError('ACLNN identity options require --backend aclnn')


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RuntimeError(f'Duplicate manifest key: {key}')
        result[key] = value
    return result


def verify_aclnn_identity(library_sha, manifest_path, manifest_sha, environ, hash_file):
    """Static file identity only. This function does not observe dynamic loading."""
    validate_aclnn_options('aclnn', library_sha, manifest_path, manifest_sha)
    library_text = environ.get('NPU_VF_ACLNN_LIBRARY', '')
    vendor_text = environ.get('ASCEND_CUSTOM_OPP_PATH', '')
    library = Path(library_text)
    vendor = Path(vendor_text)
    if not library_text or not library.is_absolute() or not library.is_file():
        raise RuntimeError('NPU_VF_ACLNN_LIBRARY must name an absolute existing file')
    if not vendor_text or ':' in vendor_text or not vendor.is_absolute() or not vendor.is_dir():
        raise RuntimeError('ASCEND_CUSTOM_OPP_PATH must name one explicit absolute vendor directory')
    if hash_file(library) != library_sha:
        raise RuntimeError('ACLNN library SHA mismatch')
    root = vendor.resolve()
    manifest_path = Path(manifest_path)
    if manifest_path.resolve().is_relative_to(root):
        raise RuntimeError('OPP manifest must be outside the vendor directory')
    if hash_file(manifest_path) != manifest_sha:
        raise RuntimeError('OPP manifest SHA mismatch')
    manifest = json.loads(manifest_path.read_text(), object_pairs_hook=_unique_json_object)
    if set(manifest) != {'schema', 'files'} or manifest['schema'] != 1:
        raise RuntimeError('Unknown OPP manifest schema')
    files = manifest['files']
    if not isinstance(files, dict) or not files:
        raise RuntimeError('OPP manifest must contain the complete nonempty vendor file set')
    for relative, expected in files.items():
        if not isinstance(relative, str):
            raise RuntimeError('OPP manifest paths must be strings')
        part = PurePosixPath(relative)
        if not relative or part.is_absolute() or '..' in part.parts or str(part) != relative or '\\' in relative:
            raise RuntimeError(f'Unsafe/noncanonical OPP manifest path: {relative!r}')
        require_sha(expected, f'OPP file {relative}')
        path = root / relative
        if not path.resolve().is_relative_to(root):
            raise RuntimeError(f'OPP symlink escapes vendor root: {relative}')
        if not path.is_file() or hash_file(path) != expected:
            raise RuntimeError(f'OPP file missing or SHA mismatch: {relative}')
    observed, observed_links = set(), {}
    for path in root.rglob('*'):
        if path.is_symlink():
            if not path.resolve().is_relative_to(root) or not path.is_file():
                raise RuntimeError(f'Only internal regular-file OPP symlinks are supported: {path}')
            observed_links[path.relative_to(root).as_posix()] = path.readlink().as_posix()
        if path.is_file():
            observed.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise RuntimeError(f'Unsupported OPP filesystem entry: {path}')
    if observed != set(files):
        raise RuntimeError('OPP manifest does not exactly cover the vendor file set')
    return dict(aclnn_library=str(library), aclnn_library_resolved=str(library.resolve()),
                aclnn_library_sha256=library_sha, opp_vendor_root=str(vendor),
                opp_vendor_resolved=str(root), opp_manifest_sha256=manifest_sha,
                opp_manifest_file_count=len(files), opp_manifest_symlinks=observed_links,
                opp_static_verification='complete_vendor_file_hashes',
                aclnn_identity_evidence='static_files_not_actual_loaded_trace')


def validate_aclnn_receipt(receipt, library_sha, manifest_sha):
    require_sha(library_sha, 'expected ACLNN library')
    require_sha(manifest_sha, 'expected OPP manifest')
    for key, expected in (('aclnn_library_sha256', library_sha), ('opp_manifest_sha256', manifest_sha),
                          ('opp_static_verification', 'complete_vendor_file_hashes')):
        if receipt.get(key) != expected:
            raise RuntimeError(f'ACLNN receipt identity mismatch: {key}')
    for key in ('aclnn_library', 'aclnn_library_resolved', 'opp_vendor_root', 'opp_vendor_resolved'):
        value = receipt.get(key)
        if not isinstance(value, str) or not PurePosixPath(value).is_absolute():
            raise RuntimeError(f'ACLNN receipt requires absolute {key}')
    if ':' in receipt['opp_vendor_root'] or not isinstance(receipt.get('opp_manifest_file_count'), int) or receipt['opp_manifest_file_count'] < 1:
        raise RuntimeError('ACLNN receipt has invalid vendor identity')


def validate_backend(expected, observed):
    if expected not in FORWARD_BACKENDS:
        raise RuntimeError('An explicit supported forward backend is required')
    if observed != expected:
        raise RuntimeError(f'Forward backend mismatch: requested={expected!r}, extension={observed!r}')
    return observed


def load_environment_profile(path, expected_sha256, hash_file):
    if hash_file(path) != expected_sha256:
        raise RuntimeError('NPU environment profile SHA mismatch')
    profile = json.loads(Path(path).read_text())
    if set(profile) != {'schema', 'torch', 'torch_npu', 'visible_devices'} or profile['schema'] != 1:
        raise RuntimeError('Unknown NPU environment profile schema')
    if any(not isinstance(profile[k], str) or not profile[k] for k in ('torch', 'torch_npu', 'visible_devices')):
        raise RuntimeError('NPU profile requires exact nonempty version/device strings')
    return profile


def validate_environment(profile, torch_version, torch_npu_version, visible_devices):
    for key, observed in (('torch', torch_version), ('torch_npu', torch_npu_version),
                          ('visible_devices', visible_devices)):
        if observed != profile[key]:
            raise RuntimeError(f'NPU environment mismatch for {key}: expected={profile[key]!r}, observed={observed!r}')
